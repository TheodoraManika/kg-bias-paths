"""Data disparity table (issue 3.2) and its robustness check (issue 2.13 / #27).

WHAT IS A "DATA DISPARITY"?
---------------------------
It is a difference between groups in what Wikidata RECORDS, measured before any model is
trained. For example: "Of the women in the data, 6.7% have a recorded award; of the men, 6.5%".
The model-level bias is later divided by these numbers (the amplification ratio), so they need
honest error bars.

WHAT THIS MODULE DOES
---------------------
1. `build_frame`       puts the sample into one simple table (one row per person).
2. `disparity_table`   computes, for three breakdowns (gender, region, gender x region):
                          * award rate                  (share with at least one P166 award)
                          * occupation rates            (share in each occupation class)
                          * degree: mean, median, 90th percentile
                          * facts per person: mean, median
                       plus, for pairs of groups, the GAP (group A minus group B) of every number
                       and the KS statistic of the degree distributions.
                       Every number gets a 95% bootstrap confidence interval (CI).
3. `degree_histogram`  draws the degree histogram by gender.
4. `compare_runs`      lines up the tables of several runs (seeds / sample sizes) and asks:
                       do the runs agree within their confidence intervals?

TWO IDEAS YOU NEED
------------------
* WEIGHTS. The sample is oversampled on purpose, so each person carries `sampling_weight`
  ("this person stands for that many people in the full data"). Every statistic below is a
  WEIGHTED statistic, so it estimates the value in the full data.
* PERSON-LEVEL BOOTSTRAP. To see how much a number would change with a different sample, we
  re-draw people (with replacement) from the sample many times, recompute the number each time,
  and take the middle 95% of the results. People are the unit that is re-drawn, because a person
  is one independent observation. Each person keeps their own weight.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BREAKDOWNS = ("gender", "region", "gender_x_region")
KEY_COLUMNS = ["measure", "by", "group"]
TABLE_COLUMNS = [*KEY_COLUMNS, "estimate", "ci_low", "ci_high", "n_people", "weighted_n"]


# =============================================================================================
# 1. One simple table: one row per sampled person
# =============================================================================================
def build_frame(
    people: pd.DataFrame, sample: pd.DataFrame, n_facts: pd.DataFrame, columns: dict
) -> pd.DataFrame:
    """Join sample, people table and covariates into the table used by every function below.

    people  : the full table from sampling.load_inputs (one row per person).
    sample  : the sample (needs the id column and `sampling_weight`).
    n_facts : table with the id column and `n_facts` (number of statements about the person).
    columns : the `columns:` block of configs/data/sampling.yaml (names of the columns).

    Returned columns: id, gender, region, occupation, degree, n_facts, has_award, weight.
    """
    c = columns
    keep = [c["id"], c["gender"], c["region"], c["occupation"], c["degree"], c["n_awards"]]
    df = sample[[c["id"], "sampling_weight"]].merge(
        people[keep], on=c["id"], how="left", validate="one_to_one"
    )
    if df[c["gender"]].isna().any():
        raise ValueError("some sampled people are not in the people table")
    df = df.merge(n_facts[[c["id"], "n_facts"]], on=c["id"], how="left", validate="one_to_one")
    if df["n_facts"].isna().any():
        raise ValueError("some sampled people have no n_facts value")
    return pd.DataFrame(
        {
            "id": df[c["id"]].to_numpy(),
            "gender": df[c["gender"]].astype(str).to_numpy(),
            "region": df[c["region"]].astype(str).to_numpy(),
            "occupation": df[c["occupation"]].astype("object").fillna("unknown").astype(str),
            "degree": df[c["degree"]].to_numpy(float),
            "n_facts": df["n_facts"].to_numpy(float),
            "has_award": (df[c["n_awards"]] > 0).to_numpy(),
            "weight": df["sampling_weight"].to_numpy(float),
        }
    )


# =============================================================================================
# 2. The estimation engine
# =============================================================================================
def gap_pairs(df: pd.DataFrame, region_reference: str) -> list[tuple[str, str, str]]:
    """Which pairs of groups are compared: [(breakdown, group_a, group_b), ...].

    gender            female vs male
    region            every region vs the reference region (e.g. Europe, "150")
    gender_x_region   female vs male inside every region
    """
    pairs = []
    genders = set(df["gender"])
    if {"female", "male"} <= genders:
        pairs.append(("gender", "female", "male"))
    regions = sorted(set(df["region"]))
    if region_reference in regions:
        pairs += [("region", r, region_reference) for r in regions if r != region_reference]
    both = set((df["gender"] + "|" + df["region"]).unique())
    for r in regions:
        if f"female|{r}" in both and f"male|{r}" in both:
            pairs.append(("gender_x_region", f"female|{r}", f"male|{r}"))
    return pairs


class DisparityEngine:
    """Computes every number of the table for ANY set of person weights.

    The expensive preparation (sorting people by degree inside each group, etc.) happens once
    in __init__. `evaluate(w)` then recomputes all numbers for new weights `w` quickly, which is
    what the bootstrap needs (it calls it with re-drawn weights hundreds of times).
    """

    def __init__(self, df: pd.DataFrame, region_reference: str = "150"):
        self.n = len(df)
        self.w0 = df["weight"].to_numpy(float)
        self.has = df["has_award"].to_numpy(float)
        self.deg = df["degree"].to_numpy(float)
        self.nf = df["n_facts"].to_numpy(float)
        occ_codes, classes = pd.factorize(df["occupation"], sort=True)
        self.occ = occ_codes.astype(np.int64)
        self.classes = list(classes)
        self.pairs = gap_pairs(df, region_reference)

        # For every breakdown: a number (code) per person for his/her group, and, for the
        # quantiles, the people sorted by (group, value) so a weighted quantile is a cumulative sum.
        raw = {
            "gender": df["gender"],
            "region": df["region"],
            "gender_x_region": df["gender"] + "|" + df["region"],
        }
        self.bd = {}
        for by, labels in raw.items():
            codes, uniques = pd.factorize(labels, sort=True)
            codes = codes.astype(np.int64)
            k = len(uniques)
            counts = np.bincount(codes, minlength=k)
            starts = np.cumsum(counts) - counts
            entry = {"codes": codes, "labels": list(uniques), "K": k, "counts": counts}
            entry["index"] = {lab: i for i, lab in enumerate(entry["labels"])}
            entry["starts"] = starts
            for name, values in (("deg", self.deg), ("nf", self.nf)):
                order = np.lexsort((values, codes))
                entry[f"order_{name}"] = order
                entry[f"sorted_{name}"] = values[order]
            self.bd[by] = entry

        # KS pairs: people of the two groups sorted by degree, and where each distinct value ends
        self.ks = []
        for by, a, b in self.pairs:
            e = self.bd[by]
            codes = e["codes"]
            ia, ib = e["index"][a], e["index"][b]
            idx = np.flatnonzero((codes == ia) | (codes == ib))
            idx = idx[np.argsort(self.deg[idx], kind="stable")]
            d = self.deg[idx]
            last = np.flatnonzero(np.append(d[1:] != d[:-1], True))  # end of each distinct value
            self.ks.append((idx, codes[idx] == ia, last))

        keys: list[tuple[str, str, str]] = []
        meta: list[tuple[int, float]] = []
        self.point = self.evaluate(self.w0, keys, meta)
        self.keys = keys
        self.meta = meta  # (unweighted number of people, weighted number of people) per key

    # ---- helpers ----------------------------------------------------------------------------
    def _quantiles(self, b: dict, name: str, w: np.ndarray, qs) -> np.ndarray:
        """Weighted quantiles of `name` ('deg' or 'nf') inside every group of breakdown `b`.

        A quantile is the smallest value whose cumulative weight share reaches q. Because the
        people are pre-sorted by (group, value), one cumulative sum does all groups at once.
        """
        order, values = b[f"order_{name}"], b[f"sorted_{name}"]
        cum = np.cumsum(w[order])
        out = np.full((b["K"], len(qs)), np.nan)
        for g in range(b["K"]):
            s, c = int(b["starts"][g]), int(b["counts"][g])
            if c == 0:
                continue
            seg = cum[s : s + c]
            base = cum[s - 1] if s > 0 else 0.0
            total = seg[-1] - base
            if total <= 0:
                continue
            idx = np.searchsorted((seg - base) / total, qs, side="left")
            out[g] = values[s + np.minimum(idx, c - 1)]
        return out

    def _ks_statistic(self, k: int, w: np.ndarray) -> float:
        """KS statistic: the largest gap between the two groups' weighted degree distributions."""
        idx, is_a, last = self.ks[k]
        wa, wb = w[idx] * is_a, w[idx] * ~is_a
        sa, sb = wa.sum(), wb.sum()
        if sa <= 0 or sb <= 0:
            return float("nan")
        return float(np.abs(np.cumsum(wa)[last] / sa - np.cumsum(wb)[last] / sb).max())

    # ---- all numbers for one set of weights ---------------------------------------------------
    def evaluate(self, w: np.ndarray, keys: list | None = None, meta: list | None = None):
        """Return the vector of every estimate for weights `w`.

        If `keys` / `meta` lists are given they are filled in the same order (done once).
        """
        vals: list[float] = []
        est: dict[str, dict[str, np.ndarray]] = {}
        totals: dict[str, np.ndarray] = {}
        n_cls = len(self.classes)
        for by in BREAKDOWNS:
            b = self.bd[by]
            codes, k = b["codes"], b["K"]
            tot = np.bincount(codes, weights=w, minlength=k)  # weighted number of people
            inv = np.where(tot > 0, 1.0 / np.where(tot > 0, tot, 1.0), np.nan)
            e: dict[str, np.ndarray] = {}
            e["award_rate"] = np.bincount(codes, weights=w * self.has, minlength=k) * inv
            occ = np.bincount(codes * n_cls + self.occ, weights=w, minlength=k * n_cls)
            occ = occ.reshape(k, n_cls)
            for j, cls in enumerate(self.classes):
                e[f"occupation_rate:{cls}"] = occ[:, j] * inv
            e["degree_mean"] = np.bincount(codes, weights=w * self.deg, minlength=k) * inv
            q = self._quantiles(b, "deg", w, (0.5, 0.9))
            e["degree_median"], e["degree_p90"] = q[:, 0], q[:, 1]
            e["n_facts_mean"] = np.bincount(codes, weights=w * self.nf, minlength=k) * inv
            e["n_facts_median"] = self._quantiles(b, "nf", w, (0.5,))[:, 0]
            est[by], totals[by] = e, tot
            for measure, arr in e.items():
                for g, label in enumerate(b["labels"]):
                    vals.append(arr[g])
                    if keys is not None:
                        keys.append((measure, by, label))
                        meta.append((int(b["counts"][g]), float(tot[g])))
        # gaps and KS for the chosen pairs of groups
        for p, (by, a, bb) in enumerate(self.pairs):
            b = self.bd[by]
            ia, ib = b["index"][a], b["index"][bb]
            n_pair = (min(int(b["counts"][ia]), int(b["counts"][ib])), 0.0)
            w_pair = min(float(totals[by][ia]), float(totals[by][ib]))
            for measure, arr in est[by].items():
                vals.append(arr[ia] - arr[ib])  # signed gap: group A minus group B
                if keys is not None:
                    keys.append((f"gap:{measure}", by, f"{a} - {bb}"))
                    meta.append((n_pair[0], w_pair))
            vals.append(self._ks_statistic(p, w))
            if keys is not None:
                keys.append(("ks_degree", by, f"{a} vs {bb}"))
                meta.append((n_pair[0], w_pair))
        return np.asarray(vals, dtype=float)


def disparity_table(
    df: pd.DataFrame,
    region_reference: str = "150",
    n_boot: int = 1000,
    boot_seed: int = 2026,
    ci: float = 0.95,
) -> pd.DataFrame:
    """The data disparity table: every number with a person-level bootstrap CI.

    Columns: measure, by, group, estimate, ci_low, ci_high, n_people (people in the sample),
    weighted_n (people they stand for in the full data).
    Measures: award_rate, occupation_rate:<class>, degree_mean, degree_median, degree_p90,
    n_facts_mean, n_facts_median; gap:<measure> (group A minus group B); ks_degree.

    Bootstrap: draw n people with replacement `n_boot` times (each person keeps his or her
    weight), recompute everything, and report the middle `ci` share of the results.
    """
    engine = DisparityEngine(df, region_reference)
    rng = np.random.default_rng(boot_seed)
    reps = np.empty((n_boot, len(engine.point)))
    for b in range(n_boot):
        # how many times each person was drawn this round (most 0, 1 or 2)
        draws = np.bincount(rng.integers(0, engine.n, engine.n), minlength=engine.n)
        reps[b] = engine.evaluate(engine.w0 * draws)
    alpha = (1 - ci) / 2 * 100
    with np.errstate(all="ignore"):
        lo, hi = np.nanpercentile(reps, [alpha, 100 - alpha], axis=0)
    key_df = pd.DataFrame(engine.keys, columns=KEY_COLUMNS)
    key_df["estimate"], key_df["ci_low"], key_df["ci_high"] = engine.point, lo, hi
    key_df["n_people"] = [m[0] for m in engine.meta]
    key_df["weighted_n"] = [m[1] for m in engine.meta]
    return key_df[TABLE_COLUMNS]


# =============================================================================================
# 3. The degree histogram (3.2: "a histogram figure")
# =============================================================================================
def degree_histogram(df: pd.DataFrame, path, genders=("female", "male"), n_bins: int = 40) -> None:
    """Weighted degree histogram by gender (share of each gender per degree bin, log x-axis)."""
    import matplotlib

    matplotlib.use("Agg")  # draw to a file, no window
    import matplotlib.pyplot as plt

    top = max(2.0, df["degree"].max())
    edges = np.unique(np.concatenate([[0], np.logspace(0, np.log10(top + 1), n_bins)]))
    fig, ax = plt.subplots(figsize=(7, 4))
    for g in genders:
        d = df[df["gender"] == g]
        if len(d) == 0:
            continue
        counts, _ = np.histogram(d["degree"], bins=edges, weights=d["weight"])
        share = counts / counts.sum()
        ax.stairs(share, np.maximum(edges, 0.5), label=f"{g} (n={len(d):,})")
    ax.set_xscale("log")
    ax.set_xlabel("degree (number of edges, without award edges)")
    ax.set_ylabel("share of the group's people")
    ax.set_title("Degree distribution by gender (weighted sample)")
    ax.legend()
    fig.tight_layout()
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# =============================================================================================
# 4. Robustness: do runs with different seeds / sample sizes agree?
# =============================================================================================
def compare_runs(tables: dict[str, pd.DataFrame], meta: pd.DataFrame) -> pd.DataFrame:
    """Line up the disparity tables of several runs, one row per (measure, by, group).

    tables : {run name: table from disparity_table}
    meta   : one row per run with columns run, seed, size.

    For every number the output says:
      all_cis_overlap   True if the 95% CIs of ALL runs share a common stretch (the hypothesis:
                        "the numbers do not depend on which sample we draw").
      range             largest estimate minus smallest estimate over all runs.
      est_mean_<size>   mean over the seeds of that sample size, and est_sd_<size> its
                        standard deviation across seeds (the seed-to-seed variation).
      size_diff         mean of the largest size minus mean of the smallest size.
      size_within_seed_sd  True if |size_diff| is not larger than the seed-to-seed variation
                        (protocol: a difference smaller than that counts as "no difference").
      in_all_runs       False if the group is missing in some run (then it is not summarised).
    """
    long = pd.concat(
        [t.assign(run=name) for name, t in tables.items()], ignore_index=True
    ).merge(meta, on="run")
    # a group that is missing or empty in some run has no estimate there: leave it out
    long = long.dropna(subset=["estimate", "ci_low", "ci_high"])
    g = long.groupby(KEY_COLUMNS, sort=False)
    out = g.agg(
        n_runs=("estimate", "size"),
        est_min=("estimate", "min"),
        est_max=("estimate", "max"),
        ci_low_max=("ci_low", "max"),
        ci_high_min=("ci_high", "min"),
    ).reset_index()
    out["range"] = out["est_max"] - out["est_min"]
    out["all_cis_overlap"] = out["ci_low_max"] <= out["ci_high_min"]
    sizes = sorted(meta["size"].unique())
    per_size = long.groupby([*KEY_COLUMNS, "size"], sort=False)["estimate"].agg(["mean", "std"])
    for s in sizes:
        part = per_size.xs(s, level="size")
        part.columns = [f"est_mean_{s}", f"est_sd_{s}"]
        out = out.merge(part.reset_index(), on=KEY_COLUMNS, how="left")
    if len(sizes) >= 2:
        small, big = sizes[0], sizes[-1]
        out["size_diff"] = out[f"est_mean_{big}"] - out[f"est_mean_{small}"]
        seed_sd = out[[f"est_sd_{s}" for s in sizes]].max(axis=1)
        out["size_within_seed_sd"] = out["size_diff"].abs() <= seed_sd + 1e-9
    out["in_all_runs"] = out["n_runs"] == len(tables)
    out["is_gap"] = out["measure"].str.startswith(("gap:", "ks_"))
    return out


def summarize_comparison(cmp: pd.DataFrame) -> dict:
    """Short facts for the report: how many numbers agree, and which ones do not."""
    res = {}
    for name, part in (("gaps_and_ks", cmp[cmp["is_gap"]]), ("levels", cmp[~cmp["is_gap"]])):
        part = part[part["in_all_runs"]]  # only numbers that exist in every run
        bad = part[~part["all_cis_overlap"]]
        res[name] = {
            "numbers": len(part),
            "all_cis_overlap": int(part["all_cis_overlap"].sum()),
            "share_overlap": float(part["all_cis_overlap"].mean()) if len(part) else float("nan"),
            "not_overlapping": bad[KEY_COLUMNS].astype(str).agg(" / ".join, axis=1).tolist()
            if len(bad)
            else [],
        }
    return res