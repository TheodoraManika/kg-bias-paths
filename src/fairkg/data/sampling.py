"""Stratified sampling and standardized mean-difference utilities.

Strata = gender x region x degree decile x birth decade x broad occupation.

Inputs
------
The script 02 people table and the script 03 covariates table are joined on the id
column (`prepare_people`). People with `attrs_missing` are dropped (same rule as the
script 02 audit). Each person gets ONE region label: "no_region" if none, the M49 code if
exactly one distinct region, "multiple" otherwise.

Merge rule for empty / tiny strata
----------------------------------
Counts are taken on the FULL people table. A person is placed at the finest level
whose stratum (among people not yet placed) has at least `min_stratum_size` people.
Levels, finest to coarsest (each level keeps gender and region):

    L0  gender | region | decile | decade | occupation
    L1  decade   -> 50-year era
    L2  decile   -> low / mid / high band
    L3  drop occupation
    L4  drop era
    L5  gender | region
    L6  leftover people pooled per gender as "<gender>|merged_region"

Gender and region are coarsened last because they define the fairness groups.
Strata never straddle groups, so group sizes in the sample are exactly controllable.
Empty strata simply do not exist (they are never created). Every stratum label starts
with its level ("L2:...") so the merge level of each person is auditable.

Modes
-----
proportional : same sampling fraction in every stratum.
oversample   : every gender x region group gets at least `oversample.min_group_size`
               people (capped at its size); the rest of the budget is shared
               proportionally. Inside a group, strata are sampled proportionally.

Keeping award holders
---------------------
With `keep_award_holders: true`, every person with n_awards > 0 is kept (weight 1) and
only the other people are subsampled to fill the remaining budget, using the mode above.
The group floor of the oversample mode then counts holders + non-holders. This
maximises the number of award edges (test queries) per group. `has_award` is used for
sampling only; every analysis must use `sampling_weight` and must never control for it.

Weights
-------
In ALL modes `sampling_weight` = N_cell / n_sampled_in_cell is stored per person
(the inverse inclusion probability; a cell is a stratum, split into holders and
non-holders when award holders are kept). Weighted statistics on the sample then estimate
full-population statistics. Strata that receive no draw are counted in the report.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

MODES = ("proportional", "oversample")
UNKNOWN = "unknown"

# each level lists the feature columns used in the stratum key (see module docstring).
LEVELS: list[list[str]] = [
    ["gender", "region", "decile", "decade", "occ"],
    ["gender", "region", "decile", "era", "occ"],
    ["gender", "region", "band", "era", "occ"],
    ["gender", "region", "band", "era"],
    ["gender", "region", "band"],
    ["gender", "region"],
]


def load_config(path: str | Path = "configs/data/sampling.yaml") -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if cfg["mode"] not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {cfg['mode']!r}")
    return cfg


# input tables
def one_region(regions) -> str:
    """Collapse a person's list of region codes into one label."""
    r = list(regions) if hasattr(regions, "__len__") else []
    if len(r) == 0:
        return "no_region"
    if len(set(r)) == 1:
        return str(r[0])
    return "multiple"


def prepare_people(people: pd.DataFrame, cov: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Drop attrs_missing, derive the single region label, join covariates on the id."""
    c = cfg["columns"]
    if cfg.get("inputs", {}).get("drop_attrs_missing", True) and "attrs_missing" in people:
        people = people.loc[~people["attrs_missing"]]
    people = people.copy()
    people[c["region"]] = people[c["region_list"]].map(one_region)

    wanted = [col for col in (c["degree"], c["n_awards"]) if col not in people.columns]
    out = people.merge(cov[[c["id"], *wanted]], on=c["id"], how="inner", validate="one_to_one")
    if len(out) < len(people):
        print(f"warning: {len(people) - len(out)} people have no covariates row and were dropped")
    return out.reset_index(drop=True)


# features
def build_features(people: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Return the string/int features used to build strata (index = people.index)."""
    c = cfg["columns"]
    q = int(cfg["degree_bins"])

    def as_str(col: str) -> pd.Series:
        return people[col].astype("object").where(people[col].notna(), UNKNOWN).astype(str)

    # degree decile on the full table; rank(first) breaks ties so bins are equal-sized.
    decile = pd.qcut(people[c["degree"]].rank(method="first"), q=q, labels=False) + 1
    pos = (decile - 1) / q
    band = np.select([pos < 0.3, pos < 0.7], ["low", "mid"], default="high")

    decade = pd.to_numeric(people[c["birth_decade"]], errors="coerce")
    era = (decade // 50 * 50).astype("Int64").astype("string").fillna(UNKNOWN)
    decade_s = decade.astype("Int64").astype("string").fillna(UNKNOWN)

    return pd.DataFrame(
        {
            "gender": as_str(c["gender"]),
            "region": as_str(c["region"]),
            "decile": decile.astype(int).astype(str),
            "band": band,
            "decade": decade_s.astype(str),
            "era": era.astype(str),
            "occ": as_str(c["occupation"]),
        },
        index=people.index,
    )


def assign_strata(people: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Give every person a `stratum`, a fairness `group` (gender|region) and a merge `level`."""
    f = build_features(people, cfg)
    min_size = int(cfg["min_stratum_size"])
    n = len(f)
    stratum = np.empty(n, dtype=object)
    level = np.full(n, -1, dtype=int)
    todo = np.ones(n, dtype=bool)

    for lvl, cols in enumerate(LEVELS):
        if not todo.any():
            break
        sub = f.loc[todo, cols]
        key = sub[cols[0]]
        for col in cols[1:]:
            key = key + "|" + sub[col]
        counts = key.map(key.value_counts())
        ok = (counts >= min_size).to_numpy()
        pos = np.flatnonzero(todo)[ok]
        stratum[pos] = f"L{lvl}:" + key.to_numpy()[ok]
        level[pos] = lvl
        todo[pos] = False

    # L6: leftovers pooled per gender (region merged).
    last = len(LEVELS)
    pos = np.flatnonzero(todo)
    stratum[pos] = [f"L{last}:{g}|merged_region" for g in f["gender"].to_numpy()[pos]]
    level[pos] = last

    group = (f["gender"] + "|" + f["region"]).to_numpy(dtype=object)
    group[pos] = [f"{g}|merged_region" for g in f["gender"].to_numpy()[pos]]
    return pd.DataFrame(
        {"stratum": stratum, "group": group, "merge_level": level}, index=people.index
    )


# allocation
def _allocate(sizes, n: int, min_each: int = 0) -> np.ndarray:
    """Split n draws across units of given sizes, proportionally, capped at size.

    Gives each unit `min_each` first (if the budget allows), then shares the rest
    proportionally to size with largest-remainder rounding.
    """
    sizes = np.asarray(sizes, dtype=np.int64)
    n = int(min(max(n, 0), sizes.sum()))
    alloc = np.zeros(len(sizes), dtype=np.int64)
    base = np.minimum(sizes, min_each)
    if base.sum() <= n:
        alloc = base.copy()
    remaining = n - int(alloc.sum())
    while remaining > 0:
        room = sizes - alloc
        open_ = room > 0
        if not open_.any():
            break
        w = sizes * open_
        ideal = w / w.sum() * remaining
        step = np.minimum(np.floor(ideal).astype(np.int64), room)
        if step.sum() == 0:  # fewer left than units: hand out one each, largest weight first
            order = np.argsort(-(ideal + 1e-9 * w))
            order = [i for i in order if open_[i]][:remaining]
            step = np.zeros_like(alloc)
            step[order] = 1
        alloc += step
        remaining -= int(step.sum())
    return alloc


def _group_targets(group_sizes, n_total: int, floor) -> np.ndarray:
    """Per-group sample sizes: at least `floor` (scalar or per-group array, capped at the
    group size), the rest shared proportionally."""
    N = np.asarray(group_sizes, dtype=np.int64)
    if len(N) == 0:
        return N
    n_total = int(min(max(n_total, 0), N.sum()))
    floors = np.minimum(N, np.asarray(floor, dtype=np.int64))
    if (
        floors.sum() >= n_total
    ):  # budget too small for the floors: share it proportionally to floors
        return _allocate(floors, n_total)
    raised = np.zeros(len(N), dtype=bool)
    while True:
        budget = n_total - floors[raised].sum()
        rest = ~raised
        if not rest.any():
            break
        prop = N[rest] / N[rest].sum() * budget
        newly = np.zeros(len(N), dtype=bool)
        newly[np.flatnonzero(rest)[prop < floors[rest]]] = True
        if not newly.any():
            break
        raised |= newly
    out = np.zeros(len(N), dtype=np.int64)
    out[raised] = floors[raised]
    if (~raised).any():
        out[~raised] = _allocate(N[~raised], n_total - floors[raised].sum())
    return out


# sampling
def draw_sample(people: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Draw the sample. Returns (sample, report).

    sample columns: <id>, stratum, group, merge_level, [has_award], sampling_weight
    """
    c = cfg["columns"]
    id_col = c["id"]
    mode = cfg["mode"]
    min_each = int(cfg.get("min_per_stratum", 1))
    keep_awards = bool(cfg.get("keep_award_holders", False))
    rng = np.random.default_rng(int(cfg["seed"]))

    s = assign_strata(people, cfg)
    n_awards_col = c.get("n_awards")
    has_award = (people[n_awards_col] > 0).to_numpy() if n_awards_col in people else None
    if keep_awards and has_award is None:
        raise KeyError(f"keep_award_holders needs the column {n_awards_col!r} in the people table")
    holder = has_award if keep_awards else np.zeros(len(s), dtype=bool)

    n_total = min(int(cfg["sample_size"]), len(s))
    n_holders = int(holder.sum())
    if n_holders > n_total:
        raise ValueError(
            f"sample_size {n_total} is smaller than the {n_holders} award holders to keep"
        )
    budget = n_total - n_holders  # how many non-holders (or everyone, if not keeping) to draw

    pool_pos = np.flatnonzero(~holder)  # people that are subsampled
    pool = s.iloc[pool_pos]
    sizes = pool.groupby("stratum").size().sort_index()
    strata_group = pool.groupby("stratum")["group"].first().reindex(sizes.index)

    if mode == "proportional":
        alloc = _allocate(sizes.to_numpy(), budget, min_each)
    elif mode == "oversample":
        gsizes = pool.groupby("group").size().sort_index()
        holders_g = s.iloc[np.flatnonzero(holder)].groupby("group").size()
        holders_g = holders_g.reindex(gsizes.index, fill_value=0).to_numpy()
        floor = np.maximum(0, int(cfg["oversample"]["min_group_size"]) - holders_g)
        targets = _group_targets(gsizes.to_numpy(), budget, floor)
        alloc = np.zeros(len(sizes), dtype=np.int64)
        for g, t in zip(gsizes.index, targets):
            pos = np.flatnonzero(strata_group.to_numpy() == g)
            alloc[pos] = _allocate(sizes.to_numpy()[pos], t, min_each)
    else:
        raise ValueError(f"unknown mode {mode!r}")

    n_s = pd.Series(alloc, index=sizes.index)
    # random rank inside each stratum; keep the first n_s ranks (without replacement)
    rank = pd.Series(rng.random(len(pool))).groupby(pool["stratum"].to_numpy()).rank(method="first")
    keep_pool = rank.to_numpy() <= pool["stratum"].map(n_s).to_numpy()
    keep = holder.copy()
    keep[pool_pos[keep_pool]] = True

    out = s.iloc[np.flatnonzero(keep)].copy()
    out.insert(0, id_col, people[id_col].to_numpy()[keep])
    if has_award is not None:
        out["has_award"] = has_award[keep]
    ratio = sizes / n_s.replace(0, np.nan)
    weight = out["stratum"].map(ratio).to_numpy(dtype=float, copy=True)
    weight[holder[keep]] = 1.0  # kept award holders stand only for themselves
    out["sampling_weight"] = weight

    group_tbl = pd.DataFrame({"N": s.groupby("group").size(), "n": out.groupby("group").size()})
    group_tbl = group_tbl.fillna(0).astype(int)
    group_tbl["mean_weight"] = out.groupby("group")["sampling_weight"].mean()
    if has_award is not None:
        group_tbl["award_holders_in_sample"] = out.groupby("group")["has_award"].sum().astype(int)
    report = {
        "mode": mode,
        "seed": int(cfg["seed"]),
        "keep_award_holders": keep_awards,
        "n_population": len(s),
        "n_sampled": len(out),
        "n_award_holders_kept": n_holders,
        "n_strata": len(sizes),
        "strata_without_draw": int((n_s == 0).sum()),
        "weighted_total": float(out["sampling_weight"].sum()),
        "people_per_merge_level": s["merge_level"].value_counts().sort_index().to_dict(),
        "groups": group_tbl,
    }
    return out.reset_index(drop=True), report


def output_path(cfg: dict, n: int) -> Path:
    o = cfg["output"]
    tag = "_awardkept" if cfg.get("keep_award_holders") else ""
    return Path(o["dir"]) / o["name"].format(mode=cfg["mode"], seed=cfg["seed"], n=n, tag=tag)


def load_inputs(cfg: dict) -> pd.DataFrame:
    """Read the people and covariates parquet files (only needed columns) and join them."""
    c = cfg["columns"]
    p_cols = [
        c["id"],
        c["gender"],
        c["region_list"],
        c["birth_decade"],
        c["occupation"],
        "attrs_missing",
    ]
    people = pd.read_parquet(cfg["inputs"]["people"], columns=list(dict.fromkeys(p_cols)))
    cov = pd.read_parquet(
        cfg["inputs"]["covariates"], columns=[c["id"], c["degree"], c["n_awards"]]
    )
    return prepare_people(people, cov, cfg)


def run(config_path: str | Path = "configs/data/sampling.yaml"):
    """Load, join, sample, save parquet (never overwrite). Returns (sample, report, path)."""
    cfg = load_config(config_path)
    people = load_inputs(cfg)
    sample, report = draw_sample(people, cfg)
    path = output_path(cfg, len(sample))
    if path.exists():
        raise FileExistsError(f"{path} exists; change a setting (new name) instead of overwriting")
    path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(path, index=False)
    return sample, report, path

# ---- sample vs full graph (issue #23) ------------------------------------------------------
#
# QUESTION THIS ANSWERS: "does the sample look like the full set of people?"
#
# WHY THE WEIGHTS MATTER: in oversample mode the sample has MORE women and more people from small
# regions than the full data, on purpose. So the plain (unweighted) shares of the sample are
# supposed to differ from the full data. Every person carries `sampling_weight` (how many people
# in the full data that sampled person stands for). Counting each person that many times should
# bring the shares back to the full-data values. So the table shows both:
#     sample_weighted   -> what we use in analyses; must match the full data (the check)
#     sample_unweighted -> the raw sample; may differ by design
#
# SMD (standardised mean difference) = how far apart two averages are, measured in units of the
# spread of the data. 0 = identical. Rule of thumb used in this project: below 0.1 is "the same".

COMPARE_QUANTILES = (0.10, 0.50, 0.90, 0.99)  # degree quantiles that are reported
COMPARE_SMD_LIMIT = 0.1  # every checked covariate must be below this
COMPARE_MIN_LEVEL_SHARE = 0.005  # categories rarer than 0.5% are listed but not checked (noise)
COMPARE_COLUMNS = [
    "section",  # category_share | numeric_mean | degree_quantile | award_rate
    "by",  # what the rows are split by: all | gender | region
    "group",  # the gender / region value (or "all")
    "covariate",
    "level",  # the category (for category_share rows)
    "stat",  # share | mean | q10 | q50 | q90 | q99 | rate
    "full",  # value on the full data (every person once)
    "sample_weighted",  # value on the sample, each person counted `sampling_weight` times
    "sample_unweighted",  # value on the raw sample
    "smd_weighted",
    "smd_unweighted",
    "checked",  # True if this row counts for the |SMD| < limit rule
    "status",  # ok | EXCEPTION | listed
    "note",  # explanation of every row that is not simply "ok"
]


def _weighted_quantiles(values, weights, qs) -> list[float]:
    """Quantiles when each value counts `weights` times (smallest value whose share >= q).

    The full data and the sample use this SAME function, so the numbers are comparable.
    """
    x = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    keep = ~np.isnan(x)  # missing values are ignored
    x, w = x[keep], w[keep]
    if len(x) == 0:
        return [float("nan")] * len(qs)
    order = np.argsort(x, kind="stable")
    x, w = x[order], w[order]
    share_so_far = np.cumsum(w) / w.sum()  # share of (weighted) people at or below each value
    idx = np.searchsorted(share_so_far, np.asarray(qs), side="left")
    return [float(v) for v in x[np.minimum(idx, len(x) - 1)]]


def _smd_of_shares(p_sample: float, p_full: float) -> float:
    """SMD of a yes/no indicator (e.g. "is female"), from the two shares."""
    denom = np.sqrt((p_sample * (1 - p_sample) + p_full * (1 - p_full)) / 2)
    return 0.0 if denom == 0 else float((p_sample - p_full) / denom)


def _smd_of_means(mean: float, var: float, mean_full: float, var_full: float) -> float:
    """SMD of a numeric covariate, from the two means and the two variances."""
    spread = np.sqrt((var + var_full) / 2)
    return 0.0 if spread == 0 or np.isnan(spread) else float((mean - mean_full) / spread)


def _weighted_mean_var(values, weights) -> tuple[float, float]:
    """Weighted mean and variance, ignoring missing values."""
    x = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    keep = ~np.isnan(x)
    x, w = x[keep], w[keep]
    if len(x) == 0 or w.sum() == 0:
        return float("nan"), float("nan")
    mean = float((w * x).sum() / w.sum())
    var = float((w * (x - mean) ** 2).sum() / w.sum())
    return mean, var


def _comparison_frame(people: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One row per person with the covariates that are compared (same labels as the strata)."""
    c = cfg["columns"]
    f = build_features(people, cfg)  # gender, region, decile, era, occupation as text labels
    return pd.DataFrame(
        {
            "id": people[c["id"]].to_numpy(),
            "gender": f["gender"].to_numpy(),
            "region": f["region"].to_numpy(),
            "degree_decile": f["decile"].to_numpy(),
            "birth_era": f["era"].to_numpy(),
            "occupation": f["occ"].to_numpy(),
            "degree": pd.to_numeric(people[c["degree"]], errors="coerce").to_numpy(float),
            "birth_decade": pd.to_numeric(people[c["birth_decade"]], errors="coerce").to_numpy(
                float
            ),
            "has_award": (people[c["n_awards"]] > 0).to_numpy(),
        }
    )


def compare_sample_to_full(
    people: pd.DataFrame,
    sample: pd.DataFrame,
    cfg: dict,
    smd_limit: float = COMPARE_SMD_LIMIT,
    min_level_share: float = COMPARE_MIN_LEVEL_SHARE,
) -> pd.DataFrame:
    """Compare the sample with the full people table. Returns one tidy table.

    people : the FULL table from `load_inputs` / `prepare_people` (every person once).
    sample : the sample from `draw_sample` (needs the id column and `sampling_weight`).

    The table has four kinds of rows (column `section`):
      category_share  share of people in every gender / region / degree decile / birth era /
                      occupation category, with the SMD.
      numeric_mean    mean degree and mean birth decade, with the SMD.
      degree_quantile degree quantiles 10 / 50 / 90 / 99, overall and by gender and by region.
      award_rate      share of people with at least one award, overall and by gender and region.
    A row counts for the rule "|SMD| < limit" (`checked` = True) when it is a category share or
    a mean and the category holds at least `min_level_share` of all people. The decision uses the
    WEIGHTED sample. Rows that fail get status EXCEPTION and a note; they must be explained in
    the report.
    """
    c = cfg["columns"]
    full = _comparison_frame(people, cfg)
    weights = sample[[c["id"], "sampling_weight"]].rename(columns={c["id"]: "id"})
    # keep only the sampled people (with their covariates) and attach their weight
    smp = full.merge(weights, on="id", how="inner", validate="one_to_one")
    if len(smp) != len(sample):
        raise ValueError(
            f"{len(sample) - len(smp)} sampled people are not in the full table; "
            "was the sample drawn from the same people table?"
        )
    w = smp["sampling_weight"].to_numpy(float)  # weighted sample: person counts `w` times
    u = np.ones(len(smp))  # raw sample: every person counts once
    rows: list[dict] = []

    def add(section, by, group, covariate, level, stat, v_full, v_w, v_u, smd_w, smd_u, checked):
        rows.append(
            dict(
                section=section, by=by, group=group, covariate=covariate, level=level, stat=stat,
                full=v_full, sample_weighted=v_w, sample_unweighted=v_u,
                smd_weighted=smd_w, smd_unweighted=smd_u, checked=checked,
            )
        )

    # --- 1. category shares (+ SMD of "is in this category") ---------------------------------
    for col in ("gender", "region", "degree_decile", "birth_era", "occupation"):
        p_full = full[col].value_counts(normalize=True)
        # weighted share = (sum of weights in the category) / (sum of all weights)
        p_w = (pd.Series(w).groupby(smp[col].to_numpy()).sum() / w.sum()).reindex(
            p_full.index, fill_value=0.0
        )
        p_u = smp[col].value_counts(normalize=True).reindex(p_full.index, fill_value=0.0)
        for level in p_full.index:
            add(
                "category_share", "all", "all", col, level, "share",
                float(p_full[level]), float(p_w[level]), float(p_u[level]),
                _smd_of_shares(float(p_w[level]), float(p_full[level])),
                _smd_of_shares(float(p_u[level]), float(p_full[level])),
                bool(p_full[level] >= min_level_share),
            )

    # --- 2. numeric means (+ SMD) -------------------------------------------------------------
    for col in ("degree", "birth_decade"):
        m_f, v_f = _weighted_mean_var(full[col], np.ones(len(full)))
        m_w, v_w = _weighted_mean_var(smp[col], w)
        m_u, v_u = _weighted_mean_var(smp[col], u)
        add(
            "numeric_mean", "all", "all", col, "", "mean", m_f, m_w, m_u,
            _smd_of_means(m_w, v_w, m_f, v_f), _smd_of_means(m_u, v_u, m_f, v_f), True,
        )

    # --- 3 + 4. degree quantiles and award rate: overall, by gender, by region ------------------
    splits = [("all", None)] + [(by, by) for by in ("gender", "region")]
    for by, col in splits:
        levels = ["all"] if col is None else sorted(full[col].unique())
        for level in levels:
            in_full = np.ones(len(full), bool) if col is None else (full[col] == level).to_numpy()
            in_smp = np.ones(len(smp), bool) if col is None else (smp[col] == level).to_numpy()
            deg_full = full.loc[in_full, "degree"]
            deg_smp = smp.loc[in_smp, "degree"]
            q_f = _weighted_quantiles(deg_full, np.ones(len(deg_full)), COMPARE_QUANTILES)
            q_w = _weighted_quantiles(deg_smp, w[in_smp], COMPARE_QUANTILES)
            q_u = _weighted_quantiles(deg_smp, u[in_smp], COMPARE_QUANTILES)
            for q, a, b, d in zip(COMPARE_QUANTILES, q_f, q_w, q_u):
                stat = f"q{round(q * 100)}"
                add(
                    "degree_quantile", by, level, "degree", "", stat, a, b, d, np.nan, np.nan, False
                )
            # award rate = share of people with at least one award
            award_full = full.loc[in_full, "has_award"].to_numpy(float)
            award_smp = smp.loc[in_smp, "has_award"].to_numpy(float)
            r_f = float(award_full.mean())
            r_w = float((w[in_smp] * award_smp).sum() / w[in_smp].sum())
            r_u = float(award_smp.mean())
            add(
                "award_rate", by, level, "has_award", "", "rate", r_f, r_w, r_u,
                _smd_of_shares(r_w, r_f), _smd_of_shares(r_u, r_f), False,
            )

    table = pd.DataFrame(rows)

    # --- 5. decide: ok / EXCEPTION / listed, and write a note for every row that is not "ok" ---
    ok = table["smd_weighted"].abs() < smd_limit
    table["status"] = np.where(~table["checked"], "listed", np.where(ok, "ok", "EXCEPTION"))
    notes = np.full(len(table), "", dtype=object)
    raw_differs = table["checked"] & ok & (table["smd_unweighted"].abs() >= smd_limit)
    notes[raw_differs.to_numpy()] = (
        "raw sample differs by design (oversampling / kept award holders); "
        "the weighted sample matches the full data"
    )
    notes[(table["status"] == "EXCEPTION").to_numpy()] = (
        "weighted SMD is not below the limit: explain in the report"
    )
    rare = (table["section"] == "category_share") & ~table["checked"]
    notes[rare.to_numpy()] = (
        f"rare category (< {min_level_share:.1%} of people): listed, not checked"
    )
    notes[(table["section"] == "award_rate").to_numpy()] = (
        "reported for comparison; the weighted rate should equal the full rate"
    )
    notes[(table["section"] == "degree_quantile").to_numpy()] = (
        "reported side by side; no SMD for quantiles"
    )
    table["note"] = notes
    return table[COMPARE_COLUMNS]


def write_sample_vs_full(
    table: pd.DataFrame, path: str | Path = "reports/tables/sample_vs_full.csv"
) -> Path:
    """Save the comparison table as CSV (creates the folder; overwrites the old table)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.round(6).to_csv(path, index=False)
    return path


def run_comparison(
    config_path: str | Path = "configs/data/sampling.yaml",
    sample_path: str | Path | None = None,
    out_path: str | Path = "reports/tables/sample_vs_full.csv",
) -> pd.DataFrame:
    """Load the full people table and the saved sample, compare them, write the CSV.

    sample_path: the sample parquet written by `run()`. If None, the one file that matches the
                 name pattern in the config is used (an error if there are none or several).
    Prints a short summary and returns the table.
    """
    cfg = load_config(config_path)
    if sample_path is None:
        pattern = output_path(cfg, "*").name  # the file name with n replaced by *
        found = sorted(Path(cfg["output"]["dir"]).glob(pattern))
        if len(found) != 1:
            raise FileNotFoundError(
                f"expected exactly one sample matching {pattern}, found {len(found)}; "
                "pass sample_path=... explicitly"
            )
        sample_path = found[0]
    people = load_inputs(cfg)  # the full table (every person once)
    sample = pd.read_parquet(sample_path)
    table = compare_sample_to_full(people, sample, cfg)
    path = write_sample_vs_full(table, out_path)

    checked = table[table["checked"]]
    bad = checked[checked["status"] == "EXCEPTION"]
    print(f"compared {Path(sample_path).name} with {len(people):,} people -> {path}")
    largest = checked["smd_weighted"].abs().max()
    print(f"checked rows: {len(checked)}; largest weighted |SMD|: {largest:.4f}")
    print(f"exceptions (weighted |SMD| >= {COMPARE_SMD_LIMIT}): {len(bad)}")
    if len(bad):
        cols = ["covariate", "level", "full", "sample_weighted", "smd_weighted"]
        print(bad[cols].to_string(index=False))
    return table

if __name__ == "__main__":
    smp, rep, p = run()
    print(f"saved {p}")
    for k, v in rep.items():
        print(f"{k}:\n{v}" if k == "groups" else f"{k}: {v}")
