"""Group-size audit (issue #29): how many people are in each group, and which groups
can be compared directly?

The script scripts/05_data_audit.py calls this.

WHAT THIS MODULE DOES
  1. `build_audit_frame`   puts one row per person into one table: gender value, regions,
                           number of awards, and (if the person was sampled) the sampling weight.
  2. `group_sizes_table`   counts people per P21 value, per region and per gender x region group,
                           once for the FULL graph and once for the SAMPLE (weighted).
  3. `gender_qid_rows`     adds one row per exact P21 value (non-binary, trans woman, ...) taken
                           from the table that script 02 already wrote.
  4. `decision_table`      applies the ">= 200 test triples" rule to the frozen split and says,
                           for every group, "compare_directly" or "descriptive_only", and why.
  5. `decision_markdown`   turns the decision table into a short text you can paste in your report.
  6. `run_audit`           does 1-5 in one call (the script only reads and writes files).

Vocabulary used below
  * "eligible" people   = people who have attributes in the 2026 Wikidata snapshot (attrs_missing
                          is False). Only they can be sampled, so the full graph and the sample
                          describe the same kind of person.
  * weight              = how many people of the full graph one sampled person stands for
                          (`sampling_weight`). Counts "per sample" are summed weights.
  * test triple         = one held-out (person, P166, award) fact in the frozen test split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GENDER_ORDER = ["female", "male", "multi_valued", "other_value", "missing"]

# the columns of reports/tables/group_sizes.csv
TABLE_COLUMNS = [
    "scope", "by", "group",
    "people_n",                # people counted (for the sample: how many sampled people)
    "people_weighted",         # people they stand for (full graph: same as people_n)
    "share_of_people",         # people_weighted / all eligible people of that scope
    "award_holders_n", "award_holders_weighted", "award_rate",
    "p166_facts_weighted",     # distinct P166 awards (from the covariates), weighted
    "approx_test_triples",     # test_fraction x P166 facts, only for full-graph gender x region
    "note",
]  # fmt: skip

DECISION_COLUMNS = [
    "level", "group", "gender", "region",
    "pool_triples", "train_triples", "val_triples", "test_triples", "min_required",
    "decision", "reason", "split_status", "agrees_with_split",
    "people_full", "people_sample_weighted", "award_holders_full",
]  # fmt: skip

DIRECT = "compare_directly"
DESCRIPTIVE = "descriptive_only"


# 1. one table with one row per person
def one_region(regions) -> str:
    """One label per person. Same rule as sampling.one_region and the split builder:
    no region -> "no_region"; exactly one distinct region -> its code; several -> "multiple"."""
    r = list(regions) if hasattr(regions, "__len__") else []
    if len(r) == 0:
        return "no_region"
    if len(set(r)) == 1:
        return str(r[0])
    return "multiple"


def distinct_regions(regions) -> list[str]:
    """All distinct regions of a person (multi-membership); ["no_region"] if there is none."""
    r = list(dict.fromkeys(str(x) for x in regions)) if hasattr(regions, "__len__") else []
    return r or ["no_region"]


def build_audit_frame(people, cov, sample, cols) -> pd.DataFrame:
    """One row per person (ALL humans, including those without attributes).

    people : people table (script 02): id, gender_status, regions (list), attrs_missing
    cov    : covariates (script 03): id, n_awards
    sample : the stratified sample: id, sampling_weight
    cols   : column names, e.g. {"id": "id", "gender": "gender_status",
                                 "region_list": "regions", "n_awards": "n_awards"}

    Result columns: id, gender, region_list, attrs_missing, n_awards, region (one label),
    has_award, sampling_weight (NaN if not sampled), in_sample.
    """
    idc, gc, rc, nc = cols["id"], cols["gender"], cols["region_list"], cols["n_awards"]
    p = people[[idc, gc, rc, "attrs_missing"]].rename(
        columns={idc: "id", gc: "gender", rc: "region_list"}
    )
    if not p["id"].is_unique:
        raise ValueError("the people table has duplicate ids")
    c = cov[[idc, nc]].rename(columns={idc: "id", nc: "n_awards"})
    df = p.merge(c, on="id", how="left", validate="one_to_one")
    df["attrs_missing"] = df["attrs_missing"].astype(bool)

    # people without a covariates row: harmless for people without attributes (they are not
    # counted in any group), but an error for everybody else
    no_cov = df["n_awards"].isna()
    if (no_cov & ~df["attrs_missing"]).any():
        raise ValueError(
            f"{int((no_cov & ~df['attrs_missing']).sum())} people have no covariates row"
        )
    df["n_awards"] = df["n_awards"].fillna(0).astype(float)
    df["region"] = df["region_list"].map(one_region)
    df["has_award"] = df["n_awards"] > 0

    w = sample[[idc, "sampling_weight"]].rename(columns={idc: "id"})
    if not w["id"].is_unique:
        raise ValueError("the sample has duplicate ids")
    if not w["id"].isin(df["id"]).all():
        raise ValueError("the sample contains people that are not in the people table")
    df = df.merge(w, on="id", how="left", validate="one_to_one")
    df["in_sample"] = df["sampling_weight"].notna()
    if (df["in_sample"] & df["attrs_missing"]).any():
        raise ValueError("the sample contains people without attributes")
    return df


# 2. group sizes
def _sizes(t: pd.DataFrame, scope: str, by: str, total: float) -> pd.DataFrame:
    """Count one breakdown. t has columns: group, w (weight), has_award, n_awards."""
    t = t.assign(
        group=t["group"].astype(str),
        award_w=t["has_award"].astype(float) * t["w"],
        facts_w=t["n_awards"] * t["w"],
        holder=t["has_award"].astype(float),
    )
    g = t.groupby("group")
    out = pd.DataFrame(
        {
            "people_n": g.size(),
            "people_weighted": g["w"].sum(),
            "award_holders_n": g["holder"].sum(),
            "award_holders_weighted": g["award_w"].sum(),
            "p166_facts_weighted": g["facts_w"].sum(),
        }
    )
    out["share_of_people"] = out["people_weighted"] / total
    out["award_rate"] = out["award_holders_weighted"] / out["people_weighted"]
    out.insert(0, "by", by)
    out.insert(0, "scope", scope)
    return out.reset_index()


def group_sizes_table(df: pd.DataFrame, test_fraction: float = 0.1) -> pd.DataFrame:
    """Group sizes for the full graph and for the sample.

    Breakdowns (column `by`):
      gender           the P21 group: female, male, multi_valued, other_value, missing
      region_single    ONE label per person: an M49 code, "multiple" or "no_region" (this is the
                       region the sample and the split use; the groups add up to everybody)
      region_any       multi-membership: a person counts in EVERY region they have, so the rows add
                       up to more than the number of people (docs/definitions.md, section 11.4)
      gender_x_region  gender + "|" + region_single, before any merging of small regions
    """
    eligible = df[~df["attrs_missing"]]
    sampled = df[df["in_sample"]]
    scopes = {
        "full_graph": (eligible, pd.Series(1.0, index=eligible.index)),
        "sample": (sampled, sampled["sampling_weight"].astype(float)),
    }
    parts = []
    for scope, (sub, w) in scopes.items():
        total = float(w.sum())
        base = pd.DataFrame({"w": w, "has_award": sub["has_award"], "n_awards": sub["n_awards"]})
        keys = {
            "gender": sub["gender"],
            "region_single": sub["region"],
            "gender_x_region": sub["gender"] + "|" + sub["region"],
        }
        for by, key in keys.items():
            parts.append(_sizes(base.assign(group=key), scope, by, total))

        # multi-membership: one row per (person, region)
        regs = sub["region_list"].map(distinct_regions)
        ex = base.assign(group=regs).explode("group")
        parts.append(_sizes(ex, scope, "region_any", total))
        several = regs.map(len) > 1
        parts.append(
            _sizes(
                base[several.to_numpy()].assign(group="(more than one region)"),
                scope,
                "region_any",
                total,
            )
        )

    out = pd.concat(parts, ignore_index=True)
    out["approx_test_triples"] = np.where(
        (out["scope"] == "full_graph") & (out["by"] == "gender_x_region"),
        test_fraction * out["p166_facts_weighted"],
        np.nan,
    )
    out["note"] = ""
    out.loc[out["by"] == "region_any", "note"] = (
        "overlapping: a person with several regions is counted in each of them"
    )
    out.loc[out["group"] == "(more than one region)", "note"] = (
        "subset of the rows above: these people are counted in each of their regions"
    )
    out.loc[out["by"] == "gender_x_region", "note"] = (
        "before merging small regions; approx_test_triples = test fraction x P166 facts"
    )

    # people who are not in the 2026 attribute snapshot belong to no group
    n_out = int(df["attrs_missing"].sum())
    excluded = pd.DataFrame(
        [
            {
                "scope": "full_graph",
                "by": "excluded",
                "group": "no_attributes",
                "people_n": n_out,
                "people_weighted": float(n_out),
                "note": "not in the 2026 attribute snapshot; not part of any group above",
            }
        ]
    )
    out = pd.concat([out, excluded], ignore_index=True)

    # a readable order: scope, then breakdown, then groups (genders in a fixed order)
    out["_by"] = out["by"].map(
        {"gender": 0, "region_single": 1, "region_any": 2, "gender_x_region": 3, "excluded": 4}
    )
    out["_g"] = out["group"].map({g: i for i, g in enumerate(GENDER_ORDER)}).fillna(99)
    out = out.sort_values(["scope", "_by", "_g", "group"], ascending=[False, True, True, True])
    return out[TABLE_COLUMNS].reset_index(drop=True)


def gender_qid_rows(other_values: pd.DataFrame, names: dict, n_eligible: int, n_other: int):
    """One row per exact P21 value that is not male/female (non-binary, trans woman, ...).

    other_values : table written by script 02 (docs/data_audit/people_other_gender_values.csv),
                   columns gender_qid, humans. Full graph only: the sample table does not keep
                   the exact value, so there is no sample row.
    names        : readable names for known values, e.g. {"Q48270": "non-binary"}
    n_eligible   : eligible people (for the share column)
    n_other      : people whose gender_status is "other_value"; the rows must add up to it
    Returns (rows, matches) where `matches` says whether the rows add up to n_other.
    """
    t = other_values.sort_values("humans", ascending=False)
    label = t["gender_qid"].map(lambda q: f"{q} ({names[q]})" if q in names else str(q))
    rows = pd.DataFrame(
        {
            "scope": "full_graph",
            "by": "gender_qid",
            "group": label.to_numpy(),
            "people_n": t["humans"].to_numpy(),
            "people_weighted": t["humans"].to_numpy().astype(float),
            "share_of_people": t["humans"].to_numpy() / n_eligible,
            "note": "exact P21 value, from script 02; not available for the sample",
        }
    )
    rows = rows.reindex(columns=TABLE_COLUMNS)
    return rows, int(t["humans"].sum()) == int(n_other)


# 3. the decision: which groups are compared directly?
def _three_genders(status: pd.Series, analysed) -> pd.Series:
    """The split calls everybody who is not an analysed gender "other"."""
    return status.where(status.isin(list(analysed)), "other")


def merged_group_sizes(df: pd.DataFrame, region_map: dict, analysed) -> dict:
    """People per group using the SAME merged regions as the frozen split.

    Returns {"gender": table, "region": table, "gender_x_region": table}; each table is indexed
    by the group name and has people_full, people_sample_weighted and award_holders_full.
    """
    eligible = df[~df["attrs_missing"]].copy()
    sampled = df[df["in_sample"]].copy()
    out = {}
    levels = {
        "gender": lambda d: d["g3"],
        "region": lambda d: d["rm"],
        "gender_x_region": lambda d: d["g3"] + "|" + d["rm"],
    }
    for level, make in levels.items():
        pieces = {}
        for name, d, w in (
            ("full", eligible, 1.0),
            ("sample", sampled, sampled["sampling_weight"]),
        ):
            d = d.assign(g3=_three_genders(d["gender"], analysed))
            d["rm"] = d["region"].map(lambda r: region_map.get(r, r))
            key = make(d)
            weight = pd.Series(w, index=d.index, dtype=float)
            pieces[name] = (
                weight.groupby(key).sum(),
                (weight * d["has_award"]).groupby(key).sum(),
            )
        out[level] = pd.DataFrame(
            {
                "people_full": pieces["full"][0],
                "people_sample_weighted": pieces["sample"][0],
                "award_holders_full": pieces["full"][1],
            }
        ).fillna(0.0)
    return out


def decision_table(manifest: dict, merged_sizes: dict | None = None) -> pd.DataFrame:
    """Apply the minimum-test-triples rule to the frozen split.

    manifest : data/splits/<folder>/manifest.json, read as a dict. Used keys: groups (one entry per
               gender x merged region with pool/train/val/test triples and the split's own status),
               min_test_per_group, config.analysed_genders, exempt_regions.
    RULES
      * a gender is compared directly if it is an analysed gender (male, female) and has at least
        `min_test_per_group` test triples;
      * a gender x region group is compared directly if its gender is analysed, its region is a
        real region (not "multiple" / "no_region") and it has enough test triples;
      * a region is used for a gender comparison only if EVERY analysed gender has enough test
        triples in it (otherwise there is nothing to compare against);
      * everything else is reported descriptively, with its sample size.
    """
    g = pd.DataFrame(manifest["groups"])
    minimum = int(manifest["min_test_per_group"])
    cfg = manifest.get("config", {})
    analysed = list(cfg.get("analysed_genders", ["male", "female"]))
    exempt = set(manifest.get("exempt_regions", cfg.get("exempt_regions", [])))
    rows = []

    def counts(sub):
        return {
            "pool_triples": int(sub["pool"].sum()),
            "train_triples": int(sub["train"].sum()),
            "val_triples": int(sub["val"].sum()),
            "test_triples": int(sub["test"].sum()),
        }

    # level 1: gender
    for gender, sub in g.groupby("gender"):
        c = counts(sub)
        enough = c["test_triples"] >= minimum
        if gender in analysed and enough:
            decision, reason = DIRECT, f"analysed gender with {c['test_triples']:,} test triples"
        elif gender not in analysed:
            decision = DESCRIPTIVE
            reason = (
                f"not a compared gender; all other P21 values together have "
                f"{c['test_triples']:,} test triples, minimum {minimum}"
            )
        else:
            decision = DESCRIPTIVE
            reason = f"only {c['test_triples']:,} test triples (minimum {minimum})"
        rows.append(
            {"level": "gender", "group": gender, "gender": gender, "region": "all", **c,
             "decision": decision, "reason": reason}
        )  # fmt: skip

    # level 2: region (is a gender comparison inside the region possible?)
    for region, sub in g.groupby("region"):
        c = counts(sub)
        per = {x: int(sub.loc[sub["gender"] == x, "test"].sum()) for x in analysed}
        short = [x for x in analysed if per[x] < minimum]
        both = " / ".join(f"{x} {per[x]:,}" for x in analysed)
        if region in exempt:
            decision = DESCRIPTIVE
            reason = (
                f"not a geographic region (people with several or no region); test triples: {both}"
            )
        elif short:
            decision = DESCRIPTIVE
            reason = f"{', '.join(short)} below the minimum of {minimum} test triples ({both})"
        else:
            decision = DIRECT
            reason = f"every analysed gender has at least {minimum} test triples ({both})"
        rows.append(
            {"level": "region", "group": region, "gender": "all", "region": region, **c,
             "decision": decision, "reason": reason}
        )  # fmt: skip

    # level 3: gender x region
    for _, r in g.iterrows():
        c = counts(r.to_frame().T)
        real_gender, real_region = r["gender"] in analysed, r["region"] not in exempt
        enough = c["test_triples"] >= minimum
        if real_gender and real_region and enough:
            decision = DIRECT
            reason = f"{c['test_triples']:,} test triples (minimum {minimum})"
        else:
            decision = DESCRIPTIVE
            why = []
            if not real_gender:
                why.append("gender is not one of the compared genders")
            if not real_region:
                why.append("not a geographic region")
            if not enough:
                why.append(f"only {c['test_triples']:,} test triples (minimum {minimum})")
            reason = "; ".join(why)
        rows.append(
            {"level": "gender_x_region", "group": r["group"], "gender": r["gender"],
             "region": r["region"], **c, "decision": decision, "reason": reason,
             "split_status": r.get("status", "")}
        )  # fmt: skip

    out = pd.DataFrame(rows)
    out["min_required"] = minimum
    # does the split builder's own status say the same? ("ok" means: compared directly)
    is_gxr = out["level"] == "gender_x_region"
    out["agrees_with_split"] = np.where(
        is_gxr, (out["decision"] == DIRECT) == (out["split_status"] == "ok"), None
    )
    if merged_sizes is not None:
        for col in ("people_full", "people_sample_weighted", "award_holders_full"):
            out[col] = [
                merged_sizes[lv][col].get(gr, np.nan) for lv, gr in zip(out["level"], out["group"])
            ]
    else:
        for col in ("people_full", "people_sample_weighted", "award_holders_full"):
            out[col] = np.nan
    out["split_status"] = out["split_status"].fillna("")
    order = {"gender": 0, "region": 1, "gender_x_region": 2}
    out["_l"] = out["level"].map(order)
    out = out.sort_values(["_l", "group"]).reset_index(drop=True)
    return out[DECISION_COLUMNS]


def decision_markdown(decision: pd.DataFrame, split_name: str = "") -> str:
    """A short text for the report: which groups are compared directly, which are descriptive."""
    minimum = int(decision["min_required"].iloc[0])
    lines = [
        "# Group decision (issue #29, backlog 3.1)",
        "",
        f"Rule: a group is compared directly only if it is a compared gender (male, female), a real "
        f"region, and has at least {minimum} test triples in the frozen split"
        + (f" `{split_name}`." if split_name else ".")
        + " Everything else is reported descriptively, with its sample size.",
        "",
    ]

    def fmt(rows):
        return [f"- `{r.group}`: {r.test_triples:,} test triples" for r in rows.itertuples()]

    for level, title in (
        ("gender", "Gender"),
        ("region", "Region (gender gap inside the region)"),
        ("gender_x_region", "Gender x region groups"),
    ):
        sub = decision[decision["level"] == level]
        lines += [f"## {title}", ""]
        direct, desc = sub[sub["decision"] == DIRECT], sub[sub["decision"] == DESCRIPTIVE]
        lines += ["**Compared directly**", ""] + (fmt(direct) or ["- none"]) + [""]
        lines += ["**Reported descriptively only**", ""]
        for r in desc.itertuples():
            lines.append(f"- `{r.group}`: {r.test_triples:,} test triples ({r.reason})")
        if desc.empty:
            lines.append("- none")
        lines.append("")
    return "\n".join(lines)


# 4. everything in one call
def run_audit(people, cov, sample, manifest, other_values, cols, names=None) -> dict:
    """Build the frame, the size table, the decision table and the run log.

    Returns a dict with: frame, sizes, decision, decision_text, run_log, qid_ok (bool).
    """
    names = names or {}
    cfg = manifest.get("config", {})
    analysed = list(cfg.get("analysed_genders", ["male", "female"]))
    test_fraction = float(manifest.get("fractions", {}).get("test", 0.1))

    df = build_audit_frame(people, cov, sample, cols)
    sizes = group_sizes_table(df, test_fraction=test_fraction)

    eligible = df[~df["attrs_missing"]]
    counts = eligible["gender"].value_counts()
    qid_ok = True
    if other_values is not None:
        rows, qid_ok = gender_qid_rows(
            other_values, names, len(eligible), int(counts.get("other_value", 0))
        )
        sizes = pd.concat([sizes, rows], ignore_index=True)

    merged = merged_group_sizes(df, manifest.get("region_map", {}), analysed)
    decision = decision_table(manifest, merged)
    text = decision_markdown(decision, manifest.get("split_name", ""))

    run_log = {
        "people_total": len(df),
        "people_eligible": len(eligible),
        "people_without_attributes": int(df["attrs_missing"].sum()),
        "people_with_a_p21_value": int((eligible["gender"] != "missing").sum()),
        "gender_status_counts": {k: int(counts.get(k, 0)) for k in GENDER_ORDER},
        "sampled_people": int(df["in_sample"].sum()),
        "sample_weight_total": float(df.loc[df["in_sample"], "sampling_weight"].sum()),
        "min_test_per_group": int(manifest["min_test_per_group"]),
        "analysed_genders": analysed,
        "region_map": manifest.get("region_map", {}),
        "assignment_rule": (
            "male / female = the only P21 value is Q6581097 / Q6581072; several distinct values = "
            "multi_valued; any other single value = other_value; no value = missing "
            "(docs/definitions.md, section 3.2)"
        ),
        "gender_qid_rows_add_up": bool(qid_ok),
        "decision_disagrees_with_split_status": int((decision["agrees_with_split"] == False).sum()),
    }
    return {
        "frame": df, "sizes": sizes, "decision": decision, "decision_text": text,
        "run_log": run_log, "qid_ok": bool(qid_ok),
    }  # fmt: skip