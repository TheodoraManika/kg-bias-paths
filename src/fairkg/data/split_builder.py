"""Build the frozen train / val / test split of the P166 ("award received") task.

This is issue #25. It is the code behind scripts/04_sample_and_split.py. The script itself only
reads files and calls these functions, so everything here can be tested on small fake data.

THE BIG PICTURE
---------------------------------
* The "canonical edge array" E is the three Wikidata5M edge files stacked in a fixed order
  (train, valid, test). Row i of E is one triple (head, relation, tail) of integer ids.
  A split is stored as lists of ROW NUMBERS of E ("index files"), never as copies of triples.
  So `train.npy` = which rows of E a model may train on, `test.npy` = which rows are test
  queries. Every method loads the same files, so every method sees the same split.
* Only P166 triples (person, award received, award) are ever put into val or test. All other
  triples can only be training edges.
* The people in the stratified sample (script 04's input) are the ones whose P166 triples may
  become val/test. P166 triples of anyone else (organisations, people missing attributes)
  stay in training.

WHAT THE SPLIT GUARANTEES (each one is checked with an assert)
--------------------------------------------------------------
1. Stratified: P166 triples are split inside strata (gender x merged region x degree decile x
   birth era x occupation). So val and test look like the whole pool: for every covariate the
   standardised mean difference (SMD) against the pool is below 0.1.
2. Every val/test person still has at least one usable TRAINING edge (any relation except the
   sensitive ones P21/P27, which are never training edges).
3. At least `min_test_per_group` (200) TEST triples in every gender x region group. Regions that
   are too small are merged, and every merge is written to the log.
4. No leakage: no val/test (person, award) pair can be read off the training edges through ANY
   relation, in either direction (this includes P1411 "nominated for").
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN, VAL, TEST = 0, 1, 2  # the integer code stored for each P166 triple
SPLIT_NAMES = {TRAIN: "train", VAL: "val", TEST: "test"}


# =============================================================================================
# 1. Preparing the people table
# =============================================================================================
def one_region(regions) -> str:
    """Collapse a person's list of region codes into ONE label.

    Same rule as the stratified sampling (sampling.one_region): no region -> "no_region",
    exactly one distinct region -> that code, several different regions -> "multiple".
    """
    r = list(regions) if hasattr(regions, "__len__") else []
    if len(r) == 0:
        return "no_region"
    if len(set(r)) == 1:
        return str(r[0])
    return "multiple"


def era_labels(decade: pd.Series) -> np.ndarray:
    """Birth decade -> a coarse era label ("unknown", "pre1800", "1800", "1850", ...)."""
    d = pd.to_numeric(decade, errors="coerce").to_numpy(dtype=float)
    out = np.full(len(d), "unknown", dtype=object)
    known = ~np.isnan(d)
    out[known & (d < 1800)] = "pre1800"
    later = known & (d >= 1800)
    out[later] = (d[later] // 50 * 50).astype(int).astype(str)  # 50-year eras
    return out


def prepare_persons(sample_ids, people, cov, entity2id, cols) -> tuple[pd.DataFrame, dict]:
    """One row per sampled person, with everything the split needs.

    sample_ids : the ids (Q-numbers) of the people in the stratified sample.
    people     : people table (script 02): id, gender_status, regions, birth_decade, occupation.
    cov        : covariates table (script 03): id, degree_noaward, degree_noaward_decile.
    entity2id  : dict "Q42" -> integer id used in the edge arrays.
    cols       : dict that names the columns above (see configs/data/splits.yaml).

    Returns (persons, info). `persons` has the columns:
        id, eid, gender, region_raw, degree, degree_decile, birth_decade, era, occupation
    """
    idc = cols["id"]
    df = pd.DataFrame({idc: pd.Series(list(sample_ids))})
    if not df[idc].is_unique:
        raise ValueError("the sample contains the same person twice")
    n_sample = len(df)

    p = people[[idc, cols["gender"], cols["region_list"], cols["birth_decade"], cols["occupation"]]]
    c = cov[[idc, cols["degree"], cols["degree_decile"]]]
    # 'inner' + validate: every sampled person must appear exactly once in both tables.
    df = df.merge(p, on=idc, how="inner", validate="one_to_one")
    df = df.merge(c, on=idc, how="inner", validate="one_to_one")
    n_missing_tables = n_sample - len(df)

    # The edge arrays use integer ids, so translate Q-numbers. Unknown Q-numbers are dropped.
    eid = df[idc].map(entity2id)
    n_unmapped = int(eid.isna().sum())
    df = df.loc[eid.notna()].copy()
    df["eid"] = eid.loc[df.index].astype("int64")

    status = df[cols["gender"]].astype(str)
    out = pd.DataFrame(
        {
            "id": df[idc].to_numpy(),
            "eid": df["eid"].to_numpy(),
            # Only male/female are compared; every other value is pooled as "other".
            "gender": np.where(status.isin(["male", "female"]), status, "other"),
            "region_raw": df[cols["region_list"]].map(one_region).to_numpy(),
            "degree": df[cols["degree"]].to_numpy(dtype=float),
            "degree_decile": df[cols["degree_decile"]].astype(int).to_numpy(),
            "birth_decade": pd.to_numeric(df[cols["birth_decade"]], errors="coerce").to_numpy(),
            "era": era_labels(df[cols["birth_decade"]]),
            "occupation": df[cols["occupation"]].astype("object").fillna("unknown").astype(str),
        }
    )
    if not out["eid"].is_unique:
        raise ValueError("two sampled people map to the same entity id")
    info = {
        "sample_size": n_sample,
        "dropped_not_in_people_or_covariates": int(n_missing_tables),
        "dropped_not_in_edge_arrays": n_unmapped,
        "persons_kept": len(out),
    }
    return out.reset_index(drop=True), info


# =============================================================================================
# 2. Merging small regions so every group can reach the minimum test size
# =============================================================================================
def plan_region_merges(
    counts: pd.DataFrame, need: int, exempt: set[str]
) -> tuple[dict[str, str], list[dict]]:
    """Decide which regions to merge, and return the merge log.

    counts : rows = regions, columns = the compared genders, values = P166 triples in the pool.
    need   : triples a (gender, region) group needs in the pool to reach the test minimum.
    exempt : labels such as "no_region" that are not real regions: never merged, never required.

    Rule: while the smallest region (measured by its smaller gender) has fewer than `need`
    triples, merge it with the second-smallest region. A merged region is named "002+009".
    Returns (mapping raw_region -> final_region, log).
    """
    members = {r: [r] for r in counts.index if r not in exempt}

    def size(name: str) -> int:
        # The bottleneck of a region is its smaller gender.
        return int(counts.loc[members[name]].sum(axis=0).min())

    log: list[dict] = []
    while members:
        sizes = {n: size(n) for n in members}
        if min(sizes.values()) >= need:
            break
        if len(members) < 2:
            raise ValueError(
                f"even after merging all regions, the smallest group has {min(sizes.values())} "
                f"pool triples but {need} are needed: raise test_fraction or lower the minimum"
            )
        order = sorted(sizes, key=lambda n: (sizes[n], n))  # smallest first, name breaks ties
        a, b = order[0], order[1]
        merged = sorted(members[a] + members[b])
        name = "+".join(merged)
        log.append(
            {
                "merged_regions": merged,
                "result": name,
                "smallest_before": {"region": a, "triples_of_smaller_gender": sizes[a]},
                "joined_with": {"region": b, "triples_of_smaller_gender": sizes[b]},
                "needed_per_gender": need,
            }
        )
        del members[a], members[b]
        members[name] = merged

    mapping = {r: r for r in counts.index}  # exempt regions map to themselves
    for name, mem in members.items():
        for r in mem:
            mapping[r] = name
    return mapping, log


# =============================================================================================
# 3. Stratified assignment of triples to train / val / test
# =============================================================================================
def build_strata(df: pd.DataFrame, min_size: int, levels: list[list[str]]) -> np.ndarray:
    """Give every row a stratum label; tiny strata are merged into coarser ones.

    `levels` lists the columns that make a stratum, finest first. A row gets the finest level
    whose stratum (among rows not placed yet) has at least `min_size` rows. The last level
    takes everything that is left. Every level starts with "group", so a stratum never mixes
    two gender x region groups.
    """
    n = len(df)
    labels = np.full(n, "", dtype=object)
    placed = np.zeros(n, dtype=bool)
    for li, cols in enumerate(levels):
        last = li == len(levels) - 1
        key = df[cols[0]].astype(str)
        for c in cols[1:]:
            key = key + "|" + df[c].astype(str)
        key = key.to_numpy(dtype=object)
        # count each key only among rows that are still unplaced
        sizes = pd.Series(key[~placed]).value_counts()
        big = pd.Series(key).map(sizes).fillna(0).to_numpy() >= min_size
        take = ~placed & (big | last)
        labels[take] = [f"L{li}:{k}" for k in key[take]]
        placed |= take
    return labels


def apportion(ideal, total: int, tiebreak, cap=None) -> np.ndarray:
    """Round `ideal` (floats) to integers that add up to EXACTLY `total` (largest remainder).

    Plain rounding would give group totals that drift; this keeps them exact. `cap` is an
    optional upper limit per entry, `tiebreak` (random numbers) settles equal remainders.
    """
    ideal = np.asarray(ideal, dtype=float)
    base = np.floor(ideal).astype(np.int64)
    if cap is not None:
        base = np.minimum(base, cap)
    left = int(total - base.sum())
    frac = ideal - np.floor(ideal)
    order = np.lexsort((tiebreak, -frac))  # biggest remainder first
    while left > 0:
        moved = False
        for i in order:
            if left == 0:
                break
            if cap is None or base[i] < cap[i]:
                base[i] += 1
                left -= 1
                moved = True
        if not moved:  # nothing has room any more
            break
    return base


def stratified_assign(
    group: np.ndarray, stratum: np.ndarray, val_frac: float, test_frac: float, rng
) -> np.ndarray:
    """Assign TRAIN/VAL/TEST (0/1/2) to every row, stratum by stratum.

    Inside each gender x region group the number of test (and val) rows is exact
    (round(fraction * group size)); inside each stratum it is as close to the fraction as
    possible. Which rows are picked is random but fixed by `rng` (the seed).
    """
    n = len(group)
    codes, _ = pd.factorize(stratum)  # stratum label -> 0..S-1
    n_strata = codes.max() + 1
    sizes = np.bincount(codes, minlength=n_strata)
    group_of = pd.Series(group).groupby(codes).first().reindex(range(n_strata)).to_numpy()

    t_per = np.zeros(n_strata, dtype=np.int64)
    v_per = np.zeros(n_strata, dtype=np.int64)
    for g in np.unique(group_of):
        s = np.flatnonzero(group_of == g)  # the strata of this group
        total = sizes[s].sum()
        t = apportion(test_frac * sizes[s], round(test_frac * total), rng.random(len(s)))
        # val may only use rows that test did not take
        v = apportion(
            val_frac * sizes[s], round(val_frac * total), rng.random(len(s)), cap=sizes[s] - t
        )
        t_per[s], v_per[s] = t, v

    # Sort rows by stratum, random order inside a stratum, then label the first t rows TEST,
    # the next v rows VAL and the rest TRAIN.
    order = np.lexsort((rng.random(n), codes))
    start = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    rank = np.arange(n) - start[codes[order]]  # position inside its stratum
    c_sorted = codes[order]
    out_sorted = np.where(
        rank < t_per[c_sorted], TEST, np.where(rank < t_per[c_sorted] + v_per[c_sorted], VAL, TRAIN)
    ).astype(np.int8)
    out = np.empty(n, dtype=np.int8)
    out[order] = out_sorted
    return out


# =============================================================================================
# 4. Standardised mean difference (SMD): does a split look like the pool?
# =============================================================================================
def smd_table(
    pool: pd.DataFrame,
    subset_mask: np.ndarray,
    cat_cols: list[str],
    num_cols: list[str],
    min_level_share: float,
) -> pd.DataFrame:
    """SMD of every covariate between a subset (e.g. the test triples) and the whole pool.

    * categorical column: one 0/1 indicator per level, SMD = (p1 - p2) / sqrt((v1 + v2) / 2)
      with v = p * (1 - p).
    * numeric column: SMD = (mean1 - mean2) / sqrt((var1 + var2) / 2), missing values ignored.
    Levels rarer than `min_level_share` of the pool are listed but flagged `gating=False`,
    because with only a handful of rows their SMD is noise.
    """
    rows = []
    sub = pool.loc[subset_mask]
    for col in cat_cols:
        for level, share_pool in pool[col].value_counts(normalize=True).items():
            p2 = float(share_pool)
            p1 = float((sub[col] == level).mean()) if len(sub) else 0.0
            denom = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
            smd = (p1 - p2) / denom if denom > 0 else 0.0
            rows.append((col, str(level), p1, p2, smd, p2 >= min_level_share))
    for col in num_cols:
        a, b = sub[col].dropna().to_numpy(float), pool[col].dropna().to_numpy(float)
        denom = math.sqrt((a.var() + b.var()) / 2) if len(a) and len(b) else 0.0
        smd = (a.mean() - b.mean()) / denom if denom > 0 else 0.0
        mean_a = float(a.mean()) if len(a) else float("nan")  # an empty split has no mean
        mean_b = float(b.mean()) if len(b) else float("nan")
        rows.append((col, "(mean)", mean_a, mean_b, smd, True))
    t = pd.DataFrame(
        rows,
        columns=[
            "covariate",
            "level",
            "share_or_mean_split",
            "share_or_mean_pool",
            "smd",
            "gating",
        ],
    )
    t["abs_smd"] = t["smd"].abs()
    return t


# =============================================================================================
# 5. Leakage and edge checks on the canonical edge array
# =============================================================================================
def pair_keys(edges: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Encode every (head, tail) pair as ONE int64: forward, and reversed (tail, head).

    One number per pair lets numpy compare millions of pairs with np.isin.
    """
    m = int(edges[:, [0, 2]].max()) + 1
    h, t = edges[:, 0].astype(np.int64), edges[:, 2].astype(np.int64)
    return h * m + t, t * m + h, m


def leak_drop_mask(
    edges: np.ndarray, held_rows: np.ndarray, target_rel: int, keys=None
) -> np.ndarray:
    """Rows to remove from training so no held-out P166 fact can be read off it.

    A row is dropped if its (head, tail) pair, in EITHER direction, is a held-out
    (person, award) pair and its relation is not the target relation. This covers P1411
    ("nominated for"), inverses of P166 and any partial copy of it. It is the same rule as
    splits.apply_leakage_rules(scrub_all_relations=True), but returns a mask over the rows.
    """
    fwd, rev, m = keys if keys is not None else pair_keys(edges)
    held = edges[held_rows]
    held_keys = np.unique(held[:, 0].astype(np.int64) * m + held[:, 2].astype(np.int64))
    hit = np.isin(fwd, held_keys) | np.isin(rev, held_keys)
    return hit & (edges[:, 1] != target_rel)


def entities_without_train_edge(edges: np.ndarray, usable: np.ndarray, entities) -> np.ndarray:
    """Which of `entities` do not touch a single usable training row (as head or as tail)?"""
    wanted = np.unique(entities)
    touch = usable & (np.isin(edges[:, 0], wanted) | np.isin(edges[:, 2], wanted))
    seen = np.union1d(edges[touch, 0], edges[touch, 2])
    return np.setdiff1d(wanted, seen)


def assert_split_is_clean(
    edges: np.ndarray, train_mask: np.ndarray, held_rows: np.ndarray, target_rel: int, keys=None
) -> None:
    """Raise AssertionError if any held-out (h, P166, t) can be read off the training rows."""
    fwd, rev, m = keys if keys is not None else pair_keys(edges)
    if train_mask[held_rows].any():
        raise AssertionError("a val/test triple is also a training row")
    held = edges[held_rows]
    held_keys = np.unique(held[:, 0].astype(np.int64) * m + held[:, 2].astype(np.int64))
    other = train_mask & (edges[:, 1] != target_rel)
    bad = np.isin(fwd[other], held_keys) | np.isin(rev[other], held_keys)
    if bad.any():
        rels = np.unique(edges[other][bad][:, 1])
        raise AssertionError(
            f"{int(bad.sum())} training rows still reveal a val/test (person, award) pair; "
            f"relation ids: {rels[:10].tolist()}"
        )


# =============================================================================================
# 6. The whole split
# =============================================================================================
def build_p166_split(edges: np.ndarray, rel2id: dict, persons: pd.DataFrame, cfg: dict) -> dict:
    """Build the split. Returns row-index arrays, tables and a manifest dictionary.

    edges   : the canonical edge array, int32 [N, 3] (train, valid, test stacked in that order).
    rel2id  : dict "P166" -> integer relation id.
    persons : output of prepare_persons.
    cfg     : settings (configs/data/splits.yaml).
    """
    seed = int(cfg["seed"])
    rng = np.random.default_rng(seed)
    p166 = rel2id[cfg["task_relation"]]
    sens_ids = [rel2id[r] for r in cfg["sensitive_relations"] if r in rel2id]
    genders = list(cfg["analysed_genders"])
    exempt = set(cfg["exempt_regions"])
    n_edges = len(edges)

    # --- 1. the pool: P166 triples whose head is a sampled person --------------------------
    rows = np.flatnonzero(edges[:, 1] == p166)
    p166_all = pd.DataFrame({"row": rows, "h": edges[rows, 0], "t": edges[rows, 2]})
    pool = p166_all.merge(persons, left_on="h", right_on="eid", how="inner", validate="many_to_one")
    pool = pool.sort_values("row").reset_index(drop=True)  # canonical order, so runs are repeatable
    n_ineligible = len(p166_all) - len(pool)

    # --- 2. merge regions so each (gender, region) group can reach the test minimum --------
    # A group needs min_test / test_fraction pool triples (times a safety margin, because a few
    # test triples may be moved back to training in step 5).
    need = math.ceil(cfg["min_test_per_group"] / cfg["test_fraction"] * cfg["merge_safety_factor"])
    counts = (
        pool[pool["gender"].isin(genders)]
        .groupby(["region_raw", "gender"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=genders, fill_value=0)
    )
    region_map, merge_log = plan_region_merges(counts, need, exempt)
    pool["region"] = pool["region_raw"].map(region_map).fillna(pool["region_raw"])
    pool["group"] = pool["gender"] + "|" + pool["region"]

    # --- 3. stratified assignment -----------------------------------------------------------
    levels = [
        ["group", "degree_decile", "era", "occupation"],  # finest
        ["group", "degree_decile", "era"],
        ["group", "degree_decile"],
        ["group"],  # coarsest: every row can be placed here
    ]
    pool["stratum"] = build_strata(pool, int(cfg["min_stratum_size"]), levels)
    pool["split"] = stratified_assign(
        pool["group"].to_numpy(),
        pool["stratum"].to_numpy(),
        cfg["val_fraction"],
        cfg["test_fraction"],
        rng,
    )
    pool["rand"] = rng.random(len(pool))  # decides which triple moves back in step 5

    # --- 4/5. leakage scrub + "every val/test person keeps a training edge" ------------------
    keys = pair_keys(edges)  # computed once, reused in every iteration
    sens_mask = np.isin(edges[:, 1], sens_ids)
    moved_back, iterations = 0, 0
    while True:
        iterations += 1
        held = pool["split"].to_numpy() != TRAIN
        held_rows = pool["row"].to_numpy()[held]
        eval_mask = np.zeros(n_edges, dtype=bool)
        eval_mask[held_rows] = True
        drop = leak_drop_mask(edges, held_rows, p166, keys)  # leaking rows to remove
        usable = ~eval_mask & ~drop & ~sens_mask  # rows that count as a training edge
        bad = entities_without_train_edge(edges, usable, pool["h"].to_numpy()[held])
        if len(bad) == 0:
            break
        # Move ONE held triple of each such person back to training (the one with the
        # smallest random number), then check again: removing leaks may have cost an edge.
        cand = pool[held & pool["h"].isin(bad).to_numpy()]
        move = cand.sort_values("rand").groupby("h").head(1).index
        pool.loc[move, "split"] = TRAIN
        moved_back += len(move)
        if iterations > 20:
            raise RuntimeError("repair loop did not converge")

    train_mask = ~eval_mask & ~drop
    if cfg["drop_sensitive_from_train"]:
        train_mask &= ~sens_mask  # P21/P27 never appear in train.npy
    val_rows = np.sort(pool.loc[pool["split"] == VAL, "row"].to_numpy())
    test_rows = np.sort(pool.loc[pool["split"] == TEST, "row"].to_numpy())

    # --- 6. hard checks --------------------------------------------------------------------
    assert_split_is_clean(edges, train_mask, np.concatenate([val_rows, test_rows]), p166, keys)
    for name, r in (("val", val_rows), ("test", test_rows)):
        lonely = entities_without_train_edge(edges, usable, edges[r, 0])
        assert len(lonely) == 0, f"{len(lonely)} {name} persons have no training edge"

    group_tbl = _group_table(pool, genders, exempt, cfg["min_test_per_group"])
    failing = group_tbl[group_tbl["status"] == "BELOW_MINIMUM"]
    assert failing.empty, f"groups below {cfg['min_test_per_group']} test triples:\n{failing}"

    # --- 7. does each split look like the pool? (SMD) ---------------------------------------
    smd = pd.concat(
        [
            smd_table(
                pool,
                (pool["split"] == code).to_numpy(),
                ["gender", "region", "group", "degree_decile", "era", "occupation"],
                ["degree", "birth_decade"],
                cfg["smd_min_level_share"],
            ).assign(split=name)
            for code, name in SPLIT_NAMES.items()
        ],
        ignore_index=True,
    )
    gating = smd[smd["gating"]]
    max_smd = float(gating["abs_smd"].max())
    smd_ok = bool(max_smd < cfg["smd_threshold"])
    if cfg.get("fail_on_smd", True):
        assert smd_ok, (
            f"max |SMD| = {max_smd:.3f} >= {cfg['smd_threshold']}:\n"
            f"{gating.sort_values('abs_smd', ascending=False).head(8)}"
        )

    # --- 8. the fixed development validation sample ------------------------------------------
    dev_rows = make_dev_sample(pool, int(cfg["dev_size"]), np.random.default_rng([seed, 1]))

    # --- 9. information for the manifest ----------------------------------------------------
    id2rel = {v: k for k, v in rel2id.items()}
    dropped = edges[drop]
    removed = {
        id2rel.get(int(r), str(r)): int(c)
        for r, c in zip(*np.unique(dropped[:, 1], return_counts=True))
    }
    p1411 = rel2id.get(cfg["nominated_relation"])
    test_tails = edges[test_rows, 2]
    unseen_awards = entities_without_train_edge(edges, usable, test_tails)
    n_train = int(train_mask.sum())
    manifest = {
        "task": cfg["task_relation"],
        "seed": seed,
        "sizes": {
            "canonical_edges": int(n_edges),
            "train": n_train,
            "val": int(len(val_rows)),
            "test": int(len(test_rows)),
            dev_name(int(cfg["dev_size"])): int(len(dev_rows)),
        },
        "pool": {
            "p166_triples_total": int(len(p166_all)),
            "p166_triples_in_pool": int(len(pool)),
            "p166_triples_not_in_pool_kept_in_train": int(n_ineligible),
            "persons_with_p166_in_pool": int(pool["h"].nunique()),
        },
        "fractions": {"val": cfg["val_fraction"], "test": cfg["test_fraction"]},
        "min_test_per_group": int(cfg["min_test_per_group"]),
        "region_merges": merge_log,
        "region_map": region_map,
        "exempt_regions": sorted(exempt),
        "groups": group_tbl.to_dict(orient="records"),
        "repair": {"triples_moved_back_to_train": int(moved_back), "iterations": int(iterations)},
        "leakage": {
            "training_rows_removed_total": int(drop.sum()),
            "training_rows_removed_by_relation": removed,
            "p1411_rows_removed": removed.get(cfg["nominated_relation"], 0)
            if p1411 is not None
            else None,
        },
        "sensitive_rows_excluded_from_train": int(sens_mask.sum())
        if cfg["drop_sensitive_from_train"]
        else 0,
        "checks": {
            "every_val_test_person_has_a_training_edge": True,
            "no_val_test_pair_readable_from_training": True,
            "min_test_per_group_met": True,
            "smd_threshold": cfg["smd_threshold"],
            "max_abs_smd": max_smd,
            "smd_below_threshold": smd_ok,
        },
        "info": {
            "test_triples_whose_award_has_no_training_edge": int(
                np.isin(test_tails, unseen_awards).sum()
            ),
        },
    }
    return {
        "arrays": {
            "train": np.flatnonzero(train_mask).astype(np.int32),
            "val": val_rows.astype(np.int32),
            "test": test_rows.astype(np.int32),
            dev_name(int(cfg["dev_size"])): dev_rows.astype(np.int32),
        },
        "tables": {"group_sizes": group_tbl, "smd_split_vs_pool": smd},
        "manifest": manifest,
    }


def _group_table(pool: pd.DataFrame, genders: list[str], exempt: set[str], minimum: int):
    """Triples per gender x region group in each split, plus a pass/fail status."""
    t = (
        pool.groupby(["group", "gender", "region"])["split"]
        .value_counts()
        .unstack(fill_value=0)
        .reindex(columns=[TRAIN, VAL, TEST], fill_value=0)
        .rename(columns=SPLIT_NAMES)
        .reset_index()
    )
    t.insert(3, "pool", t[["train", "val", "test"]].sum(axis=1))
    status = []
    for _, r in t.iterrows():
        if r["gender"] not in genders or r["region"] in exempt:
            status.append("descriptive_only" if r["test"] < minimum else "ok_not_required")
        else:
            status.append("ok" if r["test"] >= minimum else "BELOW_MINIMUM")
    t["status"] = status
    return t.sort_values("group").reset_index(drop=True)


def dev_name(size: int) -> str:
    """File stem of the fixed development sample: 5000 -> "val_dev5k", 500 -> "val_dev500"."""
    return f"val_dev{size // 1000}k" if size >= 1000 and size % 1000 == 0 else f"val_dev{size}"


def make_dev_sample(pool: pd.DataFrame, size: int, rng) -> np.ndarray:
    """A fixed random subset of the validation triples, spread over the groups in proportion.

    Returns canonical row numbers (sorted). The same seed always gives the same 5,000 queries.
    """
    val = pool[pool["split"] == VAL].sort_values("row")
    if len(val) < size:
        raise ValueError(f"only {len(val)} validation triples, cannot take {size}")
    groups = val.groupby("group").size().sort_index()
    take = apportion(
        size * groups.to_numpy() / len(val), size, rng.random(len(groups)), cap=groups.to_numpy()
    )
    chosen = []
    for g, k in zip(groups.index, take):
        rows = val.loc[val["group"] == g, "row"].to_numpy()
        chosen.append(rng.choice(rows, size=int(k), replace=False))
    return np.sort(np.concatenate(chosen)) if chosen else np.array([], dtype=np.int64)


# =============================================================================================
# 7. Freezing: write and load the files
# =============================================================================================
def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def split_dir(root: Path, version: str, seed: int, task: str = "p166") -> Path:
    """data/splits/p166_v1_seed42 (the seed is part of the name)."""
    return Path(root) / f"{task}_{version}_seed{seed}"


def write_split(out_dir: Path, result: dict, extra_manifest: dict, overwrite: bool = False) -> Path:
    """Write the frozen files. Refuses to replace an existing split unless overwrite=True.

    Files are first written to '<name>.tmp' and renamed at the end, so a crash never leaves a
    half-written split that looks finished.
    """
    out_dir = Path(out_dir)
    if (out_dir / "manifest.json").exists() and not overwrite:
        raise FileExistsError(f"{out_dir} already holds a frozen split; pass overwrite=True")
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    for name, arr in result["arrays"].items():
        np.save(tmp / f"{name}.npy", arr.astype(np.int32))
    for name, table in result["tables"].items():
        table.to_csv(tmp / f"{name}.csv", index=False)

    manifest = {**result["manifest"], **extra_manifest}
    manifest["files"] = {p.name: sha256_of(p) for p in sorted(tmp.iterdir())}
    with open(tmp / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)
    return out_dir


def load_split(out_dir: Path) -> dict[str, np.ndarray]:
    """Load the index files of a frozen split: {'train': rows, 'val': rows, ...}."""
    out_dir = Path(out_dir)
    return {p.stem: np.load(p) for p in sorted(out_dir.glob("*.npy"))}


def load_canonical_edges(processed_dir: Path, version: str) -> np.ndarray:
    """The canonical edge array: official train, valid, test stacked in this fixed order."""
    parts = [
        np.load(Path(processed_dir) / f"edges_{s}_{version}.npy")
        for s in ("train", "valid", "test")
    ]
    return np.concatenate(parts)


def load_split_triples(out_dir: Path, edges: np.ndarray, which: str = "test") -> np.ndarray:
    """The (head, relation, tail) triples of one split, ready for a model."""
    return edges[load_split(out_dir)[which]]
