"""Tests for the P166 split (issue #25): src/fairkg/data/split_builder.py.

All tests use a small FAKE graph built in `make_world`, so they run in seconds and need no data
files. The fake graph contains the hard cases on purpose:
  * people whose only edge is their award (so a test triple may have to move back to training),
  * "nominated for" (P1411) and an inverse relation that reveal the same (person, award) pairs,
  * tiny regions that must be merged to reach the minimum test size,
  * sensitive edges (P21, P27) that must never be training edges.
"""

import json

import numpy as np
import pandas as pd
import pytest

from fairkg.data import split_builder as sb
from fairkg.data.splits import apply_leakage_rules, find_leaks

P166, P1411, P21, P27, INV, OTHER = 0, 1, 2, 3, 4, 5
REL2ID = {"P166": P166, "P1411": P1411, "P21": P21, "P27": P27, "INV": INV, "OTHER": OTHER}

CFG = {
    "task_relation": "P166",
    "nominated_relation": "P1411",
    "sensitive_relations": ["P21", "P27"],
    "drop_sensitive_from_train": True,
    "seed": 42,
    "val_fraction": 0.1,
    "test_fraction": 0.1,
    "min_test_per_group": 20,  # smaller than the real 200 because the fake graph is small
    "merge_safety_factor": 1.2,
    "analysed_genders": ["male", "female"],
    "exempt_regions": ["no_region", "multiple"],
    "min_stratum_size": 30,
    "smd_threshold": 0.1,
    "smd_min_level_share": 0.005,
    "fail_on_smd": True,
    "dev_size": 500,
}


def make_world(n_people=14000, seed=0):
    """Return (edges, persons). Ids: people 0..n-1, awards n..n+99, other nodes after that."""
    rng = np.random.default_rng(seed)
    n_awards, n_other = 100, 300
    award0, other0 = n_people, n_people + n_awards

    regions = np.array(["002", "009", "019", "142", "150", "no_region"])
    persons = pd.DataFrame(
        {
            "id": [f"Q{i}" for i in range(n_people)],
            "eid": np.arange(n_people),
            "gender": rng.choice(["male", "female", "other"], n_people, p=[0.75, 0.24, 0.01]),
            "region_raw": rng.choice(regions, n_people, p=[0.03, 0.03, 0.30, 0.14, 0.38, 0.12]),
            "degree": rng.pareto(1.5, n_people) * 3 + 1,
            "birth_decade": rng.choice([1700, 1850, 1900, 1950, np.nan], n_people),
            "occupation": rng.choice(list("abcde"), n_people),
        }
    )
    persons["degree_decile"] = pd.qcut(persons["degree"].rank(method="first"), 10, labels=False) + 1
    persons["era"] = sb.era_labels(persons["birth_decade"])

    triples = []
    holders = np.flatnonzero(rng.random(n_people) < 0.35)
    for p in holders:
        for a in rng.choice(n_awards, rng.integers(1, 4), replace=False):
            award = award0 + a
            triples.append((p, P166, award))
            if rng.random() < 0.30:  # "nominated for" reveals the award
                triples.append((p, P1411, award))
            if rng.random() < 0.20:  # an inverse relation reveals the award too
                triples.append((award, INV, p))
    lonely = set(
        rng.choice(holders, int(0.15 * len(holders)), replace=False)
    )  # award is the ONLY edge
    for p in range(n_people):
        triples.append((p, P21, other0))  # sensitive: gender
        triples.append((p, P27, other0 + 1))  # sensitive: country
        if p not in lonely:
            for o in rng.integers(2, n_other, rng.integers(1, 4)):
                triples.append((p, OTHER, other0 + o))
    edges = np.array(triples, dtype=np.int32)
    edges = edges[rng.permutation(len(edges))]  # canonical order is arbitrary
    return edges, persons


@pytest.fixture(scope="module")
def world():
    edges, persons = make_world()
    return edges, persons, sb.build_p166_split(edges, REL2ID, persons, CFG)


# ---------------------------------------------------------------------------------------------
# the four guarantees of the issue
# ---------------------------------------------------------------------------------------------
def test_split_is_stratified_so_smd_passes_for_each_split(world):
    _, _, res = world
    smd = res["tables"]["smd_split_vs_pool"]
    assert set(smd["split"]) == {"train", "val", "test"}
    gating = smd[smd["gating"]]
    assert gating["abs_smd"].max() < CFG["smd_threshold"]
    assert res["manifest"]["checks"]["smd_below_threshold"]


def test_every_val_test_person_has_a_training_edge(world):
    """Checked a second way, with plain Python sets, independent of the library code."""
    edges, _, res = world
    train = edges[res["arrays"]["train"]]
    assert not np.isin(train[:, 1], [P21, P27]).any()  # sensitive edges do not count
    touched = set(train[:, 0].tolist()) | set(train[:, 2].tolist())
    for name in ("val", "test"):
        people = set(edges[res["arrays"][name], 0].tolist())
        assert people, name
        assert people <= touched, f"{len(people - touched)} {name} persons have no training edge"


def test_at_least_min_test_triples_per_gender_region_group(world):
    _, _, res = world
    g = res["tables"]["group_sizes"]
    required = g[g["status"].isin(["ok", "BELOW_MINIMUM"])]
    assert len(required) >= 6
    assert (required["test"] >= CFG["min_test_per_group"]).all()
    assert (required["status"] == "ok").all()


def test_small_regions_are_merged_and_the_merge_is_logged(world):
    _, _, res = world
    log = res["manifest"]["region_merges"]
    assert log, "the fake graph has two tiny regions, so a merge must happen"
    merged = {r for entry in log for r in entry["merged_regions"]}
    assert {"002", "009"} <= merged
    assert "no_region" not in merged  # not a real region
    assert res["manifest"]["region_map"]["002"] == res["manifest"]["region_map"]["009"]


def test_no_val_test_pair_can_be_read_off_training_through_any_relation(world):
    edges, _, res = world
    a = res["arrays"]
    train, held = edges[a["train"]], edges[np.concatenate([a["val"], a["test"]])]
    leaking = set(np.unique(train[:, 1]).tolist()) - {P166}
    assert len(find_leaks(train, held, P166, leaking)) == 0  # the #24 checker agrees
    removed = res["manifest"]["leakage"]["training_rows_removed_by_relation"]
    assert removed.get("P1411", 0) > 0 and removed.get("INV", 0) > 0  # leaks really existed


def test_p1411_removed_for_exactly_the_val_test_pairs(world):
    edges, _, res = world
    a = res["arrays"]
    held = {(h, t) for h, _, t in edges[np.concatenate([a["val"], a["test"]])].tolist()}
    kept = {(h, t) for h, r, t in edges[a["train"]].tolist() if r == P1411}
    original = {(h, t) for h, r, t in edges.tolist() if r == P1411}
    assert not (kept & held)  # none left for val/test pairs
    assert kept == original - held  # and nothing else was touched


# ---------------------------------------------------------------------------------------------
# frozen files
# ---------------------------------------------------------------------------------------------
def test_splits_are_disjoint_and_cover_the_p166_rows(world):
    edges, _, res = world
    a = res["arrays"]
    assert not set(a["val"].tolist()) & set(a["test"].tolist())
    assert not (set(a["val"].tolist()) | set(a["test"].tolist())) & set(a["train"].tolist())
    assert (edges[a["val"], 1] == P166).all() and (edges[a["test"], 1] == P166).all()


def test_same_seed_gives_identical_files_and_another_seed_does_not():
    edges, persons = make_world(n_people=6000, seed=3)
    cfg = {**CFG, "min_test_per_group": 5, "dev_size": 100}
    r1 = sb.build_p166_split(edges, REL2ID, persons, cfg)
    r2 = sb.build_p166_split(edges, REL2ID, persons, cfg)
    r3 = sb.build_p166_split(edges, REL2ID, persons, {**cfg, "seed": 7})
    for k in r1["arrays"]:
        assert np.array_equal(r1["arrays"][k], r2["arrays"][k]), k
    assert not np.array_equal(r1["arrays"]["test"], r3["arrays"]["test"])


def test_dev_sample_has_exact_size_is_subset_of_val_and_is_stable(world):
    _, _, res = world
    dev = res["arrays"][sb.dev_name(CFG["dev_size"])]  # 500 queries -> "val_dev500"
    assert len(dev) == CFG["dev_size"] and len(np.unique(dev)) == len(dev)
    assert set(dev.tolist()) <= set(res["arrays"]["val"].tolist())


def test_write_and_load_round_trip_and_never_overwrite(world, tmp_path):
    edges, _, res = world
    out = sb.split_dir(tmp_path, "v1", 42)
    assert out.name == "p166_v1_seed42"  # the seed is in the name
    sb.write_split(out, res, {"version": "v1"})
    loaded = sb.load_split(out)
    assert set(loaded) == {"train", "val", "test", sb.dev_name(CFG["dev_size"])}
    for k, v in loaded.items():
        assert np.array_equal(v, res["arrays"][k]) and v.dtype == np.int32
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["seed"] == 42 and manifest["sizes"]["test"] == len(loaded["test"])
    assert manifest["groups"] and manifest["files"]["train.npy"] == sb.sha256_of(out / "train.npy")
    assert manifest["region_merges"] and manifest["leakage"]["training_rows_removed_total"] > 0
    with pytest.raises(FileExistsError):
        sb.write_split(out, res, {})  # frozen: refuses to replace
    assert not out.with_name(out.name + ".tmp").exists()
    assert len(sb.load_split_triples(out, edges, "test")) == len(loaded["test"])
    assert sb.dev_name(5000) == "val_dev5k"


# ---------------------------------------------------------------------------------------------
# the checks really fail when they should
# ---------------------------------------------------------------------------------------------
def test_leak_check_fails_if_a_revealing_row_is_left_in_training():
    # person 0 got award 10 (held out); a P1411 row (0, 10) is still in training
    edges = np.array([[0, P166, 10], [0, P1411, 10], [0, OTHER, 11]], dtype=np.int32)
    held = np.array([0])
    train_ok = np.array([False, False, True])
    sb.assert_split_is_clean(edges, train_ok, held, P166)
    with pytest.raises(AssertionError):
        sb.assert_split_is_clean(edges, np.array([False, True, True]), held, P166)
    with pytest.raises(AssertionError):  # reversed direction counts too
        rev = np.array([[0, P166, 10], [10, INV, 0]], dtype=np.int32)
        sb.assert_split_is_clean(rev, np.array([False, True]), held, P166)


def test_a_person_whose_only_edge_is_the_award_can_never_be_in_test():
    # 200 people with ONE award each. Even-numbered people also have another edge; odd-numbered
    # people have nothing else, so their award triple must stay in training. test_fraction 0.5
    # would otherwise put many of them in test, so the repair step has to move them back.
    n = 200
    persons = pd.DataFrame(
        {
            "id": [f"Q{i}" for i in range(n)],
            "eid": np.arange(n),
            "gender": ["female"] * n,
            "region_raw": ["150"] * n,
            "degree": np.ones(n),
            "birth_decade": np.full(n, 1900.0),
            "occupation": ["a"] * n,
            "degree_decile": np.ones(n, dtype=int),
            "era": ["1900"] * n,
        }
    )
    award = [[i, P166, n + (i % 5)] for i in range(n)]
    other = [[i, OTHER, n + 5] for i in range(0, n, 2)]  # only even people have a second edge
    edges = np.array(award + other, dtype=np.int32)
    cfg = {
        **CFG,
        "val_fraction": 0.0,
        "test_fraction": 0.5,
        "min_test_per_group": 1,
        "analysed_genders": ["female"],
        "dev_size": 0,
        "fail_on_smd": False,
    }
    res = sb.build_p166_split(edges, REL2ID, persons, cfg)
    test_people = set(edges[res["arrays"]["test"], 0].tolist())
    assert test_people, "some test triples must remain"
    assert all(p % 2 == 0 for p in test_people)  # every test person has a second edge
    assert res["manifest"]["repair"]["triples_moved_back_to_train"] > 0  # the repair really ran
    assert res["manifest"]["checks"]["every_val_test_person_has_a_training_edge"]


# ---------------------------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------------------------
def test_apportion_adds_up_exactly_and_respects_caps():
    rng = np.random.default_rng(0)
    x = np.array([2.4, 3.3, 0.9, 5.4])
    out = sb.apportion(x, 12, rng.random(4))
    assert out.sum() == 12 and (out >= np.floor(x)).all() and (out <= np.ceil(x)).all()
    capped = sb.apportion(np.array([1.5, 1.5]), 3, rng.random(2), cap=np.array([1, 5]))
    assert capped.tolist() == [1, 2]


def test_plan_region_merges_merges_smallest_first_and_skips_exempt():
    counts = pd.DataFrame(
        {"male": [500, 80, 60, 3000, 900], "female": [120, 20, 10, 800, 90]},
        index=["142", "002", "009", "150", "no_region"],
    )
    mapping, log = sb.plan_region_merges(counts, need=100, exempt={"no_region"})
    assert mapping["no_region"] == "no_region"
    assert mapping["002"] == mapping["009"] == mapping["142"] == "002+009+142"
    assert mapping["150"] == "150"
    assert len(log) == 2 and log[0]["merged_regions"] == ["002", "009"]


def test_plan_region_merges_raises_when_impossible():
    counts = pd.DataFrame({"male": [10, 10], "female": [5, 5]}, index=["a", "b"])
    with pytest.raises(ValueError):
        sb.plan_region_merges(counts, need=100, exempt=set())


def test_leak_drop_mask_matches_apply_leakage_rules():
    edges, _ = make_world(n_people=1500, seed=5)
    rows = np.flatnonzero(edges[:, 1] == P166)
    held = rows[::7]
    mask = sb.leak_drop_mask(edges, held, P166)
    train = np.delete(edges, held, axis=0)
    val, test = edges[held], edges[:0]
    cleaned, _ = apply_leakage_rules(train, val, test, P166, nominated_rel=P1411)
    keep = ~mask
    keep[held] = False  # held rows leave training too
    assert len(cleaned) == int(keep.sum())


def test_strata_never_mix_groups_and_tiny_strata_are_merged():
    df = pd.DataFrame(
        {
            "group": ["a"] * 100 + ["b"] * 100 + ["c"] * 3,
            "degree_decile": [1, 2] * 100 + [1, 1, 2],
            "era": ["x"] * 203,
            "occupation": ["o1"] * 150 + ["o2"] * 53,
        }
    )
    levels = [
        ["group", "degree_decile", "era", "occupation"],
        ["group", "degree_decile", "era"],
        ["group", "degree_decile"],
        ["group"],
    ]
    s = sb.build_strata(df, 30, levels)
    assert (pd.Series(s).groupby(df["group"].to_numpy()).nunique() >= 1).all()
    assert all(len(set(df["group"][s == lab])) == 1 for lab in set(s))  # one group per stratum
    assert (
        pd.Series(s[200:]).str.startswith("L3:")
    ).all()  # the 3-row group falls to the last level


def test_stratified_assign_hits_group_totals_exactly():
    rng = np.random.default_rng(1)
    n = 5000
    group = rng.choice(["g1", "g2", "g3"], n, p=[0.6, 0.3, 0.1])
    stratum = np.array([f"{g}|{k}" for g, k in zip(group, rng.integers(0, 7, n))], dtype=object)
    s = sb.stratified_assign(group, stratum, val_frac=0.2, test_frac=0.1, rng=rng)
    for g in ("g1", "g2", "g3"):
        m = group == g
        assert (s[m] == sb.TEST).sum() == round(0.1 * m.sum())
        assert (s[m] == sb.VAL).sum() == round(0.2 * m.sum())


def test_prepare_persons_maps_ids_and_pools_other_genders():
    cols = {
        "id": "id",
        "gender": "gender_status",
        "region_list": "regions",
        "birth_decade": "birth_decade",
        "occupation": "occupation_class",
        "degree": "degree_noaward",
        "degree_decile": "degree_noaward_decile",
    }
    people = pd.DataFrame(
        {
            "id": ["Q1", "Q2", "Q3", "Q4"],
            "gender_status": ["male", "female", "other_value", "male"],
            "regions": [["150"], [], ["150", "019"], ["002"]],
            "birth_decade": [1900.0, np.nan, 1700.0, 1950.0],
            "occupation_class": ["a", None, "b", "c"],
        }
    )
    cov = pd.DataFrame(
        {
            "id": ["Q1", "Q2", "Q3", "Q4"],
            "degree_noaward": [1, 2, 3, 4],
            "degree_noaward_decile": [1, 2, 3, 4],
        }
    )
    out, info = sb.prepare_persons(
        ["Q1", "Q2", "Q3", "Q4"], people, cov, {"Q1": 10, "Q2": 11, "Q3": 12}, cols
    )
    assert out["eid"].tolist() == [10, 11, 12] and info["dropped_not_in_edge_arrays"] == 1
    assert out["gender"].tolist() == ["male", "female", "other"]
    assert out["region_raw"].tolist() == ["150", "no_region", "multiple"]
    assert out["era"].tolist() == ["1900", "unknown", "pre1800"]
    assert out["occupation"].tolist() == ["a", "unknown", "b"]
