"""Tests for the evaluation cache (issue #38): src/fairkg/eval/eval_cache.py.

Every test uses a small FAKE graph from `make_world`, so they run in about a second and need no
data files. The fake graph has the cases that matter on purpose:
  * a person with SEVERAL awards in different splits (so the filter lists are not empty),
  * the same fact twice (a duplicate triple must be filtered only once),
  * an award that appears only in the test split (it must still be a candidate),
  * regions that the split merged ("002+009"), and a person with several regions ("multiple"),
  * a gender other than male/female (pooled as "other").
Every result is compared with a slow, obviously-correct version written with plain loops.
"""

import json

import numpy as np
import pandas as pd
import pytest

from fairkg.eval import eval_cache as ec

P166, P106, OTHER = 0, 1, 2
REL2ID = {"P166": P166, "P106": P106, "OTHER": OTHER}
COLS = {
    "id": "id",
    "gender": "gender_status",
    "region_list": "regions",
    "birth_decade": "birth_decade",
    "occupation": "occupation_class",
    "degree_decile": "degree_noaward_decile",
}


def make_world(seed: int = 0):
    """A fake graph: people 0..59, awards 100..119, occupations 200..209, places 300..309."""
    rng = np.random.default_rng(seed)
    rows, split_of = [], []  # split_of: "train", "val", "test" for each row
    for p in range(60):
        n_aw = 1 + p % 4  # 1 to 4 awards each
        for a in rng.choice(np.arange(100, 119), size=n_aw, replace=False):
            rows.append((p, P166, int(a)))
            split_of.append(rng.choice(["train", "train", "val", "test"]))
        rows.append((p, P106, 200 + p % 10))
        split_of.append("train")
        for _ in range(p % 5):  # different degrees
            rows.append((p, OTHER, 300 + int(rng.integers(10))))
            split_of.append("train")
    # Award 119 appears ONLY in the test split: it must still be a candidate.
    rows.append((0, P166, 119))
    split_of.append("test")
    # A duplicate fact (person 1's first award once more, in train).
    first = next(r for r in rows if r[0] == 1 and r[1] == P166)
    rows.append(first)
    split_of.append("train")

    edges = np.array(rows, dtype=np.int32)
    split_of = np.array(split_of)
    split = {
        "train": np.flatnonzero(split_of == "train"),
        "val": np.flatnonzero(split_of == "val"),
        "test": np.flatnonzero(split_of == "test"),
    }
    split["val_dev5k"] = split["val"][::2]  # a subset of val, like the real dev sample

    # People table: Q-numbers "Q<p>", genders, region lists (as numpy arrays, like parquet gives).
    genders = ["male", "female", "male", "other_value"]
    region_lists = [["150"], ["002"], ["009"], ["150", "142"], []]
    people = pd.DataFrame(
        {
            "id": [f"Q{p}" for p in range(60)],
            "gender_status": [genders[p % 4] for p in range(60)],
            "regions": [np.array(region_lists[p % 5]) for p in range(60)],
            "birth_decade": [1900 + 10 * (p % 8) if p % 7 else None for p in range(60)],
            "occupation_class": [["music", "literature", None][p % 3] for p in range(60)],
        }
    )
    cov = pd.DataFrame(
        {"id": people["id"], "degree_noaward_decile": [1 + p % 10 for p in range(60)]}
    )
    entity2id = {f"Q{p}": p for p in range(60)}
    region_map = {"002": "002+009", "009": "002+009", "150": "150", "142": "142"}
    return edges, split, people, cov, entity2id, region_map


def build(world=None):
    edges, split, people, cov, entity2id, region_map = world or make_world()
    return ec.build_eval_cache(edges, REL2ID, split, people, cov, entity2id, COLS, region_map)


# ---------------------------------------------------------------------------------------------
# candidate sets
# ---------------------------------------------------------------------------------------------
def test_candidates_are_all_award_and_occupation_tails():
    edges = make_world()[0]
    res = build()
    a = res["arrays"]
    assert a["candidates_P166"].tolist() == sorted(set(edges[edges[:, 1] == P166, 2]))
    assert a["candidates_P106"].tolist() == sorted(set(edges[edges[:, 1] == P106, 2]))
    assert 119 in a["candidates_P166"]  # the test-only award is a candidate too
    assert 200 not in a["candidates_P166"]  # an occupation is never an award candidate


def test_to_positions_rejects_non_candidates():
    with pytest.raises(ValueError):
        ec.to_positions(np.array([3, 5, 9], dtype=np.int32), np.array([5, 6]))


# ---------------------------------------------------------------------------------------------
# filter lists
# ---------------------------------------------------------------------------------------------
def slow_filter(edges, head, tail, candidates):
    """The obvious version: every other award of this person, from all splits."""
    true = {int(t) for h, r, t in edges if h == head and r == P166}
    return sorted(int(np.searchsorted(candidates, t)) for t in true - {int(tail)})


def test_filter_lists_match_the_slow_version():
    edges, split, *_ = world = make_world()
    a = build(world)["arrays"]
    cand = a["candidates_P166"]
    for name in ("val", "test", "val_dev5k"):
        ptr, idx = a[f"{name}_filter_ptr"], a[f"{name}_filter_idx"]
        assert len(ptr) == len(split[name]) + 1
        for i, row in enumerate(split[name]):
            h, _, t = edges[row]
            got = sorted(idx[ptr[i] : ptr[i + 1]].tolist())
            assert got == slow_filter(edges, h, t, cand), (name, i)
            # the query's own answer is never filtered away
            assert a[f"{name}_target"][i] not in got
            assert cand[a[f"{name}_target"][i]] == t


def test_filter_lists_are_not_all_empty():
    a = build()["arrays"]
    assert len(a["test_filter_idx"]) > 0  # people with several awards exist


def test_query_must_be_a_known_fact():
    known_h, known_p = np.array([1, 1]), np.array([0, 2], dtype=np.int32)
    with pytest.raises(ValueError):
        ec.filter_lists(known_h, known_p, np.array([1]), np.array([1]))  # answer 1 is not known


# ---------------------------------------------------------------------------------------------
# bookkeeping
# ---------------------------------------------------------------------------------------------
def test_persons_groups_follow_the_split_rules():
    res = build()
    a, labels = res["arrays"], res["manifest"]["labels"]
    gender = np.array(labels["gender"], dtype=object)[a["persons_gender"]]
    region = np.array(labels["region"], dtype=object)[a["persons_region"]]
    raw = np.array(labels["region_raw"], dtype=object)[a["persons_region_raw"]]
    for k, eid in enumerate(a["persons_eid"]):
        p = int(eid)
        assert gender[k] == ["male", "female", "male", "other"][p % 4]  # other_value -> other
        expected_raw = ["150", "002", "009", "multiple", "no_region"][p % 5]
        assert raw[k] == expected_raw
        merged = {"002": "002+009", "009": "002+009"}.get(expected_raw, expected_raw)
        assert region[k] == merged
        assert a["persons_qid"][k] == f"Q{p}"


def test_training_degree_counts_train_rows_only():
    edges, split, *_ = world = make_world()
    a = build(world)["arrays"]
    train = edges[split["train"]]
    for k, eid in enumerate(a["persons_eid"]):
        slow = int((train[:, 0] == eid).sum() + (train[:, 2] == eid).sum())
        assert a["persons_degree_train"][k] == slow
    b = a["persons_degree_bucket"]
    assert b.min() >= 1 and b.max() <= 10
    # a higher degree never gets a lower bucket
    order = np.argsort(a["persons_degree_train"], kind="stable")
    assert (np.diff(b[order]) >= 0).all()


def test_query_person_index_points_to_the_right_person():
    edges, split, *_ = world = make_world()
    a = build(world)["arrays"]
    for name in ("val", "test"):
        assert (a["persons_eid"][a[f"{name}_person"]] == edges[split[name], 0]).all()


def test_missing_birth_decade_uses_the_missing_code():
    a = build()["arrays"]
    p7 = int(np.flatnonzero(a["persons_eid"] == 7)[0]) if 7 in a["persons_eid"] else None
    if p7 is not None:  # person 7 has no birth decade (p % 7 == 0)
        assert a["persons_birth_decade"][p7] == ec.MISSING


# ---------------------------------------------------------------------------------------------
# writing, loading, and using it like evaluate.py
# ---------------------------------------------------------------------------------------------
def write_and_load(tmp_path, split_files=None):
    res = build()
    split_dir = tmp_path / "splits" / "p166_v1_seed42"
    split_dir.mkdir(parents=True)
    split_files = split_files or {"test.npy": "aaa", "val.npy": "bbb"}
    (split_dir / "manifest.json").write_text(json.dumps({"files": split_files}))
    out = ec.cache_dir_for(tmp_path / "cache", split_dir)
    ec.write_eval_cache(out, res, {"split_files_sha256": {"test.npy": "aaa", "val.npy": "bbb"}})
    return res, out, split_dir


def test_roundtrip_and_fast_load(tmp_path):
    res, out, split_dir = write_and_load(tmp_path)
    assert out.name == "eval_p166_v1_seed42"
    cache = ec.load_eval_cache(out, split_dir=split_dir)
    assert cache.manifest["load_seconds"] < 10
    for name, arr in res["arrays"].items():
        if name.startswith("persons_"):
            np.testing.assert_array_equal(cache.persons[name.removeprefix("persons_")], arr)
    t = cache.queries["test"]
    np.testing.assert_array_equal(t.filter_idx, res["arrays"]["test_filter_idx"])
    assert len(t) == len(res["arrays"]["test_rows"])
    df = cache.query_frame("test")
    assert len(df) == len(t) and set(df["gender"]) <= {"male", "female", "other"}


def test_refuses_to_overwrite_and_detects_a_stale_split(tmp_path):
    res, out, split_dir = write_and_load(tmp_path)
    with pytest.raises(FileExistsError):
        ec.write_eval_cache(out, res, {})
    (split_dir / "manifest.json").write_text(json.dumps({"files": {"test.npy": "CHANGED"}}))
    with pytest.raises(ValueError, match="different version"):
        ec.load_eval_cache(out, split_dir=split_dir)


def test_filtered_rank_with_the_cache_matches_a_slow_rank(tmp_path):
    """End to end: score with random numbers, filter with batch_filter, compare to loops."""
    edges = make_world()[0]
    _, out, split_dir = write_and_load(tmp_path)
    cache = ec.load_eval_cache(out, split_dir=split_dir)
    t = cache.queries["test"]
    cand = cache.candidates["P166"]
    rng = np.random.default_rng(1)
    scores = rng.random((len(t), len(cand)))

    # fast: the way evaluate.py should do it (one vectorised assignment per batch)
    s = scores.copy()
    r, c = t.batch_filter(0, len(t))
    s[r, c] = -np.inf
    target_score = s[np.arange(len(t)), t.target]
    fast_rank = 1 + (s > target_score[:, None]).sum(axis=1)

    # slow: loop over queries and candidates
    for i in range(len(t)):
        h, tail = t.heads[i], t.tails[i]
        others = {int(x) for hh, rr, x in edges if hh == h and rr == P166} - {int(tail)}
        better = sum(
            1
            for j, e in enumerate(cand)
            if int(e) not in others and scores[i, j] > scores[i, t.target[i]]
        )
        assert fast_rank[i] == 1 + better

    # a batch in the middle gives the same entries as the full set
    r2, c2 = t.batch_filter(2, 5)
    for k, i in enumerate(range(2, 5)):
        assert sorted(c2[r2 == k].tolist()) == sorted(t.filter_of(i).tolist())