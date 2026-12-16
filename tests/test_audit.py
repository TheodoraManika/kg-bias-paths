"""Tests for src/fairkg/data/audit.py (issue #29).

The first tests use a tiny population of 12 people that is counted BY HAND (see the comments), so
every expected number can be checked with a pencil. The decision tests use the real group counts
of our frozen split p166_v1_seed42 (data/splits/p166_v1_seed42/group_sizes.csv).
"""

import numpy as np
import pandas as pd

from fairkg.data.audit import (
    DESCRIPTIVE,
    DIRECT,
    build_audit_frame,
    decision_table,
    distinct_regions,
    gender_qid_rows,
    group_sizes_table,
    one_region,
    run_audit,
)

COLS = {"id": "id", "gender": "gender_status", "region_list": "regions", "n_awards": "n_awards"}

# id, gender_status, regions, attrs_missing, n_awards
PEOPLE_ROWS = [
    ("a", "female", ["150"], False, 2),
    ("b", "female", ["150", "019"], False, 0),
    ("c", "male", ["019"], False, 1),
    ("d", "male", [], False, 0),
    ("e", "male", ["150"], False, 0),
    ("f", "male", ["150"], False, 3),
    ("g", "other_value", ["002"], False, 0),
    ("h", "multi_valued", [], False, 0),
    ("i", "missing", ["019"], False, 0),
    ("j", "male", ["150"], False, 1),
    ("k", "female", ["002", "009"], False, 0),
    ("l", "missing", [], True, 5),  # no attributes: must not be counted in any group
]
# sampled people and the number of people each one stands for
SAMPLE_ROWS = [("a", 1.0), ("b", 1.0), ("c", 5.0), ("e", 5.0), ("f", 1.0), ("g", 2.0), ("k", 3.0)]


def tiny():
    people = pd.DataFrame(
        PEOPLE_ROWS, columns=["id", "gender_status", "regions", "attrs_missing", "n_awards"]
    )
    cov = people[["id", "n_awards"]]
    people = people.drop(columns="n_awards")
    sample = pd.DataFrame(SAMPLE_ROWS, columns=["id", "sampling_weight"])
    return people, cov, sample


def row(table, scope, by, group):
    r = table[(table.scope == scope) & (table.by == by) & (table.group == group)]
    assert len(r) == 1, (scope, by, group)
    return r.iloc[0]


# the frame
def test_region_labels():
    assert one_region([]) == "no_region"
    assert one_region(["150", "150"]) == "150"
    assert one_region(["002", "009"]) == "multiple"
    assert distinct_regions(["150", "150", "019"]) == ["150", "019"]
    assert distinct_regions([]) == ["no_region"]
    try:  # the same rule as the sampling code, if it is importable
        from fairkg.data.sampling import one_region as sampling_one_region
    except ImportError:
        return
    for r in ([], ["150"], ["150", "150"], ["002", "009"]):
        assert one_region(r) == sampling_one_region(r)


def test_frame_has_one_row_per_person_and_flags_the_sample():
    df = build_audit_frame(*tiny(), COLS)
    assert len(df) == 12 and df["id"].is_unique
    assert df.set_index("id").loc["k", "region"] == "multiple"
    assert df.set_index("id").loc["b", "region"] == "multiple"
    assert df["in_sample"].sum() == 7 and df.set_index("id").loc["c", "sampling_weight"] == 5.0
    assert df.set_index("id").loc["a", "has_award"] and not df.set_index("id").loc["b", "has_award"]


def test_bad_inputs_are_rejected():
    people, cov, sample = tiny()
    bad_sample = pd.concat([sample, pd.DataFrame({"id": ["zzz"], "sampling_weight": [1.0]})])
    for args in (
        (people, cov, bad_sample),  # a sampled person that does not exist
        (people, cov.iloc[1:], sample),  # eligible person "a" has no covariates row
        (people, cov, pd.concat([sample, sample.iloc[:1]])),  # duplicate id in the sample
        (people, cov, pd.DataFrame({"id": ["l"], "sampling_weight": [1.0]})),  # no attributes
    ):
        try:
            build_audit_frame(*args, COLS)
        except ValueError:
            continue
        raise AssertionError("bad input was accepted")


# the size table, counted by hand
def test_full_graph_counts():
    t = group_sizes_table(build_audit_frame(*tiny(), COLS), test_fraction=0.1)
    full = lambda by, g: row(t, "full_graph", by, g)
    # gender: 11 eligible people (l has no attributes and is left out)
    assert full("gender", "female").people_n == 3 and full("gender", "male").people_n == 5
    assert full("gender", "other_value").people_n == 1
    assert full("gender", "multi_valued").people_n == 1 and full("gender", "missing").people_n == 1
    assert t[(t.scope == "full_graph") & (t.by == "gender")].people_n.sum() == 11
    assert abs(full("gender", "male").share_of_people - 5 / 11) < 1e-12
    # award holders: female = a; male = c, f, j
    assert full("gender", "female").award_holders_n == 1
    assert full("gender", "male").award_holders_n == 3
    assert abs(full("gender", "male").award_rate - 3 / 5) < 1e-12
    assert full("gender", "male").p166_facts_weighted == 5  # 1 + 3 + 1
    # one region label per person: the groups add up to everybody
    single = {
        g: full("region_single", g).people_n for g in ("150", "019", "multiple", "no_region", "002")
    }
    assert single == {"150": 4, "019": 2, "multiple": 2, "no_region": 2, "002": 1}
    assert t[(t.scope == "full_graph") & (t.by == "region_single")].people_n.sum() == 11
    # multi-membership: persons b and k count in two regions each
    assert full("region_any", "150").people_n == 5 and full("region_any", "019").people_n == 3
    assert full("region_any", "002").people_n == 2 and full("region_any", "009").people_n == 1
    assert full("region_any", "(more than one region)").people_n == 2
    # gender x region, and the approximate test triples (0.1 x P166 facts)
    assert full("gender_x_region", "male|150").people_n == 3
    assert abs(full("gender_x_region", "male|150").approx_test_triples - 0.4) < 1e-12
    assert abs(full("gender_x_region", "female|150").approx_test_triples - 0.2) < 1e-12
    # the person without attributes is listed on its own row
    ex = row(t, "full_graph", "excluded", "no_attributes")
    assert ex.people_n == 1
    # the approximate test triples exist only where they make sense
    assert t.loc[t.by != "gender_x_region", "approx_test_triples"].isna().all()
    assert t.loc[t.scope == "sample", "approx_test_triples"].isna().all()


def test_sample_counts_are_weighted():
    t = group_sizes_table(build_audit_frame(*tiny(), COLS))
    s = lambda by, g: row(t, "sample", by, g)
    # sampled females: a (w 1), b (w 1), k (w 3); sampled males: c (5), e (5), f (1)
    assert s("gender", "female").people_n == 3 and s("gender", "female").people_weighted == 5
    assert s("gender", "male").people_n == 3 and s("gender", "male").people_weighted == 11
    assert s("gender", "male").award_holders_n == 2  # c and f
    assert s("gender", "male").award_holders_weighted == 6  # 5 + 1
    assert abs(s("gender", "male").award_rate - 6 / 11) < 1e-12
    total = 1 + 1 + 5 + 5 + 1 + 2 + 3
    assert abs(s("gender", "male").share_of_people - 11 / total) < 1e-12
    assert s("region_any", "150").people_n == 4  # a, b, e, f
    assert s("region_any", "150").people_weighted == 8  # 1 + 1 + 5 + 1
    assert not ((t.scope == "sample") & (t.by == "excluded")).any()


def test_gender_qid_rows_must_add_up():
    other = pd.DataFrame({"gender_qid": ["Q48270", "Q123"], "humans": [3, 2]})
    rows, ok = gender_qid_rows(other, {"Q48270": "non-binary"}, n_eligible=100, n_other=5)
    assert ok and rows.iloc[0]["group"] == "Q48270 (non-binary)" and rows.iloc[0]["people_n"] == 3
    assert rows.iloc[1]["group"] == "Q123" and abs(rows.iloc[1]["share_of_people"] - 0.02) < 1e-12
    assert list(rows.columns)[:3] == ["scope", "by", "group"]
    _, ok = gender_qid_rows(other, {}, n_eligible=100, n_other=6)
    assert not ok


# the decision, with the real numbers of the frozen split
# group, gender, region, pool, train, val, test, status   (data/splits/p166_v1_seed42/group_sizes.csv)
REAL = [
    ("female|002+009+142", "female", "002+009+142", 3704, 2964, 370, 370, "ok"),
    ("female|019", "female", "019", 10989, 8791, 1099, 1099, "ok"),
    ("female|150", "female", "150", 9871, 7897, 987, 987, "ok"),
    ("female|multiple", "female", "multiple", 1498, 1198, 150, 150, "descriptive_only"),
    ("female|no_region", "female", "no_region", 924, 740, 92, 92, "descriptive_only"),
    ("male|002+009+142", "male", "002+009+142", 14764, 11812, 1476, 1476, "ok"),
    ("male|019", "male", "019", 45800, 36640, 4580, 4580, "ok"),
    ("male|150", "male", "150", 69580, 55664, 6958, 6958, "ok"),
    ("male|multiple", "male", "multiple", 6439, 5151, 644, 644, "ok_not_required"),
    ("male|no_region", "male", "no_region", 6325, 5061, 632, 632, "ok_not_required"),
    ("other|002+009+142", "other", "002+009+142", 21, 17, 2, 2, "descriptive_only"),
    ("other|019", "other", "019", 54, 44, 5, 5, "descriptive_only"),
    ("other|150", "other", "150", 25, 21, 2, 2, "descriptive_only"),
    ("other|multiple", "other", "multiple", 7, 5, 1, 1, "descriptive_only"),
    ("other|no_region", "other", "no_region", 8, 6, 1, 1, "descriptive_only"),
]  # fmt: skip


def real_manifest(edit=None):
    groups = [
        dict(zip(("group", "gender", "region", "pool", "train", "val", "test", "status"), r))
        for r in REAL
    ]
    if edit:
        edit(groups)
    return {
        "min_test_per_group": 200,
        "exempt_regions": ["multiple", "no_region"],
        "config": {"analysed_genders": ["male", "female"]},
        "groups": groups,
        "fractions": {"test": 0.1},
        "region_map": {"002": "002+009+142", "009": "002+009+142", "142": "002+009+142"},
    }


def pick(decision, level, group):
    r = decision[(decision.level == level) & (decision.group == group)]
    assert len(r) == 1, (level, group)
    return r.iloc[0]


def test_real_split_decision():
    d = decision_table(real_manifest())
    # gender: male and female are compared; every other P21 value together has 11 test triples
    assert pick(d, "gender", "female").test_triples == 2698
    assert pick(d, "gender", "male").test_triples == 14290
    assert pick(d, "gender", "other").test_triples == 11
    assert pick(d, "gender", "female").decision == DIRECT
    assert pick(d, "gender", "male").decision == DIRECT
    assert pick(d, "gender", "other").decision == DESCRIPTIVE
    # the three real regions can be used for a gender comparison; multiple / no_region cannot
    for region in ("002+009+142", "019", "150"):
        assert pick(d, "region", region).decision == DIRECT
    for region in ("multiple", "no_region"):
        assert pick(d, "region", region).decision == DESCRIPTIVE
    # gender x region: exactly the six "ok" groups are compared directly
    gxr = d[d.level == "gender_x_region"]
    assert set(gxr[gxr.decision == DIRECT].group) == {
        f"{g}|{r}" for g in ("female", "male") for r in ("002+009+142", "019", "150")
    }
    # and this agrees with the status the split builder wrote
    assert gxr["agrees_with_split"].all()
    assert d["test_triples"][d.level == "gender"].sum() == 16999  # the size of the test split


def test_the_threshold_is_exactly_200():
    def edit(groups, value=199):
        for g in groups:
            if g["group"] == "female|019":
                g["test"] = value

    d = decision_table(real_manifest(edit))
    assert pick(d, "gender_x_region", "female|019").decision == DESCRIPTIVE
    assert pick(d, "region", "019").decision == DESCRIPTIVE  # nothing to compare males with
    assert pick(d, "gender_x_region", "male|019").decision == DIRECT  # males are still fine
    # the split builder's status is left at "ok" in this fake, so the disagreement is reported
    assert not pick(d, "gender_x_region", "female|019").agrees_with_split

    d = decision_table(real_manifest(lambda g: edit(g, 200)))
    assert pick(d, "gender_x_region", "female|019").decision == DIRECT


def test_a_big_group_is_still_descriptive_if_it_is_not_a_compared_gender_or_region():
    def edit(groups):
        for g in groups:
            if g["group"] in ("other|150", "female|multiple"):
                g["test"] = 5000

    d = decision_table(real_manifest(edit))
    assert pick(d, "gender", "other").decision == DESCRIPTIVE  # not an analysed gender
    assert pick(d, "gender_x_region", "other|150").decision == DESCRIPTIVE
    assert pick(d, "gender_x_region", "female|multiple").decision == DESCRIPTIVE  # not a region
    assert "not a geographic region" in pick(d, "gender_x_region", "female|multiple").reason
    assert pick(d, "region", "multiple").decision == DESCRIPTIVE


def test_people_columns_and_markdown():
    people, cov, sample = tiny()
    groups = [
        dict(zip(("group", "gender", "region", "pool", "train", "val", "test", "status"), r))
        for r in [
            ("female|150", "female", "150", 100, 80, 10, 10, "descriptive_only"),
            ("male|150", "male", "150", 1000, 800, 100, 100, "descriptive_only"),
            ("other|002+009", "other", "002+009", 5, 4, 1, 0, "descriptive_only"),
        ]
    ]
    manifest = {
        "min_test_per_group": 5,
        "exempt_regions": ["multiple", "no_region"],
        "config": {"analysed_genders": ["male", "female"]},
        "groups": groups,
        "fractions": {"test": 0.1},
        "region_map": {"002": "002+009", "009": "002+009"},
        "split_name": "p166_v1_seed42",
    }
    other = pd.DataFrame({"gender_qid": ["Q48270"], "humans": [1]})
    out = run_audit(people, cov, sample, manifest, other, COLS, {"Q48270": "non-binary"})
    d = out["decision"]
    # people per merged group: full graph females in region 150: only a (b has two regions)
    assert pick(d, "gender_x_region", "female|150").people_full == 1
    assert pick(d, "gender_x_region", "female|150").people_sample_weighted == 1
    assert pick(d, "gender_x_region", "male|150").people_full == 3  # e, f, j
    assert pick(d, "gender_x_region", "male|150").people_sample_weighted == 6  # e 5 + f 1
    assert pick(d, "region", "002+009").people_full == 1  # g (single region 002)
    assert pick(d, "gender", "other").people_full == 3  # g, h, i
    # the run log reports what docs/definitions.md section 3.3 asks for
    log = out["run_log"]
    assert log["people_eligible"] == 11 and log["people_without_attributes"] == 1
    assert log["people_with_a_p21_value"] == 10
    assert log["gender_status_counts"]["male"] == 5 and log["sampled_people"] == 7
    assert log["sample_weight_total"] == 18 and out["qid_ok"]
    assert (out["sizes"]["by"] == "gender_qid").sum() == 1
    # the text for the report
    text = out["decision_text"]
    assert "Compared directly" in text and "Reported descriptively only" in text
    assert "`male|150`: 100 test triples" in text and "p166_v1_seed42" in text
    assert list(out["sizes"].columns) == list(group_sizes_table(out["frame"]).columns)


def test_decision_is_deterministic():
    a = decision_table(real_manifest())
    b = decision_table(real_manifest())
    pd.testing.assert_frame_equal(a, b)
    assert np.isfinite(a["min_required"]).all()