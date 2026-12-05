"""Tests for the sample-vs-full comparison (issue #23) in src/fairkg/data/sampling.py.

NEW FILE: save it as tests/test_sampling_compare.py (it does not change tests/test_sampling.py).
It builds a small fake population, draws a sample with the real `draw_sample`, and checks that
`compare_sample_to_full` reports what it should.
"""

import numpy as np
import pandas as pd
import pytest

from fairkg.data.sampling import (
    MODES,
    _smd_of_means,
    _smd_of_shares,
    _weighted_quantiles,
    compare_sample_to_full,
    draw_sample,
    write_sample_vs_full,
)

# same settings style as tests/test_sampling.py
BASE_CFG = {
    "seed": 42,
    "mode": "oversample",
    "sample_size": 6000,
    "keep_award_holders": True,
    "inputs": {"drop_attrs_missing": True},
    "columns": {
        "id": "person_id",
        "gender": "gender",
        "region_list": "regions",
        "region": "region",
        "degree": "degree",
        "birth_decade": "birth_decade",
        "occupation": "occupation_group",
        "n_awards": "n_awards",
    },
    "degree_bins": 10,
    "min_stratum_size": 20,
    "min_per_stratum": 1,
    "oversample": {"min_group_size": 400},
}


def make_people(n=20000, seed=0):
    """A fake population: 3 genders, 4 regions (one tiny), skewed degree, ~7% award holders."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "person_id": np.arange(n),
            "gender": rng.choice(["male", "female", "non-binary"], n, p=[0.8, 0.19, 0.01]),
            "region": rng.choice(
                ["north", "south", "east", "tiny"], n, p=[0.6, 0.25, 0.148, 0.002]
            ),
            "degree": rng.pareto(1.5, n) * 3 + 1,
            "birth_decade": rng.choice([1800, 1850, 1900, 1950, np.nan], n),
            "occupation_group": rng.choice(list("abcdef"), n),
        }
    )
    df["n_awards"] = np.where(rng.random(n) < 0.07, rng.integers(1, 4, n), 0)
    return df


def cfg(**kw):
    return {**BASE_CFG, **kw}


def make_case(**kw):
    people = make_people()
    c = cfg(**kw)
    sample, _ = draw_sample(people, c)
    return people, sample, c

# "Every covariate has |SMD| < 0.1, or the exceptions are listed and explained"
def test_weighted_sample_matches_the_full_data_in_every_mode():
    for mode in MODES:
        people, sample, c = make_case(mode=mode)
        table = compare_sample_to_full(people, sample, c)
        checked = table[table["checked"]]
        assert len(checked) > 20
        assert (checked["status"] == "ok").all(), mode
        assert checked["smd_weighted"].abs().max() < 0.1, mode


def test_raw_oversampled_sample_differs_by_design_and_the_note_says_so():
    people, sample, c = make_case(mode="oversample")
    table = compare_sample_to_full(people, sample, c)
    raw_off = table[table["checked"] & (table["smd_unweighted"].abs() >= 0.1)]
    assert len(raw_off) > 0  # oversampling really changes the raw shares ...
    assert (raw_off["status"] == "ok").all()  # ... but the weighted check still passes
    assert raw_off["note"].str.contains("by design").all()


def test_a_bad_sample_produces_listed_and_explained_exceptions():
    people, sample, c = make_case(mode="oversample")
    sample = sample.assign(sampling_weight=1.0)  # pretend nobody was oversampled: weights wrong
    table = compare_sample_to_full(people, sample, c)
    bad = table[table["status"] == "EXCEPTION"]
    assert len(bad) > 0
    assert bad["note"].str.contains("explain in the report").all()


def test_rare_categories_are_listed_but_not_checked():
    people, sample, c = make_case()
    table = compare_sample_to_full(people, sample, c)
    tiny = table[(table["covariate"] == "region") & (table["level"] == "tiny")]
    assert len(tiny) == 1 and not tiny["checked"].iloc[0]
    assert tiny["status"].iloc[0] == "listed" and "rare category" in tiny["note"].iloc[0]

# "Degree quantiles (10/50/90/99) and award rate by gender and by region side by side"
def test_degree_quantiles_are_reported_overall_by_gender_and_by_region():
    people, sample, c = make_case()
    table = compare_sample_to_full(people, sample, c)
    q = table[table["section"] == "degree_quantile"]
    assert set(q["stat"]) == {"q10", "q50", "q90", "q99"}
    assert set(q["by"]) == {"all", "gender", "region"}
    assert set(q.loc[q["by"] == "gender", "group"]) == {"male", "female", "non-binary"}
    assert set(q.loc[q["by"] == "region", "group"]) == {"north", "south", "east", "tiny"}
    # the full-data median degree must equal what the same function gives on the raw table
    row = q[(q["by"] == "all") & (q["stat"] == "q50")].iloc[0]
    assert row["full"] == _weighted_quantiles(people["degree"], np.ones(len(people)), [0.5])[0]
    # the three values sit side by side in one row
    assert {"full", "sample_weighted", "sample_unweighted"} <= set(q.columns)


def test_award_rate_by_gender_and_region_matches_the_full_data_after_weighting():
    people, sample, c = make_case()
    table = compare_sample_to_full(people, sample, c)
    a = table[table["section"] == "award_rate"]
    assert set(a["by"]) == {"all", "gender", "region"}
    overall = a[a["by"] == "all"].iloc[0]
    assert abs(overall["full"] - (people["n_awards"] > 0).mean()) < 1e-12
    # every award holder is kept (weight 1), so the weighted rate is exactly the full rate
    assert (a["full"] - a["sample_weighted"]).abs().max() < 1e-9
    # the raw sample has a much higher rate than the full data (holders are all kept)
    assert overall["sample_unweighted"] > overall["full"]

# helpers, saving and errors
def test_weighted_quantiles_respect_weights_and_ignore_missing_values():
    assert _weighted_quantiles([1, 2, 3, 4], [1, 1, 1, 1], [0.5]) == [2.0]
    assert _weighted_quantiles([1, 2, 3, 4], [1, 1, 1, 7], [0.5]) == [4.0]  # the 4 counts 7 times
    assert _weighted_quantiles([5, np.nan, 7], [1, 1, 1], [0.1, 0.99]) == [5.0, 7.0]
    assert np.isnan(_weighted_quantiles([np.nan], [1], [0.5])[0])


def test_smd_helpers():
    assert _smd_of_shares(0.3, 0.3) == 0.0
    assert _smd_of_shares(0.0, 0.0) == 0.0  # no division by zero
    assert _smd_of_shares(0.6, 0.4) > 0.3
    assert _smd_of_means(10.0, 4.0, 10.0, 4.0) == 0.0
    assert abs(_smd_of_means(12.0, 4.0, 10.0, 4.0) - 1.0) < 1e-12  # 2 apart, spread 2


def test_the_table_is_saved_as_csv_with_all_columns(tmp_path):
    people, sample, c = make_case()
    table = compare_sample_to_full(people, sample, c)
    out = write_sample_vs_full(table, tmp_path / "reports" / "tables" / "sample_vs_full.csv")
    back = pd.read_csv(out, keep_default_na=False)
    assert list(back.columns) == list(table.columns)
    assert len(back) == len(table)
    assert {"category_share", "numeric_mean", "degree_quantile", "award_rate"} == set(
        back["section"]
    )


def test_sample_with_people_that_are_not_in_the_full_table_is_rejected():
    people, sample, c = make_case()
    alien = sample.iloc[[0]].copy()
    alien["person_id"] = 10**9
    with pytest.raises(ValueError):
        compare_sample_to_full(people, pd.concat([sample, alien], ignore_index=True), c)