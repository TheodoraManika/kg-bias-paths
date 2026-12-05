"""Tests for src/fairkg/data/disparity.py (issues 3.2 and 2.13 / #27).

NEW FILE: save it as tests/test_disparity.py.

Main idea of the first tests: a person with weight 3 counts exactly like three identical people.
So we can check the fast engine against a slow, obviously-correct calculation (repeat every
person `weight` times, then use plain pandas / numpy / scipy).
"""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from fairkg.data.disparity import (
    DisparityEngine,
    build_frame,
    compare_runs,
    degree_histogram,
    disparity_table,
    gap_pairs,
    summarize_comparison,
)


def make_frame(n=3000, seed=0, weighted=True):
    """A fake sample: genders, regions, occupations, skewed degree, award holders."""
    rng = np.random.default_rng(seed)
    gender = rng.choice(["male", "female", "other_value"], n, p=[0.6, 0.38, 0.02])
    # women have a slightly lower degree and award rate so that the gaps are not zero
    degree = np.floor(rng.pareto(1.5, n) * 3 + 1) - (gender == "female")
    return pd.DataFrame(
        {
            "id": [f"Q{i}" for i in range(n)],
            "gender": gender,
            "region": rng.choice(["150", "019", "002"], n, p=[0.5, 0.4, 0.1]),
            "occupation": rng.choice(["arts", "science", "sport"], n),
            "degree": np.maximum(degree, 0),
            "n_facts": rng.integers(1, 30, n).astype(float),
            "has_award": rng.random(n) < np.where(gender == "female", 0.06, 0.09),
            "weight": rng.integers(1, 6, n).astype(float) if weighted else np.ones(n),
        }
    )


def expand(df):
    """Repeat every person `weight` times (the slow, obviously-correct way)."""
    return df.loc[df.index.repeat(df["weight"].astype(int))].reset_index(drop=True)


def get(table, measure, by, group):
    row = table[(table.measure == measure) & (table.by == by) & (table.group == group)]
    assert len(row) == 1, (measure, by, group)
    return row.iloc[0]


# --------------------------------------------------------------------------------------------
# the numbers are right
# --------------------------------------------------------------------------------------------
def test_point_estimates_match_the_slow_calculation():
    df = make_frame()
    big = expand(df)
    table = disparity_table(df, region_reference="150", n_boot=5)
    for by, key in (("gender", big["gender"]), ("region", big["region"])):
        for group, part in big.groupby(key):
            assert abs(get(table, "award_rate", by, group).estimate - part["has_award"].mean()) < 1e-9
            assert abs(get(table, "degree_mean", by, group).estimate - part["degree"].mean()) < 1e-9
            assert abs(get(table, "n_facts_mean", by, group).estimate - part["n_facts"].mean()) < 1e-9
            for measure, q in (("degree_median", 0.5), ("degree_p90", 0.9)):
                want = np.quantile(part["degree"], q, method="inverted_cdf")
                assert get(table, measure, by, group).estimate == want, (measure, group)
            want = np.quantile(part["n_facts"], 0.5, method="inverted_cdf")
            assert get(table, "n_facts_median", by, group).estimate == want
            for occ, share in part["occupation"].value_counts(normalize=True).items():
                got = get(table, f"occupation_rate:{occ}", by, group).estimate
                assert abs(got - share) < 1e-9


def test_gap_rows_are_group_a_minus_group_b_and_ks_matches_scipy():
    df = make_frame()
    big = expand(df)
    table = disparity_table(df, n_boot=5)
    f, m = big[big.gender == "female"], big[big.gender == "male"]
    gap = get(table, "gap:award_rate", "gender", "female - male").estimate
    assert abs(gap - (f["has_award"].mean() - m["has_award"].mean())) < 1e-9
    ks = get(table, "ks_degree", "gender", "female vs male").estimate
    assert abs(ks - ks_2samp(f["degree"], m["degree"]).statistic) < 1e-9
    # inside one region too
    r = "019"
    fr = big[(big.gender == "female") & (big.region == r)]["degree"]
    mr = big[(big.gender == "male") & (big.region == r)]["degree"]
    got = get(table, "ks_degree", "gender_x_region", f"female|{r} vs male|{r}").estimate
    assert abs(got - ks_2samp(fr, mr).statistic) < 1e-9
    assert ("region", "002", "150") in gap_pairs(df, "150")  # every region vs the reference


def test_counts_in_the_table():
    df = make_frame()
    table = disparity_table(df, n_boot=3)
    row = get(table, "award_rate", "gender", "female")
    assert row.n_people == (df.gender == "female").sum()
    assert abs(row.weighted_n - df.loc[df.gender == "female", "weight"].sum()) < 1e-9


# --------------------------------------------------------------------------------------------
# the confidence intervals
# --------------------------------------------------------------------------------------------
def test_bootstrap_is_reproducible_and_intervals_contain_the_estimate():
    df = make_frame(n=2000)
    a = disparity_table(df, n_boot=60, boot_seed=1)
    b = disparity_table(df, n_boot=60, boot_seed=1)
    c = disparity_table(df, n_boot=60, boot_seed=2)
    pd.testing.assert_frame_equal(a, b)  # same seed, same table
    assert not np.allclose(a["ci_low"].fillna(0), c["ci_low"].fillna(0))
    ok = a.dropna(subset=["ci_low", "ci_high", "estimate"])
    assert (ok["ci_low"] <= ok["ci_high"]).all()
    rates = ok[ok.measure == "award_rate"]
    assert ((rates.ci_low <= rates.estimate + 1e-9) & (rates.estimate <= rates.ci_high + 1e-9)).all()


def test_more_people_give_narrower_intervals():
    small = disparity_table(make_frame(n=1000, seed=4), n_boot=100)
    large = disparity_table(make_frame(n=8000, seed=4), n_boot=100)
    s = get(small, "gap:award_rate", "gender", "female - male")
    big = get(large, "gap:award_rate", "gender", "female - male")
    assert (big.ci_high - big.ci_low) < (s.ci_high - s.ci_low)


def test_ci_covers_the_true_value_most_of_the_time():
    """Draw many samples from one population; the 95% CI should cover the truth ~95% of times."""
    rng = np.random.default_rng(0)
    pop = make_frame(n=40000, seed=9, weighted=False)
    truth = pop.loc[pop.gender == "female", "has_award"].mean() - pop.loc[
        pop.gender == "male", "has_award"
    ].mean()
    hits, trials = 0, 40
    for _ in range(trials):
        smp = pop.sample(1500, random_state=int(rng.integers(1e9)))
        t = disparity_table(smp, n_boot=120, boot_seed=int(rng.integers(1e9)))
        row = get(t, "gap:award_rate", "gender", "female - male")
        hits += row.ci_low <= truth <= row.ci_high
    assert hits / trials >= 0.80  # generous: 40 trials are few


def test_weights_matter():
    df = make_frame()
    plain = disparity_table(df.assign(weight=1.0), n_boot=3)
    weighted = disparity_table(df, n_boot=3)
    a = get(plain, "award_rate", "gender", "female").estimate
    b = get(weighted, "award_rate", "gender", "female").estimate
    assert a != b


def test_a_group_with_one_gender_missing_does_not_crash():
    df = make_frame()
    df = df[df.gender != "female"]  # no women at all: no gender gap can be computed
    table = disparity_table(df, n_boot=3)
    assert not table["measure"].eq("gap:award_rate").loc[table["by"] == "gender"].any()


# --------------------------------------------------------------------------------------------
# preparing the data and the figure
# --------------------------------------------------------------------------------------------
def test_build_frame_joins_weights_and_flags_award_holders(tmp_path):
    cols = {
        "id": "id", "gender": "gender_status", "region": "region", "occupation": "occupation_class",
        "degree": "degree_noaward", "n_awards": "n_awards",
    }  # fmt: skip
    people = pd.DataFrame(
        {
            "id": ["Q1", "Q2", "Q3"],
            "gender_status": ["male", "female", "male"],
            "region": ["150", "019", "150"],
            "occupation_class": ["arts", None, "sport"],
            "degree_noaward": [3, 5, 7],
            "n_awards": [0, 2, 1],
        }
    )
    sample = pd.DataFrame({"id": ["Q2", "Q1"], "sampling_weight": [1.0, 9.0]})
    facts = pd.DataFrame({"id": ["Q1", "Q2", "Q3"], "n_facts": [10, 20, 30]})
    df = build_frame(people, sample, facts, cols)
    assert df["id"].tolist() == ["Q2", "Q1"]
    assert df["has_award"].tolist() == [True, False]
    assert df["occupation"].tolist() == ["unknown", "arts"]
    assert df["weight"].tolist() == [1.0, 9.0] and df["n_facts"].tolist() == [20.0, 10.0]
    try:
        build_frame(people, pd.DataFrame({"id": ["Q9"], "sampling_weight": [1.0]}), facts, cols)
        raise AssertionError("an unknown person must be rejected")
    except ValueError:
        pass
    path = tmp_path / "fig" / "hist.png"
    degree_histogram(make_frame(500), path)
    assert path.exists() and path.stat().st_size > 1000


# --------------------------------------------------------------------------------------------
# #27: comparing runs
# --------------------------------------------------------------------------------------------
def run_tables(n_boot=60):
    """Two sample sizes x two seeds, drawn from ONE population, so the hypothesis is true."""
    pop = make_frame(n=60000, seed=21, weighted=False)
    tables, meta = {}, []
    for size in (3000, 9000):
        for seed in (1, 2):
            smp = pop.sample(size, random_state=seed)
            name = f"seed{seed}_n{size}"
            tables[name] = disparity_table(smp, n_boot=n_boot, boot_seed=seed)
            meta.append({"run": name, "seed": seed, "size": size})
    return tables, pd.DataFrame(meta), pop


def test_runs_from_the_same_population_agree_within_their_intervals():
    tables, meta, _ = run_tables()
    cmp = compare_runs(tables, meta)
    gaps = cmp[cmp.is_gap & cmp.in_all_runs]
    # most numbers agree; with hundreds of numbers a few chance misses are expected
    assert gaps["all_cis_overlap"].mean() > 0.9
    gap_row = cmp[(cmp.measure == "gap:award_rate") & (cmp.by == "gender")].iloc[0]
    assert gap_row.n_runs == 4 and gap_row.all_cis_overlap
    assert {"est_mean_3000", "est_sd_3000", "est_mean_9000", "size_diff"} <= set(cmp.columns)
    s = summarize_comparison(cmp)
    assert s["gaps_and_ks"]["numbers"] > 10 and s["levels"]["numbers"] > 10


def test_a_biased_run_is_detected():
    tables, meta, pop = run_tables()
    # one run is drawn from a biased sample: almost no women with awards
    biased = pop[~((pop.gender == "female") & pop.has_award)].sample(9000, random_state=5)
    tables["seed1_n9000"] = disparity_table(biased, n_boot=60, boot_seed=1)
    cmp = compare_runs(tables, meta)
    row = cmp[(cmp.measure == "gap:award_rate") & (cmp.by == "gender")].iloc[0]
    assert not row.all_cis_overlap
    assert "gap:award_rate / gender / female - male" in summarize_comparison(cmp)[
        "gaps_and_ks"
    ]["not_overlapping"]


def test_engine_is_deterministic_and_keys_are_unique():
    df = make_frame()
    e1, e2 = DisparityEngine(df), DisparityEngine(df)
    assert np.array_equal(e1.point, e2.point, equal_nan=True)
    assert len(set(e1.keys)) == len(e1.keys) == len(e1.point) == len(e1.meta)