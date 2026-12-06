"""Tests for the synthetic graph (issue #35): src/fairkg/data/synthetic.py.

The generator plants three kinds of bias with known strength, each switched on independently:
  beta_direct    women get awards at a lower rate, whatever their degree   (gender -> award)
  beta_pop       women have fewer connections (lower degree), and a lower degree means fewer
                 awards                                                   (gender -> degree -> award)
  proxy_strength a relation whose targets reveal the gender without a gender edge
All effects are on the log scale: log(mean awards of women / mean awards of men).
The tests recover the planted values from the generated data, within a sampling tolerance.
"""

import time

import numpy as np
import pandas as pd
import pytest
import torch

from fairkg import training
from fairkg.data import synthetic as syn
from fairkg.data.graph import count_heldout_pairs
from fairkg.utils.config import apply_overrides, load_config

N = 30_000  # large enough that the sampling error of a log-ratio is about 0.01


def world(**kwargs) -> syn.SyntheticWorld:
    return syn.generate(syn.SyntheticConfig(n_people=N, seed=1, **kwargs))


def log_gap(people: pd.DataFrame, column: str = "n_awards") -> float:
    """log(mean of women / mean of men)."""
    means = people.groupby("gender")[column].mean()
    return float(np.log(means["female"] / means["male"]))


def gap_within_degree(people: pd.DataFrame) -> float:
    """The same gap inside bins of equal degree (the average over the bins, weighted)."""
    bins = pd.qcut(people["degree"], 10, duplicates="drop")
    gaps, weights = [], []
    for _, part in people.groupby(bins, observed=True):
        means = part.groupby("gender")["n_awards"].mean()
        if len(means) == 2 and (means > 0).all():
            gaps.append(np.log(means["female"] / means["male"]))
            weights.append(len(part))
    return float(np.average(gaps, weights=weights))


# ---- the planted effects are recovered ---------------------------------------------------------


def test_with_nothing_switched_on_there_is_no_gap() -> None:
    people = world().people
    assert log_gap(people) == pytest.approx(0.0, abs=0.04)
    assert log_gap(people, "degree") == pytest.approx(0.0, abs=0.03)


def test_direct_bias_alone_gives_the_planted_gap_inside_every_degree_bin() -> None:
    people = world(beta_direct=0.5).people
    assert log_gap(people) == pytest.approx(-0.5, abs=0.04)
    assert gap_within_degree(people) == pytest.approx(-0.5, abs=0.06)
    assert log_gap(people, "degree") == pytest.approx(0.0, abs=0.03)  # degree is not affected


def test_popularity_bias_alone_gives_the_gap_only_through_the_degree() -> None:
    people = world(beta_pop=0.4).people
    assert log_gap(people, "degree") < -0.3  # women have fewer connections
    assert log_gap(people) == pytest.approx(-0.4, abs=0.05)  # and so fewer awards ...
    assert gap_within_degree(people) == pytest.approx(0.0, abs=0.07)  # ... but not given degree


def test_both_biases_add_up_on_the_log_scale() -> None:
    w = world(beta_direct=0.3, beta_pop=0.4)
    assert log_gap(w.people) == pytest.approx(-0.7, abs=0.06)
    truth = w.truth
    assert truth["direct_effect"] == pytest.approx(-0.3)
    assert truth["indirect_effect"] == pytest.approx(-0.4)
    assert truth["total_effect"] == pytest.approx(-0.7)


def proxy_accuracy(w: syn.SyntheticWorld) -> float:
    """Guess the gender of a person from the proxy entities they link to (the majority half)."""
    return syn.proxy_guess_accuracy(w)


def test_the_proxy_reveals_gender_only_when_its_strength_is_on() -> None:
    assert proxy_accuracy(world(proxy_strength=0.0)) == pytest.approx(0.5, abs=0.03)
    assert proxy_accuracy(world(proxy_strength=1.0)) > 0.99
    assert 0.6 < proxy_accuracy(world(proxy_strength=0.6)) < 0.95


def test_no_edge_of_the_graph_names_the_gender() -> None:
    w = world(beta_direct=0.3, proxy_strength=1.0)
    assert set(w.edges[:, 1].tolist()) == {1, 2, 3}  # facts, proxy, occupation: no gender relation
    assert set(syn.RELATIONS) == {"P166", "has_fact", "proxy", "occupation"}


# ---- the data itself ---------------------------------------------------------------------------


def test_the_same_seed_gives_the_same_graph_and_another_seed_another() -> None:
    config = syn.SyntheticConfig(n_people=500, beta_direct=0.3, seed=3)
    a, b = syn.generate(config), syn.generate(config)
    assert np.array_equal(a.edges, b.edges) and np.array_equal(a.awards, b.awards)
    c = syn.generate(syn.SyntheticConfig(n_people=500, beta_direct=0.3, seed=4))
    assert not np.array_equal(a.awards, c.awards)


def test_awards_are_distinct_per_person_and_follow_the_occupation() -> None:
    w = syn.generate(syn.SyntheticConfig(n_people=3000, seed=2))
    pairs = w.awards[:, :2]
    assert len({tuple(p) for p in pairs.tolist()}) == len(pairs)  # no duplicated (person, award)
    people = w.people.set_index("id")
    per = w.config.n_awards // w.config.n_occupations
    home = (pairs[:, 1] - w.first_award) // per == people.loc[pairs[:, 0], "occupation"].to_numpy()
    assert 0.7 < home.mean() < 0.95  # most awards come from the person's own occupation


def test_the_degree_counts_the_edges_that_are_not_awards() -> None:
    w = syn.generate(syn.SyntheticConfig(n_people=400, seed=2))
    expected = np.bincount(w.edges[:, 0], minlength=w.num_nodes)[: w.config.n_people]
    assert w.people["degree"].to_numpy().tolist() == expected.tolist()


def test_a_world_is_saved_once_and_loaded_unchanged(tmp_path) -> None:
    w = syn.generate(syn.SyntheticConfig(n_people=300, beta_pop=0.2, seed=5))
    syn.save_synthetic(w, tmp_path / "w")
    back = syn.load_synthetic(tmp_path / "w")
    assert np.array_equal(back.edges, w.edges) and np.array_equal(back.awards, w.awards)
    pd.testing.assert_frame_equal(back.people, w.people)
    assert back.truth == w.truth and back.config == w.config
    with pytest.raises(FileExistsError):
        syn.save_synthetic(w, tmp_path / "w")  # never regenerated or overwritten by accident


def test_generation_takes_well_under_a_minute_at_the_default_size() -> None:
    start = time.perf_counter()
    syn.to_training_data(syn.generate(syn.SyntheticConfig()))
    assert time.perf_counter() - start < 60


# ---- the split and the evaluation queries ------------------------------------------------------


@pytest.fixture(scope="module")
def small_world() -> syn.SyntheticWorld:
    return syn.generate(syn.SyntheticConfig(n_people=1500, beta_direct=0.3, seed=7))


def test_val_and_test_awards_are_not_in_the_graph(small_world) -> None:
    data = syn.to_training_data(small_world)
    held = np.concatenate([np.stack([q.heads, q.tails], axis=1) for q in (data.val, data.test)])
    assert len(held) > 100
    assert count_heldout_pairs(data.graph, held) == 0


def test_the_three_splits_are_disjoint_and_cover_every_award(small_world) -> None:
    data = syn.to_training_data(small_world)
    total = len(small_world.awards)
    train = {tuple(t) for t in data.train_triples[:, [0, 2]].tolist()}
    val = set(zip(data.val.heads.tolist(), data.val.tails.tolist(), strict=True))
    test = set(zip(data.test.heads.tolist(), data.test.tails.tolist(), strict=True))
    assert not (train & val) and not (train & test) and not (val & test)
    assert len(train) + len(val) + len(test) == total
    assert abs(len(val) / total - 0.1) < 0.02 and abs(len(test) / total - 0.1) < 0.02


def test_the_queries_rank_all_awards_and_filter_the_persons_other_awards(small_world) -> None:
    data = syn.to_training_data(small_world)
    assert data.candidates.tolist() == list(
        range(small_world.first_award, small_world.first_award + small_world.config.n_awards)
    )
    truth = {}
    for person, award, _ in small_world.awards.tolist():
        truth.setdefault(person, set()).add(award - small_world.first_award)
    queries = data.test
    assert (
        queries.heads.tolist() and queries.tails - small_world.first_award == queries.target
    ).all()
    for i in range(len(queries)):
        others = set(queries.filter_of(i).tolist())
        assert others == truth[int(queries.heads[i])] - {int(queries.target[i])}


# ---- trains end to end -------------------------------------------------------------------------


def test_the_training_script_runs_on_the_synthetic_graph(small_world, tmp_path) -> None:
    config = apply_overrides(
        load_config("configs/baselines/rgcn.yaml"),
        [
            "device=cpu",
            "features.dim=16",
            "encoder.hidden_dim=16",
            "encoder.num_bases=4",
            "loss.num_negatives=8",
            "train.batch_size=64",
            "train.num_neighbors=[10, 10]",
            "train.epochs=2",
            "train.max_batches=5",
        ],
    )
    data = syn.to_training_data(small_world)
    store = syn.synthetic_features(small_world, dim=16, seed=0)
    metrics = training.fit(config, data, store, tmp_path / "run")
    assert 0 < metrics["test_mrr"] <= 1 and metrics["epochs_run"] == 2


def test_the_data_loader_of_the_training_script_reads_a_saved_synthetic_graph(
    small_world, tmp_path
) -> None:
    syn.save_synthetic(small_world, tmp_path / "w")
    config = apply_overrides(
        load_config("configs/baselines/rgcn.yaml"),
        ["data.source=synthetic", f"data.synthetic_dir={tmp_path / 'w'}", "features.dim=8"],
    )
    data, store = training.load_training_data(config)
    assert store.dim == 8 and torch.is_tensor(data.train_triples)
