"""Tests for the training loop (issue #41): src/fairkg/training.py.

The toy world of conftest.py is small enough to train in seconds. Three rules of the project are
tested on purpose: negatives come from the award candidates, the supervised edge is hidden from
message passing, and the test set is used once, at the end.
"""

import json

import numpy as np
import pytest
import torch

from fairkg import training
from fairkg.data.graph import build_graph
from fairkg.data.loaders import SubgraphSampler
from fairkg.utils.config import apply_overrides


def fit(config, data, store, tmp_path, **kwargs):
    return training.fit(config, data, store, tmp_path / "run", **kwargs)


# ---- the supervised edge is hidden from message passing ----------------------------------------


def test_drop_pairs_removes_the_edges_between_a_positive_pair_in_both_directions() -> None:
    # 0 -r0-> 1, 1 -r1-> 0 (a second relation between the same pair), 1 -r0-> 2, 2 -r0-> 3
    edges = np.array([[0, 0, 1], [1, 1, 0], [1, 0, 2], [2, 0, 3]])
    graph = build_graph(edges, num_nodes=4, num_relations=2)
    sampler = SubgraphSampler(graph, num_neighbors=[10, 10])
    seeds = torch.arange(4)

    def pairs(batch) -> set[tuple[int, int]]:
        src, dst = batch.n_id[batch.edge_index[0]], batch.n_id[batch.edge_index[1]]
        return set(zip(src.tolist(), dst.tolist(), strict=True))

    assert (0, 1) in pairs(sampler.sample(seeds)) and (1, 0) in pairs(sampler.sample(seeds))
    kept = pairs(sampler.sample(seeds, drop_pairs=torch.tensor([[0, 1]])))
    # every edge between 0 and 1 is gone, whatever its relation or direction ...
    assert (0, 1) not in kept and (1, 0) not in kept
    # ... and the others stay
    assert {(1, 2), (2, 1), (2, 3), (3, 2)} <= kept


def test_the_sampler_returns_the_seeds_first_and_in_order() -> None:
    graph = build_graph(np.array([[0, 0, 1], [1, 0, 2], [2, 0, 3]]), 4, 1)
    batch = SubgraphSampler(graph, num_neighbors=[2]).sample(torch.tensor([3, 0]))
    assert batch.n_id[:2].tolist() == [3, 0]


def test_a_sampler_without_layers_returns_only_the_seeds() -> None:
    graph = build_graph(np.array([[0, 0, 1]]), 3, 1)
    batch = SubgraphSampler(graph, num_neighbors=[]).sample(torch.tensor([2, 0]))
    assert batch.n_id.tolist() == [2, 0] and batch.edge_index.shape == (2, 0)


# ---- negatives come from the award candidates --------------------------------------------------


def test_negative_tails_are_award_candidates_only() -> None:
    candidates = torch.arange(100, 110)
    negatives = training.sample_negative_tails(candidates, 50, torch.Generator().manual_seed(0))
    assert negatives.shape == (50,)
    assert set(negatives.tolist()) <= set(candidates.tolist())


# ---- learning ----------------------------------------------------------------------------------


def test_the_model_learns_the_toy_world(toy_data, toy_store, toy_config, tmp_path) -> None:
    metrics = fit(toy_config, toy_data, toy_store, tmp_path)
    # 6 awards, one other true award filtered: chance is MRR 0.46; the model must know the occupation
    assert metrics["best_val_mrr"] > 0.8
    assert metrics["test_mrr"] > 0.8
    assert (tmp_path / "run" / "last.pt").exists() and (tmp_path / "run" / "best.pt").exists()


@pytest.mark.parametrize("decoder", ["distmult", "rotate"])
@pytest.mark.parametrize("kind", ["margin", "ce"])
def test_every_decoder_and_loss_runs(toy_data, toy_store, toy_config, tmp_path, decoder, kind):
    config = apply_overrides(
        toy_config,
        [f"decoder={decoder}", f"loss.kind={kind}", "loss.gamma=6.0", "train.epochs=2"],
    )
    metrics = fit(config, toy_data, toy_store, tmp_path)
    assert 0 < metrics["test_mrr"] <= 1


def test_zero_encoder_layers_is_allowed_for_the_depth_sweep(
    toy_data, toy_store, toy_config, tmp_path
) -> None:
    config = apply_overrides(toy_config, ["encoder.num_layers=0", "train.num_neighbors=[]"])
    config = apply_overrides(config, ["train.epochs=2"])
    assert fit(config, toy_data, toy_store, tmp_path)["epochs_run"] == 2


# ---- validation schedule, early stopping, the test set -----------------------------------------


def test_early_stopping_after_the_given_number_of_checks_without_improvement(
    toy_data, toy_store, toy_config, tmp_path
) -> None:
    # learning rate 0: the validation MRR never changes. Check 1 sets the best, check 2 has no
    # improvement (1 of 2), check 3 has none (2 of 2) -> stop after epoch 3.
    config = apply_overrides(toy_config, ["train.lr=0.0", "train.patience=2", "train.epochs=50"])
    metrics = fit(config, toy_data, toy_store, tmp_path)
    assert metrics["epochs_run"] == 3 and metrics["stopped_early"] is True


def test_validation_runs_every_n_epochs(toy_data, toy_store, toy_config, tmp_path) -> None:
    config = apply_overrides(toy_config, ["train.eval_every=3", "train.epochs=7"])
    history = fit(config, toy_data, toy_store, tmp_path)["history"]
    assert [h["epoch"] for h in history if h["val_mrr"] is not None] == [3, 6]


def test_the_test_set_is_evaluated_once_and_last(
    toy_data, toy_store, toy_config, tmp_path, monkeypatch
) -> None:
    seen = []
    original = training.evaluate

    def spy(*args, **kwargs):
        seen.append(args[5].name)  # the QuerySet
        return original(*args, **kwargs)

    monkeypatch.setattr(training, "evaluate", spy)
    fit(apply_overrides(toy_config, ["train.epochs=4"]), toy_data, toy_store, tmp_path)
    assert seen.count("test") == 1 and seen[-1] == "test" and seen.count("val") == 4


def test_the_best_checkpoint_is_the_one_used_for_the_test(
    toy_data, toy_store, toy_config, tmp_path
) -> None:
    metrics = fit(toy_config, toy_data, toy_store, tmp_path)
    best = torch.load(tmp_path / "run" / "best.pt", weights_only=False)
    assert best["val_mrr"] == pytest.approx(metrics["best_val_mrr"])
    assert best["epoch"] == metrics["best_epoch"]


# ---- checkpoints and resume --------------------------------------------------------------------


def test_a_checkpoint_is_saved_every_epoch(toy_data, toy_store, toy_config, tmp_path) -> None:
    fit(apply_overrides(toy_config, ["train.epochs=3"]), toy_data, toy_store, tmp_path)
    assert torch.load(tmp_path / "run" / "last.pt", weights_only=False)["epoch"] == 3


def test_resume_continues_where_the_run_stopped(toy_data, toy_store, toy_config, tmp_path) -> None:
    first = fit(apply_overrides(toy_config, ["train.epochs=3"]), toy_data, toy_store, tmp_path)
    resumed = fit(
        apply_overrides(toy_config, ["train.epochs=5"]),
        toy_data,
        toy_store,
        tmp_path,
        resume=True,
    )
    assert resumed["epochs_run"] == 5
    assert [h["epoch"] for h in resumed["history"]] == [1, 2, 3, 4, 5]
    assert resumed["history"][:3] == first["history"]  # the finished epochs are kept, not redone


def test_resume_without_a_checkpoint_is_an_error(toy_data, toy_store, toy_config, tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="last.pt"):
        fit(toy_config, toy_data, toy_store, tmp_path, resume=True)


# ---- smoke mode, logging, guards ---------------------------------------------------------------


def test_max_batches_limits_the_steps_per_epoch(toy_data, toy_store, toy_config, tmp_path) -> None:
    config = apply_overrides(toy_config, ["train.max_batches=2", "train.epochs=2"])
    history = fit(config, toy_data, toy_store, tmp_path)["history"]
    assert [h["steps"] for h in history] == [2, 2]


def test_time_and_peak_memory_are_reported(toy_data, toy_store, toy_config, tmp_path) -> None:
    metrics = fit(apply_overrides(toy_config, ["train.epochs=1"]), toy_data, toy_store, tmp_path)
    assert metrics["train_time_s"] > 0
    assert "peak_gpu_mb" in metrics  # None on the CPU


def test_loss_terms_that_are_not_implemented_yet_are_refused(
    toy_data, toy_store, toy_config, tmp_path
) -> None:
    config = apply_overrides(toy_config, ["fairness.lambda_cf=0.5"])
    with pytest.raises(NotImplementedError, match="lambda_cf"):
        fit(config, toy_data, toy_store, tmp_path)
    config = apply_overrides(toy_config, ["modules.a=true"])
    with pytest.raises(NotImplementedError, match="module"):
        fit(config, toy_data, toy_store, tmp_path)


def test_a_graph_that_still_contains_held_out_edges_is_refused(
    toy_data, toy_store, toy_config, tmp_path
) -> None:
    # put the validation answer of person 0 (award 34) into the graph, under ANOTHER relation
    graph = dict(toy_data.graph)
    graph["edge_index"] = torch.cat([graph["edge_index"], torch.tensor([[0], [34]])], dim=1)
    graph["edge_type"] = torch.cat([graph["edge_type"], torch.tensor([1])])
    toy_data.graph = graph
    with pytest.raises(ValueError, match="held-out"):
        fit(toy_config, toy_data, toy_store, tmp_path)


def test_take_queries_keeps_the_first_n_with_their_filters(toy_data) -> None:
    few = training.take_queries(toy_data.val, 3)
    assert len(few) == 3 and few.heads.tolist() == [0, 1, 2]
    assert few.filter_ptr.tolist() == [0, 1, 2, 3]
    assert few.filter_of(1).tolist() == toy_data.val.filter_of(1).tolist()
    assert len(training.take_queries(toy_data.val, 99)) == len(toy_data.val)


# ---- the whole run: config, run folder, log ----------------------------------------------------


@pytest.fixture
def run_folder(tmp_path, monkeypatch):
    from fairkg.utils import run_logging

    monkeypatch.setattr(run_logging, "ROOT", tmp_path)
    monkeypatch.setattr(run_logging, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(run_logging, "LOG_FILE", tmp_path / "runs" / "logs" / "log.csv")
    return tmp_path


def test_run_saves_the_resolved_config_metrics_and_a_log_row(
    toy_data, toy_store, toy_config, run_folder
) -> None:
    config = apply_overrides(toy_config, ["train.epochs=2", "name=toy"])
    metrics = training.run(config, load_data=lambda cfg: (toy_data, toy_store))
    run_dirs = list((run_folder / "runs").glob("*_toy_0"))
    assert len(run_dirs) == 1
    saved = json.loads((run_dirs[0] / "metrics.json").read_text())
    assert saved["test_mrr"] == pytest.approx(metrics["test_mrr"])
    assert "encoder" in (run_dirs[0] / "config.yaml").read_text()
    log = (run_folder / "runs" / "logs" / "log.csv").read_text().splitlines()
    assert len(log) == 2 and "success" in log[1]


def test_a_crashed_run_is_logged_as_a_failure(toy_data, toy_store, toy_config, run_folder) -> None:
    config = apply_overrides(toy_config, ["name=boom", "fairness.lambda_cf=1.0"])
    with pytest.raises(NotImplementedError):
        training.run(config, load_data=lambda cfg: (toy_data, toy_store))
    assert "failure" in (run_folder / "runs" / "logs" / "log.csv").read_text()


def test_smoke_mode_runs_a_few_batches_and_one_evaluation(
    toy_data, toy_store, toy_config, run_folder
) -> None:
    metrics = training.run(toy_config, smoke=True, load_data=lambda cfg: (toy_data, toy_store))
    assert metrics["epochs_run"] == 1
    assert metrics["history"][0]["steps"] <= training.SMOKE_BATCHES
    assert list((run_folder / "runs").glob("*_smoke_0"))  # logged under its own name
