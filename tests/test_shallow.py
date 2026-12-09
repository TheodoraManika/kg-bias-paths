"""Tests for the shallow baselines (issue #46): src/fairkg/shallow.py.

TransE and RotatE are PyG's models. What matters here: the award scores are the model's own
forward scores, training learns a pattern, the best checkpoint is kept and used for the test set,
a run leaves the same folder and log row as the R-GCN runs, and the tuning never touches the test.
"""

import json

import numpy as np
import pytest
import torch
from torch_geometric.nn.kge import RotatE, TransE

from fairkg import shallow
from fairkg.constants import ROOT
from fairkg.eval.eval_cache import QuerySet
from fairkg.utils.config import apply_overrides, load_config

PAIRS = 15


def toy_data() -> shallow.ShallowData:
    """Relation 0 maps person i to its own award PAIRS + i (a pattern a translation can learn)."""
    heads = np.arange(PAIRS)
    tails = PAIRS + heads
    triples = torch.tensor(np.stack([heads, np.zeros(PAIRS, dtype=int), tails], axis=1))

    def queries(name: str) -> QuerySet:
        return QuerySet(
            name=name, rows=heads, heads=heads, tails=tails, target=heads, person=heads,
            filter_ptr=np.zeros(PAIRS + 1, dtype=np.int64), filter_idx=np.array([], dtype=np.int64),
        )  # fmt: skip

    return shallow.ShallowData(
        triples=triples,
        num_nodes=2 * PAIRS,
        num_relations=1,
        candidates=torch.arange(PAIRS, 2 * PAIRS),
        val=queries("val"),
        test=queries("test"),
        task_relation=0,
    )


def toy_config(model: str = "transe", **train) -> dict:
    config = load_config(ROOT / "configs" / "baselines" / f"{model}.yaml")
    config = apply_overrides(config, [f"name=toy_{model}", "device=cpu"])
    config["embedding"].update(dim=8, margin=1.0)
    defaults = {"lr": 0.05, "batch_size": 10, "epochs": 40, "eval_every": 10, "patience": 3}
    config["train"].update(defaults | train)
    return config


@pytest.fixture
def run_folder(tmp_path, monkeypatch):
    from fairkg.utils import run_logging

    monkeypatch.setattr(run_logging, "ROOT", tmp_path)
    monkeypatch.setattr(run_logging, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(run_logging, "LOG_FILE", tmp_path / "runs" / "logs" / "log.csv")
    return tmp_path


@pytest.mark.parametrize("name, cls", [("transe", TransE), ("rotate", RotatE)])
def test_the_config_picks_the_pyg_model(name, cls) -> None:
    model = shallow.build_model(toy_config(name), toy_data())
    assert isinstance(model, cls)


@pytest.mark.parametrize("name", ["transe", "rotate"])
def test_award_scores_are_the_models_forward_scores(name) -> None:
    torch.manual_seed(0)
    data = toy_data()
    model = shallow.build_model(toy_config(name), data)
    heads = torch.tensor([1, 4])
    scores = shallow.award_scores(model, heads, 0, data.candidates, torch.device("cpu"))
    assert scores.shape == (2, PAIRS)
    for column, award in enumerate(data.candidates.tolist()):
        expected = model(heads, torch.zeros(2, dtype=torch.long), torch.full((2,), award))
        assert torch.allclose(scores[:, column], expected, atol=1e-5)


@pytest.mark.parametrize("name", ["transe", "rotate"])
def test_training_learns_the_pattern_and_keeps_the_best_checkpoint(name, tmp_path) -> None:
    metrics = shallow.fit(toy_config(name), toy_data(), tmp_path)
    assert (tmp_path / "best.pt").exists()
    assert metrics["history"][-1]["loss"] < metrics["history"][0]["loss"]
    assert metrics["test_mrr"] > 0.5  # chance is about 0.2 for 15 candidates
    assert metrics["best_epoch"] <= metrics["epochs_run"]


def test_early_stopping_ends_a_run_that_stops_improving(tmp_path) -> None:
    config = toy_config(epochs=200, eval_every=1, patience=2, lr=1e-12)  # nothing is learned
    metrics = shallow.fit(config, toy_data(), tmp_path)
    assert metrics["stopped_early"] and metrics["epochs_run"] < 200


def test_without_the_test_flag_the_test_set_is_not_evaluated(tmp_path) -> None:
    metrics = shallow.fit(toy_config(), toy_data(), tmp_path, evaluate_test=False)
    assert metrics["test_mrr"] is None and metrics["best_val_mrr"] is not None


def test_run_saves_the_config_metrics_and_a_log_row(run_folder) -> None:
    config = toy_config()
    metrics = shallow.run(config, load_data=lambda cfg: toy_data())
    folder = next((run_folder / "runs").glob("*_toy_transe_*"))
    assert json.loads((folder / "metrics.json").read_text())["test_mrr"] == pytest.approx(
        metrics["test_mrr"]
    )
    assert (folder / "best.pt").exists()  # kept for the fairness analysis
    log = (run_folder / "runs" / "logs" / "log.csv").read_text().splitlines()
    assert len(log) == 2 and "success" in log[1]


def test_a_crashed_run_is_logged_as_a_failure(run_folder) -> None:
    config = toy_config()
    config["model"] = "bogus"  # fails inside the run, after the run folder is started
    with pytest.raises(ValueError, match="unknown model"):
        shallow.run(config, load_data=lambda cfg: toy_data())
    assert "failure" in (run_folder / "runs" / "logs" / "log.csv").read_text()


def test_smoke_mode_runs_a_few_batches_under_its_own_name(run_folder) -> None:
    metrics = shallow.run(toy_config(), smoke=True, load_data=lambda cfg: toy_data())
    assert metrics["epochs_run"] == 1
    assert metrics["history"][0]["steps"] <= shallow.SMOKE_BATCHES
    assert list((run_folder / "runs").glob("*_smoke_*"))


def test_a_run_ends_when_on_eval_asks_for_it_and_says_so(tmp_path) -> None:
    config = toy_config(epochs=40, eval_every=2)
    metrics = shallow.fit(config, toy_data(), tmp_path, on_eval=lambda epoch, mrr: epoch >= 4)
    assert metrics["pruned"] and metrics["epochs_run"] == 4


def test_a_trial_that_runs_out_of_gpu_memory_is_pruned_not_fatal(tmp_path, monkeypatch) -> None:
    calls = []

    def fit_that_runs_out_of_memory(*args, **kwargs):
        calls.append(1)
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(shallow, "fit", fit_that_runs_out_of_memory)
    config = toy_config()
    config["tuning"]["space"] = {
        "train.lr": {"type": "float", "low": 0.01, "high": 0.1, "log": True}
    }
    # the search goes on after the first OOM; only the final "nothing to write" error is left
    with pytest.raises(RuntimeError, match="no trial finished"):
        shallow.tune(config, toy_data(), tmp_path / "t.yaml", n_trials=2)
    assert len(calls) == 2


def test_tuning_writes_the_best_settings_and_never_evaluates_the_test_set(tmp_path) -> None:
    config = toy_config()
    config["tuning"].update(epochs=4, n_trials=3)
    config["tuning"]["space"] = {
        "train.lr": {"type": "float", "low": 0.01, "high": 0.1, "log": True}
    }
    data = toy_data()
    data.test = None  # any use of the test set would crash
    out = tmp_path / "tuned" / "toy.yaml"
    study = shallow.tune(config, data, out)
    assert len(study.trials) == 3 and out.exists() and out.with_suffix(".json").exists()
    assert "lr" in out.read_text()
