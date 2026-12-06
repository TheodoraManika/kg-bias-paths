"""Tests for the Optuna search (issue #42): src/fairkg/tuning.py.

Tuning runs on a small subset, optimises the validation MRR, prunes bad trials with a median rule
and writes the best settings to a config file that the full runs load. It must never look at the
test set.
"""

import optuna
import pytest
import torch

from fairkg import training, tuning
from fairkg.utils.config import apply_overrides, load_config, set_value

optuna.logging.set_verbosity(optuna.logging.WARNING)

SPACE = {
    "train.lr": {"type": "float", "low": 0.001, "high": 0.05, "log": True},
    "encoder.hidden_dim": {"type": "categorical", "choices": [16, 32]},
    "loss.num_negatives": {"type": "int", "low": 2, "high": 6},
}


@pytest.fixture
def tune_config(toy_config, tmp_path) -> dict:
    config = apply_overrides(toy_config, ["tuning.n_trials=3", "tuning.epochs=4"])
    config["tuning"]["space"] = SPACE
    config["tuning"]["subset"] = {"train_triples": 20, "val_queries": 6}
    return config


def test_set_value_writes_a_nested_key_and_refuses_unknown_ones() -> None:
    config = {"train": {"lr": 0.1}, "name": "a"}
    set_value(config, "train.lr", 0.5)
    assert config["train"]["lr"] == 0.5
    with pytest.raises(KeyError, match="train.nope"):
        set_value(config, "train.nope", 1)


def test_suggested_values_follow_the_search_space() -> None:
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    for _ in range(20):
        values = tuning.suggest(study.ask(), SPACE)
        assert 0.001 <= values["train.lr"] <= 0.05
        assert values["encoder.hidden_dim"] in (16, 32)
        assert (
            isinstance(values["loss.num_negatives"], int) and 2 <= values["loss.num_negatives"] <= 6
        )


def test_an_unknown_parameter_type_is_an_error() -> None:
    with pytest.raises(ValueError, match="uniform"):
        tuning.suggest(optuna.create_study().ask(), {"train.lr": {"type": "uniform"}})


def test_the_subset_is_small_fixed_and_leaves_the_test_set_alone(toy_data, tune_config) -> None:
    small = tuning.subset_data(toy_data, tune_config)
    assert len(small.train_triples) == 20 and len(small.val) == 6
    assert small.test is toy_data.test
    again = tuning.subset_data(toy_data, tune_config)
    assert torch.equal(small.train_triples, again.train_triples)  # the same subset every time
    assert (
        len(toy_data.train_triples) == 40 and len(toy_data.val) == 10
    )  # the original is unchanged


def test_the_search_runs_the_budget_and_writes_a_config_the_full_runs_can_load(
    toy_data, toy_store, tune_config, tmp_path
) -> None:
    base_file = tmp_path / "configs" / "rgcn.yaml"
    base_file.parent.mkdir()
    base_file.write_text("name: rgcn\nseed: 0\n", encoding="utf-8")
    out = tmp_path / "configs" / "tuned" / "rgcn.yaml"
    study = tuning.tune(tune_config, toy_data, toy_store, out, base_config_path=base_file)
    assert len(study.trials) == 3  # tuning.n_trials
    tuned = load_config(out)  # resolves `base:` to the original config
    assert tuned["name"] == "rgcn" and tuned["seed"] == 0
    best = study.best_trial.params
    assert tuned["train"]["lr"] == pytest.approx(best["train.lr"])
    assert tuned["encoder"]["hidden_dim"] == best["encoder.hidden_dim"]
    assert out.with_suffix(".json").exists()  # best value, budget, subset, date


def test_the_budget_comes_from_the_shared_config_unless_given(
    toy_data, toy_store, tune_config, tmp_path
) -> None:
    out = tmp_path / "tuned.yaml"
    study = tuning.tune(tune_config, toy_data, toy_store, out, n_trials=2, base_config_path=None)
    assert len(study.trials) == 2


def test_tuning_never_evaluates_the_test_set(
    toy_data, toy_store, tune_config, tmp_path, monkeypatch
) -> None:
    seen = []
    original = training.evaluate

    def spy(*args, **kwargs):
        seen.append(args[5].name)
        return original(*args, **kwargs)

    monkeypatch.setattr(training, "evaluate", spy)
    tuning.tune(tune_config, toy_data, toy_store, tmp_path / "t.yaml", base_config_path=None)
    assert seen and set(seen) == {"val"}


def test_a_clearly_worse_trial_is_pruned_by_the_median_rule(
    toy_data, toy_store, tune_config, tmp_path
) -> None:
    tune_config["tuning"]["space"] = {"train.lr": {"type": "float", "low": 0.0, "high": 0.1}}
    tune_config["tuning"]["epochs"] = 6
    study = optuna.create_study(
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=1, n_warmup_steps=1),
    )
    study.enqueue_trial({"train.lr": 0.05})  # learns
    study.enqueue_trial({"train.lr": 0.0})  # never improves: far below the first trial
    tuning.tune(tune_config, toy_data, toy_store, tmp_path / "t.yaml", n_trials=2, study=study,
                base_config_path=None)  # fmt: skip
    states = [t.state for t in study.trials]
    assert states == [optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED]


def test_fit_can_skip_the_test_set(toy_data, toy_store, toy_config, tmp_path) -> None:
    config = apply_overrides(toy_config, ["train.epochs=2"])
    metrics = training.fit(config, toy_data, toy_store, tmp_path / "r", evaluate_test=False)
    assert metrics["test_mrr"] is None and metrics["best_val_mrr"] is not None
