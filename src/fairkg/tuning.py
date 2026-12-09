"""Hyperparameter search with Optuna (issue #42).

Every method, the baselines included, gets the same budget (`tuning.n_trials`, one shared value in
configs/train_base.yaml): under-tuned baselines are the usual way a paper exaggerates its gain.
A trial trains on a small fixed subset for `tuning.epochs` epochs and returns the best validation
MRR; a median pruner stops trials that are worse than the median at the same epoch. The test set
is NEVER evaluated here. The best settings are written to a small config file that names the
method's config as its `base:`, so a full run loads them with
    uv run scripts/train.py --config configs/tuned/<name>.yaml
"""

import copy
import dataclasses
import datetime
import json
import os
import tempfile
from pathlib import Path

import optuna
import torch
import yaml

from fairkg import training
from fairkg.utils.config import set_value, to_plain


def suggest(trial: optuna.Trial, space: dict) -> dict:
    """One value per entry of the search space (keys are dotted config keys such as train.lr)."""
    values = {}
    for key, spec in space.items():
        kind = spec["type"]
        if kind == "float":
            values[key] = trial.suggest_float(
                key, spec["low"], spec["high"], log=spec.get("log", False)
            )
        elif kind == "int":
            values[key] = trial.suggest_int(
                key, spec["low"], spec["high"], log=spec.get("log", False)
            )
        elif kind == "categorical":
            values[key] = trial.suggest_categorical(key, spec["choices"])
        else:
            raise ValueError(f"unknown parameter type {kind!r} for {key} (float, int, categorical)")
    return values


def subset_data(data: training.TrainingData, config: dict) -> training.TrainingData:
    """The tuning data: a fixed random subset of the training triples and the first validation
    queries. The test set is passed through but never evaluated."""
    sub = config["tuning"]["subset"]
    generator = torch.Generator().manual_seed(config["seed"])
    keep = torch.randperm(len(data.train_triples), generator=generator)[: sub["train_triples"]]
    return dataclasses.replace(
        data,
        train_triples=data.train_triples[keep],
        val=training.take_queries(data.val, sub["val_queries"]),
    )


def tune(
    config: dict,
    data: training.TrainingData,
    store,
    out_path: Path,
    n_trials: int | None = None,
    study: optuna.Study | None = None,
    base_config_path: Path | None = None,
) -> optuna.Study:
    """Run the search and write the best settings to `out_path` (+ a .json with the details)."""
    tcfg = config["tuning"]
    budget = tcfg["n_trials"] if n_trials is None else n_trials
    if budget != tcfg["n_trials"]:
        print(f"note: {budget} trials, but the shared budget tuning.n_trials is {tcfg['n_trials']}")
    small = subset_data(data, config)
    if study is None:
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=config["seed"]),
            pruner=optuna.pruners.MedianPruner(
                n_startup_trials=tcfg["pruner"]["startup_trials"],
                n_warmup_steps=tcfg["pruner"]["warmup_epochs"],
            ),
        )

    def objective(trial: optuna.Trial) -> float:
        trial_config = copy.deepcopy(config)
        for key, value in suggest(trial, tcfg["space"]).items():
            set_value(trial_config, key, value)
        trial_config["train"]["epochs"] = tcfg["epochs"]

        def on_eval(epoch: int, val_mrr: float) -> None:
            trial.report(val_mrr, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        with tempfile.TemporaryDirectory() as folder:
            metrics = training.fit(
                trial_config, small, store, Path(folder), on_eval=on_eval, evaluate_test=False
            )
        return metrics["best_val_mrr"]

    study.optimize(objective, n_trials=budget)
    write_best_config(study, config, Path(out_path), base_config_path, budget)
    return study


def write_best_config(
    study: optuna.Study, config: dict, out_path: Path, base_config_path: Path | None, budget: int
) -> None:
    """A config with only the tuned values, `base:` pointing to the method's config."""
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise RuntimeError("no trial finished: nothing to write")
    nested: dict = {}
    for key, value in study.best_trial.params.items():
        *parents, last = key.split(".")
        node = nested
        for part in parents:
            node = node.setdefault(part, {})
        node[last] = value
    content = {}
    if base_config_path is not None:
        content["base"] = os.path.relpath(base_config_path, out_path.parent)
    content.update(to_plain(nested))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(
            f"# Best of {budget} Optuna trials (scripts/tune.py): validation MRR "
            f"{study.best_value:.4f}. Written {datetime.date.today()}.\n"
        )
        yaml.safe_dump(content, f, sort_keys=False)
    summary = {
        "best_value": study.best_value,
        "best_trial": study.best_trial.number,
        "best_params": study.best_trial.params,
        "n_trials": budget,
        "n_completed": len(completed),
        "n_pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
        "subset": config["tuning"].get("subset"),
        "epochs_per_trial": config["tuning"]["epochs"],
        "space": config["tuning"]["space"],
        "seed": config["seed"],
        "date": str(datetime.date.today()),
    }
    with open(out_path.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(to_plain(summary), f, indent=2)
