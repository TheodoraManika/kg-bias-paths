"""Hyperparameter search with Optuna (issue #42).

Run from the repository root:
    PYTHONPATH=src uv run python scripts/tune.py --config configs/baselines/rgcn.yaml
    ... --n-trials 5                 fewer trials for a quick try (the shared budget is tuning.n_trials)
    ... --set tuning.subset.train_triples=10000

Every method gets the same number of trials (`tuning.n_trials` in configs/train_base.yaml). Trials
train on a small fixed subset, optimise the validation MRR, and stop early when worse than the
median (Optuna's MedianPruner). The test set is never used. The best settings are written to
configs/tuned/<name>.yaml (+ .json with the details); the full run loads them:
    uv run scripts/train.py --config configs/tuned/<name>.yaml
"""

import argparse
from pathlib import Path

from fairkg import shallow, training
from fairkg.constants import ROOT
from fairkg.tuning import tune
from fairkg.utils.config import apply_overrides, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--n-trials", type=int, help="default: tuning.n_trials of the config")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--out", help="default: configs/tuned/<name>.yaml")
    parser.add_argument("--force", action="store_true", help="replace an existing tuned config")
    args = parser.parse_args()

    config = apply_overrides(load_config(args.config), args.set)
    out = Path(args.out) if args.out else ROOT / "configs" / "tuned" / f"{config['name']}.yaml"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} already exists; use --force to replace it")

    if config.get("model") in shallow.MODELS:  # TransE / RotatE (issue #46)
        study = shallow.tune(
            config,
            shallow.load_shallow_data(config),
            out,
            n_trials=args.n_trials,
            base_config_path=Path(args.config),
        )
    else:
        data, store = training.load_training_data(config)
        study = tune(
            config, data, store, out, n_trials=args.n_trials, base_config_path=Path(args.config)
        )
    print(f"best validation MRR {study.best_value:.4f} with {study.best_trial.params}")
    print(f"written {out}")


if __name__ == "__main__":
    main()
