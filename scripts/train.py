"""Train a configured model (issue #41).

Run from the repository root:
    PYTHONPATH=src uv run python scripts/train.py --config configs/baselines/rgcn.yaml
    ... --smoke                         a few batches and one evaluation (about a minute)
    ... --set train.lr=0.0005 --set encoder.num_layers=1     override single settings
    ... --resume runs/<run folder>      continue a crashed or disconnected run

The config can name a `base:` file (configs/train_base.yaml); every setting is explained there.
Each run writes runs/<date>_<name>_<seed>/ (resolved config, meta, metrics, checkpoints) and one
row in runs/logs/experiment_log.csv. The test set is evaluated once, at the end, with the
checkpoint that was best on validation. Real runs need the split-aware graph:
    scripts/04_sample_and_split.py, scripts/09_build_eval_cache.py,
    scripts/02c_build_graph.py --split --relations
"""

import argparse
import json
from pathlib import Path

from fairkg import training
from fairkg.utils.config import apply_overrides, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", help="YAML config (not needed with --resume)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--smoke", action="store_true", help="a few batches + one evaluation")
    parser.add_argument("--resume", metavar="RUN_DIR", help="continue this run folder")
    args = parser.parse_args()

    if args.resume:
        config = load_config(Path(args.resume) / "config.yaml")  # the settings of that run
    elif args.config:
        config = load_config(args.config)
    else:
        parser.error("give --config (or --resume)")
    config = apply_overrides(config, args.set)

    metrics = training.run(config, smoke=args.smoke, resume=args.resume)
    keys = (
        "test_mrr",
        "test_hits_10",
        "best_val_mrr",
        "epochs_run",
        "train_time_s",
        "peak_gpu_mb",
        "run_dir",
    )
    # one line that scripts/run_queue.py reads
    print("RESULT", json.dumps({k: metrics[k] for k in keys}))


if __name__ == "__main__":
    main()
