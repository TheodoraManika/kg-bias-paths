"""Report tables of finished runs (issue #34).

A run that used the GraphVite vectors (or any other input marked `run.dev_only` in its config) is
for development only. No final report table may be written for it: `write_headline_table`
refuses, so such a run can never end up next to the real results.
"""

import csv
import json
from pathlib import Path

from fairkg.utils.config import load_config

HEADLINE = (
    "test_mrr", "test_hits_1", "test_hits_3", "test_hits_10", "best_val_mrr", "epochs_run",
    "train_time_s", "peak_gpu_mb",
)  # fmt: skip


class DevOnlyRunError(RuntimeError):
    """The run is marked run.dev_only: it must not produce a final report table."""


def run_is_dev_only(run_dir: Path) -> bool:
    config = load_config(Path(run_dir) / "config.yaml")
    return bool(config.get("run", {}).get("dev_only", False))


def write_headline_table(run_dir: Path, out_dir: Path) -> Path:
    """Write <out_dir>/<run folder name>.csv with the headline metrics of one finished run."""
    run_dir = Path(run_dir)
    if run_is_dev_only(run_dir):
        raise DevOnlyRunError(f"{run_dir.name} is a dev-only run (run.dev_only): no report table")
    config = load_config(run_dir / "config.yaml")
    with open(run_dir / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{run_dir.name}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "name", "seed", *HEADLINE])
        writer.writerow(
            [
                run_dir.name,
                config.get("name"),
                config.get("seed"),
                *[metrics.get(k) for k in HEADLINE],
            ]
        )
    return path
