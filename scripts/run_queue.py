"""Run a list of training runs one after another, for example overnight (issue #43).

Run from the repository root:
    PYTHONPATH=src uv run python scripts/run_queue.py configs/queue.example.txt
    ... --timeout-hours 3          stop a single run after 3 hours (it is logged as a timeout)
    ... --no-smoke                 do not smoke-test each line first

Each line of the queue file holds the arguments of scripts/train.py. Every line is smoke-tested
first (a few batches and one evaluation); a line whose smoke test fails is skipped and logged, a
crash or timeout in a full run is logged and the queue goes on. Output of every run goes to its own
log in runs/queue/<timestamp>/, and summary.md there (also printed at the end) lists the status,
time and headline metrics of every line.
"""

import argparse
import datetime
from pathlib import Path

from fairkg.constants import RUNS_DIR
from fairkg.run_queue import parse_queue, run_queue, summary_markdown, write_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("queue_file")
    parser.add_argument("--out", help="default: runs/queue/<timestamp>")
    parser.add_argument("--timeout-hours", type=float, help="longest time of one full run")
    parser.add_argument("--no-smoke", action="store_true")
    args = parser.parse_args()

    items = parse_queue(Path(args.queue_file).read_text(encoding="utf-8"))
    out_dir = (
        Path(args.out)
        if args.out
        else RUNS_DIR / "queue" / datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    print(f"{len(items)} lines; logs and summary in {out_dir}", flush=True)
    timeout = args.timeout_hours * 3600 if args.timeout_hours else None
    results = run_queue(items, out_dir, smoke_first=not args.no_smoke, timeout_s=timeout)
    path = write_summary(results, out_dir)
    print(summary_markdown(results))
    print(f"written {path}")


if __name__ == "__main__":
    main()
