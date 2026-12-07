"""Write the headline report table of a finished run (accuracy part; the fairness part follows).

    PYTHONPATH=src uv run python scripts/evaluate.py --run runs/<run folder>

Refuses runs marked run.dev_only (for example runs with the GraphVite vectors, issue #34): a
development-only run must never produce a final report table.
"""

import argparse
from pathlib import Path

from fairkg.constants import ROOT
from fairkg.eval.report import DevOnlyRunError, write_headline_table

# Notes for the fairness part (task 38), kept from the first draft of this file:
#   cache = load_eval_cache("data/cache/eval_p166_v1_seed42", split_dir="data/splits/p166_v1_seed42")
#   test = cache.queries["test"]
#   r, c = test.batch_filter(start, stop)   # for one batch of queries
#   scores[r, c] = float("-inf")            # other true awards can never beat the target
#   groups = cache.query_frame("test")      # gender / region / degree_bucket per query


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--run", required=True, help="a run folder, e.g. runs/2026-12-06_..._rgcn_2"
    )
    parser.add_argument("--out", default="reports/tables")
    args = parser.parse_args()
    try:
        path = write_headline_table(Path(args.run), ROOT / args.out)
    except DevOnlyRunError as error:
        raise SystemExit(f"refused: {error}") from error
    print(f"written {path}")


if __name__ == "__main__":
    main()
