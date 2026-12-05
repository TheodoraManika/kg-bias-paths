"""Build the evaluation cache: candidate sets, filter lists and the group index (issue #38).

Run from the repository root, AFTER the split exists (script 04):
    PYTHONPATH=src uv run python scripts/09_build_eval_cache.py                # split of configs/data/splits.yaml
    PYTHONPATH=src uv run python scripts/09_build_eval_cache.py --seed 7       # the split of another seed
    PYTHONPATH=src uv run python scripts/09_build_eval_cache.py --force        # rebuild on purpose

WHAT IT DOES, STEP BY STEP
  1. Finds the frozen split folder (data/splits/p166_v1_seed42/) and reads its manifest.json.
     The column names, input files and region merges are taken FROM THAT MANIFEST, so the
     cache always uses exactly the settings the split was built with.
  2. Loads the canonical edge array (train + valid + test stacked), the ID maps, the split's
     row-number files, the people table and the covariates.
  3. Builds (code in src/fairkg/eval/eval_cache.py):
       - candidate sets: every award entity (P166 tails) and every occupation entity (P106 tails)
       - filter lists: for every val / test / val_dev5k query, the OTHER true awards of that
         person, as sparse index lists (CSR)
       - bookkeeping: gender, region, degree bucket (and a few controls) of every query person
  4. Writes everything to data/cache/eval_p166_v1_seed42/ (plain .npy files + manifest.json).
  5. Loads the folder again the way evaluate.py will, times it, and checks a few things:
       - loading takes less than 10 seconds (the "done when" of issue #38)
       - the number of test queries per gender x region group equals the split's group table

How evaluate.py uses it (3 lines):
    from fairkg.eval.eval_cache import load_eval_cache
    cache = load_eval_cache("data/cache/eval_p166_v1_seed42", split_dir="data/splits/p166_v1_seed42")
    test = cache.queries["test"]          # test.heads, test.target, test.batch_filter(a, b), ...
"""

import argparse
import datetime
import json
import subprocess
import time

import pandas as pd
import yaml

from fairkg.constants import PROCESSED_DIR, ROOT, VERSION
from fairkg.data.split_builder import load_canonical_edges, load_split, split_dir
from fairkg.data.wikidata5m import load_id_maps
from fairkg.eval.eval_cache import (
    build_eval_cache,
    cache_dir_for,
    load_eval_cache,
    write_eval_cache,
)

MAX_LOAD_SECONDS = 10  # the target of issue #38


def git_commit() -> str:
    """Short hash of the code version, stored in the manifest so results can be traced back."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            cwd=ROOT,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--config",
        default="configs/data/splits.yaml",
        help="only used to find the split folder (seed and output dir)",
    )
    parser.add_argument("--seed", type=int, help="use the split of this seed instead")
    parser.add_argument("--split-dir", help="split folder (overrides --config/--seed)")
    parser.add_argument("--out-root", default="data/cache", help="where cache folders go")
    parser.add_argument("--degree-bins", type=int, default=10, help="number of degree buckets")
    parser.add_argument("--force", action="store_true", help="overwrite an existing cache")
    args = parser.parse_args()
    t0 = time.time()

    # --- 1. which split? -------------------------------------------------------------------------
    if args.split_dir:
        sdir = ROOT / args.split_dir
    else:
        with open(ROOT / args.config, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        seed = args.seed if args.seed is not None else cfg["seed"]
        sdir = split_dir(ROOT / cfg["output"]["dir"], VERSION, seed)
    if not (sdir / "manifest.json").exists():
        raise SystemExit(f"no frozen split in {sdir}: run scripts/04_sample_and_split.py first")
    with open(sdir / "manifest.json", encoding="utf-8") as f:
        split_manifest = json.load(f)
    split_cfg = split_manifest["config"]  # the exact settings the split was built with
    cols = split_cfg["columns"]
    out_dir = cache_dir_for(ROOT / args.out_root, sdir)
    if (out_dir / "manifest.json").exists() and not args.force:
        raise SystemExit(f"{out_dir} already exists. Pass --force to rebuild it.")
    print(f"split: {sdir.relative_to(ROOT)}  ->  cache: {out_dir.relative_to(ROOT)}")

    # --- 2. load the inputs ------------------------------------------------------------------------
    print("loading edges and ID maps ...")
    edges = load_canonical_edges(PROCESSED_DIR, VERSION)  # int32 [N, 3], the row order of the split
    entity2id, rel2id = load_id_maps(VERSION)
    split = load_split(sdir)  # {"train": rows, "val": rows, "test": rows, "val_dev5k": rows}
    print("  query sets:", {k: len(v) for k, v in split.items() if k != "train"})

    print("loading the people table and covariates ...")
    people = pd.read_parquet(
        ROOT / split_cfg["inputs"]["people"],
        columns=[
            cols["id"],
            cols["gender"],
            cols["region_list"],
            cols["birth_decade"],
            cols["occupation"],
        ],
    )
    cov = pd.read_parquet(
        ROOT / split_cfg["inputs"]["covariates"], columns=[cols["id"], cols["degree_decile"]]
    )

    # --- 3. build -------------------------------------------------------------------------------------
    print("building candidate sets, filter lists and the group index ...")
    result = build_eval_cache(
        edges=edges,
        rel2id=rel2id,
        split=split,
        people=people,
        cov=cov,
        entity2id=entity2id,
        cols=cols,
        region_map=split_manifest.get("region_map", {}),
        task_relation=split_cfg["task_relation"],
        n_bins=args.degree_bins,
    )

    # --- 4. write ---------------------------------------------------------------------------------------
    extra = {
        "version": VERSION,
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "split_dir": str(sdir.relative_to(ROOT)),
        # checksums of the split files this cache was built from: load_eval_cache compares them
        # with the split's manifest and refuses a stale cache
        "split_files_sha256": {
            name: h for name, h in split_manifest["files"].items() if name.endswith(".npy")
        },
        "split_seed": split_manifest.get("seed"),
    }
    write_eval_cache(out_dir, result, extra, overwrite=args.force)
    build_seconds = time.time() - t0

    # --- 5. load it again, as evaluate.py will, and check -------------------------------------------
    t1 = time.perf_counter()
    cache = load_eval_cache(out_dir, split_dir=sdir)
    load_seconds = time.perf_counter() - t1
    if load_seconds >= MAX_LOAD_SECONDS:
        raise SystemExit(f"loading took {load_seconds:.1f} s, the target is < {MAX_LOAD_SECONDS} s")

    # The test queries per gender x region group must equal the split's own group table.
    groups = pd.DataFrame(split_manifest["groups"])
    expected = {g: int(n) for g, n in zip(groups["group"], groups["test"]) if n > 0}
    got = cache.manifest["group_queries"].get("test", {})
    if got != expected:
        raise SystemExit(f"test queries per group differ from the split:\n{got}\nvs\n{expected}")

    # --- 6. summary ---------------------------------------------------------------------------------
    m = cache.manifest
    print(f"\nwritten: {out_dir.relative_to(ROOT)}  (built in {build_seconds:.0f} s)")
    print(f"loaded again in {load_seconds:.2f} s  (target < {MAX_LOAD_SECONDS} s)")
    print("candidates:", m["candidates"])
    for name, s in m["query_stats"].items():
        print(f"{name:>10}: {s}")
    print("persons:", m["persons"])
    print("degree buckets (min/max training degree):")
    for b, r in m["degree_bucket"]["min_max_size_per_bucket"].items():
        print(f"  {b:>2}: {r['min']:>6} .. {r['max']:<6} ({r['persons']} persons)")
    print("test queries per gender x region group match the split: yes")


if __name__ == "__main__":
    main()