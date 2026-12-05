"""Freeze the train / val / test split of the P166 task (issue #25).

Run from the repository root:
    PYTHONPATH=src uv run python scripts/04_sample_and_split.py            # or: make splits
    PYTHONPATH=src uv run python scripts/04_sample_and_split.py --seed 7   # another seed

WHAT IT DOES, STEP BY STEP
  1. Reads the stratified sample (made earlier by src/fairkg/data/sampling.py), the people table
     (script 02), the covariates (script 03) and the edge arrays (script 01).
  2. Stacks the three edge arrays (train, valid, test) into ONE array. Row numbers of that array
     are what the split files store.
  3. Splits the sampled people's P166 triples into train / val / test, stratified, with at least
     200 test triples per gender x region group (small regions are merged, and logged).
  4. Removes training edges that would reveal a val/test (person, award) pair (leakage rules).
  5. Checks everything (asserts), then writes the frozen files:
         data/splits/p166_v1_seed42/{train,val,test,val_dev5k}.npy   row numbers
         data/splits/p166_v1_seed42/manifest.json                      seed, sizes per group, ...
         data/splits/p166_v1_seed42/{group_sizes,smd_split_vs_pool}.csv
     and copies the two small tables to docs/data_audit/.

A frozen split is never overwritten: use a different --seed, or pass --force on purpose.
"""

import argparse
import datetime
import json
import subprocess
import time

import pandas as pd
import yaml

from fairkg.constants import PROCESSED_DIR, ROOT, VERSION
from fairkg.data.split_builder import (
    build_p166_split,
    load_canonical_edges,
    prepare_persons,
    sha256_of,
    split_dir,
    write_split,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/data/splits.yaml")
    parser.add_argument("--seed", type=int, help="overrides the seed in the config")
    parser.add_argument("--sample", help="stratified sample parquet (default: from the config)")
    parser.add_argument("--force", action="store_true", help="overwrite a frozen split")
    args = parser.parse_args()
    t0 = time.time()

    # --- 1. settings ----------------------------------------------------------------------
    with open(ROOT / args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.seed is not None:
        cfg["seed"] = args.seed
    out_dir = split_dir(ROOT / cfg["output"]["dir"], VERSION, cfg["seed"])
    if (out_dir / "manifest.json").exists() and not args.force:
        raise SystemExit(f"{out_dir} is already frozen. Use another --seed (or --force).")
    sample_path = ROOT / (args.sample or cfg["inputs"]["sample"])
    if not sample_path.exists():
        raise SystemExit(
            f"missing {sample_path}\nCreate the stratified sample first: "
            "PYTHONPATH=src uv run python -m fairkg.data.sampling"
        )

    # --- 2. load everything ----------------------------------------------------------------
    print("loading edges ...")
    edges = load_canonical_edges(PROCESSED_DIR, VERSION)  # int32 [N, 3], fixed row order
    with open(PROCESSED_DIR / f"entity2id_{VERSION}.json", encoding="utf-8") as f:
        entity2id = json.load(f)
    with open(PROCESSED_DIR / f"relation2id_{VERSION}.json", encoding="utf-8") as f:
        rel2id = json.load(f)

    cols = cfg["columns"]
    print("loading people, covariates and the sample ...")
    sample = pd.read_parquet(sample_path, columns=[cols["id"]])
    people = pd.read_parquet(
        ROOT / cfg["inputs"]["people"],
        columns=[
            cols["id"],
            cols["gender"],
            cols["region_list"],
            cols["birth_decade"],
            cols["occupation"],
        ],
    )
    cov = pd.read_parquet(
        ROOT / cfg["inputs"]["covariates"],
        columns=[cols["id"], cols["degree"], cols["degree_decile"]],
    )
    persons, info = prepare_persons(sample[cols["id"]], people, cov, entity2id, cols)
    print(f"persons: {info}")

    # --- 3. build, check, write ---------------------------------------------------------------
    print("building the split (this runs the leakage and training-edge checks) ...")
    result = build_p166_split(edges, rel2id, persons, cfg)

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT
        ).stdout.strip()
    except OSError:
        commit = "unknown"
    extra = {
        "version": VERSION,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit,
        "config": cfg,
        "persons": info,
        "inputs": {
            "sample": {"file": sample_path.name, "sha256": sha256_of(sample_path)},
            **{
                f"edges_{s}": sha256_of(PROCESSED_DIR / f"edges_{s}_{VERSION}.npy")
                for s in ("train", "valid", "test")
            },
        },
        "canonical_edge_order": "edges_train_v1 + edges_valid_v1 + edges_test_v1, row numbers",
    }
    write_split(out_dir, result, extra, overwrite=args.force)

    # small tables are also kept in the repository next to the other data audits
    audit = ROOT / "docs" / "data_audit"
    audit.mkdir(parents=True, exist_ok=True)
    for name, table in result["tables"].items():
        table.to_csv(audit / f"split_{out_dir.name}_{name}.csv", index=False)

    # --- 4. summary ------------------------------------------------------------------------------
    m = result["manifest"]
    print(f"\nfrozen: {out_dir}  ({time.time() - t0:.0f} s)")
    print("sizes:", m["sizes"])
    print("pool:", m["pool"])
    print("region merges:", [x["result"] for x in m["region_merges"]] or "none needed")
    print(
        "moved back to train so every test person keeps an edge:",
        m["repair"]["triples_moved_back_to_train"],
    )
    print("leakage rows removed from train:", m["leakage"]["training_rows_removed_by_relation"])
    print("checks:", m["checks"])
    print(result["tables"]["group_sizes"].to_string(index=False))


if __name__ == "__main__":
    main()
