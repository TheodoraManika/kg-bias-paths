"""Train the 128-d TransE vectors that are the frozen input features of the R-GCN (issue #31).

Run from the repository root, after the split (script 04) and the evaluation cache (script 09):
    PYTHONPATH=src uv run python scripts/06_train_transe_inputs.py
    ... --smoke                      a few steps on the real data, written to a *_smoke file
    ... --epochs 5 --split-seed 7    other settings (the config has the defaults)

WHAT IT DOES
  1. Takes the TRAINING rows of the frozen split (no val/test award, no sensitive edge) and asserts
     that no P21 / P27 triple is among them.
  2. Trains PyG's TransE (128-d) on them.
  3. Logs a sanity check: the MRR of the vectors on the award queries of the dev sample.
  4. Saves the normalised vectors as float16 .npy (about 1.2 GB) and a .json next to it with the
     sha256, the split it came from and the sanity MRR. An existing file is never replaced.
  Use the file in a training run:  --set features.source=file --set features.path=<the .npy>
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from fairkg.constants import PROCESSED_DIR, ROOT, SENSITIVE_RELATIONS, VERSION
from fairkg.data.split_builder import load_canonical_edges, load_split, split_dir
from fairkg.eval.eval_cache import cache_dir_for, load_eval_cache
from fairkg.models.transe_inputs import (
    assert_no_sensitive,
    export_embeddings,
    sanity_metrics,
    save_embeddings,
    train_transe,
)
from fairkg.training import pick_device, take_queries
from fairkg.utils.config import load_config
from fairkg.utils.run_logging import get_git_commit

SMOKE_STEPS = 20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/baselines/transe_inputs.yaml")
    parser.add_argument("--split-seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--out-dir", help="where to write (default: output.dir of the config)")
    parser.add_argument("--smoke", action="store_true", help="1 epoch of a few steps")
    args = parser.parse_args()

    config = load_config(ROOT / args.config)
    seed = args.split_seed if args.split_seed is not None else config["data"]["split_seed"]
    tcfg = {**config["transe"], "seed": config["seed"]}
    if args.epochs is not None:
        tcfg["epochs"] = args.epochs
    max_steps = None
    if args.smoke:
        tcfg["epochs"], max_steps = 1, SMOKE_STEPS
    device = pick_device("auto")

    with open(PROCESSED_DIR / f"relation2id_{VERSION}.json", encoding="utf-8") as f:
        relation2id = json.load(f)
    with open(PROCESSED_DIR / f"entity2id_{VERSION}.json", encoding="utf-8") as f:
        num_nodes = len(json.load(f))
    frozen = split_dir(ROOT / "data" / "splits", VERSION, seed)
    with open(frozen / "manifest.json", encoding="utf-8") as f:
        split_manifest = json.load(f)

    canonical = load_canonical_edges(PROCESSED_DIR, VERSION)
    triples = torch.from_numpy(canonical[load_split(frozen)["train"]].astype(np.int64))
    sensitive = {relation2id[name] for name in SENSITIVE_RELATIONS}
    assert_no_sensitive(triples, sensitive)
    print(
        f"split {frozen.name}: {len(triples):,} training triples, {num_nodes:,} nodes, "
        f"{len(relation2id)} relations; no sensitive triple (checked)"
    )

    start = time.perf_counter()
    model, history = train_transe(triples, num_nodes, len(relation2id), tcfg, device, max_steps)
    seconds = time.perf_counter() - start
    print(
        f"trained {tcfg['epochs']} epochs in {seconds:.0f} s; loss per epoch: "
        f"{[round(x, 3) for x in history]}"
    )

    cache = load_eval_cache(cache_dir_for(ROOT / "data" / "cache", frozen), split_dir=frozen)
    queries = take_queries(cache.queries["val_dev5k"], config["eval"]["val_queries"])
    candidates = torch.from_numpy(cache.candidates["P166"].astype(np.int64))
    sanity = sanity_metrics(model, queries, candidates, relation2id["P166"], device)
    print(
        f"sanity (award queries of the dev sample): MRR {sanity['mrr']:.4f}, "
        f"Hits@10 {sanity['hits@10']:.4f} on {sanity['n']} queries"
    )

    out_dir = Path(args.out_dir) if args.out_dir else ROOT / config["output"]["dir"]
    name = f"transe_inputs_split{seed}_d{tcfg['dim']}{'_smoke' if args.smoke else ''}.npy"
    path = save_embeddings(
        export_embeddings(model),
        out_dir / name,
        {
            "split": frozen.name,
            "split_train_sha256": split_manifest["files"]["train.npy"],
            "sensitive_relations_checked": list(SENSITIVE_RELATIONS),
            "training_triples": len(triples),
            "config": tcfg,
            "epochs_run": tcfg["epochs"],
            "loss_per_epoch": history,
            "train_seconds": seconds,
            "sanity_val_mrr": sanity["mrr"],
            "sanity_val_hits_10": sanity["hits@10"],
            "sanity_queries": sanity["n"],
            "git_commit": get_git_commit(),
        },
    )
    print(f"saved {path} and {path.with_suffix('.json').name}")


if __name__ == "__main__":
    main()
