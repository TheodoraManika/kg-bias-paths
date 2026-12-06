"""Build the PyG graph structure once and save it, so training runs load it in seconds.

Reads the train edges and ID maps written by scripts/01_extract_wikidata5m.py, drops the sensitive
relations, adds inverse edges, sorts by source node and saves with torch.save. Then it times loading
the file and starting a NeighborLoader.

Run from the repository root with:  PYTHONPATH=src uv run python scripts/02c_build_graph.py
The variant with birth-decade nodes (needs people_v2.parquet):  ... 02c_build_graph.py --decade
The variant with the reduced relations (needs scripts/02b_select_relations.py):
                                                                ... 02c_build_graph.py --relations
Built from the frozen split (needs scripts/04_sample_and_split.py): ... 02c_build_graph.py --split
    Use --split for every real training run. Without it the graph is built from the raw
    Wikidata5M train file, which still contains the val and test awards (a leak). --split takes the
    rows of data/splits/p166_v1_seed<seed>/train.npy instead and checks that no val or test edge
    is in the graph. The flags combine: --split --relations is the graph for the R-GCN runs.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import yaml
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader

from fairkg.constants import (
    GRAPH_DECADE_DEFAULT,
    LOADER_BATCH_SIZE,
    NUM_NEIGHBORS,
    PEOPLE_FILE,
    PROCESSED_DIR,
    RELATIONS_FILE,
    ROOT,
    SENSITIVE_RELATIONS,
    VERSION,
)
from fairkg.data.graph import (
    build_graph,
    build_graph_with_decades,
    count_heldout_edges,
    file_sha256,
    graph_path,
    graph_settings,
    load_graph,
    save_graph,
    split_train_edges,
)
from fairkg.data.relations import (
    apply_relation_map,
    build_relation_map,
    load_selection,
    relation_names,
)
from fairkg.data.split_builder import load_canonical_edges, load_split, split_dir


def main(
    decade: bool, relations: bool = False, split: bool = False, split_seed: int | None = None
) -> None:
    if split:
        with open(ROOT / "configs" / "data" / "splits.yaml", encoding="utf-8") as f:
            split_cfg = yaml.safe_load(f)
        seed = split_cfg["seed"] if split_seed is None else split_seed
    settings = graph_settings(
        split_seed=seed if split else None, decade=decade, relations=relations
    )
    with open(PROCESSED_DIR / f"relation2id_{VERSION}.json", encoding="utf-8") as f:
        relation2id = json.load(f)
    with open(PROCESSED_DIR / f"entity2id_{VERSION}.json", encoding="utf-8") as f:
        entity2id = json.load(f)
    num_nodes = len(entity2id)
    if split:
        # Only the rows the frozen split allows for training (it has no val/test award edge, no
        # edge that leaks one, and no sensitive edge); rows index the canonical edge array.
        frozen = split_dir(ROOT / split_cfg["output"]["dir"], VERSION, seed)
        with open(frozen / "manifest.json", encoding="utf-8") as f:
            split_manifest = json.load(f)
        canonical = load_canonical_edges(PROCESSED_DIR, VERSION)
        split_rows = load_split(frozen)
        edges = split_train_edges(canonical, split_rows["train"])
        print(f"split {frozen.name}: {len(edges):,} of {len(canonical):,} edges are training edges")
    else:
        edges = np.load(PROCESSED_DIR / f"edges_train_{VERSION}.npy", mmap_mode="r")
    drop = tuple(relation2id[name] for name in SENSITIVE_RELATIONS)
    print(f"train edges: {len(edges):,}; dropping relations {dict(zip(SENSITIVE_RELATIONS, drop))}")
    num_relations = len(relation2id)
    if relations:
        # Applied once, here: the kept relations get the ids 0..K-1, every other relation becomes
        # "other" (id K), and the sensitive edges are removed BEFORE that so they cannot return
        # as "other" edges (see src/fairkg/data/relations.py).
        selection = load_selection(RELATIONS_FILE)
        relation_map = build_relation_map(selection, relation2id)
        mapped = apply_relation_map(np.asarray(edges), relation_map)
        removed_sensitive = len(edges) - len(mapped)
        edges, drop, num_relations = mapped, (), len(relation_names(selection))
        print(f"  relations: {len(relation2id)} -> {num_relations} (kept + other)")

    start = time.perf_counter()
    if decade:
        # The variant: also a "born in decade" edge from every person to a birth-bucket node.
        # To make this the default for a plain run, set GRAPH_DECADE_DEFAULT = True in
        # src/fairkg/constants.py (the file name keeps _decade, so the graphs are never mixed up).
        people = pd.read_parquet(PROCESSED_DIR / PEOPLE_FILE, columns=["id", "birth_decade"])
        people = people[people["id"].isin(entity2id)]  # every human should be in the graph
        graph = build_graph_with_decades(
            edges,
            num_nodes,
            len(relation2id),
            people["id"].map(entity2id).to_numpy(),
            people["birth_decade"].to_numpy(),  # NaN -> the "unknown" node
            drop,
        )
        info = graph["settings"]
        print(
            f"  decade edges: {info['birth_decade_edges']:,}; buckets: {len(info['decade_buckets'])} + unknown"
        )
    else:
        graph = build_graph(edges, num_nodes, num_relations, drop)
    if relations:
        info = graph["settings"]
        info["edges_removed"] = removed_sensitive
        info["relation_names"] = relation_names(selection)  # new id -> name
        info["relation_map"] = relation_map.tolist()  # old id -> new id (-1: dropped)
    if split:
        info = graph["settings"]
        info["split"] = frozen.name
        info["split_seed"] = seed
        info["split_train_sha256"] = split_manifest["files"]["train.npy"]
        heldout = canonical[np.concatenate([split_rows["val"], split_rows["test"]])]
        leaked = count_heldout_edges(graph, heldout)
        print(f"  val + test edges that can be read off the graph: {leaked} of {len(heldout):,}")
        if leaked:
            raise SystemExit(f"LEAK: {leaked} held-out edges are in the graph; nothing was saved")
    print(f"built in {time.perf_counter() - start:.1f} s")
    print(f"  edges removed (sensitive): {graph['settings']['edges_removed']:,}")
    print(f"  edges in graph (with inverses): {graph['edge_index'].shape[1]:,}")
    assert bool((graph["edge_index"][0][1:] >= graph["edge_index"][0][:-1]).all()), "not sorted"

    path = graph_path(settings=settings)
    save_graph(graph, path)
    size_mb = path.stat().st_size / 1e6
    print(f"saved {path.relative_to(PROCESSED_DIR.parents[1])} ({size_mb:,.0f} MB)")

    # What a training run does: load the file and start a NeighborLoader.
    start = time.perf_counter()
    loaded = load_graph(settings=settings)
    load_seconds = time.perf_counter() - start
    data = Data(
        edge_index=loaded["edge_index"],
        edge_type=loaded["edge_type"],
        num_nodes=loaded["num_nodes"],
    )
    generator = torch.Generator().manual_seed(0)
    seeds = torch.randint(0, num_nodes, (LOADER_BATCH_SIZE,), generator=generator)
    loader = NeighborLoader(
        data, num_neighbors=NUM_NEIGHBORS, batch_size=LOADER_BATCH_SIZE, input_nodes=seeds
    )
    batch = next(iter(loader))
    total_seconds = time.perf_counter() - start
    print(
        f"load_graph: {load_seconds:.1f} s; load + first NeighborLoader batch: {total_seconds:.1f} s"
    )
    print(f"  first batch: {batch.num_nodes:,} nodes, {batch.edge_index.shape[1]:,} edges")
    print(f"  target < 30 s: {'OK' if total_seconds < 30 else 'TOO SLOW'}")

    print("\nmanifest line:")
    print(
        f"{path.relative_to(PROCESSED_DIR.parents[1])}\tbuilt by scripts/02c_build_graph.py "
        f"from {'the train rows of ' + frozen.name if split else f'edges_train_{VERSION}.npy'}{' --decade' if decade else ''}{' --relations' if relations else ''}{' --split' if split else ''}\t{time.strftime('%Y-%m-%d')}\t{path.stat().st_size}\t"
        f"{file_sha256(path)}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--decade",
        action=argparse.BooleanOptionalAction,
        default=GRAPH_DECADE_DEFAULT,
        help="add a birth-bucket node and a born_in_decade edge per person (saved as its own file)",
    )
    parser.add_argument(
        "--relations",
        action="store_true",
        help="keep only the relations of configs/data/relations.yaml, the rest become 'other'",
    )
    parser.add_argument(
        "--split",
        action="store_true",
        help="build from the training rows of the frozen split and check that no val/test edge "
        "is in the graph (use this for every real run)",
    )
    parser.add_argument("--split-seed", type=int, help="seed of the split (default: the config)")
    args = parser.parse_args()
    if args.relations and args.decade:
        parser.error("--relations and --decade cannot be combined yet")
    main(args.decade, args.relations, args.split, args.split_seed)
