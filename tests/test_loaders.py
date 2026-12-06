"""Tests for the neighbour loader (issue #39): src/fairkg/data/loaders.py.

The loader gives mini-batches of a SAMPLED subgraph around the seed nodes, so the 4.6M-node graph
never has to go to the GPU as a whole. batch.n_id maps a batch node to its global node id; the
first batch.batch_size rows of n_id are the seed nodes.
"""

import numpy as np
import torch

from fairkg.data.graph import build_graph
from fairkg.data.loaders import make_neighbor_loader


def ring_graph(n: int = 12, num_relations: int = 3) -> dict:
    heads = np.arange(n)
    edges = np.stack([heads, heads % num_relations, (heads + 1) % n], axis=1)
    return build_graph(edges, num_nodes=n, num_relations=num_relations)


def global_edges(graph: dict) -> set[tuple[int, int, int]]:
    ei, et = graph["edge_index"], graph["edge_type"]
    return set(zip(ei[0].tolist(), ei[1].tolist(), et.tolist(), strict=True))


def test_batches_start_with_the_seed_nodes_in_order() -> None:
    graph = ring_graph()
    seeds = torch.tensor([5, 2, 9, 0, 7])
    loader = make_neighbor_loader(graph, seeds, batch_size=2, num_neighbors=[2, 2])
    firsts = [b.n_id[: b.batch_size] for b in loader]
    assert [len(f) for f in firsts] == [2, 2, 1]
    assert torch.equal(torch.cat(firsts), seeds)


def test_every_sampled_edge_is_a_real_edge_with_its_real_relation() -> None:
    graph = ring_graph()
    real = global_edges(graph)
    loader = make_neighbor_loader(graph, torch.arange(12), batch_size=4, num_neighbors=[3, 3])
    for batch in loader:
        src, dst = batch.n_id[batch.edge_index[0]], batch.n_id[batch.edge_index[1]]
        sampled = set(zip(src.tolist(), dst.tolist(), batch.edge_type.tolist(), strict=True))
        assert sampled <= real


def test_edge_types_include_the_inverse_relations() -> None:
    graph = ring_graph(num_relations=3)
    loader = make_neighbor_loader(graph, torch.arange(12), batch_size=12, num_neighbors=[5, 5])
    types = torch.cat([b.edge_type for b in loader]).unique()
    assert types.max() >= 3  # ids 3..5 are the inverses
    assert types.max() < graph["num_edge_types"]


def test_the_number_of_neighbours_per_node_is_limited() -> None:
    # a hub (node 0) with 8 neighbours, but only 3 may be sampled
    n = 9
    edges = np.stack([np.zeros(8, dtype=int), np.zeros(8, dtype=int), np.arange(1, n)], axis=1)
    graph = build_graph(edges, num_nodes=n, num_relations=1)
    loader = make_neighbor_loader(graph, torch.tensor([0]), batch_size=1, num_neighbors=[3])
    batch = next(iter(loader))
    assert batch.num_nodes <= 4  # the hub and at most 3 neighbours
