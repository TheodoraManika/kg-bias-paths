"""The neighbour loader (issue #39): mini-batches of a sampled subgraph around seed nodes.

The whole graph stays in CPU memory; each batch holds only the seed nodes and a few sampled
neighbours per layer, so it fits on the GPU. A batch has:
    batch.n_id        global node id of every batch node (the first batch.batch_size are the seeds)
    batch.edge_index  the sampled edges, with batch-local node numbers
    batch.edge_type   their edge types (relation ids, inverses included)
"""

import torch
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader

from fairkg.constants import LOADER_BATCH_SIZE, NUM_NEIGHBORS


def make_neighbor_loader(
    graph: dict,
    seeds: torch.Tensor,
    batch_size: int = LOADER_BATCH_SIZE,
    num_neighbors: list[int] = NUM_NEIGHBORS,
    shuffle: bool = False,
) -> NeighborLoader:
    """Batches around `seeds` (global node ids) of a graph from `fairkg.data.graph.load_graph`.

    num_neighbors has one entry per encoder layer: how many neighbours to sample at each hop.
    """
    data = Data(
        edge_index=graph["edge_index"], edge_type=graph["edge_type"], num_nodes=graph["num_nodes"]
    )
    return NeighborLoader(
        data,
        num_neighbors=num_neighbors,
        batch_size=batch_size,
        input_nodes=seeds,
        shuffle=shuffle,
    )
