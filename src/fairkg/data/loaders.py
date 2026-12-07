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
from torch_geometric.sampler import NodeSamplerInput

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


class SubgraphSampler:
    """Sample the neighbourhood of ANY set of seed nodes (a training step has its own seeds).

    `sample(seeds)` returns a batch like `make_neighbor_loader` does (n_id, edge_index, edge_type),
    with the seeds as the first rows of n_id in the order given (give each node once).
    `drop_pairs` [P, 2] are (head, tail) node pairs whose edges are removed from the batch, in
    both directions and whatever their relation: the edge of a training triple must not be visible
    to the encoder that is asked to predict it. With `num_neighbors=[]` (no layers) only the seeds
    are returned.
    """

    def __init__(self, graph: dict, num_neighbors: list[int]) -> None:
        self.num_neighbors = list(num_neighbors)
        self.num_nodes = graph["num_nodes"]
        if self.num_neighbors:
            data = Data(
                edge_index=graph["edge_index"],
                edge_type=graph["edge_type"],
                num_nodes=graph["num_nodes"],
            )
            # the loader is only used for its sampler; the seeds change at every call
            self._loader = NeighborLoader(
                data,
                num_neighbors=self.num_neighbors,
                input_nodes=torch.zeros(1, dtype=torch.long),
                batch_size=1,
            )

    def sample(self, seeds: torch.Tensor, drop_pairs: torch.Tensor | None = None) -> Data:
        seeds = torch.as_tensor(seeds, dtype=torch.long)
        if not self.num_neighbors:
            empty = torch.empty(0, dtype=torch.long)
            return Data(n_id=seeds, edge_index=torch.stack([empty, empty]), edge_type=empty)
        sampled = self._loader.node_sampler.sample_from_nodes(
            NodeSamplerInput(input_id=torch.arange(len(seeds)), node=seeds)
        )
        batch = self._loader.filter_fn(sampled)
        if drop_pairs is not None and len(drop_pairs):
            pairs = torch.as_tensor(drop_pairs, dtype=torch.long)
            n = self.num_nodes
            dropped = torch.cat([pairs[:, 0] * n + pairs[:, 1], pairs[:, 1] * n + pairs[:, 0]])
            key = batch.n_id[batch.edge_index[0]] * n + batch.n_id[batch.edge_index[1]]
            keep = ~torch.isin(key, dropped)
            batch.edge_index = batch.edge_index[:, keep]
            batch.edge_type = batch.edge_type[keep]
        return batch
