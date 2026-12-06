"""The R-GCN encoder (issue #39): turns input features and the graph into entity vectors.

A stack of PyG `RGCNConv` layers with basis decomposition (the weight of every relation is a mix
of `num_bases` shared matrices, so ~1,600 edge types do not need ~1,600 weight matrices) and a ReLU
between the layers. The last layer has no ReLU, so the vectors can be negative, which the
decoders need.

    encoder(x, edge_index, edge_type) -> [num_nodes_in_batch, out_dim]

x are the input features of the nodes of the batch (frozen TransE vectors or a learnable table:
the caller looks them up, `features[batch.n_id]`). edge_index and edge_type come from the
`NeighborLoader` batch. `num_edge_types` is `graph["num_edge_types"]` (relations AND inverses).
`num_layers` = 0..3 is the depth sweep: with 0 layers the input is returned unchanged.
"""

import torch
from torch import nn
from torch_geometric.nn import RGCNConv


class RGCNEncoder(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_edge_types: int,
        num_layers: int = 2,
        num_bases: int | None = 30,
    ) -> None:
        super().__init__()
        dims = [in_dim] + [hidden_dim] * num_layers
        self.layers = nn.ModuleList(
            RGCNConv(dims[i], dims[i + 1], num_edge_types, num_bases=num_bases)
            for i in range(num_layers)
        )
        self.out_dim = dims[-1]

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor
    ) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index, edge_type)
            if i < len(self.layers) - 1:
                x = x.relu()
        return x
