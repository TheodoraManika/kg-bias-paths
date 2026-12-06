"""Tests for the R-GCN encoder (issue #39): src/fairkg/models/encoders.py.

The hand-worked cases use 1-dimensional features and set every weight by hand, so the expected
output is a number you can check on paper.
Message passing in PyG: edge_index = [[source nodes], [target nodes]]; a message goes from the
source to the target, and the target node's output is built from its INCOMING edges.
"""

import numpy as np
import pytest
import torch

from fairkg.data.graph import build_graph
from fairkg.data.loaders import make_neighbor_loader
from fairkg.losses.link_prediction import link_prediction_loss
from fairkg.models.decoders import Decoder
from fairkg.models.encoders import RGCNEncoder


def set_weights(encoder: RGCNEncoder, weight: list[float], root: float = 0.0) -> None:
    """Full per-relation weights (num_bases=None), 1x1 each; no self-connection, no bias."""
    for layer in encoder.layers:
        with torch.no_grad():
            layer.weight.copy_(torch.tensor(weight).view(-1, 1, 1))
            layer.root.fill_(root)
            layer.bias.zero_()


def test_output_has_one_vector_per_node_of_size_hidden_dim() -> None:
    enc = RGCNEncoder(in_dim=8, hidden_dim=6, num_edge_types=4, num_layers=2, num_bases=2)
    x = torch.randn(5, 8)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]])
    out = enc(x, edge_index, torch.tensor([0, 1, 3]))
    assert out.shape == (5, 6)
    assert enc.out_dim == 6


def test_zero_layers_returns_the_input_unchanged() -> None:
    enc = RGCNEncoder(in_dim=8, hidden_dim=6, num_edge_types=4, num_layers=0)
    x = torch.randn(5, 8)
    out = enc(x, torch.tensor([[0], [1]]), torch.tensor([0]))
    assert torch.equal(out, x)
    assert enc.out_dim == 8  # no layer changes the size


def test_basis_decomposition_shares_a_few_weight_matrices_between_relations() -> None:
    enc = RGCNEncoder(in_dim=8, hidden_dim=6, num_edge_types=100, num_layers=1, num_bases=3)
    layer = enc.layers[0]
    assert tuple(layer.weight.shape) == (3, 8, 6)  # 3 shared matrices, not 100
    assert tuple(layer.comp.shape) == (100, 3)  # each relation is a mix of the 3


def test_each_relation_uses_its_own_weight_by_hand() -> None:
    # node 2 receives from node 0 over relation 0 (weight 2) and from node 1 over relation 1 (weight 10)
    enc = RGCNEncoder(in_dim=1, hidden_dim=1, num_edge_types=2, num_layers=1, num_bases=None)
    set_weights(enc, weight=[2.0, 10.0])
    x = torch.tensor([[1.0], [3.0], [0.0]])
    out = enc(x, torch.tensor([[0, 1], [2, 2]]), torch.tensor([0, 1]))
    # node 2: 2 * 1 + 10 * 3 = 32. Nodes 0 and 1 have no incoming edge -> 0: messages go
    # from the source to the target only.
    assert out.flatten().tolist() == [0.0, 0.0, 32.0]


def test_neighbours_of_the_same_relation_are_averaged() -> None:
    # node 2 receives from nodes 0 and 1, both over relation 0 (weight 2): mean(2*1, 2*3) = 4
    enc = RGCNEncoder(in_dim=1, hidden_dim=1, num_edge_types=1, num_layers=1, num_bases=None)
    set_weights(enc, weight=[2.0])
    x = torch.tensor([[1.0], [3.0], [0.0]])
    out = enc(x, torch.tensor([[0, 1], [2, 2]]), torch.tensor([0, 0]))
    assert out[2].item() == pytest.approx(4.0)


def test_the_node_s_own_vector_is_kept_through_the_root_weight() -> None:
    enc = RGCNEncoder(in_dim=1, hidden_dim=1, num_edge_types=1, num_layers=1, num_bases=None)
    set_weights(enc, weight=[2.0], root=5.0)
    x = torch.tensor([[1.0], [3.0], [0.0]])
    out = enc(x, torch.tensor([[0], [2]]), torch.tensor([0]))
    # node 1 has no incoming edge: only its own vector, 5 * 3 = 15
    assert out[1].item() == pytest.approx(15.0)
    assert out[2].item() == pytest.approx(2.0)  # 2 * x0, own vector is 0


@pytest.mark.parametrize(("num_layers", "reaches"), [(1, False), (2, True)])
def test_the_number_of_layers_sets_how_many_hops_information_travels(
    num_layers: int, reaches: bool
) -> None:
    # chain 0 -> 1 -> 2, only node 0 has a nonzero feature; node 2 is two hops away
    enc = RGCNEncoder(
        in_dim=1, hidden_dim=1, num_edge_types=1, num_layers=num_layers, num_bases=None
    )
    set_weights(enc, weight=[1.0])
    x = torch.tensor([[1.0], [0.0], [0.0]])
    out = enc(x, torch.tensor([[0, 1], [1, 2]]), torch.tensor([0, 0]))
    assert (out[2].item() > 0) is reaches


def small_graph() -> dict:
    """4 nodes, 3 relations (so 6 edge types: the inverses have ids 3, 4, 5)."""
    edges = np.array([[0, 0, 1], [1, 1, 2], [2, 2, 3], [0, 1, 3]])
    return build_graph(edges, num_nodes=4, num_relations=3)


def test_the_encoder_runs_on_neighbor_loader_batches_with_inverse_edge_types() -> None:
    graph = small_graph()
    enc = RGCNEncoder(
        in_dim=4, hidden_dim=4, num_edge_types=graph["num_edge_types"], num_layers=2, num_bases=2
    )
    features = torch.randn(graph["num_nodes"], 4)
    loader = make_neighbor_loader(graph, seeds=torch.arange(4), batch_size=2, num_neighbors=[2, 2])
    for batch in loader:
        out = enc(features[batch.n_id], batch.edge_index, batch.edge_type)
        assert out.shape == (batch.num_nodes, 4)
        assert torch.isfinite(out).all()


def test_the_link_prediction_loss_sends_gradients_to_every_layer() -> None:
    graph = small_graph()
    enc = RGCNEncoder(
        in_dim=4, hidden_dim=4, num_edge_types=graph["num_edge_types"], num_layers=2, num_bases=2
    )
    decoder = Decoder("distmult", num_relations=3, dim=4)
    features = torch.randn(4, 4)
    batch = next(iter(make_neighbor_loader(graph, torch.arange(4), 4, num_neighbors=[3, 3])))
    emb = enc(features[batch.n_id], batch.edge_index, batch.edge_type)
    # all 4 nodes are in the batch, so local index = position in n_id; map global -> local
    local = torch.empty(4, dtype=torch.long)
    local[batch.n_id] = torch.arange(len(batch.n_id))
    positives = torch.tensor([[0, 0, 1], [1, 1, 2]])
    negatives = torch.tensor([[[0, 0, 3], [0, 0, 2]], [[1, 1, 0], [1, 1, 3]]])
    loss = link_prediction_loss(
        decoder,
        emb,
        _to_local(local, positives),
        _to_local(local, negatives),
    )
    loss.backward()
    for name, p in enc.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name
    assert decoder.relation.weight.grad.abs().sum() > 0


def _to_local(local: torch.Tensor, triples: torch.Tensor) -> torch.Tensor:
    """Replace the head and tail ids of (head, relation, tail) triples by batch-local ids."""
    out = triples.clone()
    out[..., 0] = local[triples[..., 0]]
    out[..., 2] = local[triples[..., 2]]
    return out
