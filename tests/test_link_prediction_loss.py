"""Tests for the link-prediction loss and negative sampling (issue #40):
src/fairkg/losses/link_prediction.py.

Setup used in the hand-worked cases: 1-dimensional embeddings, DistMult with relation weight 1,
so the score of (h, r, t) is just  emb[h] * emb[t].
    entities 0, 1, 2 have embeddings 1, 2, 0
    positive (0, r, 1) scores 1*2 = 2
    negatives (0, r, 2) and (0, r, 0) score 1*0 = 0 and 1*1 = 1
"""

import math

import pytest
import torch

from fairkg.losses.link_prediction import link_prediction_loss, make_negative_sampler
from fairkg.models.decoders import Decoder


def tiny_setup() -> tuple[Decoder, torch.Tensor, torch.Tensor, torch.Tensor]:
    dec = Decoder("distmult", num_relations=1, dim=1)
    with torch.no_grad():
        dec.relation.weight.fill_(1.0)
    emb = torch.tensor([[1.0], [2.0], [0.0]])
    positives = torch.tensor([[0, 0, 1]])
    negatives = torch.tensor([[[0, 0, 2], [0, 0, 0]]])  # [B=1, K=2, 3]
    return dec, emb, positives, negatives


def test_margin_loss_by_hand() -> None:
    dec, emb, pos, neg = tiny_setup()
    # margin 2: max(0, 2 - 2 + 0) = 0 and max(0, 2 - 2 + 1) = 1 -> mean 0.5
    loss = link_prediction_loss(dec, emb, pos, neg, kind="margin", gamma=2.0)
    assert loss.item() == pytest.approx(0.5)


def test_margin_loss_is_zero_when_the_positive_wins_by_the_margin() -> None:
    dec, emb, pos, neg = tiny_setup()
    # margin 0.5: max(0, 0.5 - 2 + 0) = 0 and max(0, 0.5 - 2 + 1) = 0
    assert link_prediction_loss(dec, emb, pos, neg, kind="margin", gamma=0.5).item() == 0.0


def test_cross_entropy_loss_by_hand() -> None:
    dec, emb, pos, neg = tiny_setup()
    softplus = lambda x: math.log1p(math.exp(x))
    # offset 0.5: logits 2.5 (true), 0.5 and 1.5 (fake)
    # -log s(2.5) = softplus(-2.5);  -log(1 - s(x)) = softplus(x);  mean over the 3 entries
    expected = (softplus(-2.5) + softplus(0.5) + softplus(1.5)) / 3
    loss = link_prediction_loss(dec, emb, pos, neg, kind="ce", gamma=0.5)
    assert loss.item() == pytest.approx(expected, rel=1e-5)


def test_unknown_loss_kind_is_rejected() -> None:
    dec, emb, pos, neg = tiny_setup()
    with pytest.raises(ValueError, match="kind"):
        link_prediction_loss(dec, emb, pos, neg, kind="hinge")


@pytest.mark.parametrize("kind", ["margin", "ce"])
def test_loss_gives_gradients_to_entities_and_relations(kind: str) -> None:
    dec, emb, pos, neg = tiny_setup()
    emb = emb.clone().requires_grad_()
    link_prediction_loss(dec, emb, pos, neg, kind=kind, gamma=2.0).backward()
    assert emb.grad is not None and emb.grad.abs().sum() > 0
    assert dec.relation.weight.grad is not None and dec.relation.weight.grad.abs().sum() > 0


def test_negative_sampler_returns_k_negatives_per_positive_and_keeps_the_relation() -> None:
    triples = torch.stack([torch.arange(10), torch.arange(10) % 3, (torch.arange(10) + 1) % 10], 1)
    sampler = make_negative_sampler(triples, num_entities=10, num_relations=3, num_negatives=4)
    negatives = sampler.sample(triples[:5])[0]
    assert negatives.shape == (5, 4, 3)
    assert torch.equal(negatives[:, :, 1], triples[:5, 1:2].expand(5, 4))  # relation unchanged
    assert negatives.min() >= 0 and negatives.max() < 10


@pytest.mark.parametrize(
    ("name", "kind", "gamma"),
    [
        ("distmult", "margin", 1.0),
        ("distmult", "ce", 0.0),
        ("rotate", "margin", 1.0),
        ("rotate", "ce", 6.0),
    ],
)
def test_a_decoder_can_overfit_100_triples(name: str, kind: str, gamma: float) -> None:
    """The loss must go to about 0 on a tiny batch, and the true tails must then rank well.

    Free entity vectors stand in for the encoder. The loss only compares each true triple with
    K random fakes, so the ranks against ALL entities are good but not perfect.
    RotatE scores are never positive, so its cross-entropy needs a positive offset gamma.
    """
    from torch import nn

    from fairkg.eval.ranking import filtered_ranks, rank_metrics

    torch.manual_seed(0)
    n_entities, n_relations, dim = 50, 3, 16
    triples = torch.stack(
        [
            torch.randint(0, n_entities, (100,)),
            torch.randint(0, n_relations, (100,)),
            torch.randint(0, n_entities, (100,)),
        ],
        dim=1,
    )
    emb = nn.Parameter(torch.randn(n_entities, dim) * 0.1)
    decoder = Decoder(name, n_relations, dim)
    sampler = make_negative_sampler(triples, n_entities, n_relations, num_negatives=8)
    optimizer = torch.optim.Adam([emb, *decoder.parameters()], lr=0.05)

    losses = []
    for _ in range(300):
        negatives = sampler.sample(triples)[0]
        loss = link_prediction_loss(decoder, emb, triples, negatives, kind=kind, gamma=gamma)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert losses[-1] < 0.15
    assert losses[-1] < losses[0] / 5

    with torch.no_grad():
        scores = decoder.score_tails(emb[triples[:, 0]], triples[:, 1], emb)
    mrr = rank_metrics(filtered_ranks(scores, triples[:, 2], [], [], ties="realistic"))["mrr"]
    assert mrr > 0.5  # 50 candidates: an untrained model has MRR of about 0.09
