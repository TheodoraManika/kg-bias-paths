"""Tests for the DistMult and RotatE decoders (issue #40): src/fairkg/models/decoders.py.

Small hand-worked numbers; the decoder only turns entity vectors + a relation into scores.
"""

import pytest
import torch

from fairkg.models.decoders import Decoder


def decoder_with_relations(name: str, relations: list[list[float]]) -> Decoder:
    dec = Decoder(name, num_relations=len(relations), dim=len(relations[0]))
    with torch.no_grad():
        dec.relation.weight.copy_(torch.tensor(relations))
    return dec


def test_distmult_score_is_the_sum_of_h_times_r_times_t() -> None:
    dec = decoder_with_relations("distmult", [[3.0, 4.0]])
    h, t = torch.tensor([[1.0, 2.0]]), torch.tensor([[5.0, 6.0]])
    # 1*3*5 + 2*4*6 = 15 + 48 = 63
    assert dec(h, torch.tensor([0]), t).tolist() == [63.0]


def test_rotate_perfect_rotation_scores_zero() -> None:
    # one complex number per vector, stored as [real, imaginary].
    # h = 1, relation = a quarter turn (i), t = i  ->  h * r = i = t  ->  distance 0
    dec = decoder_with_relations("rotate", [[0.0, 1.0]])
    h, t = torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1.0]])
    assert dec(h, torch.tensor([0]), t).item() == pytest.approx(0.0, abs=1e-6)


def test_rotate_wrong_target_scores_below_perfect() -> None:
    dec = decoder_with_relations("rotate", [[0.0, 1.0]])
    h = torch.tensor([[1.0, 0.0]])
    good = dec(h, torch.tensor([0]), torch.tensor([[0.0, 1.0]]))
    bad = dec(h, torch.tensor([0]), torch.tensor([[0.0, -1.0]]))  # -i: two quarter turns away
    assert bad.item() < good.item()
    assert bad.item() == pytest.approx(-2.0, abs=1e-5)  # |i - (-i)| = 2


def test_rotate_only_uses_the_angle_of_the_relation() -> None:
    h, t = torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1.0]])
    small = decoder_with_relations("rotate", [[0.0, 1.0]])
    large = decoder_with_relations("rotate", [[0.0, 7.0]])  # same angle, bigger length
    rel = torch.tensor([0])
    assert large(h, rel, t).item() == pytest.approx(small(h, rel, t).item(), abs=1e-6)


@pytest.mark.parametrize("name", ["distmult", "rotate"])
def test_score_tails_matches_scoring_every_candidate_one_by_one(name: str) -> None:
    """Training (forward) and evaluation (score_tails) must give the same score."""
    torch.manual_seed(0)
    dec = Decoder(name, num_relations=3, dim=4)
    entities = torch.randn(7, 4)
    heads, rel = entities[[0, 5]], torch.tensor([1, 2])
    all_scores = dec.score_tails(heads, rel, entities)
    assert all_scores.shape == (2, 7)
    for j in range(7):
        one = dec(heads, rel, entities[j].expand(2, 4))
        assert torch.allclose(all_scores[:, j], one, atol=1e-5)


@pytest.mark.parametrize("name", ["distmult", "rotate"])
def test_forward_accepts_extra_batch_dimensions(name: str) -> None:
    """Negatives have shape [B, K]: the decoder must score them in one call."""
    dec = Decoder(name, num_relations=3, dim=4)
    h, t = torch.randn(2, 5, 4), torch.randn(2, 5, 4)
    rel = torch.tensor([[0] * 5, [1] * 5])
    assert dec(h, rel, t).shape == (2, 5)


def test_rotate_needs_an_even_dimension() -> None:
    with pytest.raises(ValueError, match="even"):
        Decoder("rotate", num_relations=2, dim=3)


def test_unknown_decoder_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="decoder"):
        Decoder("transe", num_relations=2, dim=4)
