"""Link-prediction loss with negative sampling (issue #40, README section 5.2).

The loss formulas and the sampler are PyKEEN's. Two losses are supported, chosen with `kind`:
    "margin": margin ranking loss  max(0, gamma - f(true) + f(fake))   (the original TransE loss)
    "ce":     logistic loss, true triples -> 1 and fake triples -> 0 on sigmoid(f + gamma)
Both are AVERAGED over the pairs / triples, not summed as in the README formulas: the same
objective divided by a constant, so batch size and number of negatives do not change its scale.
"""

import torch
from pykeen.losses import BCEWithLogitsLoss, MarginRankingLoss
from pykeen.sampling import BasicNegativeSampler

from fairkg.models.decoders import Decoder


def make_negative_sampler(
    triples: torch.Tensor, num_entities: int, num_relations: int, num_negatives: int
) -> BasicNegativeSampler:
    """`sampler.sample(positives)[0]` -> [B, num_negatives, 3]: each fake replaces the head or tail."""
    return BasicNegativeSampler(
        mapped_triples=triples,
        num_entities=num_entities,
        num_relations=num_relations,
        num_negs_per_pos=num_negatives,
    )


def score_triples(
    decoder: Decoder, entity_emb: torch.Tensor, triples: torch.Tensor
) -> torch.Tensor:
    """Scores of (head, relation, tail) id triples [..., 3], looking the vectors up in entity_emb."""
    h, r, t = triples.unbind(-1)
    return decoder(entity_emb[h], r, entity_emb[t])


def link_prediction_loss(
    decoder: Decoder,
    entity_emb: torch.Tensor,
    positives: torch.Tensor,
    negatives: torch.Tensor,
    kind: str = "margin",
    gamma: float = 1.0,
) -> torch.Tensor:
    """positives [B, 3] and negatives [B, K, 3] are (head, relation, tail) id triples."""
    pos = score_triples(decoder, entity_emb, positives).unsqueeze(1)  # [B, 1]
    neg = score_triples(decoder, entity_emb, negatives)  # [B, K]
    if kind == "margin":
        return MarginRankingLoss(margin=gamma)(pos, neg)
    if kind == "ce":
        logits = torch.cat([pos, neg], dim=1) + gamma
        target = torch.cat([torch.ones_like(pos), torch.zeros_like(neg)], dim=1)
        return BCEWithLogitsLoss()(logits, target)
    raise ValueError(f"unknown loss kind {kind!r}; use 'margin' or 'ce'")
