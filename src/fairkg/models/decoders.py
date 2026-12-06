"""DistMult and RotatE decoders (issue #40): turn entity vectors and a relation into a score.

The scoring formulas are PyKEEN's (`DistMultInteraction`, `RotatEInteraction`). This file only adds
the relation embeddings, which the decoder owns, and the real <-> complex conversion for RotatE.

Higher score = more likely true. RotatE scores are never positive (minus a distance).

    decoder(h, r, t)                     scores of given triples      -> [...]
    decoder.score_tails(h, r, entities)  score of EVERY entity as tail -> [B, n_entities]
        (columns follow the order of `entities`; this is what ranking.py needs for evaluation)

h, t, entities are entity vectors [..., dim] (from the encoder); r holds relation ids.
RotatE reads each vector as dim/2 complex numbers, stored as [real, imaginary] pairs.
"""

import torch
from pykeen.nn.modules import DistMultInteraction, RotatEInteraction
from pykeen.utils import complex_normalize
from torch import nn

INTERACTIONS = {"distmult": DistMultInteraction, "rotate": RotatEInteraction}


def as_complex(x: torch.Tensor) -> torch.Tensor:
    return torch.view_as_complex(x.unflatten(-1, (-1, 2)).contiguous())


class Decoder(nn.Module):
    def __init__(self, name: str, num_relations: int, dim: int) -> None:
        super().__init__()
        if name not in INTERACTIONS:
            raise ValueError(f"unknown decoder {name!r}; use one of {tuple(INTERACTIONS)}")
        if name == "rotate" and dim % 2:
            raise ValueError(f"RotatE needs an even dim (real + imaginary parts), got {dim}")
        self.rotate = name == "rotate"
        self.interaction = INTERACTIONS[name]()
        self.relation = nn.Embedding(num_relations, dim)

    def prepare(self, h, r, t):
        r = self.relation(r)
        if self.rotate:
            h, r, t = as_complex(h), complex_normalize(as_complex(r)), as_complex(t)
        return h, r, t

    def forward(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.interaction(*self.prepare(h, r, t))

    def score_tails(self, h: torch.Tensor, r: torch.Tensor, entities: torch.Tensor) -> torch.Tensor:
        h, r, entities = self.prepare(h, r, entities)
        return self.interaction.score_t(h, r, entities)
