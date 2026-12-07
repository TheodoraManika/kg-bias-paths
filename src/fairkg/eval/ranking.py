"""Filtered ranking metrics (issue #36), built on PyKEEN's ranking code.

Every method is scored with these functions, so a rank means the same thing everywhere. The
columns of a score matrix are the candidate awards, in the order of `cache.candidates["P166"]`;
the filter lists come from the evaluation cache (eval_cache.py).

Filtered rank (README 5.1): rank = 1 + number of candidates that score higher than the true
answer, NOT counting the person's other known-true answers.

Ties (several candidates with the target's score):
    "optimistic" (default, the README formula): the target goes first, so it only loses to
        STRICTLY higher scores. A model that scores everything the same gets MRR 1.0.
    "realistic": the target goes in the middle of its tie. Use it to check that good numbers are
        not an artifact of ties.
"""

import numpy as np
import torch
from pykeen.evaluation.ranks import Ranks
from pykeen.metrics.ranking import HitsAtK, InverseHarmonicMeanRank


def filtered_ranks(scores, target, filter_rows, filter_cols, ties="optimistic") -> torch.Tensor:
    """Filtered rank (1 = best) of the true answer of each row of `scores` [B, n_candidates].

    target: [B] column of the true answer. filter_rows / filter_cols: the other true answers to
    ignore, as (row in batch, column) pairs, exactly what `QuerySet.batch_filter` returns.
    """
    if ties not in ("optimistic", "realistic"):
        raise ValueError(f"unknown ties rule {ties!r}; use 'optimistic' or 'realistic'")
    if torch.isnan(scores).any():  # PyKEEN reads NaN as "filtered", so catch real NaNs first
        raise ValueError("scores contain NaN (a diverged model?); ranks would be meaningless")

    target = torch.as_tensor(target, device=scores.device)  # the cache gives numpy arrays
    true_score = scores.gather(1, target.unsqueeze(1))
    candidates = scores.clone()
    rows = torch.as_tensor(filter_rows, dtype=torch.long, device=scores.device)
    cols = torch.as_tensor(filter_cols, dtype=torch.long, device=scores.device)
    candidates[rows, cols] = float("nan")

    ranks = Ranks.from_scores(true_score=true_score, all_scores=candidates)
    return getattr(ranks, ties).double()


def rank_metrics(ranks, ks=(1, 3, 10)) -> dict[str, float]:
    """MRR and Hits@k of a vector of ranks (all NaN when there are no queries)."""
    ranks = torch.as_tensor(ranks).double().cpu().numpy()
    if len(ranks) == 0:
        return {"n": 0, "mrr": np.nan, **{f"hits@{k}": np.nan for k in ks}}
    return {
        "n": len(ranks),
        "mrr": float(InverseHarmonicMeanRank()(ranks)),
        **{f"hits@{k}": float(HitsAtK(k)(ranks)) for k in ks},
    }


def rank_queries(score_fn, queries, batch_size=256, ties="optimistic") -> torch.Tensor:
    """Filtered rank of every query of a `QuerySet`, one per query (not averaged).

    score_fn(heads) returns the scores of all candidates for a batch of query heads, shape
    [len(heads), n_candidates]. Per-query ranks are kept because the group, degree and
    decomposition analyses need them.
    """
    ranks = []
    for start in range(0, len(queries), batch_size):
        stop = min(start + batch_size, len(queries))
        scores = score_fn(queries.heads[start:stop])
        if tuple(scores.shape[:1]) != (stop - start,) or scores.ndim != 2:
            raise ValueError(f"score_fn must return shape [{stop - start}, n_candidates]")
        rows, cols = queries.batch_filter(start, stop)
        ranks.append(filtered_ranks(scores, queries.target[start:stop], rows, cols, ties).cpu())
    return torch.cat(ranks) if ranks else torch.empty(0, dtype=torch.double)
