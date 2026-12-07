"""Tests for the filtered ranking metrics (issue #36): src/fairkg/eval/ranking.py.

Every expected number is worked out by hand in the comments, on tiny score matrices.
"""

import numpy as np
import pytest
import torch

from fairkg.eval import ranking as rk
from fairkg.eval.eval_cache import QuerySet


def no_filter() -> tuple[np.ndarray, np.ndarray]:
    return np.array([], dtype=np.int64), np.array([], dtype=np.int64)


def test_rank_is_one_plus_number_of_higher_scores() -> None:
    scores = torch.tensor([[0.1, 0.9, 0.5, 0.3]])
    # target is column 2 (score 0.5); only column 1 (0.9) is higher -> rank 2
    ranks = rk.filtered_ranks(scores, torch.tensor([2]), *no_filter())
    assert ranks.tolist() == [2.0]


def test_best_scoring_target_has_rank_one() -> None:
    scores = torch.tensor([[0.1, 0.9, 0.5]])
    assert rk.filtered_ranks(scores, torch.tensor([1]), *no_filter()).tolist() == [1.0]


def test_filtered_candidates_are_removed_before_ranking() -> None:
    scores = torch.tensor([[0.1, 0.9, 0.5, 0.8]])
    target = torch.tensor([2])
    # columns 1 and 3 beat the target -> rank 3 unfiltered
    assert rk.filtered_ranks(scores, target, *no_filter()).tolist() == [3.0]
    # column 1 is another TRUE answer of the same person: remove it -> rank 2
    rows, cols = np.array([0]), np.array([1])
    assert rk.filtered_ranks(scores, target, rows, cols).tolist() == [2.0]


def test_filter_applies_only_to_its_own_row() -> None:
    scores = torch.tensor([[0.9, 0.5], [0.9, 0.5]])
    target = torch.tensor([1, 1])
    rows, cols = np.array([1]), np.array([0])  # remove column 0 for row 1 only
    assert rk.filtered_ranks(scores, target, rows, cols).tolist() == [2.0, 1.0]


def test_input_scores_are_not_modified() -> None:
    scores = torch.tensor([[0.1, 0.9, 0.5]])
    before = scores.clone()
    rk.filtered_ranks(scores, torch.tensor([2]), np.array([0]), np.array([1]))
    assert torch.equal(scores, before)


def test_ties_optimistic_counts_only_strictly_higher() -> None:
    # all scores equal: nothing is strictly higher -> rank 1 (the README formula)
    scores = torch.zeros(1, 4)
    assert rk.filtered_ranks(scores, torch.tensor([3]), *no_filter()).tolist() == [1.0]


def test_ties_realistic_puts_target_in_the_middle_of_its_tie() -> None:
    # 4 equal scores: the target shares ranks 1..4 -> average rank 2.5
    scores = torch.zeros(1, 4)
    ranks = rk.filtered_ranks(scores, torch.tensor([3]), *no_filter(), ties="realistic")
    assert ranks.tolist() == [2.5]


def test_ties_realistic_ignores_filtered_candidates() -> None:
    # columns 0, 1, 2 tie with the target (col 3); column 0 is filtered away,
    # so the tie has 3 members (cols 1, 2, 3) -> rank 1 + 0 + (2 / 2) = 2
    scores = torch.zeros(1, 4)
    ranks = rk.filtered_ranks(
        scores, torch.tensor([3]), np.array([0]), np.array([0]), ties="realistic"
    )
    assert ranks.tolist() == [2.0]


def test_unknown_tie_rule_is_rejected() -> None:
    with pytest.raises(ValueError, match="ties"):
        rk.filtered_ranks(torch.zeros(1, 2), torch.tensor([0]), *no_filter(), ties="lucky")


def test_nan_scores_are_rejected() -> None:
    scores = torch.tensor([[0.1, float("nan")]])
    with pytest.raises(ValueError, match="NaN"):
        rk.filtered_ranks(scores, torch.tensor([0]), *no_filter())


def test_rank_metrics_mrr_and_hits() -> None:
    ranks = torch.tensor([1.0, 2.0, 4.0, 20.0])
    m = rk.rank_metrics(ranks, ks=(1, 3, 10))
    assert m["mrr"] == pytest.approx((1 + 1 / 2 + 1 / 4 + 1 / 20) / 4)
    assert m["hits@1"] == pytest.approx(1 / 4)
    assert m["hits@3"] == pytest.approx(2 / 4)
    assert m["hits@10"] == pytest.approx(3 / 4)
    assert m["n"] == 4


def test_rank_metrics_default_ks_are_1_3_10() -> None:
    m = rk.rank_metrics(torch.tensor([1.0]))
    assert {"hits@1", "hits@3", "hits@10"} <= set(m)


def test_rank_metrics_of_no_queries_is_nan_not_a_crash() -> None:
    m = rk.rank_metrics(torch.tensor([]))
    assert m["n"] == 0
    assert np.isnan(m["mrr"])


def make_queries() -> QuerySet:
    """3 queries; filter lists [1], [], [0, 2] -> ptr [0, 1, 1, 3]."""
    return QuerySet(
        name="test",
        rows=np.arange(3),
        heads=np.array([10, 11, 12]),
        tails=np.array([100, 101, 102]),
        target=np.array([2, 0, 1]),
        person=np.arange(3),
        filter_ptr=np.array([0, 1, 1, 3]),
        filter_idx=np.array([1, 0, 2]),
    )


def test_rank_queries_matches_a_slow_loop_for_any_batch_size() -> None:
    torch.manual_seed(0)
    table = torch.randn(3, 5)  # score of every candidate for every query
    queries = make_queries()

    def score_fn(heads: np.ndarray) -> torch.Tensor:
        return table[torch.from_numpy(heads - 10)]

    expected = []
    for i in range(3):
        s = table[i].clone()
        s[queries.filter_of(i)] = float("-inf")
        t = int(queries.target[i])
        expected.append(1 + int((s > s[t]).sum()))

    for batch_size in (1, 2, 3, 100):
        got = rk.rank_queries(score_fn, queries, batch_size=batch_size)
        assert got.tolist() == [float(e) for e in expected]


def test_rank_queries_of_an_empty_query_set() -> None:
    empty = QuerySet(
        name="test",
        rows=np.array([], dtype=np.int64),
        heads=np.array([], dtype=np.int64),
        tails=np.array([], dtype=np.int64),
        target=np.array([], dtype=np.int64),
        person=np.array([], dtype=np.int64),
        filter_ptr=np.array([0]),
        filter_idx=np.array([], dtype=np.int64),
    )
    ranks = rk.rank_queries(lambda h: torch.zeros(len(h), 3), empty, batch_size=4)
    assert len(ranks) == 0


def test_rank_queries_rejects_wrong_score_shape() -> None:
    queries = make_queries()
    with pytest.raises(ValueError, match="shape"):
        rk.rank_queries(lambda h: torch.zeros(len(h) + 1, 5), queries, batch_size=3)


def test_ranks_agree_with_pykeens_evaluator_including_ties_and_filters() -> None:
    """Independent check: PyKEEN's RankBasedEvaluator on the same random scores.

    Scores are small integers on purpose, so there are many ties. PyKEEN's "optimistic" rank must
    equal our default and its "realistic" rank (the middle of the tie) must equal ties="realistic".
    """
    from pykeen.evaluation import RankBasedEvaluator

    torch.manual_seed(0)
    b, n = 40, 12
    scores = torch.randint(0, 4, (b, n)).double()
    target = torch.randint(0, n, (b,))
    mask = torch.zeros(b, n)  # other true answers, never the target itself
    for i in range(b):
        others = [c for c in torch.randperm(n).tolist() if c != int(target[i])][:3]
        mask[i, others[: i % 4]] = 1
    rows, cols = np.nonzero(mask.numpy())

    # PyKEEN's process_scores_ ignores dense_positive_mask; its own evaluate() filters by setting
    # the scores of the other true answers to NaN before calling it, so we do the same.
    true_scores = scores[torch.arange(b), target].unsqueeze(1)
    their_scores = scores.masked_fill(mask.bool(), float("nan"))
    evaluator = RankBasedEvaluator(filtered=True, clear_on_finalize=False)
    hrt = torch.stack([torch.arange(b), torch.zeros(b, dtype=torch.long), target], dim=1)
    evaluator.process_scores_(
        hrt,
        "tail",
        their_scores,
        true_scores=true_scores,
    )
    theirs = {
        kind: torch.as_tensor(evaluator.ranks[("tail", kind)][0]).double()
        for kind in ("optimistic", "realistic")
    }

    ours_opt = rk.filtered_ranks(scores, target, rows, cols, ties="optimistic")
    ours_avg = rk.filtered_ranks(scores, target, rows, cols, ties="realistic")
    assert torch.equal(ours_opt, theirs["optimistic"])
    assert torch.allclose(ours_avg, theirs["realistic"])


def test_empty_filter_given_as_plain_lists_is_accepted() -> None:
    scores = torch.tensor([[0.1, 0.9, 0.5]])
    assert rk.filtered_ranks(scores, torch.tensor([2]), [], []).tolist() == [2.0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_ranks_on_the_gpu_with_targets_and_filters_from_the_cpu() -> None:
    """Scores are on the GPU, the targets and filter lists (numpy, from the cache) on the CPU."""
    scores = torch.tensor([[0.1, 0.9, 0.5, 0.8]], device="cuda")
    ranks = rk.filtered_ranks(scores, np.array([2]), np.array([0]), np.array([1]))
    assert ranks.tolist() == [2.0]  # column 1 is filtered; only column 3 beats the target
