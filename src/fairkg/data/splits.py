"""Split handling and leakage rules for P166 (award received) link prediction.

Triples are integer arrays of shape [N, 3] with columns (head, relation, tail).

Leakage means a validation/test fact (person, P166, award) can be read off the
training graph through another relation. Two routes are handled:

1. Leaking relations: relations that are inverses or near-duplicates of P166
   (found automatically by pair overlap, in either direction).
2. P1411 ("nominated for"): removed for every (person, award) pair that
   appears in validation or test, whatever the overlap score.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DEFAULT_OVERLAP_THRESHOLD = 0.8

# helpers
def _as_triples(a) -> np.ndarray:
    a = np.asarray(a)
    if a.size == 0:
        return a.reshape(0, 3).astype(np.int64)
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError(f"triples must have shape [N, 3], got {a.shape}")
    return a.astype(np.int64, copy=False)


def _pair_keys(h: np.ndarray, t: np.ndarray, num_entities: int) -> np.ndarray:
    """Encode (h, t) pairs as single int64 keys (fast set operations)."""
    return h.astype(np.int64) * np.int64(num_entities) + t.astype(np.int64)


def _num_entities(*arrays: np.ndarray) -> int:
    m = 0
    for a in arrays:
        if len(a):
            m = max(m, int(a[:, [0, 2]].max()))
    return m + 1


def target_pairs(triples: np.ndarray, target_rel: int, n_ent: int) -> np.ndarray:
    """Unique (person, award) keys of the target relation."""
    tr = triples[triples[:, 1] == target_rel]
    return np.unique(_pair_keys(tr[:, 0], tr[:, 2], n_ent))


# 1. find inverse / near-duplicate relations of P166
def relation_overlap_table(
    train: np.ndarray,
    all_target_triples: np.ndarray,
    target_rel: int,
    threshold: float = DEFAULT_OVERLAP_THRESHOLD,
) -> pd.DataFrame:
    """Overlap of every training relation with the target relation.

    ``all_target_triples`` holds the P166 triples of train+val+test, so a
    relation is flagged if it covers the facts we will later be asked to
    predict, not only the training ones.

    For each relation r (excluding the target) the table reports:
      * fwd_cover / rev_cover: share of target pairs (h, t) that appear in r
        as (h, t) / reversed as (t, h)  -> "can the answer be read off?"
      * fwd_share / rev_share: share of r's pairs that are target pairs
        (same direction / reversed)    -> "is r a copy of the target?"
    A relation is flagged when any of the four numbers is above ``threshold``.
    """
    train = _as_triples(train)
    tgt = _as_triples(all_target_triples)
    n_ent = _num_entities(train, tgt)
    tgt = tgt[tgt[:, 1] == target_rel]
    tgt_fwd = np.unique(_pair_keys(tgt[:, 0], tgt[:, 2], n_ent))
    n_tgt = len(tgt_fwd)

    rows = []
    for r in np.unique(train[:, 1]):
        if r == target_rel:
            continue
        tr = train[train[:, 1] == r]
        r_fwd = np.unique(_pair_keys(tr[:, 0], tr[:, 2], n_ent))
        r_rev = np.unique(_pair_keys(tr[:, 2], tr[:, 0], n_ent))
        n_f = int(np.isin(tgt_fwd, r_fwd).sum())  # target pairs found as (h,t)
        n_r = int(np.isin(tgt_fwd, r_rev).sum())  # target pairs found as (t,h)
        # shares of r that are target pairs
        s_f = int(np.isin(r_fwd, tgt_fwd).sum())
        s_r = int(np.isin(r_rev, tgt_fwd).sum())
        rows.append(
            {
                "relation": int(r),
                "n_triples": len(tr),
                "fwd_cover": n_f / n_tgt if n_tgt else 0.0,
                "rev_cover": n_r / n_tgt if n_tgt else 0.0,
                "fwd_share": s_f / len(r_fwd),
                "rev_share": s_r / len(r_rev),
            }
        )
    df = pd.DataFrame(
        rows,
        columns=["relation", "n_triples", "fwd_cover", "rev_cover", "fwd_share", "rev_share"],
    )
    score_cols = ["fwd_cover", "rev_cover", "fwd_share", "rev_share"]
    df["max_overlap"] = df[score_cols].max(axis=1) if len(df) else []
    df["leaking"] = df["max_overlap"] > threshold if len(df) else []
    return df.sort_values("max_overlap", ascending=False).reset_index(drop=True)


def find_leaking_relations(
    train: np.ndarray,
    all_target_triples: np.ndarray,
    target_rel: int,
    threshold: float = DEFAULT_OVERLAP_THRESHOLD,
) -> list[int]:
    """Relation ids that are inverses / near-duplicates of the target relation."""
    df = relation_overlap_table(train, all_target_triples, target_rel, threshold)
    return [int(r) for r in df.loc[df["leaking"], "relation"]]


# 2. find and remove leaks
def find_leaks(
    train: np.ndarray,
    eval_triples: np.ndarray,
    target_rel: int,
    leaking_rels: list[int] | set[int],
) -> np.ndarray:
    """Return eval (h, P166, t) triples that can be read off ``train``.

    A triple leaks if train holds (h, r, t) or (t, r, h) for any relation r in
    ``leaking_rels`` (callers include P1411 there).
    """
    train = _as_triples(train)
    ev = _as_triples(eval_triples)
    ev = ev[ev[:, 1] == target_rel]
    if not len(ev) or not len(leaking_rels):
        return ev[:0]
    n_ent = _num_entities(train, ev)
    tr = train[np.isin(train[:, 1], list(leaking_rels))]
    seen = np.concatenate(
        [_pair_keys(tr[:, 0], tr[:, 2], n_ent), _pair_keys(tr[:, 2], tr[:, 0], n_ent)]
    )
    mask = np.isin(_pair_keys(ev[:, 0], ev[:, 2], n_ent), seen)
    return ev[mask]


@dataclass
class LeakageReport:
    leaking_relations: list[int]
    overlap_table: pd.DataFrame
    n_removed_nominated: int = 0
    n_removed_leaking: int = 0
    n_leaks_before: int = 0
    n_leaks_after: int = 0
    removed_by_relation: dict[int, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"leaking relations: {self.leaking_relations}; "
            f"removed {self.n_removed_nominated} nominated-for and "
            f"{self.n_removed_leaking} leaking-relation triples from train; "
            f"readable val/test triples {self.n_leaks_before} -> {self.n_leaks_after}"
        )


def apply_leakage_rules(
    train: np.ndarray,
    val: np.ndarray,
    test: np.ndarray,
    target_rel: int,
    nominated_rel: int | None = None,
    threshold: float = DEFAULT_OVERLAP_THRESHOLD,
    scrub_all_relations: bool = True,
) -> tuple[np.ndarray, LeakageReport]:
    """Clean the training triples so no val/test P166 fact can be read off.

    Rules:
      1. Relations that are inverses/near-duplicates of the target (overlap
         above ``threshold``) are found automatically and listed in the report.
      2. For every (person, award) pair in val/test, remove that pair from
         train under P1411 and under each leaking relation (both directions).
         Pair-level removal keeps the rest of the graph intact.
    Val/test themselves are never modified.

    ``scrub_all_relations`` (default True): a relation can score far below the
    threshold overall and still hold a few val/test pairs (real example:
    P1346 "winner" scores 0.23 but leaked 2 pairs). So by default the held-out
    pairs are removed from train under EVERY relation except the target, and
    the final leak check covers every relation in train. The threshold then
    only decides which relations are listed in the report.
    """
    train, val, test = _as_triples(train), _as_triples(val), _as_triples(test)
    all_target = np.concatenate([train, val, test])
    all_target = all_target[all_target[:, 1] == target_rel]

    table = relation_overlap_table(train, all_target, target_rel, threshold)
    leaking = [int(r) for r in table.loc[table["leaking"], "relation"]]
    if nominated_rel is not None:
        leaking = [r for r in leaking if r != nominated_rel]
    checked = set(leaking) | ({nominated_rel} if nominated_rel is not None else set())
    if scrub_all_relations:
        # check (and clean) every relation that appears in train, not only flagged ones
        checked = {int(r) for r in np.unique(train[:, 1])} - {target_rel}

    held_out = np.concatenate([val, test])
    held_out = held_out[held_out[:, 1] == target_rel]
    report = LeakageReport(leaking_relations=sorted(leaking), overlap_table=table)
    report.n_leaks_before = len(find_leaks(train, held_out, target_rel, checked))

    n_ent = _num_entities(train, val, test)
    pairs = np.unique(_pair_keys(held_out[:, 0], held_out[:, 2], n_ent))
    fwd = np.isin(_pair_keys(train[:, 0], train[:, 2], n_ent), pairs)
    rev = np.isin(_pair_keys(train[:, 2], train[:, 0], n_ent), pairs)
    hit = fwd | rev

    is_nom = (
        train[:, 1] == nominated_rel if nominated_rel is not None else np.zeros(len(train), bool)
    )
    is_leak = np.isin(train[:, 1], leaking)
    drop_nom = hit & is_nom
    if scrub_all_relations:
        # every non-target triple whose (h, t) pair is a held-out pair, either direction
        drop_leak = hit & ~is_nom & (train[:, 1] != target_rel)
    else:
        drop_leak = hit & is_leak & ~is_nom
    cleaned = train[~(drop_nom | drop_leak)]
    # which relations lost triples (so the report says WHERE the leaks were)
    dropped = train[drop_nom | drop_leak]
    rels, counts = np.unique(dropped[:, 1], return_counts=True)
    report.removed_by_relation = {int(r): int(c) for r, c in zip(rels, counts)}

    report.n_removed_nominated = int(drop_nom.sum())
    report.n_removed_leaking = int(drop_leak.sum())
    report.n_leaks_after = len(find_leaks(cleaned, held_out, target_rel, checked))
    return cleaned, report


def assert_no_leakage(
    train: np.ndarray,
    eval_triples: np.ndarray,
    target_rel: int,
    leaking_rels: list[int] | set[int],
) -> None:
    """Raise AssertionError if any eval (h, P166, t) can be read off train."""
    leaks = find_leaks(train, eval_triples, target_rel, leaking_rels)
    if len(leaks):
        raise AssertionError(
            f"{len(leaks)} val/test P166 triples can be read off training "
            f"through relations {sorted(set(leaking_rels))}; first: {leaks[:3].tolist()}"
        )