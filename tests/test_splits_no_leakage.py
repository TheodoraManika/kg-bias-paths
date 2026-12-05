"""Leakage tests: no val/test (h, P166, t) may be readable from training."""

import numpy as np
import pytest

from fairkg.data.splits import (
    apply_leakage_rules,
    assert_no_leakage,
    find_leaking_relations,
    find_leaks,
    relation_overlap_table,
)

P166, P1411 = 0, 1  # award received, nominated for
INV, NEAR, OTHER = 2, 3, 4  # inverse of P166, near-duplicate, unrelated
N_PEOPLE, N_AWARDS = 200, 20


def _toy(seed: int = 0):
    """People 0..199, awards 1000..1019. Returns train, val, test triples."""
    rng = np.random.default_rng(seed)
    people = np.arange(N_PEOPLE)
    awards = 1000 + rng.integers(0, N_AWARDS, N_PEOPLE)
    p166 = np.stack([people, np.full(N_PEOPLE, P166), awards], 1)

    split = rng.permutation(N_PEOPLE)
    tr_i, va_i, te_i = split[:140], split[140:170], split[170:]
    train_p166, val, test = p166[tr_i], p166[va_i], p166[te_i]

    # leaking relations are built from ALL P166 pairs, so val/test are readable
    inv = np.stack([awards, np.full(N_PEOPLE, INV), people], 1)  # reversed
    keep = rng.random(N_PEOPLE) < 0.9  # 90% of P166 pairs copied
    near = np.stack([people, np.full(N_PEOPLE, NEAR), awards], 1)[keep]
    noise = np.stack([people[:25], np.full(25, NEAR), 5000 + people[:25]], 1)  # non-P166 pairs
    near = np.concatenate([near, noise])  # ~0.9 overlap in both directions
    nom = np.stack([people, np.full(N_PEOPLE, P1411), awards], 1)[rng.random(N_PEOPLE) < 0.5]
    other = np.stack(
        [rng.integers(0, N_PEOPLE, 300), np.full(300, OTHER), 2000 + rng.integers(0, 50, 300)], 1
    )
    train = np.concatenate([train_p166, inv, near, nom, other])
    return train, val, test


def _all_p166(train, val, test):
    return np.concatenate([train, val, test])


def test_inverse_and_duplicate_relations_found_automatically():
    train, val, test = _toy()
    found = find_leaking_relations(train, _all_p166(train, val, test), P166)
    assert INV in found  # reversed overlap ~100%
    assert NEAR in found  # ~90% same-direction overlap
    assert OTHER not in found  # unrelated relation is not listed
    table = relation_overlap_table(train, _all_p166(train, val, test), P166)
    assert table.set_index("relation").loc[INV, "rev_cover"] > 0.8


def test_threshold_controls_what_is_listed():
    train, val, test = _toy()
    strict = find_leaking_relations(train, _all_p166(train, val, test), P166, threshold=0.95)
    assert INV in strict and NEAR not in strict


def test_raw_split_leaks_and_check_fails():
    train, val, test = _toy()
    held = np.concatenate([val, test])
    assert len(find_leaks(train, held, P166, {INV, NEAR, P1411})) > 0
    with pytest.raises(AssertionError):
        assert_no_leakage(train, held, P166, {INV, NEAR, P1411})


def test_cleaned_train_has_no_readable_val_test_triple():
    train, val, test = _toy()
    cleaned, report = apply_leakage_rules(train, val, test, P166, nominated_rel=P1411)
    held = np.concatenate([val, test])
    assert set(report.leaking_relations) >= {INV, NEAR}
    assert report.n_leaks_before > 0 and report.n_leaks_after == 0
    assert_no_leakage(cleaned, held, P166, set(report.leaking_relations) | {P1411})


def test_p1411_removed_exactly_for_val_test_pairs():
    train, val, test = _toy()
    cleaned, _ = apply_leakage_rules(train, val, test, P166, nominated_rel=P1411)
    held = {(int(h), int(t)) for h, _, t in np.concatenate([val, test])}
    nom_after = {(int(h), int(t)) for h, r, t in cleaned if r == P1411}
    nom_before = {(int(h), int(t)) for h, r, t in train if r == P1411}
    assert not (nom_after & held)  # none left for val/test pairs
    assert nom_after == nom_before - held  # nothing else touched


def test_unrelated_triples_and_eval_sets_untouched():
    train, val, test = _toy()
    cleaned, _ = apply_leakage_rules(train, val, test, P166, nominated_rel=P1411)
    assert (cleaned[:, 1] == OTHER).sum() == (train[:, 1] == OTHER).sum()
    assert (cleaned[:, 1] == P166).sum() == (train[:, 1] == P166).sum()


def test_leak_detected_in_reverse_direction_too():
    train = np.array([[1000, INV, 5], [7, P166, 1001]])
    val = np.array([[5, P166, 1000]])  # readable via (1000, INV, 5)
    assert len(find_leaks(train, val, P166, {INV})) == 1


def test_clean_data_passes():
    train = np.array([[1, P166, 1000], [2, OTHER, 3000]])
    val = np.array([[4, P166, 1001]])
    assert_no_leakage(train, val, P166, {P1411})


def test_low_overlap_relation_that_still_leaks_is_scrubbed():
    """Regression test for the real P1346 case: overlap far below 0.8, still leaks."""
    WINNER = 7
    # a big relation with only ONE pair mirroring a test fact
    noise = np.stack([np.arange(500, 700), np.full(200, WINNER), np.arange(3000, 3200)], 1)
    leak = np.array([[1000, WINNER, 5]])  # reversed copy of test fact (5, P166, 1000)
    train = np.concatenate([noise, leak, np.array([[9, P166, 1002]])])
    val = np.zeros((0, 3), dtype=np.int64)
    test = np.array([[5, P166, 1000]])

    cleaned, report = apply_leakage_rules(train, val, test, P166, nominated_rel=P1411)
    assert WINNER not in report.leaking_relations  # overlap is tiny -> not "flagged"
    assert report.n_leaks_before == 1  # but the all-relation check sees the leak
    assert report.n_leaks_after == 0  # and it is scrubbed
    assert report.removed_by_relation == {WINNER: 1}
    assert len(cleaned) == len(train) - 1  # only the one pair was removed