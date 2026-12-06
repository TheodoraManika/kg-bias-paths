"""Tests for the split-aware graph (issue #41): src/fairkg/data/graph.py.

The message-passing graph must be built from the rows the frozen split allows for training, NOT
from the raw Wikidata5M train file: that file still holds the val and test awards, and with their
inverse edges the encoder could read the answers off the graph.

Fake canonical edge array (head, relation, tail); relation 0 = P166 (award), 1 = other, 2 = other:
    row 0  (0, 0, 5)  award, train          row 4  (2, 1, 7)  other, train
    row 1  (1, 0, 5)  award, VAL            row 5  (3, 0, 6)  award, TEST
    row 2  (0, 1, 8)  other, train          row 6  (4, 2, 8)  other, train
    row 3  (1, 2, 9)  other, train          row 7  (2, 0, 6)  award, train
"""

import numpy as np
import pytest
import torch

from fairkg.constants import (
    GRAPH_DECADE_SETTINGS,
    GRAPH_RELATIONS_SETTINGS,
    GRAPH_SETTINGS,
)
from fairkg.data import graph as gr

EDGES = np.array(
    [[0, 0, 5], [1, 0, 5], [0, 1, 8], [1, 2, 9], [2, 1, 7], [3, 0, 6], [4, 2, 8], [2, 0, 6]]
)
TRAIN_ROWS = np.array([0, 2, 3, 4, 6, 7])
VAL_ROW, TEST_ROW = 1, 5
NUM_NODES, NUM_RELATIONS = 10, 3


def edge_set(graph: dict) -> set[tuple[int, int, int]]:
    ei, et = graph["edge_index"], graph["edge_type"]
    return set(zip(ei[0].tolist(), ei[1].tolist(), et.tolist(), strict=True))


def test_split_edges_are_the_rows_of_the_split_in_order() -> None:
    out = gr.split_train_edges(EDGES, TRAIN_ROWS)
    assert out.tolist() == EDGES[TRAIN_ROWS].tolist()


def test_duplicate_rows_are_an_error_because_they_would_double_an_edge() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        gr.split_train_edges(EDGES, np.array([0, 2, 2]))


def test_rows_outside_the_edge_array_are_an_error() -> None:
    with pytest.raises(ValueError, match="outside"):
        gr.split_train_edges(EDGES, np.array([0, 99]))


def test_the_graph_of_the_split_has_the_training_edges_and_their_inverses_only() -> None:
    graph = gr.build_graph(gr.split_train_edges(EDGES, TRAIN_ROWS), NUM_NODES, NUM_RELATIONS)
    expected = set()
    for h, r, t in EDGES[TRAIN_ROWS].tolist():
        expected |= {(h, t, r), (t, h, r + NUM_RELATIONS)}
    assert edge_set(graph) == expected


def test_a_val_award_cannot_be_read_off_the_split_graph_in_either_direction() -> None:
    graph = gr.build_graph(gr.split_train_edges(EDGES, TRAIN_ROWS), NUM_NODES, NUM_RELATIONS)
    held_out = EDGES[[VAL_ROW, TEST_ROW]]
    assert gr.count_heldout_edges(graph, held_out) == 0


def test_the_raw_train_graph_does_contain_the_held_out_awards() -> None:
    # what the old graph did: all rows go in, val and test included
    graph = gr.build_graph(EDGES, NUM_NODES, NUM_RELATIONS)
    assert gr.count_heldout_edges(graph, EDGES[[VAL_ROW, TEST_ROW]]) == 2


def test_the_counter_sees_the_inverse_edge_too() -> None:
    # a graph that holds ONLY the inverse of the held-out award (1, 0, 5): 5 -> 1 with type 0 + R
    only_inverse = {
        "edge_index": torch.tensor([[5], [1]]),
        "edge_type": torch.tensor([0 + NUM_RELATIONS]),
        "num_nodes": NUM_NODES,
        "num_relations": NUM_RELATIONS,
        "num_edge_types": 2 * NUM_RELATIONS,
        "settings": {},
    }
    assert gr.count_heldout_edges(only_inverse, np.array([[1, 0, 5]])) == 1
    assert gr.count_heldout_edges(only_inverse, np.array([[1, 1, 5]])) == 0  # other relation


def test_the_counter_applies_the_relation_map_of_a_reduced_graph() -> None:
    # relations were renamed: old 0 -> new 1, old 1 -> new 0, old 2 -> dropped (-1)
    relation_map = np.array([1, 0, -1])
    from fairkg.data.relations import apply_relation_map

    mapped = apply_relation_map(EDGES, relation_map)
    graph = gr.build_graph(mapped, NUM_NODES, 2)
    graph["settings"]["relation_map"] = relation_map.tolist()
    assert gr.count_heldout_edges(graph, EDGES[[VAL_ROW, TEST_ROW]]) == 2  # all rows were in
    held_out_dropped = np.array([[1, 2, 9]])  # relation 2 was dropped from the graph
    assert gr.count_heldout_edges(graph, held_out_dropped) == 0


def test_graph_settings_names_match_the_existing_constants() -> None:
    assert gr.graph_settings() == GRAPH_SETTINGS
    assert gr.graph_settings(decade=True) == GRAPH_DECADE_SETTINGS
    assert gr.graph_settings(relations=True) == GRAPH_RELATIONS_SETTINGS


def test_the_split_graph_gets_its_own_file_name_with_the_split_seed() -> None:
    assert gr.graph_settings(split_seed=42) == "split42_nosens_inv"
    assert gr.graph_settings(split_seed=42, relations=True) == "split42_nosens_inv_rel"
    assert gr.graph_settings(split_seed=42, decade=True) == "split42_nosens_inv_decade"
    # a graph of another split must never overwrite this one
    assert gr.graph_settings(split_seed=7) != gr.graph_settings(split_seed=42)


def test_every_allowed_combination_writes_a_different_file() -> None:
    names = {
        gr.graph_settings(split_seed=seed, decade=d, relations=r)
        for seed in (None, 42, 7)
        for d in (False, True)
        for r in (False, True)
        if not (d and r)
    }
    assert len(names) == 9  # 3 sources x 3 variants (plain, decade, relations)


def test_a_seed_of_zero_still_counts_as_a_split() -> None:
    assert gr.graph_settings(split_seed=0) == "split0_nosens_inv"


def test_pairs_are_found_in_either_direction_and_under_any_relation() -> None:
    graph = gr.build_graph(np.array([[0, 0, 1], [2, 1, 3]]), NUM_NODES, NUM_RELATIONS)
    # (1, 0) is stored as 1 -> 0 (the inverse of the first edge); (3, 2) as the inverse of the second
    pairs = np.array([[0, 1], [1, 0], [3, 2], [4, 5]])
    assert gr.count_heldout_pairs(graph, pairs) == 3
    assert gr.count_heldout_pairs(graph, np.zeros((0, 2), dtype=int)) == 0
