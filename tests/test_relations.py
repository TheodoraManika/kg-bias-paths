"""Tests for the relation selection (issue #19): src/fairkg/data/relations.py.

Every test uses a tiny made-up graph with known counts. Nodes 0, 1, 2 are people.
Person-incident edges per relation (an edge touches a person if its head or tail is a person):
    P27 (sensitive) 50   P21 (sensitive) 3
    P31 10   P50 6   P106 2   P166 1   P9 1
plus 20 edges of P9 between two non-people (nodes 7 and 8), which must NOT be counted.
Without the sensitive relations there are 10 + 6 + 2 + 1 + 1 = 20 person-incident edges.
"""

import numpy as np
import pytest

from fairkg.data import relations as rel
from fairkg.data.graph import build_graph

RELATION2ID = {"P21": 0, "P27": 1, "P166": 2, "P106": 3, "P50": 4, "P31": 5, "P9": 6}
SENSITIVE = ("P21", "P27")
NUM_NODES = 10


def make_edges(person_counts: dict[str, int], other_p9: int = 20) -> np.ndarray:
    rows = []
    for name, count in person_counts.items():
        for i in range(count):
            rows.append((i % 3, RELATION2ID[name], 3 + i % 4))  # head is a person (0, 1 or 2)
    rows += [(7, RELATION2ID["P9"], 8)] * other_p9
    return np.array(rows, dtype=np.int64)


COUNTS = {"P27": 50, "P21": 3, "P31": 10, "P50": 6, "P106": 2, "P166": 1, "P9": 1}
EDGES = make_edges(COUNTS)
IS_PERSON = np.isin(np.arange(NUM_NODES), [0, 1, 2])


def select(**kwargs) -> dict:
    args = {"sensitive": SENSITIVE, "must_keep": ("P166", "P106"), "coverage": 0.8}
    return rel.select_relations(EDGES, IS_PERSON, RELATION2ID, **{**args, **kwargs})


def kept_names(selection: dict) -> list[str]:
    return [r["name"] for r in selection["kept"]]


def test_required_relations_come_first_then_the_most_frequent_until_covered() -> None:
    sel = select()
    # P166 and P106 are required (3 of 20 edges = 15%); P31 -> 13/20 = 65%; P50 -> 19/20 = 95% >= 80%
    assert kept_names(sel) == ["P166", "P106", "P31", "P50"]
    assert sel["coverage"] == pytest.approx(19 / 20)
    assert [r["count"] for r in sel["kept"]] == [1, 2, 10, 6]


def test_edges_between_non_people_are_not_counted() -> None:
    # 20 P9 edges between non-people would make P9 the most frequent relation if they were counted
    assert "P9" not in kept_names(select())


def test_sensitive_relations_are_never_kept_even_when_most_frequent() -> None:
    sel = select(coverage=1.0)
    assert "P27" not in kept_names(sel) and "P21" not in kept_names(sel)
    assert {r["name"]: r["count"] for r in sel["sensitive"]} == {"P21": 3, "P27": 50}


def test_the_maximum_number_of_relations_stops_the_selection() -> None:
    sel = select(max_relations=3, coverage=1.0)
    assert kept_names(sel) == ["P166", "P106", "P31"]
    assert sel["coverage"] == pytest.approx(13 / 20)  # reported, even though below the target


def test_equal_counts_are_broken_by_relation_id() -> None:
    edges = make_edges({"P31": 4, "P50": 4})  # P50 has id 4, P31 has id 5
    sel = rel.select_relations(
        edges, IS_PERSON, RELATION2ID, sensitive=SENSITIVE, must_keep=(), coverage=0.4
    )
    assert kept_names(sel) == ["P50"]


def test_an_unknown_required_relation_is_an_error() -> None:
    with pytest.raises(ValueError, match="P999"):
        select(must_keep=("P999",))


def test_relation_map_numbers_the_kept_ones_then_other_and_drops_sensitive() -> None:
    sel = select()
    rmap = rel.build_relation_map(sel, RELATION2ID)
    # kept order: P166 -> 0, P106 -> 1, P31 -> 2, P50 -> 3; "other" = 4; sensitive -> -1
    expected = {"P166": 0, "P106": 1, "P31": 2, "P50": 3, "P9": 4, "P21": -1, "P27": -1}
    assert {name: int(rmap[i]) for name, i in RELATION2ID.items()} == expected
    assert rel.relation_names(sel) == ["P166", "P106", "P31", "P50", "other"]


def test_apply_relation_map_renumbers_relations_and_removes_sensitive_edges() -> None:
    rmap = rel.build_relation_map(select(), RELATION2ID)
    edges = np.array([[0, 1, 3], [0, 5, 4], [1, 6, 5], [2, 0, 3], [0, 2, 9]])  # P27 P31 P9 P21 P166
    out = rel.apply_relation_map(edges, rmap)
    assert out.tolist() == [[0, 2, 4], [1, 4, 5], [0, 0, 9]]  # heads and tails unchanged


def test_sensitive_edges_cannot_come_back_as_other() -> None:
    rmap = rel.build_relation_map(select(), RELATION2ID)
    out = rel.apply_relation_map(EDGES, rmap)
    other_id = rel.relation_names(select()).index("other")
    # "other" holds only the P9 edges: 1 touching a person + 20 between non-people
    assert int((out[:, 1] == other_id).sum()) == 21
    assert len(out) == len(EDGES) - 53  # 50 P27 + 3 P21 edges removed


def test_the_yaml_file_round_trips(tmp_path) -> None:
    sel = select()
    path = tmp_path / "relations.yaml"
    rel.save_selection(sel, path)
    loaded = rel.load_selection(path)
    assert kept_names(loaded) == kept_names(sel)
    assert np.array_equal(
        rel.build_relation_map(loaded, RELATION2ID), rel.build_relation_map(sel, RELATION2ID)
    )
    assert [r["name"] for r in loaded["sensitive"]] == ["P21", "P27"]  # flagged in the file


def test_the_reduced_graph_has_two_edge_types_per_kept_relation_plus_other() -> None:
    sel = select()
    mapped = rel.apply_relation_map(EDGES, rel.build_relation_map(sel, RELATION2ID))
    num_relations = len(rel.relation_names(sel))  # 4 kept + other = 5
    graph = build_graph(mapped, num_nodes=NUM_NODES, num_relations=num_relations)
    assert graph["num_edge_types"] == 2 * 5
    assert int(graph["edge_type"].max()) < graph["num_edge_types"]
