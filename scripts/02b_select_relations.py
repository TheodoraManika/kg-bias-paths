"""Select the relations the R-GCN keeps and write configs/data/relations.yaml (issue #19).

Run from the repository root, after script 01 and the people table (script 02):
    PYTHONPATH=src uv run python scripts/02b_select_relations.py
    PYTHONPATH=src uv run python scripts/02b_select_relations.py --coverage 0.995 --max-relations 150

It counts every relation on the TRAIN edges that touch a person, keeps the two task relations
(P166, P106) and then the most frequent ones until they cover --coverage of the person edges (the
sensitive relations P21 and P27 are not counted: they are dropped, never merged into "other"), and
writes the list with the counts. scripts/02c_build_graph.py --relations applies it once when the
graph is saved. The rules are explained in src/fairkg/data/relations.py.
"""

import argparse
import json

import numpy as np
import pandas as pd

from fairkg.constants import (
    MAX_KEPT_RELATIONS,
    MUST_KEEP_RELATIONS,
    PEOPLE_FILE,
    PROCESSED_DIR,
    RELATION_COVERAGE,
    RELATIONS_FILE,
    SENSITIVE_RELATIONS,
    VERSION,
)
from fairkg.data.relations import save_selection, select_relations


def main(coverage: float, max_relations: int) -> None:
    with open(PROCESSED_DIR / f"relation2id_{VERSION}.json", encoding="utf-8") as f:
        relation2id = json.load(f)
    with open(PROCESSED_DIR / f"entity2id_{VERSION}.json", encoding="utf-8") as f:
        entity2id = json.load(f)
    edges = np.load(PROCESSED_DIR / f"edges_train_{VERSION}.npy")
    people = pd.read_parquet(PROCESSED_DIR / PEOPLE_FILE, columns=["id"])["id"]
    is_person = np.zeros(len(entity2id), dtype=bool)
    is_person[[entity2id[q] for q in people if q in entity2id]] = True
    print(f"train edges: {len(edges):,}; people in the graph: {int(is_person.sum()):,}")

    selection = select_relations(
        edges,
        is_person,
        relation2id,
        sensitive=SENSITIVE_RELATIONS,
        must_keep=MUST_KEEP_RELATIONS,
        coverage=coverage,
        max_relations=max_relations,
    )
    selection = {
        "about": "Relations kept for the R-GCN graph (issue #19); every other relation becomes "
        "'other'. Counts are train edges that touch a person. Sensitive relations are dropped.",
        "split": "train",
        "target_coverage": coverage,
        "max_relations": max_relations,
        **selection,
    }
    save_selection(selection, RELATIONS_FILE)

    kept = selection["kept"]
    print(
        f"kept {len(kept)} relations (+ 'other'): covers {selection['coverage']:.2%} of "
        f"{selection['person_edges']:,} person edges (target {coverage:.0%})"
    )
    print(f"  'other' will hold {selection['other_edges']:,} person edges")
    print(f"  sensitive, dropped: {selection['sensitive']}")
    print(f"  top 10: {[(r['name'], r['count']) for r in kept[:10]]}")
    print(f"written {RELATIONS_FILE.relative_to(PROCESSED_DIR.parents[1])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--coverage", type=float, default=RELATION_COVERAGE)
    parser.add_argument("--max-relations", type=int, default=MAX_KEPT_RELATIONS)
    args = parser.parse_args()
    main(args.coverage, args.max_relations)
