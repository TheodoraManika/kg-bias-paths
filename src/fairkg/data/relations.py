"""Select the relations to keep and map the rest to "other" (issue #19).

WHY: Wikidata5M has 822 relations, 1,644 edge types with inverse edges. An R-GCN loops over the
edge types, so with that many it runs out of GPU memory (or is ~80x slower with tiny batches).
On the edges that touch a person, 100 relations already cover 99%, so the rest are merged into one
relation called "other".

THE RULES
  * Frequencies are counted on PERSON edges: edges whose head or tail is a person.
  * The sensitive relations (P21 gender, P27 citizenship) are never kept and never merged into
    "other": their edges are DROPPED. This has to happen before the merge, otherwise they would
    come back as "other" edges.
  * The relations in `must_keep` (the two tasks, P166 and P106) are always kept. Then the most
    frequent are added until they cover `coverage` of the (non-sensitive) person edges or
    `max_relations` is reached. Equal counts: the lower relation id first (repeatable).

THE NEW RELATION IDS: the kept relations are 0 .. K-1 in the order of the file, "other" is K,
sensitive relations map to -1 (dropped). The map is applied ONCE, when the graph is saved
(scripts/02c_build_graph.py --relations), never inside the training loop. Split and leakage rules
work on the ORIGINAL relation ids, so they must run before this map.
"""

from pathlib import Path

import numpy as np
import yaml

from fairkg.constants import MAX_KEPT_RELATIONS, RELATION_COVERAGE, SENSITIVE_RELATIONS


def select_relations(
    edges: np.ndarray,
    is_person: np.ndarray,
    relation2id: dict[str, int],
    sensitive: tuple[str, ...] = SENSITIVE_RELATIONS,
    must_keep: tuple[str, ...] = (),
    coverage: float = RELATION_COVERAGE,
    max_relations: int = MAX_KEPT_RELATIONS,
) -> dict:
    """Choose the relations to keep. `edges` are (head, relation, tail) id rows, `is_person` is a
    boolean per node. Returns a dict that can be saved with `save_selection`:
    kept / sensitive (lists of {name, count}), coverage reached, person_edges (without the
    sensitive ones) and other_edges (those that will be merged into "other").
    """
    for name in (*must_keep, *sensitive):
        if name not in relation2id:
            raise ValueError(f"unknown relation {name!r}")
    if set(must_keep) & set(sensitive):
        raise ValueError(
            f"a sensitive relation cannot be required: {set(must_keep) & set(sensitive)}"
        )

    edges = np.asarray(edges)
    touches_person = is_person[edges[:, 0]] | is_person[edges[:, 2]]
    counts = np.bincount(edges[touches_person, 1], minlength=len(relation2id))
    id2name = {i: n for n, i in relation2id.items()}
    sensitive_ids = {relation2id[n] for n in sensitive}
    required = [relation2id[n] for n in dict.fromkeys(must_keep)]  # no duplicates, keeps order

    total = int(counts.sum() - sum(counts[i] for i in sensitive_ids))
    candidates = sorted(
        (i for i in range(len(counts)) if counts[i] > 0 and i not in sensitive_ids | set(required)),
        key=lambda i: (-int(counts[i]), i),
    )
    kept = list(required)
    covered = int(sum(counts[i] for i in kept))
    for i in candidates:
        if len(kept) >= max_relations or covered >= coverage * total:
            break
        kept.append(i)
        covered += int(counts[i])

    return {
        "coverage": covered / total if total else 1.0,
        "person_edges": total,
        "other_edges": total - covered,
        "kept": [{"name": id2name[i], "count": int(counts[i])} for i in kept],
        "sensitive": [{"name": n, "count": int(counts[relation2id[n]])} for n in sensitive],
    }


def relation_names(selection: dict) -> list[str]:
    """Names of the new relations in id order: the kept ones, then "other"."""
    return [r["name"] for r in selection["kept"]] + ["other"]


def build_relation_map(selection: dict, relation2id: dict[str, int]) -> np.ndarray:
    """New id for every old relation id: kept -> 0..K-1, sensitive -> -1 (drop), rest -> K."""
    new_ids = np.full(len(relation2id), len(selection["kept"]), dtype=np.int64)
    for new, relation in enumerate(selection["kept"]):
        new_ids[relation2id[relation["name"]]] = new
    for relation in selection["sensitive"]:
        new_ids[relation2id[relation["name"]]] = -1
    return new_ids


def apply_relation_map(edges: np.ndarray, relation_map: np.ndarray) -> np.ndarray:
    """Rename the relations of (head, relation, tail) rows and remove the dropped edges."""
    edges = np.asarray(edges, dtype=np.int64)
    new_relation = relation_map[edges[:, 1]]
    keep = new_relation >= 0
    out = edges[keep].copy()
    out[:, 1] = new_relation[keep]
    return out


def save_selection(selection: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(selection, f, sort_keys=False)


def load_selection(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
