"""Loader for GraphVite's pretrained Wikidata5M TransE vectors, for DEVELOPMENT ONLY (issue #34).

GraphVite publishes a TransE model of Wikidata5M (transe_wikidata5m.pkl, 512-d). It is useful to
try the R-GCN quickly before our own TransE inputs (issue #31) exist. It must never be used for a
final result: it was trained on ALL of Wikidata5M, so the validation and test awards are in the
vectors, and the sensitive relations (P21, P27) were in its training data. A run with
`features.source: graphvite` is therefore marked `run.dev_only` and `fairkg.eval.report` refuses to
write report tables for it.

The pickle holds `model.graph.entity2id` (QID -> row) and `model.solver.entity_embeddings`
(float32 [n, 512]), as in the GraphVite documentation (this layout is taken from there; the file
itself was not available when this was written). It is read WITHOUT GraphVite installed: the
GraphVite classes are replaced by empty stand-ins, and every other class that is not an array or a
basic type is refused, because unpickling an unknown file can run code.
`convert` maps the rows to our entity ids and saves a float16 .npy that
`fairkg.data.features.load_features` reads.
"""

import pickle
from pathlib import Path

import numpy as np

from fairkg.models.transe_inputs import save_embeddings

REASON = (
    "GraphVite trained on all of Wikidata5M: the validation and test triples and the sensitive "
    "relations are in the vectors. Development only; never for a final report table."
)

_BASIC = {
    ("builtins", name)
    for name in ("object", "dict", "list", "tuple", "set", "frozenset", "int", "float", "str",
                 "bytes", "bool", "complex", "slice")
}  # fmt: skip
_ALLOWED = _BASIC | {
    ("collections", "OrderedDict"),
    ("copyreg", "_reconstructor"),
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"),  # how numpy 2 pickles an array
    ("numpy._core.numeric", "_frombuffer"),
}


class _GraphViteStandIn:
    """Takes the place of a GraphVite class: it only keeps the attributes that were pickled."""

    def __setstate__(self, state) -> None:
        self.__dict__.update(state if isinstance(state, dict) else {"state": state})


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module.split(".")[0] == "graphvite":
            return _GraphViteStandIn
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from the pickle")


def load_graphvite(path: Path) -> tuple[dict[str, int], np.ndarray]:
    """(entity2id, embeddings) of GraphVite's pickle: QID -> row, and float32 [n, dim]."""
    with open(path, "rb") as f:
        model = _SafeUnpickler(f).load()
    try:
        return dict(model.graph.entity2id), np.asarray(model.solver.entity_embeddings)
    except AttributeError as error:
        raise ValueError(
            f"{path} does not have model.graph.entity2id / model.solver.entity_embeddings"
        ) from error


def map_to_our_ids(
    graphvite_ids: dict[str, int],
    vectors: np.ndarray,
    our_ids: dict[str, int],
    chunk: int = 500_000,
) -> tuple[np.ndarray, dict]:
    """float16 [len(our_ids), dim]: row i is the vector of our entity i. Entities GraphVite does
    not have get zeros (counted in the stats)."""
    n = len(our_ids)
    if max(our_ids.values()) != n - 1:
        raise ValueError("our entity ids must be 0 .. n-1")
    source = np.full(n, -1, dtype=np.int64)
    for qid, ours in our_ids.items():
        row = graphvite_ids.get(qid)
        if row is not None:
            source[ours] = row
    mapped = np.zeros((n, vectors.shape[1]), dtype=np.float16)
    for start in range(0, n, chunk):
        rows = source[start : start + chunk]
        found = rows >= 0
        mapped[start : start + chunk][found] = vectors[rows[found]].astype(np.float16)
    found_total = int((source >= 0).sum())
    return mapped, {"entities": n, "found": found_total, "missing": n - found_total}


def convert(pickle_path: Path, our_ids: dict[str, int], out_path: Path) -> Path:
    """Read GraphVite's pickle, map it to our entity ids and save it with a dev-only manifest."""
    graphvite_ids, vectors = load_graphvite(pickle_path)
    mapped, stats = map_to_our_ids(graphvite_ids, vectors, our_ids)
    return save_embeddings(
        mapped,
        out_path,
        {"dev_only": True, "reason": REASON, "source": Path(pickle_path).name, **stats},
    )
