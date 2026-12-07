"""Tests for the dev-only GraphVite embedding loader (issue #34).

GraphVite's pretrained Wikidata5M TransE model is a pickle: model.graph.entity2id (QID -> row) and
model.solver.entity_embeddings (float32 [n, 512]). It was trained on ALL of Wikidata5M, validation
and test triples and sensitive relations included, so runs that use it are development-only: they
must never produce final report tables.
The tests build a fake pickle of the same shape (GraphVite itself is not installed).
"""

import json
import pickle
import sys
import types

import numpy as np
import pytest
import torch

from fairkg import training
from fairkg.data import graphvite as gv
from fairkg.data.features import load_features
from fairkg.eval import report
from fairkg.utils.config import apply_overrides


def write_fake_pickle(path, entity2id: dict[str, int], embeddings: np.ndarray) -> None:
    """Pickle objects whose classes live in a module called graphvite.application, then make that
    module disappear, as if GraphVite were not installed."""
    package, module = types.ModuleType("graphvite"), types.ModuleType("graphvite.application")
    classes = {}
    for name in ("Graph", "Solver", "KnowledgeGraphApplication"):
        classes[name] = type(name, (), {"__module__": "graphvite.application"})
        setattr(module, name, classes[name])
    model = classes["KnowledgeGraphApplication"]()
    model.graph, model.solver = classes["Graph"](), classes["Solver"]()
    model.graph.entity2id = entity2id
    model.solver.entity_embeddings = embeddings
    sys.modules["graphvite"], sys.modules["graphvite.application"] = package, module
    try:
        with open(path, "wb") as f:
            pickle.dump(model, f)
    finally:
        del sys.modules["graphvite"], sys.modules["graphvite.application"]


GV_IDS = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3}
GV_VECTORS = np.arange(4 * 6, dtype=np.float32).reshape(4, 6)
OUR_IDS = {"Q3": 0, "Q1": 1, "Q9": 2, "Q2": 3}  # another order, and Q9 is not in GraphVite


def test_the_pickle_loads_without_graphvite_installed(tmp_path) -> None:
    write_fake_pickle(tmp_path / "m.pkl", GV_IDS, GV_VECTORS)
    assert "graphvite" not in sys.modules
    entity2id, vectors = gv.load_graphvite(tmp_path / "m.pkl")
    assert entity2id == GV_IDS and np.array_equal(vectors, GV_VECTORS)


def test_a_pickle_that_would_run_code_is_refused(tmp_path) -> None:
    class Evil:
        def __reduce__(self):
            import os

            return (os.system, ("echo nope",))

    path = tmp_path / "evil.pkl"
    path.write_bytes(pickle.dumps(Evil()))
    with pytest.raises(pickle.UnpicklingError, match="refusing"):
        gv.load_graphvite(path)


def test_vectors_are_mapped_to_our_entity_ids_and_missing_ones_are_zero() -> None:
    mapped, stats = gv.map_to_our_ids(GV_IDS, GV_VECTORS, OUR_IDS)
    assert mapped.dtype == np.float16 and mapped.shape == (4, 6)
    assert np.array_equal(mapped[0], GV_VECTORS[2])  # our 0 = Q3 = GraphVite row 2
    assert np.array_equal(mapped[1], GV_VECTORS[0])  # Q1
    assert np.array_equal(mapped[3], GV_VECTORS[1])  # Q2
    assert not mapped[2].any()  # Q9 is not in GraphVite
    assert stats == {"entities": 4, "found": 3, "missing": 1}


def test_mapping_in_chunks_gives_the_same_result() -> None:
    a, _ = gv.map_to_our_ids(GV_IDS, GV_VECTORS, OUR_IDS)
    b, _ = gv.map_to_our_ids(GV_IDS, GV_VECTORS, OUR_IDS, chunk=1)
    assert np.array_equal(a, b)


def test_the_converted_file_is_readable_by_the_feature_loader_and_marked_dev_only(tmp_path) -> None:
    write_fake_pickle(tmp_path / "m.pkl", GV_IDS, GV_VECTORS)
    path = gv.convert(tmp_path / "m.pkl", OUR_IDS, tmp_path / "out" / "gv.npy")
    manifest = json.loads(path.with_suffix(".json").read_text())
    assert manifest["dev_only"] is True and "validation and test" in manifest["reason"]
    assert manifest["found"] == 3 and manifest["missing"] == 1 and len(manifest["sha256"]) == 64
    store = load_features(path)
    assert store.dim == 6 and isinstance(store.array, np.memmap)
    assert store[torch.tensor([1])].numpy().tolist() == [GV_VECTORS[0].tolist()]


# ---- a run with these vectors is dev-only ------------------------------------------------------


@pytest.fixture
def run_folder(tmp_path, monkeypatch):
    from fairkg.utils import run_logging

    monkeypatch.setattr(run_logging, "ROOT", tmp_path)
    monkeypatch.setattr(run_logging, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(run_logging, "LOG_FILE", tmp_path / "runs" / "logs" / "log.csv")
    return tmp_path


def test_features_from_graphvite_make_the_run_dev_only(
    toy_data, toy_store, toy_config, run_folder
) -> None:
    config = apply_overrides(toy_config, ["features.source=graphvite", "train.epochs=1", "name=gv"])
    training.run(config, load_data=lambda cfg: (toy_data, toy_store))
    (run_dir,) = (run_folder / "runs").glob("*_gv_0")
    assert report.run_is_dev_only(run_dir)
    with pytest.raises(report.DevOnlyRunError, match="dev"):
        report.write_headline_table(run_dir, run_folder / "tables")
    assert not (run_folder / "tables").exists()  # nothing was written


def test_a_normal_run_gets_a_headline_table(toy_data, toy_store, toy_config, run_folder) -> None:
    config = apply_overrides(toy_config, ["train.epochs=1", "name=normal"])
    training.run(config, load_data=lambda cfg: (toy_data, toy_store))
    (run_dir,) = (run_folder / "runs").glob("*_normal_0")
    assert not report.run_is_dev_only(run_dir)
    table = report.write_headline_table(run_dir, run_folder / "tables")
    header, row = table.read_text().splitlines()
    assert header.split(",")[:3] == ["run", "name", "seed"] and "test_mrr" in header
    assert row.startswith(run_dir.name)
