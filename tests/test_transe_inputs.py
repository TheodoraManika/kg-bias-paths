"""Tests for the TransE input vectors (issue #31): src/fairkg/models/transe_inputs.py.

TransE is PyG's torch_geometric.nn.kge.TransE. The R-GCN uses its vectors as frozen input
features, so what matters is: no sensitive triple was used, the vectors are saved in the format
the loader reads (float16, memory-mapped, with a sha256), and their sanity MRR is logged.
"""

import hashlib
import json

import numpy as np
import pytest
import torch
from torch_geometric.nn.kge import TransE

from fairkg.data.features import load_features
from fairkg.eval.eval_cache import QuerySet
from fairkg.models import transe_inputs as ti
from fairkg.utils.config import load_config

SENSITIVE = {5, 6}  # relation ids that must never be in the training triples


def matching_triples(pairs: int = 15) -> torch.Tensor:
    """Relation 0 maps head i to its own tail pairs + i: a one-to-one pattern that TransE can
    represent (the vectors are unit length, so a ring i -> i + 1 could not be: a translation cannot
    move every point of a circle to the next one)."""
    heads = torch.arange(pairs)
    return torch.stack([heads, torch.zeros(pairs, dtype=torch.long), pairs + heads], dim=1)


def small_config(**kwargs) -> dict:
    return {
        "dim": 8, "p_norm": 2.0, "margin": 1.0, "lr": 0.05, "batch_size": 10, "epochs": 150,
        "seed": 0, **kwargs,
    }  # fmt: skip


def test_a_sensitive_triple_in_the_training_set_is_refused() -> None:
    triples = torch.tensor([[0, 1, 2], [3, 5, 4]])
    with pytest.raises(ValueError, match="sensitive"):
        ti.assert_no_sensitive(triples, SENSITIVE)
    ti.assert_no_sensitive(torch.tensor([[0, 1, 2], [3, 4, 4]]), SENSITIVE)  # fine


def test_training_lowers_the_loss_and_learns_the_matching() -> None:
    triples = matching_triples()
    model, history = ti.train_transe(triples, 30, 1, small_config(), torch.device("cpu"))
    assert history[-1] < history[0] / 2
    queries = matching_queries()
    metrics = ti.sanity_metrics(model, queries, torch.arange(30), 0, torch.device("cpu"))
    assert metrics["mrr"] > 0.5  # chance is about 0.13 for 30 candidates


def matching_queries(pairs: int = 15) -> QuerySet:
    n = pairs
    heads = np.arange(n)
    tails = pairs + heads
    return QuerySet(
        name="val", rows=heads, heads=heads, tails=tails, target=tails, person=heads,
        filter_ptr=np.zeros(n + 1, dtype=np.int64), filter_idx=np.array([], dtype=np.int64),
    )  # fmt: skip


def test_the_scores_for_all_candidates_equal_pygs_transe_forward() -> None:
    torch.manual_seed(0)
    model = TransE(12, 3, 8, margin=1.0, p_norm=2.0)
    heads = torch.tensor([1, 4])
    scores = ti.transe_scores(model, heads, relation=2, candidates=torch.arange(12))
    for column in range(12):
        expected = model(heads, torch.full((2,), 2), torch.full((2,), column))
        assert torch.allclose(scores[:, column], expected, atol=1e-5)


def test_exported_vectors_are_float16_unit_length_rows() -> None:
    model, _ = ti.train_transe(
        matching_triples(), 30, 1, small_config(epochs=2), torch.device("cpu")
    )
    vectors = ti.export_embeddings(model)
    assert vectors.dtype == np.float16 and vectors.shape == (30, 8)
    assert np.allclose(np.linalg.norm(vectors.astype(np.float32), axis=1), 1.0, atol=1e-2)


def test_saved_file_has_a_sha256_and_a_manifest_and_is_memory_mapped(tmp_path) -> None:
    vectors = np.random.default_rng(0).standard_normal((50, 8)).astype(np.float16)
    path = ti.save_embeddings(vectors, tmp_path / "transe.npy", {"split": "p166_v1_seed1"})
    manifest = json.loads(path.with_suffix(".json").read_text())
    assert manifest["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert manifest["dtype"] == "float16" and manifest["shape"] == [50, 8]
    assert manifest["split"] == "p166_v1_seed1"

    store = load_features(path)
    assert isinstance(store.array, np.memmap)  # nothing is read until a batch asks for its rows
    rows = store[torch.tensor([3, 49, 3])]
    assert rows.dtype == torch.float32
    assert np.array_equal(rows.numpy(), vectors[[3, 49, 3]].astype(np.float32))


def test_a_saved_file_is_never_replaced_by_accident(tmp_path) -> None:
    vectors = np.zeros((4, 2), dtype=np.float16)
    ti.save_embeddings(vectors, tmp_path / "a.npy", {})
    with pytest.raises(FileExistsError):
        ti.save_embeddings(vectors, tmp_path / "a.npy", {})


def test_the_config_of_the_script_has_the_settings_the_issue_asks_for() -> None:
    config = load_config("configs/baselines/transe_inputs.yaml")
    assert config["transe"]["dim"] == 128
    assert config["data"]["split_seed"] == 42
