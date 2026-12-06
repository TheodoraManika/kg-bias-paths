"""Frozen input features of the nodes (issue #41).

The R-GCN reads a feature vector per node. They are frozen: the table is large (4.6M nodes x 128),
so it stays in CPU memory, or in a memory-mapped file, and only the rows a batch needs are copied
to the GPU. Real runs use the TransE vectors of scripts/06_train_transe_inputs.py; "random"
features are for tests and smoke runs (every node gets a different random vector).
"""

from pathlib import Path

import numpy as np
import torch


class FeatureStore:
    """A [num_nodes, dim] array. `store[node_ids]` copies only those rows, as float32."""

    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    @property
    def num_nodes(self) -> int:
        return self.array.shape[0]

    @property
    def dim(self) -> int:
        return self.array.shape[1]

    def __getitem__(self, node_ids: torch.Tensor) -> torch.Tensor:
        rows = self.array[np.asarray(node_ids.cpu())]
        return torch.from_numpy(np.asarray(rows, dtype=np.float32))


def random_features(num_nodes: int, dim: int, seed: int) -> FeatureStore:
    """Fixed random vectors (stored as float16 to halve the memory)."""
    rng = np.random.default_rng(seed)
    return FeatureStore(rng.standard_normal((num_nodes, dim), dtype=np.float32).astype(np.float16))


def load_features(path: str | Path) -> FeatureStore:
    """Memory-map a saved .npy file: nothing is read until a batch asks for its rows."""
    return FeatureStore(np.load(path, mmap_mode="r"))
