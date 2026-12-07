"""TransE vectors used as the frozen input features of the R-GCN (issue #31).

The model is PyG's `torch_geometric.nn.kge.TransE` (embedding tables, margin loss, random
corruption of heads and tails, triplet loader). This file adds what the project needs around it:
the check that no sensitive triple is in the training set, the export of the vectors in the
format the feature loader reads, and a sanity MRR.

WHY THE TRAINING TRIPLES ARE THE SPLIT'S TRAINING ROWS: vectors trained on all of Wikidata5M would
contain the validation and test awards, and the R-GCN would read them through its inputs. The
split's training rows have no val/test award and no sensitive edge (P21, P27).

EXPORT: PyG's TransE normalises the vectors every time it uses them, so the exported vectors are
normalised the same way (unit length with p_norm = 2), stored as float16 (about 1.2 GB for 4.6M
nodes x 128), with a sha256 in a manifest next to the file. `fairkg.data.features.load_features`
memory-maps the file and copies only the rows each batch needs.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn.kge import TransE

from fairkg.eval.ranking import rank_metrics, rank_queries


def assert_no_sensitive(triples: torch.Tensor, sensitive_relation_ids: set[int]) -> None:
    """Refuse to train if any triple has a sensitive relation (P21 gender, P27 citizenship)."""
    found = torch.isin(triples[:, 1], torch.tensor(sorted(sensitive_relation_ids)))
    if found.any():
        raise ValueError(f"{int(found.sum())} sensitive triples are in the training set")


def train_transe(
    triples: torch.Tensor,
    num_nodes: int,
    num_relations: int,
    config: dict,
    device: torch.device,
    max_steps: int | None = None,
) -> tuple[TransE, list[float]]:
    """Train TransE on (head, relation, tail) rows; returns the model and the mean loss per epoch.

    max_steps limits the steps per epoch (a smoke run).
    """
    torch.manual_seed(config["seed"])
    model = TransE(
        num_nodes,
        num_relations,
        config["dim"],
        margin=config["margin"],
        p_norm=config["p_norm"],
        sparse=True,  # only the rows of a batch get a gradient
    ).to(device)
    loader = model.loader(
        head_index=triples[:, 0],
        rel_type=triples[:, 1],
        tail_index=triples[:, 2],
        batch_size=config["batch_size"],
        shuffle=True,
    )
    optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=config["lr"])
    history = []
    for _ in range(config["epochs"]):
        losses = []
        for head, relation, tail in loader:
            if max_steps is not None and len(losses) >= max_steps:
                break
            loss = model.loss(head.to(device), relation.to(device), tail.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
    return model, history


@torch.no_grad()
def transe_scores(
    model: TransE, heads: torch.Tensor, relation: int, candidates: torch.Tensor
) -> torch.Tensor:
    """Score of every candidate as tail: the negative TransE distance, [len(heads), n_candidates]."""
    device = model.node_emb.weight.device
    normalize = lambda x: F.normalize(x, p=model.p_norm, dim=-1)
    head = normalize(model.node_emb(heads.to(device)))
    rel = model.rel_emb(torch.tensor(relation, device=device))
    tails = normalize(model.node_emb(candidates.to(device)))
    return -torch.cdist(head + rel, tails, p=model.p_norm)


@torch.no_grad()
def sanity_metrics(
    model, queries, candidates, relation: int, device, batch_size: int = 256
) -> dict:
    """MRR / Hits@k of the TransE vectors on award queries (filtered, award candidates only)."""
    model.eval()
    ranks = rank_queries(
        lambda heads: transe_scores(model, torch.from_numpy(heads), relation, candidates),
        queries,
        batch_size,
    )
    return rank_metrics(ranks)


@torch.no_grad()
def export_embeddings(model: TransE, chunk: int = 500_000) -> np.ndarray:
    """The normalised node vectors as a float16 array [num_nodes, dim] (in chunks, to save memory)."""
    weight = model.node_emb.weight
    out = np.empty(weight.shape, dtype=np.float16)
    for start in range(0, weight.shape[0], chunk):
        rows = F.normalize(weight[start : start + chunk], p=model.p_norm, dim=-1)
        out[start : start + chunk] = rows.cpu().numpy().astype(np.float16)
    return out


def save_embeddings(vectors: np.ndarray, path: Path, manifest: dict) -> Path:
    """Write `path` (.npy) and `path.json` with its sha256. An existing file is never replaced."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists; delete it on purpose to rebuild")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    info = {
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "dtype": str(vectors.dtype),
        "shape": list(vectors.shape),
        **manifest,
    }
    with open(path.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, default=str)
    return path
