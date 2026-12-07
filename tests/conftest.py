"""Shared fixtures: a tiny world a model can learn in a few seconds on the CPU.

30 people (nodes 0-29), 3 occupations (nodes 30-32), 6 awards (nodes 33-38).
Relation 0 = award received (the task), relation 1 = occupation.
Person p has occupation p % 3, and the two awards of that occupation: 33 + 2*o and 34 + 2*o.
    people 0-9    first award in training, second award = VALIDATION query
    people 10-19  first award in training, second award = TEST query
    people 20-29  both awards in training
So knowing a person's occupation (an edge in the graph) is enough to predict the held-out award.
The filter list of a query is the person's other true award (the one in training).
"""

import numpy as np
import pytest
import torch

from fairkg.constants import ROOT
from fairkg.data.features import random_features
from fairkg.data.graph import build_graph
from fairkg.eval.eval_cache import QuerySet
from fairkg.training import TrainingData
from fairkg.utils.config import apply_overrides, load_config

NUM_PEOPLE, FIRST_OCC, FIRST_AWARD, NUM_NODES = 30, 30, 33, 39


def award_pair(person: int) -> tuple[int, int]:
    occupation = person % 3
    return FIRST_AWARD + 2 * occupation, FIRST_AWARD + 2 * occupation + 1


def make_queries(name: str, people: range) -> QuerySet:
    heads = np.array(list(people))
    first = np.array([award_pair(p)[0] for p in people])
    second = np.array([award_pair(p)[1] for p in people])
    n = len(heads)
    return QuerySet(
        name=name,
        rows=np.arange(n),
        heads=heads,
        tails=second,
        target=second - FIRST_AWARD,
        person=np.arange(n),
        filter_ptr=np.arange(n + 1),
        filter_idx=first - FIRST_AWARD,
    )


@pytest.fixture
def toy_data() -> TrainingData:
    edges, positives = [], []
    for p in range(NUM_PEOPLE):
        first, second = award_pair(p)
        edges.append((p, 1, FIRST_OCC + p % 3))
        edges.append((p, 0, first))
        positives.append((p, 0, first))
        if p >= 20:
            edges.append((p, 0, second))
            positives.append((p, 0, second))
    graph = build_graph(np.array(edges), NUM_NODES, num_relations=2)
    return TrainingData(
        graph=graph,
        train_triples=torch.tensor(positives),
        candidates=torch.arange(FIRST_AWARD, NUM_NODES),
        val=make_queries("val", range(10)),
        test=make_queries("test", range(10, 20)),
        task_relation=0,
        num_relations=2,
    )


@pytest.fixture
def toy_store():
    return random_features(NUM_NODES, dim=16, seed=0)


@pytest.fixture
def toy_config() -> dict:
    """The real base config, shrunk for the toy world."""
    config = load_config(ROOT / "configs" / "baselines" / "rgcn.yaml")
    return apply_overrides(
        config,
        [
            "device=cpu",
            "seed=0",
            "features.dim=16",
            "encoder.hidden_dim=32",
            "encoder.num_bases=2",
            "loss.num_negatives=4",
            "train.batch_size=16",
            "train.num_neighbors=[-1, -1]",
            "train.lr=0.01",
            "train.epochs=40",
            "train.patience=100",
        ],
    )
