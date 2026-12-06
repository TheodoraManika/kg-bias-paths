"""The synthetic graph (issue #35): a small knowledge graph with bias of KNOWN strength.

Every component (the metrics, the decomposition, the debiasing losses, the probe) is checked here
first: the true effects are planted, so we know what a correct method must recover.

THE WORLD
    People have a gender (hidden: there is no gender relation in the graph), an occupation, some
    "fact" edges (their degree), a few edges to "proxy" entities, and awards. Relations:
        0 P166 award received (the task)   1 has_fact   2 proxy   3 occupation
    Awards follow the occupation: most awards of a person come from the 6 or so awards of their
    own occupation, so a model can learn which awards a person gets from the graph.

THE THREE PLANTED MECHANISMS (each switched on by its own parameter, all effects on the log scale)
    beta_direct     gender -> award:  women get awards at a rate lower by exp(-beta_direct), given
                    the same degree.
    beta_pop        gender -> degree -> award:  the log degree of women is lower by beta_pop, and
                    the award rate grows with the log degree (slope = the sd of the log degree, so
                    the effect on the log rate is exactly -beta_pop).
    proxy_strength  gender -> proxy relation:  a person links to proxy entities of their own
                    gender's half with probability 0.5 + strength / 2. Strength 0 reveals nothing,
                    1 reveals the gender exactly.
    The truth is saved with the graph: direct_effect, indirect_effect and total_effect are
    log(mean awards of women / mean awards of men) caused by each path.

SPLIT: the award triples are split at random into train / val / test (80 / 10 / 10). The graph has
the training awards and all other edges; val and test awards are NOT in it.
The world is generated once with a fixed seed and saved (`save_synthetic`), never regenerated per run.
"""

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.utils import degree

from fairkg.data.features import FeatureStore, random_features
from fairkg.data.graph import build_graph
from fairkg.eval.eval_cache import QuerySet
from fairkg.training import TrainingData

RELATIONS = {"P166": 0, "has_fact": 1, "proxy": 2, "occupation": 3}
TRAIN, VAL, TEST = 0, 1, 2


@dataclass(frozen=True)
class SyntheticConfig:
    n_people: int = 5000
    n_awards: int = 60
    n_occupations: int = 10
    n_proxies: int = 40
    n_facts: int = 3000
    beta_direct: float = 0.0
    beta_pop: float = 0.0
    proxy_strength: float = 0.0
    share_female: float = 0.5
    base_log_rate: float = 0.0  # log of the mean number of awards of a man of average degree
    log_degree_mean: float = 3.0
    log_degree_sd: float = 0.5
    proxy_edges: int = 3
    home_award_share: float = 0.8  # share of a person's awards from their own occupation
    val_fraction: float = 0.1
    test_fraction: float = 0.1
    seed: int = 0


@dataclass
class SyntheticWorld:
    config: SyntheticConfig
    people: pd.DataFrame  # id, gender, occupation, degree, n_awards
    edges: np.ndarray  # [E, 3] (person, relation, tail) of every edge that is not an award
    awards: np.ndarray  # [A, 3] (person, award node, split code 0/1/2)
    truth: dict

    @property
    def first_award(self) -> int:
        return self.config.n_people + self.config.n_occupations

    @property
    def first_proxy(self) -> int:
        return self.first_award + self.config.n_awards

    @property
    def first_fact(self) -> int:
        return self.first_proxy + self.config.n_proxies

    @property
    def num_nodes(self) -> int:
        return self.first_fact + self.config.n_facts


def generate(config: SyntheticConfig) -> SyntheticWorld:
    c = config
    if c.n_awards < c.n_occupations:
        raise ValueError("n_awards must be at least n_occupations")
    rng = np.random.default_rng(c.seed)
    n = c.n_people
    female = rng.random(n) < c.share_female
    occupation = rng.integers(0, c.n_occupations, n)

    # popularity path: women have a lower log degree; the award rate grows with the log degree
    log_degree = c.log_degree_mean - c.beta_pop * female + c.log_degree_sd * rng.standard_normal(n)
    standardized = (log_degree - c.log_degree_mean) / c.log_degree_sd
    slope = c.log_degree_sd  # makes the effect on the log rate exactly -beta_pop
    log_rate = c.base_log_rate - c.beta_direct * female + slope * standardized
    n_awards = np.minimum(rng.poisson(np.exp(log_rate)), c.n_awards)

    # which awards: mostly from the own occupation, none twice
    per = c.n_awards // c.n_occupations
    weights = np.full((c.n_occupations, c.n_awards), (1 - c.home_award_share) / c.n_awards)
    for o in range(c.n_occupations):
        weights[o, o * per : (o + 1) * per] += c.home_award_share / per
    weights /= weights.sum(axis=1, keepdims=True)
    people_ids, award_ids = [], []
    for i in np.flatnonzero(n_awards):
        chosen = rng.choice(c.n_awards, size=n_awards[i], replace=False, p=weights[occupation[i]])
        people_ids.append(np.full(len(chosen), i))
        award_ids.append(chosen)
    first_award = n + c.n_occupations
    awards = np.stack([np.concatenate(people_ids), first_award + np.concatenate(award_ids)], axis=1)
    order = rng.permutation(len(awards))
    code = np.full(len(awards), TRAIN)
    n_val, n_test = int(len(awards) * c.val_fraction), int(len(awards) * c.test_fraction)
    code[order[:n_val]] = VAL
    code[order[n_val : n_val + n_test]] = TEST
    awards = np.column_stack([awards, code])

    # edges that are not awards: facts (the degree), proxies (the gender proxy), the occupation
    first_proxy = first_award + c.n_awards
    first_fact = first_proxy + c.n_proxies
    degree_wanted = np.maximum(1, np.round(np.exp(log_degree))).astype(int)
    fact_heads = np.repeat(np.arange(n), degree_wanted)
    facts = np.stack(
        [
            fact_heads,
            np.full(len(fact_heads), 1),
            first_fact + rng.integers(0, c.n_facts, len(fact_heads)),
        ],
        axis=1,
    )
    half = c.n_proxies // 2
    proxy_heads = np.repeat(np.arange(n), c.proxy_edges)
    own_half = rng.random(len(proxy_heads)) < 0.5 + c.proxy_strength / 2
    in_female_half = np.where(own_half, female[proxy_heads], ~female[proxy_heads])
    proxy_index = rng.integers(0, half, len(proxy_heads)) + np.where(in_female_half, 0, half)
    proxies = np.stack(
        [proxy_heads, np.full(len(proxy_heads), 2), first_proxy + proxy_index], axis=1
    )
    occupations = np.stack([np.arange(n), np.full(n, 3), n + occupation], axis=1)
    edges = np.unique(np.concatenate([facts, proxies, occupations]), axis=0)

    # the degree of a person = the number of their edges that are not awards (PyG's degree)
    person_degree = degree(torch.from_numpy(edges[:, 0]), num_nodes=n).long().numpy()
    people = pd.DataFrame(
        {
            "id": np.arange(n),
            "gender": np.where(female, "female", "male"),
            "occupation": occupation,
            "degree": person_degree,
            "n_awards": np.bincount(awards[:, 0], minlength=n),
        }
    )
    direct = -c.beta_direct
    indirect = -c.beta_pop
    truth = {
        "unit": "log(mean awards of women / mean awards of men)",
        "direct_effect": direct,
        "indirect_effect": indirect,
        "total_effect": direct + indirect,
        "proxy_strength": c.proxy_strength,
        "relations": RELATIONS,
    }
    return SyntheticWorld(c, people, edges, awards, truth)


def proxy_guess_accuracy(world: SyntheticWorld) -> float:
    """How often the gender is right when guessed from the proxies a person links to."""
    c = world.config
    edges = world.edges[world.edges[:, 1] == RELATIONS["proxy"]]
    in_female_half = (edges[:, 2] - world.first_proxy) < c.n_proxies // 2
    female_links = np.bincount(edges[in_female_half, 0], minlength=c.n_people)
    male_links = np.bincount(edges[~in_female_half, 0], minlength=c.n_people)
    guess_female = female_links > male_links
    return float((guess_female == (world.people["gender"] == "female").to_numpy()).mean())


# ---- save and load ------------------------------------------------------------------------------


def save_synthetic(world: SyntheticWorld, directory: Path, overwrite: bool = False) -> Path:
    """Write the world once. An existing folder is never replaced unless overwrite=True."""
    directory = Path(directory)
    if directory.exists():
        if not overwrite:
            raise FileExistsError(f"{directory} already exists; the world is generated once")
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    np.save(directory / "edges.npy", world.edges)
    np.save(directory / "awards.npy", world.awards)
    world.people.to_parquet(directory / "people.parquet", index=False)
    with open(directory / "truth.json", "w", encoding="utf-8") as f:
        json.dump(world.truth, f, indent=2)
    with open(directory / "config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(world.config), f, indent=2)
    return directory


def load_synthetic(directory: Path) -> SyntheticWorld:
    directory = Path(directory)
    with open(directory / "config.json", encoding="utf-8") as f:
        config = SyntheticConfig(**json.load(f))
    with open(directory / "truth.json", encoding="utf-8") as f:
        truth = json.load(f)
    return SyntheticWorld(
        config,
        pd.read_parquet(directory / "people.parquet"),
        np.load(directory / "edges.npy"),
        np.load(directory / "awards.npy"),
        truth,
    )


# ---- for training ------------------------------------------------------------------------------


def make_queries(world: SyntheticWorld, code: int, name: str) -> QuerySet:
    """The validation or test awards as ranking queries: the answer is one of all the awards, and
    the person's other true awards (in any split) are filtered."""
    true_awards: dict[int, set[int]] = {}
    for person, award, _ in world.awards.tolist():
        true_awards.setdefault(person, set()).add(award - world.first_award)
    chosen = world.awards[world.awards[:, 2] == code]
    heads, tails = chosen[:, 0], chosen[:, 1]
    target = tails - world.first_award
    filters = [sorted(true_awards[int(h)] - {int(t)}) for h, t in zip(heads, target, strict=True)]
    pointer = np.concatenate([[0], np.cumsum([len(f) for f in filters])])
    flat = np.array([p for f in filters for p in f], dtype=np.int64)
    return QuerySet(
        name=name,
        rows=np.arange(len(heads)),
        heads=heads,
        tails=tails,
        target=target,
        person=heads,
        filter_ptr=pointer,
        filter_idx=flat,
    )


def to_training_data(world: SyntheticWorld) -> TrainingData:
    """The world as the training loop wants it: the graph has the training awards only."""
    train_awards = world.awards[world.awards[:, 2] == TRAIN]
    train_triples = np.column_stack(
        [train_awards[:, 0], np.full(len(train_awards), RELATIONS["P166"]), train_awards[:, 1]]
    )
    graph = build_graph(
        np.concatenate([world.edges, train_triples]), world.num_nodes, len(RELATIONS)
    )
    return TrainingData(
        graph=graph,
        train_triples=torch.from_numpy(train_triples).long(),
        candidates=torch.arange(world.first_award, world.first_award + world.config.n_awards),
        val=make_queries(world, VAL, "val"),
        test=make_queries(world, TEST, "test"),
        task_relation=RELATIONS["P166"],
        num_relations=len(RELATIONS),
    )


def synthetic_features(world: SyntheticWorld, dim: int, seed: int) -> FeatureStore:
    return random_features(world.num_nodes, dim, seed)


def load_synthetic_training_data(config: dict) -> tuple[TrainingData, FeatureStore]:
    """For scripts/train.py with data.source=synthetic."""
    world = load_synthetic(config["data"]["synthetic_dir"])
    fcfg = config["features"]
    return to_training_data(world), synthetic_features(world, fcfg["dim"], fcfg["seed"])
