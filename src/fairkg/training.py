"""Training and evaluation of the encoder-decoder link predictor (issue #41).

The code behind scripts/train.py. The pieces were built in the earlier issues: the graph (#19, the
split-aware graph), the encoder (#39), the decoders and loss (#40), the ranking metrics (#36) and
the evaluation cache (#38). This file connects them. Three rules of the project live here:

1. SUPERVISE ON P166 ONLY, with negatives from the AWARD CANDIDATES. Evaluation ranks awards only,
   so the fake triples are awards too (random entities would be too easy). The K negatives are
   shared by all positives of a batch, which keeps the subgraph small.
2. THE SUPERVISED EDGE IS HIDDEN. The graph contains the training triples as edges. When the
   model is asked to predict (person, award), the edges between that person and that award are
   removed from the sampled subgraph, otherwise it would learn to copy the answer. At test time
   that edge does not exist (the graph is built from the split's training rows).
3. THE TEST SET IS USED ONCE, at the end, with the checkpoint that was best on validation.

A run: `run(config)` writes the run folder (config, meta, metrics, checkpoints) and one row of the
experiment log, using fairkg.utils.run_logging.
"""

import copy
import dataclasses
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from fairkg.data.features import FeatureStore
from fairkg.data.graph import count_heldout_pairs
from fairkg.data.loaders import SubgraphSampler
from fairkg.eval.eval_cache import QuerySet
from fairkg.eval.ranking import rank_metrics, rank_queries
from fairkg.losses.link_prediction import link_prediction_loss
from fairkg.models.decoders import Decoder
from fairkg.models.encoders import RGCNEncoder
from fairkg.utils import run_logging
from fairkg.utils.seed import seed_everything

SMOKE_BATCHES = 3  # a smoke run: this many steps ...
SMOKE_QUERIES = 256  # ... and one evaluation on this many queries


@dataclass
class TrainingData:
    """Everything a run needs, whether it comes from Wikidata5M or from the synthetic graph.

    graph:          dict of fairkg.data.graph (edge_index, edge_type, num_nodes, ...), built from
                    the training edges only
    train_triples:  [n, 3] (head, relation, tail) of the task relation, with the relation id of the
                    graph (after the relation reduction)
    candidates:     [n_candidates] entity ids of the award candidates (the columns of a score matrix)
    val, test:      QuerySets from the evaluation cache
    task_relation:  the relation id of the task in the graph (P166)
    num_relations:  number of relations (without inverses), the size of the decoder's table
    """

    graph: dict
    train_triples: torch.Tensor
    candidates: torch.Tensor
    val: QuerySet
    test: QuerySet
    task_relation: int
    num_relations: int


# ---- small helpers -----------------------------------------------------------------------------


def take_queries(queries: QuerySet, n: int) -> QuerySet:
    """The first n queries, with their filter lists (n larger than the set returns all of it)."""
    n = min(n, len(queries))
    end = int(queries.filter_ptr[n])
    return dataclasses.replace(
        queries,
        rows=queries.rows[:n],
        heads=queries.heads[:n],
        tails=queries.tails[:n],
        target=queries.target[:n],
        person=queries.person[:n],
        filter_ptr=queries.filter_ptr[: n + 1],
        filter_idx=queries.filter_idx[:end],
    )


def sample_negative_tails(
    candidates: torch.Tensor, k: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    """k fake answers, drawn uniformly from the award candidates."""
    return candidates[torch.randint(len(candidates), (k,), generator=generator)]


def check_toggles(config: dict) -> None:
    """Loss terms and modules of Versions A and B are not implemented: refuse, never ignore."""
    for name, value in config.get("fairness", {}).items():
        if value:
            raise NotImplementedError(f"fairness.{name} is not implemented yet (Versions A/B)")
    for name, value in config.get("modules", {}).items():
        if value:
            raise NotImplementedError(f"module {name} is not implemented yet (Versions A/B)")


def check_graph_is_clean(data: TrainingData) -> None:
    """Stop if any validation or test answer can be read off the graph (a leak)."""
    held_out = np.concatenate(
        [np.stack([q.heads, q.tails], axis=1) for q in (data.val, data.test) if len(q)]
    )
    leaked = count_heldout_pairs(data.graph, held_out)
    if leaked:
        raise ValueError(
            f"{leaked} held-out val/test pairs are linked in the graph: build it with "
            "scripts/02c_build_graph.py --split"
        )


def pick_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def build_models(config: dict, data: TrainingData, store: FeatureStore, device: torch.device):
    enc = config["encoder"]
    if len(config["train"]["num_neighbors"]) != enc["num_layers"]:
        raise ValueError(
            f"train.num_neighbors needs one entry per encoder layer: "
            f"{config['train']['num_neighbors']} for {enc['num_layers']} layers"
        )
    encoder = RGCNEncoder(
        store.dim,
        enc["hidden_dim"],
        data.graph["num_edge_types"],
        enc["num_layers"],
        enc["num_bases"],
    ).to(device)
    decoder = Decoder(config["decoder"], data.num_relations, encoder.out_dim).to(device)
    return encoder, decoder


# ---- one step and one evaluation ---------------------------------------------------------------


def embed(encoder, sampler, store, seeds, device, drop_pairs=None) -> torch.Tensor:
    """Vectors of the seed nodes (each given once, in the order of `seeds`)."""
    batch = sampler.sample(seeds, drop_pairs)
    x = store[batch.n_id].to(device)
    out = encoder(x, batch.edge_index.to(device), batch.edge_type.to(device))
    return out[: len(seeds)]


def training_step(encoder, decoder, data, sampler, store, triples, config, device) -> torch.Tensor:
    """The loss of one batch of positive triples against shared negative awards."""
    heads, relations, tails = triples.unbind(1)
    negative_tails = sample_negative_tails(data.candidates, config["loss"]["num_negatives"])
    seeds = torch.unique(torch.cat([heads, tails, negative_tails]))  # sorted, each node once
    drop_pairs = torch.stack([heads, tails], dim=1)  # rule 2: hide the supervised edges
    embeddings = embed(encoder, sampler, store, seeds, device, drop_pairs)

    def local(ids: torch.Tensor) -> torch.Tensor:  # row of a node in the embeddings
        return torch.searchsorted(seeds, ids.contiguous()).to(device)

    k = len(negative_tails)
    positives = torch.stack([local(heads), relations.to(device), local(tails)], dim=1)
    negatives = torch.stack(
        [
            local(heads)[:, None].expand(-1, k),
            relations.to(device)[:, None].expand(-1, k),
            local(negative_tails)[None, :].expand(len(heads), -1),
        ],
        dim=2,
    )
    return link_prediction_loss(
        decoder,
        embeddings,
        positives,
        negatives,
        kind=config["loss"]["kind"],
        gamma=config["loss"]["gamma"],
    )


@torch.no_grad()
def evaluate(encoder, decoder, data, sampler, store, queries, device, config) -> dict:
    """MRR and Hits@k of a QuerySet, ranking the award candidates (filtered, one rank per query)."""
    encoder.eval()
    decoder.eval()
    batch_size = config["train"]["eval_batch_size"]
    cpu_state = torch.get_rng_state()
    torch.manual_seed(config["seed"] + 12345)  # the same neighbours at every evaluation
    try:
        chunks = [
            embed(encoder, sampler, store, data.candidates[i : i + batch_size], device)
            for i in range(0, len(data.candidates), batch_size)
        ]
        candidate_vectors = torch.cat(chunks)

        def score_fn(heads: np.ndarray) -> torch.Tensor:
            unique, inverse = np.unique(heads, return_inverse=True)
            vectors = embed(encoder, sampler, store, torch.from_numpy(unique), device)
            relation = torch.full((len(heads),), data.task_relation, device=device)
            head_vectors = vectors[torch.from_numpy(inverse).to(device)]
            return decoder.score_tails(head_vectors, relation, candidate_vectors)

        ranks = rank_queries(score_fn, queries, batch_size)
    finally:
        torch.set_rng_state(cpu_state)
    return rank_metrics(ranks)


# ---- the training loop -------------------------------------------------------------------------


def save_checkpoint(path: Path, encoder, decoder, optimizer, state: dict, **extra) -> None:
    torch.save(
        {
            "encoder": encoder.state_dict(),
            "decoder": decoder.state_dict(),
            "optimizer": optimizer.state_dict(),
            **{k: copy.deepcopy(v) for k, v in state.items()},
            **extra,
        },
        path,
    )


def fit(
    config: dict,
    data: TrainingData,
    store: FeatureStore,
    run_dir: Path,
    resume: bool = False,
    on_eval: Callable[[int, float], None] | None = None,
    evaluate_test: bool = True,
) -> dict:
    """Train, validate every `train.eval_every` epochs, stop early, then test once.

    Checkpoints in run_dir: last.pt every epoch (for `resume`), best.pt = best validation MRR.
    `on_eval(epoch, val_mrr)` is called after every validation (the Optuna pruner uses it).
    `evaluate_test=False` never touches the test set (hyperparameter search): test_* are None.
    Returns the metrics: test_mrr, test_hits_*, best_val_mrr, history, train_time_s, peak_gpu_mb.
    """
    check_toggles(config)
    check_graph_is_clean(data)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(config["seed"])
    tcfg = config["train"]
    device = pick_device(config.get("device", "auto"))

    encoder, decoder = build_models(config, data, store, device)
    optimizer = torch.optim.Adam(
        [*encoder.parameters(), *decoder.parameters()],
        lr=tcfg["lr"],
        weight_decay=tcfg["weight_decay"],
    )
    sampler = SubgraphSampler(data.graph, tcfg["num_neighbors"])
    state = {"epoch": 0, "best_val_mrr": float("-inf"), "best_epoch": 0, "bad_checks": 0}
    state["history"] = []

    if resume:
        last = run_dir / "last.pt"
        if not last.exists():
            raise FileNotFoundError(f"nothing to resume: {last} does not exist")
        saved = torch.load(last, weights_only=False)
        encoder.load_state_dict(saved["encoder"])
        decoder.load_state_dict(saved["decoder"])
        optimizer.load_state_dict(saved["optimizer"])
        state.update({k: saved[k] for k in state})

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    stopped_early = False

    while state["epoch"] < tcfg["epochs"]:
        epoch = state["epoch"] + 1
        encoder.train()
        decoder.train()
        epoch_start = time.perf_counter()
        order = torch.randperm(len(data.train_triples))
        losses = []
        for start in range(0, len(order), tcfg["batch_size"]):
            if tcfg["max_batches"] is not None and len(losses) >= tcfg["max_batches"]:
                break
            triples = data.train_triples[order[start : start + tcfg["batch_size"]]]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bool(tcfg["amp"])):
                loss = training_step(
                    encoder, decoder, data, sampler, store, triples, config, device
                )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        entry = {"epoch": epoch, "loss": float(np.mean(losses)), "steps": len(losses)}

        entry["val_mrr"] = None
        if epoch % tcfg["eval_every"] == 0:
            val = evaluate(encoder, decoder, data, sampler, store, data.val, device, config)
            entry["val_mrr"] = val["mrr"]
            if val["mrr"] > state["best_val_mrr"] + tcfg["min_delta"]:
                state.update(best_val_mrr=val["mrr"], best_epoch=epoch, bad_checks=0)
                save_checkpoint(
                    run_dir / "best.pt",
                    encoder,
                    decoder,
                    optimizer,
                    state | {"epoch": epoch},
                    val_mrr=val["mrr"],
                )
            else:
                state["bad_checks"] += 1
            if on_eval is not None:
                on_eval(epoch, val["mrr"])
        entry["time_s"] = time.perf_counter() - epoch_start

        state["epoch"] = epoch
        state["history"].append(entry)
        save_checkpoint(run_dir / "last.pt", encoder, decoder, optimizer, state)
        if state["bad_checks"] >= tcfg["patience"]:
            stopped_early = True
            break

    train_time = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None

    best = run_dir / "best.pt"
    if not best.exists():  # no validation ran (eval_every larger than the number of epochs)
        save_checkpoint(best, encoder, decoder, optimizer, state, val_mrr=None)
    saved = torch.load(best, weights_only=False)
    encoder.load_state_dict(saved["encoder"])
    decoder.load_state_dict(saved["decoder"])
    # rule 3: the test set, once, with the checkpoint chosen on validation
    if evaluate_test:
        test = evaluate(encoder, decoder, data, sampler, store, data.test, device, config)
    else:
        test = {"mrr": None, "hits@1": None, "hits@3": None, "hits@10": None, "n": 0}

    return {
        "test_mrr": test["mrr"],
        "test_hits_1": test["hits@1"],
        "test_hits_3": test["hits@3"],
        "test_hits_10": test["hits@10"],
        "test_queries": test["n"],
        "best_val_mrr": state["best_val_mrr"] if state["best_epoch"] else None,
        "best_epoch": saved["epoch"],
        "epochs_run": state["epoch"],
        "stopped_early": stopped_early,
        "train_time_s": train_time,
        "peak_gpu_mb": peak,
        "history": state["history"],
    }


# ---- the whole run: data, run folder, log ------------------------------------------------------


def load_training_data(config: dict) -> tuple[TrainingData, FeatureStore]:
    """The data of a run: Wikidata5M (the split-aware graph, the split's P166 triples, the eval
    cache) or, with data.source=synthetic, the synthetic graph with planted bias."""
    if config["data"].get("source", "wikidata") == "synthetic":
        from fairkg.data.synthetic import load_synthetic_training_data

        return load_synthetic_training_data(config)
    from fairkg.constants import PROCESSED_DIR, ROOT, VERSION
    from fairkg.data.features import load_features, random_features
    from fairkg.data.graph import graph_path, graph_settings, load_graph
    from fairkg.data.split_builder import load_canonical_edges, load_split, split_dir
    from fairkg.eval.eval_cache import cache_dir_for, load_eval_cache

    seed, reduced = config["data"]["split_seed"], config["data"]["relations"]
    settings = graph_settings(split_seed=seed, relations=reduced)
    if not graph_path(settings=settings).exists():
        flags = f"--split --split-seed {seed}" + (" --relations" if reduced else "")
        raise FileNotFoundError(
            f"{graph_path(settings=settings)} not found. Build it with "
            f"`PYTHONPATH=src uv run python scripts/02c_build_graph.py {flags}` "
            "(needs the split: scripts/04_sample_and_split.py)"
        )
    graph = load_graph(settings=settings)
    frozen = split_dir(ROOT / "data" / "splits", VERSION, seed)
    with open(frozen / "manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)
    if graph["settings"].get("split_train_sha256") != manifest["files"]["train.npy"]:
        raise ValueError("the graph was built from a different split than data/splits")

    with open(PROCESSED_DIR / f"relation2id_{VERSION}.json", encoding="utf-8") as f:
        p166 = json.load(f)["P166"]
    relation_map = graph["settings"].get("relation_map")
    task_relation = relation_map[p166] if relation_map is not None else p166

    canonical = load_canonical_edges(PROCESSED_DIR, VERSION)
    triples = canonical[load_split(frozen)["train"]]
    triples = triples[triples[:, 1] == p166].astype(np.int64)
    triples[:, 1] = task_relation  # the graph's relation id, not Wikidata5M's

    cache = load_eval_cache(cache_dir_for(ROOT / "data" / "cache", frozen), split_dir=frozen)
    data = TrainingData(
        graph=graph,
        train_triples=torch.from_numpy(triples),
        candidates=torch.from_numpy(cache.candidates["P166"].astype(np.int64)),
        val=cache.queries["val_dev5k"],
        test=cache.queries["test"],
        task_relation=task_relation,
        num_relations=graph["num_relations"],
    )
    fcfg = config["features"]
    if fcfg["source"] in ("file", "graphvite"):  # graphvite: the converted file, dev-only
        store = load_features(fcfg["path"])
    elif fcfg["source"] == "random":
        store = random_features(graph["num_nodes"], fcfg["dim"], fcfg["seed"])
    else:
        raise ValueError(f"unknown features.source {fcfg['source']!r}")
    return data, store


def run(
    config: dict,
    smoke: bool = False,
    resume: str | Path | None = None,
    load_data: Callable[[dict], tuple[TrainingData, FeatureStore]] | None = None,
) -> dict:
    """Train one configured run: load the data, write the run folder and the log row.

    smoke: a few batches and one evaluation on a few queries (logged under the name <name>_smoke).
    resume: the run folder of a crashed run; it continues from its last checkpoint.
    A crash is logged as a failure and then raised again.
    """
    config = copy.deepcopy(config)
    if config["features"]["source"] == "graphvite":  # trained on val/test: development only
        config["run"]["dev_only"] = True
    if smoke:
        config["name"] += "_smoke"
        config["train"].update(epochs=1, max_batches=SMOKE_BATCHES)
        config["eval"].update(val_queries=SMOKE_QUERIES, test_queries=SMOKE_QUERIES)
    data, store = (load_data or load_training_data)(config)
    for name, limit in (
        ("val", config["eval"]["val_queries"]),
        ("test", config["eval"]["test_queries"]),
    ):
        if limit is not None:
            setattr(data, name, take_queries(getattr(data, name), limit))

    if resume is not None:
        run_dir = Path(resume)
        with open(run_dir / run_logging.META_FILE, encoding="utf-8") as f:
            meta = json.load(f)
    else:
        meta = run_logging.start_run(config["name"], config["seed"], config)
        run_dir = run_logging.ROOT / meta["run_dir"]
    try:
        metrics = fit(config, data, store, run_dir, resume=resume is not None)
    except Exception:
        run_logging.finish_run(meta, {}, "failure")
        raise
    metrics["run_dir"] = meta["run_dir"]  # relative to the repository root
    run_logging.finish_run(meta, metrics, "success")
    return metrics
