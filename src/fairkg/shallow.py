"""The shallow baselines TransE and RotatE (issue #46).

Both are PyG models (`torch_geometric.nn.kge`): one learned vector per entity and relation, no
message passing. They answer "how much does the R-GCN's graph neighbourhood add?". They train on
the TRAINING rows of the frozen split (no val/test award, no sensitive edge) and are evaluated with
the same queries, award candidates and filters as the R-GCN, so the numbers are comparable.

`run` is for scripts/train.py (config key `model: transe | rotate`), `tune` for scripts/tune.py.
A run leaves the same folder and log row as an R-GCN run; `best.pt` is the model state with the best
validation MRR, kept for the fairness analysis.
"""

import copy
import dataclasses
import gc
import json
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import optuna
import torch
from torch_geometric import seed_everything
from torch_geometric.nn.kge import RotatE, TransE

from fairkg.eval.eval_cache import QuerySet
from fairkg.eval.ranking import rank_metrics, rank_queries
from fairkg.models.transe_inputs import assert_no_sensitive
from fairkg.training import SMOKE_BATCHES, SMOKE_QUERIES, pick_device, take_queries
from fairkg.tuning import suggest, write_best_config
from fairkg.utils import run_logging
from fairkg.utils.config import set_value

MODELS = ("transe", "rotate")


@dataclasses.dataclass
class ShallowData:
    triples: torch.Tensor  # [N, 3] (head, relation, tail) training rows, all relations
    num_nodes: int
    num_relations: int
    candidates: torch.Tensor  # entity ids of the awards
    val: QuerySet
    test: QuerySet
    task_relation: int  # relation id of P166


def build_model(config: dict, data: ShallowData):
    emb = config["embedding"]
    common = (data.num_nodes, data.num_relations, emb["dim"])
    if config["model"] == "transe":
        return TransE(*common, margin=emb["margin"], p_norm=emb["p_norm"], sparse=True)
    if config["model"] == "rotate":
        return RotatE(*common, margin=emb["margin"], sparse=True)
    raise ValueError(f"unknown model {config['model']!r} (transe or rotate)")


@torch.no_grad()
def award_scores(model, heads, relation: int, candidates, device) -> torch.Tensor:
    """Score of every candidate award as tail of (head, relation, ?): [len(heads), n_candidates]."""
    h = heads.to(device).repeat_interleave(len(candidates))
    t = candidates.to(device).repeat(len(heads))
    return model(h, torch.full_like(h, relation), t).view(len(heads), len(candidates))


def evaluate(model, data: ShallowData, queries: QuerySet, device, batch_size: int) -> dict:
    """MRR and Hits@k (filtered, award candidates only), same ranking code as the R-GCN."""
    model.eval()
    ranks = rank_queries(
        lambda heads: award_scores(
            model, torch.from_numpy(heads), data.task_relation, data.candidates, device
        ),
        queries,
        batch_size,
    )
    return rank_metrics(ranks)


def fit(
    config: dict,
    data: ShallowData,
    run_dir: Path,
    on_eval: Callable[[int, float], bool] | None = None,
    evaluate_test: bool = True,
) -> dict:
    """Train, validate every `train.eval_every` epochs, stop early, then test once.

    best.pt = the model state with the best validation MRR; the test set is evaluated once with it
    (`evaluate_test=False` never touches it: the tuning). `on_eval(epoch, val_mrr)` returning True
    ends the run (`pruned` in the result). Returns the metrics like training.fit.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(config["seed"])
    tcfg = config["train"]
    device = pick_device(config.get("device", "auto"))
    model = build_model(config, data).to(device)
    loader = model.loader(
        head_index=data.triples[:, 0],
        rel_type=data.triples[:, 1],
        tail_index=data.triples[:, 2],
        batch_size=tcfg["batch_size"],
        shuffle=True,
    )
    optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=tcfg["lr"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    best_val, best_epoch, bad_checks, history, stopped_early = float("-inf"), 0, 0, [], False
    pruned = False
    for epoch in range(1, tcfg["epochs"] + 1):
        model.train()
        epoch_start = time.perf_counter()
        losses = []
        for head, relation, tail in loader:
            if tcfg["max_batches"] is not None and len(losses) >= tcfg["max_batches"]:
                break
            loss = model.loss(head.to(device), relation.to(device), tail.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        entry = {"epoch": epoch, "loss": float(np.mean(losses)), "steps": len(losses)}

        entry["val_mrr"] = None
        if epoch % tcfg["eval_every"] == 0:
            val = evaluate(model, data, data.val, device, tcfg["eval_batch_size"])
            entry["val_mrr"] = val["mrr"]
            if val["mrr"] > best_val + tcfg["min_delta"]:
                best_val, best_epoch, bad_checks = val["mrr"], epoch, 0
                torch.save(model.state_dict(), run_dir / "best.pt")
            else:
                bad_checks += 1
            if on_eval is not None and on_eval(epoch, val["mrr"]):
                pruned = True  # the tuning gives up on this trial; return, do not raise (see tune)
        entry["time_s"] = time.perf_counter() - epoch_start
        history.append(entry)
        if pruned:
            break
        if bad_checks >= tcfg["patience"]:
            stopped_early = True
            break

    train_time = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    if not (run_dir / "best.pt").exists():  # no validation ran (eval_every > epochs)
        torch.save(model.state_dict(), run_dir / "best.pt")
        best_epoch = len(history)
    model.load_state_dict(torch.load(run_dir / "best.pt"))
    test = (
        evaluate(model, data, data.test, device, tcfg["eval_batch_size"])
        if evaluate_test
        else {"mrr": None, "hits@1": None, "hits@3": None, "hits@10": None, "n": 0}
    )
    return {
        "test_mrr": test["mrr"],
        "test_hits_1": test["hits@1"],
        "test_hits_3": test["hits@3"],
        "test_hits_10": test["hits@10"],
        "test_queries": test["n"],
        "best_val_mrr": best_val if best_epoch else None,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "stopped_early": stopped_early,
        "pruned": pruned,
        "train_time_s": train_time,
        "peak_gpu_mb": peak,
        "history": history,
    }


def load_shallow_data(config: dict) -> ShallowData:
    """The data of a real run: the split's training rows and the evaluation cache (no raw parsing)."""
    from fairkg.constants import PROCESSED_DIR, ROOT, SENSITIVE_RELATIONS, VERSION
    from fairkg.data.split_builder import load_canonical_edges, load_split, split_dir
    from fairkg.eval.eval_cache import cache_dir_for, load_eval_cache

    with open(PROCESSED_DIR / f"relation2id_{VERSION}.json", encoding="utf-8") as f:
        relation2id = json.load(f)
    with open(PROCESSED_DIR / f"entity2id_{VERSION}.json", encoding="utf-8") as f:
        num_nodes = len(json.load(f))
    frozen = split_dir(ROOT / "data" / "splits", VERSION, config["data"]["split_seed"])
    canonical = load_canonical_edges(PROCESSED_DIR, VERSION)
    triples = torch.from_numpy(canonical[load_split(frozen)["train"]].astype(np.int64))
    assert_no_sensitive(triples, {relation2id[name] for name in SENSITIVE_RELATIONS})
    cache = load_eval_cache(cache_dir_for(ROOT / "data" / "cache", frozen), split_dir=frozen)
    return ShallowData(
        triples=triples,
        num_nodes=num_nodes,
        num_relations=len(relation2id),
        candidates=torch.from_numpy(cache.candidates["P166"].astype(np.int64)),
        val=cache.queries["val_dev5k"],
        test=cache.queries["test"],
        task_relation=relation2id["P166"],
    )


def run(
    config: dict,
    smoke: bool = False,
    load_data: Callable[[dict], ShallowData] = load_shallow_data,
) -> dict:
    """One configured run: load the data, write the run folder and the log row (like training.run)."""
    config = copy.deepcopy(config)
    if smoke:
        config["name"] += "_smoke"
        config["train"].update(epochs=1, max_batches=SMOKE_BATCHES, eval_every=1)
        config["eval"].update(val_queries=SMOKE_QUERIES, test_queries=SMOKE_QUERIES)
    data = load_data(config)
    for name in ("val", "test"):
        limit = config["eval"][f"{name}_queries"]
        if limit is not None:
            setattr(data, name, take_queries(getattr(data, name), limit))
    meta = run_logging.start_run(config["name"], config["seed"], config)
    try:
        metrics = fit(config, data, run_logging.ROOT / meta["run_dir"])
    except Exception:
        run_logging.finish_run(meta, {}, "failure")
        raise
    metrics["run_dir"] = meta["run_dir"]
    run_logging.finish_run(meta, metrics, "success")
    return metrics


def tune(
    config: dict,
    data: ShallowData,
    out_path: Path,
    n_trials: int | None = None,
    base_config_path: Path | None = None,
) -> optuna.Study:
    """The Optuna search (same budget and rules as tuning.tune): the validation MRR of each trial,
    never the test set. Writes the best settings to `out_path` (+ .json)."""
    tcfg = config["tuning"]
    budget = tcfg["n_trials"] if n_trials is None else n_trials
    data = dataclasses.replace(data, val=take_queries(data.val, tcfg["val_queries"]), test=None)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=config["seed"]),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=tcfg["pruner"]["startup_trials"],
            n_warmup_steps=tcfg["pruner"]["warmup_epochs"],
        ),
    )

    def objective(trial: optuna.Trial) -> float:
        trial_config = copy.deepcopy(config)
        for key, value in suggest(trial, tcfg["space"]).items():
            set_value(trial_config, key, value)
        trial_config["train"]["epochs"] = tcfg["epochs"]

        def on_eval(epoch: int, val_mrr: float) -> bool:
            trial.report(val_mrr, epoch)
            return trial.should_prune()

        # Pruning must not raise inside fit: the exception would keep fit's model and optimizer
        # states on the GPU while the next trial starts, which ran the later trials out of memory.
        pruned = False
        try:
            with tempfile.TemporaryDirectory() as folder:
                metrics = fit(
                    trial_config, data, Path(folder), on_eval=on_eval, evaluate_test=False
                )
            pruned = metrics["pruned"]
        except torch.OutOfMemoryError:  # a setting too big for the GPU is a bad trial, not a crash
            pruned = True
            optuna.logging.get_logger("optuna").warning(
                f"trial {trial.number} ran out of GPU memory and is pruned"
            )
        gc.collect()  # the finished trial's model and optimizer states must be gone
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if pruned:
            raise optuna.TrialPruned()
        return metrics["best_val_mrr"]

    study.optimize(objective, n_trials=budget)
    write_best_config(study, config, Path(out_path), base_config_path, budget)
    return study
