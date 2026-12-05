"""The evaluation cache: candidate sets, filter lists and group bookkeeping (issue #38).

This is the code behind scripts/09_build_eval_cache.py. The script only reads files and calls the
functions here, so everything can be tested on a small fake graph (tests/test_eval_cache.py).
evaluate.py (and every method's validation loop) only calls `load_eval_cache`.

WHY A CACHE?
------------
Every method (TransE, RotatE, R-GCN, Version A/B, the competitors) must be evaluated in EXACTLY
the same way: same candidate awards, same filtering, same groups. If each method computed these
itself, a small difference (for example one forgotten filter rule) could create a fake gap.
So we compute them ONCE, save them to disk, and every method loads the same files.

THE THREE THINGS IN THE CACHE
-----------------------------
1. Candidate sets ("which answers do we rank?")
   For a query (person, P166, ?) we do not score all 4.6M entities, only entities that can be an
   award: every entity that is the tail of at least one P166 triple anywhere in Wikidata5M
   (train + valid + test). This is "type-constrained" evaluation. The same is done for P106
   (occupation), the secondary task.
   Stored as a SORTED array of entity ids. A "candidate position" is an index into this array:
   column j of a model's score matrix belongs to entity candidates[j].

2. Filter lists ("which other answers are also correct?")
   A person can have several awards. When we ask (Marie Curie, P166, ?) with the test answer
   "Nobel Prize in Chemistry", the model should not be punished for ranking her OTHER real award
   "Nobel Prize in Physics" higher. Filtered ranking removes those other known-true answers
   before counting the rank.
   "Known true" = every (person, P166, award) triple in train + valid + test (the standard
   filtered setting; it is the set F_p in README section 5.1). The query's own answer is NOT in
   its filter list (we need it to compute the rank).
   Stored "sparse" in CSR format (compressed sparse rows), which is just two arrays:
       filter_ptr  length = number of queries + 1
       filter_idx  candidate positions, all queries one after another
   The filter list of query i is   filter_idx[filter_ptr[i] : filter_ptr[i + 1]].
   Example: 3 queries with filter lists [5, 9], [], [2]  ->  ptr = [0, 2, 2, 3], idx = [5, 9, 2].

3. Bookkeeping ("which group is each query in?")
   One row per query PERSON (not per query: a person with 3 test awards is one row), with:
       gender            male / female / other   (same rule as the split: everything else = other)
       region            the region used by the split, AFTER the split's region merges
       region_raw        the region before merging (no_region / one M49 code / multiple)
       degree_train      the person's degree in the TRAINING graph (train.npy rows), i.e. after
                         removing P21/P27, held-out P166 edges and leaking edges.
                         This is the "primary degree" of docs/definitions.md section 7.
       degree_bucket     1..10: decile of degree_train among all query persons (val + test)
       degree_noaward_decile  the decile used to STRATIFY the split (script 03, full graph)
       birth_decade, occupation   optional controls for the regression in README 5.3
   Every query stores `person` = its row in this table, so per-query groups are one lookup:
       gender_of_each_query = persons["gender"][queries.person]

FILES (one folder per split: data/cache/eval_p166_v1_seed42/)
--------------------------------------------------------------
    candidates_P166.npy, candidates_P106.npy             sorted entity ids (int32)
    persons_<column>.npy                                 one file per bookkeeping column
    <set>_rows.npy, <set>_heads.npy, <set>_tails.npy     the queries (set = test, val, val_dev5k)
    <set>_target.npy                                     candidate position of the true answer
    <set>_person.npy                                     row in the persons table
    <set>_filter_ptr.npy, <set>_filter_idx.npy           the filter lists (CSR)
    manifest.json                                        labels, sizes, checksums, settings
Everything is plain .npy (no pickles, no parquet), so loading takes well under a second.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# Bump this number whenever the file layout changes; the loader refuses an older layout,
# so nobody silently evaluates with a cache that means something different.
CACHE_FORMAT = 1

# The genders that are compared directly. Everything else is pooled as "other" (same rule as
# split_builder.prepare_persons, so the groups here are the groups of the split).
GENDER_LABELS = ["male", "female", "other"]

# Integer used for "missing" in the small integer columns (for example an unknown birth decade).
MISSING = -1


# =============================================================================================
# Small helpers
# =============================================================================================
def one_region(regions) -> str:
    """A person's list of region codes -> ONE label (same rule as the split and the sampling).

    no region -> "no_region", exactly one distinct region -> that code, several -> "multiple".
    """
    r = list(regions) if hasattr(regions, "__len__") else []
    if len(r) == 0:
        return "no_region"
    if len(set(r)) == 1:
        return str(r[0])
    return "multiple"


def decile(values: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Bucket numbers 1..n_bins from the AVERAGE rank (same rule as scripts/03).

    Using the average rank means people with the same degree always land in the same bucket,
    even if that makes the buckets slightly unequal in size.
    """
    pct = pd.Series(values).rank(method="average", pct=True).to_numpy()
    return np.ceil(pct * n_bins).clip(1, n_bins).astype(np.int8)


def sha256_of(path: Path) -> str:
    """Checksum of a file (read in 1 MB blocks so big files do not fill the memory)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# =============================================================================================
# 1. Candidate sets
# =============================================================================================
def candidate_set(edges: np.ndarray, rel_id: int) -> np.ndarray:
    """All entities that are the TAIL of at least one triple of relation `rel_id`, sorted.

    edges : the canonical edge array [N, 3] (head, relation, tail), train + valid + test.
    Sorted order matters: it lets us turn an entity id into its candidate position with
    np.searchsorted (a fast binary search) instead of a Python dictionary.
    """
    tails = edges[edges[:, 1] == rel_id, 2]
    return np.unique(tails).astype(np.int32)  # np.unique also sorts


def to_positions(candidates: np.ndarray, entity_ids: np.ndarray) -> np.ndarray:
    """Entity ids -> candidate positions. Raises if an entity is not a candidate."""
    pos = np.searchsorted(candidates, entity_ids)
    # searchsorted returns where the id WOULD go; check it is really there.
    ok = (pos < len(candidates)) & (candidates[np.minimum(pos, len(candidates) - 1)] == entity_ids)
    if not ok.all():
        bad = np.asarray(entity_ids)[~ok][:10]
        raise ValueError(f"{int((~ok).sum())} entities are not in the candidate set, e.g. {bad}")
    return pos.astype(np.int32)


# =============================================================================================
# 2. Filter lists
# =============================================================================================
def known_true_pairs(edges: np.ndarray, rel_id: int, candidates: np.ndarray):
    """Every distinct (head, answer) pair of the relation, as two arrays sorted by head.

    Returns (heads, answer_positions). Duplicate triples (the same fact twice) count once.
    """
    rel = edges[edges[:, 1] == rel_id]
    heads = rel[:, 0].astype(np.int64)
    pos = to_positions(candidates, rel[:, 2]).astype(np.int64)
    # Pack (head, position) into ONE number so np.unique can remove duplicates and sort by
    # head (and by position inside a head) in one fast step. Unpack afterwards.
    c = np.int64(len(candidates))
    key = np.unique(heads * c + pos)
    return key // c, (key % c).astype(np.int32)


def filter_lists(
    known_heads: np.ndarray,
    known_pos: np.ndarray,
    query_heads: np.ndarray,
    query_target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The "other known-true answers" of every query, in CSR format (filter_ptr, filter_idx).

    known_heads, known_pos : output of known_true_pairs (sorted by head).
    query_heads            : entity id of each query's person.
    query_target           : candidate position of each query's own (true) answer.

    Works without a Python loop over queries:
      1. binary search tells us where each query person's block of known answers starts and ends;
      2. we gather all those blocks into one flat array;
      3. we remove each query's own answer from its block.
    """
    q = len(query_heads)
    start = np.searchsorted(known_heads, query_heads, side="left")
    end = np.searchsorted(known_heads, query_heads, side="right")
    counts = end - start  # number of known answers of each query's person

    # Step 2: flat positions start[0]..end[0]-1, start[1]..end[1]-1, ...
    # (np.repeat gives each query's start once per element; adding 0,1,2,.. inside each block)
    owner = np.repeat(np.arange(q), counts)  # which query each flat element belongs to
    first_of_block = np.concatenate([[0], np.cumsum(counts)[:-1]])
    within = np.arange(counts.sum()) - np.repeat(first_of_block, counts)
    flat = known_pos[np.repeat(start, counts) + within]

    # Step 3: drop the query's own answer. It must be there exactly once (the query IS a known
    # fact); if not, the inputs do not belong together, so stop instead of guessing.
    is_own = flat == query_target[owner]
    n_own = np.bincount(owner[is_own], minlength=q)
    if not (n_own == 1).all():
        bad = np.flatnonzero(n_own != 1)[:10]
        raise ValueError(f"queries whose answer is not among the known facts: {bad}")

    new_counts = counts - 1
    ptr = np.concatenate([[0], np.cumsum(new_counts)]).astype(np.int64)
    idx = flat[~is_own].astype(np.int32)
    return ptr, idx


# =============================================================================================
# 3. Bookkeeping
# =============================================================================================
def training_degree(edges: np.ndarray, train_rows: np.ndarray, n_entities: int) -> np.ndarray:
    """Degree of every entity in the TRAINING graph: number of train rows it touches.

    Each training triple counts once for its head and once for its tail, whatever its
    direction (an incoming "spouse" edge is as much a connection as an outgoing one).
    The sensitive relations (P21, P27) and the leaking rows are already absent from train.npy.
    Done in chunks so we never copy all 20M training rows at once.
    """
    deg = np.zeros(n_entities, dtype=np.int64)
    for s in range(0, len(train_rows), 5_000_000):
        part = edges[train_rows[s : s + 5_000_000]]
        deg += np.bincount(part[:, 0], minlength=n_entities)
        deg += np.bincount(part[:, 2], minlength=n_entities)
    return deg


def person_table(
    person_eids: np.ndarray,
    people: pd.DataFrame,
    cov: pd.DataFrame,
    entity2id: dict,
    cols: dict,
    region_map: dict,
    degree_train: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """One row per query person (in the order of `person_eids`) with every group column.

    person_eids  : sorted unique entity ids of all query persons (val + test).
    people       : people table (script 02); needs the id, gender, region list, birth decade and
                   occupation columns named in `cols`.
    cov          : covariates (script 03); needs the id and degree_noaward_decile columns.
    entity2id    : "Q42" -> integer id of the edge arrays.
    cols         : column names (the `columns` block of configs/data/splits.yaml).
    region_map   : raw region -> merged region, from the split's manifest.json.
    degree_train : output of training_degree (indexed by entity id).
    """
    idc = cols["id"]
    p = people[[idc, cols["gender"], cols["region_list"], cols["birth_decade"], cols["occupation"]]]
    c = cov[[idc, cols["degree_decile"]]]
    info = p.merge(c, on=idc, how="left", validate="one_to_one")

    # Translate Q-numbers into the integer ids of the edge arrays, then keep only query persons.
    info = info.assign(eid=info[idc].map(entity2id))
    info = info[info["eid"].notna()].astype({"eid": "int64"})
    info = info.drop_duplicates("eid").set_index("eid")
    # reindex puts the rows in the order of person_eids; a person missing from the people
    # table gets an empty (NaN) row, which is counted and reported, never silently dropped.
    info = info.reindex(pd.Index(person_eids, name="eid"))
    missing = info[idc].isna()
    if missing.all() and len(info):
        raise ValueError("no query person was found in the people table: wrong input files?")

    status = info[cols["gender"]].astype("object")
    out = pd.DataFrame(index=info.index)
    out["qid"] = info[idc].fillna("").astype(str)
    out["gender"] = np.where(status.isin(["male", "female"]), status, "other")
    region_raw = info[cols["region_list"]].map(one_region, na_action="ignore").fillna("no_region")
    out["region_raw"] = region_raw.to_numpy()
    out["region"] = region_raw.map(lambda r: region_map.get(r, r)).to_numpy()
    out["degree_train"] = degree_train[person_eids]
    out["degree_bucket"] = decile(out["degree_train"].to_numpy(), n_bins)
    dn = pd.to_numeric(info[cols["degree_decile"]], errors="coerce")
    out["degree_noaward_decile"] = dn.fillna(MISSING).astype(np.int8).to_numpy()
    bd = pd.to_numeric(info[cols["birth_decade"]], errors="coerce")
    out["birth_decade"] = bd.fillna(MISSING).astype(np.int16).to_numpy()
    out["occupation"] = info[cols["occupation"]].astype("object").fillna("unknown").astype(str)
    out["in_people_table"] = (~missing).to_numpy()
    return out.reset_index()


def encode(values: pd.Series | np.ndarray, labels: list[str]) -> np.ndarray:
    """Text labels -> small integers (their position in `labels`). Saves space and time."""
    lookup = {lab: i for i, lab in enumerate(labels)}
    return np.array([lookup[v] for v in values], dtype=np.int16)


# =============================================================================================
# 4. The whole cache
# =============================================================================================
def build_eval_cache(
    edges: np.ndarray,
    rel2id: dict,
    split: dict[str, np.ndarray],
    people: pd.DataFrame,
    cov: pd.DataFrame,
    entity2id: dict,
    cols: dict,
    region_map: dict,
    task_relation: str = "P166",
    extra_candidate_relations: tuple[str, ...] = ("P106",),
    n_bins: int = 10,
) -> dict:
    """Build every array of the cache. Returns {"arrays": {name: array}, "manifest": {...}}.

    split : the frozen split, {"train": rows, "val": rows, "test": rows, "val_dev5k": rows}
            (canonical row numbers, as returned by split_builder.load_split).
    Every file of the split except "train" is a set of QUERIES.
    """
    rel = rel2id[task_relation]
    arrays: dict[str, np.ndarray] = {}

    # --- 1. candidate sets -----------------------------------------------------------------
    candidates = candidate_set(edges, rel)
    arrays[f"candidates_{task_relation}"] = candidates
    for r in extra_candidate_relations:
        if r in rel2id:  # P106 is the secondary task; skip quietly if a toy graph lacks it
            arrays[f"candidates_{r}"] = candidate_set(edges, rel2id[r])

    # --- 2. queries + filter lists -----------------------------------------------------------
    known_heads, known_pos = known_true_pairs(edges, rel, candidates)
    query_sets = sorted(k for k in split if k != "train")
    # All query persons of all sets share ONE persons table, so a person has the same
    # degree bucket in val and in test.
    person_eids = np.unique(np.concatenate([edges[split[k], 0] for k in query_sets]))

    stats = {}
    for name in query_sets:
        rows = np.asarray(split[name]).astype(np.int64)
        q = edges[rows]
        if not (q[:, 1] == rel).all():
            raise ValueError(f"{name}: every query must be a {task_relation} triple")
        target = to_positions(candidates, q[:, 2])
        ptr, idx = filter_lists(known_heads, known_pos, q[:, 0].astype(np.int64), target)
        arrays[f"{name}_rows"] = rows.astype(np.int32)
        arrays[f"{name}_heads"] = q[:, 0].astype(np.int32)
        arrays[f"{name}_tails"] = q[:, 2].astype(np.int32)
        arrays[f"{name}_target"] = target
        arrays[f"{name}_person"] = np.searchsorted(person_eids, q[:, 0]).astype(np.int32)
        arrays[f"{name}_filter_ptr"] = ptr
        arrays[f"{name}_filter_idx"] = idx
        sizes = np.diff(ptr)
        stats[name] = {
            "queries": len(rows),
            "persons": len(np.unique(q[:, 0])),
            "filtered_answers_total": len(idx),
            "filtered_answers_mean": float(sizes.mean()) if len(sizes) else 0.0,
            "filtered_answers_max": int(sizes.max()) if len(sizes) else 0,
            "queries_with_nothing_to_filter": int((sizes == 0).sum()),
        }

    # --- 3. bookkeeping ----------------------------------------------------------------------
    n_entities = int(edges[:, [0, 2]].max()) + 1
    deg = training_degree(edges, np.asarray(split["train"]), n_entities)
    persons = person_table(person_eids, people, cov, entity2id, cols, region_map, deg, n_bins)

    labels = {
        "gender": GENDER_LABELS,
        "region": sorted(persons["region"].unique().tolist()),
        "region_raw": sorted(persons["region_raw"].unique().tolist()),
        "occupation": sorted(persons["occupation"].unique().tolist()),
    }
    arrays["persons_eid"] = persons["eid"].to_numpy(np.int32)
    arrays["persons_qid"] = persons["qid"].to_numpy(dtype=str)  # fixed-width text, no pickle
    for col, col_labels in labels.items():
        arrays[f"persons_{col}"] = encode(persons[col], col_labels)
    arrays["persons_degree_train"] = persons["degree_train"].to_numpy(np.int64)
    arrays["persons_degree_bucket"] = persons["degree_bucket"].to_numpy(np.int8)
    arrays["persons_degree_noaward_decile"] = persons["degree_noaward_decile"].to_numpy(np.int8)
    arrays["persons_birth_decade"] = persons["birth_decade"].to_numpy(np.int16)
    arrays["persons_in_people_table"] = persons["in_people_table"].to_numpy(bool)

    # Queries per gender x region group in each set: the same table as the split's
    # group_sizes.csv, so you can check by eye that the cache matches the split.
    group_counts = {}
    for name in query_sets:
        pi = arrays[f"{name}_person"]
        g = persons["gender"].to_numpy()[pi]
        r = persons["region"].to_numpy()[pi]
        vc = pd.Series([f"{a}|{b}" for a, b in zip(g, r)]).value_counts().sort_index()
        group_counts[name] = {k: int(v) for k, v in vc.items()}

    # The largest degree in each bucket: lets a reader translate "bucket 3" into numbers.
    bucket_edges = (
        persons.groupby("degree_bucket")["degree_train"].agg(["min", "max", "size"]).astype(int)
    )

    manifest = {
        "cache_format": CACHE_FORMAT,
        "task_relation": task_relation,
        "relation_ids": {
            r: int(rel2id[r]) for r in (task_relation, *extra_candidate_relations) if r in rel2id
        },
        "candidates": {
            k.removeprefix("candidates_"): len(v)
            for k, v in arrays.items()
            if k.startswith("candidates_")
        },
        "query_sets": query_sets,
        "query_stats": stats,
        "persons": {
            "total": len(persons),
            "not_in_people_table": int((~persons["in_people_table"]).sum()),
        },
        "labels": labels,
        "missing_value": MISSING,
        "group_queries": group_counts,
        "degree_bucket": {
            "definition": "decile (average-rank rule of scripts/03) of degree_train over all "
            "query persons of all query sets; degree_train = rows of train.npy touching the "
            "person as head or tail",
            "n_bins": n_bins,
            "min_max_size_per_bucket": {
                int(b): {"min": int(r["min"]), "max": int(r["max"]), "persons": int(r["size"])}
                for b, r in bucket_edges.iterrows()
            },
        },
        "filter_rule": f"all distinct (head, {task_relation}, tail) triples of train + valid + "
        "test, minus the query's own answer, stored as candidate positions (CSR)",
    }
    return {"arrays": arrays, "manifest": manifest}


# =============================================================================================
# 5. Writing and loading
# =============================================================================================
def cache_dir_for(cache_root: Path, split_dir: Path) -> Path:
    """data/splits/p166_v1_seed42  ->  data/cache/eval_p166_v1_seed42 (one cache per split)."""
    return Path(cache_root) / f"eval_{Path(split_dir).name}"


def write_eval_cache(out_dir: Path, result: dict, extra_manifest: dict, overwrite=False) -> Path:
    """Write every array + manifest.json. Refuses to replace a finished cache unless asked.

    Same safety trick as split_builder.write_split: write into '<name>.tmp' first and rename at
    the very end, so a crash never leaves a half-written folder that looks finished.
    """
    out_dir = Path(out_dir)
    if (out_dir / "manifest.json").exists() and not overwrite:
        raise FileExistsError(f"{out_dir} already holds a cache; pass overwrite=True (--force)")
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    for name, arr in result["arrays"].items():
        np.save(tmp / f"{name}.npy", arr, allow_pickle=False)

    manifest = {**result["manifest"], **extra_manifest}
    manifest["files"] = {p.name: sha256_of(p) for p in sorted(tmp.iterdir())}
    with open(tmp / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)
    return out_dir


@dataclass
class QuerySet:
    """The queries of one split file (test, val or val_dev5k), ready for ranking.

    Query i is (heads[i], task relation, ?) with true answer at candidate position target[i].
    """

    name: str
    rows: np.ndarray  # canonical row numbers (same as the split file)
    heads: np.ndarray  # entity id of the person
    tails: np.ndarray  # entity id of the true answer
    target: np.ndarray  # candidate position of the true answer
    person: np.ndarray  # row in EvalCache.persons
    filter_ptr: np.ndarray  # CSR pointers, length len(self) + 1
    filter_idx: np.ndarray  # CSR values: candidate positions to remove before ranking

    def __len__(self) -> int:
        return len(self.rows)

    def filter_of(self, i: int) -> np.ndarray:
        """Candidate positions that are also true for query i (its own answer excluded)."""
        return self.filter_idx[self.filter_ptr[i] : self.filter_ptr[i + 1]]

    def batch_filter(self, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
        """Filter entries of queries start..stop-1 as two arrays (row in batch, candidate).

        Made for a score matrix of one batch, shape [stop - start, n_candidates]:
            r, c = queries.batch_filter(start, stop)
            scores[r, c] = float("-inf")       # filtered answers can never beat the target
        One vectorised assignment, no Python loop over queries.
        """
        a, b = self.filter_ptr[start], self.filter_ptr[stop]
        counts = np.diff(self.filter_ptr[start : stop + 1])
        rows = np.repeat(np.arange(stop - start), counts)
        return rows, self.filter_idx[a:b]


@dataclass
class EvalCache:
    """Everything evaluate.py needs. Built by load_eval_cache."""

    directory: Path
    manifest: dict
    candidates: dict[str, np.ndarray]  # "P166" -> sorted entity ids (also "P106")
    persons: dict[str, np.ndarray]  # column -> one value per query person
    queries: dict[str, QuerySet] = field(default_factory=dict)  # "test" -> QuerySet

    @property
    def labels(self) -> dict[str, list[str]]:
        """Text label of each integer code, e.g. labels["gender"][persons["gender"][k]]."""
        return self.manifest["labels"]

    def query_frame(self, which: str = "test") -> pd.DataFrame:
        """One row per query with its groups as readable text: handy for groupby in metrics.

        Columns: query, person, qid, head, tail, target, gender, region, region_raw,
        degree_train, degree_bucket, degree_noaward_decile, birth_decade, occupation.
        Join per-query ranks onto it by position:  df["rank"] = ranks.
        """
        qs = self.queries[which]
        p = qs.person
        df = pd.DataFrame(
            {
                "query": np.arange(len(qs)),
                "person": p,
                "qid": self.persons["qid"][p],
                "head": qs.heads,
                "tail": qs.tails,
                "target": qs.target,
            }
        )
        for col in ("gender", "region", "region_raw", "occupation"):
            df[col] = np.asarray(self.labels[col], dtype=object)[self.persons[col][p]]
        for col in ("degree_train", "degree_bucket", "degree_noaward_decile", "birth_decade"):
            df[col] = self.persons[col][p]
        return df


def load_eval_cache(cache_dir: Path, split_dir: Path | None = None) -> EvalCache:
    """Load a cache written by write_eval_cache (well under 10 s: only small .npy files).

    split_dir : if given, check that the cache was built from THIS split (the checksums of the
                split files recorded in the cache must equal those in the split's manifest).
                A cache built from an older split would silently evaluate the wrong queries.
    """
    t0 = time.perf_counter()
    cache_dir = Path(cache_dir)
    with open(cache_dir / "manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("cache_format") != CACHE_FORMAT:
        raise ValueError(
            f"{cache_dir} has cache format {manifest.get('cache_format')}, this code reads "
            f"{CACHE_FORMAT}: rebuild it with scripts/09_build_eval_cache.py --force"
        )

    if split_dir is not None:
        with open(Path(split_dir) / "manifest.json", encoding="utf-8") as f:
            split_files = json.load(f)["files"]
        recorded = manifest.get("split_files_sha256", {})
        stale = [n for n, h in recorded.items() if split_files.get(n) != h]
        if stale:
            raise ValueError(
                f"the cache {cache_dir.name} was built from a different version of {split_dir} "
                f"(changed: {stale}); rebuild it with scripts/09_build_eval_cache.py --force"
            )

    def arr(name: str) -> np.ndarray:
        return np.load(cache_dir / f"{name}.npy", allow_pickle=False)

    candidates = {r: arr(f"candidates_{r}") for r in manifest["candidates"]}
    person_cols = [p.stem.removeprefix("persons_") for p in cache_dir.glob("persons_*.npy")]
    persons = {c: arr(f"persons_{c}") for c in sorted(person_cols)}
    queries = {
        name: QuerySet(
            name=name,
            rows=arr(f"{name}_rows"),
            heads=arr(f"{name}_heads"),
            tails=arr(f"{name}_tails"),
            target=arr(f"{name}_target"),
            person=arr(f"{name}_person"),
            filter_ptr=arr(f"{name}_filter_ptr"),
            filter_idx=arr(f"{name}_filter_idx"),
        )
        for name in manifest["query_sets"]
    }
    cache = EvalCache(cache_dir, manifest, candidates, persons, queries)
    cache.manifest["load_seconds"] = round(time.perf_counter() - t0, 3)
    return cache