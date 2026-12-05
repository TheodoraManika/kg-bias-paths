# Frozen splits

One folder per split, made by `scripts/04_sample_and_split.py` (`make splits`). The seed is part
of the folder name (`p166_v1_seed42/`). A frozen folder is never overwritten.

| file | what it holds |
|---|---|
| `train.npy` | row numbers of the training edges (every relation except P21/P27, minus leaking rows) |
| `val.npy`, `test.npy` | row numbers of the validation / test P166 triples |
| `val_dev5k.npy` | fixed 5,000-query development subset of `val.npy` (same file for every run) |
| `manifest.json` | seed, sizes (also per gender x region group), region merges, checks, sha256 of every file |
| `group_sizes.csv`, `smd_split_vs_pool.csv` | the group sizes and the SMD check, as tables |

**Row numbers refer to one fixed array:** `edges_train_v1.npy`, `edges_valid_v1.npy` and
`edges_test_v1.npy` stacked in that order. Load a split like this (every method does the same):

```python
from fairkg.constants import PROCESSED_DIR, ROOT, VERSION
from fairkg.data.split_builder import load_canonical_edges, load_split, load_split_triples

edges = load_canonical_edges(PROCESSED_DIR, VERSION)           # [20624575, 3] int32
split = ROOT / "data" / "splits" / "p166_v1_seed42"
test_triples = load_split_triples(split, edges, "test")        # (head, relation, tail) rows
train_rows = load_split(split)["train"]                        # row numbers into `edges`
```

This folder is not tracked by git (data is built locally); the manifest carries the checksums.
