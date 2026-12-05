"""Run the leakage rules on the REAL cached Wikidata5M edges and print a report.

Run from the repository root:
    PYTHONPATH=src uv run python scripts/check_leakage.py

This does not change any data on disk. It only reads the cached arrays,
runs fairkg.data.splits and prints what it finds, so you can judge by eye
whether the rules behave sensibly.
"""

import json

import numpy as np

from fairkg.constants import PROCESSED_DIR, VERSION
from fairkg.data.splits import apply_leakage_rules, assert_no_leakage, find_leaks

# --- 1. load the integer edge arrays written by scripts/01_extract_wikidata5m.py ---
# Each file is an array of shape [N, 3]: columns are (head, relation, tail).
train = np.load(PROCESSED_DIR / f"edges_train_{VERSION}.npy").astype(np.int64)
val = np.load(PROCESSED_DIR / f"edges_valid_{VERSION}.npy").astype(np.int64)
test = np.load(PROCESSED_DIR / f"edges_test_{VERSION}.npy").astype(np.int64)

# --- 2. look up the integer ids of the relations we care about ---
with open(PROCESSED_DIR / f"relation2id_{VERSION}.json", encoding="utf-8") as f:
    rel2id = json.load(f)
id2rel = {v: k for k, v in rel2id.items()}  # reverse map: id -> "P166"
P166, P1411 = rel2id["P166"], rel2id["P1411"]

print(f"train {len(train):,}  val {len(val):,}  test {len(test):,} triples")
print(f"P166 id = {P166}, P1411 id = {P1411}")

# --- 3. run the rules ---
cleaned, report = apply_leakage_rules(train, val, test, P166, nominated_rel=P1411)

# --- 4. print the overlap table: the top rows are the most suspicious relations ---
table = report.overlap_table.copy()
table["name"] = table["relation"].map(id2rel)  # add readable names like "P1411"
print("\nTop 15 relations by overlap with P166 (1.00 = identical / perfect inverse):")
print(table.head(15).round(3).to_string(index=False))

# --- 5. print what the rules decided ---
print("\n" + report.summary())
print("Flagged relations:", [id2rel[r] for r in report.leaking_relations])

# --- 6. the real pass/fail check: nothing in val/test may be readable from train ---
held_out = np.concatenate([val, test])
# check EVERY relation in train, not only the flagged ones (the earlier version missed P1346)
checked = {int(r) for r in np.unique(train[:, 1])} - {P166}
print("Triples removed per relation:", {id2rel[r]: n for r, n in report.removed_by_relation.items()})
print(f"\nBEFORE cleaning: {len(find_leaks(train, held_out, P166, checked)):,} readable val/test P166 triples")
assert_no_leakage(cleaned, held_out, P166, checked)  # raises if any remain
print("AFTER cleaning:  0 readable -> PASS")
print(f"Train kept {len(cleaned):,} of {len(train):,} triples ({len(train) - len(cleaned):,} removed)")

# Save the full overlap table so the result is on record (small CSV, safe for GitHub)
out = PROCESSED_DIR.parents[1] / "docs" / "data_audit" / "leakage_relation_overlap.csv"
table.to_csv(out, index=False)
print("saved", out)