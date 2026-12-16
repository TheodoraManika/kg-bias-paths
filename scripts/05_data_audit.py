"""Group sizes and the "which groups can be compared?" decision (issue #29.

Run from anywhere (the script moves to the repository root itself):
    PYTHONPATH=src uv run python scripts/05_data_audit.py
    PYTHONPATH=src uv run python scripts/05_data_audit.py --split-dir data/splits/p166_v1_seed7

WHAT IT DOES
  1. Reads the frozen split's manifest (data/splits/p166_v1_seed42/manifest.json). It lists, for
     every gender x region group, how many P166 triples are in train / val / test, and which
     sample the split was built from.
  2. Reads the people table (script 02), the covariates (script 03) and that sample.
  3. Counts people per P21 value, per region and per gender x region group, for the FULL graph and
     for the SAMPLE (each sampled person counts as many people as its sampling weight).
  4. Adds one row per exact P21 value (non-binary, trans woman, ...) from the table script 02 wrote.
  5. Applies the rule "at least 200 test triples" and writes, for every group, whether it is
     compared directly or reported descriptively only, with the reason.

It does not change any input file. It only writes four small files (see the config):
    reports/tables/group_sizes.csv      people per group, full graph and sample
    reports/tables/group_decision.csv   the decision per group, with test triples and reason
    reports/tables/group_decision.md    the same decision as text for your report
    reports/tables/group_audit_run.json counts, rule and inputs (what docs/definitions.md 3.3 asks)
"""

import argparse
import json
import os
from pathlib import Path

import pandas as pd
import yaml
from fairkg.constants import ROOT
from fairkg.data.sampling import load_config

from fairkg.data.audit import run_audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/data/audit.yaml")
    parser.add_argument("--split-dir", help="frozen split folder (default: from the config)")
    parser.add_argument("--sample", help="sample parquet (default: the one in the split manifest)")
    args = parser.parse_args()
    os.chdir(ROOT)  # the config files use paths relative to the repository root

    with open(args.config, encoding="utf-8") as f:
        acfg = yaml.safe_load(f)
    scfg = load_config(acfg["sampling_config"])
    cols = scfg["columns"]

    # 1. the frozen split 
    split_dir = Path(args.split_dir or acfg["split_dir"])
    manifest_path = split_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(
            f"no manifest at {manifest_path}; run scripts/04_sample_and_split.py first"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["split_name"] = split_dir.name
    print(f"split: {split_dir.name}  (minimum {manifest['min_test_per_group']} test triples)")

    # 2. the people, the covariates and the sample the split was built from 
    sample_path = Path(args.sample or acfg.get("sample") or "")
    if not sample_path.name:
        sample_path = Path(scfg["output"]["dir"]) / manifest["inputs"]["sample"]["file"]
    if not sample_path.exists():
        raise SystemExit(f"missing sample {sample_path}")
    print(f"sample: {sample_path.name}")
    people = pd.read_parquet(
        scfg["inputs"]["people"],
        columns=[cols["id"], cols["gender"], cols["region_list"], "attrs_missing"],
    )
    cov = pd.read_parquet(scfg["inputs"]["covariates"], columns=[cols["id"], cols["n_awards"]])
    sample = pd.read_parquet(sample_path, columns=[cols["id"], "sampling_weight"])

    other_path = Path(acfg["other_gender_values"])
    other = pd.read_csv(other_path) if other_path.exists() else None
    if other is None:
        print(f"note: {other_path} not found, so there are no rows for the exact P21 values")

    # 3-5. count, then decide 
    out = run_audit(people, cov, sample, manifest, other, cols, acfg.get("gender_qid_names"))
    sizes, decision, log = out["sizes"], out["decision"], out["run_log"]

    # save
    paths = {k: Path(v) for k, v in acfg["output"].items()}
    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    sizes.round(6).to_csv(paths["group_sizes"], index=False)
    decision.round(6).to_csv(paths["group_decision"], index=False)
    paths["decision_text"].write_text(out["decision_text"], encoding="utf-8")

    snapshot = None
    rc = Path(acfg["regions_config"])
    if rc.exists():
        snapshot = yaml.safe_load(rc.read_text(encoding="utf-8")).get("source_audit", {})
        snapshot = snapshot.get("attributes_file")
    log.update(
        {"split": split_dir.name, "split_created_utc": manifest.get("created_utc"),
         "sample_file": sample_path.name, "attribute_snapshot": snapshot,
         "config": args.config}
    )  # fmt: skip
    paths["run_log"].write_text(json.dumps(log, indent=2), encoding="utf-8")

    # a short look at the result 
    print(
        f"\n{log['people_total']:,} humans: {log['people_eligible']:,} with attributes, "
        f"{log['people_without_attributes']:,} without (counted in no group)"
    )
    g = sizes[sizes["by"] == "gender"].pivot(
        index="group", columns="scope", values="people_weighted"
    )
    g = g.fillna(0)  # a group that nobody in the sample belongs to is shown as 0, not "nan"
    print("\npeople per P21 group (the sample column is weighted, so it estimates the full graph):")
    for name, r in g.iterrows():
        print(f"  {name:<14} full graph {r['full_graph']:>10,.0f}   sample {r['sample']:>12,.0f}")
    print("\ngroup decision (test triples in the frozen split):")
    for r in decision[decision["level"] == "gender_x_region"].itertuples():
        mark = "compare directly" if r.decision == "compare_directly" else "descriptive only"
        print(f"  {r.group:<22} {r.test_triples:>6,}  {mark}")
    if not out["qid_ok"]:
        print(
            "\nWARNING: the exact P21 values do not add up to the 'other_value' group; check "
            f"{other_path}"
        )
    if log["decision_disagrees_with_split_status"]:
        print(
            "\nWARNING: this decision differs from the status in the split's group_sizes.csv "
            "for some groups; see the agrees_with_split column"
        )
    print(f"\nwrote {', '.join(str(p) for p in paths.values())}")


if __name__ == "__main__":
    main()