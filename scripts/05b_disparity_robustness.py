"""Experiment #27 (2.13): is the data disparity the same for every sample we could draw?

Hypothesis: the bias numbers from the sample do not depend on which sample we draw.

Run from anywhere (the script moves to the repository root itself):
    PYTHONPATH=src uv run python scripts/05b_disparity_robustness.py --n-boot 20 \
        --seeds 42 --sizes 200000        # quick smoke test first (about a minute)
    PYTHONPATH=src uv run python scripts/05b_disparity_robustness.py   # the real run

WHAT IT DOES, STEP BY STEP  (for every seed x every sample size, 3 x 2 = 6 runs)
  1. Draws the stratified sample with that seed and size (same settings as the main sample;
     only `seed` and `sample_size` change). The sample is saved like the main one, and if a file
     with that name already exists the script checks that the new draw is IDENTICAL to it.
  2. Builds the data disparity table with bootstrap 95% CIs (same code as issue 3.2).
  3. Saves the table of that run in reports/tables/robustness/.
  Then it lines up all runs and asks, for every number: do the confidence intervals of all
  runs overlap? How large is the seed-to-seed variation compared with the effect of sample size?

NOTE: the data disparity describes the PEOPLE (award rate, degree, ...), not the test queries,
so the train/val/test split (script 04) does not change it and is not repeated for these runs.
"""

import argparse
import json
import os
from pathlib import Path

import pandas as pd
import yaml
from fairkg.constants import ROOT
from fairkg.data.sampling import draw_sample, load_config, load_inputs, output_path

from fairkg.data.disparity import (
    build_frame,
    compare_runs,
    disparity_table,
    summarize_comparison,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/data/disparity.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", help="default: from the config")
    parser.add_argument("--sizes", type=int, nargs="+", help="default: from the config")
    parser.add_argument("--n-boot", type=int, help="bootstrap rounds (default: from the config)")
    args = parser.parse_args()
    os.chdir(ROOT)

    with open(args.config, encoding="utf-8") as f:
        dcfg = yaml.safe_load(f)
    scfg = load_config(dcfg["sampling_config"])
    cols = scfg["columns"]
    seeds = args.seeds or dcfg["robustness"]["seeds"]
    sizes = args.sizes or dcfg["robustness"]["sizes"]
    n_boot = args.n_boot or int(dcfg["n_boot"])
    out_dir = Path(dcfg["robustness"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # the full people table is loaded ONCE and reused for every run
    people = load_inputs(scfg)
    n_facts = pd.read_parquet(scfg["inputs"]["covariates"], columns=[cols["id"], "n_facts"])
    print(f"{len(people):,} people; runs: seeds {seeds} x sizes {sizes}; {n_boot} bootstrap rounds")

    tables, meta, files = {}, [], {}
    for size in sizes:
        for seed in seeds:
            run = f"seed{seed}_n{size}"
            print(f"\n=== {run} ===")
            # 1. draw the sample for this seed and size
            run_cfg = {**scfg, "seed": int(seed), "sample_size": int(size)}
            sample, _ = draw_sample(people, run_cfg)
            path = output_path(run_cfg, len(sample))
            if path.exists():
                old = pd.read_parquet(path, columns=[cols["id"]])
                same = old[cols["id"]].tolist() == sample[cols["id"]].tolist()
                if not same:
                    raise SystemExit(f"{path} exists but is NOT what this seed draws now")
                print(f"  sample file exists and is identical: {path.name}")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                sample.to_parquet(path, index=False)
                print(f"  saved {path.name}")
            files[run] = path.name

            # 2 + 3. the disparity table of this run
            df = build_frame(people, sample, n_facts, cols)
            table = disparity_table(
                df,
                region_reference=str(dcfg["region_reference"]),
                n_boot=n_boot,
                boot_seed=int(dcfg["boot_seed"]),
                ci=float(dcfg["ci"]),
            )
            table.round(6).to_csv(out_dir / f"data_disparity_{run}.csv", index=False)
            tables[run] = table
            meta.append({"run": run, "seed": int(seed), "size": int(size)})

    # compare all runs
    meta = pd.DataFrame(meta)
    cmp = compare_runs(tables, meta)
    cmp.round(6).to_csv(out_dir / "robustness_comparison.csv", index=False)
    summary = summarize_comparison(cmp)
    record = {
        "seeds": seeds, "sizes": sizes, "n_boot": n_boot, "boot_seed": dcfg["boot_seed"],
        "ci": dcfg["ci"], "sample_files": files, "summary": summary,
    }  # fmt: skip
    (out_dir / "robustness_summary.json").write_text(json.dumps(record, indent=2))

    # what to look at first
    print("\n================ RESULT ================")
    for name, s in summary.items():
        print(f"{name}: CIs of all runs overlap for {s['all_cis_overlap']} of {s['numbers']} numbers")
        for item in s["not_overlapping"][:15]:
            print(f"    no overlap: {item}")
    show = ["gap:award_rate", "gap:degree_median", "gap:degree_p90", "gap:n_facts_mean", "ks_degree"]
    print("\nfemale minus male, every run (estimate [95% CI]):")
    for m in show:
        for run, t in tables.items():
            r = t[(t["by"] == "gender") & (t["measure"] == m) & t["group"].str.startswith("female")]
            if len(r):
                r = r.iloc[0]
                print(f"  {m:<18} {run:<18} {r.estimate:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]")
    print(f"\nfiles written to {out_dir}/")


if __name__ == "__main__":
    main()