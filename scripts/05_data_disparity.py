"""Data disparity table for ONE sample (issue 3.2).

Run from anywhere (the script moves to the repository root itself):
    PYTHONPATH=src uv run python scripts/05_data_disparity.py
    PYTHONPATH=src uv run python scripts/05_data_disparity.py --sample <file.parquet> --n-boot 100

WHAT IT DOES, STEP BY STEP
  1. Finds the stratified sample (made by src/fairkg/data/sampling.py) and loads the full people
     table, so every sampled person gets gender, region, occupation, degree and award count.
  2. Adds the number of facts per person (n_facts) from the covariates table.
  3. Computes the data disparity table: award rate, occupation rates, degree (mean, median, 90th
     percentile) and facts per person for every gender, region and gender x region group, plus
     the gaps between groups and the KS statistic of the degree distributions. Every number has a
     95% bootstrap confidence interval (people are re-drawn, weights are kept).
  4. Writes reports/tables/data_disparity.csv and the degree histogram figure.

This does not change any input file. It only reads data and writes the table and the figure.
"""

import argparse
import os
import re
from pathlib import Path

import pandas as pd
import yaml
from fairkg.constants import ROOT
from fairkg.data.sampling import load_config, load_inputs, output_path

from fairkg.data.disparity import build_frame, degree_histogram, disparity_table


def find_sample(cfg: dict) -> Path:
    """The sample file whose size is closest to `sample_size` in the sampling config."""
    pattern = output_path(cfg, "*").name  # the file name with the size replaced by *
    files = sorted(Path(cfg["output"]["dir"]).glob(pattern))
    if not files:
        raise SystemExit(f"no sample matching {pattern}; run src/fairkg/data/sampling.py first")

    def size_of(p: Path) -> int:
        return int(re.search(r"_n(\d+)", p.name).group(1))

    return min(files, key=lambda p: abs(size_of(p) - int(cfg["sample_size"])))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/data/disparity.yaml")
    parser.add_argument("--sample", help="sample parquet (default: the one in the sampling config)")
    parser.add_argument("--n-boot", type=int, help="bootstrap rounds (default: from the config)")
    args = parser.parse_args()
    os.chdir(ROOT)  # the config files use paths relative to the repository root

    with open(args.config, encoding="utf-8") as f:
        dcfg = yaml.safe_load(f)
    scfg = load_config(dcfg["sampling_config"])
    cols = scfg["columns"]
    sample_path = Path(args.sample) if args.sample else find_sample(scfg)
    print(f"sample: {sample_path.name}")

    # 1. the full people table and the sample (weights are stored in the sample)
    people = load_inputs(scfg)
    sample = pd.read_parquet(sample_path)
    n_facts = pd.read_parquet(scfg["inputs"]["covariates"], columns=[cols["id"], "n_facts"])

    # 2. one table: one row per sampled person
    df = build_frame(people, sample, n_facts, cols)
    print(f"{len(df):,} sampled people stand for {df['weight'].sum():,.0f} people")

    # 3. the table with bootstrap confidence intervals
    table = disparity_table(
        df,
        region_reference=str(dcfg["region_reference"]),
        n_boot=args.n_boot or int(dcfg["n_boot"]),
        boot_seed=int(dcfg["boot_seed"]),
        ci=float(dcfg["ci"]),
    )

    # 4. save
    out = Path(dcfg["output"]["table"])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.round(6).to_csv(out, index=False)
    degree_histogram(df, dcfg["output"]["figure"])
    print(f"wrote {out} ({len(table)} rows) and {dcfg['output']['figure']}")

    # a short look at the numbers that matter most: the female-minus-male gaps
    show = ["gap:award_rate", "gap:degree_median", "gap:degree_p90", "gap:n_facts_mean", "ks_degree"]
    head = table[(table["by"] == "gender") & table["measure"].isin(show)]
    head = head[head["group"].str.startswith("female")]
    print("\nfemale minus male (95% CI):")
    for _, r in head.iterrows():
        print(f"  {r['measure']:<20} {r['estimate']:+.4f}  [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]")


if __name__ == "__main__":
    main()