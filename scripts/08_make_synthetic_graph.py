"""Generate the synthetic graph with planted bias and save it once (issue #35).

Run from the repository root:
    PYTHONPATH=src uv run python scripts/08_make_synthetic_graph.py                  # no bias
    ... --name biased --beta-direct 0.5 --beta-pop 0.4 --proxy-strength 0.8
    ... --name big --n-people 50000 --seed 3

Each mechanism is switched on by its own parameter (all effects on the log scale):
    --beta-direct      gender -> award: women's award rate is lower by exp(-beta)
    --beta-pop         gender -> degree -> award: women have a lower log degree by beta
    --proxy-strength   0..1: how well the proxy relation reveals the gender
The world is written to data/synthetic/<name>/ (edges, awards, people table, truth.json) and an
existing folder is never replaced (use another --name, or --force). The script prints the planted
effects next to the effects measured in the data. Train on it with
    uv run scripts/train.py --config configs/baselines/rgcn.yaml --set data.source=synthetic \
        --set data.synthetic_dir=data/synthetic/<name>
"""

import argparse
import time

import numpy as np

from fairkg.constants import SYNTHETIC_DIR
from fairkg.data.synthetic import (
    SyntheticConfig,
    generate,
    proxy_guess_accuracy,
    save_synthetic,
    to_training_data,
)


def main() -> None:
    defaults = SyntheticConfig()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--name", default="default", help="folder name in data/synthetic/")
    parser.add_argument("--n-people", type=int, default=defaults.n_people)
    parser.add_argument("--beta-direct", type=float, default=defaults.beta_direct)
    parser.add_argument("--beta-pop", type=float, default=defaults.beta_pop)
    parser.add_argument("--proxy-strength", type=float, default=defaults.proxy_strength)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--force", action="store_true", help="replace an existing folder")
    args = parser.parse_args()

    start = time.perf_counter()
    config = SyntheticConfig(
        n_people=args.n_people,
        beta_direct=args.beta_direct,
        beta_pop=args.beta_pop,
        proxy_strength=args.proxy_strength,
        seed=args.seed,
    )
    world = generate(config)
    path = save_synthetic(world, SYNTHETIC_DIR / args.name, overwrite=args.force)
    data = to_training_data(world)  # also checks that the split can be built
    seconds = time.perf_counter() - start

    people = world.people
    means = people.groupby("gender")[["n_awards", "degree"]].mean()
    measured = lambda col: float(np.log(means.loc["female", col] / means.loc["male", col]))
    print(
        f"saved {path} in {seconds:.1f} s: {len(people):,} people, {len(world.edges):,} edges, "
        f"{len(world.awards):,} awards (train {len(data.train_triples):,}, "
        f"val {len(data.val):,}, test {len(data.test):,})"
    )
    print(
        "planted    (log ratio women / men):",
        world.truth["direct_effect"],
        "direct,",
        world.truth["indirect_effect"],
        "through the degree,",
        world.truth["total_effect"],
        "total",
    )
    print(
        f"measured   total gap in awards {measured('n_awards'):+.3f}; gap in degree "
        f"{measured('degree'):+.3f}"
    )
    print(
        f"proxy: gender guessed from the proxy links with accuracy {proxy_guess_accuracy(world):.3f}"
    )


if __name__ == "__main__":
    main()
