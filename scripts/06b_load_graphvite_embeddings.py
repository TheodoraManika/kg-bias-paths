"""Map GraphVite's pretrained Wikidata5M TransE vectors to our entity ids (issue #34, DEV ONLY).

Run from the repository root, with the file downloaded from the GraphVite model zoo
(transe_wikidata5m.pkl):
    PYTHONPATH=src uv run python scripts/06b_load_graphvite_embeddings.py --pickle path/to/transe_wikidata5m.pkl

The result, data/embeddings/graphvite_wikidata5m_transe.npy (float16, with a .json manifest that
says dev_only), is used with  --set features.source=graphvite --set features.path=<that file>.
Such a run is marked run.dev_only: scripts/evaluate.py refuses to write report tables for it,
because these vectors were trained on all of Wikidata5M, validation and test triples included.
"""

import argparse
import json
from pathlib import Path

from fairkg.constants import PROCESSED_DIR, ROOT, VERSION
from fairkg.data.graphvite import convert


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pickle", required=True, help="transe_wikidata5m.pkl from GraphVite")
    parser.add_argument("--out", default="data/embeddings/graphvite_wikidata5m_transe.npy")
    args = parser.parse_args()
    with open(PROCESSED_DIR / f"entity2id_{VERSION}.json", encoding="utf-8") as f:
        our_ids = json.load(f)
    path = convert(Path(args.pickle), our_ids, ROOT / args.out)
    manifest = json.loads(path.with_suffix(".json").read_text())
    print(
        f"saved {path}: {manifest['found']:,} of {manifest['entities']:,} entities found "
        f"({manifest['missing']:,} missing, zero vectors); marked dev_only"
    )


if __name__ == "__main__":
    main()
