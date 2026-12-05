"""Issue #26: do P166 (award received) statements have dates we could use for a temporal split?

WHY THIS SCRIPT EXISTS
----------------------
A "temporal split" means: train on older facts, test on newer ones (for example, train on
awards given up to 2005, test on awards given after 2010). It is more realistic than a random
split, because a real model must predict the *future*, not fill random holes.

To do that we need a date for every (person, P166, award) triple. There are two kinds of date:

  1. EDIT date  = when someone typed the statement into Wikidata.
     -> NOT AVAILABLE in practice. The Wikidata JSON/RDF dumps only store ONE timestamp per
        item ("modified" = time of the item's latest revision), not one per statement. A
        per-statement edit date exists only in the full revision history (tens of GB to
        terabytes), which is far outside this project's scope.

  2. AWARD date = when the award was actually given, stored as a QUALIFIER on the statement:
        P585 "point in time"  (the usual one for awards, e.g. Nobel Prize -> 1903)
        P580 "start time"     (sometimes used instead)
     -> AVAILABLE for some statements. This script measures HOW MANY, and whether the coverage
        differs between women and men (if it does, a temporal split would itself be biased).

WHAT IT DOES (step by step)
---------------------------
  Step 1. Read all (person, P166, award) triples from the three Wikidata5M files.
  Step 2. Ask QLever, in batches of people, for every P166 statement and its P585 / P580
          qualifier. The answers are cached in a TSV, so a rerun is offline and an
          interrupted run resumes.
  Step 3. Join: give every Wikidata5M award triple the earliest year we found for that
          (person, award) pair (a person can win the same award several times).
  Step 4. Report coverage: overall, and by gender (from the 2026 attributes file).
  Step 5. If coverage is good enough, build a PROTOTYPE temporal split and report the number
          of test queries per gender group.

Run from the repository root:
    uv run python scripts/check_award_dates.py                 # full run (~1-5 min on QLever)
    uv run python scripts/check_award_dates.py --limit 20000   # quick test on a few people
    uv run python scripts/check_award_dates.py --offline       # reuse the cache, no network

Outputs:
    data/raw/wikidata_attributes/award_dates_<date>.tsv   raw cache (qid, award, prop, time, precision)
    data/interim/award_dates_summary.json                 the numbers for the issue comment
    data/interim/p166_temporal_proto.tsv                  prototype split (only if Step 5 runs)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import http.client
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

# --------------------------------------------------------------------------------------------
# Settings (same endpoints and paths as scripts/00_download_wikidata_attributes.py)
# --------------------------------------------------------------------------------------------
ENDPOINT = "https://qlever.dev/api/wikidata"
# People per query. Smaller than in script 00, because each person can have many awards.
BATCH_SIZE = 20_000
USER_AGENT = "fair-kg-lp/0.1 (research project; issue #26 award dates)"
MAX_RETRIES = 5

SPLITS = [
    Path(f"data/raw/wikidata5m/wikidata5m_transductive_{s}.txt") for s in ("train", "valid", "test")
]
RAW_DIR = Path("data/raw/wikidata_attributes")
INTERIM_DIR = Path("data/interim")

MALE, FEMALE = "Q6581097", "Q6581072"

# Wikidata date precision scale: 9 = year, 10 = month, 11 = day (8 = decade, 7 = century).
# We need at least the YEAR to place an award on a time line.
MIN_PRECISION = 9

# ---- Decision rule, fixed BEFORE looking at the numbers (my suggestion; change if you like,
# ---- but only before the first full run, like the rule in 02_build_people_table.py).
MIN_COVERAGE = 0.70          # at least 70% of Wikidata5M P166 triples must have a year
MAX_GENDER_COVERAGE_GAP = 0.05   # coverage for women and men may differ by at most 5 points
MIN_TEST_QUERIES = 200       # same rule as 02_build_people_table.py
# Prototype split proportions (by award year, oldest first).
TRAIN_SHARE, VAL_SHARE = 0.80, 0.10   # test gets the rest (the newest 10%)

# The SPARQL query. For each person in VALUES:
#   - every P166 statement (?st) and its award (?award), deprecated statements excluded;
#   - OPTIONAL: its P585 or P580 qualifier, with the full date node so we also get precision.
# UNION lets one query return both qualifier kinds; ?prop says which one a row came from.
QUERY = """
PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX p: <http://www.wikidata.org/prop/>
PREFIX ps: <http://www.wikidata.org/prop/statement/>
PREFIX pqv: <http://www.wikidata.org/prop/qualifier/value/>
PREFIX wikibase: <http://wikiba.se/ontology#>
SELECT ?item ?award ?prop ?time ?precision WHERE {{
  VALUES ?item {{ {values} }}
  ?item p:P166 ?st .
  ?st ps:P166 ?award .
  ?st wikibase:rank ?rank .
  FILTER(?rank != wikibase:DeprecatedRank)
  OPTIONAL {{
    {{ ?st pqv:P585 ?node . BIND("P585" AS ?prop) }}
    UNION
    {{ ?st pqv:P580 ?node . BIND("P580" AS ?prop) }}
    ?node wikibase:timeValue ?time .
    ?node wikibase:timePrecision ?precision .
  }}
}}
"""


# --------------------------------------------------------------------------------------------
# Step 1: read the award triples from Wikidata5M
# --------------------------------------------------------------------------------------------
def load_award_triples(paths: list[Path]) -> set[tuple[str, str]]:
    """All (person, award) pairs with relation P166 in any of the three Wikidata5M files.

    We read line by line (never the whole file at once) to keep memory low.
    """
    pairs = set()
    for path in paths:
        with path.open(encoding="utf-8") as f:
            for line in f:
                head, rel, tail = line.rstrip("\n").split("\t")
                if rel == "P166":
                    pairs.add((head, tail))
    return pairs


# --------------------------------------------------------------------------------------------
# Step 2: ask QLever (with retries) and cache the answers
# --------------------------------------------------------------------------------------------
def short(uri: str) -> str:
    """'http://www.wikidata.org/entity/Q42' -> 'Q42'."""
    return uri.rsplit("/", 1)[1]


def run_sparql(qids: list[str]) -> list[dict]:
    """Send one query for `qids`; retry on rate limits and server errors."""
    values = " ".join(f"wd:{q}" for q in qids)
    body = urllib.parse.urlencode({"query": QUERY.format(values=values)}).encode()
    request = urllib.request.Request(
        ENDPOINT,
        data=body,  # POST, because the VALUES list makes the query far too long for a URL
        headers={"User-Agent": USER_AGENT, "Accept": "application/sparql-results+json"},
    )
    for attempt in range(MAX_RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return json.load(response)["results"]["bindings"]
        except urllib.error.HTTPError as exc:
            # 429 = too many requests, 5xx = server trouble: wait and try again.
            if exc.code not in (429, 500, 502, 503, 504) or attempt == MAX_RETRIES - 1:
                raise
            wait = int(exc.headers.get("Retry-After", 30 * (attempt + 1)))
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException):
            if attempt == MAX_RETRIES - 1:
                raise
            wait = 30 * (attempt + 1)
        print(f"  retrying in {wait}s")
        time.sleep(wait)
    raise AssertionError("unreachable")


def download_dates(people: list[str], cache: Path) -> None:
    """Fill the cache TSV for every person not in it yet (so interrupted runs resume).

    Cache columns: qid, award, prop, time, precision.
      - one row per (statement, qualifier); prop/time/precision are empty if undated;
      - a person with no P166 statement left on Wikidata gets one row with award "none",
        so a rerun does not ask for them again.
    """
    done = set()
    if cache.exists():
        with cache.open(encoding="utf-8") as f:
            done = {row["qid"] for row in csv.DictReader(f, delimiter="\t")}
    todo = [q for q in people if q not in done]
    print(f"award dates: {len(done):,} people cached, {len(todo):,} to fetch -> {cache}")
    if not todo:
        return

    new_file = not cache.exists()
    with cache.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        if new_file:
            writer.writerow(["qid", "award", "prop", "time", "precision"])
        for start in range(0, len(todo), BATCH_SIZE):
            batch = todo[start : start + BATCH_SIZE]
            rows = []
            for b in run_sparql(batch):
                rows.append((
                    short(b["item"]["value"]),
                    short(b["award"]["value"]),
                    b.get("prop", {}).get("value", ""),      # "" when no qualifier
                    b.get("time", {}).get("value", ""),
                    b.get("precision", {}).get("value", ""),
                ))
            returned = {r[0] for r in rows}
            rows += [(q, "none", "", "", "") for q in batch if q not in returned]
            writer.writerows(rows)
            f.flush()  # write to disk after every batch, so a crash loses at most one batch
            print(f"  {start + len(batch):,}/{len(todo):,}")


# --------------------------------------------------------------------------------------------
# Step 3: earliest usable year per (person, award)
# --------------------------------------------------------------------------------------------
YEAR_RE = re.compile(r"^([+-]?\d+)-")  # "1903-01-01T00:00:00Z" -> "1903"


def years_from_cache(cache: Path) -> tuple[dict[tuple[str, str], int], dict[str, int]]:
    """(person, award) -> earliest year with precision >= year; plus counts per qualifier."""
    years: dict[tuple[str, str], int] = {}
    used_prop = defaultdict(int)
    with cache.open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if not row["time"] or not row["precision"]:
                continue  # undated statement
            if int(row["precision"]) < MIN_PRECISION:
                continue  # only a decade or century: too vague for a time line
            m = YEAR_RE.match(row["time"])
            if not m:
                continue
            key = (row["qid"], row["award"])
            year = int(m.group(1))
            if key not in years or year < years[key]:
                years[key] = year
            used_prop[row["prop"]] += 1
    return years, dict(used_prop)


# --------------------------------------------------------------------------------------------
# Step 4: gender per person (2026 attributes file from script 00)
# --------------------------------------------------------------------------------------------
def load_gender(path: Path | None) -> dict[str, str]:
    """qid -> 'F', 'M' or 'other'. Empty dict if no attributes file is found."""
    if path is None:
        return {}
    gender: dict[str, str] = {}
    with path.open(encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # skip header
        for qid, prop, value, _precision in reader:
            if prop != "P21":
                continue
            g = {FEMALE: "F", MALE: "M"}.get(value, "other")
            # Several P21 values: keep "other" unless all are the same binary value.
            if qid in gender and gender[qid] != g:
                g = "other"
            gender[qid] = g
    return gender


def latest(pattern: str) -> Path | None:
    """Newest file matching a glob pattern (file names end in a date, so sorting works)."""
    files = sorted(glob.glob(pattern))
    return Path(files[-1]) if files else None


def share(a: int, b: int) -> float:
    return round(a / b, 4) if b else float("nan")


# --------------------------------------------------------------------------------------------
# Step 5: prototype temporal split
# --------------------------------------------------------------------------------------------
def temporal_split(dated: list[tuple[str, str, int]]) -> tuple[int, int, dict[str, str]]:
    """Cut the dated triples into train / val / test by year (oldest first).

    Returns the two cut-off years and a split label per (person, award).
    All triples of the same year go to the same side, so a cut never splits a year.
    """
    ordered = sorted(dated, key=lambda x: x[2])
    n = len(ordered)
    y1 = ordered[int(n * TRAIN_SHARE)][2]                  # last train year
    y2 = ordered[int(n * (TRAIN_SHARE + VAL_SHARE))][2]    # last val year
    if y2 <= y1:  # very peaked years can make the cuts collide; push val one year on
        y2 = y1 + 1
    labels = {}
    for h, t, y in ordered:
        labels[f"{h}\t{t}"] = "train" if y <= y1 else ("val" if y <= y2 else "test")
    return y1, y2, labels


# --------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, help="only the first N award holders (testing)")
    parser.add_argument("--date", default=dt.date.today().isoformat(), help="cache file date")
    parser.add_argument("--offline", action="store_true", help="use the cache only")
    parser.add_argument("--attributes", type=Path,
                        help="attributes TSV from script 00 (default: newest one)")
    args = parser.parse_args()

    # Step 1
    pairs = load_award_triples(SPLITS)
    people = sorted({h for h, _ in pairs}, key=lambda q: int(q[1:]))
    print(f"{len(pairs):,} P166 triples, {len(people):,} award holders in Wikidata5M")
    if args.limit:
        people = people[: args.limit]
        keep = set(people)
        pairs = {(h, t) for h, t in pairs if h in keep}

    # Step 2
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache = RAW_DIR / f"award_dates_{args.date}.tsv"
    if args.offline:
        cache = latest(str(RAW_DIR / "award_dates_*.tsv")) or cache
        if not cache.exists():
            raise SystemExit("--offline, but no award_dates_*.tsv cache found")
    else:
        download_dates(people, cache)

    # Step 3
    years, used_prop = years_from_cache(cache)
    dated = [(h, t, years[(h, t)]) for h, t in pairs if (h, t) in years]
    # Pairs whose award is no longer on the person in 2026 (removed or merged since 2019).
    cached_people = set()
    still_there = set()
    with cache.open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            cached_people.add(row["qid"])
            still_there.add((row["qid"], row["award"]))
    gone = sum(1 for p in pairs if p[0] in cached_people and p not in still_there)

    # Step 4
    attributes = args.attributes or latest(str(RAW_DIR / "attributes_*.tsv"))
    gender = load_gender(attributes)
    by_group: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # group -> [all, dated]
    for h, t in pairs:
        g = gender.get(h, "missing")
        by_group[g][0] += 1
        by_group[g][1] += (h, t) in years
    coverage_by_group = {g: {"triples": a, "dated": d, "coverage": share(d, a)}
                         for g, (a, d) in sorted(by_group.items())}

    summary = {
        "cache": str(cache),
        "attributes": str(attributes) if attributes else None,
        "wikidata5m_p166_triples": len(pairs),
        "award_holders": len(people),
        "triples_with_year": len(dated),
        "coverage": share(len(dated), len(pairs)),
        "triples_no_longer_on_wikidata": gone,
        "dated_statements_by_qualifier": used_prop,
        "coverage_by_gender": coverage_by_group,
    }
    if dated:
        ys = sorted(y for _, _, y in dated)
        summary["year_quantiles"] = {q: ys[int(q * (len(ys) - 1))]
                                     for q in (0.0, 0.1, 0.5, 0.8, 0.9, 1.0)}

    # Decision rule (fixed above, before looking at the numbers)
    cov_f = coverage_by_group.get("F", {}).get("coverage", float("nan"))
    cov_m = coverage_by_group.get("M", {}).get("coverage", float("nan"))
    gap = abs(cov_f - cov_m) if gender else float("nan")
    ok_cov = summary["coverage"] >= MIN_COVERAGE
    ok_gap = gap <= MAX_GENDER_COVERAGE_GAP  # NaN (no gender file) -> False
    summary["decision"] = {
        "coverage_ok": ok_cov, "gender_gap": round(gap, 4) if gap == gap else None,
        "gender_gap_ok": ok_gap,
    }

    # Step 5: prototype split. Built whenever there are dated triples, so you can inspect it,
    # but it is only "usable" if the decision rule above passes AND test groups are big enough.
    if dated:
        y1, y2, labels = temporal_split(dated)
        test_people = defaultdict(set)
        for key, split in labels.items():
            if split == "test":
                h = key.split("\t")[0]
                test_people[gender.get(h, "missing")].add(h)
        test_counts = {g: sum(1 for k, s in labels.items()
                              if s == "test" and gender.get(k.split("\t")[0], "missing") == g)
                       for g in test_people}
        ok_size = all(test_counts.get(g, 0) >= MIN_TEST_QUERIES for g in ("F", "M"))
        summary["prototype_split"] = {
            "train_up_to_year": y1, "val_up_to_year": y2, "test_after_year": y2,
            "test_triples_by_gender": test_counts, "test_size_ok": ok_size,
            "note": "undated triples are not in this file; see docs note on how to treat them",
        }
        summary["decision"]["usable"] = ok_cov and ok_gap and ok_size

        INTERIM_DIR.mkdir(parents=True, exist_ok=True)
        proto = INTERIM_DIR / "p166_temporal_proto.tsv"
        with proto.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            w.writerow(["head", "relation", "tail", "year", "split"])
            for h, t, y in sorted(dated, key=lambda x: (x[2], x[0], x[1])):
                w.writerow([h, "P166", t, y, labels[f"{h}\t{t}"]])
        print(f"prototype split -> {proto}")
    else:
        summary["decision"]["usable"] = False

    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    out = INTERIM_DIR / "award_dates_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"summary -> {out}")


if __name__ == "__main__":
    main()