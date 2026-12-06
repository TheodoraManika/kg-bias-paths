"""The overnight run queue (issue #43): run a list of train.py command lines, one after another.

Each line of the queue file holds the arguments of scripts/train.py (a full `uv run scripts/train.py
...` command is accepted too). For every line the queue
  1. smoke-tests it first (the same arguments plus --smoke: a few batches and one evaluation), so a
     typo or a missing file costs a minute and not the night;
  2. skips the line if the smoke test fails, and logs why;
  3. runs it for real; a crash or a timeout is logged and the queue goes on with the next line;
  4. at the end writes a morning summary: status, time and headline metrics of every line.
Output of every run goes to its own log file in the output folder. train.py ends with one line
`RESULT {json}` (test metrics and the run folder); the queue reads it.
"""

import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from fairkg.constants import ROOT


@dataclass
class QueueItem:
    number: int
    line: str
    args: list[str]


@dataclass
class Result:
    item: QueueItem
    status: str  # success | failed | skipped | timeout
    seconds: float
    metrics: dict = field(default_factory=dict)
    note: str = ""
    log_path: Path | None = None


def parse_queue(text: str) -> list[QueueItem]:
    """The lines of a queue file: blank lines and # comments are ignored; everything up to and
    including `train.py` is dropped, so `uv run python scripts/train.py --config a.yaml` works."""
    items = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = shlex.split(raw, comments=True)
        if not tokens:
            continue
        for i, token in enumerate(tokens):
            if token.endswith("train.py"):
                tokens = tokens[i + 1 :]
                break
        items.append(QueueItem(number, raw.split("#")[0].strip(), tokens))
    return items


def _slug(item: QueueItem) -> str:
    if "--config" in item.args:
        return Path(item.args[item.args.index("--config") + 1]).stem
    return "run"


def _launch(
    cmd: list[str], log_path: Path, timeout_s: float | None, env: dict
) -> tuple[int | None, float]:
    """Run one command with its output in a log file. Returns (exit code or None on timeout, seconds)."""
    start = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as log:
        try:
            done = subprocess.run(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout_s,
                env=env,
                cwd=ROOT,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None, time.perf_counter() - start
    return done.returncode, time.perf_counter() - start


def _last_line(log_path: Path) -> str:
    lines = [
        line
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip()
    ]
    return lines[-1] if lines else ""


def _read_result(log_path: Path) -> dict:
    for line in reversed(log_path.read_text(encoding="utf-8", errors="replace").splitlines()):
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT ") :])
    return {}


def run_queue(
    items: list[QueueItem],
    out_dir: Path,
    train_script: Path = ROOT / "scripts" / "train.py",
    python: str = sys.executable,
    smoke_first: bool = True,
    timeout_s: float | None = None,
    smoke_timeout_s: float = 600,
    env: dict | None = None,
) -> list[Result]:
    """Run every line; returns one Result per line, in order."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **(env or {})}
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    results = []
    for item in items:
        base = f"{item.number:02d}_{_slug(item)}"
        command = [python, str(train_script), *item.args]
        if smoke_first:
            smoke_log = out_dir / f"{base}_smoke.log"
            code, seconds = _launch([*command, "--smoke"], smoke_log, smoke_timeout_s, env)
            if code != 0:
                reason = "timeout" if code is None else f"exit {code}: {_last_line(smoke_log)}"
                results.append(
                    Result(
                        item,
                        "skipped",
                        seconds,
                        note=f"smoke test failed ({reason})",
                        log_path=smoke_log,
                    )
                )
                print(f"[{item.number}] skipped: smoke test failed ({reason})", flush=True)
                continue
        log_path = out_dir / f"{base}.log"
        code, seconds = _launch(command, log_path, timeout_s, env)
        if code is None:
            result = Result(
                item, "timeout", seconds, note=f"stopped after {timeout_s} s", log_path=log_path
            )
        elif code != 0:
            result = Result(
                item,
                "failed",
                seconds,
                note=f"exit {code}: {_last_line(log_path)}",
                log_path=log_path,
            )
        else:
            result = Result(
                item, "success", seconds, metrics=_read_result(log_path), log_path=log_path
            )
        results.append(result)
        print(f"[{item.number}] {result.status} in {format_seconds(seconds)}", flush=True)
    return results


def format_seconds(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.1f} s"
    minutes = seconds / 60
    return f"{minutes:.0f} min" if minutes < 90 else f"{minutes / 60:.1f} h"


def summary_markdown(results: list[Result]) -> str:
    """The morning summary: one line per queue line, and the reason of every failure."""
    names = {
        "success": "succeeded",
        "failed": "failed",
        "skipped": "skipped",
        "timeout": "timed out",
    }
    counts = [f"{sum(r.status == s for r in results)} {names[s]}" for s in names
              if any(r.status == s for r in results)]  # fmt: skip
    total = sum(r.seconds for r in results)
    out = [
        f"# Overnight queue: {len(results)} lines, {', '.join(counts)} ({format_seconds(total)} in total)",
        "",
    ]
    out += [
        "| # | command | status | time | test MRR | test Hits@10 | run folder |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        mrr, hits = r.metrics.get("test_mrr"), r.metrics.get("test_hits_10")
        out.append(
            f"| {r.item.number} | `{r.item.line}` | {r.status} | {format_seconds(r.seconds)} | "
            f"{f'{mrr:.4f}' if mrr is not None else 'N/A'} | {f'{hits:.4f}' if hits is not None else 'N/A'} | "
            f"{r.metrics.get('run_dir', 'N/A')} |"
        )
    problems = [r for r in results if r.status != "success"]
    if problems:
        out += ["", "## What went wrong", ""]
        for r in problems:
            tail = (
                r.log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
                if r.log_path
                else []
            )
            out += [
                f"### {r.item.number}: `{r.item.line}` ({r.status})",
                r.note,
                "```",
                *tail,
                "```",
                "",
            ]
    return "\n".join(out) + "\n"


def write_summary(results: list[Result], out_dir: Path) -> Path:
    path = Path(out_dir) / "summary.md"
    path.write_text(summary_markdown(results), encoding="utf-8")
    return path
