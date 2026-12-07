"""Tests for the overnight run queue (issue #43): src/fairkg/run_queue.py.

The queue runs lines of train.py arguments one after another. It smoke-tests each line first, skips
(and logs) a line that fails, and writes a morning summary. The tests use a fake train script that
records its arguments, so no model is trained.
"""

import sys

import pytest

from fairkg import run_queue as rq

FAKE_TRAIN = """
import json, os, sys, time
args = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(" ".join(args) + "\\n")
if "--sleep" in args:
    time.sleep(30)
full_run = "--smoke" not in args
if "--fail" in args or ("--smoke-fail" in args and not full_run) or ("--full-fail" in args and full_run):
    print("Traceback: something broke in the model", file=sys.stderr)
    sys.exit(1)
if "--silent" not in args:
    print("some training output")
    print("RESULT", json.dumps({"test_mrr": 0.25, "test_hits_10": 0.5, "run_dir": "runs/fake_run"}))
"""


@pytest.fixture
def fake(tmp_path, monkeypatch):
    script = tmp_path / "fake_train.py"
    script.write_text(FAKE_TRAIN, encoding="utf-8")
    log = tmp_path / "calls.log"
    monkeypatch.setenv("FAKE_LOG", str(log))
    return script, log


def calls(log) -> list[str]:
    return log.read_text().splitlines() if log.exists() else []


def queue(tmp_path, fake, text: str, **kwargs):
    script, _ = fake
    items = rq.parse_queue(text)
    return rq.run_queue(
        items, tmp_path / "out", train_script=script, python=sys.executable, **kwargs
    )


# ---- the queue file ----------------------------------------------------------------------------


def test_comments_blank_lines_and_inline_comments_are_ignored() -> None:
    items = rq.parse_queue(
        "# a comment\n\n--config a.yaml --set seed=1  # inline\n  \n--config b.yaml\n"
    )
    assert [item.args for item in items] == [
        ["--config", "a.yaml", "--set", "seed=1"],
        ["--config", "b.yaml"],
    ]


def test_quoted_arguments_stay_together() -> None:
    (item,) = rq.parse_queue('--config a.yaml --set "name=my run"')
    assert item.args == ["--config", "a.yaml", "--set", "name=my run"]


@pytest.mark.parametrize(
    "line",
    [
        "scripts/train.py --config a.yaml",
        "uv run scripts/train.py --config a.yaml",
        "PYTHONPATH=src uv run python scripts/train.py --config a.yaml",
    ],
)
def test_a_full_train_py_command_is_accepted_too(line) -> None:
    (item,) = rq.parse_queue(line)
    assert item.args == ["--config", "a.yaml"]


# ---- running -----------------------------------------------------------------------------------


def test_each_line_is_smoke_tested_before_its_full_run(tmp_path, fake) -> None:
    queue(tmp_path, fake, "--config a.yaml\n--config b.yaml\n")
    assert calls(fake[1]) == [
        "--config a.yaml --smoke",
        "--config a.yaml",
        "--config b.yaml --smoke",
        "--config b.yaml",
    ]


def test_a_failing_smoke_test_skips_the_full_run_and_the_queue_goes_on(tmp_path, fake) -> None:
    results = queue(tmp_path, fake, "--config a.yaml --smoke-fail\n--config b.yaml\n")
    assert [r.status for r in results] == ["skipped", "success"]
    assert "--config a.yaml --smoke-fail" not in calls(fake[1])  # the full run never started
    assert "smoke" in results[0].note


def test_a_failing_full_run_is_logged_and_the_queue_goes_on(tmp_path, fake) -> None:
    results = queue(tmp_path, fake, "--config a.yaml --fail\n--config b.yaml\n", smoke_first=False)
    assert [r.status for r in results] == ["failed", "success"]


def test_smoke_tests_can_be_switched_off(tmp_path, fake) -> None:
    queue(tmp_path, fake, "--config a.yaml\n", smoke_first=False)
    assert calls(fake[1]) == ["--config a.yaml"]


def test_a_run_that_takes_too_long_is_stopped_and_logged_as_a_timeout(tmp_path, fake) -> None:
    results = queue(tmp_path, fake, "--config a.yaml --sleep\n--config b.yaml\n",
                    smoke_first=False, timeout_s=1)  # fmt: skip
    assert [r.status for r in results] == ["timeout", "success"]
    assert results[0].seconds < 10


def test_the_headline_metrics_and_run_folder_are_read_from_the_result_line(tmp_path, fake) -> None:
    (result,) = queue(tmp_path, fake, "--config a.yaml\n", smoke_first=False)
    assert result.status == "success"
    assert result.metrics["test_mrr"] == 0.25 and result.metrics["run_dir"] == "runs/fake_run"


def test_a_run_without_a_result_line_still_counts_as_success(tmp_path, fake) -> None:
    (result,) = queue(tmp_path, fake, "--config a.yaml --silent\n", smoke_first=False)
    assert result.status == "success" and result.metrics == {}


def test_every_run_gets_a_log_file_with_its_output(tmp_path, fake) -> None:
    results = queue(tmp_path, fake, "--config a.yaml --fail\n", smoke_first=False)
    assert "something broke in the model" in results[0].log_path.read_text()


# ---- the morning summary -----------------------------------------------------------------------


def test_the_summary_lists_status_time_and_metrics_of_every_line(tmp_path, fake) -> None:
    results = queue(
        tmp_path,
        fake,
        "--config a.yaml\n--config b.yaml --full-fail\n--config c.yaml --smoke-fail\n",
    )
    text = rq.summary_markdown(results)
    assert "1 succeeded, 1 failed, 1 skipped" in text
    lines = [line for line in text.splitlines() if line.startswith("| ")]
    assert any("success" in line and "0.2500" in line and "runs/fake_run" in line for line in lines)
    assert any("failed" in line for line in lines) and any("skipped" in line for line in lines)
    assert "something broke in the model" in text  # the reason of a failure is in the summary


def test_the_summary_is_written_to_the_output_folder(tmp_path, fake) -> None:
    results = queue(tmp_path, fake, "--config a.yaml\n", smoke_first=False)
    path = rq.write_summary(results, tmp_path / "out")
    assert path.name == "summary.md" and "success" in path.read_text()
