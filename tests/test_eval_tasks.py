"""Sanity checks ensuring every task in evals/tasks.json is well-formed and fails at baseline."""

import json
from pathlib import Path

import pytest

from devpilot.tools.sandbox import run_tests

ROOT = Path(__file__).resolve().parents[1]
TASKS = json.loads((ROOT / "evals" / "tasks.json").read_text())


def test_eval_tasks_schema_and_unique_ids():
    assert len(TASKS) == 10
    ids = [t["id"] for t in TASKS]
    assert len(ids) == len(set(ids))
    for task in TASKS:
        for key in ("id", "category", "repo", "issue"):
            assert task.get(key), f"task {task} missing {key}"
        assert (ROOT / task["repo"]).is_dir(), f"missing repo {task['repo']}"


@pytest.mark.parametrize("task", TASKS, ids=[t["id"] for t in TASKS])
def test_eval_fixture_fails_at_baseline(task):
    result = run_tests(ROOT / task["repo"], use_docker=False)
    assert not result.passed, f"{task['id']} unexpectedly passed at baseline:\n{result.output}"
