"""Offline unit tests for evals/swebench_lite.py."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("swebench_lite", ROOT / "evals" / "swebench_lite.py")
assert SPEC is not None and SPEC.loader is not None
swebench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(swebench)


def _sample_row(instance_id: str, repo: str = "django/django") -> dict:
    return {
        "instance_id": instance_id,
        "repo": repo,
        "base_commit": "abc1234567890",
        "version": "4.2",
        "problem_statement": "Fix bug in queryset.",
        "FAIL_TO_PASS": '["tests/test_a.py::test_bug"]',
        "PASS_TO_PASS": '["tests/test_a.py::test_ok"]',
        "test_patch": "diff --git a/tests/test_a.py b/tests/test_a.py",
        "patch": "diff --git a/django/db.py b/django/db.py",
    }


def test_normalize_row_parses_test_lists():
    task = swebench.normalize_row(_sample_row("django__django-1"))
    assert task["instance_id"] == "django__django-1"
    assert task["fail_to_pass"] == ["tests/test_a.py::test_bug"]
    assert task["pass_to_pass"] == ["tests/test_a.py::test_ok"]
    assert task["gold_patch"].startswith("diff --git")


def test_fetch_rows_paginates_and_filters_by_repo():
    pages = {
        0: {
            "num_rows_total": 3,
            "rows": [
                {"row": _sample_row("astropy__1", "astropy/astropy")},
                {"row": _sample_row("django__1", "django/django")},
            ],
        },
        2: {
            "num_rows_total": 3,
            "rows": [
                {"row": _sample_row("django__2", "django/django")},
            ],
        },
    }

    def fake_fetcher(url: str) -> dict:
        offset = int(url.split("offset=")[1].split("&")[0])
        return pages.get(offset, {"num_rows_total": 3, "rows": []})

    tasks = swebench.fetch_rows(limit=2, repo_filter="django", fetcher=fake_fetcher)
    assert [t["instance_id"] for t in tasks] == ["django__1", "django__2"]


def test_format_prediction_matches_swebench_schema():
    pred = swebench.format_prediction("django__1", "qwen2.5-coder:7b", "diff --git a/x b/x\n")
    assert pred == {
        "instance_id": "django__1",
        "model_name_or_path": "qwen2.5-coder:7b",
        "model_patch": "diff --git a/x b/x\n",
    }
