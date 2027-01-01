"""Offline unit tests for scripts/build_dataset.py."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("build_dataset", ROOT / "scripts" / "build_dataset.py")
assert SPEC is not None and SPEC.loader is not None
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


SAMPLE_PATCH = """diff --git a/pkg/math.py b/pkg/math.py
--- a/pkg/math.py
+++ b/pkg/math.py
@@ -1,4 +1,4 @@ def mean(values):
-    return sum(values) / (len(values) - 1)
+    return sum(values) / len(values)
diff --git a/pkg/utils.py b/pkg/utils.py
--- a/pkg/utils.py
+++ b/pkg/utils.py
@@ -10,3 +10,3 @@ def helper(x):
-    return x - 1
+    return x + 1
"""


def test_parse_diff_metadata_extracts_files_and_symbols():
    files, symbols = builder.parse_diff_metadata(SAMPLE_PATCH)
    assert files == ["pkg/math.py", "pkg/utils.py"]
    assert symbols == ["def mean(values):", "def helper(x):"]


def test_extract_first_hunk_edit_single_file():
    single = (
        "diff --git a/stats.py b/stats.py\n"
        "@@ -1,3 +1,3 @@ def mean(values):\n"
        " def mean(values):\n"
        "-    return sum(values) / (len(values) - 1)\n"
        "+    return sum(values) / len(values)\n"
    )
    edit = builder.extract_first_hunk_edit(single)
    assert edit is not None
    path, old, new = edit
    assert path == "stats.py"
    assert "len(values) - 1" in old and "len(values) - 1" not in new
    assert builder.extract_first_hunk_edit(SAMPLE_PATCH) is None  # multi-file skipped


def test_build_swebench_examples_and_leakage_guard():
    rows = [
        {
            "instance_id": "repo__1",
            "repo": "org/repo",
            "problem_statement": "mean() divides by len - 1.",
            "patch": SAMPLE_PATCH,
            "test_patch": "diff --git a/tests/test_math.py b/tests/test_math.py\n+assert True\n",
            "FAIL_TO_PASS": '["tests/test_math.py::test_mean"]',
        },
        {
            "instance_id": "leaked__99",
            "repo": "org/repo",
            "problem_statement": "Should be excluded.",
            "patch": SAMPLE_PATCH,
            "test_patch": "",
        },
    ]

    examples = builder.build_swebench_examples(rows, excluded_ids={"leaked__99"}, max_chars=6_000)
    task_types = [ex["task_type"] for ex in examples]
    assert task_types == ["planner", "critic_approve", "critic_reject"]
    assert all("Should be excluded" not in ex["messages"][1]["content"] for ex in examples)
    assert examples[1]["messages"][2]["content"] == "APPROVE"
    assert examples[2]["messages"][2]["content"].startswith("REJECT:")

    # Tight max_chars filters out oversized examples
    assert builder.build_swebench_examples(rows, max_chars=50) == []


def test_contrastive_critic_reject_when_test_patch_empty():
    other_patch = "diff --git a/other/module.py b/other/module.py\n@@ -1,2 +1,2 @@ def foo():\n-    return 1\n+    return 2\n"
    rows = [
        {"instance_id": "a__1", "repo": "o/r", "problem_statement": "Fix math.", "patch": SAMPLE_PATCH, "test_patch": ""},
        {"instance_id": "b__2", "repo": "o/r", "problem_statement": "Fix foo.", "patch": other_patch, "test_patch": ""},
    ]
    examples = builder.build_swebench_examples(rows)
    rejects = [ex for ex in examples if ex["task_type"] == "critic_reject"]
    approves = [ex for ex in examples if ex["task_type"] == "critic_approve"]
    coder_edits = [ex for ex in examples if ex["task_type"] == "coder_edit"]
    assert len(rejects) == len(approves) == 2
    assert len(coder_edits) == 1
    assert "<tool_call>" in coder_edits[0]["messages"][2]["content"]
    assert '"replace_in_file"' in coder_edits[0]["messages"][2]["content"]
    assert all("unrelated files" in ex["messages"][2]["content"] for ex in rejects)


def test_collect_local_trajectories_keeps_only_resolved_approved_runs(tmp_path):
    good = tmp_path / "run-good"
    good.mkdir()
    (good / "result.json").write_text(json.dumps({"status": "resolved", "critic_approved": True}))
    (good / "trace.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"input": {"role": "user", "content": "Issue: bug"}, "output": "1. Fix stats.py", "tool_calls": []}),
                json.dumps({
                    "input": {"role": "user", "content": "Issue: bug\n\nRelevant files:\nstats.py"},
                    "output": "",
                    "tool_calls": [{"name": "replace_in_file", "arguments": {"path": "stats.py", "old": "a", "new": "b"}}],
                }),
                json.dumps({"input": {"role": "user", "content": "Issue: bug\n\nPatch (git diff):\n+x"}, "output": "APPROVE", "tool_calls": []}),
            ]
        )
        + "\n"
    )

    bad = tmp_path / "run-bad"
    bad.mkdir()
    (bad / "result.json").write_text(json.dumps({"status": "failed", "critic_approved": False}))
    (bad / "trace.jsonl").write_text(
        json.dumps({"input": {"role": "user", "content": "Issue: fail"}, "output": "wrong", "tool_calls": []}) + "\n"
    )

    examples = builder.collect_local_trajectories(tmp_path)
    assert [ex["task_type"] for ex in examples] == ["planner", "coder_edit", "critic_approve"]
    assert "<tool_call>" in examples[1]["messages"][2]["content"]
    assert builder.collect_local_trajectories(tmp_path / "missing") == []


def test_split_and_write_deduplicates_and_formats_jsonl(tmp_path):
    msg_a = [{"role": "system", "content": "s"}, {"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}]
    msg_b = [{"role": "system", "content": "s"}, {"role": "user", "content": "u2"}, {"role": "assistant", "content": "a2"}]
    examples = [
        {"source": "local_run", "task_type": "planner", "messages": msg_a},
        {"source": "local_run", "task_type": "planner", "messages": msg_a},  # duplicate
        {"source": "swebench_train", "task_type": "critic_approve", "messages": msg_b},
    ]

    stats = builder.split_and_write(examples, tmp_path, valid_ratio=0.5, seed=42)
    assert stats["total"] == 2
    assert stats["train"] == 1 and stats["valid"] == 1

    train_lines = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()]
    valid_lines = [json.loads(line) for line in (tmp_path / "valid.jsonl").read_text().splitlines()]
    assert len(train_lines) == 1 and list(train_lines[0].keys()) == ["messages"]
    assert len(valid_lines) == 1 and list(valid_lines[0].keys()) == ["messages"]
