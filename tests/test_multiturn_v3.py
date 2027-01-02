"""Offline unit tests for Harness2-inspired Experience Reflector and LoRA v3 multi-turn dataset builder."""

import importlib.util
import json
from pathlib import Path

from devpilot.agent.reflector import LessonStore, format_lessons, parse_lesson
from devpilot.llm import LLMReply, ToolCall
from devpilot.runner import solve

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "buggy_stats"

SPEC = importlib.util.spec_from_file_location("collect_multiturn_traces", ROOT / "scripts" / "collect_multiturn_traces.py")
assert SPEC is not None and SPEC.loader is not None
collector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(collector)


class FakeLLM:
    def __init__(self, script):
        self.script = list(script)
        self.calls: list[list[dict]] = []
        self.usage = {"calls": 0}

    def chat(self, messages, tools=None):
        self.usage["calls"] += 1
        self.calls.append(list(messages))
        return self.script.pop(0)


def test_lesson_store_dedupes_caps_and_formats(tmp_path):
    store = LessonStore(tmp_path / "lessons.json")
    assert store.load() == []
    store.add("Read the file before editing.", max_lessons=2)
    store.add("read the file before editing.", max_lessons=2)  # duplicate
    store.add("Run tests after every edit.", max_lessons=2)
    store.add("Check edge cases on empty inputs.", max_lessons=2)

    lessons = store.load()
    assert lessons == ["Run tests after every edit.", "Check edge cases on empty inputs."]
    assert "- Run tests after every edit." in format_lessons(lessons)
    assert parse_lesson("LESSON: Use write_file for multi-bug rewrites.") == "Use write_file for multi-bug rewrites."
    assert parse_lesson("NONE") is None


def test_solve_records_conversations_and_injects_lessons(tmp_path):
    lessons_file = tmp_path / "lessons.json"
    LessonStore(lessons_file).add("Always verify single-element edge cases.")

    llm = FakeLLM([
        LLMReply("Bug is in stats.py."),
        LLMReply("", [ToolCall("1", "replace_in_file", {
            "path": "stats.py", "old": "(len(values) - 1)", "new": "len(values)",
        })]),
        LLMReply("", [ToolCall("2", "run_tests", {})]),
        LLMReply("Fixed mean()."),
        LLMReply("APPROVE"),
        LLMReply("LESSON: Check division denominators for off-by-one errors."),
    ])

    result = solve(
        EXAMPLE,
        "mean([1,2,3]) gives 3.0",
        use_docker=False,
        lessons_path=lessons_file,
        runs_dir=tmp_path / "runs",
        llm=llm,
    )

    assert result["status"] == "resolved"
    assert result["learned_lesson"] == "Check division denominators for off-by-one errors."
    assert "Always verify single-element edge cases." in llm.calls[1][1]["content"]
    assert len(LessonStore(lessons_file).load()) == 2

    conv_file = Path(result["run_dir"]) / "conversations.jsonl"
    assert conv_file.is_file()
    conv = json.loads(conv_file.read_text().splitlines()[0])
    assert conv["attempt"] == 1
    assert any(m.get("role") == "tool" for m in conv["messages"])


def test_build_multiturn_swebench_examples_recovery_and_normal():
    patch = (
        "diff --git a/stats.py b/stats.py\n"
        "@@ -1,3 +1,3 @@ def mean(values):\n"
        " def mean(values):\n"
        "-    return sum(values) / (len(values) - 1)\n"
        "+    return sum(values) / len(values)\n"
    )
    rows = [
        {"instance_id": "a__1", "repo": "o/r", "problem_statement": "Fix mean.", "patch": patch},
        {"instance_id": "b__2", "repo": "o/r", "problem_statement": "Fix mean 2.", "patch": patch},
        {"instance_id": "leaked__3", "repo": "o/r", "problem_statement": "Skip.", "patch": patch},
    ]

    examples = collector.build_multiturn_swebench_examples(rows, excluded_ids={"leaked__3"})
    assert [ex["task_type"] for ex in examples] == ["multiturn_recovery", "multiturn_coder"]
    assert any("old text not found" in m["content"] for m in examples[0]["messages"] if m["role"] == "tool")
    assert any("<tool_call>" in m["content"] for m in examples[1]["messages"] if m["role"] == "assistant")
