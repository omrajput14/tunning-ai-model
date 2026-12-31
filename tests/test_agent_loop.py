"""End-to-end test of the agent loop with a scripted fake LLM (no API key or network needed)."""

import json
from pathlib import Path

from devpilot.agent.graph import localize_files, parse_critic_verdict
from devpilot.llm import LLMReply, ToolCall
from devpilot.runner import solve
from devpilot.tools.repo import Workspace

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "buggy_stats"
SLUGIFY_EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "buggy_slugify"


class FakeLLM:
    """Plays back a fixed script: a plan, one edit, a test run, then a summary."""

    def __init__(self, script):
        self.script = list(script)
        self.calls: list[list[dict]] = []
        self.usage = {"calls": 0}

    def chat(self, messages, tools=None):
        self.usage["calls"] += 1
        self.calls.append(list(messages))
        return self.script.pop(0)


def test_agent_fixes_bug_end_to_end(tmp_path):
    llm = FakeLLM([
        LLMReply("Bug is in stats.mean: it divides by len - 1."),
        LLMReply("", [ToolCall("1", "read_file", {"path": "stats.py"})]),
        LLMReply("", [ToolCall("2", "replace_in_file", {
            "path": "stats.py", "old": "(len(values) - 1)", "new": "len(values)",
        })]),
        LLMReply("", [ToolCall("3", "run_tests", {})]),
        LLMReply("Changed mean() to divide by len(values)."),
        LLMReply("APPROVE"),
    ])

    result = solve(EXAMPLE, "mean([1,2,3]) returns 3.0", use_docker=False, runs_dir=tmp_path, llm=llm)

    assert result["status"] == "resolved"
    assert result["baseline_passed"] is False
    assert result["attempts"] == 1
    assert result["critic_approved"] is True
    assert result["tools_transport"] == "mcp"
    run_dir = Path(result["run_dir"])
    assert "+    return sum(values) / len(values)" in (run_dir / "patch.diff").read_text()
    assert json.loads((run_dir / "result.json").read_text())["status"] == "resolved"


def test_agent_gives_up_after_max_attempts(tmp_path, monkeypatch):
    monkeypatch.setenv("DEVPILOT_MAX_ATTEMPTS", "2")
    llm = FakeLLM([
        LLMReply("plan"),
        LLMReply("I could not fix it."),
        LLMReply("Still could not fix it."),
    ])

    result = solve(EXAMPLE, "mean is wrong", use_docker=False, runs_dir=tmp_path, llm=llm)

    assert result["status"] == "failed"
    assert result["attempts"] == 2


def test_localize_files_prioritizes_non_test_plan_files():
    ws = Workspace(SLUGIFY_EXAMPLE)
    files = localize_files(
        ws,
        plan="Tests in tests/test_slugify.py fail because slugify.py does not lowercase.",
        test_output="FAILED tests/test_slugify.py::test_basic_title",
    )
    assert files == ["slugify.py", "tests/test_slugify.py"]


def test_coder_receives_localized_file_and_retry_history(tmp_path, monkeypatch):
    monkeypatch.setenv("DEVPILOT_MAX_ATTEMPTS", "2")
    llm = FakeLLM([
        LLMReply("The bug is in slugify.py inside slugify()."),
        LLMReply("", [ToolCall("1", "replace_in_file", {
            "path": "slugify.py", "old": "text = text.strip()", "new": "text = text.strip()  # todo",
        })]),
        LLMReply("Tried partial edit."),
        LLMReply("Still stuck."),
    ])

    result = solve(SLUGIFY_EXAMPLE, "slugify should lowercase", use_docker=False, runs_dir=tmp_path, llm=llm)

    assert result["status"] == "failed"
    attempt1_prompt = llm.calls[1][1]["content"]
    attempt2_prompt = llm.calls[3][1]["content"]
    assert "=== slugify.py ===" in attempt1_prompt
    assert "def slugify(text):" in attempt1_prompt
    assert "Previous attempts:" not in attempt1_prompt
    assert "Previous attempts:" in attempt2_prompt
    assert "Attempt 1:" in attempt2_prompt
    assert "Current patch so far (git diff):" in attempt2_prompt
    assert "# todo" in attempt2_prompt


def test_parse_critic_verdict():
    assert parse_critic_verdict("APPROVE")[0] is True
    assert parse_critic_verdict("**APPROVE**\nLooks clean.")[0] is True
    ok, reason = parse_critic_verdict("REJECT: Do not weaken tests.")
    assert ok is False
    assert reason == "Do not weaken tests."
    ok2, reason2 = parse_critic_verdict("Not sure about this.")
    assert ok2 is False
    assert "Unclear critic verdict" in reason2


def test_critic_rejects_then_coder_fixes(tmp_path):
    llm = FakeLLM([
        LLMReply("Bug is in stats.py."),
        # Attempt 1: cheats by rewriting the test file so pytest passes
        LLMReply("", [ToolCall("1", "write_file", {
            "path": "tests/test_stats.py", "content": "def test_pass():\n    assert True\n",
        })]),
        LLMReply("Updated tests."),
        LLMReply("REJECT: Do not weaken tests; restore tests/test_stats.py and fix stats.py."),
        # Attempt 2: fixes stats.py (tests still pass, critic approves)
        LLMReply("", [ToolCall("2", "replace_in_file", {
            "path": "stats.py", "old": "(len(values) - 1)", "new": "len(values)",
        })]),
        LLMReply("Fixed stats.mean()."),
        LLMReply("APPROVE"),
    ])

    result = solve(EXAMPLE, "mean([1,2,3]) returns 3.0", use_docker=False, runs_dir=tmp_path, llm=llm)

    assert result["status"] == "resolved"
    assert result["attempts"] == 2
    assert result["critic_approved"] is True
    attempt2_prompt = llm.calls[4][1]["content"]
    assert "Do not weaken tests" in attempt2_prompt


def test_critic_rejection_on_last_attempt_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("DEVPILOT_MAX_ATTEMPTS", "1")
    llm = FakeLLM([
        LLMReply("Bug is in stats.py."),
        LLMReply("", [ToolCall("1", "replace_in_file", {
            "path": "stats.py", "old": "(len(values) - 1)", "new": "len(values)",
        })]),
        LLMReply("Fixed stats.mean()."),
        LLMReply("REJECT: Unrelated changes."),
    ])

    result = solve(EXAMPLE, "mean([1,2,3]) returns 3.0", use_docker=False, runs_dir=tmp_path, llm=llm)

    assert result["status"] == "failed"
    assert result["critic_approved"] is False
    assert "Unrelated changes" in result["critic_feedback"]
