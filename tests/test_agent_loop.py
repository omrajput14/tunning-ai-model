"""End-to-end test of the agent loop with a scripted fake LLM (no API key or network needed)."""

import json
from pathlib import Path

from devpilot.llm import LLMReply, ToolCall
from devpilot.runner import solve

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "buggy_stats"


class FakeLLM:
    """Plays back a fixed script: a plan, one edit, a test run, then a summary."""

    def __init__(self, script):
        self.script = list(script)
        self.usage = {"calls": 0}

    def chat(self, messages, tools=None):
        self.usage["calls"] += 1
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
    ])

    result = solve(EXAMPLE, "mean([1,2,3]) returns 3.0", use_docker=False, runs_dir=tmp_path, llm=llm)

    assert result["status"] == "resolved"
    assert result["baseline_passed"] is False
    assert result["attempts"] == 1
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
