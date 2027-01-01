"""Offline unit tests for GitHub issue-to-PR automation (`devpilot fix-issue`)."""

import shutil
import subprocess
from pathlib import Path

from devpilot.github import build_pr_body, fix_github_issue, format_issue_prompt
from devpilot.llm import LLMReply, ToolCall

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "buggy_stats"


class FakeLLM:
    def __init__(self, script):
        self.script = list(script)
        self.usage = {"calls": 0, "prompt_tokens": 100, "completion_tokens": 20}

    def chat(self, messages, tools=None):
        self.usage["calls"] += 1
        return self.script.pop(0)


def test_format_issue_prompt_and_pr_body():
    issue = {"number": 42, "title": "mean() off by one", "body": "mean([5]) crashes.", "url": "https://github.com/o/r/issues/42"}
    prompt = format_issue_prompt(issue)
    assert "GitHub Issue #42: mean() off by one" in prompt
    assert "mean([5]) crashes." in prompt

    body = build_pr_body(issue, {
        "model": "qwen2.5-coder:7b",
        "sandbox": "local",
        "tools_transport": "mcp",
        "attempts": 1,
        "critic_approved": True,
        "seconds": 5.2,
        "summary": "Fixed denominator in mean().",
        "usage": {"prompt_tokens": 120, "completion_tokens": 30},
    })
    assert "Closes #42" in body
    assert "Fixed denominator in mean()." in body


def test_fix_github_issue_dry_run_end_to_end(tmp_path):
    # Create a real local git repository to simulate the GitHub remote.
    origin_repo = tmp_path / "origin_repo"
    shutil.copytree(EXAMPLE, origin_repo)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=origin_repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=origin_repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-q", "-m", "init"],
        cwd=origin_repo,
        check=True,
    )

    llm = FakeLLM([
        LLMReply("Bug is in stats.py inside mean()."),
        LLMReply("", [ToolCall("1", "replace_in_file", {
            "path": "stats.py", "old": "(len(values) - 1)", "new": "len(values)",
        })]),
        LLMReply("", [ToolCall("2", "run_tests", {})]),
        LLMReply("Fixed mean() to divide by len(values)."),
        LLMReply("APPROVE"),
    ])

    outcome = fix_github_issue(
        "omrajput14/demo",
        7,
        use_docker=False,
        dry_run=True,
        runs_dir=tmp_path / "runs",
        llm=llm,
        issue_data={"number": 7, "title": "Fix mean()", "body": "mean([1,2,3]) gives 3.0", "url": ""},
        clone_url=str(origin_repo),
    )

    assert outcome["status"] == "resolved"
    assert outcome["branch"] == "devpilot/issue-7"
    assert outcome["commit"]
    assert outcome["dry_run"] is True
    assert outcome["pr_url"] is None
    assert "Closes #7" in outcome["pr_body"]
