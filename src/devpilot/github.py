"""GitHub issue-to-PR workflow powered by `git` and the `gh` CLI."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from devpilot.config import DEFAULT_TEST_CMD, Settings
from devpilot.runner import solve


def fetch_github_issue(repo: str, issue_number: int) -> dict:
    """Fetch issue title, body, number, and URL via `gh issue view`."""
    out = subprocess.check_output(
        [
            "gh", "issue", "view", str(issue_number),
            "--repo", repo,
            "--json", "number,title,body,url",
        ],
        text=True,
    )
    return json.loads(out)


def format_issue_prompt(issue: dict) -> str:
    """Convert a GitHub issue JSON payload into the issue prompt passed to solve()."""
    parts = [f"GitHub Issue #{issue['number']}: {issue['title']}"]
    if issue.get("url"):
        parts.append(f"URL: {issue['url']}")
    body = (issue.get("body") or "").strip()
    if body:
        parts.append("\n" + body)
    return "\n".join(parts)


def build_pr_body(issue: dict, result: dict) -> str:
    """Build a concise pull request description referencing the resolved issue."""
    usage = result.get("usage") or {}
    summary = (result.get("summary") or "Fixed the reported issue and verified tests pass.").strip()
    lines = [
        f"Closes #{issue['number']}",
        "",
        "## Summary",
        summary,
        "",
        "## Verification",
        f"- Model: `{result.get('model', 'unknown')}`",
        f"- Sandbox: `{result.get('sandbox', 'unknown')}` · Tools: `{result.get('tools_transport', 'unknown')}`",
        f"- Attempts: {result.get('attempts', 0)} · Critic approved: {result.get('critic_approved', False)}",
        f"- Tokens in/out: {usage.get('prompt_tokens', 0)}/{usage.get('completion_tokens', 0)} · Time: {result.get('seconds', 0)}s",
    ]
    return "\n".join(lines)


def _git(repo_dir: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=repo_dir, capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def fix_github_issue(
    repo: str,
    issue_number: int,
    *,
    test_cmd: str = DEFAULT_TEST_CMD,
    use_docker: bool | None = None,
    use_mcp: bool | None = None,
    dry_run: bool = False,
    runs_dir: str | Path = "runs",
    settings: Settings | None = None,
    llm=None,
    issue_data: dict | None = None,
    clone_url: str | None = None,
) -> dict:
    """Clone a GitHub repo, solve an issue with DevPilot, and open a pull request."""
    issue = issue_data or fetch_github_issue(repo, issue_number)
    issue_prompt = format_issue_prompt(issue)
    source_url = clone_url or f"https://github.com/{repo}.git"

    with tempfile.TemporaryDirectory(prefix=f"devpilot-issue-{issue_number}-") as tmp:
        checkout = Path(tmp) / "repo"
        subprocess.run(["git", "clone", "-q", source_url, str(checkout)], check=True)

        result = solve(
            checkout,
            issue_prompt,
            test_cmd=test_cmd,
            use_docker=use_docker,
            use_mcp=use_mcp,
            runs_dir=runs_dir,
            settings=settings,
            llm=llm,
        )
        patch_path = Path(result["run_dir"]) / "patch.diff"
        patch = patch_path.read_text() if patch_path.is_file() else ""

        if result["status"] != "resolved" or not patch.strip():
            return {
                "status": result["status"],
                "branch": None,
                "pr_url": None,
                "dry_run": dry_run,
                "result": result,
            }

        branch = f"devpilot/issue-{issue['number']}"
        _git(checkout, "checkout", "-b", branch)
        subprocess.run(["git", "apply", str(patch_path)], cwd=checkout, check=True)
        _git(checkout, "add", "-A")

        commit_msg = f"Fix #{issue['number']}: {issue['title']}"
        _git(
            checkout,
            "-c", "user.name=DevPilot",
            "-c", "user.email=devpilot@users.noreply.github.com",
            "commit", "-m", commit_msg,
        )
        commit_sha = _git(checkout, "rev-parse", "--short", "HEAD")

        pr_title = commit_msg
        pr_body = build_pr_body(issue, result)
        pr_url = None
        if not dry_run:
            _git(checkout, "push", "-u", "origin", branch)
            pr_url = subprocess.check_output(
                [
                    "gh", "pr", "create",
                    "--repo", repo,
                    "--head", branch,
                    "--title", pr_title,
                    "--body", pr_body,
                ],
                cwd=checkout,
                text=True,
            ).strip()

        return {
            "status": "resolved",
            "branch": branch,
            "commit": commit_sha,
            "pr_title": pr_title,
            "pr_body": pr_body,
            "pr_url": pr_url,
            "dry_run": dry_run,
            "result": result,
        }
