"""Command-line entry point: `devpilot run --repo PATH --issue "..."`."""

from __future__ import annotations

import argparse
from pathlib import Path

from devpilot.config import DEFAULT_TEST_CMD
from devpilot.runner import solve


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="devpilot", description="Fix a bug described in an issue.")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run the agent on a repository")
    run.add_argument("--repo", required=True, help="Path to the repository to fix")
    issue = run.add_mutually_exclusive_group(required=True)
    issue.add_argument("--issue", help="Issue text")
    issue.add_argument("--issue-file", help="File containing the issue text")
    run.add_argument("--test-cmd", default=DEFAULT_TEST_CMD, help="Command that runs the tests")
    run.add_argument("--no-docker", action="store_true", help="Run tests on this machine instead of Docker")
    run.add_argument("--no-mcp", action="store_true", help="Call tools in-process instead of via MCP server")
    run.add_argument("--runs-dir", default="runs", help="Where to save the patch, trace and result")

    args = parser.parse_args(argv)
    issue_text = args.issue or Path(args.issue_file).read_text()
    result = solve(
        args.repo,
        issue_text,
        test_cmd=args.test_cmd,
        use_docker=False if args.no_docker else None,
        use_mcp=False if args.no_mcp else None,
        runs_dir=args.runs_dir,
    )

    usage = result["usage"]
    print(f"\nStatus:     {result['status']}")
    print(f"Attempts:   {result['attempts']}  (tool steps: {result['tool_steps']})")
    print(f"LLM calls:  {usage.get('calls', 0)}  tokens in/out: {usage.get('prompt_tokens', 0)}/{usage.get('completion_tokens', 0)}")
    print(f"Time:       {result['seconds']}s  sandbox: {result['sandbox']}  tools: {result['tools_transport']}")
    print(f"Patch:      {result['run_dir']}/patch.diff")
    return 0 if result["status"] == "resolved" else 1


if __name__ == "__main__":
    raise SystemExit(main())
