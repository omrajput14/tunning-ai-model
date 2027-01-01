"""Command-line entry point: `devpilot run`, `devpilot fix-issue`, and `devpilot dashboard`."""

from __future__ import annotations

import argparse
from pathlib import Path

from devpilot.config import DEFAULT_TEST_CMD
from devpilot.dashboard import load_runs, render_dashboard_html, serve_dashboard
from devpilot.github import fix_github_issue
from devpilot.runner import solve


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="devpilot", description="Autonomous bug-fixing agent and eval suite.")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run the agent on a local repository")
    run.add_argument("--repo", required=True, help="Path to the repository to fix")
    issue = run.add_mutually_exclusive_group(required=True)
    issue.add_argument("--issue", help="Issue text")
    issue.add_argument("--issue-file", help="File containing the issue text")
    run.add_argument("--test-cmd", default=DEFAULT_TEST_CMD, help="Command that runs the tests")
    run.add_argument("--no-docker", action="store_true", help="Run tests on this machine instead of Docker")
    run.add_argument("--no-mcp", action="store_true", help="Call tools in-process instead of via MCP server")
    run.add_argument("--runs-dir", default="runs", help="Where to save the patch, trace and result")

    gh = sub.add_parser("fix-issue", help="Fetch a GitHub issue, fix it, and open a pull request")
    gh.add_argument("--repo", required=True, help="GitHub repo in owner/name format")
    gh.add_argument("--issue", required=True, type=int, help="GitHub issue number")
    gh.add_argument("--test-cmd", default=DEFAULT_TEST_CMD, help="Command that runs the tests")
    gh.add_argument("--no-docker", action="store_true", help="Run tests on this machine instead of Docker")
    gh.add_argument("--no-mcp", action="store_true", help="Call tools in-process instead of via MCP server")
    gh.add_argument("--dry-run", action="store_true", help="Verify patch and commit locally without pushing or opening a PR")
    gh.add_argument("--runs-dir", default="runs", help="Where to save the patch, trace and result")

    dash = sub.add_parser("dashboard", help="Launch or export the Eval & Ablation HTML dashboard")
    dash.add_argument("--port", type=int, default=8765, help="Port for local HTTP server")
    dash.add_argument("--export", help="Write standalone HTML dashboard to this file instead of starting a server")
    dash.add_argument("--results-dir", default="evals/results", help="Directory with local eval result JSON files")
    dash.add_argument("--history", default="evals/benchmark_history.json", help="Checked-in benchmark history JSON")

    args = parser.parse_args(argv)

    if args.command == "dashboard":
        if args.export:
            runs, curves = load_runs(args.results_dir, args.history)
            out = Path(args.export)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(render_dashboard_html(runs, curves))
            print(f"Exported dashboard ({len(runs)} runs) to {out}")
            return 0
        serve_dashboard(args.results_dir, args.history, port=args.port)
        return 0

    if args.command == "fix-issue":
        outcome = fix_github_issue(
            args.repo,
            args.issue,
            test_cmd=args.test_cmd,
            use_docker=False if args.no_docker else None,
            use_mcp=False if args.no_mcp else None,
            dry_run=args.dry_run,
            runs_dir=args.runs_dir,
        )
        res = outcome["result"]
        print(f"\nStatus:   {outcome['status']}")
        print(f"Branch:   {outcome.get('branch') or '-'}")
        print(f"PR URL:   {outcome.get('pr_url') or ('(dry-run)' if outcome['dry_run'] else '-')}")
        print(f"Patch:    {res['run_dir']}/patch.diff")
        return 0 if outcome["status"] == "resolved" else 1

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
