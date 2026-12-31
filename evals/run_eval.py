"""Run DevPilot on every task in a task file and report the resolve rate, time and token usage.

Usage:  uv run python evals/run_eval.py [--tasks evals/tasks.json] [--no-docker]

Week 6 replaces evals/tasks.json with a subset of SWE-bench Lite.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from devpilot.config import DEFAULT_TEST_CMD
from devpilot.runner import solve

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default=str(ROOT / "evals" / "tasks.json"))
    parser.add_argument("--no-docker", action="store_true")
    args = parser.parse_args()

    tasks = json.loads(Path(args.tasks).read_text())
    rows = []
    for task in tasks:
        print(f"\n=== {task['id']} ===")
        try:
            result = solve(
                ROOT / task["repo"],
                task["issue"],
                test_cmd=task.get("test_cmd", DEFAULT_TEST_CMD),
                use_docker=False if args.no_docker else None,
                runs_dir=ROOT / "runs",
            )
        except Exception as exc:
            result = {"status": "error", "error": f"{type(exc).__name__}: {exc}", "seconds": 0, "usage": {}}
        rows.append({"id": task["id"], **result})
        print(f"-> {result['status']} in {result['seconds']}s")

    resolved = sum(r["status"] == "resolved" for r in rows)
    summary = {
        "resolved": resolved,
        "total": len(rows),
        "resolve_rate": round(resolved / len(rows), 3) if rows else 0,
        "total_seconds": round(sum(r["seconds"] for r in rows), 2),
        "prompt_tokens": sum(r["usage"].get("prompt_tokens", 0) for r in rows),
        "completion_tokens": sum(r["usage"].get("completion_tokens", 0) for r in rows),
    }

    out_dir = ROOT / "evals" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out_file.write_text(json.dumps({"summary": summary, "tasks": rows}, indent=2))

    print(f"\nResolved {resolved}/{len(rows)} ({summary['resolve_rate']:.0%})")
    print(f"Tokens in/out: {summary['prompt_tokens']}/{summary['completion_tokens']}")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
