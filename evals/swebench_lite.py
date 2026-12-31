"""Fetch a subset of SWE-bench Lite and run DevPilot to export official predictions JSONL.

Usage:
  uv run python evals/swebench_lite.py fetch --limit 50 --out evals/swebench_lite_50.json
  uv run python evals/swebench_lite.py run --dataset evals/swebench_lite_50.json --limit 5
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Callable

from devpilot.config import get_settings
from devpilot.runner import solve

ROOT = Path(__file__).resolve().parents[1]
HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
DATASET_NAME = "princeton-nlp/SWE-bench_Lite"
MAX_BATCH_SIZE = 100


def _parse_json_list(value) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        except json.JSONDecodeError:
            pass
    return []


def normalize_row(row: dict) -> dict:
    """Convert a raw Hugging Face SWE-bench Lite row into DevPilot's eval task format."""
    return {
        "instance_id": row["instance_id"],
        "repo": row["repo"],
        "base_commit": row["base_commit"],
        "version": row.get("version", ""),
        "problem_statement": row["problem_statement"],
        "fail_to_pass": _parse_json_list(row.get("FAIL_TO_PASS")),
        "pass_to_pass": _parse_json_list(row.get("PASS_TO_PASS")),
        "test_patch": row.get("test_patch", ""),
        "gold_patch": row.get("patch", ""),
    }


def _default_fetcher(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "devpilot-eval/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_rows(
    limit: int = 50,
    split: str = "test",
    repo_filter: str | None = None,
    fetcher: Callable[[str], dict] | None = None,
) -> list[dict]:
    """Fetch up to `limit` SWE-bench Lite rows from Hugging Face Datasets Server."""
    fetch = fetcher or _default_fetcher
    tasks: list[dict] = []
    offset = 0
    needle = repo_filter.lower() if repo_filter else None

    while len(tasks) < limit:
        batch_len = MAX_BATCH_SIZE if needle else min(MAX_BATCH_SIZE, limit - len(tasks))
        query = urllib.parse.urlencode(
            {
                "dataset": DATASET_NAME,
                "config": "default",
                "split": split,
                "offset": offset,
                "length": batch_len,
            }
        )
        payload = fetch(f"{HF_ROWS_URL}?{query}")
        rows = payload.get("rows") or []
        if not rows:
            break

        for entry in rows:
            raw = entry["row"] if "row" in entry else entry
            if needle and needle not in raw.get("repo", "").lower():
                continue
            tasks.append(normalize_row(raw))
            if len(tasks) >= limit:
                break

        offset += len(rows)
        total = payload.get("num_rows_total")
        if total is not None and offset >= total:
            break

    return tasks


def format_prediction(instance_id: str, model: str, patch: str) -> dict:
    """Format a patch for the official swebench.harness.run_evaluation CLI."""
    return {
        "instance_id": instance_id,
        "model_name_or_path": model,
        "model_patch": patch,
    }


def checkout_instance(repo: str, base_commit: str, cache_dir: Path, dest_dir: Path) -> Path:
    """Clone (or reuse cached) upstream repo and check out `base_commit` into `dest_dir`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    mirror = cache_dir / f"{repo.replace('/', '__')}.git"
    if not mirror.exists():
        subprocess.run(
            ["git", "clone", "--bare", f"https://github.com/{repo}.git", str(mirror)],
            check=True,
        )
    subprocess.run(["git", "clone", "-q", str(mirror), str(dest_dir)], check=True)
    subprocess.run(["git", "-C", str(dest_dir), "checkout", "-q", base_commit], check=True)
    return dest_dir


def _cmd_fetch(args: argparse.Namespace) -> int:
    tasks = fetch_rows(limit=args.limit, split=args.split, repo_filter=args.repo)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(tasks, indent=2) + "\n")

    counts = Counter(t["repo"] for t in tasks)
    print(f"Saved {len(tasks)} SWE-bench Lite tasks ({args.split}) to {out_path}")
    for repo, count in counts.most_common():
        print(f"  {repo:<35} {count}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    dataset = json.loads(Path(args.dataset).read_text())
    if args.instance_id:
        dataset = [t for t in dataset if t["instance_id"] == args.instance_id]
    if args.limit:
        dataset = dataset[: args.limit]

    settings = get_settings()
    out_dir = ROOT / "evals" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    preds_path = out_dir / f"swebench_predictions_{stamp}.jsonl"
    summary_path = out_dir / f"swebench_summary_{stamp}.json"
    cache_dir = ROOT / "evals" / ".repo_cache"

    rows = []
    for task in dataset:
        iid = task["instance_id"]
        print(f"\n=== {iid} ({task['repo']} @ {task['base_commit'][:8]}) ===")
        try:
            with tempfile.TemporaryDirectory(prefix="devpilot-swebench-") as tmp:
                checkout_dir = checkout_instance(task["repo"], task["base_commit"], cache_dir, Path(tmp) / "repo")
                result = solve(
                    checkout_dir,
                    task["problem_statement"],
                    use_docker=False if args.no_docker else None,
                    use_mcp=False if args.no_mcp else None,
                    runs_dir=ROOT / "runs",
                    settings=settings,
                )
            patch = (Path(result["run_dir"]) / "patch.diff").read_text()
        except Exception as exc:
            result = {"status": "error", "error": f"{type(exc).__name__}: {exc}", "seconds": 0, "usage": {}}
            patch = ""

        pred = format_prediction(iid, settings.model, patch)
        with preds_path.open("a") as f:
            f.write(json.dumps(pred) + "\n")

        rows.append({"instance_id": iid, "repo": task["repo"], "patch_non_empty": bool(patch.strip()), **result})
        print(f"-> patch={'yes' if patch.strip() else 'empty'} status={result['status']} in {result['seconds']}s")

    non_empty = sum(r["patch_non_empty"] for r in rows)
    summary = {
        "dataset": str(args.dataset),
        "model": settings.model,
        "total": len(rows),
        "patches_generated": non_empty,
        "total_seconds": round(sum(r["seconds"] for r in rows), 2),
        "prompt_tokens": sum(r["usage"].get("prompt_tokens", 0) for r in rows),
        "completion_tokens": sum(r["usage"].get("completion_tokens", 0) for r in rows),
        "predictions_path": str(preds_path),
    }
    summary_path.write_text(json.dumps({"summary": summary, "tasks": rows}, indent=2) + "\n")

    print(f"\nGenerated {non_empty}/{len(rows)} non-empty patches in {summary['total_seconds']}s")
    print(f"Predictions: {preds_path}")
    print(f"Summary:     {summary_path}")
    print("\nScore with the official SWE-bench harness:")
    print(
        f"  python -m swebench.harness.run_evaluation --dataset_name {DATASET_NAME} "
        f"--predictions_path {preds_path} --run_id devpilot-{stamp}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and run SWE-bench Lite tasks with DevPilot.")
    sub = parser.add_subparsers(dest="command", required=True)

    fetch_p = sub.add_parser("fetch", help="Download a subset of SWE-bench Lite")
    fetch_p.add_argument("--limit", type=int, default=50)
    fetch_p.add_argument("--split", default="test", choices=["test", "dev"])
    fetch_p.add_argument("--repo", help="Optional repo substring filter (e.g. django)")
    fetch_p.add_argument("--out", default=str(ROOT / "evals" / "swebench_lite_50.json"))
    fetch_p.set_defaults(func=_cmd_fetch)

    run_p = sub.add_parser("run", help="Run DevPilot on fetched SWE-bench Lite tasks")
    run_p.add_argument("--dataset", default=str(ROOT / "evals" / "swebench_lite_50.json"))
    run_p.add_argument("--limit", type=int, default=5)
    run_p.add_argument("--instance-id", help="Run a single instance_id")
    run_p.add_argument("--no-docker", action="store_true")
    run_p.add_argument("--no-mcp", action="store_true")
    run_p.set_defaults(func=_cmd_run)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
