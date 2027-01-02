"""Collect multi-turn debugging trajectories and build LoRA v3 SFT datasets (train_v3.jsonl / valid_v3.jsonl).

Supports:
1. Optional teacher rejection sampling (`--teacher`) using DEVPILOT_TEACHER_* env vars.
2. Extracting complete multi-turn tool-calling conversations from resolved local runs (`conversations.jsonl`).
3. Synthesizing multi-turn edit-and-verify and error-recovery trajectories from `princeton-nlp/SWE-bench` (`train` split),
   balanced with Planner and Critic examples from `scripts/build_dataset.py`.

Usage:
  uv run python scripts/collect_multiturn_traces.py --swebench-limit 500 --sync-drive
  uv run python scripts/collect_multiturn_traces.py --teacher --swebench-limit 500 --sync-drive
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
from pathlib import Path

from dotenv import load_dotenv

from devpilot.agent import prompts
from devpilot.config import DEFAULT_TEST_CMD, Settings
from devpilot.runner import solve

ROOT = Path(__file__).resolve().parents[1]
DRIVE_DATA_DIR = Path(
    "/Users/0mrajput/Library/CloudStorage/GoogleDrive-omrajputt369@gmail.com/My Drive/devpilot/data"
)


def _load_base_builder():
    spec = importlib.util.spec_from_file_location("build_dataset", ROOT / "scripts" / "build_dataset.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _number_lines(snippet: str, start: int = 1) -> str:
    return "\n".join(f"{i:>5} | {line}" for i, line in enumerate(snippet.splitlines(), start))


def _tool_call_block(name: str, arguments: dict) -> str:
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}) + "\n</tool_call>"


def _normalize_conversation_messages(messages: list[dict]) -> list[dict]:
    """Convert OpenAI-style assistant tool_calls dicts into Qwen <tool_call> text turns for SFT."""
    normalized: list[dict] = []
    for msg in messages:
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            blocks = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", "{}")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    args = {}
                blocks.append(_tool_call_block(fn.get("name", ""), args))
            content = ((msg.get("content") or "").strip() + "\n" + "\n".join(blocks)).strip()
            normalized.append({"role": "assistant", "content": content})
        elif role == "tool":
            normalized.append({"role": "tool", "content": str(msg.get("content") or "")})
        elif role in {"system", "user", "assistant"}:
            normalized.append({"role": role, "content": str(msg.get("content") or "")})
    return normalized


def collect_local_multiturn_conversations(runs_dir: Path, *, max_chars: int = 7_500) -> list[dict]:
    """Collect full multi-turn coder conversations from resolved, critic-approved runs."""
    if not runs_dir.is_dir():
        return []
    examples: list[dict] = []
    for result_path in sorted(runs_dir.glob("*/result.json")):
        try:
            result = json.loads(result_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if result.get("status") != "resolved" or not result.get("critic_approved"):
            continue
        conv_path = result_path.parent / "conversations.jsonl"
        if not conv_path.is_file():
            continue
        lines = [line for line in conv_path.read_text().splitlines() if line.strip()]
        if not lines:
            continue
        try:
            # Keep the final winning attempt's multi-turn conversation.
            last_conv = json.loads(lines[-1])
        except json.JSONDecodeError:
            continue
        msgs = _normalize_conversation_messages(last_conv.get("messages") or [])
        if len(msgs) >= 4 and sum(len(m["content"]) for m in msgs) <= max_chars:
            examples.append({"source": "local_multiturn", "task_type": "multiturn_coder", "messages": msgs})
    return examples


def build_multiturn_swebench_examples(
    rows: list[dict],
    *,
    excluded_ids: set[str] | None = None,
    max_chars: int = 7_500,
) -> list[dict]:
    """Synthesize multi-turn edit-and-verify and error-recovery trajectories from SWE-bench train diffs."""
    base = _load_base_builder()
    excluded = excluded_ids or set()
    examples: list[dict] = []

    for idx, row in enumerate(rows):
        iid = row.get("instance_id", "")
        if iid in excluded:
            continue
        issue = (row.get("problem_statement") or "").strip()
        patch = (row.get("patch") or "").strip()
        if not issue or not patch or len(patch) > 4_000:
            continue
        edit = base.extract_first_hunk_edit(patch)
        if edit is None:
            continue
        path, old_snippet, new_snippet = edit
        numbered = _number_lines(old_snippet)

        # ~35% of examples teach explicit recovery from a failed replace_in_file call.
        if idx % 3 == 0:
            first_line = old_snippet.splitlines()[0].strip() if old_snippet.splitlines() else "pass"
            messages = [
                {"role": "system", "content": prompts.CODER},
                {
                    "role": "user",
                    "content": f"Issue:\n{issue[:1_500]}\n\nRepository files:\n{path}\n\nLatest test output (attempt 1 of 3):\nFAILED",
                },
                {
                    "role": "assistant",
                    "content": _tool_call_block(
                        "replace_in_file",
                        {"path": path, "old": first_line + "  # guessed", "new": first_line},
                    ),
                },
                {
                    "role": "tool",
                    "content": "Error: ValueError: old text not found. Read the file again and copy the exact text, including indentation",
                },
                {"role": "assistant", "content": _tool_call_block("read_file", {"path": path})},
                {"role": "tool", "content": numbered},
                {
                    "role": "assistant",
                    "content": _tool_call_block(
                        "replace_in_file",
                        {"path": path, "old": old_snippet, "new": new_snippet},
                    ),
                },
                {"role": "tool", "content": f"Replaced 1 occurrence in {path}"},
                {"role": "assistant", "content": _tool_call_block("run_tests", {})},
                {"role": "tool", "content": "PASSED (exit code 0)\nAll tests passed."},
                {
                    "role": "assistant",
                    "content": f"Read {path} to get the exact lines, applied the fix with replace_in_file, and verified that all tests pass.",
                },
            ]
            task_type = "multiturn_recovery"
        else:
            messages = [
                {"role": "system", "content": prompts.CODER},
                {
                    "role": "user",
                    "content": f"Issue:\n{issue[:1_500]}\n\nRepository files:\n{path}\n\nLatest test output (attempt 1 of 3):\nFAILED",
                },
                {"role": "assistant", "content": _tool_call_block("read_file", {"path": path})},
                {"role": "tool", "content": numbered},
                {
                    "role": "assistant",
                    "content": _tool_call_block(
                        "replace_in_file",
                        {"path": path, "old": old_snippet, "new": new_snippet},
                    ),
                },
                {"role": "tool", "content": f"Replaced 1 occurrence in {path}"},
                {"role": "assistant", "content": _tool_call_block("run_tests", {})},
                {"role": "tool", "content": "PASSED (exit code 0)\nAll tests passed."},
                {
                    "role": "assistant",
                    "content": f"Updated {path} to resolve the reported issue and confirmed the test suite passes.",
                },
            ]
            task_type = "multiturn_coder"

        if sum(len(m["content"]) for m in messages) <= max_chars:
            examples.append({"source": "swebench_multiturn", "task_type": task_type, "messages": messages})

    return examples


def run_teacher_collection(tasks_path: Path, runs_dir: Path, *, use_docker: bool = True) -> int:
    """Run DevPilot over tasks.json using DEVPILOT_TEACHER_* settings to collect real multi-turn traces."""
    load_dotenv()
    base_url = os.getenv("DEVPILOT_TEACHER_BASE_URL", "").strip()
    api_key = os.getenv("DEVPILOT_TEACHER_API_KEY", "").strip()
    model = os.getenv("DEVPILOT_TEACHER_MODEL", "").strip()
    if not (base_url and api_key and model):
        raise RuntimeError(
            "Set DEVPILOT_TEACHER_BASE_URL, DEVPILOT_TEACHER_API_KEY, and DEVPILOT_TEACHER_MODEL in .env to use --teacher."
        )

    teacher_settings = Settings(
        base_url=base_url,
        api_key=api_key,
        model=model,
        use_docker=use_docker,
        use_mcp=True,
        max_attempts=3,
        max_tool_steps=15,
        sandbox_image="devpilot-sandbox:latest",
    )
    tasks = json.loads(tasks_path.read_text())
    resolved = 0
    for task in tasks:
        print(f"[teacher] {task['id']}...")
        res = solve(
            ROOT / task["repo"],
            task["issue"],
            test_cmd=task.get("test_cmd", DEFAULT_TEST_CMD),
            use_docker=use_docker,
            runs_dir=runs_dir,
            settings=teacher_settings,
        )
        if res["status"] == "resolved":
            resolved += 1
        print(f"  -> {res['status']} in {res['seconds']}s")
    return resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build multi-turn LoRA v3 dataset (train_v3.jsonl / valid_v3.jsonl).")
    parser.add_argument("--teacher", action="store_true", help="Collect real multi-turn traces using DEVPILOT_TEACHER_*")
    parser.add_argument("--no-docker", action="store_true")
    parser.add_argument("--swebench-limit", type=int, default=500)
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    parser.add_argument("--out-dir", default=str(ROOT / "data"))
    parser.add_argument("--sync-drive", action="store_true", help="Copy train_v3/valid_v3 to Google Drive as train/valid.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    runs_dir = Path(args.runs_dir)
    if args.teacher:
        resolved = run_teacher_collection(ROOT / "evals" / "tasks.json", runs_dir, use_docker=not args.no_docker)
        print(f"Teacher resolved {resolved} tasks.")

    base = _load_base_builder()
    eval_paths = list((ROOT / "evals").glob("swebench_lite_*.json"))
    excluded = base._load_excluded_ids(eval_paths)

    swe_rows = base.fetch_swebench_train(args.swebench_limit)
    # Keep Planner + Critic examples from base builder (skip single-turn coder_edit so multi-turn leads).
    base_swe = [ex for ex in base.build_swebench_examples(swe_rows, excluded_ids=excluded) if ex["task_type"] != "coder_edit"]
    multiturn_swe = build_multiturn_swebench_examples(swe_rows, excluded_ids=excluded)
    local_base = base.collect_local_trajectories(runs_dir)
    local_multiturn = collect_local_multiturn_conversations(runs_dir)

    out_dir = Path(args.out_dir)
    # Write to temp subdir then rename to train_v3.jsonl / valid_v3.jsonl
    tmp_out = out_dir / "_v3_tmp"
    stats = base.split_and_write(local_base + local_multiturn + base_swe + multiturn_swe, tmp_out, valid_ratio=0.1, seed=args.seed)
    shutil.move(str(tmp_out / "train.jsonl"), str(out_dir / "train_v3.jsonl"))
    shutil.move(str(tmp_out / "valid.jsonl"), str(out_dir / "valid_v3.jsonl"))
    tmp_out.rmdir()

    if args.sync_drive and DRIVE_DATA_DIR.parent.exists():
        DRIVE_DATA_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_dir / "train_v3.jsonl", DRIVE_DATA_DIR / "train.jsonl")
        shutil.copy2(out_dir / "valid_v3.jsonl", DRIVE_DATA_DIR / "valid.jsonl")
        stats["synced_to_drive"] = str(DRIVE_DATA_DIR)

    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
