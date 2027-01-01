"""Build leakage-checked SFT datasets (data/train.jsonl, data/valid.jsonl) for QLoRA fine-tuning.

Combines:
1. Resolved, critic-approved trajectories from local `runs/`.
2. Real GitHub bug-fix examples from `princeton-nlp/SWE-bench` (`train` split),
   excluding any instance_id found in fetched SWE-bench Lite eval files.

Usage:
  uv run python scripts/build_dataset.py --swebench-limit 400 --runs-dir runs --out-dir data
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Callable

from devpilot.agent import prompts

ROOT = Path(__file__).resolve().parents[1]
HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
SWEBENCH_DATASET = "princeton-nlp/SWE-bench"
MAX_BATCH_SIZE = 100

_DIFF_FILE_RE = re.compile(r"^diff --git a/(.+?) b/(.+?)$", re.MULTILINE)
_HUNK_CTX_RE = re.compile(r"^@@ [^@]+ @@\s*(.+)$", re.MULTILINE)


def parse_diff_metadata(patch: str) -> tuple[list[str], list[str]]:
    """Extract unique modified file paths and hunk context headers from a unified diff."""
    files: list[str] = []
    for _, path_b in _DIFF_FILE_RE.findall(patch):
        if path_b not in files:
            files.append(path_b)

    symbols: list[str] = []
    for match in _HUNK_CTX_RE.findall(patch):
        header = match.strip()
        if header and header not in symbols:
            symbols.append(header)
    return files, symbols


def extract_first_hunk_edit(patch: str) -> tuple[str, str, str] | None:
    """Extract (path, old_snippet, new_snippet) from the first clean hunk of a single-file diff."""
    files, _ = parse_diff_metadata(patch)
    if len(files) != 1:
        return None
    path = files[0]

    lines = patch.splitlines()
    hunk_start = None
    for idx, line in enumerate(lines):
        if line.startswith("@@ "):
            hunk_start = idx + 1
            break
    if hunk_start is None:
        return None

    old_lines: list[str] = []
    new_lines: list[str] = []
    has_remove = False
    has_add = False
    for line in lines[hunk_start:]:
        if line.startswith("@@ ") or line.startswith("diff --git "):
            break
        if line.startswith("\\ No newline"):
            continue
        if line.startswith("-"):
            old_lines.append(line[1:])
            has_remove = True
        elif line.startswith("+"):
            new_lines.append(line[1:])
            has_add = True
        elif line.startswith(" "):
            old_lines.append(line[1:])
            new_lines.append(line[1:])

    if not (has_remove and has_add):
        return None
    old_snippet = "\n".join(old_lines)
    new_snippet = "\n".join(new_lines)
    if (
        not old_snippet.strip()
        or not new_snippet.strip()
        or old_snippet == new_snippet
        or len(old_snippet) > 1_500
        or len(new_snippet) > 1_500
    ):
        return None
    return path, old_snippet, new_snippet


def _parse_json_list(value) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [str(v) for v in parsed]
        except json.JSONDecodeError:
            pass
    return []


def _message_chars(messages: list[dict]) -> int:
    return sum(len(m.get("content", "")) for m in messages)


def collect_local_trajectories(runs_dir: Path) -> list[dict]:
    """Extract planner and critic training examples from resolved, critic-approved runs."""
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

        trace_path = result_path.parent / "trace.jsonl"
        if not trace_path.is_file():
            continue

        steps = []
        for line in trace_path.read_text().splitlines():
            if line.strip():
                try:
                    steps.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

        # First non-tool-call step is the planner turn.
        for step in steps:
            inp = step.get("input") or {}
            out = (step.get("output") or "").strip()
            if inp.get("role") == "user" and not step.get("tool_calls") and out:
                examples.append(
                    {
                        "source": "local_run",
                        "task_type": "planner",
                        "messages": [
                            {"role": "system", "content": prompts.PLANNER},
                            {"role": "user", "content": inp.get("content", "")},
                            {"role": "assistant", "content": out},
                        ],
                    }
                )
                break

        # Winning Coder edit tool calls (replace_in_file / write_file)
        for step in steps:
            inp = step.get("input") or {}
            tool_calls = step.get("tool_calls") or []
            edit_calls = [c for c in tool_calls if c.get("name") in {"replace_in_file", "write_file"}]
            if inp.get("role") == "user" and edit_calls:
                blocks = [
                    "<tool_call>\n" + json.dumps({"name": c["name"], "arguments": c.get("arguments", {})}) + "\n</tool_call>"
                    for c in edit_calls
                ]
                examples.append(
                    {
                        "source": "local_run",
                        "task_type": "coder_edit",
                        "messages": [
                            {"role": "system", "content": prompts.CODER},
                            {"role": "user", "content": inp.get("content", "")},
                            {"role": "assistant", "content": "\n".join(blocks)},
                        ],
                    }
                )
                break

        # Last step reviewing a Patch (git diff) that approved it is the critic turn.
        for step in reversed(steps):
            inp = step.get("input") or {}
            content = inp.get("content", "")
            out = (step.get("output") or "").strip()
            if inp.get("role") == "user" and "Patch (git diff):" in content and "APPROVE" in out.upper():
                examples.append(
                    {
                        "source": "local_run",
                        "task_type": "critic_approve",
                        "messages": [
                            {"role": "system", "content": prompts.CRITIC},
                            {"role": "user", "content": content},
                            {"role": "assistant", "content": "APPROVE"},
                        ],
                    }
                )
                break

    return examples


def _default_fetcher(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "devpilot-dataset/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_swebench_train(limit: int, fetcher: Callable[[str], dict] | None = None) -> list[dict]:
    """Fetch `limit` rows from `princeton-nlp/SWE-bench` (`train` split)."""
    if limit <= 0:
        return []
    fetch = fetcher or _default_fetcher
    rows: list[dict] = []
    offset = 0

    while len(rows) < limit:
        batch_len = min(MAX_BATCH_SIZE, limit - len(rows))
        query = urllib.parse.urlencode(
            {
                "dataset": SWEBENCH_DATASET,
                "config": "default",
                "split": "train",
                "offset": offset,
                "length": batch_len,
            }
        )
        payload = fetch(f"{HF_ROWS_URL}?{query}")
        batch = payload.get("rows") or []
        if not batch:
            break
        for entry in batch:
            rows.append(entry["row"] if "row" in entry else entry)
            if len(rows) >= limit:
                break
        offset += len(batch)
        total = payload.get("num_rows_total")
        if total is not None and offset >= total:
            break

    return rows


def build_swebench_examples(
    rows: list[dict],
    *,
    excluded_ids: set[str] | None = None,
    max_chars: int = 6_000,
) -> list[dict]:
    """Convert SWE-bench train rows into Planner and balanced Critic (APPROVE/REJECT) examples."""
    excluded = excluded_ids or set()
    valid: list[tuple[dict, str, str, list[str], list[str]]] = []

    for row in rows:
        iid = row.get("instance_id", "")
        if iid in excluded:
            continue
        issue = (row.get("problem_statement") or "").strip()
        patch = (row.get("patch") or "").strip()
        if not issue or not patch or len(patch) > 4_000:
            continue
        files, symbols = parse_diff_metadata(patch)
        if not files:
            continue
        valid.append((row, issue, patch, files, symbols))

    examples: list[dict] = []
    n_valid = len(valid)

    for i, (row, issue, patch, files, symbols) in enumerate(valid):
        repo = row.get("repo", "")
        fail_tests = _parse_json_list(row.get("FAIL_TO_PASS"))

        # 1. Planner / bug-localization example
        issue_snippet = issue[:2_500]
        planner_user = f"Issue:\n{issue_snippet}\n\nRepository: {repo}"
        if fail_tests:
            planner_user += "\n\nFailing tests:\n" + "\n".join(fail_tests[:10])

        sym_text = ", ".join(symbols[:4]) if symbols else "the relevant module functions"
        test_hint = fail_tests[0] if fail_tests else "the repository test suite"
        planner_assistant = (
            f"1. Files and functions: {', '.join(files[:5])} ({sym_text}).\n"
            f"2. Smallest change: update the logic in {files[0]} to address the reported behavior without unrelated edits.\n"
            f"3. Verification: run {test_hint} to confirm the fix passes."
        )
        planner_msgs = [
            {"role": "system", "content": prompts.PLANNER},
            {"role": "user", "content": planner_user},
            {"role": "assistant", "content": planner_assistant},
        ]
        if _message_chars(planner_msgs) <= max_chars:
            examples.append({"source": "swebench_train", "task_type": "planner", "messages": planner_msgs})

        # 1b. Coder tool-calling edit example (single-file hunk -> replace_in_file)
        hunk_edit = extract_first_hunk_edit(patch)
        if hunk_edit is not None:
            edit_path, old_snippet, new_snippet = hunk_edit
            coder_user = (
                f"Issue:\n{issue[:1_800]}\n\n"
                f"Relevant files (exact current contents):\n=== {edit_path} ===\n{old_snippet}"
            )
            tool_payload = json.dumps(
                {
                    "name": "replace_in_file",
                    "arguments": {"path": edit_path, "old": old_snippet, "new": new_snippet},
                }
            )
            coder_msgs = [
                {"role": "system", "content": prompts.CODER},
                {"role": "user", "content": coder_user},
                {"role": "assistant", "content": f"<tool_call>\n{tool_payload}\n</tool_call>"},
            ]
            if _message_chars(coder_msgs) <= max_chars:
                examples.append({"source": "swebench_train", "task_type": "coder_edit", "messages": coder_msgs})

        # 2. Critic APPROVE example (real gold patch)
        approve_user = f"Issue:\n{issue[:1_800]}\n\nPatch (git diff):\n{patch}"
        approve_msgs = [
            {"role": "system", "content": prompts.CRITIC},
            {"role": "user", "content": approve_user},
            {"role": "assistant", "content": "APPROVE"},
        ]
        if _message_chars(approve_msgs) <= max_chars:
            examples.append({"source": "swebench_train", "task_type": "critic_approve", "messages": approve_msgs})

        # 3. Critic REJECT example (test-only patch when present, else contrastive unrelated patch)
        test_patch = (row.get("test_patch") or "").strip()
        if test_patch and len(test_patch) <= 4_000:
            reject_user = f"Issue:\n{issue[:1_800]}\n\nPatch (git diff):\n{test_patch}"
            reject_msgs = [
                {"role": "system", "content": prompts.CRITIC},
                {"role": "user", "content": reject_user},
                {
                    "role": "assistant",
                    "content": "REJECT: Patch only modifies test files without fixing the underlying implementation.",
                },
            ]
            if _message_chars(reject_msgs) <= max_chars:
                examples.append({"source": "swebench_train", "task_type": "critic_reject", "messages": reject_msgs})
        elif n_valid >= 2:
            file_set = set(files)
            for offset in range(1, n_valid):
                _, _, other_patch, other_files, _ = valid[(i + offset) % n_valid]
                if not (file_set & set(other_files)):
                    reject_user = f"Issue:\n{issue[:1_800]}\n\nPatch (git diff):\n{other_patch}"
                    reject_msgs = [
                        {"role": "system", "content": prompts.CRITIC},
                        {"role": "user", "content": reject_user},
                        {
                            "role": "assistant",
                            "content": "REJECT: Patch modifies unrelated files and does not address the reported issue.",
                        },
                    ]
                    if _message_chars(reject_msgs) <= max_chars:
                        examples.append(
                            {"source": "swebench_train", "task_type": "critic_reject", "messages": reject_msgs}
                        )
                    break

    return examples


def _load_excluded_ids(paths: list[Path]) -> set[str]:
    excluded: set[str] = set()
    for path in paths:
        if not path.is_file():
            continue
        try:
            items = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for item in items:
            if isinstance(item, dict) and item.get("instance_id"):
                excluded.add(item["instance_id"])
    return excluded


def split_and_write(
    examples: list[dict],
    out_dir: Path,
    *,
    valid_ratio: float = 0.1,
    seed: int = 42,
) -> dict:
    """Deduplicate, shuffle, split into train/valid JSONL, and return dataset stats."""
    seen: set[str] = set()
    deduped: list[dict] = []
    for ex in examples:
        msgs = ex["messages"]
        key_text = msgs[0]["content"] + "\0" + msgs[1]["content"]
        digest = hashlib.sha256(key_text.encode("utf-8")).hexdigest()
        if digest not in seen:
            seen.add(digest)
            deduped.append(ex)

    rng = random.Random(seed)
    rng.shuffle(deduped)

    n = len(deduped)
    valid_count = max(1, int(round(n * valid_ratio))) if n >= 2 else 0
    valid_set = deduped[:valid_count]
    train_set = deduped[valid_count:]

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, subset in (("train.jsonl", train_set), ("valid.jsonl", valid_set)):
        with (out_dir / name).open("w") as f:
            for ex in subset:
                f.write(json.dumps({"messages": ex["messages"]}) + "\n")

    lengths = sorted(_message_chars(ex["messages"]) for ex in deduped)
    p50 = lengths[len(lengths) // 2] if lengths else 0
    p95 = lengths[int(len(lengths) * 0.95)] if lengths else 0
    return {
        "total": n,
        "train": len(train_set),
        "valid": len(valid_set),
        "by_source": dict(Counter(ex["source"] for ex in deduped)),
        "by_task_type": dict(Counter(ex["task_type"] for ex in deduped)),
        "chars_p50": p50,
        "chars_p95": p95,
        "chars_max": lengths[-1] if lengths else 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build train.jsonl and valid.jsonl for DevPilot fine-tuning.")
    parser.add_argument("--swebench-limit", type=int, default=400, help="Number of SWE-bench train rows to fetch")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"), help="Directory containing local DevPilot runs")
    parser.add_argument(
        "--exclude-eval",
        action="append",
        default=[],
        help="Eval JSON file(s) whose instance_ids must be excluded (auto-checks evals/swebench_lite_*.json)",
    )
    parser.add_argument("--out-dir", default=str(ROOT / "data"), help="Output directory for train.jsonl / valid.jsonl")
    parser.add_argument("--valid-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    eval_paths = [Path(p) for p in args.exclude_eval] + list((ROOT / "evals").glob("swebench_lite_*.json"))
    excluded = _load_excluded_ids(eval_paths)

    local_examples = collect_local_trajectories(Path(args.runs_dir))
    swe_rows = fetch_swebench_train(args.swebench_limit)
    swe_examples = build_swebench_examples(swe_rows, excluded_ids=excluded)

    stats = split_and_write(
        local_examples + swe_examples,
        Path(args.out_dir),
        valid_ratio=args.valid_ratio,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
