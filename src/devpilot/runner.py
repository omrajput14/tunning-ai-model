"""Run the agent on one repository + issue. Used by the CLI and the eval harness."""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from datetime import datetime
from pathlib import Path

from devpilot.agent.graph import build_graph
from devpilot.agent.reflector import LessonStore, extract_lesson
from devpilot.config import DEFAULT_TEST_CMD, Settings, get_settings
from devpilot.llm import LLM
from devpilot.tools.mcp_client import MCPToolClient
from devpilot.tools.repo import IGNORED_DIRS, snapshot
from devpilot.tools.sandbox import docker_available


def solve(
    repo: str | Path,
    issue: str,
    *,
    test_cmd: str = DEFAULT_TEST_CMD,
    use_docker: bool | None = None,
    use_mcp: bool | None = None,
    lessons_path: str | Path | None = None,
    runs_dir: str | Path = "runs",
    settings: Settings | None = None,
    llm=None,
) -> dict:
    settings = settings or get_settings()
    if use_docker is None:
        use_docker = settings.use_docker
    if use_mcp is None:
        use_mcp = settings.use_mcp
    if lessons_path is None:
        env_lessons = os.getenv("DEVPILOT_LESSONS_FILE", "").strip()
        lessons_path = env_lessons or None
    if use_docker and not docker_available():
        print("Warning: Docker isn't running, so tests will run directly on this machine.")
        use_docker = False

    run_dir = Path(runs_dir) / f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    workdir = run_dir / "repo"
    shutil.copytree(repo, workdir, ignore=shutil.ignore_patterns(*(IGNORED_DIRS - {".git"})))
    snapshot(workdir)

    lesson_store = LessonStore(lessons_path) if lessons_path else None
    active_lessons = lesson_store.load() if lesson_store else []

    llm = llm or LLM(settings, trace_path=run_dir / "trace.jsonl")
    initial_state = {
        "issue": issue,
        "workdir": str(workdir),
        "test_cmd": test_cmd,
        "lessons": active_lessons,
    }
    started = time.perf_counter()
    if use_mcp:
        with MCPToolClient(
            workdir,
            test_cmd=test_cmd,
            use_docker=use_docker,
            image=settings.sandbox_image,
        ) as mcp_client:
            graph = build_graph(
                llm,
                use_docker=use_docker,
                image=settings.sandbox_image,
                max_attempts=settings.max_attempts,
                max_tool_steps=settings.max_tool_steps,
                tool_schemas=mcp_client.tool_schemas,
                dispatcher=mcp_client.call_tool,
            )
            final = graph.invoke(initial_state)
    else:
        graph = build_graph(
            llm,
            use_docker=use_docker,
            image=settings.sandbox_image,
            max_attempts=settings.max_attempts,
            max_tool_steps=settings.max_tool_steps,
        )
        final = graph.invoke(initial_state)

    learned_lesson = None
    if lesson_store is not None:
        try:
            learned_lesson = extract_lesson(
                llm,
                issue=issue,
                status=final["status"],
                diff=final.get("diff", ""),
                attempt_history=list(final.get("attempt_history") or []),
            )
            if learned_lesson:
                lesson_store.add(learned_lesson)
        except Exception:
            learned_lesson = None

    conversations = list(final.get("conversations") or [])
    if conversations:
        with (run_dir / "conversations.jsonl").open("w") as f:
            for conv in conversations:
                f.write(json.dumps(conv, default=str) + "\n")

    result = {
        "status": final["status"],
        "baseline_passed": final["baseline_passed"],
        "attempts": final["attempts"],
        "tool_steps": final["tool_steps"],
        "seconds": round(time.perf_counter() - started, 2),
        "usage": getattr(llm, "usage", {}),
        "model": settings.model,
        "sandbox": "docker" if use_docker else "local",
        "tools_transport": "mcp" if use_mcp else "in_process",
        "plan": final.get("plan", ""),
        "summary": final.get("coder_notes", ""),
        "critic_approved": final.get("critic_approved", False),
        "critic_feedback": final.get("critic_feedback", ""),
        "learned_lesson": learned_lesson,
        "run_dir": str(run_dir),
    }
    (run_dir / "patch.diff").write_text(final["diff"])
    (run_dir / "result.json").write_text(json.dumps(result, indent=2))
    return result
