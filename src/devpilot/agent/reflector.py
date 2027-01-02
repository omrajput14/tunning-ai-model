"""Harness2-inspired Experience Reflector and persistent lesson store.

After a task finishes, extracts a short, evidence-supported rule from the run trace and
stores it in a JSON file so future runs inherit learned harness guidance without changing weights.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REFLECTOR_PROMPT = """You are an engineering reflector reviewing a coding agent's completed run.
Given the issue, outcome (resolved/failed), attempt history, and git diff, extract AT MOST ONE concise, generalizable engineering lesson that would help the agent avoid mistakes or solve similar tasks faster in the future.

Rules:
- Keep it concrete and actionable (1-2 sentences, under 35 words).
- Do not mention specific file names from this single task unless it is a general pattern.
- If there is no generalizable lesson, reply exactly: NONE

Output format:
LESSON: <one concise reusable rule>
or
NONE"""


class LessonStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> list[str]:
        if not self.path.is_file():
            return []
        try:
            data = json.loads(self.path.read_text())
        except (OSError, json.JSONDecodeError):
            return []
        if isinstance(data, list):
            return [str(x).strip() for x in data if str(x).strip()]
        return []

    def add(self, lesson: str, *, max_lessons: int = 8) -> list[str]:
        cleaned = lesson.strip()
        if not cleaned:
            return self.load()
        lessons = self.load()
        lowered = {x.lower() for x in lessons}
        if cleaned.lower() not in lowered:
            lessons.append(cleaned)
            lessons = lessons[-max_lessons:]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(lessons, indent=2) + "\n")
        return lessons


def parse_lesson(text: str) -> str | None:
    stripped = text.strip()
    if not stripped or stripped.upper() == "NONE":
        return None
    for line in stripped.splitlines():
        clean = line.strip().strip("*` ")
        if clean.upper() == "NONE":
            return None
        if clean.upper().startswith("LESSON:"):
            body = re.sub(r"^LESSON\s*:\s*", "", clean, flags=re.IGNORECASE).strip()
            return body or None
    return None


def extract_lesson(
    llm,
    *,
    issue: str,
    status: str,
    diff: str,
    attempt_history: list[str],
) -> str | None:
    user = (
        f"Issue:\n{issue[:1_200]}\n\n"
        f"Outcome: {status}\n\n"
        f"Attempt history:\n" + ("\n".join(attempt_history) or "(none)") + "\n\n"
        f"Patch (git diff):\n{(diff or '(empty)')[:2_000]}"
    )
    reply = llm.chat([{"role": "system", "content": REFLECTOR_PROMPT}, {"role": "user", "content": user}])
    return parse_lesson(reply.content)


def format_lessons(lessons: list[str]) -> str:
    if not lessons:
        return ""
    return "\n".join(f"- {lesson}" for lesson in lessons)
