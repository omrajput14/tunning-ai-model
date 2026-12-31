"""Thin wrapper around any OpenAI-compatible chat API, with token counting and a JSONL trace."""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from openai import OpenAI

from devpilot.config import Settings


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMReply:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)

    def as_message(self) -> dict:
        """Convert back to the OpenAI message format so it can go into the next request."""
        msg: dict = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                }
                for c in self.tool_calls
            ]
        return msg


_TOOL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
_CHAT_MARKER_RE = re.compile(r"<\|im_(?:start|end)\|>")


def parse_fallback_tool_calls(content: str, allowed_names: set[str]) -> tuple[str, list[ToolCall]]:
    """Extract JSON tool calls from assistant text when a local server doesn't populate tool_calls."""
    matches = list(_TOOL_TAG_RE.finditer(content))
    if not matches:
        matches = list(_FENCED_JSON_RE.finditer(content))

    candidates: list[tuple[int, int, str]] = [(m.start(), m.end(), m.group(1)) for m in matches]
    if not candidates:
        stripped = _CHAT_MARKER_RE.sub("", content).strip()
        if stripped.startswith("```json"):
            stripped = stripped[len("```json"):].strip()
        elif stripped.startswith("```"):
            stripped = stripped[len("```"):].strip()
        if stripped.endswith("```"):
            stripped = stripped[:-len("```")].strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            candidates = [(0, len(content), stripped)]

    calls: list[ToolCall] = []
    matched_spans: list[tuple[int, int]] = []
    for start, end, raw in candidates:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        items = payload if isinstance(payload, list) else [payload]
        found_here = False
        for item in items:
            if not isinstance(item, dict) or item.get("name") not in allowed_names:
                continue
            args = item.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    continue
            if not isinstance(args, dict):
                continue
            calls.append(ToolCall(id=f"fallback_{uuid.uuid4().hex[:8]}", name=item["name"], arguments=args))
            found_here = True
        if found_here:
            matched_spans.append((start, end))

    if not calls:
        return content, []

    cleaned = content
    for start, end in reversed(matched_spans):
        cleaned = cleaned[:start] + cleaned[end:]
    return cleaned.strip(), calls


class LLM:
    def __init__(self, settings: Settings, trace_path: Path | None = None):
        self.client = OpenAI(base_url=settings.base_url, api_key=settings.api_key)
        self.model = settings.model
        self.trace_path = trace_path
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMReply:
        kwargs: dict = {"model": self.model, "messages": messages, "temperature": 0.2, "max_tokens": 2048}
        if tools:
            kwargs["tools"] = tools

        started = time.perf_counter()
        resp = self.client.chat.completions.create(**kwargs)
        elapsed = time.perf_counter() - started

        msg = resp.choices[0].message
        content = msg.content or ""
        calls = []
        for c in msg.tool_calls or []:
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_raw": c.function.arguments}
            calls.append(ToolCall(id=c.id, name=c.function.name, arguments=args))
        if not calls and tools and content:
            allowed = {t["function"]["name"] for t in tools if t.get("type") == "function"}
            content, calls = parse_fallback_tool_calls(content, allowed)
        reply = LLMReply(content=content, tool_calls=calls)

        self.usage["calls"] += 1
        self.usage["seconds"] = round(self.usage["seconds"] + elapsed, 2)
        if resp.usage:
            self.usage["prompt_tokens"] += resp.usage.prompt_tokens or 0
            self.usage["completion_tokens"] += resp.usage.completion_tokens or 0
        self._trace(messages[-1], reply, elapsed)
        return reply

    def _trace(self, last_input: dict, reply: LLMReply, elapsed: float) -> None:
        if not self.trace_path:
            return
        record = {
            "ts": time.time(),
            "seconds": round(elapsed, 2),
            "input": last_input,
            "output": reply.content,
            "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in reply.tool_calls],
        }
        with self.trace_path.open("a") as f:
            f.write(json.dumps(record, default=str) + "\n")
