"""Thin wrapper around any OpenAI-compatible chat API, with token counting and a JSONL trace."""

from __future__ import annotations

import json
import time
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


class LLM:
    def __init__(self, settings: Settings, trace_path: Path | None = None):
        self.client = OpenAI(base_url=settings.base_url, api_key=settings.api_key)
        self.model = settings.model
        self.trace_path = trace_path
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMReply:
        kwargs: dict = {"model": self.model, "messages": messages, "temperature": 0.2}
        if tools:
            kwargs["tools"] = tools

        started = time.perf_counter()
        resp = self.client.chat.completions.create(**kwargs)
        elapsed = time.perf_counter() - started

        msg = resp.choices[0].message
        calls = []
        for c in msg.tool_calls or []:
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_raw": c.function.arguments}
            calls.append(ToolCall(id=c.id, name=c.function.name, arguments=args))
        reply = LLMReply(content=msg.content or "", tool_calls=calls)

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
