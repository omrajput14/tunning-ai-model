"""Tool schemas (OpenAI function-calling format) and the dispatcher that executes them."""

from __future__ import annotations

from typing import Callable

from devpilot.tools.repo import Workspace
from devpilot.tools.sandbox import TestResult


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


_PATH = {"type": "string", "description": "File path relative to the repository root"}

TOOL_SCHEMAS = [
    _fn("list_files", "List all files in the repository.", {}, []),
    _fn(
        "read_file",
        "Read a file with line numbers. Use start_line/end_line for large files.",
        {"path": _PATH, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
        ["path"],
    ),
    _fn(
        "search_code",
        "Search every file for a Python regular expression. Returns file:line: text.",
        {"pattern": {"type": "string"}},
        ["pattern"],
    ),
    _fn(
        "replace_in_file",
        "Replace one exact, unique snippet of text in a file. Preferred way to edit code.",
        {"path": _PATH, "old": {"type": "string"}, "new": {"type": "string"}},
        ["path", "old", "new"],
    ),
    _fn(
        "write_file",
        "Create a file or overwrite it completely.",
        {"path": _PATH, "content": {"type": "string"}},
        ["path", "content"],
    ),
    _fn("run_tests", "Run the repository's test suite and return the output.", {}, []),
]


def make_dispatcher(ws: Workspace, test_runner: Callable[[], TestResult]) -> Callable[[str, dict], str]:
    def dispatch(name: str, args: dict) -> str:
        try:
            if name == "list_files":
                return ws.list_files()
            if name == "read_file":
                return ws.read_file(args["path"], args.get("start_line", 1), args.get("end_line"))
            if name == "search_code":
                return ws.search(args["pattern"])
            if name == "replace_in_file":
                return ws.replace_in_file(args["path"], args["old"], args["new"])
            if name == "write_file":
                return ws.write_file(args["path"], args["content"])
            if name == "run_tests":
                result = test_runner()
                status = "PASSED" if result.passed else "FAILED"
                return f"{status} (exit code {result.exit_code})\n{result.output}"
            return f"Error: unknown tool '{name}'"
        except Exception as exc:  # the model sees the error and can retry
            return f"Error: {type(exc).__name__}: {exc}"

    return dispatch
