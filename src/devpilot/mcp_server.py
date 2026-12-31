"""MCP server exposing DevPilot's repository and test tools over stdio.

Run:  DEVPILOT_REPO=/path/to/repo devpilot-mcp
DevPilot's agent connects to this server over MCP stdio by default.
"""

from __future__ import annotations

import os

from mcp.server.mcpserver import MCPServer

from devpilot.config import DEFAULT_TEST_CMD, get_settings
from devpilot.tools.repo import Workspace
from devpilot.tools.sandbox import docker_available, run_tests as _run_tests

mcp = MCPServer("devpilot-repo", log_level="ERROR")
ws = Workspace(os.environ.get("DEVPILOT_REPO", "."))


@mcp.tool()
def list_files() -> str:
    """List all files in the repository."""
    return ws.list_files()


@mcp.tool()
def read_file(path: str, start_line: int = 1, end_line: int | None = None) -> str:
    """Read a file with line numbers. Use start_line/end_line for large files."""
    return ws.read_file(path, start_line, end_line)


@mcp.tool()
def search_code(pattern: str) -> str:
    """Search every file for a Python regular expression. Returns file:line: text."""
    return ws.search(pattern)


@mcp.tool()
def replace_in_file(path: str, old: str, new: str) -> str:
    """Replace one exact, unique snippet of text in a file. Preferred way to edit code."""
    return ws.replace_in_file(path, old, new)


@mcp.tool()
def write_file(path: str, content: str) -> str:
    """Create a file or overwrite it completely."""
    return ws.write_file(path, content)


@mcp.tool()
def run_tests() -> str:
    """Run the repository's test suite and return the output."""
    settings = get_settings()
    test_cmd = os.environ.get("DEVPILOT_TEST_CMD", DEFAULT_TEST_CMD)
    use_docker = settings.use_docker and docker_available()
    result = _run_tests(ws.root, test_cmd, use_docker=use_docker, image=settings.sandbox_image)
    return f"{'PASSED' if result.passed else 'FAILED'} (exit code {result.exit_code})\n{result.output}"


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
