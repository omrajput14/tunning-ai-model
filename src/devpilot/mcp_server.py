"""MCP server exposing DevPilot's repository tools to any MCP client.

Run:  DEVPILOT_REPO=/path/to/repo devpilot-mcp
The agent calls these tools in-process for now. In week 3-5 it switches to calling them over MCP.
"""

from __future__ import annotations

import os

from mcp.server.mcpserver import MCPServer

from devpilot.config import DEFAULT_TEST_CMD, get_settings
from devpilot.tools.repo import Workspace
from devpilot.tools.sandbox import docker_available, run_tests as _run_tests

mcp = MCPServer("devpilot-repo")
ws = Workspace(os.environ.get("DEVPILOT_REPO", "."))


@mcp.tool()
def list_files() -> str:
    """List all files in the repository."""
    return ws.list_files()


@mcp.tool()
def read_file(path: str, start_line: int = 1, end_line: int | None = None) -> str:
    """Read a file with line numbers."""
    return ws.read_file(path, start_line, end_line)


@mcp.tool()
def search_code(pattern: str) -> str:
    """Search every file for a Python regular expression."""
    return ws.search(pattern)


@mcp.tool()
def run_tests(test_cmd: str = DEFAULT_TEST_CMD) -> str:
    """Run the repository's tests (in Docker when available)."""
    settings = get_settings()
    use_docker = settings.use_docker and docker_available()
    result = _run_tests(ws.root, test_cmd, use_docker=use_docker, image=settings.sandbox_image)
    return f"{'PASSED' if result.passed else 'FAILED'} (exit code {result.exit_code})\n{result.output}"


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
