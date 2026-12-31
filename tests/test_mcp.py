"""Integration tests for DevPilot's MCP server + stdio client."""

import shutil
from pathlib import Path

from devpilot.tools.mcp_client import MCPToolClient

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "buggy_stats"


def test_mcp_client_discovers_and_runs_all_tools(tmp_path):
    repo = tmp_path / "repo"
    shutil.copytree(EXAMPLE, repo)

    with MCPToolClient(repo, use_docker=False) as client:
        names = {t["function"]["name"] for t in client.tool_schemas}
        assert names == {
            "list_files",
            "read_file",
            "search_code",
            "replace_in_file",
            "write_file",
            "run_tests",
        }

        assert "stats.py" in client.call_tool("list_files", {})
        assert "len(values) - 1" in client.call_tool("read_file", {"path": "stats.py"})
        assert "stats.py:" in client.call_tool("search_code", {"pattern": r"def mean"})

        before = client.call_tool("run_tests", {})
        assert before.startswith("FAILED")

        edit_msg = client.call_tool(
            "replace_in_file",
            {"path": "stats.py", "old": "(len(values) - 1)", "new": "len(values)"},
        )
        assert "Replaced 1 occurrence" in edit_msg

        after = client.call_tool("run_tests", {})
        assert after.startswith("PASSED")

        # Tool errors should return real error messages without crashing the session.
        err = client.call_tool("read_file", {"path": "../outside.txt"})
        assert err.startswith("Error:")
        assert "escapes" in err

        bad_edit = client.call_tool(
            "replace_in_file",
            {"path": "stats.py", "old": "nonexistent snippet", "new": "x"},
        )
        assert bad_edit.startswith("Error: ValueError: old text not found")
        assert "stats.py" in client.call_tool("list_files", {})
