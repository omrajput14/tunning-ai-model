from pathlib import Path

import pytest

from devpilot.tools.repo import Workspace, snapshot, workspace_diff


@pytest.fixture
def ws(tmp_path: Path) -> Workspace:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("def add(a, b):\n    return a - b\n")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "junk.pyc").write_text("x")
    return Workspace(tmp_path)


def test_list_files_skips_ignored_dirs(ws):
    assert ws.list_files() == "pkg/a.py"


def test_read_file_has_line_numbers(ws):
    assert "    2 |     return a - b" in ws.read_file("pkg/a.py")


def test_search_finds_line(ws):
    assert ws.search(r"return a - b") == "pkg/a.py:2: return a - b"


def test_replace_requires_unique_match(ws):
    with pytest.raises(ValueError, match="not found"):
        ws.replace_in_file("pkg/a.py", "missing", "x")
    ws.replace_in_file("pkg/a.py", "a - b", "a + b")
    assert "a + b" in (ws.root / "pkg" / "a.py").read_text()


def test_paths_cannot_escape_workspace(ws):
    with pytest.raises(ValueError, match="escapes"):
        ws.read_file("../outside.txt")


def test_diff_after_snapshot(ws):
    snapshot(ws.root)
    ws.replace_in_file("pkg/a.py", "a - b", "a + b")
    diff = workspace_diff(ws.root)
    assert "-    return a - b" in diff and "+    return a + b" in diff
    assert "junk.pyc" not in diff
