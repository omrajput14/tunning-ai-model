"""File tools the agent uses to explore and edit a repository. All paths stay inside the workspace root."""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

IGNORED_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "node_modules",
    ".pytest_cache", ".mypy_cache", "dist", "build",
}
MAX_READ_CHARS = 20_000


def _validate_python_syntax(target: Path, content: str) -> None:
    if target.suffix != ".py":
        return
    try:
        ast.parse(content, filename=str(target))
    except SyntaxError as exc:
        raise ValueError(
            f"Python {type(exc).__name__} on line {exc.lineno}: {exc.msg}. "
            "File was not modified. Fix indentation or use write_file with the complete valid file."
        ) from None


def _preserve_line_indent(text: str, old: str, new: str) -> str:
    """When replacing a single indented line with multiple unindented lines, indent lines 2+ to match."""
    if "\n" in old or "\n" not in new:
        return new
    idx = text.index(old)
    line_start = text.rfind("\n", 0, idx) + 1
    prefix = text[line_start:idx]
    if not prefix or prefix.strip():
        return new
    lines = new.splitlines()
    rest = lines[1:]
    if any(line.strip() and not line.startswith(prefix) for line in rest):
        indented = [lines[0]] + [prefix + line if line.strip() else line for line in rest]
        return "\n".join(indented) + ("\n" if new.endswith("\n") else "")
    return new


class Workspace:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()

    def _resolve(self, rel: str) -> Path:
        path = (self.root / rel).resolve()
        if path != self.root and self.root not in path.parents:
            raise ValueError(f"path escapes the workspace: {rel}")
        return path

    def iter_files(self):
        for path in sorted(self.root.rglob("*")):
            rel_parts = path.relative_to(self.root).parts
            if path.is_file() and not any(part in IGNORED_DIRS for part in rel_parts):
                yield path

    def list_files(self, limit: int = 200) -> str:
        files = [str(p.relative_to(self.root)) for p in self.iter_files()]
        extra = f"\n... and {len(files) - limit} more" if len(files) > limit else ""
        return "\n".join(files[:limit]) + extra

    def read_file(self, path: str, start_line: int = 1, end_line: int | None = None) -> str:
        lines = self._resolve(path).read_text(errors="replace").splitlines()
        last = min(end_line or len(lines), len(lines))
        numbered = [f"{i:>5} | {lines[i - 1]}" for i in range(max(start_line, 1), last + 1)]
        text = "\n".join(numbered)
        if len(text) > MAX_READ_CHARS:
            return text[:MAX_READ_CHARS] + "\n... [truncated, read a smaller line range]"
        return text

    def search(self, pattern: str, max_hits: int = 50) -> str:
        regex = re.compile(pattern)
        hits = []
        for path in self.iter_files():
            try:
                text = path.read_text()
            except (UnicodeDecodeError, OSError):
                continue
            for n, line in enumerate(text.splitlines(), 1):
                if regex.search(line):
                    hits.append(f"{path.relative_to(self.root)}:{n}: {line.strip()}")
                    if len(hits) >= max_hits:
                        return "\n".join(hits) + "\n... [more matches omitted]"
        return "\n".join(hits) or "No matches."

    def write_file(self, path: str, content: str) -> str:
        target = self._resolve(path)
        _validate_python_syntax(target, content)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        return f"Wrote {len(content)} characters to {path}"

    def replace_in_file(self, path: str, old: str, new: str) -> str:
        target = self._resolve(path)
        text = target.read_text()
        count = text.count(old)
        if count == 0:
            raise ValueError("old text not found. Read the file again and copy the exact text, including indentation")
        if count > 1:
            raise ValueError(f"old text appears {count} times. Include more surrounding lines so it is unique")
        adjusted_new = _preserve_line_indent(text, old, new)
        updated = text.replace(old, adjusted_new, 1)
        _validate_python_syntax(target, updated)
        target.write_text(updated)
        return f"Replaced 1 occurrence in {path}"


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-c", "user.name=devpilot", "-c", "user.email=devpilot@localhost", *args],
        cwd=root, capture_output=True, text=True, check=True,
    )
    return result.stdout


def snapshot(root: str | Path) -> None:
    """Commit the starting state so the final patch can be computed with git diff."""
    root = Path(root)
    if not (root / ".git").exists():
        _git(root, "init", "-q")
    exclude = root / ".git" / "info" / "exclude"
    exclude.parent.mkdir(parents=True, exist_ok=True)
    exclude.write_text("__pycache__/\n.pytest_cache/\n*.pyc\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "--allow-empty", "-m", "devpilot baseline")


def workspace_diff(root: str | Path) -> str:
    root = Path(root)
    _git(root, "add", "-A")
    return _git(root, "diff", "--cached")
