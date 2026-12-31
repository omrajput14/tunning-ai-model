import shutil
from pathlib import Path

import pytest

from devpilot.tools.sandbox import docker_available, run_tests

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "buggy_stats"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    dest = tmp_path / "repo"
    shutil.copytree(EXAMPLE, dest)
    return dest


def _fix(repo: Path) -> None:
    path = repo / "stats.py"
    path.write_text(path.read_text().replace("(len(values) - 1)", "len(values)"))


def test_local_sandbox_detects_failure_then_success(repo):
    assert not run_tests(repo, use_docker=False).passed
    _fix(repo)
    result = run_tests(repo, use_docker=False)
    assert result.passed, result.output


@pytest.mark.skipif(not docker_available(), reason="Docker is not running")
def test_docker_sandbox(repo):
    assert not run_tests(repo, use_docker=True).passed
    _fix(repo)
    result = run_tests(repo, use_docker=True)
    assert result.passed, result.output
