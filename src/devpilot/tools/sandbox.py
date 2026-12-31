"""Run a repository's tests, inside Docker by default."""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from devpilot.config import DEFAULT_TEST_CMD

SANDBOX_DIR = Path(__file__).resolve().parents[3] / "sandbox"
MAX_OUTPUT_CHARS = 8_000


@dataclass
class TestResult:
    __test__ = False  # tell pytest this is not a test class

    passed: bool
    exit_code: int
    output: str


def _tail(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return "... [truncated]\n" + text[-MAX_OUTPUT_CHARS:]


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    return subprocess.run(["docker", "info"], capture_output=True).returncode == 0


def ensure_image(image: str) -> None:
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode == 0:
        return
    print(f"Building sandbox image {image} (first run only)...")
    subprocess.run(["docker", "build", "-q", "-t", image, str(SANDBOX_DIR)], check=True)


def run_tests(
    workdir: str | Path,
    cmd: str = DEFAULT_TEST_CMD,
    *,
    use_docker: bool = True,
    image: str = "devpilot-sandbox:latest",
    timeout: int = 180,
) -> TestResult:
    workdir = str(Path(workdir).resolve())
    if use_docker:
        ensure_image(image)
        argv = [
            "docker", "run", "--rm",
            "--network", "none", "--memory", "1g", "--cpus", "1",
            "-v", f"{workdir}:/work", "-w", "/work",
            image, "sh", "-c", cmd,
        ]
    else:
        # Use the current interpreter so the local fallback finds pytest.
        if cmd.startswith("python "):
            cmd = f'"{sys.executable}" ' + cmd[len("python "):]
        argv = ["sh", "-c", cmd]

    try:
        proc = subprocess.run(argv, cwd=workdir, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return TestResult(passed=False, exit_code=-1, output=f"Tests timed out after {timeout}s")
    return TestResult(passed=proc.returncode == 0, exit_code=proc.returncode, output=_tail(proc.stdout + proc.stderr))
