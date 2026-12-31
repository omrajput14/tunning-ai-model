"""Settings loaded from environment variables (and a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

DEFAULT_TEST_CMD = "python -m pytest -q -p no:cacheprovider"


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    model: str
    use_docker: bool
    use_mcp: bool
    max_attempts: int
    max_tool_steps: int
    sandbox_image: str


def get_settings() -> Settings:
    load_dotenv()
    return Settings(
        base_url=os.getenv("DEVPILOT_BASE_URL", "http://localhost:11434/v1"),
        api_key=os.getenv("DEVPILOT_API_KEY", "not-needed"),
        model=os.getenv("DEVPILOT_MODEL", "qwen2.5-coder:7b"),
        use_docker=os.getenv("DEVPILOT_USE_DOCKER", "1") == "1",
        use_mcp=os.getenv("DEVPILOT_USE_MCP", "1") == "1",
        max_attempts=int(os.getenv("DEVPILOT_MAX_ATTEMPTS", "3")),
        max_tool_steps=int(os.getenv("DEVPILOT_MAX_TOOL_STEPS", "15")),
        sandbox_image=os.getenv("DEVPILOT_SANDBOX_IMAGE", "devpilot-sandbox:latest"),
    )
