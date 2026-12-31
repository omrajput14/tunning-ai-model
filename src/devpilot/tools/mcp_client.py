"""Synchronous MCP stdio client wrapping devpilot.mcp_server for the LangGraph agent."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from devpilot.config import DEFAULT_TEST_CMD


def _mcp_tool_to_openai_schema(tool) -> dict:
    schema = dict(tool.input_schema or {"type": "object", "properties": {}})
    schema.pop("$schema", None)
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": schema,
        },
    }


class MCPToolClient:
    """Keeps one devpilot.mcp_server stdio subprocess open for the duration of a run."""

    def __init__(
        self,
        workdir: str | Path,
        *,
        test_cmd: str = DEFAULT_TEST_CMD,
        use_docker: bool = True,
        image: str = "devpilot-sandbox:latest",
    ):
        self.workdir = str(Path(workdir).resolve())
        self.test_cmd = test_cmd
        self.use_docker = use_docker
        self.image = image
        self.tool_schemas: list[dict] = []

        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None

    def _run_loop(self) -> None:
        assert self._loop is not None
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()
        self._loop.close()

    async def _connect(self) -> list[dict]:
        env = {
            **os.environ,
            "DEVPILOT_REPO": self.workdir,
            "DEVPILOT_TEST_CMD": self.test_cmd,
            "DEVPILOT_USE_DOCKER": "1" if self.use_docker else "0",
            "DEVPILOT_SANDBOX_IMAGE": self.image,
        }
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "devpilot.mcp_server"],
            env=env,
        )
        stack = AsyncExitStack()
        try:
            read_stream, write_stream = await stack.enter_async_context(stdio_client(params))
            session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
            await session.initialize()
            listed = await session.list_tools()
        except Exception:
            await stack.aclose()
            raise
        self._stack = stack
        self._session = session
        return [_mcp_tool_to_openai_schema(t) for t in listed.tools]

    async def _disconnect(self) -> None:
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None
            self._session = None

    async def _call(self, name: str, arguments: dict) -> str:
        assert self._session is not None
        result = await self._session.call_tool(name, arguments)
        parts = [c.text for c in result.content if hasattr(c, "text") and c.text is not None]
        text = "\n".join(parts)
        if result.is_error and not text.startswith("Error:"):
            return f"Error: {text}"
        return text

    def __enter__(self) -> MCPToolClient:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, name="devpilot-mcp-client", daemon=True)
        self._thread.start()
        try:
            self.tool_schemas = asyncio.run_coroutine_threadsafe(self._connect(), self._loop).result(timeout=30)
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._loop is not None and self._loop.is_running():
            try:
                asyncio.run_coroutine_threadsafe(self._disconnect(), self._loop).result(timeout=10)
            except Exception:
                pass
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        self._loop = None

    def call_tool(self, name: str, arguments: dict | None = None) -> str:
        if self._loop is None or self._session is None:
            return "Error: MCP client is not connected"
        try:
            return asyncio.run_coroutine_threadsafe(
                self._call(name, arguments or {}), self._loop
            ).result(timeout=240)
        except Exception as exc:
            return f"Error: {type(exc).__name__}: {exc}"
