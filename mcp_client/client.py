"""Transport-backed MCP client used by agents and the pipeline controller."""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

from mcp_server.server import get_local_mcp_server


MCP_PROTOCOL_VERSION = "2025-06-18"


class _StdioMCPTransport:
    """Thin stdio JSON-RPC transport for the local MCP server process."""

    def __init__(self) -> None:
        project_root = Path(__file__).resolve().parent.parent
        self._lock = threading.Lock()
        self._next_id = 0
        self.process = subprocess.Popen(
            [sys.executable, "-m", "mcp_server.server", "--stdio"],
            cwd=str(project_root),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._initialize()

    def close(self) -> None:
        if self.process.poll() is not None:
            return
        if self.process.stdin:
            self.process.stdin.close()
        self.process.wait(timeout=5)

    def _write_message(self, payload: Dict[str, Any]) -> None:
        if not self.process.stdin:
            raise RuntimeError("MCP stdio server stdin is not available.")
        self.process.stdin.write(json.dumps(payload, separators=(",", ":"), ensure_ascii=True) + "\n")
        self.process.stdin.flush()

    def _read_message(self) -> Dict[str, Any]:
        if not self.process.stdout:
            raise RuntimeError("MCP stdio server stdout is not available.")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("MCP stdio server closed the connection unexpectedly.")
        return json.loads(line)

    def _request(self, method: str, params: Dict[str, Any] | None = None) -> Dict[str, Any]:
        with self._lock:
            self._next_id += 1
            request_id = self._next_id
            self._write_message(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "method": method,
                    "params": params or {},
                }
            )
            response = self._read_message()
        if "error" in response:
            raise RuntimeError(str(response["error"].get("message", "MCP request failed.")))
        return response.get("result", {})

    def _notify(self, method: str, params: Dict[str, Any] | None = None) -> None:
        with self._lock:
            self._write_message(
                {
                    "jsonrpc": "2.0",
                    "method": method,
                    "params": params or {},
                }
            )

    def _initialize(self) -> None:
        self._request(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {
                    "name": "agentic-sustainability-assistant-internal-client",
                    "version": "1.0.0",
                },
            },
        )
        self._notify("notifications/initialized")

    def list_tools(self) -> List[Dict[str, Any]]:
        result = self._request("tools/list", {})
        tools: List[Dict[str, Any]] = []
        for tool in result.get("tools", []):
            tools.append(
                {
                    "name": tool.get("name", ""),
                    "description": tool.get("description", ""),
                    "input_schema": tool.get("inputSchema", {}),
                    "output_schema": tool.get("outputSchema", {}),
                    "tags": (tool.get("annotations") or {}).get("tags", []),
                }
            )
        return tools

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        result = self._request("tools/call", {"name": name, "arguments": arguments})
        if result.get("isError"):
            content = result.get("content", [])
            message = ""
            if content:
                message = str(content[0].get("text", ""))
            return {
                "tool_name": name,
                "success": False,
                "payload": {},
                "error": message or f"Tool {name} failed.",
            }
        payload = result.get("structuredContent", {})
        if not isinstance(payload, dict):
            payload = {"result": payload}
        return {
            "tool_name": name,
            "success": True,
            "payload": payload,
            "error": None,
        }


@lru_cache(maxsize=1)
def _get_stdio_transport() -> _StdioMCPTransport:
    transport = _StdioMCPTransport()
    atexit.register(transport.close)
    return transport


class LocalMCPClient:
    """Client wrapper for either local or real stdio MCP transports."""

    def __init__(self) -> None:
        self.transport_mode = os.getenv("MCP_TRANSPORT", "stdio").strip().lower() or "stdio"
        self.server = None
        self.transport = None
        if self.transport_mode == "local":
            self.server = get_local_mcp_server()
        else:
            self.transport = _get_stdio_transport()

    def list_tools(self) -> List[Dict[str, Any]]:
        if self.server is not None:
            return self.server.list_tools()
        if self.transport is None:
            raise RuntimeError("MCP transport is not initialized.")
        return self.transport.list_tools()

    def call_tool(self, name: str, arguments: Dict[str, Any] | None = None) -> Dict[str, Any]:
        if self.server is not None:
            return self.server.call_tool(name, arguments or {}).to_dict()
        if self.transport is None:
            raise RuntimeError("MCP transport is not initialized.")
        return self.transport.call_tool(name, arguments or {})
