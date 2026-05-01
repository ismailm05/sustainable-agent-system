"""Minimal stdio MCP protocol adapter over the shared tool registry."""

from __future__ import annotations

import json
import logging
import sys
from typing import Any, Dict, Protocol, TextIO


LOGGER = logging.getLogger(__name__)
MCP_PROTOCOL_VERSION = "2025-06-18"


class MCPServerLike(Protocol):
    registry: Any

    def list_tools_mcp(self, cursor: str | None = None) -> Dict[str, Any]:
        ...

    def call_tool_mcp(self, name: str, arguments: Dict[str, Any] | None = None) -> Dict[str, Any]:
        ...


class StdioMCPProtocolServer:
    """Expose the local registry as a newline-delimited MCP stdio server."""

    def __init__(self, server: MCPServerLike) -> None:
        self.server = server
        self.initialized = False

    def _success(self, request_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def _error(self, request_id: Any, code: int, message: str, data: Dict[str, Any] | None = None) -> Dict[str, Any]:
        error: Dict[str, Any] = {"code": code, "message": message}
        if data:
            error["data"] = data
        return {"jsonrpc": "2.0", "id": request_id, "error": error}

    def handle_message(self, message: Dict[str, Any]) -> Dict[str, Any] | None:
        """Handle one MCP JSON-RPC message."""

        request_id = message.get("id")
        method = message.get("method")
        params = message.get("params", {}) or {}

        if message.get("jsonrpc") != "2.0":
            return self._error(request_id, -32600, "Invalid Request")
        if not isinstance(method, str):
            return self._error(request_id, -32600, "Invalid Request")
        if not isinstance(params, dict):
            return self._error(request_id, -32602, "Invalid params")

        if method == "initialize":
            requested_version = params.get("protocolVersion")
            if requested_version and requested_version != MCP_PROTOCOL_VERSION:
                return self._error(
                    request_id,
                    -32602,
                    "Unsupported protocol version",
                    {"supported": [MCP_PROTOCOL_VERSION], "requested": requested_version},
                )
            return self._success(
                request_id,
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": "agentic-sustainability-assistant",
                        "version": "1.0.0",
                    },
                    "instructions": (
                        "This server exposes real external evidence tools, trusted retrieval, "
                        "persistent memory, and audit logging backed by the local registry."
                    ),
                },
            )

        if method == "notifications/initialized":
            self.initialized = True
            return None

        if not self.initialized and method != "ping":
            return self._error(request_id, -32002, "Server not initialized")

        if method == "ping":
            return self._success(request_id, {})

        if method == "tools/list":
            return self._success(request_id, self.server.list_tools_mcp(cursor=params.get("cursor")))

        if method == "tools/call":
            name = params.get("name")
            arguments = params.get("arguments", {}) or {}
            if not isinstance(name, str) or not name.strip():
                return self._error(request_id, -32602, "Invalid params", {"missing": "name"})
            if not isinstance(arguments, dict):
                return self._error(request_id, -32602, "Invalid params", {"invalid": "arguments"})
            if not self.server.registry.has_tool(name):
                return self._error(request_id, -32602, f"Unknown tool: {name}")
            return self._success(request_id, self.server.call_tool_mcp(name, arguments))

        return self._error(request_id, -32601, f"Method not found: {method}")

    def run(self, input_stream: TextIO = sys.stdin, output_stream: TextIO = sys.stdout) -> None:
        """Run the MCP stdio loop until EOF."""

        for raw_line in input_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                response = self._error(None, -32700, "Parse error")
            else:
                response = self.handle_message(message)

            if response is None:
                continue

            output_stream.write(json.dumps(response, separators=(",", ":"), ensure_ascii=True) + "\n")
            output_stream.flush()

        LOGGER.debug("MCP stdio server reached EOF and is shutting down.")
