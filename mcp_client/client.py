"""Simple local MCP client used by all agents."""

from __future__ import annotations

from typing import Any, Dict, List

from mcp_server.server import get_local_mcp_server


class LocalMCPClient:
    """Client wrapper for the local MCP-style server."""

    def __init__(self) -> None:
        self.server = get_local_mcp_server()

    def list_tools(self) -> List[Dict[str, Any]]:
        return self.server.list_tools()

    def call_tool(self, name: str, arguments: Dict[str, Any] | None = None) -> Dict[str, Any]:
        return self.server.call_tool(name, arguments or {}).to_dict()
