"""Tool registry for the local MCP-style server."""

from __future__ import annotations

from typing import Any, Dict, List

from mcp_server.models import MCPResponse, MCPTool


class MCPToolRegistry:
    """Register, describe, and invoke tools from one shared namespace."""

    def __init__(self) -> None:
        self._tools: Dict[str, MCPTool] = {}

    def register(self, tool: MCPTool) -> None:
        self._tools[tool.name] = tool

    def list_tools(self) -> List[Dict[str, Any]]:
        return [tool.to_descriptor() for tool in self._tools.values()]

    def call_tool(self, name: str, arguments: Dict[str, Any] | None = None) -> MCPResponse:
        arguments = arguments or {}
        tool = self._tools.get(name)
        if tool is None:
            return MCPResponse(
                tool_name=name,
                success=False,
                payload={},
                error=f"Unknown tool '{name}'.",
            )
        try:
            result = tool.handler(**arguments)
            payload = result if isinstance(result, dict) else {"result": result}
            return MCPResponse(tool_name=name, success=True, payload=payload)
        except Exception as exc:
            return MCPResponse(
                tool_name=name,
                success=False,
                payload={},
                error=str(exc),
            )
