"""Tool registry for both the local and MCP stdio server paths."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from mcp_server.models import MCPResponse, MCPTool


class MCPToolRegistry:
    """Register, describe, and invoke tools from one shared namespace."""

    def __init__(self) -> None:
        self._tools: Dict[str, MCPTool] = {}

    def register(self, tool: MCPTool) -> None:
        self._tools[tool.name] = tool

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    def list_tools(self) -> List[Dict[str, Any]]:
        return [tool.to_descriptor() for tool in self._tools.values()]

    def list_mcp_tools(self, cursor: str | None = None) -> Dict[str, Any]:
        del cursor
        return {
            "tools": [tool.to_mcp_descriptor() for tool in self._tools.values()],
            "nextCursor": None,
        }

    def call_tool(self, name: str, arguments: Dict[str, Any] | None = None) -> MCPResponse:
        arguments = arguments or {}
        tool = self._tools.get(name)
        if tool is None:
            return MCPResponse(
                tool_name=name,
                success=False,
                payload={},
                error=f"Unknown tool '{name}'. You MUST use a tool name EXACTLY from the provided list.",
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

    def call_tool_mcp(self, name: str, arguments: Dict[str, Any] | None = None) -> Dict[str, Any]:
        """Return a spec-aligned MCP tools/call result object."""

        if not self.has_tool(name):
            raise KeyError(name)

        response = self.call_tool(name, arguments or {})
        if response.success:
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(response.payload, ensure_ascii=True),
                    }
                ],
                "structuredContent": response.payload,
                "isError": False,
            }

        return {
            "content": [
                {
                    "type": "text",
                    "text": response.error or f"Tool {name} failed.",
                }
            ],
            "isError": True,
        }
