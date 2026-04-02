"""Core MCP-style request and tool metadata models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List


ToolHandler = Callable[..., Any]


@dataclass
class MCPTool:
    """Registered local MCP-style tool."""

    name: str
    description: str
    handler: ToolHandler
    input_schema: Dict[str, Any] = field(default_factory=dict)
    output_schema: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)

    def to_descriptor(self) -> Dict[str, Any]:
        """Return a tool descriptor consumable by agents."""

        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
            "output_schema": self.output_schema,
            "tags": self.tags,
        }


@dataclass
class MCPResponse:
    """Structured response for tool calls."""

    tool_name: str
    success: bool
    payload: Dict[str, Any]
    error: str | None = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
