"""Core MCP and local tool metadata models."""

from __future__ import annotations

import inspect
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, get_args, get_origin


ToolHandler = Callable[..., Any]


def _json_schema_type(annotation: Any) -> str:
    origin = get_origin(annotation)
    if origin is not None:
        args = [item for item in get_args(annotation) if item is not type(None)]
        if args:
            return _json_schema_type(args[0])
    if annotation in {int, float}:
        return "number"
    if annotation is bool:
        return "boolean"
    if annotation in {dict, Dict}:
        return "object"
    if annotation in {list, List}:
        return "array"
    return "string"


def infer_input_schema(handler: ToolHandler) -> Dict[str, Any]:
    """Infer a permissive JSON schema from a Python callable signature."""

    try:
        signature = inspect.signature(handler)
    except (TypeError, ValueError):
        return {
            "type": "object",
            "properties": {},
            "additionalProperties": True,
        }

    properties: Dict[str, Any] = {}
    required: List[str] = []
    additional_properties = False

    for name, parameter in signature.parameters.items():
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            additional_properties = True
            continue
        if parameter.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            continue
        properties[name] = {"type": _json_schema_type(parameter.annotation)}
        if parameter.default is inspect.Signature.empty:
            required.append(name)

    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": additional_properties,
    }


@dataclass
class MCPTool:
    """Registered tool exposed locally and through MCP."""

    name: str
    description: str
    handler: ToolHandler
    title: str | None = None
    input_schema: Dict[str, Any] = field(default_factory=dict)
    output_schema: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)

    def to_descriptor(self) -> Dict[str, Any]:
        """Return the internal descriptor consumable by agents."""

        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema or infer_input_schema(self.handler),
            "output_schema": self.output_schema,
            "tags": self.tags,
        }

    def to_mcp_descriptor(self) -> Dict[str, Any]:
        """Return an MCP-spec-aligned tool descriptor."""

        descriptor: Dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema or infer_input_schema(self.handler),
        }
        if self.title:
            descriptor["title"] = self.title
        if self.output_schema:
            descriptor["outputSchema"] = self.output_schema
        if self.tags:
            descriptor["annotations"] = {"tags": self.tags}
        return descriptor


@dataclass
class MCPResponse:
    """Structured response for tool calls."""

    tool_name: str
    success: bool
    payload: Dict[str, Any]
    error: str | None = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
