"""Knowledge agent backed by the MCP facade and RAG retrieval."""

from typing import Any, Dict

from mcp_server.server import mcp_get_knowledge


def knowledge_agent(context: str, profile: Dict[str, Any] | None = None) -> str:
    """Retrieve contextual sustainability knowledge through MCP."""

    return mcp_get_knowledge(context, profile=profile)

