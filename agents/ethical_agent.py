"""Ethical agent backed by the MCP facade."""

from typing import Any, Dict

from mcp_server.server import mcp_policy_constraints


def ethical_agent(recommendation: Dict[str, Any]) -> Dict[str, str]:
    """Validate a recommendation against ethical constraints through MCP."""

    return mcp_policy_constraints(recommendation)

