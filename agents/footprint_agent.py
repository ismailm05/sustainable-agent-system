"""Footprint agent backed by the MCP facade."""

from typing import Any, Dict

from mcp_server.server import mcp_compute_footprint


def footprint_agent(profile: Dict[str, Any]) -> Dict[str, float]:
    """Compute the carbon footprint for a given user profile through MCP."""

    return mcp_compute_footprint(profile)

