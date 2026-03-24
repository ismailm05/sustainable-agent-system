"""User profile agent backed by the MCP facade."""

from typing import Any, Dict

from mcp_server.server import mcp_normalize_user_profile


def user_profile_agent(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize a user-provided profile through MCP."""

    return mcp_normalize_user_profile(profile)
