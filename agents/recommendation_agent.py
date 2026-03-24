"""Recommendation agent that delegates reasoning to the MCP facade."""

from typing import Any, Dict

from mcp_server.server import mcp_collect_external_context, mcp_generate_recommendation


def recommendation_agent(
    profile: Dict[str, Any],
    footprint: Dict[str, float],
    knowledge: str,
    context: str,
) -> Dict[str, Any]:
    """Generate a sustainable recommendation through MCP."""

    external_data = mcp_collect_external_context(profile, context)
    recommendation = mcp_generate_recommendation(
        profile=profile,
        context=context,
        knowledge=knowledge,
        external_data=external_data,
    )
    recommendation["footprint"] = footprint
    return recommendation

