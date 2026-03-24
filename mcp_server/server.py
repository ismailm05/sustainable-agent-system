"""MCP facade used by agents and orchestrator."""

from __future__ import annotations

from typing import Any, Dict

from mcp_server import tools


def mcp_normalize_user_profile(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Expose profile normalization through the MCP layer."""

    return tools.normalize_user_profile(profile)


def mcp_compute_footprint(profile: Dict[str, Any]) -> Dict[str, float]:
    """Expose footprint computation through the MCP layer."""

    return tools.compute_footprint(profile)


def mcp_get_knowledge(context: str, profile: Dict[str, Any] | None = None) -> str:
    """Expose RAG-backed knowledge retrieval through the MCP layer."""

    return tools.get_knowledge(context, profile=profile)


def mcp_collect_external_context(profile: Dict[str, Any], context: str) -> Dict[str, Any]:
    """Expose external tool aggregation through the MCP layer."""

    return tools.collect_external_context(profile, context)


def mcp_generate_recommendation(
    profile: Dict[str, Any],
    context: str,
    knowledge: str | None = None,
    external_data: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Expose recommendation generation through the MCP layer."""

    rag_context = None
    if knowledge:
        rag_context = [{"id": "agent-context", "content": knowledge, "distance": 0.0}]
    return tools.generate_recommendation(
        profile=profile,
        context=context,
        knowledge=rag_context,
        external_data=external_data,
    )


def mcp_policy_constraints(recommendation: Dict[str, Any]) -> Dict[str, str]:
    """Expose policy checks through the MCP layer."""

    return tools.policy_constraints(recommendation)


def mcp_log_decision(data: Dict[str, Any]) -> None:
    """Expose decision logging through the MCP layer."""

    tools.log_decision(data)


if __name__ == "__main__":
    print("MCP facade ready. Agents should call mcp_server.server functions.")
