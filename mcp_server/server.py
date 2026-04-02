"""Local MCP-style server exposing one shared tool space to all agents."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict

from mcp_server.models import MCPResponse, MCPTool
from mcp_server.registry import MCPToolRegistry
from mcp_server import tools


class LocalMCPServer:
    """Thin local server abstraction mirroring core MCP concepts."""

    def __init__(self, registry: MCPToolRegistry | None = None) -> None:
        self.registry = registry or build_default_registry()

    def list_tools(self) -> list[Dict[str, Any]]:
        return self.registry.list_tools()

    def call_tool(self, name: str, arguments: Dict[str, Any] | None = None) -> MCPResponse:
        return self.registry.call_tool(name, arguments or {})


def build_default_registry() -> MCPToolRegistry:
    """Register the default sustainability tools."""

    registry = MCPToolRegistry()
    registrations = [
        MCPTool(
            name="normalize_user_profile",
            description="Validate and normalize a user profile into the internal schema.",
            handler=tools.normalize_user_profile,
            tags=["profile", "validation"],
        ),
        MCPTool(
            name="compute_footprint",
            description="Estimate the user's transport, digital, and energy footprint.",
            handler=tools.compute_footprint,
            tags=["scoring", "footprint"],
        ),
        MCPTool(
            name="compute_sustainability_score",
            description="Compute a sustainability score for a proposed activity or recommendation action.",
            handler=tools.compute_sustainability_score,
            tags=["scoring", "sustainability"],
        ),
        MCPTool(
            name="geocode_location",
            description="Resolve a place name into coordinates and country metadata using online geocoding with local fallbacks.",
            handler=tools.geocode_location,
            tags=["location", "external"],
        ),
        MCPTool(
            name="collect_external_context",
            description="Get local weather and transport context filtered for recommendation needs.",
            handler=tools.collect_external_context,
            tags=["weather", "transport", "context"],
        ),
        MCPTool(
            name="get_knowledge_chunks",
            description="Retrieve sustainability knowledge snippets and source ids for RAG grounding.",
            handler=tools.get_knowledge_chunks,
            tags=["rag", "knowledge"],
        ),
        MCPTool(
            name="retrieve_knowledge",
            description="Retrieve context-filtered sustainability knowledge only, without drafting or refining a recommendation.",
            handler=tools.retrieve_knowledge,
            tags=["rag", "knowledge"],
        ),
        MCPTool(
            name="get_public_web_summary",
            description="Fetch a short public web summary for a sustainability topic, with local fallbacks when offline.",
            handler=tools.get_public_web_summary,
            tags=["web", "knowledge", "external"],
        ),
        MCPTool(
            name="evaluate_options",
            description="Evaluate candidate sustainability actions from the available evidence without drafting the final recommendation text.",
            handler=tools.evaluate_options,
            tags=["recommendation", "analysis"],
        ),
        MCPTool(
            name="generate_draft",
            description="Turn an already-selected sustainability option into a structured recommendation draft.",
            handler=tools.generate_draft,
            tags=["recommendation", "drafting", "llm"],
        ),
        MCPTool(
            name="refine_recommendation",
            description="Finalize and enrich a recommendation draft with deterministic safety checks, scoring, and metadata.",
            handler=tools.refine_recommendation,
            tags=["recommendation", "revision", "validation"],
        ),
        MCPTool(
            name="estimate_co2_savings",
            description="Estimate weekly CO2 savings for a proposed behaviour change with explicit assumptions.",
            handler=tools.estimate_co2_savings,
            tags=["co2", "estimation"],
        ),
        MCPTool(
            name="estimate_cost_impact",
            description="Estimate likely monthly budget and comfort tradeoffs for a recommendation.",
            handler=tools.estimate_cost_impact,
            tags=["cost", "tradeoff"],
        ),
        MCPTool(
            name="assess_ethics",
            description="Check a recommendation for autonomy, accessibility, realism, context leakage, and explanation quality.",
            handler=tools.assess_ethics,
            tags=["ethics", "validation"],
        ),
        MCPTool(
            name="llm_assess_ethics",
            description="Use the LLM directly to critique a recommendation for ethics, accessibility, realism, and proportionality.",
            handler=tools.llm_assess_ethics,
            tags=["ethics", "llm"],
        ),
        MCPTool(
            name="revise_recommendation",
            description="Apply safe deterministic corrections when ethical review finds issues.",
            handler=tools.revise_recommendation,
            tags=["ethics", "revision"],
        ),
        MCPTool(
            name="get_user_memory",
            description="Load recent recommendation memory to avoid repetitive advice.",
            handler=tools.get_user_memory,
            tags=["memory"],
        ),
        MCPTool(
            name="retrieve_user_memory",
            description="Load persistent user memory for personalization and continuity across sessions.",
            handler=tools.retrieve_user_memory,
            tags=["memory"],
        ),
        MCPTool(
            name="adapt_recommendation_with_memory",
            description="Revise a recommendation when recent memory shows the same advice was already given repeatedly.",
            handler=tools.adapt_recommendation_with_memory,
            tags=["memory", "revision"],
        ),
        MCPTool(
            name="store_user_memory",
            description="Store the latest recommendation in short-term memory for future sessions.",
            handler=tools.store_user_memory,
            tags=["memory", "logging"],
        ),
        MCPTool(
            name="log_decision",
            description="Persist a structured decision log for traceability and later analysis.",
            handler=tools.log_decision,
            tags=["logging", "traceability"],
        ),
        MCPTool(
            name="llm_generate_explanation",
            description="Use the LLM to draft a concise user explanation and technical trace for the final recommendation.",
            handler=tools.llm_generate_explanation,
            tags=["explainability", "llm"],
        ),
    ]
    for registration in registrations:
        registry.register(registration)
    return registry


@lru_cache(maxsize=1)
def get_local_mcp_server() -> LocalMCPServer:
    """Return a singleton local MCP server."""

    return LocalMCPServer()


if __name__ == "__main__":
    server = get_local_mcp_server()
    print(f"Local MCP-style server ready with {len(server.list_tools())} tools.")
