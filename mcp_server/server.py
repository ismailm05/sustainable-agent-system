"""Local MCP server exposing the evidence-grounded tool space."""

from __future__ import annotations

import argparse
from functools import lru_cache
from typing import Any, Dict

from mcp_server.models import MCPResponse, MCPTool
from mcp_server.registry import MCPToolRegistry
from mcp_server import tools


class LocalMCPServer:
    """Shared tool server with both local and MCP stdio interfaces."""

    def __init__(self, registry: MCPToolRegistry | None = None) -> None:
        self.registry = registry or build_default_registry()

    def list_tools(self) -> list[Dict[str, Any]]:
        return self.registry.list_tools()

    def list_tools_mcp(self, cursor: str | None = None) -> Dict[str, Any]:
        return self.registry.list_mcp_tools(cursor=cursor)

    def call_tool(self, name: str, arguments: Dict[str, Any] | None = None) -> MCPResponse:
        return self.registry.call_tool(name, arguments or {})

    def call_tool_mcp(self, name: str, arguments: Dict[str, Any] | None = None) -> Dict[str, Any]:
        return self.registry.call_tool_mcp(name, arguments or {})


def build_default_registry() -> MCPToolRegistry:
    """Register the external-facing tools used by the research-grade system."""

    registry = MCPToolRegistry()
    registrations = [
        MCPTool(
            name="resolve_location",
            description="Resolve a user-provided place name into latitude and longitude through the real OpenWeather geocoding API. Use this when later tools need coordinates.",
            handler=tools.resolve_location,
            tags=["geocoding", "external", "location"],
        ),
        MCPTool(
            name="fetch_weather",
            description="Fetch live local weather through the real OpenWeather API. Requires lat and lon; useful when temperature, wind, rain, comfort, or safety may affect an action.",
            handler=tools.fetch_weather,
            tags=["weather", "external"],
        ),
        MCPTool(
            name="fetch_route_options",
            description="Compare real route options through openrouteservice. Requires origin_lat, origin_lon, and destination_query; useful when a mobility recommendation depends on actual distance or duration.",
            handler=tools.fetch_route_options,
            tags=["routing", "mobility", "external"],
        ),
        MCPTool(
            name="fetch_grid_carbon_intensity",
            description="Fetch live electricity carbon intensity through Electricity Maps. Requires lat and lon; useful when timing electricity, home energy, EV charging, or digital-load actions depends on the current grid. Not useful for ordinary gasoline-car mobility choices such as carpooling, eco-driving, or avoiding public transport.",
            handler=tools.fetch_grid_carbon_intensity,
            tags=["energy", "external", "grid"],
        ),
        MCPTool(
            name="fetch_news_briefs",
            description="Fetch recent public reporting through NewsAPI. Requires a search query; useful when current events, prices, outages, disruptions, policy, traffic, or public reporting could change the recommendation.",
            handler=tools.fetch_news_briefs,
            tags=["news", "external", "web"],
        ),
        MCPTool(
            name="retrieve_trusted_documents",
            description="Retrieve trusted local evidence chunks from the curated sustainability corpus. Requires a query; useful for grounding recommendations in non-live domain knowledge before synthesis.",
            handler=tools.retrieve_trusted_documents,
            tags=["rag", "trusted-corpus", "knowledge"],
        ),
        MCPTool(
            name="compute_footprint",
            description="Compute a deterministic baseline footprint for the normalized user profile.",
            handler=tools.compute_footprint,
            tags=["analysis", "profile"],
        ),
        MCPTool(
            name="build_candidate_actions",
            description="Ask the LLM to generate and compare candidate sustainability actions directly from the gathered profile, parsed input, memory, trusted documents, and live evidence. Use this once enough evidence has been collected; it does not use a fixed catalog.",
            handler=tools.build_candidate_actions,
            tags=["planning", "ranking", "internal"],
        ),
        MCPTool(
            name="load_user_memory",
            description="Load persistent user decision and feedback history from Firebase Realtime Database.",
            handler=tools.load_user_memory,
            tags=["memory"],
        ),
        MCPTool(
            name="store_user_feedback",
            description="Persist explicit user feedback on an action for future personalization.",
            handler=tools.store_user_feedback,
            tags=["memory", "feedback"],
        ),
        MCPTool(
            name="log_decision_run",
            description="Persist the final decision package for traceability and later analysis.",
            handler=tools.log_decision_run,
            tags=["logging", "traceability"],
        ),
        MCPTool(
            name="log_evidence_record",
            description="Persist evidence provenance records for auditability.",
            handler=tools.log_evidence_record,
            tags=["logging", "evidence", "traceability"],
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
    parser = argparse.ArgumentParser(description="Local sustainability MCP server")
    parser.add_argument("--stdio", action="store_true", help="Run a real MCP stdio JSON-RPC server.")
    args = parser.parse_args()

    server = get_local_mcp_server()
    if args.stdio:
        from mcp_server.protocol import StdioMCPProtocolServer

        StdioMCPProtocolServer(server).run()
    else:
        print(f"Local MCP server ready with {len(server.list_tools())} tools.")
