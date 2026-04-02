"""Dynamic recommendation agent with shared MCP tool access."""

from __future__ import annotations

from typing import Any, Dict, List

from agents.base_agent import BaseLLMAgent
from agents.prompts import recommendation_system_prompt, render_tool_catalog


class RecommendationAgent(BaseLLMAgent):
    """Agent responsible for understanding the user and building the first draft."""

    agent_name = "recommendation_agent"
    objective = "understand the user, choose tools dynamically, and draft a recommendation"
    max_steps = 6

    def system_prompt(self) -> str:
        return recommendation_system_prompt(render_tool_catalog(self.available_tools))

    def fallback_step(
        self,
        task: Dict[str, Any],
        state: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        structured_profile = task.get("structured_profile", {}) or {}
        context = task["context"]
        parsed_profile = state.get("parsed_input", {}).get("normalized_profile", {}) or structured_profile

        if not state.get("user_memory"):
            tool_calls: List[Dict[str, Any]] = []
            if not state.get("user_memory"):
                tool_calls.append(
                    {
                        "name": "retrieve_user_memory",
                        "arguments": {"user_id": state.get("user_id", "default_user"), "limit": 5},
                    }
                )
            return {
                "thought": "I should gather long-term memory first so later recommendation steps are grounded and personalized.",
                "tool_calls": tool_calls,
                "final": None,
            }

        if not state.get("profile_normalized") or not state.get("geocoded_location"):
            tool_calls = []
            if not state.get("profile_normalized"):
                tool_calls.append(
                    {
                        "name": "normalize_user_profile",
                        "arguments": {"profile": parsed_profile},
                    }
                )
            if not state.get("geocoded_location"):
                tool_calls.append(
                    {
                        "name": "geocode_location",
                        "arguments": {"location": parsed_profile.get("location", structured_profile.get("location", "Tunis"))},
                    }
                )
            return {
                "thought": "I need a normalized profile and grounded location before collecting recommendation evidence.",
                "tool_calls": tool_calls,
                "final": None,
            }

        if (
            not state.get("external_context")
            or not state.get("knowledge_items")
            or not state.get("footprint")
            or not state.get("web_summaries")
        ):
            missing_calls: List[Dict[str, Any]] = []
            if not state.get("external_context"):
                missing_calls.append(
                    {
                        "name": "collect_external_context",
                        "arguments": {"profile": state["profile"], "context": context},
                    }
                )
            if not state.get("knowledge_items"):
                missing_calls.append(
                    {
                        "name": "get_knowledge_chunks",
                        "arguments": {"context": context, "profile": state["profile"], "top_k": 4},
                    }
                )
            if not state.get("footprint"):
                missing_calls.append(
                    {
                        "name": "compute_footprint",
                        "arguments": {"profile": state["profile"]},
                    }
                )
            if not state.get("web_summaries"):
                missing_calls.append(
                    {
                        "name": "get_public_web_summary",
                        "arguments": {"topic": context},
                    }
                )
            return {
                "thought": "I need external context, retrieved knowledge, footprint estimates, and a compact public summary before drafting advice.",
                "tool_calls": missing_calls,
                "final": None,
            }

        if not state.get("recommendation_initial"):
            tool_calls = [
                {
                    "name": "generate_recommendation",
                    "arguments": {
                        "profile": state["profile"],
                        "context": context,
                        "knowledge": state["knowledge_items"],
                        "external_data": state["external_context"],
                    },
                }
            ]
            return {
                "thought": "I have enough evidence to generate the initial recommendation.",
                "tool_calls": tool_calls,
                "final": None,
            }

        if state.get("user_memory", {}).get("recent_activities") and "memory_adjusted" not in state["recommendation_initial"]:
            return {
                "thought": "I should check whether the draft repeats recent advice and diversify it if needed.",
                "tool_calls": [
                    {
                        "name": "adapt_recommendation_with_memory",
                        "arguments": {
                            "recommendation": state["recommendation_initial"],
                            "user_memory": state["user_memory"],
                            "profile": state["profile"],
                            "context": context,
                        },
                    }
                ],
                "final": None,
            }

        recommendation = state["recommendation_initial"]
        tool_names_used = [item["tool_name"] for item in state.get("tool_results", []) if item.get("success")]
        return {
            "thought": "I can finalize the initial recommendation draft.",
            "tool_calls": [],
            "final": {
                "recommendation": recommendation,
                "reasoning": recommendation.get("reasoning", ""),
                "confidence": recommendation.get("confidence_score", 0.0),
                "tool_names_used": tool_names_used,
                "intermediate_state": {
                    "parsed_input_confidence": state["parsed_input"].get("confidence", 1.0),
                    "knowledge_sources": state.get("knowledge_sources", []),
                    "structured_profile_summary": state["parsed_input"].get("understanding_summary", ""),
                    "profile_fields_used": sorted(state.get("profile", {}).keys()),
                },
            },
        }

    def terminal_fallback(
        self,
        task: Dict[str, Any],
        state: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        recommendation = state.get("recommendation_initial", {})
        return {
            "recommendation": recommendation,
            "reasoning": recommendation.get("reasoning", ""),
            "confidence": recommendation.get("confidence_score", 0.0),
            "uncertainty_reason": "The recommendation agent exhausted its loop budget and returned the best available draft.",
            "memory_influence": "Memory influence was limited to the evidence already stored in shared state.",
            "tool_names_used": [item["tool_name"] for item in state.get("tool_results", []) if item.get("success")],
            "intermediate_state": {
                "parsed_input_confidence": state.get("parsed_input", {}).get("confidence", 1.0),
                "knowledge_sources": state.get("knowledge_sources", []),
                "structured_profile_summary": state.get("parsed_input", {}).get("understanding_summary", ""),
                "profile_fields_used": sorted(state.get("profile", {}).keys()),
            },
        }

    def sanitize_final_payload(
        self,
        payload: Dict[str, Any] | None,
        task: Dict[str, Any],
        state: Dict[str, Any],
    ) -> Dict[str, Any]:
        payload = payload or {}
        recommendation = payload.get("recommendation")
        if not isinstance(recommendation, dict):
            recommendation = state.get("recommendation_initial", {}) or {}
        return {
            "recommendation": recommendation,
            "reasoning": str(payload.get("reasoning", recommendation.get("reasoning", ""))).strip(),
            "confidence": float(payload.get("confidence", recommendation.get("confidence_score", 0.0)) or 0.0),
            "uncertainty_reason": str(
                payload.get(
                    "uncertainty_reason",
                    "Uncertainty mainly comes from incomplete context or missing external evidence."
                    if not state.get("external_context") or not state.get("knowledge_items")
                    else "",
                )
            ).strip(),
            "memory_influence": str(
                payload.get(
                    "memory_influence",
                    "The recommendation was adapted using long-term memory to avoid stale repetition."
                    if recommendation.get("memory_adjusted") is True
                    else "Long-term memory had limited influence on this recommendation.",
                )
            ).strip(),
            "tool_names_used": list(payload.get("tool_names_used", [item["tool_name"] for item in state.get("tool_results", []) if item.get("success")])),
            "intermediate_state": payload.get(
                "intermediate_state",
                {
                    "parsed_input_confidence": state.get("parsed_input", {}).get("confidence", 1.0),
                    "knowledge_sources": state.get("knowledge_sources", []),
                    "structured_profile_summary": state.get("parsed_input", {}).get("understanding_summary", ""),
                    "profile_fields_used": sorted(state.get("profile", {}).keys()),
                },
            ),
        }

    def is_final_payload_usable(
        self,
        payload: Dict[str, Any],
        task: Dict[str, Any],
        state: Dict[str, Any],
    ) -> bool:
        recommendation = payload.get("recommendation", {})
        return isinstance(recommendation, dict) and bool(str(recommendation.get("recommendation", "")).strip())


def recommendation_agent(
    raw_input: str,
    structured_profile: Dict[str, Any],
    context: str,
    state: Dict[str, Any],
) -> Dict[str, Any]:
    """Backward-friendly function wrapper for the new recommendation agent."""

    agent = RecommendationAgent()
    return agent.run(
        task={
            "raw_input": raw_input,
            "structured_profile": structured_profile,
            "context": context,
        },
        state=state,
    )
