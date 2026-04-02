"""Dynamic recommendation agent with shared MCP tool access."""

from __future__ import annotations

from typing import Any, Dict, List

from agents.base_agent import BaseLLMAgent
from agents.prompts import recommendation_system_prompt, render_tool_catalog


class RecommendationAgent(BaseLLMAgent):
    """Agent responsible for understanding the user and building the first draft."""

    agent_name = "recommendation_agent"
    objective = "understand the user, choose tools dynamically, and draft a recommendation"
    max_steps = 4

    def system_prompt(self) -> str:
        return recommendation_system_prompt(render_tool_catalog(self.available_tools))

    def fallback_step(
        self,
        task: Dict[str, Any],
        state: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Emergency-only error handling; no strategy or planning lives here."""

        del history
        recommendation = state.get("working_recommendation", {})
        if recommendation.get("recommendation"):
            return {
                "thought": "The controller failed, but a usable recommendation draft already exists in shared state.",
                "observation_summary": "A grounded recommendation draft is already available.",
                "missing_information": [],
                "decision": "Return the safest already-available recommendation output.",
                "tool_calls": [],
                "final": {
                    "recommendation": recommendation,
                    "reasoning": recommendation.get("reasoning", ""),
                    "confidence": recommendation.get("confidence_score", 0.0),
                    "tool_names_used": [item["tool_name"] for item in state.get("tool_results", []) if item.get("success")],
                    "intermediate_state": {
                        "parsed_input_confidence": (state.get("parsed_input") or {}).get("confidence", 1.0),
                        "knowledge_sources": state.get("knowledge_sources", []),
                        "structured_profile_summary": (state.get("parsed_input") or {}).get("understanding_summary", ""),
                        "profile_fields_used": sorted(state.get("profile", {}).keys()),
                    },
                },
                "confidence": recommendation.get("confidence_score", 0.0),
            }

        return {
            "thought": "The controller failed and no safe recommendation payload already exists.",
            "observation_summary": "The safety layer is avoiding new tool planning inside fallback_step.",
            "missing_information": ["usable recommendation payload"],
            "decision": "Do not invent a recovery workflow here; allow terminal fallback to report the limitation.",
            "tool_calls": [],
            "final": None,
            "confidence": 0.0,
        }

    def terminal_fallback(
        self,
        task: Dict[str, Any],
        state: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Return the best available draft without pretending the loop succeeded."""

        del task, history
        recommendation = state.get("working_recommendation", {})
        
        parsed = state.get("parsed_input", {})
        constraints = parsed.get("constraints", [])
        past_failures = parsed.get("past_failures", [])
        
        if not recommendation.get("recommendation"):
            # Construct a safe emergency fallback that explicitly respects behavioral signals
            safe_text = "Based on your situation, start with a minimal, low-friction sustainability change tailored to your limits."
            if constraints:
                safe_text += f"\n\nConstraints safely respected: {', '.join(constraints)}"
            if past_failures:
                safe_text += f"\n\nAvoiding past failures: {', '.join(past_failures)}"
                
            recommendation = {
                "recommendation": safe_text,
                "environmental_benefit": "A safe baseline respecting your constraints.",
                "complexity": "low",
                "estimated_cost": 0,
                "confidence_score": 0.4,
                "reasoning": "Fallback triggered. Strictly applying constraint and failure rules from NLU."
            }

        return {
            "recommendation": recommendation,
            "reasoning": recommendation.get("reasoning", "Fallback generated using hard constraints and failure avoidance rules to guarantee safety."),
            "confidence": recommendation.get("confidence_score", 0.4),
            "uncertainty_reason": "The recommendation controller hit its step limit. Handled safely.",
            "memory_influence": "Memory influence is limited to whatever evidence had already been loaded into shared state.",
            "tool_names_used": [item["tool_name"] for item in state.get("tool_results", []) if item.get("success")],
            "intermediate_state": {
                "parsed_input_confidence": parsed.get("confidence", 1.0),
                "knowledge_sources": state.get("knowledge_sources", []),
                "structured_profile_summary": parsed.get("understanding_summary", ""),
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
            recommendation = state.get("working_recommendation", {}) or {}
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
                    "parsed_input_confidence": (state.get("parsed_input") or {}).get("confidence", 1.0),
                    "knowledge_sources": state.get("knowledge_sources", []),
                    "structured_profile_summary": (state.get("parsed_input") or {}).get("understanding_summary", ""),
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
        del task, state
        recommendation = payload.get("recommendation")
        if not isinstance(recommendation, dict):
            return False
        if not str(recommendation.get("recommendation", "")).strip():
            return False
        if not str(payload.get("reasoning", "")).strip():
            return False
        return True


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
