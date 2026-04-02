"""Dynamic ethical review agent with shared MCP tool access."""

from __future__ import annotations

from typing import Any, Dict, List

from agents.base_agent import BaseLLMAgent
from agents.prompts import ethical_system_prompt, render_tool_catalog


class EthicalAgent(BaseLLMAgent):
    """Agent responsible for critique, revision, and severity scoring."""

    agent_name = "ethical_agent"
    objective = "critique and, if needed, revise the recommendation"
    max_steps = 2

    def system_prompt(self) -> str:
        return ethical_system_prompt(render_tool_catalog(self.available_tools))

    def fallback_step(
        self,
        task: Dict[str, Any],
        state: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Emergency-only error handling; no strategy or planning lives here."""

        del history
        current_assessment = state.get("revised_ethical_tool_result") or state.get("ethical_tool_result")
        current_recommendation = state.get("working_recommendation") or task.get("recommendation", {})

        if current_assessment:
            severity = current_assessment.get("severity", 0)
            try:
                severity = max(0, min(2, int(severity)))
            except (TypeError, ValueError):
                severity = 0
            return {
                "thought": "The controller failed, but an ethical assessment already exists in shared state.",
                "observation_summary": "A usable ethics payload is already available.",
                "missing_information": [],
                "decision": "Return the safest already-available ethical assessment.",
                "tool_calls": [],
                "final": {
                    "approved": current_assessment.get("approved", severity == 0),
                    "severity": severity,
                    "issues": current_assessment.get("issues", []),
                    "ethical_analysis": current_assessment.get("ethical_analysis", ""),
                    "final_recommendation": current_recommendation,
                    "confidence": current_assessment.get("confidence", 0.0),
                },
                "confidence": current_assessment.get("confidence", 0.0),
            }

        return {
            "thought": "The controller failed and no safe ethical assessment already exists.",
            "observation_summary": "The safety layer is avoiding new critique planning inside fallback_step.",
            "missing_information": ["ethical assessment"],
            "decision": "Do not invent a recovery workflow here; allow terminal fallback to report the gap.",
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
        """Return an honest contract-safe placeholder when the controller cannot conclude."""

        del history
        current_assessment = state.get("revised_ethical_tool_result") or state.get("ethical_tool_result", {})
        issues = current_assessment.get("issues", [])
        if not isinstance(issues, list):
            issues = []
        try:
            severity = max(0, min(2, int(current_assessment.get("severity", 1) or 1)))
        except (TypeError, ValueError):
            severity = 1
        return {
            "approved": bool(current_assessment.get("approved", False)),
            "severity": severity,
            "issues": [str(item) for item in issues] or ["Ethical review remained incomplete."],
            "ethical_analysis": str(
                current_assessment.get(
                    "ethical_analysis",
                    "The ethical controller did not reach a reliable conclusion before the safety layer exhausted its step budget.",
                )
            ).strip(),
            "final_recommendation": state.get("working_recommendation") or task.get("recommendation", {}),
            "confidence": float(current_assessment.get("confidence", 0.0) or 0.0),
            "uncertainty_reason": "The ethical controller did not produce a reliable final assessment within its step budget.",
            "memory_influence": "Memory influence was limited to whatever context had already been loaded into shared state.",
        }

    def sanitize_final_payload(
        self,
        payload: Dict[str, Any] | None,
        task: Dict[str, Any],
        state: Dict[str, Any],
    ) -> Dict[str, Any]:
        payload = payload or {}
        final_recommendation = payload.get("final_recommendation")
        if not isinstance(final_recommendation, dict):
            final_recommendation = state.get("working_recommendation") or task.get("recommendation", {})
        issues = payload.get("issues", [])
        if not isinstance(issues, list):
            issues = []
        severity = payload.get("severity", 0)
        try:
            severity = max(0, min(2, int(severity)))
        except (TypeError, ValueError):
            severity = 0
        return {
            "approved": bool(payload.get("approved", severity == 0)),
            "severity": severity,
            "issues": [str(item) for item in issues],
            "ethical_analysis": str(payload.get("ethical_analysis", "")).strip(),
            "final_recommendation": final_recommendation,
            "confidence": float(payload.get("confidence", 0.0) or 0.0),
            "uncertainty_reason": str(
                payload.get(
                    "uncertainty_reason",
                    "Uncertainty remains because the ethical assessment depends on incomplete evidence."
                    if not state.get("ethical_tool_result")
                    else "",
                )
            ).strip(),
            "memory_influence": str(
                payload.get(
                    "memory_influence",
                    "Long-term memory informed the proportionality review."
                    if (state.get("long_term_memory") or {}).get("items")
                    else "Long-term memory had limited influence on the ethical review.",
                )
            ).strip(),
        }

    def is_final_payload_usable(
        self,
        payload: Dict[str, Any],
        task: Dict[str, Any],
        state: Dict[str, Any],
    ) -> bool:
        del task, state
        final_recommendation = payload.get("final_recommendation", {})
        return (
            isinstance(final_recommendation, dict)
            and isinstance(payload.get("issues", []), list)
            and isinstance(payload.get("severity", 0), int)
            and bool(str(payload.get("ethical_analysis", "")).strip() or final_recommendation.get("recommendation"))
        )


def ethical_agent(
    recommendation: Dict[str, Any],
    profile: Dict[str, Any],
    context: str,
    state: Dict[str, Any],
) -> Dict[str, Any]:
    """Backward-friendly function wrapper for the new ethical agent."""

    agent = EthicalAgent()
    return agent.run(
        task={
            "recommendation": recommendation,
            "profile": profile,
            "context": context,
            "understood_input": state.get("parsed_input", {}),
            "chosen_evidence": {
                "external_context": state.get("external_context", {}),
                "knowledge_items": state.get("knowledge_items", []),
                "knowledge_sources": state.get("knowledge_sources", []),
                "web_summaries": state.get("web_summaries", []),
            },
        },
        state=state,
    )
