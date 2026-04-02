"""Dynamic ethical review agent with shared MCP tool access."""

from __future__ import annotations

from typing import Any, Dict, List

from agents.base_agent import BaseLLMAgent
from agents.prompts import ethical_system_prompt, render_tool_catalog


class EthicalAgent(BaseLLMAgent):
    """Agent responsible for critique, revision, and severity scoring."""

    agent_name = "ethical_agent"
    objective = "critique and, if needed, revise the recommendation"
    max_steps = 4

    def system_prompt(self) -> str:
        return ethical_system_prompt(render_tool_catalog(self.available_tools))

    def fallback_step(
        self,
        task: Dict[str, Any],
        state: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        recommendation = task["recommendation"]
        profile = task["profile"]
        context = task["context"]
        understood_input = task.get("understood_input", {})
        chosen_evidence = task.get("chosen_evidence", {})

        if not state.get("ethical_tool_result"):
            return {
                "thought": "I should assess the draft before approving it.",
                "tool_calls": [
                    {
                        "name": "assess_ethics",
                        "arguments": {
                            "recommendation": recommendation,
                            "profile": profile,
                            "context": context,
                        },
                    }
                ],
                "final": None,
            }

        ethics = state["ethical_tool_result"]
        final_recommendation = recommendation
        if ethics.get("severity", 0) > 0 and not state.get("revised_recommendation"):
            return {
                "thought": "The recommendation needs revision to address ethical issues.",
                "tool_calls": [
                    {
                        "name": "revise_recommendation",
                        "arguments": {
                            "recommendation": recommendation,
                            "ethical_feedback": ethics,
                            "profile": profile,
                            "context": context,
                        },
                    }
                ],
                "final": None,
            }

        if state.get("revised_recommendation"):
            if not state.get("revised_ethical_tool_result"):
                return {
                    "thought": "I should reassess the revised recommendation before finalizing the ethical decision.",
                    "tool_calls": [
                        {
                            "name": "assess_ethics",
                            "arguments": {
                                "recommendation": state["revised_recommendation"],
                                "profile": profile,
                                "context": context,
                            },
                        }
                    ],
                    "final": None,
                }
            final_recommendation = state["revised_recommendation"]
            ethics = dict(state.get("revised_ethical_tool_result", ethics))
            ethics["approved"] = ethics.get("severity", 0) < 2

        return {
            "thought": "I can finalize the ethical assessment.",
            "tool_calls": [],
            "final": {
                "approved": ethics.get("approved", True),
                "severity": ethics.get("severity", 0),
                "issues": ethics.get("issues", []),
                "ethical_analysis": ethics.get("ethical_analysis", ""),
                "final_recommendation": final_recommendation,
                "confidence": 0.82 if ethics.get("severity", 0) == 0 else 0.74,
            },
        }

    def terminal_fallback(
        self,
        task: Dict[str, Any],
        state: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        ethics = state.get(
            "ethical_tool_result",
            {"approved": True, "severity": 0, "issues": [], "ethical_analysis": "Fallback approval."},
        )
        return {
            "approved": ethics.get("approved", True),
            "severity": ethics.get("severity", 0),
            "issues": ethics.get("issues", []),
            "ethical_analysis": ethics.get("ethical_analysis", ""),
            "final_recommendation": state.get("revised_recommendation") or task["recommendation"],
            "confidence": 0.7,
            "uncertainty_reason": "The ethical agent returned a fallback assessment after exhausting its reasoning budget.",
            "memory_influence": "Memory influence was limited to the context already available in shared state.",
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
            final_recommendation = state.get("revised_recommendation") or task.get("recommendation", {})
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
                    if state.get("long_term_memory", {}).get("items")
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
