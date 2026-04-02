"""Dynamic explainability agent with shared MCP tool access."""

from __future__ import annotations

import ast
from typing import Any, Dict, List

from agents.base_agent import BaseLLMAgent
from agents.prompts import explainability_system_prompt, render_tool_catalog


class ExplainabilityAgent(BaseLLMAgent):
    """Agent responsible for user-facing and technical explanations."""

    agent_name = "explainability_agent"
    objective = "explain the final recommendation and generate a technical trace"
    max_steps = 2

    def system_prompt(self) -> str:
        return explainability_system_prompt(render_tool_catalog(self.available_tools))

    @staticmethod
    def _normalize_trace_text(value: Any) -> str:
        """Convert drifted trace payloads into readable text."""

        if isinstance(value, dict):
            parts = []
            for key, item in value.items():
                label = str(key).replace("_", " ").strip().capitalize()
                if isinstance(item, list):
                    parts.append(f"{label}: {', '.join(str(entry) for entry in item if str(entry).strip())}")
                else:
                    parts.append(f"{label}: {item}")
            return "; ".join(part for part in parts if part.strip())
        text = str(value or "").strip()
        if text.startswith("{") and text.endswith("}"):
            try:
                parsed = ast.literal_eval(text)
            except Exception:
                return text
            if isinstance(parsed, dict):
                return ExplainabilityAgent._normalize_trace_text(parsed)
        return text

    def fallback_step(
        self,
        task: Dict[str, Any],
        state: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        recommendation = task.get("recommendation") or {}
        ethics = task["ethics"]
        footprint = task["footprint"]
        understood_input = task.get("understood_input", {})
        chosen_evidence = task.get("chosen_evidence", {})
        tools_used = [item["tool_name"] for item in state.get("tool_results", []) if item.get("success")]
        llm_explanation = state.get("llm_explanation", {})
        if not llm_explanation:
            return {
                "thought": "I should try a dedicated LLM explanation pass before using a template summary.",
                "tool_calls": [
                    {
                        "name": "llm_generate_explanation",
                        "arguments": {
                            "recommendation": recommendation,
                            "ethics": ethics,
                            "footprint": footprint,
                            "tool_names": tools_used,
                            "understood_input": understood_input,
                            "chosen_evidence": chosen_evidence,
                        },
                    }
                ],
                "final": None,
            }

        if llm_explanation.get("success") and llm_explanation.get("user_explanation"):
            return {
                "thought": "The LLM explanation is good enough to use directly.",
                "tool_calls": [],
                "final": {
                    "user_explanation": llm_explanation.get("user_explanation", ""),
                    "technical_trace": llm_explanation.get("technical_trace", ""),
                    "tools_used": tools_used,
                    "justification": llm_explanation.get("justification", recommendation.get("reasoning", "")),
                    "confidence": llm_explanation.get("confidence", 0.82),
                },
            }

        user_explanation = (
            f"{recommendation.get('recommendation', '')} "
            f"This fits your {task['context']} situation, keeps practicality in mind, and can improve on your current footprint of {footprint.get('total', 0.0):.1f}. "
            f"Estimated CO2 savings are about {recommendation.get('co2_estimate', {}).get('estimated_co2_savings_kg_per_week', 0.0):.2f} kg per week."
        ).strip()
        technical_trace = (
            f"Parsed input confidence={state.get('parsed_input', {}).get('confidence', 0.0):.2f}; "
            f"tools used={', '.join(tools_used) or 'none'}; "
            f"ethical severity={ethics.get('severity', 0)}; "
            f"sustainability score={recommendation.get('sustainability_score', 0.0):.2f}; "
            f"estimated monthly cost delta={recommendation.get('cost_estimate', {}).get('estimated_monthly_cost_delta', 0)}."
        )
        justification = recommendation.get("reasoning", "")
        return {
            "thought": "I can now synthesize the explanation and trace.",
            "tool_calls": [],
            "final": {
                "user_explanation": user_explanation,
                "technical_trace": technical_trace,
                "tools_used": tools_used,
                "justification": justification,
                "confidence": 0.8,
            },
        }

    def terminal_fallback(
        self,
        task: Dict[str, Any],
        state: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        tools_used = [item["tool_name"] for item in state.get("tool_results", []) if item.get("success")]
        recommendation = task.get("recommendation") or {}
        return {
            "user_explanation": recommendation.get("recommendation", ""),
            "technical_trace": f"Fallback trace with tools used: {', '.join(tools_used)}.",
            "tools_used": tools_used,
            "justification": recommendation.get("reasoning", ""),
            "confidence": 0.7,
            "uncertainty_reason": "The explainability agent used a fallback summary because richer explanation synthesis was unavailable.",
            "memory_influence": "Memory influence was limited to what had already shaped the recommendation.",
        }

    def sanitize_final_payload(
        self,
        payload: Dict[str, Any] | None,
        task: Dict[str, Any],
        state: Dict[str, Any],
    ) -> Dict[str, Any]:
        payload = payload or {}
        tools_used = payload.get("tools_used", [])
        if not isinstance(tools_used, list):
            tools_used = []
        recommendation = task.get("recommendation") or {}
        return {
            "user_explanation": str(payload.get("user_explanation", "")).strip(),
            "technical_trace": self._normalize_trace_text(payload.get("technical_trace", "")),
            "tools_used": [str(item) for item in tools_used],
            "justification": str(payload.get("justification", recommendation.get("reasoning", ""))).strip(),
            "confidence": float(payload.get("confidence", 0.0) or 0.0),
            "uncertainty_reason": str(
                payload.get(
                    "uncertainty_reason",
                    "Uncertainty remains because explainability depends on the completeness of prior reasoning."
                    if not payload.get("technical_trace")
                    else "",
                )
            ).strip(),
            "memory_influence": str(
                payload.get(
                    "memory_influence",
                    "The explanation highlights how memory shaped personalization."
                    if state.get("long_term_memory", {}).get("items")
                    else "Long-term memory had limited influence on the explanation text.",
                )
            ).strip(),
        }

    def is_final_payload_usable(
        self,
        payload: Dict[str, Any],
        task: Dict[str, Any],
        state: Dict[str, Any],
    ) -> bool:
        technical_trace = self._normalize_trace_text(payload.get("technical_trace", ""))
        return bool(
            str(payload.get("user_explanation", "")).strip()
            and technical_trace
            and not technical_trace.startswith("{")
        )


def explainability_agent(
    recommendation: Dict[str, Any],
    ethics: Dict[str, Any],
    footprint: Dict[str, Any],
    context: str,
    state: Dict[str, Any],
) -> Dict[str, Any]:
    """Backward-friendly function wrapper for the new explainability agent."""

    agent = ExplainabilityAgent()
    return agent.run(
        task={
            "recommendation": recommendation,
            "ethics": ethics,
            "footprint": footprint,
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
