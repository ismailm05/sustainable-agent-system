"""Dynamic orchestrator for the agentic sustainability assistant."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from typing import Any, Callable, Dict

from agents.ethical_agent import ethical_agent
from agents.explainability_agent import explainability_agent
from agents.interpret import interpret_user_input
from agents.prompts import orchestrator_system_prompt, render_tool_catalog
from agents.recommendation_agent import recommendation_agent
from mcp_client.client import LocalMCPClient
from mcp_server import tools as tool_impl
from orchestrator.models import (
    EthicalAssessment,
    ExplainabilityBundle,
    OrchestratorDecision,
    PipelineResult,
)
from orchestrator.state import build_session_state

AGENT_CATALOG = [
    {
        "name": "recommendation_agent",
        "responsibility": "understand the user, use memory and tools, and draft or revise a grounded recommendation",
    },
    {
        "name": "ethical_agent",
        "responsibility": "critique a recommendation for autonomy, fairness, realism, accessibility, proportionality, and revision needs",
    },
    {
        "name": "explainability_agent",
        "responsibility": "produce or improve a user explanation and technical trace with explicit mention of evidence and tools",
    },
]
AGENT_RUNNERS: Dict[str, Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]] = {
    "recommendation_agent": lambda payload, state: recommendation_agent(
        payload["raw_input"],
        payload["structured_profile"],
        payload["context"],
        state,
    ),
    "ethical_agent": lambda payload, state: ethical_agent(
        payload["recommendation"],
        payload["profile"],
        payload["context"],
        state,
    ),
    "explainability_agent": lambda payload, state: explainability_agent(
        payload["recommendation"],
        payload["ethics"],
        payload["footprint"],
        payload["context"],
        state,
    ),
}
MAX_STEPS = 7


def _sync_state_from_tool_response(state: Dict[str, Any], response: Dict[str, Any]) -> None:
    """Promote tool outputs into shared orchestration state."""

    if not response.get("success"):
        return

    tool_name = response.get("tool_name")
    payload = response.get("payload", {})
    if tool_name == "normalize_user_profile":
        state["profile"] = payload
        state["profile_normalized"] = True
    elif tool_name == "compute_footprint":
        state["footprint"] = payload
    elif tool_name == "collect_external_context":
        state["external_context"] = payload
        state["external_data"] = payload
    elif tool_name in {"get_knowledge_chunks", "retrieve_knowledge"}:
        state["knowledge_items"] = payload.get("items", [])
        state["knowledge_sources"] = payload.get("sources", [])
        state["knowledge_source_details"] = payload.get("source_details", [])
    elif tool_name == "evaluate_options":
        state["candidate_options"] = payload
    elif tool_name == "generate_draft":
        state["working_recommendation"] = payload
    elif tool_name == "refine_recommendation":
        state["working_recommendation"] = payload
    elif tool_name in {"assess_ethics", "llm_assess_ethics"}:
        if state.get("revised_recommendation"):
            state["revised_ethical_tool_result"] = payload
        else:
            state["ethical_tool_result"] = payload
    elif tool_name == "revise_recommendation":
        state["revised_recommendation"] = payload
    elif tool_name in {"get_user_memory", "retrieve_user_memory"}:
        state["long_term_memory"] = payload
        state["user_memory"] = payload
    elif tool_name == "llm_generate_explanation":
        state["llm_explanation"] = payload


def _sync_state_from_tool_results(state: Dict[str, Any]) -> None:
    for response in state.get("tool_results", []):
        _sync_state_from_tool_response(state, response)


def _format_raw_input(profile: Dict[str, Any], raw_input: str | None) -> str:
    if raw_input and raw_input.strip():
        return raw_input
    return (
        f"I live in {profile.get('location', 'Tunis')}, usually use {profile.get('transport', 'car')}, "
        f"my commute is {profile.get('commute_distance_km', 0)} km, I stream in {profile.get('streaming', 'hd')}, "
        f"and my energy use is {profile.get('energy_use', 'medium')}."
    )


def _ensure_recommendation_payload(
    candidate: Dict[str, Any] | None,
    fallback: Dict[str, Any] | None,
) -> Dict[str, Any]:
    candidate = candidate or {}
    fallback = fallback or {}
    if candidate.get("recommendation"):
        return candidate
    merged = dict(fallback)
    merged.update({key: value for key, value in candidate.items() if value not in (None, "")})
    return merged


def _default_recommendation() -> Dict[str, Any]:
    return {
        "recommendation": "",
        "reasoning": "",
        "environmental_benefit": "",
        "confidence_score": 0.0,
        "uncertainty_reason": "",
        "memory_influence": "",
        "activity": "",
        "sustainability_score": 0.0,
        "co2_estimate": {"estimated_co2_savings_kg_per_week": 0.0, "assumptions": []},
        "cost_estimate": {"estimated_monthly_cost_delta": 0, "comfort_delta": 0.0, "summary": ""},
        "context_alignment_score": 0.0,
    }


def _default_ethical(recommendation: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "approved": True,
        "severity": 0,
        "issues": [],
        "ethical_analysis": "No explicit ethical critique was available, so the system returned a safe default.",
        "final_recommendation": recommendation,
        "uncertainty_reason": "The system did not obtain a full ethical critique and therefore returned a conservative default.",
        "memory_influence": "Long-term memory had limited influence on the ethical result.",
        "confidence": 0.0,
    }


def _default_explainability(recommendation: Dict[str, Any], tools_used: list[str]) -> Dict[str, Any]:
    return {
        "user_explanation": recommendation.get("reasoning", "") or recommendation.get("recommendation", ""),
        "technical_trace": "Fallback explainability bundle generated by the orchestrator safety layer.",
        "tools_used": tools_used,
        "justification": recommendation.get("reasoning", ""),
        "memory_influence": recommendation.get("memory_influence", ""),
        "uncertainty_reason": recommendation.get("uncertainty_reason", ""),
        "confidence": 0.0,
    }


def _safe_recommendation_payload(payload: Dict[str, Any] | None) -> Dict[str, Any]:
    merged = dict(_default_recommendation())
    merged.update(payload or {})
    if not isinstance(merged.get("co2_estimate"), dict):
        merged["co2_estimate"] = _default_recommendation()["co2_estimate"]
    if not isinstance(merged.get("cost_estimate"), dict):
        merged["cost_estimate"] = _default_recommendation()["cost_estimate"]
    return merged


def _safe_ethical_payload(payload: Dict[str, Any] | None, recommendation: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(_default_ethical(recommendation))
    merged.update(payload or {})
    issues = merged.get("issues", [])
    if not isinstance(issues, list):
        issues = []
    try:
        severity = max(0, min(2, int(merged.get("severity", 0))))
    except (TypeError, ValueError):
        severity = 0
    final_recommendation = merged.get("final_recommendation")
    if not isinstance(final_recommendation, dict) or not final_recommendation.get("recommendation"):
        final_recommendation = recommendation
    merged["issues"] = [str(item) for item in issues]
    merged["severity"] = severity
    merged["approved"] = bool(merged.get("approved", severity == 0))
    merged["ethical_analysis"] = str(merged.get("ethical_analysis", "")).strip()
    merged["final_recommendation"] = _safe_recommendation_payload(final_recommendation)
    merged["confidence"] = float(merged.get("confidence", 0.0) or 0.0)
    merged["uncertainty_reason"] = str(merged.get("uncertainty_reason", "")).strip()
    merged["memory_influence"] = str(merged.get("memory_influence", "")).strip()
    return merged


def _safe_explainability_payload(payload: Dict[str, Any] | None, recommendation: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(_default_explainability(recommendation, _tools_used(state)))
    merged.update(payload or {})
    tools_used = merged.get("tools_used", [])
    if not isinstance(tools_used, list):
        tools_used = _tools_used(state)
    merged["user_explanation"] = str(merged.get("user_explanation", "")).strip()
    merged["technical_trace"] = str(merged.get("technical_trace", "")).strip()
    merged["tools_used"] = [str(item) for item in tools_used]
    merged["justification"] = str(merged.get("justification", recommendation.get("reasoning", ""))).strip()
    merged["confidence"] = float(merged.get("confidence", 0.0) or 0.0)
    merged["uncertainty_reason"] = str(merged.get("uncertainty_reason", "")).strip()
    merged["memory_influence"] = str(merged.get("memory_influence", recommendation.get("memory_influence", ""))).strip()
    return merged


def _tools_used(state: Dict[str, Any]) -> list[str]:
    return [item["tool_name"] for item in state.get("tool_results", []) if item.get("success")]


def _build_short_term_memory(state: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "raw_input": state.get("raw_input", ""),
        "structured_profile": state.get("structured_profile", {}),
        "parsed_input": state.get("parsed_input", {}),
        "profile": state.get("profile", {}),
        "context": state.get("context", ""),
        "current_plan": state.get("current_plan", []),
        "current_step": state.get("current_step", ""),
        "reflection_notes": state.get("reflection_notes", []),
        "uncertainty_summary": state.get("uncertainty_summary", {}),
        "knowledge_items": state.get("knowledge_items", []),
        "knowledge_sources": state.get("knowledge_sources", []),
        "external_context": state.get("external_context", {}),
        "tool_results": state.get("tool_results", []),
        "candidate_options": state.get("candidate_options", {}),
        "working_recommendation": state.get("working_recommendation", {}),
        "ethical_assessment": state.get("ethical_assessment", {}),
        "explainability": state.get("explainability", {}),
        "agent_traces": state.get("agent_traces", []),
        "orchestrator_trace": state.get("orchestrator_trace", []),
    }


def _recover_recommendation(client: LocalMCPClient, state: Dict[str, Any], context: str) -> Dict[str, Any]:
    """Safety-only recovery when the dynamic loop ends without a usable recommendation."""

    if not state.get("parsed_input"):
        state["parsed_input"] = tool_impl.build_structured_parsed_input(
            state.get("structured_profile", state.get("profile", {}))
        )

    if (not state.get("profile") or not state.get("profile_normalized")) and (state.get("parsed_input") or {}).get("normalized_profile"):
        arguments = {"profile": state["parsed_input"]["normalized_profile"]}
        response = client.call_tool("normalize_user_profile", arguments)
        response["arguments"] = arguments
        state["tool_results"].append(response)
        _sync_state_from_tool_response(state, response)

    if not state.get("external_context"):
        arguments = {"profile": state.get("profile", {}), "context": context}
        response = client.call_tool("collect_external_context", arguments)
        response["arguments"] = arguments
        state["tool_results"].append(response)
        _sync_state_from_tool_response(state, response)

    if not state.get("knowledge_items"):
        arguments = {
            "context": context,
            "profile": state.get("profile", {}),
            "external_data": state.get("external_context", {}),
            "top_k": 4,
        }
        response = client.call_tool("retrieve_knowledge", arguments)
        response["arguments"] = arguments
        state["tool_results"].append(response)
        _sync_state_from_tool_response(state, response)

    if not state.get("candidate_options"):
        arguments = {
            "profile": state.get("profile", {}),
            "context": context,
            "knowledge": state.get("knowledge_items", []),
            "external_data": state.get("external_context", {}),
        }
        response = client.call_tool("evaluate_options", arguments)
        response["arguments"] = arguments
        state["tool_results"].append(response)
        _sync_state_from_tool_response(state, response)

    if not state.get("working_recommendation"):
        arguments = {
            "profile": state.get("profile", {}),
            "context": context,
            "evaluation": state.get("candidate_options", {}),
            "knowledge": state.get("knowledge_items", []),
            "external_data": state.get("external_context", {}),
        }
        response = client.call_tool("generate_draft", arguments)
        response["arguments"] = arguments
        state["tool_results"].append(response)
        _sync_state_from_tool_response(state, response)

    arguments = {
        "recommendation": state.get("working_recommendation", {}),
        "profile": state.get("profile", {}),
        "context": context,
        "evaluation": state.get("candidate_options", {}),
        "knowledge": state.get("knowledge_items", []),
        "external_data": state.get("external_context", {}),
    }
    response = client.call_tool("refine_recommendation", arguments)
    response["arguments"] = arguments
    state["tool_results"].append(response)
    _sync_state_from_tool_response(state, response)
    return _safe_recommendation_payload(response.get("payload", {}))


def _string_list(value: Any) -> list[str]:
    """Normalize planner list fields into compact strings."""

    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _recent_agent_summaries(state: Dict[str, Any]) -> list[Dict[str, Any]]:
    """Expose only the latest agent outputs needed for planner re-evaluation."""

    summaries: list[Dict[str, Any]] = []
    for item in state.get("agent_traces", [])[-3:]:
        if not isinstance(item, dict):
            continue
        summaries.append(
            {
                "agent_name": item.get("agent_name", ""),
                "objective": item.get("objective", ""),
                "confidence": item.get("confidence", 0.0),
                "fallback_triggered": item.get("fallback_triggered", False),
                "raw_output": item.get("raw_output", {}),
            }
        )
    return summaries


def _recent_tool_summaries(state: Dict[str, Any]) -> list[Dict[str, Any]]:
    """Keep recent tool observations short enough for planner reuse."""

    summaries: list[Dict[str, Any]] = []
    for item in state.get("tool_results", [])[-6:]:
        if not isinstance(item, dict):
            continue
        summaries.append(
            {
                "tool_name": item.get("tool_name", ""),
                "arguments": item.get("arguments", {}),
                "success": item.get("success", False),
                "payload": item.get("payload", {}),
                "error": item.get("error"),
            }
        )
    return summaries


def _planner_known_information(state: Dict[str, Any]) -> list[str]:
    """Summarize known grounded facts for the planner."""

    known: list[str] = []
    if state.get("profile"):
        known.append("Normalized profile is available.")
    elif (state.get("parsed_input") or {}).get("normalized_profile"):
        known.append("Structured parsed input is available.")
    if state.get("long_term_memory"):
        known.append("Long-term memory has been retrieved.")
    if state.get("footprint"):
        known.append("Footprint estimate is available.")
    if state.get("external_context"):
        known.append("External context has been collected.")
    if state.get("knowledge_items"):
        known.append("Retrieved knowledge is available.")
    if state.get("candidate_options"):
        known.append("Recommendation options have been evaluated.")
    if state.get("working_recommendation"):
        known.append("A recommendation draft exists but may still need refinement.")
    if (state.get("working_recommendation") or {}).get("recommendation"):
        known.append("A refined recommendation exists.")
    if state.get("ethical_assessment"):
        known.append("An ethical assessment exists.")
    if state.get("explainability"):
        known.append("An explainability bundle exists.")
    return known


def _planner_missing_information(state: Dict[str, Any]) -> list[str]:
    """Summarize major missing artifacts that can still change the plan."""

    missing: list[str] = []
    if not state.get("long_term_memory"):
        missing.append("long-term memory")
    if not state.get("profile"):
        missing.append("normalized profile")
    if not state.get("footprint"):
        missing.append("footprint estimate")
    if not state.get("external_context") and state.get("context") == "mobility":
        missing.append("mobility-specific external context")
    if not state.get("knowledge_items"):
        missing.append("retrieved knowledge")
    if not (state.get("working_recommendation") or {}).get("recommendation"):
        if state.get("working_recommendation"):
            missing.append("refined recommendation")
        else:
            missing.append("recommendation draft")
    if not state.get("ethical_assessment"):
        missing.append("ethical assessment")
    if not state.get("explainability"):
        missing.append("explainability bundle")
    return missing


def _state_quality_issues(state: Dict[str, Any]) -> list[str]:
    """Detect quality gaps that should block finishing and may trigger correction loops."""

    issues: list[str] = []
    recommendation = state.get("working_recommendation") or {}
    if not recommendation.get("recommendation"):
        issues.append("No grounded recommendation exists yet.")
    else:
        if not str(recommendation.get("reasoning", "")).strip():
            issues.append("The recommendation reasoning is missing or too weak.")
        try:
            if float(recommendation.get("context_alignment_score", 1.0) or 1.0) < 0.55:
                issues.append("The recommendation may be leaking outside the requested sustainability context.")
        except (TypeError, ValueError):
            issues.append("The recommendation context alignment score is unreliable.")
        try:
            if float(recommendation.get("confidence_score", 0.0) or 0.0) < 0.4:
                issues.append("The recommendation confidence is still low.")
        except (TypeError, ValueError):
            issues.append("The recommendation confidence is unreliable.")

    ethics = state.get("ethical_assessment") or {}
    if not ethics:
        issues.append("No ethical assessment exists yet.")
    else:
        if not str(ethics.get("ethical_analysis", "")).strip():
            issues.append("The ethical analysis is missing or too thin.")
        try:
            severity = int(ethics.get("severity", 0) or 0)
        except (TypeError, ValueError):
            severity = 0
            issues.append("The ethical severity is unreliable.")
        if severity >= 2:
            issues.append("The ethical review found a major issue that should trigger correction.")
        if ethics.get("approved") is False:
            issues.append("The current recommendation is not ethically approved yet.")

    explainability = state.get("explainability") or {}
    if not explainability:
        issues.append("No explainability bundle exists yet.")
    else:
        if len(str(explainability.get("user_explanation", "")).strip()) < 20:
            issues.append("The user explanation is too thin to be considered final.")
        if len(str(explainability.get("technical_trace", "")).strip()) < 20:
            issues.append("The technical trace is too weak to be considered final.")

    return issues


def _build_dynamic_plan(state: Dict[str, Any]) -> list[str]:
    """Removed to enforce LLM autonomy. Returns empty."""
    return []


def _planner_state_view(state: Dict[str, Any]) -> Dict[str, Any]:
    """Provide the planner with a compact but actionable view of the full state."""

    return {
        "raw_input": state.get("raw_input", ""),
        "context": state.get("context", ""),
        "structured_profile": state.get("structured_profile", {}),
        "parsed_input": state.get("parsed_input", {}),
        "profile": state.get("profile", {}),
        "long_term_memory": state.get("long_term_memory", {}),
        "footprint": state.get("footprint", {}),
        "external_context": state.get("external_context", {}),
        "knowledge_items": state.get("knowledge_items", []),
        "knowledge_sources": state.get("knowledge_sources", []),
        "candidate_options": state.get("candidate_options", {}),
        "working_recommendation": state.get("working_recommendation", {}),
        "ethical_assessment": state.get("ethical_assessment", {}),
        "explainability": state.get("explainability", {}),
        "current_plan": state.get("current_plan", []),
        "current_step": state.get("current_step", ""),
        "uncertainty_summary": state.get("uncertainty_summary", {}),
        "reflection_notes": state.get("reflection_notes", [])[-3:],
        "recent_tool_results": _recent_tool_summaries(state),
        "recent_agent_traces": _recent_agent_summaries(state),
        "fallback_flags": state.get("fallback_flags", {}),
    }


def _planner_validator(response: Dict[str, Any]) -> bool:
    if not isinstance(response, dict):
        return False
    if response.get("next_action") not in {"call_agent", "call_tool", "self_reflect", "finish"}:
        return False
    if not isinstance(response.get("plan", []), list):
        return False
    if not isinstance(response.get("current_step", ""), str):
        return False
    if not isinstance(response.get("observation_summary", ""), str):
        return False
    if not isinstance(response.get("known_information", []), list):
        return False
    if not isinstance(response.get("missing_information", []), list):
        return False
    if not isinstance(response.get("target", ""), str):
        return False
    if not isinstance(response.get("input", {}) or {}, dict):
        return False
    if not isinstance(response.get("reason", ""), str):
        return False
    if not isinstance(response.get("alternatives_considered", []), list):
        return False
    if not isinstance(response.get("plan_change_summary", ""), str):
        return False
    try:
        confidence = float(response.get("confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        return False
    if not 0.0 <= confidence <= 1.0:
        return False
    if not isinstance(response.get("uncertainty_reason", ""), str):
        return False
    if not isinstance(response.get("memory_influence", ""), str):
        return False
    return True


def _normalize_planner_decision(response: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "plan": _string_list(response.get("plan", [])),
        "current_step": str(response.get("current_step", "")).strip(),
        "observation_summary": str(response.get("observation_summary", "")).strip(),
        "known_information": _string_list(response.get("known_information", [])),
        "missing_information": _string_list(response.get("missing_information", [])),
        "next_action": response.get("next_action", "finish"),
        "target": str(response.get("target", "none") or "none").strip() or "none",
        "input": response.get("input", {}) or {},
        "reason": str(response.get("reason", "")).strip(),
        "alternatives_considered": _string_list(response.get("alternatives_considered", [])),
        "plan_change_summary": str(response.get("plan_change_summary", "")).strip(),
        "confidence": max(0.0, min(1.0, float(response.get("confidence", 0.0) or 0.0))),
        "uncertainty_reason": str(response.get("uncertainty_reason", "")).strip(),
        "memory_influence": str(response.get("memory_influence", "")).strip(),
    }


def _coerce_plan_fields(decision: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
    plan = decision.get("plan") or []
    plan = [str(item).strip() for item in plan if str(item).strip()]
    current_step = str(decision.get("current_step", "")).strip()

    if not current_step:
        if plan:
            current_step = plan[0]
        elif decision.get("next_action") == "finish":
            current_step = "finish"
        else:
            current_step = str(decision.get("target", "next_step") or "next_step").strip() or "next_step"

    if plan and current_step not in plan and decision.get("next_action") != "finish":
        plan = [current_step] + [item for item in plan if item != current_step]

    decision["plan"] = plan
    decision["current_step"] = current_step
    if not decision.get("known_information"):
        decision["known_information"] = _planner_known_information(state)
    if not decision.get("missing_information"):
        decision["missing_information"] = _planner_missing_information(state)
    return decision


def _planner_finish_is_acceptable(state: Dict[str, Any]) -> bool:
    """Soft finish gating: block only if major artifacts are totally missing.

    Quality issues are logged into uncertainty_summary for the LLM to see,
    but Python does not overrule a reasonable finish that has all core artifacts.
    """

    recommendation = state.get("working_recommendation") or {}
    has_recommendation = bool(recommendation.get("recommendation"))
    has_ethics = bool(state.get("ethical_assessment"))
    has_explanation = bool(state.get("explainability"))

    if not (has_recommendation and has_ethics and has_explanation):
        return False

    # Log soft quality warnings but do not hard-block finish.
    quality_issues = _state_quality_issues(state)
    if quality_issues:
        state.setdefault("uncertainty_summary", {})["soft_quality_warnings"] = quality_issues

    return True


def _planner_output_usable(
    decision: Dict[str, Any],
    state: Dict[str, Any],
    tool_names: set[str],
) -> bool:
    """Reject planner outputs that are structurally invalid or target unknown executors.

    Finish is allowed when the state is reasonably complete.
    Python blocks obviously broken finishes but does not overrule every imperfect one.
    """

    next_action = decision.get("next_action")
    target = decision.get("target", "none")
    if next_action == "call_agent":
        return target in AGENT_RUNNERS
    if next_action == "call_tool":
        return target in tool_names
    if next_action == "self_reflect":
        return target in {"none", "self_reflect"}
    if next_action == "finish":
        return _planner_finish_is_acceptable(state)
    return False


def _planner_prompt(client: LocalMCPClient, state: Dict[str, Any], remaining_steps: int) -> str:
    """Build the orchestrator planning prompt for one reasoning iteration."""

    planner_state = _planner_state_view(state)
    derived_assessment = {
        "known_information": _planner_known_information(state),
        "missing_information": _planner_missing_information(state),
        "quality_issues": _state_quality_issues(state),
        "suggested_plan_rewrite": _build_dynamic_plan(state),
        "remaining_steps": remaining_steps,
    }
    return f"""
{orchestrator_system_prompt(render_tool_catalog(client.list_tools()), json.dumps(AGENT_CATALOG, indent=2))}

Runtime planning requirements:
- Re-evaluate the full state on every loop iteration.
- The plan may be empty at the beginning.
- Rewrite the plan when new evidence changes the best strategy.
- Do not preserve a previous plan just because it already exists.
- If an output is weak, incomplete, inconsistent, or unsafe, prefer self_reflect or a corrective re-route over finishing.
- If a step is unnecessary, skip it.

Remaining step budget:
{remaining_steps}

Derived assessment:
{json.dumps(derived_assessment, indent=2)}

Planner state view:
{json.dumps(planner_state, indent=2)}
""".strip()


def _planner_fallback_decision(state: Dict[str, Any], remaining_steps: int) -> Dict[str, Any]:
    """Provide a safe fallback action when the planner fails, allowing LLM dominance."""
    known_information = _planner_known_information(state)
    missing_information = _planner_missing_information(state)

    if not state.get("working_recommendation"):
        return {
            "plan": state.get("current_plan", []),
            "current_step": "draft_or_revise_recommendation",
            "observation_summary": "The system lacks a grounded recommendation.",
            "known_information": known_information,
            "missing_information": missing_information,
            "next_action": "call_agent",
            "target": "recommendation_agent",
            "input": {},
            "reason": "Routing synthesis to the recommendation specialist.",
            "alternatives_considered": [],
            "plan_change_summary": "Fallback to recommendation agent.",
            "confidence": 0.6,
            "uncertainty_reason": "Missing recommendation.",
            "memory_influence": "",
        }

    if not state.get("ethical_assessment"):
        return {
            "plan": state.get("current_plan", []),
            "current_step": "ethical_review",
            "observation_summary": "No ethical review has been completed.",
            "known_information": known_information,
            "missing_information": missing_information,
            "next_action": "call_agent",
            "target": "ethical_agent",
            "input": {},
            "reason": "Routing to ethical validation.",
            "alternatives_considered": [],
            "plan_change_summary": "Fallback to ethical agent.",
            "confidence": 0.6,
            "uncertainty_reason": "Missing ethical review.",
            "memory_influence": "",
        }

    if not state.get("explainability"):
        return {
            "plan": state.get("current_plan", []),
            "current_step": "explain",
            "observation_summary": "No explanation trace has been generated.",
            "known_information": known_information,
            "missing_information": missing_information,
            "next_action": "call_agent",
            "target": "explainability_agent",
            "input": {},
            "reason": "Routing to explanation generation.",
            "alternatives_considered": [],
            "plan_change_summary": "Fallback to explainability.",
            "confidence": 0.6,
            "uncertainty_reason": "Missing explanation.",
            "memory_influence": "",
        }

    if _planner_finish_is_acceptable(state):
        return {
            "plan": state.get("current_plan", []),
            "current_step": "finish",
            "observation_summary": "State meets the acceptable quality bar.",
            "known_information": known_information,
            "missing_information": [],
            "next_action": "finish",
            "target": "none",
            "input": {},
            "reason": "Safe to finalize.",
            "alternatives_considered": [],
            "plan_change_summary": "Fallback finishing.",
            "confidence": 0.7,
            "uncertainty_reason": "",
            "memory_influence": "",
        }

    return {
        "plan": state.get("current_plan", []),
        "current_step": "self_reflect",
        "observation_summary": "State is confusing, prompting reflection.",
        "known_information": known_information,
        "missing_information": missing_information,
        "next_action": "self_reflect",
        "target": "self_reflect",
        "input": {},
        "reason": "Using reflection as a safe loop iteration.",
        "alternatives_considered": [],
        "plan_change_summary": "Fallback to reflection.",
        "confidence": 0.4,
        "uncertainty_reason": "No strong explicit route.",
        "memory_influence": "",
    }


def _planner_decide(client: LocalMCPClient, state: Dict[str, Any], remaining_steps: int) -> Dict[str, Any]:
    """Use the LLM as the primary planner and fall back only for unusable outputs."""

    # FIX: STRONG FINALIZATION HEURISTIC ("Good Enough" condition)
    # If we already have the core artifacts in acceptable state, do not let the LLM over-plan.
    has_rec = bool((state.get("working_recommendation") or {}).get("recommendation"))
    has_ethics = bool((state.get("ethical_assessment") or {}).get("approved"))
    has_exp = bool((state.get("explainability") or {}).get("user_explanation"))
    
    if has_rec and has_ethics and has_exp:
        missing_info = _planner_missing_information(state)
        # If missing info is minimal or we are about to hit step limit, force finalization
        if not missing_info or remaining_steps <= 2:
            return _coerce_plan_fields({
                "plan": [],
                "current_step": "finish",
                "observation_summary": "All required artifacts are present and acceptable.",
                "known_information": _planner_known_information(state),
                "missing_information": [],
                "next_action": "finish",
                "target": "none",
                "input": {},
                "reason": "Sufficient information and artifacts exist to finalize.",
                "alternatives_considered": [],
                "plan_change_summary": "Forced finalization because state is good enough.",
                "confidence": 0.9,
                "uncertainty_reason": "",
                "memory_influence": ""
            }, state)

    tool_names = {tool["name"] for tool in client.list_tools()}
    try:
        response = tool_impl._call_ollama_object_with_repair(
            _planner_prompt(client, state, remaining_steps),
            validator=_planner_validator,
            schema_instructions="""
- plan: array of strings
- current_step: string
- observation_summary: string
- known_information: array of strings
- missing_information: array of strings
- next_action: one of call_agent, call_tool, self_reflect, finish
- target: string
- input: object
- reason: string
- alternatives_considered: array of strings
- plan_change_summary: string
- confidence: number between 0 and 1
- uncertainty_reason: string
- memory_influence: string
""".strip(),
            model=tool_impl.OLLAMA_AGENT_MODEL,
        )
        decision = _coerce_plan_fields(_normalize_planner_decision(response), state)
        if _planner_output_usable(decision, state, tool_names):
            return decision
    except Exception:
        pass

    state.setdefault("fallback_flags", {})["orchestrator_planner_fallback"] = True
    return _coerce_plan_fields(_planner_fallback_decision(state, remaining_steps), state)

def _reflection_validator(response: Dict[str, Any]) -> bool:
    if not isinstance(response, dict):
        return False
    if not isinstance(response.get("reflection", ""), str):
        return False
    if not isinstance(response.get("plan_update", []), list):
        return False
    if not isinstance(response.get("issues_found", []), list):
        return False
    if not isinstance(response.get("recommended_next_step", ""), str):
        return False
    if response.get("recommended_next_action", "self_reflect") not in {"call_agent", "call_tool", "self_reflect", "finish"}:
        return False
    if not isinstance(response.get("recommended_target", "none"), str):
        return False
    if not isinstance(response.get("recommended_input", {}) or {}, dict):
        return False
    if not isinstance(response.get("uncertainty_reason", ""), str):
        return False
    if not isinstance(response.get("memory_influence", ""), str):
        return False
    try:
        float(response.get("confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        return False
    return True


def _self_reflect(client: LocalMCPClient, state: Dict[str, Any], triggering_decision: Dict[str, Any]) -> Dict[str, Any]:
    prompt = f"""
You are the reflective controller for a sustainability recommendation system.
Review the current shared state, current plan, recent outputs, uncertainty, and memory influence.
Your job is to critique quality and propose how the plan should adapt.
Do not assume the previous plan is still correct. If an output is weak, risky, or incomplete, propose a corrective next action.

Return JSON only with:
- reflection: string
- plan_update: array of strings
- issues_found: array of strings
- recommended_next_step: string
- recommended_next_action: one of call_agent, call_tool, self_reflect, finish
- recommended_target: string
- recommended_input: object
- confidence: number between 0 and 1
- uncertainty_reason: string
- memory_influence: string

Triggering decision:
{json.dumps(triggering_decision, indent=2)}

Planner state view:
{json.dumps(_planner_state_view(state), indent=2)}
""".strip()
    schema = """
- reflection: string
- plan_update: array of strings
- issues_found: array of strings
- recommended_next_step: string
- recommended_next_action: one of call_agent, call_tool, self_reflect, finish
- recommended_target: string
- recommended_input: object
- confidence: number between 0 and 1
- uncertainty_reason: string
- memory_influence: string
""".strip()
    try:
        note = tool_impl._call_ollama_object_with_repair(
            prompt,
            validator=_reflection_validator,
            schema_instructions=schema,
            model=tool_impl.OLLAMA_AGENT_MODEL,
        )
        result = {
            "reflection": str(note.get("reflection", "")).strip(),
            "plan_update": [str(item).strip() for item in note.get("plan_update", []) if str(item).strip()],
            "issues_found": [str(item).strip() for item in note.get("issues_found", []) if str(item).strip()],
            "recommended_next_step": str(note.get("recommended_next_step", "")).strip(),
            "recommended_next_action": str(note.get("recommended_next_action", "self_reflect")).strip() or "self_reflect",
            "recommended_target": str(note.get("recommended_target", "none")).strip() or "none",
            "recommended_input": note.get("recommended_input", {}) or {},
            "confidence": max(0.0, min(1.0, float(note.get("confidence", 0.0) or 0.0))),
            "uncertainty_reason": str(note.get("uncertainty_reason", "")).strip(),
            "memory_influence": str(note.get("memory_influence", "")).strip(),
        }
    except Exception:
        result = {
            "reflection": "Reflection fallback: prioritize completeness, coherence, and safer personalization.",
            "plan_update": list(state.get("current_plan", [])),
            "issues_found": [],
            "recommended_next_step": state.get("current_step", ""),
            "recommended_next_action": "self_reflect",
            "recommended_target": "none",
            "recommended_input": {},
            "confidence": 0.3,
            "uncertainty_reason": "The reflection model output was unavailable.",
            "memory_influence": "Memory influence could only be inferred from existing state.",
        }

    state.setdefault("reflection_notes", []).append(result)
    if result["plan_update"]:
        state["current_plan"] = result["plan_update"]
    state["uncertainty_summary"]["reflection"] = {
        "confidence": result["confidence"],
        "uncertainty_reason": result["uncertainty_reason"],
    }
    return result


def _agent_input_for(target: str, state: Dict[str, Any], override: Dict[str, Any] | None = None) -> Dict[str, Any]:
    payload = override or {}
    if target == "recommendation_agent":
        return {
            "raw_input": payload.get("raw_input", state.get("raw_input", "")),
            "structured_profile": payload.get("structured_profile", state.get("structured_profile", state.get("profile", {}))),
            "context": payload.get("context", state.get("context", "")),
        }
    if target == "ethical_agent":
        recommendation = (
            payload.get("recommendation")
            or state.get("working_recommendation")
            or {}
        )
        return {
            "recommendation": recommendation,
            "profile": payload.get("profile", state.get("profile", {})),
            "context": payload.get("context", state.get("context", "")),
        }
    if target == "explainability_agent":
        recommendation = (
            payload.get("recommendation")
            or state.get("working_recommendation")
            or {}
        )
        ethics = payload.get("ethics", state.get("ethical_assessment", {}))
        return {
            "recommendation": recommendation,
            "ethics": ethics,
            "footprint": payload.get("footprint", state.get("footprint", {})),
            "context": payload.get("context", state.get("context", "")),
        }
    return payload


def _handle_control_signal(signal: Dict[str, Any], target: str, state: Dict[str, Any]) -> None:
    """Route a structured control signal from an agent into orchestrator state."""

    signal_type = signal.get("type", "")
    source = signal.get("source_agent", target)
    reason = signal.get("reason", "")

    state["loopbacks"] = state.get("loopbacks", 0) + 1
    state.setdefault("reflection_notes", []).append({
        "source": f"control_signal:{source}",
        "type": signal_type,
        "reason": reason,
        "confidence": signal.get("confidence", 0.0),
    })

    if signal_type == "reject_and_request_revision":
        # Route back to recommendation agent with current context.
        state["current_plan"] = ["recommendation_revision"]
        state["current_step"] = "recommendation_revision"
    elif signal_type == "request_recomputation":
        # Determine the best reroute target based on source and state.
        if source == "explainability_agent":
            recommendation = state.get("working_recommendation") or {}
            if not recommendation.get("recommendation") or not str(recommendation.get("reasoning", "")).strip():
                state["current_plan"] = ["recommendation_revision"]
                state["current_step"] = "recommendation_revision"
            elif not state.get("ethical_assessment"):
                state["current_plan"] = ["ethical_review"]
                state["current_step"] = "ethical_review"
            else:
                state["current_plan"] = ["recommendation_revision"]
                state["current_step"] = "recommendation_revision"
        else:
            state["current_plan"] = ["recommendation_revision"]
            state["current_step"] = "recommendation_revision"


def _run_agent(target: str, decision_input: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
    runner = AGENT_RUNNERS[target]
    payload = _agent_input_for(target, state, decision_input)
    result = runner(payload, state)
    state.setdefault("agent_traces", []).append(result["trace"])
    _sync_state_from_tool_results(state)

    # --- Handle structured control signals ---
    control_signal = result.get("control_signal")
    if control_signal:
        _handle_control_signal(control_signal, target, state)
        return result

    # --- Normal result sync ---
    final_payload = result.get("final") or {}

    if target == "recommendation_agent":
        recommendation = _ensure_recommendation_payload(
            final_payload.get("recommendation"),
            state.get("working_recommendation", {}),
        )
        recommendation["memory_influence"] = final_payload.get("memory_influence", recommendation.get("memory_influence", ""))
        recommendation["uncertainty_reason"] = final_payload.get("uncertainty_reason", recommendation.get("uncertainty_reason", ""))
        state["working_recommendation"] = _safe_recommendation_payload(recommendation)
        state["uncertainty_summary"]["recommendation_agent"] = {
            "confidence": final_payload.get("confidence", 0.0),
            "uncertainty_reason": final_payload.get("uncertainty_reason", ""),
        }
    elif target == "ethical_agent":
        state["ethical_assessment"] = _safe_ethical_payload(
            final_payload,
            state.get("working_recommendation") or _default_recommendation(),
        )
        state["working_recommendation"] = state["ethical_assessment"]["final_recommendation"]
        state["uncertainty_summary"]["ethical_agent"] = {
            "confidence": state["ethical_assessment"].get("confidence", 0.0),
            "uncertainty_reason": state["ethical_assessment"].get("uncertainty_reason", ""),
        }
    elif target == "explainability_agent":
        state["explainability"] = _safe_explainability_payload(
            final_payload,
            state.get("working_recommendation") or _default_recommendation(),
            state,
        )
        state["uncertainty_summary"]["explainability_agent"] = {
            "confidence": state["explainability"].get("confidence", 0.0),
            "uncertainty_reason": state["explainability"].get("uncertainty_reason", ""),
        }
    return result


def _tool_input_for(target: str, state: Dict[str, Any], override: Dict[str, Any] | None = None) -> Dict[str, Any]:
    payload = dict(override or {})
    if target in {"get_user_memory", "retrieve_user_memory"}:
        payload.setdefault("user_id", state.get("user_id", "default_user"))
        payload.setdefault("limit", 5)
    elif target == "normalize_user_profile":
        payload.setdefault("profile", (state.get("parsed_input") or {}).get("normalized_profile", state.get("structured_profile", state.get("profile", {}))))
    elif target == "compute_footprint":
        payload.setdefault("profile", state.get("profile", {}))
    elif target == "collect_external_context":
        payload.setdefault("profile", state.get("profile", {}))
        payload.setdefault("context", state.get("context", "general"))
    elif target in {"get_knowledge_chunks", "retrieve_knowledge"}:
        payload.setdefault("context", state.get("context", "general"))
        payload.setdefault("profile", state.get("profile", {}))
        payload.setdefault("external_data", state.get("external_context", {}))
        payload.setdefault("top_k", 4)
    elif target == "evaluate_options":
        payload.setdefault("profile", state.get("profile", {}))
        payload.setdefault("context", state.get("context", "general"))
        payload.setdefault("knowledge", state.get("knowledge_items", []))
        payload.setdefault("external_data", state.get("external_context", {}))
    elif target == "generate_draft":
        payload.setdefault("profile", state.get("profile", {}))
        payload.setdefault("context", state.get("context", "general"))
        payload.setdefault("evaluation", state.get("candidate_options", {}))
        payload.setdefault("knowledge", state.get("knowledge_items", []))
        payload.setdefault("external_data", state.get("external_context", {}))
    elif target == "refine_recommendation":
        payload.setdefault("profile", state.get("profile", {}))
        payload.setdefault("context", state.get("context", "general"))
        payload.setdefault("recommendation", state.get("working_recommendation", {}))
        payload.setdefault("evaluation", state.get("candidate_options", {}))
        payload.setdefault("external_data", state.get("external_context", {}))
        payload.setdefault("knowledge", state.get("knowledge_items", []))
    return payload


def _call_tool(client: LocalMCPClient, target: str, arguments: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
    tool_input = _tool_input_for(target, state, arguments)
    response = client.call_tool(target, tool_input)
    response["arguments"] = tool_input
    state.setdefault("tool_results", []).append(response)
    _sync_state_from_tool_response(state, response)
    return response


def _attempt_missing_agent_outputs(state: Dict[str, Any]) -> None:
    """Use one last real agent pass before falling back to placeholder outputs."""

    if not (state.get("working_recommendation") or {}).get("recommendation"):
        result = recommendation_agent(
            state.get("raw_input", ""),
            state.get("profile", {}),
            state.get("context", ""),
            state,
        )
        state.setdefault("agent_traces", []).append(result["trace"])
        _sync_state_from_tool_results(state)
        recommendation = _ensure_recommendation_payload(
            result.get("final", {}).get("recommendation"),
            state.get("working_recommendation", {}),
        )
        state["working_recommendation"] = _safe_recommendation_payload(recommendation)

    if (state.get("working_recommendation") or {}).get("recommendation") and not state.get("ethical_assessment"):
        result = ethical_agent(
            state.get("working_recommendation", {}),
            state.get("profile", {}),
            state.get("context", ""),
            state,
        )
        state.setdefault("agent_traces", []).append(result["trace"])
        _sync_state_from_tool_results(state)
        state["ethical_assessment"] = _safe_ethical_payload(
            result.get("final", {}),
            state.get("working_recommendation") or _default_recommendation(),
        )
        state["working_recommendation"] = state["ethical_assessment"]["final_recommendation"]

    if not state.get("working_recommendation"):
        state["working_recommendation"] = {}

    if (state.get("working_recommendation") or {}).get("recommendation") and state.get("ethical_assessment") and not state.get("explainability"):
        result = explainability_agent(
            state.get("working_recommendation", {}),
            state.get("ethical_assessment", {}),
            state.get("footprint", {}),
            state.get("context", ""),
            state,
        )
        state.setdefault("agent_traces", []).append(result["trace"])
        _sync_state_from_tool_results(state)
        state["explainability"] = _safe_explainability_payload(
            result.get("final", {}),
            state.get("working_recommendation") or _default_recommendation(),
            state,
        )


def _finalize_outputs(client: LocalMCPClient, state: Dict[str, Any]) -> Dict[str, Any]:
    working_recommendation = _ensure_recommendation_payload(
        state.get("working_recommendation"),
        {},
    )
    if not working_recommendation.get("recommendation"):
        state["fallback_flags"]["recommendation_recovered"] = True
        working_recommendation = _recover_recommendation(client, state, state.get("context", "general"))
    working_recommendation = _safe_recommendation_payload(working_recommendation)
    state["working_recommendation"] = working_recommendation

    _attempt_missing_agent_outputs(state)

    if not state.get("ethical_assessment"):
        state["fallback_flags"]["ethical_defaulted"] = True
        state["ethical_assessment"] = _default_ethical(working_recommendation)
    state["ethical_assessment"] = _safe_ethical_payload(state.get("ethical_assessment"), working_recommendation)

    state["working_recommendation"] = _safe_recommendation_payload(
        state["ethical_assessment"].get("final_recommendation") or working_recommendation
    )
    state["ethical_assessment"]["final_recommendation"] = state["working_recommendation"]

    if not state.get("explainability"):
        state["fallback_flags"]["explainability_defaulted"] = True
        state["explainability"] = _default_explainability(state["working_recommendation"], _tools_used(state))
    state["explainability"] = _safe_explainability_payload(
        state.get("explainability"),
        state["working_recommendation"],
        state,
    )
    state["short_term_memory"] = _build_short_term_memory(state)


def _has_ui_complete_outputs(state: Dict[str, Any]) -> bool:
    return _planner_finish_is_acceptable(state)


def _run_baseline(
    client: LocalMCPClient,
    raw_input: str,
    structured_profile: Dict[str, Any],
    context: str,
    state: Dict[str, Any],
) -> Dict[str, Any]:
    del raw_input
    state["parsed_input"] = tool_impl.build_structured_parsed_input(structured_profile)

    normalized = client.call_tool(
        "normalize_user_profile",
        {"profile": state["parsed_input"]["normalized_profile"]},
    )
    state["tool_results"].append(normalized)
    _sync_state_from_tool_response(state, normalized)

    footprint = client.call_tool("compute_footprint", {"profile": normalized["payload"]})
    external = client.call_tool(
        "collect_external_context",
        {"profile": normalized["payload"], "context": context},
    )
    knowledge = client.call_tool(
        "retrieve_knowledge",
        {"context": context, "profile": normalized["payload"], "external_data": external["payload"], "top_k": 4},
    )
    option_evaluation = client.call_tool(
        "evaluate_options",
        {
            "profile": normalized["payload"],
            "context": context,
            "knowledge": knowledge["payload"].get("items", []),
            "external_data": external["payload"],
        },
    )
    draft = client.call_tool(
        "generate_draft",
        {
            "profile": normalized["payload"],
            "context": context,
            "evaluation": option_evaluation["payload"],
            "knowledge": knowledge["payload"].get("items", []),
            "external_data": external["payload"],
        },
    )
    recommendation = client.call_tool(
        "refine_recommendation",
        {
            "recommendation": draft["payload"],
            "profile": normalized["payload"],
            "context": context,
            "evaluation": option_evaluation["payload"],
            "knowledge": knowledge["payload"].get("items", []),
            "external_data": external["payload"],
        },
    )
    state["tool_results"].extend([footprint, external, knowledge, option_evaluation, draft, recommendation])
    _sync_state_from_tool_results(state)

    recommendation_payload = _safe_recommendation_payload(state["working_recommendation"])
    ethical_payload = _default_ethical(recommendation_payload)
    explainability_payload = _safe_explainability_payload(
        {
            "user_explanation": recommendation_payload.get("reasoning", ""),
            "technical_trace": "Baseline mode: recommendation was built from retrieval, option evaluation, drafting, and refinement tools.",
            "tools_used": _tools_used(state),
            "justification": recommendation_payload.get("reasoning", ""),
            "memory_influence": recommendation_payload.get("memory_influence", ""),
            "uncertainty_reason": recommendation_payload.get("uncertainty_reason", ""),
            "confidence": 0.7,
        },
        recommendation_payload,
        state,
    )
    state["working_recommendation"] = recommendation_payload
    state["ethical_assessment"] = ethical_payload
    state["explainability"] = explainability_payload
    state["short_term_memory"] = _build_short_term_memory(state)
    return {
        "recommendation": recommendation_payload,
        "ethical": ethical_payload,
        "explainability": explainability_payload,
        "agent_traces": [],
        "orchestrator_trace": [],
    }


def run_pipeline(
    profile: Dict[str, Any],
    context: str,
    *,
    raw_input: str | None = None,
    mode: str = "multi_agent",
    log_decision: bool = True,
    user_id: str = "default_user",
    status_callback: Callable[[str], None] | None = None,
) -> Dict[str, Any]:
    """Run either the baseline flow or the dynamic multi-agent planner loop."""

    client = LocalMCPClient()
    session = build_session_state(_format_raw_input(profile, raw_input), context, mode, user_id=user_id)  # type: ignore[arg-type]
    state = session.to_dict()
    if state.get("user_id") == "default_user":
        state["user_id"] = session.session_id
    state["raw_input"] = session.raw_input
    state["context"] = context
    state["structured_profile"] = dict(profile)
    state["parsed_input"] = tool_impl.build_structured_parsed_input(profile)

    # Deep NLU: enrich parsed_input with behavioral signals from free text.
    # Only runs when the user provided free text. Structured fields stay authoritative.
    user_text = (raw_input or "").strip()
    if user_text:
        if status_callback:
            status_callback("🧠 Understanding your situation...")
        nlu = interpret_user_input(user_text, profile)
        state["parsed_input"]["parsing_mode"] = "hybrid"
        for key in ("goals", "constraints", "preferences", "behaviors",
                    "past_failures", "contradictions", "risk_flags"):
            state["parsed_input"][key] = nlu.get(key, [])
        state["parsed_input"]["motivation_level"] = nlu.get("motivation_level", "medium")
        if nlu.get("understanding_summary"):
            state["parsed_input"]["understanding_summary"] = nlu["understanding_summary"]

    state["profile"] = {}
    state["tool_results"] = []
    state["fallback_flags"] = {}
    state["current_plan"] = []
    state["current_step"] = ""
    state["reflection_notes"] = []
    state["uncertainty_summary"] = {}
    state["candidate_options"] = {}
    state["working_recommendation"] = {}
    start = time.perf_counter()

    if mode == "baseline":
        outputs = _run_baseline(client, session.raw_input, profile, context, state)
    else:
        finished = False
        if status_callback:
            status_callback("📊 Building reasoning plan...")
        for step_index in range(MAX_STEPS):
            state["short_term_memory"] = _build_short_term_memory(state)
            remaining_steps = MAX_STEPS - step_index
            decision = _planner_decide(client, state, remaining_steps)
            decision_model = OrchestratorDecision(
                plan=decision["plan"],
                current_step=decision["current_step"],
                observation_summary=decision.get("observation_summary", ""),
                known_information=decision.get("known_information", []),
                missing_information=decision.get("missing_information", []),
                next_action=decision["next_action"],
                target=decision["target"],
                input=decision["input"],
                reason=decision["reason"],
                alternatives_considered=decision.get("alternatives_considered", []),
                plan_change_summary=decision.get("plan_change_summary", ""),
                confidence=decision["confidence"],
                uncertainty_reason=decision["uncertainty_reason"],
                memory_influence=decision["memory_influence"],
            )
            state["current_plan"] = decision["plan"]
            state["current_step"] = decision["current_step"]
            state["uncertainty_summary"]["orchestrator"] = {
                "confidence": decision["confidence"],
                "uncertainty_reason": decision["uncertainty_reason"],
            }
            state.setdefault("orchestrator_trace", []).append(asdict(decision_model))

            if decision["next_action"] == "finish":
                if status_callback:
                    status_callback("✅ Finalizing recommendation...")
                finished = True
                break

            if decision["next_action"] == "self_reflect":
                if status_callback:
                    status_callback("🤔 Reflecting on reasoning and revising plan...")
                _self_reflect(client, state, decision)
            elif decision["next_action"] == "call_tool":
                if status_callback:
                    status_callback("🌐 Gathering contextual data...")
                _call_tool(client, decision["target"], decision["input"], state)
            elif decision["next_action"] == "call_agent" and decision["target"] in AGENT_RUNNERS:
                if status_callback:
                    if decision["target"] == "recommendation_agent":
                        status_callback("🔍 Analyzing constraints and behavior...")
                    elif decision["target"] == "ethical_agent":
                        status_callback("⚖️ Validating realism and ethics...")
                    elif decision["target"] == "explainability_agent":
                        status_callback("📝 Generating explanation and trace...")
                    else:
                        status_callback(f"🤖 Calling {decision['target']}...")
                _run_agent(decision["target"], decision["input"], state)
            else:
                state["fallback_flags"]["invalid_planner_action"] = True

        if not finished and not _has_ui_complete_outputs(state):
            state["fallback_flags"]["max_steps_reached"] = True

        _finalize_outputs(client, state)
        outputs = {
            "recommendation": state["working_recommendation"],
            "ethical": state["ethical_assessment"],
            "explainability": state["explainability"],
            "agent_traces": state["agent_traces"],
            "orchestrator_trace": state["orchestrator_trace"],
        }

    state["fallback_triggered"] = bool(state.get("fallback_flags")) or any(
        trace.get("fallback_triggered") for trace in outputs["agent_traces"]
    )
    state["execution_time_ms"] = round((time.perf_counter() - start) * 1000, 2)
    state["working_recommendation"] = outputs["ethical"]["final_recommendation"]
    state["external_context"] = state.get("external_context", {})
    state["external_data"] = state["external_context"]
    state["short_term_memory"] = _build_short_term_memory(state)

    log_record = {
        "session_id": state["session_id"],
        "mode": mode,
        "context": context,
        "input": session.raw_input,
        "normalized_profile": state.get("profile", {}),
        "orchestrator_trace": state.get("orchestrator_trace", []),
        "current_plan": state.get("current_plan", []),
        "reflection_notes": state.get("reflection_notes", []),
        "tool_calls": state.get("tool_results", []),
        "memory_retrieved": state.get("long_term_memory", {}),
        "uncertainty_summary": state.get("uncertainty_summary", {}),
        "candidate_options": state.get("candidate_options", {}),
        "working_recommendation": state.get("working_recommendation", {}),
        "severity": outputs["ethical"]["severity"],
        "explanation": outputs["explainability"]["user_explanation"],
        "sustainability_score": state["working_recommendation"].get("sustainability_score", 0.0),
        "confidence": state["working_recommendation"].get("confidence_score", 0.0),
        "execution_time_ms": state["execution_time_ms"],
        "knowledge_sources_used": state.get("knowledge_sources", []),
        "agent_traces": outputs["agent_traces"],
        "fallback_triggered": state["fallback_triggered"],
        "fallback_flags": state.get("fallback_flags", {}),
    }

    if log_decision:
        client.call_tool("log_decision", {"data": log_record})
        client.call_tool(
            "store_user_memory",
            {
                "user_id": state["user_id"],
                "recommendation": state["working_recommendation"],
                "accepted": None,
                "context": context,
                "profile": state.get("profile", {}),
                "confidence": state["working_recommendation"].get("confidence_score", 0.0),
                "outcome_summary": outputs["explainability"].get("justification", ""),
            },
        )

    ethical_model = EthicalAssessment(
        approved=outputs["ethical"]["approved"],
        severity=outputs["ethical"]["severity"],
        issues=outputs["ethical"]["issues"],
        ethical_analysis=outputs["ethical"]["ethical_analysis"],
        final_recommendation=outputs["ethical"]["final_recommendation"],
        uncertainty_reason=outputs["ethical"].get("uncertainty_reason", ""),
        memory_influence=outputs["ethical"].get("memory_influence", ""),
        confidence=outputs["ethical"]["confidence"],
    )
    explain_model = ExplainabilityBundle(
        user_explanation=outputs["explainability"]["user_explanation"],
        technical_trace=outputs["explainability"]["technical_trace"],
        tools_used=outputs["explainability"]["tools_used"],
        justification=outputs["explainability"]["justification"],
        memory_influence=outputs["explainability"].get("memory_influence", ""),
        uncertainty_reason=outputs["explainability"].get("uncertainty_reason", ""),
        confidence=outputs["explainability"]["confidence"],
    )

    result = PipelineResult(
        session_id=state["session_id"],
        mode=mode,  # type: ignore[arg-type]
        context=context,
        profile=state.get("profile", {}),
        parsed_input=state.get("parsed_input", {}),
        footprint=state.get("footprint", {}),
        external_context=state.get("external_context", {}),
        working_recommendation=state.get("working_recommendation", {}),
        ethical_assessment=asdict(ethical_model),
        explainability=asdict(explain_model),
        agent_traces=outputs["agent_traces"],
        orchestrator_trace=state.get("orchestrator_trace", []),
        tool_calls=state.get("tool_results", []),
        knowledge_sources=state.get("knowledge_sources", []),
        short_term_memory=state.get("short_term_memory", {}),
        long_term_memory=state.get("long_term_memory", {}),
        uncertainty_summary=state.get("uncertainty_summary", {}),
        fallback_triggered=state["fallback_triggered"],
        loopbacks=state.get("loopbacks", 0),
        execution_time_ms=state["execution_time_ms"],
        log_record=log_record,
    ).to_dict()

    result["external_data"] = result["external_context"]
    result["recommendation"] = result["working_recommendation"]
    result["recommendation_final"] = result["working_recommendation"]
    result["ethics"] = result["ethical_assessment"]
    result["explanation"] = result["explainability"]["user_explanation"]
    result["motivation"] = result["explainability"]["justification"]
    result["knowledge"] = state.get("knowledge_items", [])
    result["knowledge_source_details"] = state.get("knowledge_source_details", [])
    result["current_plan"] = state.get("current_plan", [])
    result["reflection_notes"] = state.get("reflection_notes", [])
    return result
