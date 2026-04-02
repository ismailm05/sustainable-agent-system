"""Dynamic orchestrator for the agentic sustainability assistant."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from typing import Any, Callable, Dict

from agents.ethical_agent import ethical_agent
from agents.explainability_agent import explainability_agent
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
        "responsibility": "understand the user, use memory and tools, and draft or refine a grounded recommendation",
    },
    {
        "name": "ethical_agent",
        "responsibility": "critique a recommendation for autonomy, fairness, realism, accessibility, and proportionality",
    },
    {
        "name": "explainability_agent",
        "responsibility": "produce a user explanation and technical trace with explicit mention of evidence and tools",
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
MAX_STEPS = 5
DEFAULT_COGNITIVE_PLAN = [
    "retrieve_memory",
    "understand_user",
    "generate_recommendation",
    "validate_ethics",
    "explain",
]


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
    elif tool_name == "get_knowledge_chunks":
        state["knowledge_items"] = payload.get("items", [])
        state["knowledge_sources"] = payload.get("sources", [])
        state["knowledge_source_details"] = payload.get("source_details", [])
    elif tool_name == "generate_recommendation":
        state["recommendation_initial"] = payload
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
        "recommendation_initial": state.get("recommendation_initial", {}),
        "recommendation_final": state.get("recommendation_final", {}),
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

    if (not state.get("profile") or not state.get("profile_normalized")) and state.get("parsed_input", {}).get("normalized_profile"):
        response = client.call_tool(
            "normalize_user_profile",
            {"profile": state["parsed_input"]["normalized_profile"]},
        )
        state["tool_results"].append(response)
        _sync_state_from_tool_response(state, response)

    if not state.get("external_context"):
        response = client.call_tool(
            "collect_external_context",
            {"profile": state.get("profile", {}), "context": context},
        )
        state["tool_results"].append(response)
        _sync_state_from_tool_response(state, response)

    if not state.get("knowledge_items"):
        response = client.call_tool(
            "get_knowledge_chunks",
            {"context": context, "profile": state.get("profile", {}), "top_k": 4},
        )
        state["tool_results"].append(response)
        _sync_state_from_tool_response(state, response)

    response = client.call_tool(
        "generate_recommendation",
        {
            "profile": state.get("profile", {}),
            "context": context,
            "knowledge": state.get("knowledge_items", []),
            "external_data": state.get("external_context", {}),
        },
    )
    state["tool_results"].append(response)
    _sync_state_from_tool_response(state, response)
    return _safe_recommendation_payload(response.get("payload", {}))


def _planner_validator(response: Dict[str, Any]) -> bool:
    if not isinstance(response, dict):
        return False
    if response.get("next_action") not in {"call_agent", "call_tool", "self_reflect", "finish"}:
        return False
    if not isinstance(response.get("plan", []), list):
        return False
    if not isinstance(response.get("current_step", ""), str):
        return False
    if not isinstance(response.get("target", ""), str):
        return False
    if not isinstance(response.get("input", {}) or {}, dict):
        return False
    if not isinstance(response.get("reason", ""), str):
        return False
    try:
        float(response.get("confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        return False
    if not isinstance(response.get("uncertainty_reason", ""), str):
        return False
    if not isinstance(response.get("memory_influence", ""), str):
        return False
    return True


def _normalize_planner_decision(response: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "plan": [str(item).strip() for item in response.get("plan", []) if str(item).strip()],
        "current_step": str(response.get("current_step", "")).strip(),
        "next_action": response.get("next_action", "finish"),
        "target": str(response.get("target", "none") or "none").strip() or "none",
        "input": response.get("input", {}) or {},
        "reason": str(response.get("reason", "")).strip(),
        "confidence": max(0.0, min(1.0, float(response.get("confidence", 0.0) or 0.0))),
        "uncertainty_reason": str(response.get("uncertainty_reason", "")).strip(),
        "memory_influence": str(response.get("memory_influence", "")).strip(),
    }


def _coerce_plan_fields(decision: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
    plan = decision.get("plan") or list(state.get("current_plan", [])) or list(DEFAULT_COGNITIVE_PLAN)
    current_step = decision.get("current_step") or state.get("current_step") or plan[0]
    decision["plan"] = [str(item).strip() for item in plan if str(item).strip()] or list(DEFAULT_COGNITIVE_PLAN)
    decision["current_step"] = str(current_step).strip() or decision["plan"][0]
    return decision


def _planner_finish_is_acceptable(state: Dict[str, Any]) -> bool:
    return bool(
        state.get("recommendation_initial", {}).get("recommendation")
        and state.get("ethical_assessment")
        and state.get("explainability")
    )


def _planner_fallback_decision(state: Dict[str, Any], remaining_steps: int) -> Dict[str, Any]:
    """Return the next deterministic execution decision for the core workflow."""

    plan = list(state.get("current_plan", [])) or [
        "generate_recommendation",
        "validate_ethics",
        "explain",
    ]
    memory_influence = (
        "Long-term memory is available and will influence personalization through the specialist agents."
        if state.get("long_term_memory")
        else "Long-term memory is not yet loaded, so the recommendation agent will gather it as part of its work."
    )
    if not state.get("recommendation_initial"):
        return {
            "plan": plan,
            "current_step": "generate_recommendation",
            "next_action": "call_agent",
            "target": "recommendation_agent",
            "input": {},
            "reason": "The system still needs a grounded recommendation before critique or explanation can proceed.",
            "confidence": 0.85,
            "uncertainty_reason": "Some ambiguity may still exist in the user's constraints until the recommendation agent grounds the evidence.",
            "memory_influence": memory_influence,
        }
    if not state.get("ethical_assessment"):
        return {
            "plan": plan,
            "current_step": "validate_ethics",
            "next_action": "call_agent",
            "target": "ethical_agent",
            "input": {},
            "reason": "The recommendation should be critiqued and revised if needed before the system explains it.",
            "confidence": 0.88,
            "uncertainty_reason": "The system cannot safely finish without an ethical assessment.",
            "memory_influence": "Any available user history should influence proportionality during ethical review.",
        }
    if not state.get("explainability"):
        return {
            "plan": plan,
            "current_step": "explain",
            "next_action": "call_agent",
            "target": "explainability_agent",
            "input": {},
            "reason": "The final recommendation and ethical review exist, so the remaining task is to explain them clearly.",
            "confidence": 0.9,
            "uncertainty_reason": "The user-facing rationale is still missing.",
            "memory_influence": "Memory should be surfaced clearly in the final explanation if it shaped personalization.",
        }
    return {
        "plan": plan,
        "current_step": "finish",
        "next_action": "finish",
        "target": "none",
        "input": {},
        "reason": "The core recommendation, ethics, and explainability artifacts are complete.",
        "confidence": 0.95,
        "uncertainty_reason": "",
        "memory_influence": "Memory has already been incorporated as far as the available state allowed.",
    }


def _planner_decide(client: LocalMCPClient, state: Dict[str, Any], remaining_steps: int) -> Dict[str, Any]:
    del client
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

Return JSON only with:
- reflection: string
- plan_update: array of strings
- issues_found: array of strings
- recommended_next_step: string
- confidence: number between 0 and 1
- uncertainty_reason: string
- memory_influence: string

Triggering decision:
{json.dumps(triggering_decision, indent=2)}

Current state:
{json.dumps(state, indent=2)}
""".strip()
    schema = """
- reflection: string
- plan_update: array of strings
- issues_found: array of strings
- recommended_next_step: string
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
            or state.get("recommendation_final")
            or state.get("recommendation_initial")
            or state.get("revised_recommendation")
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
            or state.get("recommendation_final")
            or state.get("recommendation_initial")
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


def _run_agent(target: str, decision_input: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
    runner = AGENT_RUNNERS[target]
    payload = _agent_input_for(target, state, decision_input)
    result = runner(payload, state)
    state.setdefault("agent_traces", []).append(result["trace"])
    _sync_state_from_tool_results(state)

    if target == "recommendation_agent":
        final_payload = result.get("final", {})
        recommendation = _ensure_recommendation_payload(
            final_payload.get("recommendation"),
            state.get("recommendation_initial", {}),
        )
        recommendation["memory_influence"] = final_payload.get("memory_influence", recommendation.get("memory_influence", ""))
        recommendation["uncertainty_reason"] = final_payload.get("uncertainty_reason", recommendation.get("uncertainty_reason", ""))
        state["recommendation_initial"] = _safe_recommendation_payload(recommendation)
        state["uncertainty_summary"]["recommendation_agent"] = {
            "confidence": final_payload.get("confidence", 0.0),
            "uncertainty_reason": final_payload.get("uncertainty_reason", ""),
        }
    elif target == "ethical_agent":
        state["ethical_assessment"] = _safe_ethical_payload(
            result.get("final", {}),
            state.get("recommendation_initial") or state.get("recommendation_final") or _default_recommendation(),
        )
        state["recommendation_final"] = state["ethical_assessment"]["final_recommendation"]
        state["uncertainty_summary"]["ethical_agent"] = {
            "confidence": state["ethical_assessment"].get("confidence", 0.0),
            "uncertainty_reason": state["ethical_assessment"].get("uncertainty_reason", ""),
        }
    elif target == "explainability_agent":
        state["explainability"] = _safe_explainability_payload(
            result.get("final", {}),
            state.get("recommendation_final") or state.get("recommendation_initial") or _default_recommendation(),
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
        payload.setdefault("profile", state.get("parsed_input", {}).get("normalized_profile", state.get("structured_profile", state.get("profile", {}))))
    elif target == "compute_footprint":
        payload.setdefault("profile", state.get("profile", {}))
    elif target == "collect_external_context":
        payload.setdefault("profile", state.get("profile", {}))
        payload.setdefault("context", state.get("context", "general"))
    elif target == "get_knowledge_chunks":
        payload.setdefault("context", state.get("context", "general"))
        payload.setdefault("profile", state.get("profile", {}))
        payload.setdefault("top_k", 4)
    elif target == "generate_recommendation":
        payload.setdefault("profile", state.get("profile", {}))
        payload.setdefault("context", state.get("context", "general"))
        payload.setdefault("knowledge", state.get("knowledge_items", []))
        payload.setdefault("external_data", state.get("external_context", {}))
    return payload


def _call_tool(client: LocalMCPClient, target: str, arguments: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
    response = client.call_tool(target, _tool_input_for(target, state, arguments))
    state.setdefault("tool_results", []).append(response)
    _sync_state_from_tool_response(state, response)
    return response


def _attempt_missing_agent_outputs(state: Dict[str, Any]) -> None:
    """Use one last real agent pass before falling back to placeholder outputs."""

    if not state.get("recommendation_initial", {}).get("recommendation"):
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
            state.get("recommendation_initial", {}),
        )
        state["recommendation_initial"] = _safe_recommendation_payload(recommendation)

    if state.get("recommendation_initial", {}).get("recommendation") and not state.get("ethical_assessment"):
        result = ethical_agent(
            state.get("recommendation_initial", {}),
            state.get("profile", {}),
            state.get("context", ""),
            state,
        )
        state.setdefault("agent_traces", []).append(result["trace"])
        _sync_state_from_tool_results(state)
        state["ethical_assessment"] = _safe_ethical_payload(
            result.get("final", {}),
            state.get("recommendation_initial") or _default_recommendation(),
        )
        state["recommendation_final"] = state["ethical_assessment"]["final_recommendation"]

    if not state.get("recommendation_final"):
        state["recommendation_final"] = state.get("recommendation_initial", {})

    if state.get("recommendation_final", {}).get("recommendation") and state.get("ethical_assessment") and not state.get("explainability"):
        result = explainability_agent(
            state.get("recommendation_final", {}),
            state.get("ethical_assessment", {}),
            state.get("footprint", {}),
            state.get("context", ""),
            state,
        )
        state.setdefault("agent_traces", []).append(result["trace"])
        _sync_state_from_tool_results(state)
        state["explainability"] = _safe_explainability_payload(
            result.get("final", {}),
            state.get("recommendation_final") or _default_recommendation(),
            state,
        )


def _finalize_outputs(client: LocalMCPClient, state: Dict[str, Any]) -> Dict[str, Any]:
    recommendation_initial = _ensure_recommendation_payload(
        state.get("recommendation_initial"),
        state.get("recommendation_final"),
    )
    if not recommendation_initial.get("recommendation"):
        state["fallback_flags"]["recommendation_recovered"] = True
        recommendation_initial = _recover_recommendation(client, state, state.get("context", "general"))
    recommendation_initial = _safe_recommendation_payload(recommendation_initial)
    state["recommendation_initial"] = recommendation_initial

    _attempt_missing_agent_outputs(state)

    if not state.get("ethical_assessment"):
        state["fallback_flags"]["ethical_defaulted"] = True
        state["ethical_assessment"] = _default_ethical(recommendation_initial)
    state["ethical_assessment"] = _safe_ethical_payload(state.get("ethical_assessment"), recommendation_initial)

    state["recommendation_final"] = _safe_recommendation_payload(
        state["ethical_assessment"].get("final_recommendation") or recommendation_initial
    )
    state["ethical_assessment"]["final_recommendation"] = state["recommendation_final"]

    if not state.get("explainability"):
        state["fallback_flags"]["explainability_defaulted"] = True
        state["explainability"] = _default_explainability(state["recommendation_final"], _tools_used(state))
    state["explainability"] = _safe_explainability_payload(
        state.get("explainability"),
        state["recommendation_final"],
        state,
    )
    state["short_term_memory"] = _build_short_term_memory(state)


def _has_ui_complete_outputs(state: Dict[str, Any]) -> bool:
    return bool(
        state.get("recommendation_initial", {}).get("recommendation")
        and state.get("ethical_assessment")
        and state.get("explainability")
    )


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
        "get_knowledge_chunks",
        {"context": context, "profile": normalized["payload"], "top_k": 4},
    )
    recommendation = client.call_tool(
        "generate_recommendation",
        {
            "profile": normalized["payload"],
            "context": context,
            "knowledge": knowledge["payload"].get("items", []),
            "external_data": external["payload"],
        },
    )
    state["tool_results"].extend([footprint, external, knowledge, recommendation])
    _sync_state_from_tool_results(state)

    recommendation_payload = _safe_recommendation_payload(state["recommendation_initial"])
    ethical_payload = _default_ethical(recommendation_payload)
    explainability_payload = _safe_explainability_payload(
        {
            "user_explanation": recommendation_payload.get("reasoning", ""),
            "technical_trace": "Baseline mode: recommendation generation tools only.",
            "tools_used": _tools_used(state),
            "justification": recommendation_payload.get("reasoning", ""),
            "memory_influence": recommendation_payload.get("memory_influence", ""),
            "uncertainty_reason": recommendation_payload.get("uncertainty_reason", ""),
            "confidence": 0.7,
        },
        recommendation_payload,
        state,
    )
    state["recommendation_final"] = recommendation_payload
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
    state["profile"] = {}
    state["tool_results"] = []
    state["fallback_flags"] = {}
    state["current_plan"] = []
    state["current_step"] = ""
    state["reflection_notes"] = []
    state["uncertainty_summary"] = {}
    start = time.perf_counter()

    if mode == "baseline":
        outputs = _run_baseline(client, session.raw_input, profile, context, state)
    else:
        finished = False
        for step_index in range(MAX_STEPS):
            state["short_term_memory"] = _build_short_term_memory(state)
            remaining_steps = MAX_STEPS - step_index
            decision = _planner_decide(client, state, remaining_steps)
            decision_model = OrchestratorDecision(
                plan=decision["plan"],
                current_step=decision["current_step"],
                next_action=decision["next_action"],
                target=decision["target"],
                input=decision["input"],
                reason=decision["reason"],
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
                finished = True
                break

            if decision["next_action"] == "self_reflect":
                _self_reflect(client, state, decision)
            elif decision["next_action"] == "call_tool":
                _call_tool(client, decision["target"], decision["input"], state)
            elif decision["next_action"] == "call_agent" and decision["target"] in AGENT_RUNNERS:
                _run_agent(decision["target"], decision["input"], state)
            else:
                state["fallback_flags"]["invalid_planner_action"] = True

        if not finished and not _has_ui_complete_outputs(state):
            state["fallback_flags"]["max_steps_reached"] = True

        _finalize_outputs(client, state)
        outputs = {
            "recommendation": state["recommendation_initial"],
            "ethical": state["ethical_assessment"],
            "explainability": state["explainability"],
            "agent_traces": state["agent_traces"],
            "orchestrator_trace": state["orchestrator_trace"],
        }

    state["fallback_triggered"] = bool(state.get("fallback_flags")) or any(
        trace.get("fallback_triggered") for trace in outputs["agent_traces"]
    )
    state["execution_time_ms"] = round((time.perf_counter() - start) * 1000, 2)
    state["recommendation_final"] = outputs["ethical"]["final_recommendation"]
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
        "recommendation_initial": state.get("recommendation_initial", {}),
        "recommendation_final": state.get("recommendation_final", {}),
        "severity": outputs["ethical"]["severity"],
        "explanation": outputs["explainability"]["user_explanation"],
        "sustainability_score": state["recommendation_final"].get("sustainability_score", 0.0),
        "confidence": state["recommendation_final"].get("confidence_score", 0.0),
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
                "recommendation": state["recommendation_final"],
                "accepted": None,
                "context": context,
                "profile": state.get("profile", {}),
                "confidence": state["recommendation_final"].get("confidence_score", 0.0),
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
        recommendation_initial=state.get("recommendation_initial", {}),
        recommendation_final=state.get("recommendation_final", {}),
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
    result["recommendation"] = result["recommendation_final"]
    result["ethics"] = result["ethical_assessment"]
    result["explanation"] = result["explainability"]["user_explanation"]
    result["motivation"] = result["explainability"]["justification"]
    result["knowledge"] = state.get("knowledge_items", [])
    result["knowledge_source_details"] = state.get("knowledge_source_details", [])
    result["current_plan"] = state.get("current_plan", [])
    result["reflection_notes"] = state.get("reflection_notes", [])
    return result
