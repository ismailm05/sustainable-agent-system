"""Decision package synthesis with optional LLM refinement."""

from __future__ import annotations

import json
from typing import Any, Dict

from mcp_server.toolkit.llm import OLLAMA_AGENT_MODEL, call_llm_json


def build_decision_package(
    *,
    context: str,
    profile: Dict[str, Any],
    parsed_input: Dict[str, Any],
    memory: Dict[str, Any],
    evidence_bundle: Dict[str, Any],
    ranking: Dict[str, Any],
    tool_results: list[Dict[str, Any]],
    selected_action_id: str = "",
    reasoning_override: str = "",
    next_feedback_override: str = "",
) -> Dict[str, Any]:
    best_action = dict(ranking.get("best_action", {}))
    fallback_action = dict(ranking.get("fallback_action", {}))
    if selected_action_id:
        chosen = next(
            (dict(item) for item in ranking.get("candidate_actions", []) if item.get("id") == selected_action_id),
            None,
        )
        if chosen:
            fallback_pool = [
                dict(item) for item in ranking.get("candidate_actions", []) if item.get("id") != selected_action_id
            ]
            best_action = chosen
            fallback_action = fallback_pool[0] if fallback_pool else fallback_action
    citations = _merge_citations(best_action, fallback_action, ranking.get("rejected_actions", []), evidence_bundle)
    live_context_summary = _build_live_context_summary(context, evidence_bundle)
    base_package = {
        "best_action": best_action,
        "fallback_action": fallback_action,
        "candidate_actions": ranking.get("candidate_actions", []),
        "rejected_actions": ranking.get("rejected_actions", []),
        "evidence_summary": _build_evidence_summary(evidence_bundle),
        "live_context_summary": live_context_summary,
        "reasoning_summary": reasoning_override.strip()
        or str(ranking.get("reasoning_summary", "")).strip()
        or _default_reasoning(best_action, fallback_action, parsed_input, memory),
        "citations": citations,
        "uncertainty": _build_uncertainty(tool_results, evidence_bundle, best_action),
        "next_feedback_question": next_feedback_override.strip() or _next_feedback_question(context, best_action),
    }

    try:
        llm_package = call_llm_json(
            _decision_prompt(context, profile, parsed_input, memory, evidence_bundle, ranking),
            validator=_validate_package,
            model=OLLAMA_AGENT_MODEL,
        )
        base_package["reasoning_summary"] = str(
            llm_package.get("reasoning_summary", base_package["reasoning_summary"])
        ).strip()
        base_package["next_feedback_question"] = str(
            llm_package.get("next_feedback_question", base_package["next_feedback_question"])
        ).strip()
    except Exception:
        pass

    return base_package


def _decision_prompt(
    context: str,
    profile: Dict[str, Any],
    parsed_input: Dict[str, Any],
    memory: Dict[str, Any],
    evidence_bundle: Dict[str, Any],
    ranking: Dict[str, Any],
) -> str:
    return f"""
You are the single decision agent in an evidence-grounded sustainability system.
You must explain the final decision honestly and clearly.

Return JSON only:
{{
  "reasoning_summary": "4-6 sentence explanation of why the best action was selected over the others, explicitly mentioning real evidence, constraints, and memory.",
  "next_feedback_question": "one practical follow-up question for the user"
}}

Decision context:
{json.dumps(
    {
        "context": context,
        "profile": profile,
        "parsed_input": parsed_input,
        "memory": memory,
        "evidence_bundle": evidence_bundle,
        "ranking": ranking,
    },
    indent=2,
    ensure_ascii=True,
)}
""".strip()


def _validate_package(payload: Dict[str, Any]) -> bool:
    return isinstance(payload.get("reasoning_summary"), str) and isinstance(payload.get("next_feedback_question"), str)


def _default_reasoning(
    best_action: Dict[str, Any],
    fallback_action: Dict[str, Any],
    parsed_input: Dict[str, Any],
    memory: Dict[str, Any],
) -> str:
    constraints = parsed_input.get("constraints", []) if isinstance(parsed_input.get("constraints"), list) else []
    past_failures = parsed_input.get("past_failures", []) if isinstance(parsed_input.get("past_failures"), list) else []
    rejected = memory.get("rejected_actions", [])
    parts = []
    if best_action:
        parts.append(
            f"The system selected '{best_action.get('title', 'the top action')}' because it had the highest combined score "
            f"({best_action.get('total_score', 0.0):.3f}) across impact, feasibility, comfort, and evidence support."
        )
    if constraints:
        parts.append("Key user constraints considered: " + ", ".join(str(item) for item in constraints[:3]) + ".")
    if past_failures:
        parts.append("Past failures were used to avoid repeating weak advice: " + ", ".join(str(item) for item in past_failures[:2]) + ".")
    if rejected:
        parts.append("Stored feedback history also penalized previously rejected action patterns.")
    if fallback_action and fallback_action.get("id") != best_action.get("id"):
        parts.append(f"The fallback option is '{fallback_action.get('title', 'fallback')}' in case the main action feels too difficult this week.")
    return " ".join(parts)


def _build_evidence_summary(evidence_bundle: Dict[str, Any]) -> list[str]:
    summary: list[str] = []
    if evidence_bundle.get("location"):
        summary.append(f"Location resolved as {evidence_bundle['location'].get('label', evidence_bundle['location'].get('resolved_name', 'unknown'))}.")
    if evidence_bundle.get("weather"):
        weather = evidence_bundle["weather"]
        summary.append(
            f"Live weather: {weather.get('condition', 'unknown')} at {weather.get('temperature_c', 0.0):.1f} C."
        )
    if evidence_bundle.get("grid_intensity"):
        grid = evidence_bundle["grid_intensity"]
        summary.append(
            f"Grid carbon intensity: {grid.get('carbon_intensity_gco2eq_kwh', 0.0):.0f} gCO2e/kWh in zone {grid.get('zone', 'unknown')}."
        )
    route_options = evidence_bundle.get("route_options", {}).get("options", [])
    if route_options:
        summary.append(f"Route comparison used {len(route_options)} live route options.")
    docs = evidence_bundle.get("trusted_documents", {}).get("items", [])
    if docs:
        summary.append(f"Trusted corpus retrieval added {len(docs)} supporting evidence chunks.")
    news = evidence_bundle.get("news_briefs", {}).get("articles", [])
    if news:
        summary.append(f"Recent public reporting added {len(news)} current articles.")
    return summary


def _build_live_context_summary(context: str, evidence_bundle: Dict[str, Any]) -> Dict[str, Any]:
    summary = {"context": context}
    if evidence_bundle.get("location"):
        summary["location"] = evidence_bundle["location"].get("label", "")
    if evidence_bundle.get("weather"):
        summary["weather"] = {
            "condition": evidence_bundle["weather"].get("condition", ""),
            "temperature_c": evidence_bundle["weather"].get("temperature_c", 0.0),
        }
    if evidence_bundle.get("grid_intensity"):
        summary["grid"] = {
            "zone": evidence_bundle["grid_intensity"].get("zone", ""),
            "carbon_intensity_gco2eq_kwh": evidence_bundle["grid_intensity"].get("carbon_intensity_gco2eq_kwh", 0.0),
        }
    if evidence_bundle.get("route_options"):
        summary["route_modes"] = [item.get("mode", "") for item in evidence_bundle["route_options"].get("options", [])]
    return summary


def _build_uncertainty(
    tool_results: list[Dict[str, Any]],
    evidence_bundle: Dict[str, Any],
    best_action: Dict[str, Any],
) -> Dict[str, Any]:
    failed_tools = [item.get("tool_name", "unknown") for item in tool_results if not item.get("success")]
    evidence_count = len(_merge_citations(best_action, {}, [], evidence_bundle))
    return {
        "failed_tools": failed_tools,
        "insufficient_live_data": not bool(evidence_bundle.get("weather") or evidence_bundle.get("grid_intensity") or evidence_bundle.get("route_options")),
        "evidence_count": evidence_count,
        "confidence": best_action.get("total_score", 0.0),
    }


def _next_feedback_question(context: str, best_action: Dict[str, Any]) -> str:
    action_title = best_action.get("title", "this action")
    if context == "mobility":
        return f"After trying {action_title.lower()}, what made it easy or difficult in real life?"
    if context == "digital":
        return f"Did {action_title.lower()} affect your experience enough that you would keep it next week?"
    return f"Did {action_title.lower()} feel realistic enough to repeat next week?"


def _merge_citations(
    best_action: Dict[str, Any],
    fallback_action: Dict[str, Any],
    rejected_actions: list[Dict[str, Any]],
    evidence_bundle: Dict[str, Any],
) -> list[Dict[str, Any]]:
    citations = []
    seen = set()
    for source in [best_action, fallback_action, *rejected_actions]:
        for citation in source.get("evidence_citations", []) if isinstance(source, dict) else []:
            key = (citation.get("source", ""), citation.get("title", ""), citation.get("url", ""))
            if key in seen:
                continue
            citations.append(citation)
            seen.add(key)
    for key in ("location", "weather", "grid_intensity", "news_briefs", "trusted_documents", "route_options"):
        payload = evidence_bundle.get(key, {})
        for citation in payload.get("citations", []) if isinstance(payload, dict) else []:
            ckey = (citation.get("source", ""), citation.get("title", ""), citation.get("url", ""))
            if ckey in seen:
                continue
            citations.append(citation)
            seen.add(ckey)
        if isinstance(payload, dict) and isinstance(payload.get("citation"), dict):
            citation = payload["citation"]
            ckey = (citation.get("source", ""), citation.get("title", ""), citation.get("url", ""))
            if ckey not in seen:
                citations.append(citation)
                seen.add(ckey)
    return citations
