"""LLM-driven evidence-grounded orchestration pipeline."""

from __future__ import annotations

import time
from typing import Callable, Dict

from agents.interpret import interpret_user_input
from agents.recommendation_agent import recommendation_agent
from mcp_client.client import LocalMCPClient
from mcp_server import tools as tool_impl
from pipeline.contracts import PipelineResult
from pipeline.session import build_session_state
from services.profile_service import normalize_profile


StatusCallback = Callable[[str], None]
TraceCallback = Callable[[Dict[str, object]], None]


def _merge_nlu_into_profile(profile: Dict[str, object], nlu: Dict[str, object]) -> Dict[str, object]:
    merged = dict(profile)
    if nlu.get("goals"):
        merged["goals"] = nlu["goals"]
    if nlu.get("constraints"):
        merged["soft_constraints"] = list(dict.fromkeys(list(merged.get("soft_constraints", [])) + nlu["constraints"]))
    if nlu.get("preferences"):
        merged["preference_notes"] = list(dict.fromkeys(list(merged.get("preference_notes", [])) + nlu["preferences"]))
    if nlu.get("past_failures"):
        merged["past_failures"] = nlu["past_failures"]
    if nlu.get("contradictions"):
        merged["contradictions"] = nlu["contradictions"]
    return merged


def _merge_stored_profile(
    stored_profile: Dict[str, object],
    current_profile: Dict[str, object],
) -> Dict[str, object]:
    merged = dict(stored_profile or {})
    for key, value in (current_profile or {}).items():
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        merged[key] = value
    return merged


def run_pipeline(
    profile: Dict[str, object],
    context: str,
    *,
    raw_input: str | None = None,
    user_id: str = "default_user",
    status_callback: StatusCallback | None = None,
    trace_callback: TraceCallback | None = None,
) -> Dict[str, object]:
    start = time.perf_counter()
    raw_text = (raw_input or "").strip()
    client = LocalMCPClient()
    session = build_session_state(raw_text or f"{context} request", context, user_id=user_id)
    stored_profile_response = tool_impl.load_user_profile(user_id=user_id)
    stored_profile = stored_profile_response.get("profile", {})
    if not isinstance(stored_profile, dict):
        stored_profile = {}
    effective_profile = _merge_stored_profile(stored_profile, profile)

    parsed_input = tool_impl.build_structured_parsed_input(effective_profile)
    if raw_text:
        if status_callback:
            status_callback("Interpreting your free-text input with the LLM...")
        nlu = interpret_user_input(raw_text, effective_profile)
        parsed_input.update(nlu)
        parsed_input["parsing_mode"] = "hybrid"
        if nlu.get("understanding_summary"):
            parsed_input["understanding_summary"] = nlu["understanding_summary"]

    normalized_profile = normalize_profile(_merge_nlu_into_profile(parsed_input["normalized_profile"], parsed_input))
    normalized_profile["destination"] = str(effective_profile.get("destination", "")).strip()

    if status_callback:
        status_callback("Starting the controller agent...")
    agent_result = recommendation_agent(
        client=client,
        trace_callback=trace_callback,
        session_id=session.session_id,
        user_id=user_id,
        raw_input=raw_text or f"{context} sustainability guidance for {normalized_profile.get('location', 'unknown')}",
        context=context,
        profile=normalized_profile,
        parsed_input=parsed_input,
    )
    state = agent_result["state"]
    decision_package = agent_result["final"]

    for tool_result in state.get("tool_results", []):
        if not tool_result.get("success"):
            continue
        payload = tool_result.get("payload", {})
        citations = []
        if isinstance(payload.get("citation"), dict):
            citations.append(payload["citation"])
        if isinstance(payload.get("citations"), list):
            citations.extend(item for item in payload["citations"] if isinstance(item, dict))
        for citation in citations:
            tool_impl.log_evidence_record(
                session_id=session.session_id,
                tool_name=tool_result.get("tool_name", ""),
                source_name=str(citation.get("source", "")).strip() or tool_result.get("tool_name", ""),
                source_url=str(citation.get("url", "")).strip(),
                payload=payload,
            )

    tool_impl.log_decision_run(
        session_id=session.session_id,
        user_id=user_id,
        context=context,
        raw_input=raw_text or "",
        profile=normalized_profile,
        parsed_input=parsed_input,
        decision_package=decision_package,
    )
    profile_persistence = tool_impl.save_user_profile(user_id=user_id, profile=normalized_profile)

    execution_time_ms = round((time.perf_counter() - start) * 1000, 2)
    return PipelineResult(
        session_id=session.session_id,
        context=context,
        profile=normalized_profile,
        parsed_input=parsed_input,
        memory=state.get("memory", {}),
        evidence_bundle=state.get("evidence_bundle", {}),
        candidate_actions=decision_package.get("candidate_actions", []),
        rejected_actions=decision_package.get("rejected_actions", []),
        decision_package=decision_package,
        tool_calls=state.get("tool_results", []),
        pipeline_trace=agent_result["trace"].get("step_history", []),
        execution_time_ms=execution_time_ms,
    ).to_dict() | {
        "agent_trace": agent_result["trace"],
        "stored_profile_loaded": bool(stored_profile),
        "profile_persistence": profile_persistence,
    }


def store_feedback(
    *,
    user_id: str,
    session_id: str,
    action_id: str,
    accepted: bool | None,
    difficulty_score: int | None,
    outcome_summary: str,
) -> Dict[str, object]:
    return tool_impl.store_user_feedback(
        user_id=user_id,
        session_id=session_id,
        action_id=action_id,
        accepted=accepted,
        difficulty_score=difficulty_score,
        outcome_summary=outcome_summary,
    )


def load_profile(user_id: str) -> Dict[str, object]:
    response = tool_impl.load_user_profile(user_id=user_id)
    profile = response.get("profile", {})
    return profile if isinstance(profile, dict) else {}


def load_memory(user_id: str) -> Dict[str, object]:
    response = tool_impl.load_user_memory(user_id=user_id)
    return response if isinstance(response, dict) else {}
