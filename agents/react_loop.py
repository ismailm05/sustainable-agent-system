"""Shared ReAct-style execution loop helpers."""

from __future__ import annotations

from typing import Any, Dict, List


def _normalize_confidence(value: Any) -> float:
    """Clamp controller confidence into the inclusive unit interval."""

    try:
        confidence = float(value)
    except (TypeError, ValueError):
        confidence = 0.0
    return max(0.0, min(1.0, confidence))


def _normalize_missing_information(value: Any) -> List[str]:
    """Coerce missing-information fields into a compact string list."""

    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def normalize_agent_step(raw_output: Dict[str, Any] | None) -> Dict[str, Any]:
    """Normalize agent step payloads into the richer controller-first schema."""

    raw_output = raw_output or {}
    tool_calls = raw_output.get("tool_calls", [])
    if tool_calls is None or not isinstance(tool_calls, list):
        tool_calls = []

    normalized_calls: List[Dict[str, Any]] = []
    for tool_call in tool_calls:
        if not isinstance(tool_call, dict):
            continue
        name = str(tool_call.get("name", "")).strip()
        arguments = tool_call.get("arguments", {}) or {}
        if not name or not isinstance(arguments, dict):
            continue
        normalized_calls.append({"name": name, "arguments": arguments})

    return {
        "thought": str(raw_output.get("thought", "")).strip(),
        "observation_summary": str(raw_output.get("observation_summary", "")).strip(),
        "missing_information": _normalize_missing_information(raw_output.get("missing_information", [])),
        "decision": str(raw_output.get("decision", "")).strip(),
        "tool_calls": normalized_calls,
        "final": raw_output.get("final"),
        "confidence": _normalize_confidence(raw_output.get("confidence", 0.0)),
    }


def compact_tool_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Trim tool responses for prompt reuse."""

    payload = result.get("payload", {})
    return {
        "tool_name": result.get("tool_name"),
        "arguments": result.get("arguments", {}),
        "success": result.get("success", False),
        "payload": payload,
        "error": result.get("error"),
    }


def history_entry(
    step: Dict[str, Any],
    tool_results: List[Dict[str, Any]],
    *,
    source: str,
) -> Dict[str, Any]:
    """Build a compact scratchpad history entry that cleanly represents all step types.

    Supports tool-calling steps, finalization steps, reflection-only steps, and
    reroute-signal steps without assuming every step must contain tool calls or a final.
    """

    normalized_step = normalize_agent_step(step)
    decision = normalized_step["decision"]

    entry: Dict[str, Any] = {
        "source": source,
        "thought": normalized_step["thought"],
        "observation_summary": normalized_step["observation_summary"],
        "missing_information": normalized_step["missing_information"],
        "decision": decision,
        "confidence": normalized_step["confidence"],
        "tool_calls": normalized_step["tool_calls"],
        "tool_results": [compact_tool_result(item) for item in tool_results],
        "final_present": normalized_step["final"] is not None,
    }

    if decision in {"self_reflect", "reject_and_request_revision", "request_recomputation"}:
        entry["step_type"] = decision
    elif normalized_step["final"] is not None:
        entry["step_type"] = "finalize"
    elif normalized_step["tool_calls"]:
        entry["step_type"] = "tool_use"
    else:
        entry["step_type"] = "unknown"

    return entry
