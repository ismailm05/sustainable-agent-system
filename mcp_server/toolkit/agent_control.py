"""Validation helpers for controller JSON outputs."""

from __future__ import annotations

from typing import Any, Dict, List


def normalize_agent_control_output(response: Dict[str, Any]) -> Dict[str, Any]:
    response = dict(response or {})
    tool_calls = response.get("tool_calls", [])
    if not isinstance(tool_calls, list):
        tool_calls = []
    cleaned_calls: List[Dict[str, Any]] = []
    for item in tool_calls:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        arguments = item.get("arguments", {})
        if not name or not isinstance(arguments, dict):
            continue
        cleaned_calls.append({"name": name, "arguments": arguments})
    response["thought"] = str(response.get("thought", "")).strip()
    response["observation_summary"] = str(response.get("observation_summary", "")).strip()
    response["missing_information"] = response.get("missing_information", [])
    response["decision"] = str(response.get("decision", "")).strip() or ("finalize" if response.get("final") else "call_tools")
    response["tool_calls"] = cleaned_calls
    response["final"] = response.get("final")
    response["confidence"] = float(response.get("confidence", 0.0) or 0.0)
    return response


def validate_agent_control_output(response: Dict[str, Any]) -> bool:
    normalized = normalize_agent_control_output(response)
    response.clear()
    response.update(normalized)
    if response["decision"] == "call_tools" and not response["tool_calls"]:
        response["decision"] = "self_reflect"
    return True

