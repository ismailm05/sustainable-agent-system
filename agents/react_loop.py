"""Shared ReAct-style execution loop helpers."""

from __future__ import annotations

from typing import Any, Dict, List


def normalize_agent_step(raw_output: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize agent step payloads into the expected keys."""

    return {
        "thought": str(raw_output.get("thought", "")).strip(),
        "tool_calls": raw_output.get("tool_calls") or [],
        "final": raw_output.get("final"),
    }


def compact_tool_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Trim tool responses for prompt reuse."""

    payload = result.get("payload", {})
    return {
        "tool_name": result.get("tool_name"),
        "success": result.get("success", False),
        "payload": payload,
        "error": result.get("error"),
    }


def history_entry(thought: str, tool_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build a compact scratchpad history entry."""

    return {
        "thought": thought,
        "tool_results": [compact_tool_result(item) for item in tool_results],
    }
