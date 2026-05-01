"""Evaluation metrics for evidence-grounded runs."""

from __future__ import annotations

from typing import Any, Dict


def compute_single_run_metrics(result: Dict[str, Any]) -> Dict[str, float]:
    """Compute per-run metrics used in tests and offline evaluation."""

    package = result.get("decision_package", {})
    best_action = package.get("best_action", {})
    tool_calls = result.get("tool_calls", [])
    traceability = 1.0 if tool_calls and package.get("citations") else 0.0
    explanation_score = _explanation_completeness_score(package)
    json_validity = 1.0 if isinstance(best_action, dict) and best_action.get("id") else 0.0
    revision_rate = 1.0 if result.get("rejected_actions") else 0.0

    return {
        "ASS": float(best_action.get("sustainability_score", 0.0)),
        "EIF": 1.0 if result.get("rejected_actions") else 0.0,
        "ASI": float(len(result.get("rejected_actions", []))),
        "ECS": explanation_score,
        "TR": traceability,
        "JSON_validity": json_validity,
        "latency_ms": float(result.get("execution_time_ms", 0.0)),
        "tool_calls": float(len(tool_calls)),
        "revision_rate": revision_rate,
        "context_alignment": float(best_action.get("feasibility_score", 0.0)),
    }


def _explanation_completeness_score(package: Dict[str, Any]) -> float:
    parts = [
        package.get("reasoning_summary"),
        package.get("evidence_summary"),
        package.get("next_feedback_question"),
    ]
    filled = 0
    for item in parts:
        if isinstance(item, str) and item.strip():
            filled += 1
        elif isinstance(item, list) and item:
            filled += 1
    return round(filled / len(parts), 2)
