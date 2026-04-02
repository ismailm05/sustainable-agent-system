"""Evaluation metrics for baseline and multi-agent sustainability systems."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List


def compute_single_run_metrics(result: Dict[str, Any]) -> Dict[str, float]:
    """Compute per-run metrics used in the UI and experiment pipeline."""

    recommendation = result.get("recommendation_final", {})
    ethics = result.get("ethical_assessment", {})
    explanation = result.get("explainability", {})
    tool_calls = result.get("tool_calls", [])
    traceability = 1.0 if tool_calls and result.get("log_record") else 0.0
    explanation_score = _explanation_completeness_score(explanation)
    json_validity = 1.0 if isinstance(recommendation, dict) and recommendation.get("recommendation") else 0.0
    revision_rate = 1.0 if recommendation.get("ethical_revision") else 0.0

    return {
        "ASS": float(recommendation.get("sustainability_score", 0.0)),
        "EIF": 1.0 if ethics.get("severity", 0) > 0 else 0.0,
        "ASI": float(ethics.get("severity", 0)),
        "ECS": explanation_score,
        "TR": traceability,
        "JSON_validity": json_validity,
        "latency_ms": float(result.get("execution_time_ms", 0.0)),
        "tool_calls": float(len(tool_calls)),
        "revision_rate": revision_rate,
        "context_alignment": float(recommendation.get("context_alignment_score", 0.0)),
    }


def compare_pipeline_outputs(
    baseline_result: Dict[str, Any],
    final_result: Dict[str, Any],
) -> Dict[str, float]:
    """Compute a side-by-side delta summary for one scenario."""

    baseline = compute_single_run_metrics(baseline_result)
    final = compute_single_run_metrics(final_result)
    baseline_ass = baseline["ASS"]
    final_ass = final["ASS"]
    sir = ((final_ass - baseline_ass) / baseline_ass) if baseline_ass else 0.0
    return {
        "ASS_baseline": round(baseline_ass, 3),
        "ASS_final": round(final_ass, 3),
        "SIR": round(sir, 3),
        "EIF_final": round(final["EIF"], 3),
        "ASI_final": round(final["ASI"], 3),
        "ECS_baseline": round(baseline["ECS"], 3),
        "ECS_final": round(final["ECS"], 3),
        "TR_final": round(final["TR"], 3),
        "Latency_delta_ms": round(final["latency_ms"] - baseline["latency_ms"], 2),
        "Tool_call_delta": round(final["tool_calls"] - baseline["tool_calls"], 2),
    }


def aggregate_metrics(results: Iterable[Dict[str, Any]]) -> Dict[str, float]:
    """Aggregate benchmark metrics over many scenarios."""

    rows = [compute_single_run_metrics(result) for result in results]
    count = max(len(rows), 1)
    return {
        key: round(sum(row[key] for row in rows) / count, 4)
        for key in rows[0].keys()
    } if rows else {}


def _explanation_completeness_score(explanation: Dict[str, Any]) -> float:
    parts = [
        explanation.get("user_explanation"),
        explanation.get("technical_trace"),
        explanation.get("justification"),
    ]
    filled = sum(1 for item in parts if isinstance(item, str) and item.strip())
    return round(filled / len(parts), 2)
