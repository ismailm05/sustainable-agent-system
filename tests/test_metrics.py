"""Tests for benchmark metrics and scenario generation."""

from experiments.generate_scenarios import generate_scenarios
from experiments.metrics import compute_single_run_metrics


def test_generate_scenarios_has_minimum_size() -> None:
    scenarios = generate_scenarios()
    assert len(scenarios) >= 50


def test_compute_single_run_metrics_extracts_expected_fields() -> None:
    result = {
        "recommendation_final": {
            "recommendation": "Use public transport.",
            "sustainability_score": 0.8,
            "context_alignment_score": 0.9,
        },
        "ethical_assessment": {"severity": 1},
        "explainability": {
            "user_explanation": "Short explanation.",
            "technical_trace": "Trace.",
            "justification": "Because it is practical.",
        },
        "tool_calls": [{"tool_name": "generate_recommendation"}],
        "log_record": {"session_id": "demo"},
        "execution_time_ms": 120.0,
    }
    metrics = compute_single_run_metrics(result)
    assert metrics["ASS"] == 0.8
    assert metrics["EIF"] == 1.0
    assert metrics["TR"] == 1.0
