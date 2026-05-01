"""Tests for scenario generation and evidence-grounded metrics."""

from experiments.generate_scenarios import generate_scenarios
from experiments.metrics import compute_single_run_metrics


def test_generate_scenarios_has_minimum_size() -> None:
    scenarios = generate_scenarios()
    assert len(scenarios) >= 50


def test_compute_single_run_metrics_extracts_expected_fields() -> None:
    result = {
        "decision_package": {
            "best_action": {"id": "mobility_trip_batching", "sustainability_score": 0.8, "feasibility_score": 0.9},
            "evidence_summary": ["Live weather was checked."],
            "reasoning_summary": "The system selected the lowest-friction action.",
            "next_feedback_question": "Did it work?",
            "citations": [{"source": "OpenWeather", "title": "Weather", "url": "https://example.com"}],
        },
        "rejected_actions": [{"id": "mobility_bike_or_walk_trial"}],
        "tool_calls": [{"tool_name": "fetch_weather"}],
        "execution_time_ms": 120.0,
    }
    metrics = compute_single_run_metrics(result)
    assert metrics["ASS"] == 0.8
    assert metrics["EIF"] == 1.0
    assert metrics["TR"] == 1.0
