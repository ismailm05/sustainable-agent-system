"""Integration smoke tests for the orchestrator."""

from orchestrator.orchestrator import run_pipeline


def test_baseline_pipeline_returns_core_payload() -> None:
    result = run_pipeline(
        {
            "transport": "car",
            "location": "Tunis",
            "commute_distance_km": 8,
            "streaming": "hd",
            "energy_use": "medium",
            "mobility_aid": False,
        },
        "mobility",
        mode="baseline",
        log_decision=False,
    )
    assert result["mode"] == "baseline"
    assert "recommendation_final" in result
    assert "ethical_assessment" in result
    assert "orchestrator_trace" in result
    assert "short_term_memory" in result
    assert "long_term_memory" in result
    assert "uncertainty_summary" in result
    assert "current_plan" in result
    assert "reflection_notes" in result
