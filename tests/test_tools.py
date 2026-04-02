"""Tests for tool-layer behavior introduced in the agentic refactor."""

from mcp_server.tools import (
    _repair_mobility_recommendation,
    adapt_recommendation_with_memory,
    assess_ethics,
    build_structured_parsed_input,
    get_knowledge_chunks,
    get_transport_options,
    normalize_user_profile,
    validate_agent_control_output,
    normalize_agent_control_output,
)


def test_normalize_user_profile_preserves_extended_preferences() -> None:
    profile = normalize_user_profile(
        {
            "transport": "car",
            "location": "Tunis",
            "commute_distance_km": 10,
            "streaming": "4k",
            "energy_use": "high",
            "mobility_aid": True,
            "budget_sensitivity": "high",
            "comfort_preference": "low",
            "openness_to_change": "high",
            "preferred_notification_style": "gentle",
        }
    )
    assert profile["budget_sensitivity"] == "high"
    assert profile["comfort_preference"] == "low"
    assert profile["openness_to_change"] == "high"


def test_normalize_user_profile_clamps_off_schema_preference_values() -> None:
    profile = normalize_user_profile(
        {
            "transport": "car",
            "budget_sensitivity": "tight",
            "comfort_preference": "confort",
            "openness_to_change": "gradual",
            "preferred_notification_style": "friendly",
        }
    )
    assert profile["budget_sensitivity"] == "high"
    assert profile["comfort_preference"] == "high"
    assert profile["openness_to_change"] == "low"
    assert profile["preferred_notification_style"] == "gentle"


def test_adapt_recommendation_with_memory_diversifies_repeated_advice() -> None:
    revised = adapt_recommendation_with_memory(
        recommendation={
            "activity": "public_transport",
            "recommendation": "Take public transport.",
            "reasoning": "It is practical.",
        },
        user_memory={"recent_activities": ["public_transport"]},
        profile={"commute_distance_km": 8},
        context="mobility",
    )
    assert revised["activity"] != "public_transport"
    assert revised["memory_adjusted"] is True


def test_get_knowledge_chunks_exposes_source_details() -> None:
    result = get_knowledge_chunks("mobility", {"location": "Tunis", "transport": "car"})
    assert result["items"]
    assert result["source_details"]


def test_build_structured_parsed_input_uses_form_values_only() -> None:
    parsed = build_structured_parsed_input(
        {
            "location": "Gabes",
            "transport": "car",
            "commute_distance_km": 12,
            "streaming": "hd",
            "energy_use": "medium",
            "budget_sensitivity": "high",
            "comfort_preference": "medium",
        }
    )
    normalized = parsed["normalized_profile"]
    assert normalized["location"] == "Gabes"
    assert normalized["transport"] == "car"
    assert normalized["budget_sensitivity"] == "high"
    assert parsed["parsing_mode"] == "structured_only"
    assert parsed["confidence"] == 1.0
    assert parsed["ambiguities"] == []
    assert parsed["used_free_text_signals"] == []
    assert "structured inputs" in parsed["understanding_summary"].lower()


def test_mobility_recommendation_is_repaired_when_it_regresses_from_bike() -> None:
    repaired = _repair_mobility_recommendation(
        profile={"transport": "bike", "commute_distance_km": 8, "mobility_aid": False},
        response={
            "activity": "public_transport",
            "recommendation": "Use public transport as your default.",
            "reasoning": "Public transport is sustainable.",
            "environmental_benefit": "Reduces emissions.",
        },
        external_data={"weather": {"condition": "clear"}},
    )
    assert repaired["activity"] == "bike"
    assert "keep cycling" in repaired["recommendation"].lower()


def test_assess_ethics_flags_regressive_shift_from_bike() -> None:
    ethics = assess_ethics(
        recommendation={
            "activity": "public_transport",
            "recommendation": "Use public transport as your default.",
            "reasoning": "Public transport is sustainable.",
            "external_data": {"weather": {"condition": "clear"}, "transport": {"public_transport_available": True}},
            "context_alignment_score": 1.0,
        },
        profile={"transport": "bike", "mobility_aid": False},
        context="mobility",
    )
    assert ethics["severity"] >= 1
    assert any("already low-emission" in item.lower() for item in ethics["issues"])


def test_validate_agent_control_output_accepts_tool_step() -> None:
    assert validate_agent_control_output(
        {
            "thought": "I need more context before I can recommend anything.",
            "tool_calls": [{"name": "collect_external_context", "arguments": {"profile": {"location": "Tunis"}, "context": "mobility"}}],
            "final": None,
        }
    )


def test_normalize_agent_control_output_cleans_drift() -> None:
    normalized = normalize_agent_control_output(
        {
            "thought": "ready",
            "tool_calls": [
                {"name": "collect_external_context", "arguments": {"profile": {"location": "Tunis"}}},
                {"name": "", "arguments": []},
            ],
            "final": {"done": True},
        }
    )
    assert normalized["thought"] == "ready"
    assert normalized["tool_calls"] == [
        {"name": "collect_external_context", "arguments": {"profile": {"location": "Tunis"}}}
    ]
