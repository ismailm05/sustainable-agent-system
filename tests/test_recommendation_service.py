"""Tests for LLM-grounded recommendation synthesis."""

import services.recommendation_service as recommendation_service


def _evidence_bundle() -> dict:
    return {
        "trusted_documents": {
            "items": [
                {
                    "id": "doc-1",
                    "content": "Small reversible changes are easier to maintain than radical lifestyle shifts.",
                    "source": "Local corpus",
                    "title": "Behavior change guidance",
                    "domain": "mobility",
                    "citation": {
                        "source": "Local corpus",
                        "title": "Behavior change guidance",
                        "url": "",
                        "retrieved_at": "2026-05-01T00:00:00Z",
                    },
                }
            ],
            "citations": [
                {
                    "source": "Local corpus",
                    "title": "Behavior change guidance",
                    "url": "",
                    "retrieved_at": "2026-05-01T00:00:00Z",
                }
            ],
        },
        "weather": {
            "temperature_c": 34.0,
            "condition": "Hot",
            "citation": {
                "source": "OpenWeather Current Weather API",
                "title": "Current local weather",
                "url": "https://weather",
                "retrieved_at": "2026-05-01T00:00:00Z",
            },
        },
    }


def _llm_package() -> dict:
    return {
        "candidate_actions": [
            {
                "id": "early_errand_batch",
                "title": "Batch one errand trip early",
                "action_type": "trip_batching",
                "summary": "Combine two errands into one early trip while the weather is cooler.",
                "rationale": "The trusted evidence favors reversible changes and live weather makes heat-sensitive active travel less attractive.",
                "estimated_co2_kg_week": 0.4,
                "effort_level": "low",
                "cost_delta": -2,
                "comfort_risk": 0.12,
                "impact_score": 0.55,
                "feasibility_score": 0.86,
                "comfort_score": 0.9,
                "cost_score": 0.75,
                "evidence_score": 0.82,
                "memory_score": 0.7,
                "current_context_score": 0.8,
                "total_score": 0.81,
                "implementation_steps": ["Pick two errands that can happen on the same route."],
                "tradeoffs": ["Impact is modest because it avoids only one trip."],
                "evidence_citations": [
                    {
                        "source": "Local corpus",
                        "title": "Behavior change guidance",
                        "url": "",
                        "retrieved_at": "2026-05-01T00:00:00Z",
                    }
                ],
            },
            {
                "id": "cooler_hour_walk",
                "title": "Walk only the shortest segment at a cooler hour",
                "action_type": "short_walk_trial",
                "summary": "Replace only the shortest optional segment with walking before peak heat.",
                "rationale": "This keeps the action small, but the hot weather increases comfort risk.",
                "estimated_co2_kg_week": 0.2,
                "effort_level": "medium",
                "cost_delta": 0,
                "comfort_risk": 0.35,
                "impact_score": 0.35,
                "feasibility_score": 0.6,
                "comfort_score": 0.55,
                "cost_score": 0.65,
                "evidence_score": 0.7,
                "memory_score": 0.65,
                "current_context_score": 0.45,
                "total_score": 0.56,
                "implementation_steps": ["Choose a segment under 15 minutes."],
                "tradeoffs": ["Heat may make this unrealistic on some days."],
                "evidence_citations": [],
            },
        ],
        "rejected_actions": [
            {
                "id": "full_bike_commute",
                "title": "Switch the full commute to biking",
                "summary": "Bike the whole commute this week.",
                "rejection_reasons": ["Live heat makes this a poor fit for comfort and safety."],
                "evidence_citations": [
                    {
                        "source": "OpenWeather Current Weather API",
                        "title": "Current local weather",
                        "url": "https://weather",
                        "retrieved_at": "2026-05-01T00:00:00Z",
                    }
                ],
            }
        ],
        "best_action": {"id": "early_errand_batch"},
        "fallback_action": {"id": "cooler_hour_walk"},
        "reasoning_summary": "The first option wins because it is lower friction and better suited to the hot weather.",
    }


def test_build_candidate_actions_uses_llm_generated_actions(monkeypatch) -> None:
    monkeypatch.setattr(recommendation_service, "call_llm_json", lambda *args, **kwargs: _llm_package())

    result = recommendation_service.build_candidate_actions(
        profile={"transport": "car", "location": "Tunis", "comfort_preference": "medium"},
        parsed_input={"constraints": ["heat is difficult"], "past_failures": []},
        context="mobility",
        evidence_bundle=_evidence_bundle(),
        memory={"rejected_actions": [], "successful_actions": [], "failure_keywords": []},
    )

    assert result["generation_mode"] == "llm_grounded"
    assert result["best_action"]["id"] == "early_errand_batch"
    assert result["fallback_action"]["id"] == "cooler_hour_walk"
    assert result["candidate_actions"][0]["total_score"] == 0.81
    assert result["candidate_actions"][0]["evidence_citations"]
    assert result["rejected_actions"][0]["id"] == "full_bike_commute"


def test_build_candidate_actions_sorts_when_best_reference_is_missing(monkeypatch) -> None:
    package = _llm_package()
    package["best_action"] = {"id": "missing"}
    package["fallback_action"] = {}
    monkeypatch.setattr(recommendation_service, "call_llm_json", lambda *args, **kwargs: package)

    result = recommendation_service.build_candidate_actions(
        profile={"location": "Tunis"},
        parsed_input={"constraints": []},
        context="mobility",
        evidence_bundle=_evidence_bundle(),
        memory={},
    )

    assert result["best_action"]["id"] == "early_errand_batch"
    assert result["fallback_action"]["id"] == "cooler_hour_walk"


def test_build_candidate_actions_repairs_invalid_llm_response_once(monkeypatch) -> None:
    calls = {"count": 0}

    def fake_llm(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise ValueError("invalid schema")
        return _llm_package()

    monkeypatch.setattr(recommendation_service, "call_llm_json", fake_llm)

    result = recommendation_service.build_candidate_actions(
        profile={"location": "Tunis"},
        parsed_input={"constraints": []},
        context="mobility",
        evidence_bundle=_evidence_bundle(),
        memory={},
    )

    assert calls["count"] == 2
    assert result["best_action"]["id"] == "early_errand_batch"


def test_candidate_citations_are_inferred_from_named_evidence_titles(monkeypatch) -> None:
    package = _llm_package()
    package["candidate_actions"][0]["evidence_citations"] = []
    package["candidate_actions"][0]["rationale"] = (
        "Behavior change guidance supports small reversible actions for this user."
    )
    monkeypatch.setattr(recommendation_service, "call_llm_json", lambda *args, **kwargs: package)

    result = recommendation_service.build_candidate_actions(
        profile={"location": "Tunis"},
        parsed_input={"constraints": []},
        context="mobility",
        evidence_bundle=_evidence_bundle(),
        memory={},
    )

    assert result["best_action"]["evidence_citations"][0]["title"] == "Behavior change guidance"


def test_candidate_citations_are_inferred_from_rag_content_overlap(monkeypatch) -> None:
    evidence_bundle = _evidence_bundle()
    evidence_bundle["trusted_documents"]["items"][0]["content"] = (
        "Trip batching and combining errands are low-friction mobility changes "
        "for users who dislike public transport."
    )
    package = _llm_package()
    package["candidate_actions"][0]["evidence_citations"] = []
    package["candidate_actions"][0]["title"] = "Combine errands to reduce car trips"
    package["candidate_actions"][0]["summary"] = "Combine daily errands into fewer car trips."
    package["candidate_actions"][0]["rationale"] = (
        "Trip batching allows a partial change without requiring public transportation."
    )
    monkeypatch.setattr(recommendation_service, "call_llm_json", lambda *args, **kwargs: package)

    result = recommendation_service.build_candidate_actions(
        profile={"location": "Tunis"},
        parsed_input={"constraints": ["dislikes public transport"]},
        context="mobility",
        evidence_bundle=evidence_bundle,
        memory={},
    )

    assert result["best_action"]["evidence_citations"][0]["title"] == "Behavior change guidance"


def test_describe_ranking_evidence_plan_is_no_longer_catalog_policy() -> None:
    plan = recommendation_service.describe_ranking_evidence_plan("mobility", {"destination": "Tunis City Center"})

    assert plan["required_for_ranking"] == []
    assert plan["recommended_for_ranking"] == []
    assert "Tool selection is delegated to the LLM" in plan["selection_policy"]
