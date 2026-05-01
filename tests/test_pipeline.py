"""Tests for the LLM-driven agent pipeline."""

import agents.recommendation_agent as agent_module
import pipeline.controller as controller


class FakeClient:
    def list_tools(self) -> list[dict]:
        return [
            {
                "name": "load_user_memory",
                "description": "Load persistent user memory.",
                "input_schema": {"type": "object", "properties": {"user_id": {"type": "string"}, "limit": {"type": "number"}}, "required": []},
                "tags": [],
            },
            {
                "name": "resolve_location",
                "description": "Resolve a location name into coordinates.",
                "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                "tags": [],
            },
            {
                "name": "fetch_weather",
                "description": "Fetch live weather from coordinates.",
                "input_schema": {"type": "object", "properties": {"lat": {"type": "number"}, "lon": {"type": "number"}}, "required": ["lat", "lon"]},
                "tags": [],
            },
            {
                "name": "fetch_route_options",
                "description": "Compare route options from coordinates to a destination query.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "origin_lat": {"type": "number"},
                        "origin_lon": {"type": "number"},
                        "destination_query": {"type": "string"},
                    },
                    "required": ["origin_lat", "origin_lon", "destination_query"],
                },
                "tags": [],
            },
            {
                "name": "retrieve_trusted_documents",
                "description": "Retrieve trusted local evidence for a query.",
                "input_schema": {"type": "object", "properties": {"query": {"type": "string"}, "domain": {"type": "string"}, "top_k": {"type": "number"}}, "required": ["query"]},
                "tags": [],
            },
            {
                "name": "build_candidate_actions",
                "description": "Ask the LLM to generate and compare candidate actions from gathered evidence.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "profile": {"type": "object"},
                        "parsed_input": {"type": "object"},
                        "context": {"type": "string"},
                        "evidence_bundle": {"type": "object"},
                        "memory": {"type": "object"},
                    },
                    "required": ["profile", "parsed_input", "context", "evidence_bundle", "memory"],
                },
                "tags": [],
            },
        ]

    def call_tool(self, name: str, arguments: dict | None = None) -> dict:
        arguments = arguments or {}
        if name == "load_user_memory":
            return {
                "tool_name": name,
                "success": True,
                "payload": {
                    "user_id": arguments.get("user_id", ""),
                    "feedback": [],
                    "recent_decisions": [],
                    "rejected_actions": [],
                    "successful_actions": [],
                    "failure_keywords": [],
                },
                "error": None,
            }
        if name == "resolve_location":
            return {
                "tool_name": name,
                "success": True,
                "payload": {
                    "query": arguments.get("query", ""),
                    "resolved_name": "Tunis",
                    "lat": 36.8065,
                    "lon": 10.1815,
                    "country": "TN",
                    "state": "Tunis",
                    "label": "Tunis, Tunis, TN",
                    "citation": {"source": "OpenWeather Geocoding API", "title": "Tunis", "url": "https://geo"},
                },
                "error": None,
            }
        if name == "fetch_weather":
            return {
                "tool_name": name,
                "success": True,
                "payload": {
                    "temperature_c": 24.0,
                    "feels_like_c": 24.0,
                    "humidity_pct": 45,
                    "wind_speed_mps": 3.0,
                    "condition": "Clear",
                    "description": "clear sky",
                    "citation": {"source": "OpenWeather Current Weather API", "title": "Weather", "url": "https://weather"},
                },
                "error": None,
            }
        if name == "fetch_route_options":
            return {
                "tool_name": name,
                "success": True,
                "payload": {
                    "destination": {"resolved_name": "Centre Ville", "lat": 36.8, "lon": 10.2},
                    "options": [
                        {"mode": "driving-car", "distance_km": 8.0, "duration_minutes": 20.0, "citation": {"source": "ORS", "title": "Driving", "url": "https://ors"}},
                        {"mode": "cycling-regular", "distance_km": 7.5, "duration_minutes": 28.0, "citation": {"source": "ORS", "title": "Cycling", "url": "https://ors"}},
                        {"mode": "foot-walking", "distance_km": 2.0, "duration_minutes": 25.0, "citation": {"source": "ORS", "title": "Walking", "url": "https://ors"}},
                    ],
                    "citations": [{"source": "ORS", "title": "Route options", "url": "https://ors"}],
                },
                "error": None,
            }
        if name == "retrieve_trusted_documents":
            return {
                "tool_name": name,
                "success": True,
                "payload": {
                    "query": arguments.get("query", ""),
                    "items": [
                        {
                            "id": "doc-1",
                            "content": "Partial shifts are often easier than radical changes.",
                            "source": "ADEME",
                            "title": "ADEME mobility guidance",
                            "domain": "mobility",
                            "citation": {"source": "ADEME", "title": "ADEME mobility guidance", "url": ""},
                        }
                    ],
                    "citations": [{"source": "ADEME", "title": "ADEME mobility guidance", "url": ""}],
                },
                "error": None,
            }
        if name == "build_candidate_actions":
            return {
                "tool_name": name,
                "success": True,
                "payload": {
                    "candidate_actions": [
                        {"id": "mobility_trip_batching", "title": "Batch errands into one trip", "summary": "Batch errands.", "total_score": 0.81, "impact_score": 0.4, "feasibility_score": 0.9, "comfort_score": 0.9, "evidence_score": 0.7, "evidence_citations": []},
                        {"id": "mobility_public_transport_trial", "title": "Single transit replacement", "summary": "Try transit once.", "total_score": 0.66, "impact_score": 0.5, "feasibility_score": 0.6, "comfort_score": 0.5, "evidence_score": 0.7, "evidence_citations": []},
                    ],
                    "rejected_actions": [],
                    "best_action": {"id": "mobility_trip_batching", "title": "Batch errands into one trip", "summary": "Batch errands.", "total_score": 0.81, "evidence_citations": []},
                    "fallback_action": {"id": "mobility_public_transport_trial", "title": "Single transit replacement", "summary": "Try transit once.", "total_score": 0.66, "evidence_citations": []},
                },
                "error": None,
            }
        return {"tool_name": name, "success": False, "payload": {}, "error": f"unknown tool {name}"}


def test_run_pipeline_executes_dynamic_agent_loop(monkeypatch) -> None:
    llm_steps = iter(
        [
            {
                "thought": "I should load prior user memory first.",
                "decision": "call_tool",
                "tool_name": "load_user_memory",
                "arguments": {},
                "reason": "Memory helps avoid repeating failed advice.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.3,
            },
            {
                "thought": "I need a grounded location before using live tools.",
                "decision": "call_tool",
                "tool_name": "resolve_location",
                "arguments": {},
                "reason": "Weather and routing depend on coordinates.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.4,
            },
            {
                "thought": "Weather matters because biking already failed in hot conditions.",
                "decision": "call_tool",
                "tool_name": "fetch_weather",
                "arguments": {},
                "reason": "Live weather affects feasibility.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.5,
            },
            {
                "thought": "The user provided a destination, so I should compare route options.",
                "decision": "call_tool",
                "tool_name": "fetch_route_options",
                "arguments": {},
                "reason": "Real route distance changes what is realistic.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.55,
            },
            {
                "thought": "I need trusted sustainability evidence before ranking actions.",
                "decision": "call_tool",
                "tool_name": "retrieve_trusted_documents",
                "arguments": {},
                "reason": "Recommendations should be grounded in trusted evidence.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.6,
            },
            {
                "thought": "I now have enough evidence to rank candidate interventions.",
                "decision": "call_tool",
                "tool_name": "build_candidate_actions",
                "arguments": {},
                "reason": "The synthesis tool can generate and compare grounded options.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.7,
            },
            {
                "thought": "Trip batching is the strongest action because it is grounded and realistic.",
                "decision": "finalize",
                "tool_name": "",
                "arguments": {},
                "reason": "Enough evidence has been gathered.",
                "selected_action_id": "mobility_trip_batching",
                "final_reasoning_summary": "The agent chose trip batching after checking memory, location, weather, routes, and trusted evidence.",
                "next_feedback_question": "Did batching your errands feel realistic this week?",
                "confidence": 0.82,
            },
        ]
    )

    monkeypatch.setattr(controller, "LocalMCPClient", FakeClient)
    monkeypatch.setattr(controller, "interpret_user_input", lambda raw_input, profile: {
        "goals": ["reduce footprint"],
        "constraints": ["needs realistic changes"],
        "preferences": [],
        "behaviors": [],
        "past_failures": ["biking failed in summer"],
        "motivation_level": "medium",
        "contradictions": [],
        "risk_flags": [],
        "understanding_summary": "The user wants realistic commuting improvements.",
    })
    monkeypatch.setattr(agent_module, "call_llm_json", lambda *args, **kwargs: next(llm_steps))
    monkeypatch.setattr(controller.tool_impl, "log_decision_run", lambda **kwargs: {"logged": True})
    monkeypatch.setattr(controller.tool_impl, "log_evidence_record", lambda **kwargs: {"logged": True})

    live_events: list[dict] = []
    result = controller.run_pipeline(
        {
            "location": "Tunis",
            "destination": "Centre Ville",
            "transport": "car",
            "commute_distance_km": 8,
            "streaming": "hd",
            "energy_use": "medium",
            "mobility_aid": False,
            "budget_sensitivity": "medium",
            "comfort_preference": "medium",
        },
        "mobility",
        raw_input="I want realistic greener commuting options and biking failed before in summer.",
        user_id="tester",
        trace_callback=live_events.append,
    )

    assert result["decision_package"]["best_action"]["id"] == "mobility_trip_batching"
    assert result["candidate_actions"]
    assert any(call["tool_name"] == "fetch_weather" for call in result["tool_calls"])
    assert any(call["tool_name"] == "fetch_route_options" for call in result["tool_calls"])
    assert any(event["type"] == "tool_call" for event in live_events)
    assert any(step["decision"] == "finalize" for step in result["pipeline_trace"])


def test_agent_forces_finalize_once_ranking_exists(monkeypatch) -> None:
    llm_steps = iter(
        [
            {
                "thought": "Load memory first.",
                "decision": "call_tool",
                "tool_name": "load_user_memory",
                "arguments": {},
                "reason": "Memory matters.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.3,
            },
            {
                "thought": "Resolve location.",
                "decision": "call_tool",
                "tool_name": "resolve_location",
                "arguments": {},
                "reason": "Need coordinates.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.4,
            },
            {
                "thought": "Check weather.",
                "decision": "call_tool",
                "tool_name": "fetch_weather",
                "arguments": {},
                "reason": "Need live feasibility.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.5,
            },
            {
                "thought": "Retrieve trusted guidance before ranking.",
                "decision": "call_tool",
                "tool_name": "retrieve_trusted_documents",
                "arguments": {},
                "reason": "Ranking should be grounded in trusted evidence.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.6,
            },
            {
                "thought": "Rank candidates.",
                "decision": "call_tool",
                "tool_name": "build_candidate_actions",
                "arguments": {},
                "reason": "Need LLM-grounded recommendation synthesis.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.7,
            },
            {
                "thought": "Call the ranking tool again.",
                "decision": "call_tool",
                "tool_name": "build_candidate_actions",
                "arguments": {},
                "reason": "I want to call another tool anyway.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.7,
            },
            {
                "thought": "Finalize from the synthesized actions now.",
                "decision": "finalize",
                "tool_name": "",
                "arguments": {},
                "reason": "Ranking already exists.",
                "selected_action_id": "mobility_trip_batching",
                "final_reasoning_summary": "The agent finalized immediately after ranking was available.",
                "next_feedback_question": "Was this realistic for your week?",
                "confidence": 0.8,
            },
        ]
    )

    monkeypatch.setattr(controller, "LocalMCPClient", FakeClient)
    monkeypatch.setattr(controller, "interpret_user_input", lambda raw_input, profile: {
        "goals": ["reduce footprint"],
        "constraints": ["needs realistic changes"],
        "preferences": [],
        "behaviors": [],
        "past_failures": [],
        "motivation_level": "medium",
        "contradictions": [],
        "risk_flags": [],
        "understanding_summary": "The user wants realistic improvements.",
    })
    monkeypatch.setattr(agent_module, "call_llm_json", lambda *args, **kwargs: next(llm_steps))
    monkeypatch.setattr(controller.tool_impl, "log_decision_run", lambda **kwargs: {"logged": True})
    monkeypatch.setattr(controller.tool_impl, "log_evidence_record", lambda **kwargs: {"logged": True})

    result = controller.run_pipeline(
        {
            "location": "Tunis",
            "transport": "car",
            "commute_distance_km": 8,
            "streaming": "hd",
            "energy_use": "medium",
            "mobility_aid": False,
            "budget_sensitivity": "medium",
            "comfort_preference": "medium",
        },
        "mobility",
        raw_input="I want greener mobility choices.",
        user_id="tester",
    )

    ranking_calls = [call for call in result["tool_calls"] if call["tool_name"] == "build_candidate_actions"]
    assert len(ranking_calls) == 1
    assert result["decision_package"]["best_action"]["id"] == "mobility_trip_batching"


def test_agent_repairs_disallowed_tool_choice_instead_of_crashing(monkeypatch) -> None:
    llm_steps = iter(
        [
            {
                "thought": "Resolve the location first.",
                "decision": "call_tool",
                "tool_name": "resolve_location",
                "arguments": {},
                "reason": "Need coordinates.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.4,
            },
            {
                "thought": "Get trusted documents.",
                "decision": "call_tool",
                "tool_name": "retrieve_trusted_documents",
                "arguments": {},
                "reason": "Need grounding.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.5,
            },
            {
                "thought": "Check live weather.",
                "decision": "call_tool",
                "tool_name": "fetch_weather",
                "arguments": {},
                "reason": "Need live feasibility.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.6,
            },
            {
                "thought": "Try route options even without a destination.",
                "decision": "call_tool",
                "tool_name": "fetch_route_options",
                "arguments": {},
                "reason": "I picked the wrong tool.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.6,
            },
            {
                "thought": "Rank with the evidence we actually have.",
                "decision": "call_tool",
                "tool_name": "build_candidate_actions",
                "arguments": {},
                "reason": "Required evidence is present.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.7,
            },
            {
                "thought": "Finalize the best grounded action.",
                "decision": "finalize",
                "tool_name": "",
                "arguments": {},
                "reason": "Ranking is ready.",
                "selected_action_id": "mobility_trip_batching",
                "final_reasoning_summary": "The controller recovered from an invalid tool choice and finalized cleanly.",
                "next_feedback_question": "Did batching your trips feel realistic?",
                "confidence": 0.8,
            },
        ]
    )

    monkeypatch.setattr(controller, "LocalMCPClient", FakeClient)
    monkeypatch.setattr(controller, "interpret_user_input", lambda raw_input, profile: {
        "goals": ["reduce footprint"],
        "constraints": ["dislikes public transport"],
        "preferences": [],
        "behaviors": [],
        "past_failures": [],
        "motivation_level": "medium",
        "contradictions": [],
        "risk_flags": [],
        "understanding_summary": "The user wants realistic improvements.",
    })
    monkeypatch.setattr(agent_module, "call_llm_json", lambda *args, **kwargs: next(llm_steps))
    monkeypatch.setattr(controller.tool_impl, "log_decision_run", lambda **kwargs: {"logged": True})
    monkeypatch.setattr(controller.tool_impl, "log_evidence_record", lambda **kwargs: {"logged": True})

    result = controller.run_pipeline(
        {
            "location": "Tunis",
            "transport": "car",
            "commute_distance_km": 8,
            "streaming": "hd",
            "energy_use": "medium",
            "mobility_aid": False,
            "budget_sensitivity": "medium",
            "comfort_preference": "medium",
        },
        "mobility",
        raw_input="I dont like public transport but I want to be responsible.",
        user_id="tester",
    )

    assert result["decision_package"]["best_action"]["id"] == "mobility_trip_batching"
    assert all(call["tool_name"] != "fetch_route_options" for call in result["tool_calls"])


def test_agent_recovers_from_invalid_finalize_schema_after_ranking(monkeypatch) -> None:
    calls = {"count": 0}

    def fake_llm_json(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            return {
                "thought": "Load memory first.",
                "decision": "call_tool",
                "tool_name": "load_user_memory",
                "arguments": {},
                "reason": "Memory matters.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.3,
            }
        if calls["count"] == 2:
            return {
                "thought": "Resolve location.",
                "decision": "call_tool",
                "tool_name": "resolve_location",
                "arguments": {},
                "reason": "Need coordinates.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.4,
            }
        if calls["count"] == 3:
            return {
                "thought": "Retrieve trusted guidance.",
                "decision": "call_tool",
                "tool_name": "retrieve_trusted_documents",
                "arguments": {},
                "reason": "Need grounding.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.5,
            }
        if calls["count"] == 4:
            return {
                "thought": "Check weather.",
                "decision": "call_tool",
                "tool_name": "fetch_weather",
                "arguments": {},
                "reason": "Need live feasibility.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.6,
            }
        if calls["count"] == 5:
            return {
                "thought": "Rank candidates.",
                "decision": "call_tool",
                "tool_name": "build_candidate_actions",
                "arguments": {},
                "reason": "Required evidence is present.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.7,
            }
        raise ValueError("The model returned JSON but it did not match the expected schema.")

    monkeypatch.setattr(controller, "LocalMCPClient", FakeClient)
    monkeypatch.setattr(controller, "interpret_user_input", lambda raw_input, profile: {
        "goals": ["reduce footprint"],
        "constraints": ["needs realistic changes"],
        "preferences": [],
        "behaviors": [],
        "past_failures": [],
        "motivation_level": "medium",
        "contradictions": [],
        "risk_flags": [],
        "understanding_summary": "The user wants realistic improvements.",
    })
    monkeypatch.setattr(agent_module, "call_llm_json", fake_llm_json)
    monkeypatch.setattr(controller.tool_impl, "log_decision_run", lambda **kwargs: {"logged": True})
    monkeypatch.setattr(controller.tool_impl, "log_evidence_record", lambda **kwargs: {"logged": True})

    result = controller.run_pipeline(
        {
            "location": "Tunis",
            "transport": "car",
            "commute_distance_km": 8,
            "streaming": "hd",
            "energy_use": "medium",
            "mobility_aid": False,
            "budget_sensitivity": "medium",
            "comfort_preference": "medium",
        },
        "mobility",
        raw_input="I want greener mobility choices.",
        user_id="tester",
    )

    assert result["decision_package"]["best_action"]["id"] == "mobility_trip_batching"
    assert any(step["decision"] == "finalize" for step in result["pipeline_trace"])


def test_satisfied_tools_are_removed_from_available_set() -> None:
    agent = agent_module.RecommendationAgent(client=FakeClient())
    state = {
        "context": "mobility",
        "profile": {"location": "Tunis", "destination": "", "transport": "car"},
        "memory": {"user_id": "tester", "feedback": [], "recent_decisions": []},
        "evidence_bundle": {
            "location": {"label": "Tunis, Tunis, TN"},
            "weather": {"temperature_c": 20.0},
            "trusted_documents": {"items": [{"id": "doc-1"}]},
        },
        "ranking": {},
    }

    available = {tool["name"] for tool in agent._tools_for_state(state)}
    assert "load_user_memory" not in available
    assert "resolve_location" not in available
    assert "fetch_weather" not in available
    assert "retrieve_trusted_documents" not in available


def test_controller_forces_synthesis_when_evidence_is_ready(monkeypatch) -> None:
    agent = agent_module.RecommendationAgent(client=FakeClient())
    state = {
        "context": "mobility",
        "raw_input": "I dislike public transport but want to be more responsible.",
        "profile": {"location": "Tunis", "destination": "", "transport": "car"},
        "parsed_input": {"goals": ["be more responsible"], "constraints": ["dislikes public transport"]},
        "memory": {},
        "evidence_bundle": {
            "location": {"label": "Tunis, Tunis, TN", "lat": 36.8, "lon": 10.1},
            "weather": {"temperature_c": 20.0},
            "trusted_documents": {"items": [{"id": "doc-1"}]},
        },
        "ranking": {},
        "tool_results": [],
    }

    monkeypatch.setattr(agent_module, "call_llm_json", lambda *args, **kwargs: {
        "thought": "Maybe fetch more weather.",
        "decision": "call_tool",
        "tool_name": "fetch_weather",
        "arguments": {},
        "reason": "Bad optional extra evidence.",
        "selected_action_id": "",
        "final_reasoning_summary": "",
        "next_feedback_question": "",
        "confidence": 0.5,
    })

    step = agent._controller_step(state, [], remaining_steps=4)

    assert step["decision"] == "call_tool"
    assert step["tool_name"] == "build_candidate_actions"


def test_recovery_finalize_uses_synthesis_reasoning_summary() -> None:
    step = agent_module.RecommendationAgent._schema_recovery_finalize_step(
        {
            "ranking": {
                "best_action": {"id": "trip_batching", "title": "Consolidate daily trips"},
                "reasoning_summary": "Trip batching wins because the trusted mobility evidence favors low-friction partial changes.",
            }
        },
        reason="Ranking already exists.",
    )

    assert step["selected_action_id"] == "trip_batching"
    assert step["final_reasoning_summary"].startswith("Trip batching wins")


def test_empty_news_result_removes_news_tool_from_available_set() -> None:
    class NewsClient(FakeClient):
        def list_tools(self) -> list[dict]:
            return super().list_tools() + [
                {
                    "name": "fetch_news_briefs",
                    "description": "Fetch recent public reporting.",
                    "input_schema": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}, "page_size": {"type": "number"}},
                        "required": ["query"],
                    },
                    "tags": [],
                }
            ]

    agent = agent_module.RecommendationAgent(client=NewsClient())
    state = {
        "context": "mobility",
        "profile": {"location": "Tunis", "destination": "", "transport": "car"},
        "parsed_input": {"goals": ["be more responsible"], "constraints": ["dislikes public transport"]},
        "memory": {},
        "evidence_bundle": {
            "location": {"label": "Tunis, Tunis, TN", "lat": 36.8, "lon": 10.1},
            "news_briefs": {"query": "mobility Tunis", "articles": []},
        },
        "ranking": {},
        "tool_results": [
            {
                "tool_name": "fetch_news_briefs",
                "success": True,
                "payload": {"query": "mobility Tunis", "articles": []},
                "arguments": {"query": "mobility be more responsible Tunis", "page_size": 4},
            }
        ],
    }

    available = {tool["name"] for tool in agent._tools_for_state(state)}

    assert "fetch_news_briefs" not in available


def test_optional_current_context_tools_are_filtered_by_relevance() -> None:
    class OptionalContextClient(FakeClient):
        def list_tools(self) -> list[dict]:
            return super().list_tools() + [
                {
                    "name": "fetch_grid_carbon_intensity",
                    "description": "Fetch grid carbon intensity for electricity or EV charging decisions.",
                    "input_schema": {
                        "type": "object",
                        "properties": {"lat": {"type": "number"}, "lon": {"type": "number"}},
                        "required": ["lat", "lon"],
                    },
                    "tags": [],
                },
                {
                    "name": "fetch_news_briefs",
                    "description": "Fetch recent public reporting when current events could change the answer.",
                    "input_schema": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}, "page_size": {"type": "number"}},
                        "required": ["query"],
                    },
                    "tags": [],
                },
            ]

    agent = agent_module.RecommendationAgent(client=OptionalContextClient())
    state = {
        "context": "mobility",
        "raw_input": "I dislike public transportation but want to be more responsible.",
        "profile": {"location": "Tunis", "destination": "", "transport": "car"},
        "parsed_input": {"goals": ["be more responsible"], "constraints": ["dislikes public transport"]},
        "memory": {},
        "evidence_bundle": {"location": {"label": "Tunis, Tunis, TN", "lat": 36.8, "lon": 10.1}},
        "ranking": {},
        "tool_results": [],
    }

    available = {tool["name"] for tool in agent._tools_for_state(state)}

    assert "fetch_grid_carbon_intensity" not in available
    assert "fetch_news_briefs" not in available


def test_currently_uses_car_does_not_make_news_relevant() -> None:
    class NewsClient(FakeClient):
        def list_tools(self) -> list[dict]:
            return super().list_tools() + [
                {
                    "name": "fetch_news_briefs",
                    "description": "Fetch recent public reporting when current events could change the answer.",
                    "input_schema": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}, "page_size": {"type": "number"}},
                        "required": ["query"],
                    },
                    "tags": [],
                }
            ]

    agent = agent_module.RecommendationAgent(client=NewsClient())
    state = {
        "context": "mobility",
        "raw_input": "I dislike public transportation but want to be more responsible.",
        "profile": {"location": "Tunis", "destination": "", "transport": "car"},
        "parsed_input": {
            "goals": ["be more responsible"],
            "constraints": ["dislikes public transport"],
            "behaviors": ["Currently uses car for commute"],
        },
        "memory": {},
        "evidence_bundle": {"location": {"label": "Tunis, Tunis, TN", "lat": 36.8, "lon": 10.1}},
        "ranking": {},
        "tool_results": [],
    }

    available = {tool["name"] for tool in agent._tools_for_state(state)}

    assert "fetch_news_briefs" not in available


def test_news_tool_stays_available_when_current_events_matter() -> None:
    class NewsClient(FakeClient):
        def list_tools(self) -> list[dict]:
            return super().list_tools() + [
                {
                    "name": "fetch_news_briefs",
                    "description": "Fetch recent public reporting when current events could change the answer.",
                    "input_schema": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}, "page_size": {"type": "number"}},
                        "required": ["query"],
                    },
                    "tags": [],
                }
            ]

    agent = agent_module.RecommendationAgent(client=NewsClient())
    state = {
        "context": "mobility",
        "raw_input": "Fuel prices and traffic are bad today, but I dislike public transport.",
        "profile": {"location": "Tunis", "destination": "", "transport": "car"},
        "parsed_input": {"goals": ["reduce fuel use"], "constraints": ["traffic today"]},
        "memory": {},
        "evidence_bundle": {"location": {"label": "Tunis, Tunis, TN", "lat": 36.8, "lon": 10.1}},
        "ranking": {},
        "tool_results": [],
    }

    available = {tool["name"] for tool in agent._tools_for_state(state)}

    assert "fetch_news_briefs" in available


def test_agent_repairs_repeatedly_invalid_tool_choice_into_ranking(monkeypatch) -> None:
    llm_steps = iter(
        [
            {
                "thought": "Resolve location first.",
                "decision": "call_tool",
                "tool_name": "resolve_location",
                "arguments": {},
                "reason": "Need coordinates.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.4,
            },
            {
                "thought": "Get trusted documents.",
                "decision": "call_tool",
                "tool_name": "retrieve_trusted_documents",
                "arguments": {},
                "reason": "Need grounding.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.5,
            },
            {
                "thought": "Check weather.",
                "decision": "call_tool",
                "tool_name": "fetch_weather",
                "arguments": {},
                "reason": "Need live feasibility.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.6,
            },
            {
                "thought": "Call weather again.",
                "decision": "call_tool",
                "tool_name": "fetch_weather",
                "arguments": {},
                "reason": "Bad choice one.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.6,
            },
            {
                "thought": "Call weather again.",
                "decision": "call_tool",
                "tool_name": "fetch_weather",
                "arguments": {},
                "reason": "Bad choice two.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.6,
            },
            {
                "thought": "Call weather again.",
                "decision": "call_tool",
                "tool_name": "fetch_weather",
                "arguments": {},
                "reason": "Bad choice three.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.6,
            },
            {
                "thought": "Finalize ranked action.",
                "decision": "finalize",
                "tool_name": "",
                "arguments": {},
                "reason": "Ranking is ready.",
                "selected_action_id": "mobility_trip_batching",
                "final_reasoning_summary": "The agent finalized after ranking the grounded action set.",
                "next_feedback_question": "Would batching trips work this week?",
                "confidence": 0.8,
            },
        ]
    )

    monkeypatch.setattr(controller, "LocalMCPClient", FakeClient)
    monkeypatch.setattr(controller, "interpret_user_input", lambda raw_input, profile: {
        "goals": ["reduce footprint"],
        "constraints": ["dislikes public transport"],
        "preferences": [],
        "behaviors": [],
        "past_failures": [],
        "motivation_level": "medium",
        "contradictions": [],
        "risk_flags": [],
        "understanding_summary": "The user wants realistic improvements.",
    })
    monkeypatch.setattr(agent_module, "call_llm_json", lambda *args, **kwargs: next(llm_steps))
    monkeypatch.setattr(controller.tool_impl, "log_decision_run", lambda **kwargs: {"logged": True})
    monkeypatch.setattr(controller.tool_impl, "log_evidence_record", lambda **kwargs: {"logged": True})

    result = controller.run_pipeline(
        {
            "location": "Tunis",
            "transport": "car",
            "commute_distance_km": 8,
            "streaming": "hd",
            "energy_use": "medium",
            "mobility_aid": False,
            "budget_sensitivity": "medium",
            "comfort_preference": "medium",
        },
        "mobility",
        raw_input="I dont like public transport but I want to be responsible.",
        user_id="tester",
    )

    ranking_calls = [call for call in result["tool_calls"] if call["tool_name"] == "build_candidate_actions"]
    assert len(ranking_calls) == 1
    assert result["decision_package"]["best_action"]["id"] == "mobility_trip_batching"
