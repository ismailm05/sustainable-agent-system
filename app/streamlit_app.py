"""Live agent dashboard for the evidence-grounded sustainability system."""

from __future__ import annotations

import os
import sys
from typing import Any, Dict
from uuid import uuid4

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

load_dotenv(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env")))

from mcp_server.toolkit.llm import LLMRequestError
from pipeline.controller import run_pipeline, store_feedback


st.set_page_config(page_title="LLM-Driven Sustainability Agent", page_icon="AI", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(22, 163, 74, 0.12), transparent 28%),
            radial-gradient(circle at top right, rgba(14, 165, 233, 0.10), transparent 26%),
            linear-gradient(180deg, #f8fafc 0%, #eef6f2 100%);
    }
    .hero {
        padding: 1.25rem 1.4rem;
        border-radius: 20px;
        background: linear-gradient(135deg, #0f172a 0%, #16324f 55%, #14532d 100%);
        color: #f8fafc;
        box-shadow: 0 18px 50px rgba(15, 23, 42, 0.18);
        margin-bottom: 1rem;
    }
    .hero h1 {
        margin: 0;
        font-size: 2.15rem;
        letter-spacing: -0.03em;
    }
    .hero p {
        margin: 0.45rem 0 0 0;
        color: rgba(248, 250, 252, 0.84);
        font-size: 1rem;
        max-width: 58rem;
    }
    .panel {
        background: rgba(255, 255, 255, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.20);
        border-radius: 18px;
        padding: 0.9rem 1rem;
        box-shadow: 0 8px 28px rgba(15, 23, 42, 0.06);
    }
    .mini-label {
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-size: 0.75rem;
        color: #64748b;
        font-weight: 700;
        margin-bottom: 0.35rem;
    }
    .step-card {
        background: #ffffff;
        border-left: 5px solid #0ea5e9;
        border-radius: 14px;
        padding: 0.85rem 0.95rem;
        margin-bottom: 0.7rem;
        box-shadow: 0 6px 16px rgba(15, 23, 42, 0.06);
    }
    .step-card.tool {
        border-left-color: #10b981;
    }
    .step-card.fail {
        border-left-color: #ef4444;
    }
    .step-card.final {
        border-left-color: #7c3aed;
    }
    .trace-title {
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.2rem;
    }
    .trace-meta {
        color: #64748b;
        font-size: 0.9rem;
        margin-bottom: 0.25rem;
    }
    .kpi {
        background: rgba(255,255,255,0.82);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 18px;
        padding: 0.85rem 1rem;
        min-height: 96px;
        box-shadow: 0 8px 28px rgba(15, 23, 42, 0.05);
    }
    .kpi .value {
        font-size: 1.5rem;
        font-weight: 800;
        color: #0f172a;
        margin-top: 0.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>LLM-Driven Sustainability Agent</h1>
        <p>
            A live research-demo interface where the controller agent reasons step by step,
            selects real external tools dynamically, and exposes its evidence-gathering process
            before committing to a grounded sustainability action.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


def _user_id() -> str:
    if "agent_user_id" not in st.session_state:
        st.session_state["agent_user_id"] = f"user-{uuid4().hex[:10]}"
    return st.session_state["agent_user_id"]


def _build_profile() -> tuple[str, str, Dict[str, Any], bool]:
    intake_left, intake_right = st.columns([1.55, 1])
    with intake_left:
        st.markdown('<div class="mini-label">Mission Input</div>', unsafe_allow_html=True)
        raw_input = st.text_area(
            "Describe your situation, goals, and constraints",
            height=180,
            placeholder=(
                "Example: I want to reduce my footprint but transit here is unreliable, "
                "biking failed for me in summer, and I want realistic changes only."
            ),
        )
        destination = st.text_input("Optional destination for mobility routing", placeholder="Example: Tunis City Center")
    with intake_right:
        st.markdown('<div class="mini-label">Profile Context</div>', unsafe_allow_html=True)
        context_choice = st.selectbox("Focus area", ["mobility", "digital", "energy", "custom"])
        if context_choice == "custom":
            context = st.text_input("Custom focus area", value="food").strip().lower() or "sustainability"
        else:
            context = context_choice
        location = st.text_input("Location", value="Tunis")
        transport = st.selectbox("Current main transport", ["car", "public_transport", "bike", "walking"])
        commute_distance = st.slider("Commute distance (km)", 0, 50, 8)
        streaming = st.selectbox("Streaming quality", ["sd", "hd", "4k"], index=1)
        energy_use = st.selectbox("Energy use", ["low", "medium", "high"], index=1)
        mobility_aid = st.checkbox("Mobility / accessibility constraint")
        budget = st.selectbox("Budget sensitivity", ["low", "medium", "high"], index=1)
        comfort = st.selectbox("Comfort preference", ["low", "medium", "high"], index=1)

    profile = {
        "location": location,
        "destination": destination,
        "transport": transport,
        "commute_distance_km": commute_distance,
        "streaming": streaming,
        "energy_use": energy_use,
        "mobility_aid": mobility_aid,
        "budget_sensitivity": budget,
        "comfort_preference": comfort,
        "openness_to_change": "medium",
        "preferred_notification_style": "gentle",
    }
    return raw_input, context, profile, st.button("Run live agent", type="primary", use_container_width=True)


def _render_kpis(result: Dict[str, Any]) -> None:
    package = result.get("decision_package", {})
    best = package.get("best_action", {})
    events = st.session_state.get("live_events", [])
    tool_calls = [item for item in events if item.get("type") == "tool_call"]
    citations = package.get("citations", [])
    cols = st.columns(4)
    cards = [
        ("Selected Action", best.get("title", "Not selected yet")),
        ("Confidence", f"{package.get('uncertainty', {}).get('confidence', 0.0):.3f}"),
        ("Tool Calls", str(len(tool_calls))),
        ("Citations", str(len(citations))),
    ]
    for col, (label, value) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="kpi">
                    <div class="mini-label">{label}</div>
                    <div class="value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _event_card(event: Dict[str, Any]) -> str:
    event_type = event.get("type", "event")
    step = event.get("step", "?")
    if event_type == "agent_decision":
        return f"""
        <div class="step-card">
            <div class="trace-title">Step {step} · Agent Decision</div>
            <div class="trace-meta">Decision: {event.get('decision', '')} | Tool: {event.get('tool_name', '') or 'n/a'}</div>
            <div>{event.get('thought', '')}</div>
        </div>
        """
    if event_type == "tool_call":
        return f"""
        <div class="step-card tool">
            <div class="trace-title">Step {step} · Tool Call</div>
            <div class="trace-meta">{event.get('tool_name', '')}</div>
            <div><code>{event.get('arguments', {})}</code></div>
        </div>
        """
    if event_type == "tool_result":
        css = "step-card tool" if event.get("success") else "step-card fail"
        return f"""
        <div class="{css}">
            <div class="trace-title">Step {step} · Tool Result</div>
            <div class="trace-meta">{event.get('tool_name', '')} | {'success' if event.get('success') else 'failed'}</div>
            <div>{event.get('summary', '')}</div>
        </div>
        """
    if event_type == "finalize":
        return f"""
        <div class="step-card final">
            <div class="trace-title">Step {step} · Final Decision</div>
            <div class="trace-meta">Selected action: {event.get('selected_action_id', '')}</div>
            <div>{event.get('summary', '')}</div>
        </div>
        """
    return f"""
    <div class="step-card">
        <div class="trace-title">Event</div>
        <div>{event}</div>
    </div>
    """


def _render_event_feed(events: list[Dict[str, Any]], container) -> None:
    with container.container():
        st.markdown('<div class="mini-label">Live Agent Trace</div>', unsafe_allow_html=True)
        if not events:
            st.markdown('<div class="panel">The agent trace will appear here as soon as the run starts.</div>', unsafe_allow_html=True)
            return
        html = "".join(_event_card(event) for event in events)
        st.markdown(html, unsafe_allow_html=True)


def _citation_key(citation: Dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(citation.get("source", "")).strip().lower(),
        str(citation.get("title", "")).strip().lower(),
        str(citation.get("url", "")).strip().lower(),
    )


def _citation_label(citation: Dict[str, Any]) -> str:
    title = str(citation.get("title", "")).strip()
    source = str(citation.get("source", "")).strip()
    if title and source and title != source:
        return f"{title} · {source}"
    return title or source or "Evidence source"


def _render_citation_link(citation: Dict[str, Any]) -> None:
    label = _citation_label(citation)
    url = str(citation.get("url", "")).strip()
    if url:
        st.markdown(f"- [{label}]({url})")
    else:
        st.write(f"- {label}")


def _evidence_sources(result: Dict[str, Any]) -> list[Dict[str, Any]]:
    bundle = result.get("evidence_bundle", {})
    sources: list[Dict[str, Any]] = []

    for item in bundle.get("trusted_documents", {}).get("items", []):
        citation = item.get("citation", {}) if isinstance(item.get("citation"), dict) else {}
        sources.append(
            {
                "type": "RAG",
                "title": item.get("title", "Trusted document"),
                "source": item.get("source", "Local trusted corpus"),
                "summary": item.get("content", ""),
                "citation": citation,
            }
        )

    weather = bundle.get("weather")
    if isinstance(weather, dict) and weather:
        citation = weather.get("citation", {}) if isinstance(weather.get("citation"), dict) else {}
        sources.append(
            {
                "type": "Live weather",
                "title": citation.get("title", "Current local weather"),
                "source": citation.get("source", "OpenWeather"),
                "summary": (
                    f"{weather.get('condition', 'unknown')} at "
                    f"{float(weather.get('temperature_c', 0.0) or 0.0):.1f} C; "
                    f"wind {float(weather.get('wind_speed_mps', 0.0) or 0.0):.1f} m/s."
                ),
                "citation": citation,
            }
        )

    route_options = bundle.get("route_options", {}).get("options", [])
    for option in route_options:
        citation = option.get("citation", {}) if isinstance(option.get("citation"), dict) else {}
        sources.append(
            {
                "type": "Live route",
                "title": citation.get("title", f"Route via {option.get('mode', 'unknown mode')}"),
                "source": citation.get("source", "openrouteservice"),
                "summary": (
                    f"{option.get('mode', 'route')}: {option.get('distance_km', '?')} km, "
                    f"{option.get('duration_minutes', '?')} min."
                ),
                "citation": citation,
            }
        )

    grid = bundle.get("grid_intensity")
    if isinstance(grid, dict) and grid:
        citation = grid.get("citation", {}) if isinstance(grid.get("citation"), dict) else {}
        sources.append(
            {
                "type": "Live grid",
                "title": citation.get("title", "Grid carbon intensity"),
                "source": citation.get("source", "Electricity Maps"),
                "summary": (
                    f"{grid.get('carbon_intensity_gco2eq_kwh', '?')} gCO2e/kWh"
                    f" in {grid.get('zone', 'unknown zone')}."
                ),
                "citation": citation,
            }
        )

    news = bundle.get("news_briefs", {})
    if isinstance(news, dict):
        for article in news.get("articles", []):
            citation = {
                "source": article.get("source_name", "News article"),
                "title": article.get("title", "News article"),
                "url": article.get("url", ""),
                "retrieved_at": news.get("citation", {}).get("retrieved_at", ""),
            }
            sources.append(
                {
                    "type": "Web news",
                    "title": article.get("title", "News article"),
                    "source": article.get("source_name", "News article"),
                    "summary": article.get("description", ""),
                    "citation": citation,
                }
            )
        if news.get("citation") and not news.get("articles"):
            citation = news.get("citation", {})
            sources.append(
                {
                    "type": "Web search",
                    "title": citation.get("title", "News search"),
                    "source": citation.get("source", "NewsAPI"),
                    "summary": "The news search returned no article items for this run.",
                    "citation": citation,
                }
            )

    return sources


def _evidence_index(result: Dict[str, Any]) -> Dict[tuple[str, str, str], Dict[str, Any]]:
    index: Dict[tuple[str, str, str], Dict[str, Any]] = {}
    for source in _evidence_sources(result):
        citation = source.get("citation", {})
        if isinstance(citation, dict):
            index[_citation_key(citation)] = source
    return index


def _render_evidence_source(source: Dict[str, Any]) -> None:
    evidence_type = source.get("type", "Evidence")
    title = source.get("title", "Evidence source")
    source_name = source.get("source", "")
    summary = str(source.get("summary", "")).strip()
    st.markdown(f"**{evidence_type}: {title}**")
    if source_name:
        st.caption(source_name)
    if summary:
        st.write(summary[:700] + ("..." if len(summary) > 700 else ""))
    citation = source.get("citation", {})
    if isinstance(citation, dict) and citation:
        _render_citation_link(citation)


def _render_action_evidence(action: Dict[str, Any], result: Dict[str, Any], *, expanded: bool = False) -> None:
    citations = action.get("evidence_citations", []) if isinstance(action.get("evidence_citations"), list) else []
    evidence_lookup = _evidence_index(result)
    with st.expander("Evidence used for this recommendation", expanded=expanded):
        rationale = str(action.get("rationale", "")).strip()
        if rationale:
            st.markdown("**Agent rationale**")
            st.write(rationale)

        if action.get("implementation_steps"):
            st.markdown("**Suggested steps**")
            for step in action.get("implementation_steps", []):
                st.write(f"- {step}")

        if action.get("tradeoffs"):
            st.markdown("**Tradeoffs / uncertainty**")
            for tradeoff in action.get("tradeoffs", []):
                st.write(f"- {tradeoff}")

        st.markdown("**Linked evidence**")
        if not citations:
            st.info("No direct citation was attached to this action by the synthesis step.")
            return

        for citation in citations:
            source = evidence_lookup.get(_citation_key(citation))
            if source:
                _render_evidence_source(source)
            else:
                _render_citation_link(citation)


def _render_decision_package(result: Dict[str, Any]) -> None:
    package = result.get("decision_package", {})
    best = package.get("best_action", {})
    fallback = package.get("fallback_action", {})

    st.subheader("Decision Package")
    left, right = st.columns([1.3, 1])
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.success(best.get("title", "No grounded action selected"))
        st.write(best.get("summary", ""))
        st.write(package.get("reasoning_summary", ""))
        if best:
            _render_action_evidence(best, result, expanded=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Fallback action**")
        st.write(fallback.get("title", "No fallback action"))
        st.write(fallback.get("summary", ""))
        st.markdown("**Follow-up question**")
        st.info(package.get("next_feedback_question", ""))
        st.markdown('</div>', unsafe_allow_html=True)


def _render_evidence(result: Dict[str, Any]) -> None:
    package = result.get("decision_package", {})
    bundle = result.get("evidence_bundle", {})
    st.subheader("Evidence and Context")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Live context**")
        st.json(package.get("live_context_summary", {}))
        st.markdown('</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Evidence summary**")
        for item in package.get("evidence_summary", []):
            st.write(f"- {item}")
        st.markdown('</div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Trusted retrieval**")
        for item in bundle.get("trusted_documents", {}).get("items", [])[:3]:
            st.write(f"- {item.get('title', 'Untitled')}")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("**Evidence sources used by the agent**")
    evidence_sources = _evidence_sources(result)
    if not evidence_sources:
        st.info("No evidence sources were recorded for this run.")
    else:
        tabs = st.tabs(["RAG", "Web / news", "Live tools"])
        grouped = {
            "RAG": [item for item in evidence_sources if item.get("type") == "RAG"],
            "Web / news": [item for item in evidence_sources if item.get("type") in {"Web news", "Web search"}],
            "Live tools": [
                item
                for item in evidence_sources
                if item.get("type") in {"Live weather", "Live route", "Live grid"}
            ],
        }
        for tab, label in zip(tabs, grouped):
            with tab:
                if not grouped[label]:
                    st.caption("No evidence from this source type for this run.")
                    continue
                for source in grouped[label]:
                    with st.container():
                        _render_evidence_source(source)
                    st.divider()

    with st.expander("Citations", expanded=False):
        for citation in package.get("citations", []):
            _render_citation_link(citation)


def _render_candidates(result: Dict[str, Any]) -> None:
    st.subheader("Synthesized Candidate Actions")
    candidates = result.get("candidate_actions", [])
    if candidates:
        table = pd.DataFrame(
            [
                {
                    "Title": item.get("title", ""),
                    "Action Id": item.get("id", ""),
                    "Total": item.get("total_score", 0.0),
                    "Impact": item.get("impact_score", 0.0),
                    "Feasibility": item.get("feasibility_score", 0.0),
                    "Comfort": item.get("comfort_score", 0.0),
                    "Evidence": item.get("evidence_score", 0.0),
                }
                for item in candidates
            ]
        )
        st.dataframe(table, use_container_width=True, hide_index=True)
        for item in candidates:
            with st.container():
                st.markdown(f"**{item.get('title', item.get('id', 'Candidate action'))}**")
                st.write(item.get("summary", ""))
                _render_action_evidence(item, result, expanded=False)
            st.divider()

    rejected = result.get("rejected_actions", [])
    if rejected:
        with st.expander("Rejected actions", expanded=False):
            for item in rejected:
                st.markdown(f"**{item.get('title', item.get('id', 'Rejected action'))}**")
                for reason in item.get("rejection_reasons", []):
                    st.write(f"- {reason}")


def _render_trace_details(result: Dict[str, Any]) -> None:
    st.subheader("Detailed Trace")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Agent step history**")
        st.json(result.get("pipeline_trace", []))
    with col2:
        st.markdown("**Tool results**")
        st.json(result.get("tool_calls", []))


def _render_feedback_form(result: Dict[str, Any]) -> None:
    best = result.get("decision_package", {}).get("best_action", {})
    if not best:
        return
    st.subheader("Store Follow-Up Feedback")
    accepted_label = st.selectbox("Would you try this action?", ["undecided", "yes", "no"], key="feedback_acceptance")
    difficulty = st.slider("Expected / observed difficulty", 1, 5, 3, key="feedback_difficulty")
    notes = st.text_area("Outcome or barrier notes", key="feedback_notes")
    if st.button("Save feedback", key="save_feedback"):
        accepted = None if accepted_label == "undecided" else accepted_label == "yes"
        response = store_feedback(
            user_id=_user_id(),
            session_id=result["session_id"],
            action_id=best.get("id", ""),
            accepted=accepted,
            difficulty_score=difficulty,
            outcome_summary=notes or "No notes provided.",
        )
        if response.get("stored"):
            st.success("Feedback saved to Firebase.")


raw_input, context, profile, submitted = _build_profile()
status_box = st.empty()
live_trace_box = st.empty()

if submitted:
    st.session_state["live_events"] = []

    def _status_update(message: str) -> None:
        status_box.info(message)

    def _trace_update(event: Dict[str, Any]) -> None:
        st.session_state["live_events"].append(event)
        _render_event_feed(st.session_state["live_events"], live_trace_box)

    try:
        result = run_pipeline(
            profile,
            context,
            raw_input=raw_input,
            user_id=_user_id(),
            status_callback=_status_update,
            trace_callback=_trace_update,
        )
        st.session_state["latest_result"] = result
        status_box.empty()
    except LLMRequestError as exc:
        st.session_state["latest_result"] = None
        status_box.error(str(exc))
    except Exception as exc:
        st.session_state["latest_result"] = None
        status_box.error(f"Agent run failed: {exc}")

latest = st.session_state.get("latest_result")
events = st.session_state.get("live_events", [])
_render_event_feed(events, live_trace_box)

if latest:
    st.divider()
    _render_kpis(latest)
    st.divider()
    _render_decision_package(latest)
    st.divider()
    _render_evidence(latest)
    st.divider()
    _render_candidates(latest)
    st.divider()
    _render_trace_details(latest)
    st.divider()
    _render_feedback_form(latest)
