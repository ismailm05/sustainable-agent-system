"""Live agent dashboard for the evidence-grounded sustainability system."""

from __future__ import annotations

import os
import sys
import html
from typing import Any, Dict
from uuid import uuid4

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

load_dotenv(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env")))

from mcp_server.toolkit.llm import LLMRequestError
from pipeline.controller import load_memory, load_profile, run_pipeline, store_feedback
from services.auth_service import login_user, register_user


st.set_page_config(page_title="GreenStep Personal Agent", page_icon="AI", layout="wide")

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
    .home-shell {
        background: rgba(255,255,255,0.84);
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 20px;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 12px 34px rgba(15, 23, 42, 0.07);
        margin-bottom: 1rem;
    }
    .home-title {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0f172a;
        margin: 0;
    }
    .home-copy {
        color: #475569;
        margin: 0.25rem 0 0 0;
        max-width: 58rem;
    }
    .helper-copy {
        color: #64748b;
        font-size: 0.92rem;
        margin: 0.15rem 0 0.7rem 0;
    }
    .memory-row {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
        margin-top: 0.75rem;
    }
    .memory-pill {
        background: #ecfdf5;
        color: #065f46;
        border: 1px solid rgba(16, 185, 129, 0.22);
        border-radius: 999px;
        padding: 0.28rem 0.65rem;
        font-size: 0.86rem;
        font-weight: 700;
    }
    .memory-pill.warn {
        background: #fff7ed;
        color: #9a3412;
        border-color: rgba(249, 115, 22, 0.24);
    }
    .memory-pill.neutral {
        background: #eff6ff;
        color: #1d4ed8;
        border-color: rgba(59, 130, 246, 0.22);
    }
    .section-title {
        font-size: 1.05rem;
        font-weight: 800;
        color: #0f172a;
        margin-bottom: 0.35rem;
    }
    .learned-list {
        display: flex;
        flex-direction: column;
        gap: 0.4rem;
    }
    .learned-item {
        background: #f8fafc;
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 12px;
        padding: 0.55rem 0.65rem;
        color: #334155;
        font-size: 0.94rem;
    }
    .dna-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.75rem;
        margin: 0.75rem 0 1rem 0;
    }
    .dna-card {
        background: #ffffff;
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 16px;
        padding: 0.85rem;
        box-shadow: 0 8px 22px rgba(15, 23, 42, 0.05);
        min-height: 118px;
    }
    .dna-card .label {
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-size: 0.72rem;
        font-weight: 800;
        color: #64748b;
        margin-bottom: 0.35rem;
    }
    .dna-card .value {
        font-weight: 800;
        color: #0f172a;
        margin-bottom: 0.28rem;
    }
    .dna-card .detail {
        color: #475569;
        font-size: 0.9rem;
        margin: 0;
    }
    .plan-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.75rem;
        margin: 0.75rem 0 1rem 0;
    }
    .plan-card {
        background: #ffffff;
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 16px;
        padding: 0.9rem;
        min-height: 135px;
        box-shadow: 0 8px 22px rgba(15, 23, 42, 0.05);
    }
    .plan-card strong {
        color: #0f172a;
        display: block;
        margin-bottom: 0.35rem;
    }
    .plan-card p {
        color: #475569;
        margin: 0;
        font-size: 0.94rem;
    }
    @media (max-width: 900px) {
        .plan-grid, .dna-grid {
            grid-template-columns: 1fr;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>GreenStep Personal Agent</h1>
        <p>
            One realistic sustainability action at a time. Your agent remembers what fits you,
            checks evidence, and shows its work before recommending a weekly plan.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


def _user_id() -> str:
    auth_user = st.session_state.get("auth_user", {})
    if isinstance(auth_user, dict) and auth_user.get("user_id"):
        return str(auth_user["user_id"])
    if "agent_user_id" not in st.session_state:
        st.session_state["agent_user_id"] = f"user-{uuid4().hex[:10]}"
    return st.session_state["agent_user_id"]


def _display_name() -> str:
    auth_user = st.session_state.get("auth_user", {})
    if isinstance(auth_user, dict):
        return str(auth_user.get("display_name") or auth_user.get("email") or "there").strip()
    return "there"


def _render_auth_gate() -> bool:
    if st.session_state.get("auth_user"):
        left, right = st.columns([1, 0.18])
        with left:
            st.caption(f"Signed in as {_display_name()} - personal memory is active")
        with right:
            if st.button("Sign out", use_container_width=True):
                for key in ("auth_user", "latest_result", "live_events"):
                    st.session_state.pop(key, None)
                st.rerun()
        return True

    st.markdown('<div class="mini-label">Personal Agent Access</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel">Sign in or create an account so the agent can keep your profile, feedback, and decision history together.</div>',
        unsafe_allow_html=True,
    )
    login_tab, register_tab = st.tabs(["Sign in", "Create account"])
    with login_tab:
        email = st.text_input("Email", key="login_email")
        password = st.text_input("Password", type="password", key="login_password")
        if st.button("Sign in", type="primary", key="login_submit"):
            _handle_auth_result(login_user(email, password))

    with register_tab:
        display_name = st.text_input("Name", key="register_name")
        email = st.text_input("Email", key="register_email")
        password = st.text_input("Password", type="password", key="register_password")
        if st.button("Create account", type="primary", key="register_submit"):
            _handle_auth_result(register_user(email, password, display_name))
    return False


def _handle_auth_result(result: Dict[str, Any]) -> None:
    if result.get("ok"):
        st.session_state["auth_user"] = {
            "user_id": result.get("user_id", ""),
            "email": result.get("email", ""),
            "display_name": result.get("display_name", ""),
        }
        st.session_state.pop("latest_result", None)
        st.session_state.pop("live_events", None)
        st.rerun()
    st.error(result.get("error", "Authentication failed."))


def _render_personal_home() -> None:
    profile = load_profile(_user_id())
    memory = load_memory(_user_id())
    recent = memory.get("recent_decisions", []) if isinstance(memory.get("recent_decisions"), list) else []
    latest_decision = recent[0] if recent and isinstance(recent[0], dict) else {}
    feedback_count = len(memory.get("feedback", [])) if isinstance(memory.get("feedback"), list) else 0
    rejected = memory.get("rejected_actions", []) if isinstance(memory.get("rejected_actions"), list) else []
    successful = memory.get("successful_actions", []) if isinstance(memory.get("successful_actions"), list) else []

    st.markdown(
        f"""
        <div class="home-shell">
            <p class="home-title">Hi {_display_name()}, your personal agent is ready.</p>
            <p class="home-copy">
                It remembers your profile, past recommendations, and feedback so each run can avoid advice
                that did not fit your real life.
            </p>
            <div class="memory-row">
                <span class="memory-pill neutral">{len(recent)} past runs</span>
                <span class="memory-pill">{feedback_count} feedback notes</span>
                <span class="memory-pill warn">{len(rejected)} rejected actions</span>
                <span class="memory-pill">{len(successful)} successful actions</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, middle, right = st.columns([1.15, 1, 1])
    with left:
        st.markdown('<div class="section-title">Your profile</div>', unsafe_allow_html=True)
        profile_lines = _profile_summary_lines(profile)
        st.markdown(_profile_card_html(profile_lines), unsafe_allow_html=True)

    with middle:
        st.markdown('<div class="section-title">Last recommendation</div>', unsafe_allow_html=True)
        st.markdown(_last_recommendation_card_html(latest_decision), unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-title">Quick feedback</div>', unsafe_allow_html=True)
        if latest_decision and latest_decision.get("best_action_id"):
            _render_quick_feedback(latest_decision)
        else:
            st.write("After your first run, quick feedback buttons will appear here.")

    if memory.get("warning"):
        st.warning(f"Personal memory is not available yet: {memory.get('warning')}")
    else:
        _render_sustainability_dna(profile, memory)
        _render_learning_summary(memory)


def _render_sustainability_dna(profile: Dict[str, Any], memory: Dict[str, Any]) -> None:
    dna = _sustainability_dna(profile, memory)
    st.markdown('<div class="section-title">Personal Sustainability DNA</div>', unsafe_allow_html=True)
    cards = [
        (
            '<div class="dna-card">'
            f'<div class="label">{_escape(card["label"])}</div>'
            f'<div class="value">{_escape(card["value"])}</div>'
            f'<p class="detail">{_escape(card["detail"])}</p>'
            "</div>"
        )
        for card in dna
    ]
    st.markdown(f'<div class="dna-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def _profile_card_html(profile_lines: list[str]) -> str:
    if not profile_lines:
        body = "<p>Run the agent once and this area will fill with your saved preferences.</p>"
    else:
        items = "".join(f"<li>{_escape(line)}</li>" for line in profile_lines)
        body = f"<ul>{items}</ul>"
    return f'<div class="panel">{body}</div>'


def _last_recommendation_card_html(decision: Dict[str, Any]) -> str:
    if not decision:
        return '<div class="panel"><p>No recommendations yet. Start with one realistic situation below.</p></div>'
    title = _escape(decision.get("best_action_title", "Recent action"))
    caption = _escape(_decision_caption(decision))
    return (
        '<div class="panel">'
        f"<strong>{title}</strong>"
        f'<p class="helper-copy">{caption}</p>'
        "<p>Tell the agent how it went so the next recommendation gets sharper.</p>"
        "</div>"
    )


def _escape(value: Any) -> str:
    return html.escape(str(value or "").strip())


def _sustainability_dna(profile: Dict[str, Any], memory: Dict[str, Any]) -> list[Dict[str, str]]:
    feedback = memory.get("feedback", []) if isinstance(memory.get("feedback"), list) else []
    rejected = memory.get("rejected_actions", []) if isinstance(memory.get("rejected_actions"), list) else []
    successful = memory.get("successful_actions", []) if isinstance(memory.get("successful_actions"), list) else []
    failure_keywords = [
        str(item).replace("_", " ")
        for item in memory.get("failure_keywords", [])
        if str(item).strip() and str(item).strip().lower() not in {"action", "practice"}
    ]

    style = "Low-friction changer"
    style_detail = "Your agent should start with small changes that preserve comfort."
    if successful and len(successful) >= len(rejected):
        style = "Repeatable-action builder"
        style_detail = "You have signals the agent can reuse and strengthen."
    elif len(rejected) >= 2:
        style = "Careful experimenter"
        style_detail = "Your agent should avoid big leaps and test smaller alternatives."

    mobility = "Car-compatible plans"
    mobility_detail = "Current profile favors personal transport, so plans should not force a full mode switch."
    if str(profile.get("transport", "")).strip() in {"bike", "walking"}:
        mobility = "Active mobility ready"
        mobility_detail = "Walking or cycling ideas can be considered when weather and route evidence fit."
    elif str(profile.get("transport", "")).strip() == "public_transport":
        mobility = "Transit-aware planner"
        mobility_detail = "Transit options can be considered, but comfort and reliability still matter."

    avoid = "Avoid repeating rejects"
    avoid_detail = ", ".join(str(item).replace("_", " ") for item in rejected[:2]) or "No rejected action patterns yet."
    if failure_keywords:
        avoid_detail = f"Watch barriers: {', '.join(failure_keywords[:3])}."

    next_move = "Best next strategy"
    next_detail = "Offer one main action, one backup, and a tiny version for busy days."
    if feedback and all(item.get("accepted") is False for item in feedback[: min(3, len(feedback))]):
        next_detail = "Shrink the next plan and avoid actions that need coordination or extra time."

    return [
        {"label": "Style", "value": style, "detail": style_detail},
        {"label": "Mobility fit", "value": mobility, "detail": mobility_detail},
        {"label": "Avoid", "value": avoid, "detail": avoid_detail},
        {"label": "Next move", "value": next_move, "detail": next_detail},
    ]


def _profile_summary_lines(profile: Dict[str, Any]) -> list[str]:
    fields = [
        ("Location", profile.get("location")),
        ("Main transport", profile.get("transport")),
        ("Commute", f"{profile.get('commute_distance_km')} km" if profile.get("commute_distance_km") is not None else ""),
        ("Energy use", profile.get("energy_use")),
        ("Budget sensitivity", profile.get("budget_sensitivity")),
        ("Comfort preference", profile.get("comfort_preference")),
    ]
    lines = []
    for label, value in fields:
        text = str(value or "").strip()
        if text:
            lines.append(f"{label}: {text}")
    return lines


def _render_learning_summary(memory: Dict[str, Any]) -> None:
    learned = _learning_items(memory)
    if not learned:
        return
    st.markdown('<div class="section-title">What your agent learned</div>', unsafe_allow_html=True)
    html = '<div class="learned-list">'
    for item in learned[:4]:
        html += f'<div class="learned-item">{_escape(item)}</div>'
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def _learning_items(memory: Dict[str, Any]) -> list[str]:
    items: list[str] = []
    rejected = [str(item).replace("_", " ") for item in memory.get("rejected_actions", []) if str(item).strip()]
    successful = [str(item).replace("_", " ") for item in memory.get("successful_actions", []) if str(item).strip()]
    failure_keywords = [
        str(item).replace("_", " ")
        for item in memory.get("failure_keywords", [])
        if str(item).strip() and str(item).strip().lower() not in {"action", "practice"}
    ]
    if rejected:
        items.append("Avoid repeating: " + ", ".join(rejected[:2]) + ".")
    if successful:
        items.append("Lean into actions like: " + ", ".join(successful[:2]) + ".")
    if failure_keywords:
        items.append("Watch for barriers around: " + ", ".join(failure_keywords[:4]) + ".")
    feedback = memory.get("feedback", []) if isinstance(memory.get("feedback"), list) else []
    if feedback:
        items.append("Use recent feedback before creating the next plan.")
    return items


def _decision_caption(decision: Dict[str, Any]) -> str:
    parts = [
        str(decision.get("context", "")).strip(),
        str(decision.get("created_at", "")).strip(),
    ]
    return " | ".join(part for part in parts if part)


def _render_quick_feedback(decision: Dict[str, Any]) -> None:
    cols = st.columns(3)
    feedback_options = [
        ("Worked", True, 1, "This action worked for me."),
        ("Too hard", False, 5, "This action was too hard in practice."),
        ("Not relevant", False, 3, "This action did not fit my situation."),
    ]
    for col, (label, accepted, difficulty, summary) in zip(cols, feedback_options):
        with col:
            if st.button(label, key=f"quick_feedback_{label.lower().replace(' ', '_')}", use_container_width=True):
                response = store_feedback(
                    user_id=_user_id(),
                    session_id=str(decision.get("session_id", "")),
                    action_id=str(decision.get("best_action_id", "")),
                    accepted=accepted,
                    difficulty_score=difficulty,
                    outcome_summary=summary,
                )
                if response.get("stored"):
                    st.success("Saved. The next plan will use this.")
                else:
                    st.error(response.get("warning", "Could not save feedback."))


def _apply_prompt_starter(text: str) -> None:
    st.session_state["mission_input"] = text


def _render_prompt_starters() -> None:
    starters = [
        ("Easy win", "Give me the easiest realistic sustainability action I can do this week."),
        ("Avoid past failures", "Recommend something new that avoids what was too hard for me before."),
        ("Higher impact", "Give me a higher-impact option, but keep it realistic for my comfort and budget."),
    ]
    cols = st.columns(len(starters))
    for col, (label, text) in zip(cols, starters):
        with col:
            st.button(label, key=f"starter_{label.lower().replace(' ', '_')}", on_click=_apply_prompt_starter, args=(text,), use_container_width=True)


def _build_profile() -> tuple[str, str, Dict[str, Any], bool]:
    stored_profile = load_profile(_user_id())
    intake_left, intake_right = st.columns([1.55, 1])
    with intake_left:
        st.markdown('<div class="mini-label">This week</div>', unsafe_allow_html=True)
        st.markdown(
            '<p class="helper-copy">Start with a goal, a constraint, or choose a starter. The agent will fill gaps from your profile and memory.</p>',
            unsafe_allow_html=True,
        )
        _render_prompt_starters()
        raw_input = st.text_area(
            "What should your agent solve?",
            height=180,
            placeholder=(
                "Example: I want to reduce my footprint but transit here is unreliable, "
                "biking failed for me in summer, and I want realistic changes only."
            ),
            key="mission_input",
        )
        destination = st.text_input(
            "Optional destination for mobility routing",
            value=str(stored_profile.get("destination", "") or ""),
            placeholder="Example: Tunis City Center",
        )
    with intake_right:
        st.markdown('<div class="mini-label">Profile Context</div>', unsafe_allow_html=True)
        context_choice = st.selectbox("Focus area", ["mobility", "digital", "energy", "custom"])
        if context_choice == "custom":
            context = st.text_input("Custom focus area", value="food").strip().lower() or "sustainability"
        else:
            context = context_choice
        location = st.text_input("Location", value=str(stored_profile.get("location", "Tunis") or "Tunis"))
        transport_options = ["car", "public_transport", "bike", "walking"]
        transport = st.selectbox(
            "Current main transport",
            transport_options,
            index=_option_index(transport_options, stored_profile.get("transport"), 0),
        )
        commute_distance = st.slider(
            "Commute distance (km)",
            0,
            50,
            _bounded_int(stored_profile.get("commute_distance_km"), default=8, minimum=0, maximum=50),
        )
        streaming_options = ["sd", "hd", "4k"]
        streaming = st.selectbox(
            "Streaming quality",
            streaming_options,
            index=_option_index(streaming_options, stored_profile.get("streaming"), 1),
        )
        level_options = ["low", "medium", "high"]
        energy_use = st.selectbox(
            "Energy use",
            level_options,
            index=_option_index(level_options, stored_profile.get("energy_use"), 1),
        )
        mobility_aid = st.checkbox(
            "Mobility / accessibility constraint",
            value=bool(stored_profile.get("mobility_aid", False)),
        )
        budget = st.selectbox(
            "Budget sensitivity",
            level_options,
            index=_option_index(level_options, stored_profile.get("budget_sensitivity"), 1),
        )
        comfort = st.selectbox(
            "Comfort preference",
            level_options,
            index=_option_index(level_options, stored_profile.get("comfort_preference"), 1),
        )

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
    return raw_input, context, profile, st.button("Build my weekly plan", type="primary", use_container_width=True)


def _option_index(options: list[str], value: Any, default: int) -> int:
    try:
        return options.index(str(value).strip())
    except ValueError:
        return default


def _bounded_int(value: Any, *, default: int, minimum: int, maximum: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    return max(minimum, min(maximum, number))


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
        title, meta = _friendly_agent_decision(event)
        return f"""
        <div class="step-card">
            <div class="trace-title">Step {step} - {title}</div>
            <div class="trace-meta">{meta}</div>
            <div>{_friendly_thought(event)}</div>
        </div>
        """
    if event_type == "tool_call":
        title, meta = _friendly_tool_call(event)
        return f"""
        <div class="step-card tool">
            <div class="trace-title">Step {step} - {title}</div>
            <div class="trace-meta">{meta}</div>
            <div>{_friendly_tool_detail(event)}</div>
        </div>
        """
    if event_type == "tool_result":
        css = "step-card tool" if event.get("success") else "step-card fail"
        title, meta = _friendly_tool_result(event)
        return f"""
        <div class="{css}">
            <div class="trace-title">Step {step} - {title}</div>
            <div class="trace-meta">{meta}</div>
            <div>{event.get('summary', '')}</div>
        </div>
        """
    if event_type == "finalize":
        return f"""
        <div class="step-card final">
            <div class="trace-title">Step {step} - Building your plan</div>
            <div class="trace-meta">Selected action: {str(event.get('selected_action_id', '')).replace('_', ' ')}</div>
            <div>{event.get('summary', '')}</div>
        </div>
        """
    return f"""
    <div class="step-card">
        <div class="trace-title">Event</div>
        <div>{event}</div>
    </div>
    """


def _friendly_agent_decision(event: Dict[str, Any]) -> tuple[str, str]:
    decision = str(event.get("decision", "")).strip()
    tool_name = str(event.get("tool_name", "")).strip()
    if decision == "finalize":
        return "Choosing the final plan", "The agent has enough evidence and is selecting the best option."
    if tool_name:
        return "Deciding what to check next", f"Next check: {_tool_label(tool_name)}"
    return "Thinking through your situation", "The agent is choosing the next useful move."


def _friendly_tool_call(event: Dict[str, Any]) -> tuple[str, str]:
    tool_name = str(event.get("tool_name", "")).strip()
    return _tool_call_title(tool_name), _tool_label(tool_name)


def _friendly_tool_result(event: Dict[str, Any]) -> tuple[str, str]:
    tool_name = str(event.get("tool_name", "")).strip()
    status = "Done" if event.get("success") else "Needs a fallback"
    return _tool_result_title(tool_name, bool(event.get("success"))), f"{status} - {_tool_label(tool_name)}"


def _friendly_thought(event: Dict[str, Any]) -> str:
    thought = str(event.get("thought", "")).strip()
    tool_name = str(event.get("tool_name", "")).strip()
    if "prior feedback" in thought.lower() or tool_name == "load_user_memory":
        return "I am checking what you tried before so I do not repeat advice that did not fit."
    if tool_name == "retrieve_trusted_documents":
        return "I am grounding the plan in trusted sustainability guidance before recommending anything."
    if tool_name == "compute_footprint":
        return "I am estimating your current baseline so the plan stays realistic."
    if tool_name == "resolve_location":
        return "I am resolving your location so live checks can use the right place."
    if tool_name == "fetch_route_options":
        return "I am checking whether the route makes alternative mobility realistic."
    if tool_name == "fetch_weather":
        return "I am checking weather because comfort and safety can change the right recommendation."
    if tool_name == "build_candidate_actions":
        return "I am comparing possible actions against your profile, memory, and evidence."
    return thought or "The agent is deciding the next useful step."


def _friendly_tool_detail(event: Dict[str, Any]) -> str:
    tool_name = str(event.get("tool_name", "")).strip()
    arguments = event.get("arguments", {}) if isinstance(event.get("arguments"), dict) else {}
    if tool_name == "load_user_memory":
        return "Looking at your feedback history and saved profile."
    if tool_name == "retrieve_trusted_documents":
        return f"Searching trusted guidance for: {arguments.get('domain', 'sustainability')}."
    if tool_name == "compute_footprint":
        return "Estimating the weekly footprint from your current profile."
    if tool_name == "resolve_location":
        return f"Finding coordinates for {arguments.get('query', 'your location')}."
    if tool_name == "fetch_route_options":
        return f"Comparing route options for {arguments.get('destination_query', 'your destination')}."
    if tool_name == "fetch_weather":
        return "Checking current local weather."
    if tool_name == "fetch_grid_carbon_intensity":
        return "Checking current electricity carbon intensity."
    if tool_name == "fetch_news_briefs":
        return "Checking recent public reporting that could change the plan."
    if tool_name == "build_candidate_actions":
        return "Generating and scoring candidate actions."
    return "Running a supporting check."


def _tool_label(tool_name: str) -> str:
    labels = {
        "load_user_memory": "personal memory",
        "retrieve_trusted_documents": "trusted guidance",
        "compute_footprint": "baseline footprint",
        "resolve_location": "location",
        "fetch_weather": "weather",
        "fetch_route_options": "route options",
        "fetch_grid_carbon_intensity": "electricity context",
        "fetch_news_briefs": "recent news",
        "build_candidate_actions": "candidate plans",
    }
    return labels.get(tool_name, tool_name.replace("_", " "))


def _tool_call_title(tool_name: str) -> str:
    titles = {
        "load_user_memory": "Checking your memory",
        "retrieve_trusted_documents": "Reading trusted guidance",
        "compute_footprint": "Estimating your baseline",
        "resolve_location": "Locating your context",
        "fetch_weather": "Checking the weather",
        "fetch_route_options": "Checking the route",
        "fetch_grid_carbon_intensity": "Checking the grid",
        "fetch_news_briefs": "Checking recent context",
        "build_candidate_actions": "Comparing possible plans",
    }
    return titles.get(tool_name, "Running a supporting check")


def _tool_result_title(tool_name: str, success: bool) -> str:
    if not success:
        return "That check did not work"
    titles = {
        "load_user_memory": "Memory loaded",
        "retrieve_trusted_documents": "Guidance found",
        "compute_footprint": "Baseline estimated",
        "resolve_location": "Location found",
        "fetch_weather": "Weather checked",
        "fetch_route_options": "Route checked",
        "fetch_grid_carbon_intensity": "Grid checked",
        "fetch_news_briefs": "Recent context checked",
        "build_candidate_actions": "Plans compared",
    }
    return titles.get(tool_name, "Check completed")


def _render_event_feed(events: list[Dict[str, Any]], container) -> None:
    with container.container():
        st.markdown('<div class="mini-label">How your agent is working</div>', unsafe_allow_html=True)
        if not events:
            st.markdown('<div class="panel">Once you start, you will see what the agent checks before it recommends a plan.</div>', unsafe_allow_html=True)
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

    st.subheader("Your Weekly Plan")
    _render_weekly_plan(best, fallback)
    st.subheader("Why This Fits")
    left, right = st.columns([1.3, 1])
    with left:
        st.success(best.get("title", "No grounded action selected"))
        st.write(best.get("summary", ""))
        st.write(package.get("reasoning_summary", ""))
        if best:
            _render_action_evidence(best, result, expanded=True)
    with right:
        st.markdown("**Fallback action**")
        st.write(fallback.get("title", "No fallback action"))
        st.write(fallback.get("summary", ""))
        st.markdown("**Follow-up question**")
        st.info(package.get("next_feedback_question", ""))


def _render_weekly_plan(best: Dict[str, Any], fallback: Dict[str, Any]) -> None:
    tiny = _tiny_version(best)
    cards = [
        ("Main action", best.get("title", "No action selected"), best.get("summary", "")),
        ("Backup action", fallback.get("title", "No backup selected"), fallback.get("summary", "")),
        ("Tiny version", tiny["title"], tiny["summary"]),
    ]
    plan_cards = [
        (
            '<div class="plan-card">'
            f'<strong>{_escape(label)}: {_escape(title)}</strong>'
            f'<p>{_escape(summary)}</p>'
            "</div>"
        )
        for label, title, summary in cards
    ]
    st.markdown(f'<div class="plan-grid">{"".join(plan_cards)}</div>', unsafe_allow_html=True)


def _tiny_version(action: Dict[str, Any]) -> Dict[str, str]:
    steps = action.get("implementation_steps", []) if isinstance(action.get("implementation_steps"), list) else []
    if steps:
        return {"title": "Do the first step only", "summary": str(steps[0])}
    title = str(action.get("title", "Try a smaller version")).strip()
    return {
        "title": "Do a 10-minute version",
        "summary": f"Try the smallest practical version of {title.lower()} once this week.",
    }


def _render_evidence(result: Dict[str, Any]) -> None:
    package = result.get("decision_package", {})
    bundle = result.get("evidence_bundle", {})
    st.subheader("What The Agent Checked")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Real-world context**")
        st.json(package.get("live_context_summary", {}))
    with col2:
        st.markdown("**What mattered**")
        for item in package.get("evidence_summary", []):
            st.write(f"- {item}")
    with col3:
        st.markdown("**Trusted guidance**")
        for item in bundle.get("trusted_documents", {}).get("items", [])[:3]:
            st.write(f"- {item.get('title', 'Untitled')}")

    st.markdown("**Sources used by the agent**")
    evidence_sources = _evidence_sources(result)
    if not evidence_sources:
        st.info("No evidence sources were recorded for this run.")
    else:
        tabs = st.tabs(["Trusted guidance", "News", "Live checks"])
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
    actions = _feedback_action_options(result)
    if not actions:
        return
    st.subheader("Store Follow-Up Feedback")
    st.caption(f"Feedback is saved for user memory: {_user_id()}")
    selected_index = st.selectbox(
        "Which action is this feedback about?",
        range(len(actions)),
        format_func=lambda index: actions[index].get("title", actions[index].get("id", "Action")),
        key="feedback_action_index",
    )
    selected_action = actions[int(selected_index)]
    accepted_label = st.selectbox("Would you try this action?", ["undecided", "yes", "no"], key="feedback_acceptance")
    difficulty = st.slider("Expected / observed difficulty", 1, 5, 3, key="feedback_difficulty")
    notes = st.text_area("Outcome or barrier notes", key="feedback_notes")
    if st.button("Save feedback to memory", key="save_feedback"):
        accepted = None if accepted_label == "undecided" else accepted_label == "yes"
        response = store_feedback(
            user_id=_user_id(),
            session_id=result["session_id"],
            action_id=selected_action.get("id", ""),
            accepted=accepted,
            difficulty_score=difficulty,
            outcome_summary=notes or "No notes provided.",
        )
        if response.get("stored"):
            st.success("Feedback saved. Run the agent again and it will load this memory before recommendation synthesis.")
        else:
            st.error(f"Feedback was not saved: {response.get('warning', 'unknown storage error')}")


def _feedback_action_options(result: Dict[str, Any]) -> list[Dict[str, Any]]:
    package = result.get("decision_package", {})
    raw_actions = [
        package.get("best_action", {}),
        package.get("fallback_action", {}),
        *result.get("candidate_actions", []),
    ]
    actions: list[Dict[str, Any]] = []
    seen: set[str] = set()
    for action in raw_actions:
        if not isinstance(action, dict):
            continue
        action_id = str(action.get("id", "")).strip()
        title = str(action.get("title", "")).strip()
        if not action_id or action_id in seen:
            continue
        actions.append({"id": action_id, "title": title or action_id})
        seen.add(action_id)
    return actions


if not _render_auth_gate():
    st.stop()

_render_personal_home()

st.divider()
st.markdown("### Build A New Weekly Plan")
raw_input, context, profile, submitted = _build_profile()
status_box = st.empty()
live_trace_box = st.empty()

if submitted:
    st.session_state["live_events"] = []
    progress_box = st.progress(0)
    status_steps = {"count": 0}

    def _status_update(message: str) -> None:
        status_steps["count"] += 1
        progress_box.progress(min(95, 15 + status_steps["count"] * 18))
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
        progress_box.progress(100)
        status_box.empty()
    except LLMRequestError as exc:
        st.session_state["latest_result"] = None
        progress_box.empty()
        status_box.error(str(exc))
    except Exception as exc:
        st.session_state["latest_result"] = None
        progress_box.empty()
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
