"""AI-first Streamlit interface for the sustainability assistant."""

from __future__ import annotations

import os
import sys
from typing import Any, Callable, Dict
from uuid import uuid4

import streamlit as st

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from orchestrator.orchestrator import run_pipeline


# ---------------------------------------------------------------------------
# Pipeline wrapper
# ---------------------------------------------------------------------------

def _run_pipeline(
    profile: Dict[str, Any],
    context: str,
    raw_input: str = "",
    status_callback: Callable[[str], None] | None = None,
) -> Dict[str, Any]:
    """Run the main assistant flow with optional free-text understanding."""

    if "assistant_user_id" not in st.session_state:
        st.session_state["assistant_user_id"] = f"streamlit-user-{uuid4().hex[:12]}"
    return run_pipeline(
        profile,
        context,
        raw_input=raw_input or None,
        mode="multi_agent",
        log_decision=True,
        user_id=st.session_state["assistant_user_id"],
        status_callback=status_callback,
    )


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------

def _build_input_section() -> tuple[str, Dict[str, Any], str, bool]:
    """Build the input section: free text (primary) → form (collapsed) → submit."""

    # --- 1. Free text input (PRIMARY) ---
    st.markdown("### 🧠 Tell the AI about yourself")
    st.caption(
        "Describe your situation in your own words. "
        "The structured form below refines key details for more accurate recommendations."
    )
    user_text = st.text_area(
        "Your habits, goals, and constraints",
        placeholder=(
            "Example: I want to be more eco-friendly but I still use my car a lot "
            "because public transport is unreliable here. I tried biking last year "
            "but stopped because of the heat. I don't want unrealistic changes."
        ),
        height=140,
        key="user_free_text",
    )

    # --- 2. Structured form (SECONDARY, collapsed) ---
    with st.expander("⚙️ Refine structured details", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            location = st.text_input("Location", value="Tunis")
            transport = st.selectbox("Transport", ["car", "public_transport", "bike", "walking"])
            streaming = st.selectbox("Streaming quality", ["sd", "hd", "4k"], index=1)
            budget_sensitivity = st.selectbox("Budget sensitivity", ["low", "medium", "high"], index=1)
        with col2:
            commute_distance_km = st.slider("Commute distance (km)", 0, 50, 8)
            energy_use = st.selectbox("Energy use", ["low", "medium", "high"], index=1)
            mobility_aid = st.checkbox("Mobility aid / constraint")
            comfort_preference = st.selectbox("Comfort preference", ["low", "medium", "high"], index=1)

    # --- 3. Context selector ---
    context = st.selectbox("🎯 What do you want help with?", ["mobility", "digital", "energy"])

    submitted = st.button("Get recommendation", type="primary", use_container_width=True)

    profile = {
        "transport": transport,
        "location": location.strip() or "Tunis",
        "commute_distance_km": commute_distance_km,
        "streaming": streaming,
        "energy_use": energy_use,
        "mobility_aid": mobility_aid,
        "budget_sensitivity": budget_sensitivity,
        "comfort_preference": comfort_preference,
        "openness_to_change": "medium",
        "preferred_notification_style": "gentle",
    }
    return user_text, profile, context, submitted


def _render_ai_understanding(result: Dict[str, Any]) -> None:
    """Display what the AI understood from the user's input."""

    parsed = result.get("parsed_input", {})
    summary = parsed.get("understanding_summary", "")
    mode = parsed.get("parsing_mode", "structured_only")

    if mode == "hybrid" and summary:
        st.markdown("### 🧠 What the AI understood")
        st.info(summary)

        col1, col2 = st.columns(2)
        with col1:
            goals = parsed.get("goals", [])
            if goals:
                st.markdown("**Goals detected:**")
                for goal in goals:
                    st.markdown(f"- {goal}")

            constraints = parsed.get("constraints", [])
            if constraints:
                st.markdown("**Constraints detected:**")
                for c in constraints:
                    st.markdown(f"- {c}")

            past_failures = parsed.get("past_failures", [])
            if past_failures:
                st.markdown("**Past attempts that didn't work:**")
                for f in past_failures:
                    st.markdown(f"- ⚠️ {f}")

        with col2:
            preferences = parsed.get("preferences", [])
            if preferences:
                st.markdown("**Preferences:**")
                for p in preferences:
                    st.markdown(f"- {p}")

            motivation = parsed.get("motivation_level", "medium")
            motivation_emoji = {"low": "😐", "medium": "🙂", "high": "🔥"}.get(motivation, "🙂")
            st.markdown(f"**Motivation level:** {motivation_emoji} {motivation.capitalize()}")

            risk_flags = parsed.get("risk_flags", [])
            if risk_flags:
                st.markdown("**Risk flags:**")
                for r in risk_flags:
                    st.markdown(f"- 🚩 {r}")

        contradictions = parsed.get("contradictions", [])
        if contradictions:
            st.warning("**Contradictions detected:** " + " · ".join(contradictions))


def _render_summary_cards(result: Dict[str, Any]) -> None:
    """Display key metrics as cards."""

    recommendation = result.get("recommendation_final") or result.get("working_recommendation") or {}
    ethics = result.get("ethical_assessment", {})
    co2 = recommendation.get("co2_estimate", {})
    cost = recommendation.get("cost_estimate", {})

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Sustainability", f"{recommendation.get('sustainability_score', 0.0):.2f}")
    col2.metric("Confidence", f"{recommendation.get('confidence_score', 0.0):.2f}")
    col3.metric("CO₂ / week", f"{co2.get('estimated_co2_savings_kg_per_week', 0.0):.2f} kg")
    col4.metric("Cost / month", f"{cost.get('estimated_monthly_cost_delta', 0):.0f}")
    col5.metric("Ethical severity", str(ethics.get("severity", 0)))


def _best_explanation(result: Dict[str, Any]) -> str:
    """Return an explanation that is not just a duplicate of the recommendation."""

    recommendation = (result.get("recommendation_final", {}).get("recommendation") or "").strip()
    explanation = (result.get("explainability", {}).get("user_explanation") or "").strip()
    justification = (result.get("explainability", {}).get("justification") or "").strip()
    reasoning = (result.get("recommendation_final", {}).get("reasoning") or "").strip()
    benefit = (result.get("recommendation_final", {}).get("environmental_benefit") or "").strip()

    if explanation and explanation.lower() != recommendation.lower():
        return explanation
    if justification and justification.lower() != recommendation.lower():
        return justification
    if reasoning and reasoning.lower() != recommendation.lower():
        return reasoning
    return benefit


def _reliability_notes(result: Dict[str, Any]) -> list[str]:
    """Return human-readable reliability diagnostics."""

    notes: list[str] = []
    log_record = result.get("log_record", {})
    fallback_flags = log_record.get("fallback_flags", {}) or {}
    weather = result.get("external_context", {}).get("weather", {})
    agent_traces = result.get("agent_traces", [])

    if fallback_flags.get("invalid_planner_action"):
        notes.append("Planner recovery was used because a planner decision was invalid.")
    if fallback_flags.get("max_steps_reached"):
        notes.append("The orchestrator hit its step limit and used the final safety layer.")
    if fallback_flags.get("recommendation_recovered"):
        notes.append("The recommendation had to be recovered after an incomplete planning/agent pass.")
    if fallback_flags.get("ethical_defaulted"):
        notes.append("A default ethical assessment was used because the ethical agent did not finish cleanly.")
    if fallback_flags.get("explainability_defaulted"):
        notes.append("A default explainability bundle was used because the explainability agent did not finish cleanly.")

    agent_fallbacks = [trace.get("agent_name", "agent") for trace in agent_traces if trace.get("fallback_triggered")]
    if agent_fallbacks:
        notes.append("Agent fallback triggered in: " + ", ".join(agent_fallbacks))

    if weather.get("fallback_used"):
        notes.append(f"Weather used a fallback source (`{weather.get('source', 'unknown')}`).")

    if not notes:
        notes.append("No internal recovery path was needed in this run.")

    return notes


def _render_why_this_fits(result: Dict[str, Any]) -> None:
    """Render context-aware recommendation display with NLU insights."""

    recommendation = result.get("recommendation_final") or result.get("working_recommendation") or {}
    external = result.get("external_context", {})
    weather = external.get("weather", {})
    transport = external.get("transport", {})
    parsed = result.get("parsed_input", {})

    st.markdown("### 🎯 Why This Fits You")

    left, right = st.columns([1.3, 1])
    with left:
        st.markdown("**Recommendation**")
        rec_text = recommendation.get("recommendation", "No recommendation generated.")
        st.success(rec_text)

        st.markdown("**Explanation**")
        st.write(_best_explanation(result))

        st.markdown("**Environmental benefit**")
        st.write(recommendation.get("environmental_benefit", ""))

    with right:
        st.markdown("**Context used**")
        if weather:
            st.write(f"☁️ Weather: {weather.get('condition', 'unknown').title()} at {weather.get('temperature_c', 'N/A')}°C")
        if transport:
            alternatives = transport.get("alternatives", [])
            if alternatives:
                st.write("🚌 Transport options: " + ", ".join(alternatives))
        st.write(f"📍 Location: {external.get('location', 'unknown')}")
        st.write(f"🎯 Focus: {external.get('context', result.get('context', 'general'))}")

        # NLU-informed constraint display
        constraints = parsed.get("constraints", [])
        past_failures = parsed.get("past_failures", [])
        if constraints or past_failures:
            st.markdown("**How your input shaped this:**")
            for c in constraints:
                st.write(f"🔒 Constraint: {c}")
            for f in past_failures:
                st.write(f"⚠️ Avoided because: {f}")

    # Applied profile constraints
    profile = result.get("profile", {})
    applied_constraints = []
    if profile.get("transit_availability_override") is False:
        applied_constraints.append("public transport unavailable")
    if profile.get("bike_availability_override") is False:
        applied_constraints.append("biking unavailable or unsafe")
    if profile.get("hard_constraints"):
        applied_constraints.extend(str(item) for item in profile.get("hard_constraints", []))
    if applied_constraints:
        st.warning("Applied constraints: " + ", ".join(dict.fromkeys(applied_constraints)))


def _render_supporting_details(result: Dict[str, Any]) -> None:
    """Render expandable supporting details section."""

    recommendation = result.get("recommendation_final") or result.get("working_recommendation") or {}
    cost = recommendation.get("cost_estimate", {})
    co2 = recommendation.get("co2_estimate", {})
    weather = result.get("external_context", {}).get("weather", {})

    with st.expander("📋 More details"):
        st.markdown("**Tradeoff summary**")
        st.write(cost.get("summary", "No tradeoff summary available."))

        st.markdown("**CO₂ estimate assumptions**")
        for item in co2.get("assumptions", []):
            st.write(f"- {item}")

        st.markdown("**Ethical review**")
        st.write(result.get("ethical_assessment", {}).get("ethical_analysis", ""))

        st.markdown("**Reliability**")
        st.write(
            f"Internal fallback used: {'Yes' if result.get('fallback_triggered') else 'No'}"
        )
        for note in _reliability_notes(result):
            st.write(f"- {note}")
        st.write(f"Weather source: {weather.get('source', 'unknown')}")

        st.markdown("**Technical trace**")
        st.code(result.get("explainability", {}).get("technical_trace", ""), language="text")


# ---------------------------------------------------------------------------
# Page config and styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Agentic Sustainability Assistant",
    page_icon="🌿",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
        background: linear-gradient(145deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
        color: #e2e8f0;
    }

    /* Header styling */
    h1 {
        background: linear-gradient(135deg, #34d399 0%, #3b82f6 50%, #8b5cf6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }
    h3 {
        color: #94a3b8 !important;
        font-weight: 500 !important;
    }

    /* Cards and containers */
    div[data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.8);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(148, 163, 184, 0.15);
        padding: 0.8rem;
        border-radius: 1rem;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.3);
    }
    div[data-testid="stMetric"] label {
        color: #94a3b8 !important;
        font-size: 0.75rem !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #e2e8f0 !important;
        font-weight: 600 !important;
    }

    /* Expander styling */
    div[data-testid="stExpander"] {
        background: rgba(30, 41, 59, 0.5);
        border: 1px solid rgba(148, 163, 184, 0.1);
        border-radius: 0.75rem;
    }

    /* Text area */
    textarea {
        background-color: #1e293b !important;
        color: white !important;
        border-radius: 10px !important;
        border: 1px solid #334155 !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 0.95rem !important;
    }

    /* Text input */
    input {
        background-color: #1e293b !important;
        color: white !important;
        border-radius: 10px !important;
        border: 1px solid #334155 !important;
    }

    textarea:focus, input:focus {
        border-color: #3b82f6 !important;
        box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.25) !important;
    }

    /* Placeholder text */
    textarea::placeholder,
    input::placeholder {
        color: #94a3b8 !important;
    }

    /* Selectbox */
    div[data-baseweb="select"] {
        background-color: #1e293b !important;
        color: white !important;
    }

    /* Labels */
    label {
        color: #cbd5f5 !important;
    }

    /* Slider text */
    .stSlider {
        color: white !important;
    }

    /* Button */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #3b82f6, #8b5cf6) !important;
        border: none !important;
        border-radius: 0.75rem !important;
        padding: 0.6rem 2rem !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        letter-spacing: 0.02em;
        transition: all 0.3s ease !important;
    }
    .stButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(59, 130, 246, 0.4) !important;
    }

    /* Alert boxes */
    div[data-testid="stAlert"] {
        border-radius: 0.75rem;
        border: none;
    }

    /* Info/success/warning box refinements */
    .stAlert > div {
        border-radius: 0.75rem !important;
    }

    /* Divider */
    hr {
        border-color: rgba(148, 163, 184, 0.1) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------

st.title("🌿 Agentic Sustainability Assistant")
st.caption(
    "An AI assistant that deeply understands your habits, constraints, and motivation "
    "to deliver realistic sustainability recommendations — not generic advice."
)

st.divider()

user_text, profile, context, submitted = _build_input_section()

st.divider()

if submitted:
    status_container = st.empty()
    result = _run_pipeline(
        profile, 
        context, 
        raw_input=user_text, 
        status_callback=status_container.info
    )
    status_container.empty()

    # AI understanding (shown first when NLU was used)
    _render_ai_understanding(result)

    # Summary cards
    _render_summary_cards(result)

    st.divider()

    # Why this fits you
    _render_why_this_fits(result)

    # Supporting details
    _render_supporting_details(result)

    # Weather fallback notice
    weather = result.get("external_context", {}).get("weather", {})
    if weather.get("source") == "mock":
        st.info("☁️ Live weather was unavailable — the assistant used a local fallback weather estimate.")
else:
    st.markdown(
        """
        <div style="text-align: center; padding: 3rem 1rem; color: #64748b;">
            <p style="font-size: 2.5rem; margin-bottom: 0.5rem;">🌱</p>
            <p style="font-size: 1.1rem; font-weight: 500;">
                Describe your situation above and click <strong>Get recommendation</strong>
            </p>
            <p style="font-size: 0.9rem;">
                The AI will analyze your habits, detect constraints, and build a personalized suggestion.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
