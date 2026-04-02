"""User-friendly Streamlit interface for the sustainability assistant."""

from __future__ import annotations

import os
import sys
from typing import Any, Dict
from uuid import uuid4

import streamlit as st

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from orchestrator.orchestrator import run_pipeline


def _run_pipeline(
    profile: Dict[str, Any],
    context: str,
) -> Dict[str, Any]:
    """Run the main assistant flow."""

    if "assistant_user_id" not in st.session_state:
        st.session_state["assistant_user_id"] = f"streamlit-user-{uuid4().hex[:12]}"
    return run_pipeline(
        profile,
        context,
        mode="multi_agent",
        log_decision=True,
        user_id=st.session_state["assistant_user_id"],
    )


def _build_form() -> tuple[Dict[str, Any], str, bool]:
    with st.form("assistant_form"):
        st.subheader("Structured Details")
        st.caption("The assistant currently uses the structured form as the single source of truth for personalization and grounding.")
        col1, col2 = st.columns(2)
        with col1:
            location = st.text_input("Location", value="Tunis")
            transport = st.selectbox("Transport", ["car", "public_transport", "bike", "walking"])
            streaming = st.selectbox("Streaming", ["sd", "hd", "4k"], index=1)
            budget_sensitivity = st.selectbox("Budget sensitivity", ["low", "medium", "high"], index=1)
        with col2:
            commute_distance_km = st.slider("Commute distance (km)", 0, 50, 8)
            energy_use = st.selectbox("Energy use", ["low", "medium", "high"], index=1)
            mobility_aid = st.checkbox("Mobility aid / constraint")
            comfort_preference = st.selectbox("Comfort preference", ["low", "medium", "high"], index=1)

        context = st.selectbox("What do you want help with?", ["mobility", "digital", "energy"])
        submitted = st.form_submit_button("Get recommendation")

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
    return profile, context, submitted


def _render_summary_cards(result: Dict[str, Any]) -> None:
    recommendation = result["recommendation_final"]
    ethics = result["ethical_assessment"]
    co2 = recommendation.get("co2_estimate", {})
    cost = recommendation.get("cost_estimate", {})

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Sustainability", f"{recommendation.get('sustainability_score', 0.0):.2f}")
    col2.metric("Confidence", f"{recommendation.get('confidence_score', 0.0):.2f}")
    col3.metric("CO2 / week", f"{co2.get('estimated_co2_savings_kg_per_week', 0.0):.2f} kg")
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


def _render_context_snapshot(result: Dict[str, Any]) -> None:
    external = result.get("external_context", {})
    weather = external.get("weather", {})
    transport = external.get("transport", {})
    recommendation = result.get("recommendation_final", {})

    st.subheader("Why This Fits You")
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("**Recommendation**")
        st.success(recommendation.get("recommendation", "No recommendation generated."))
        st.markdown("**Explanation**")
        st.write(_best_explanation(result))
        st.markdown("**Why it helps**")
        st.write(recommendation.get("environmental_benefit", ""))
    with right:
        st.markdown("**Context used**")
        if weather:
            st.write(f"Weather: {weather.get('condition', 'unknown').title()} at {weather.get('temperature_c', 'N/A')} C")
        if transport:
            st.write(
                "Transport options: "
                + ", ".join(transport.get("alternatives", []))
            )
        st.write(f"Location: {external.get('location', 'unknown')}")
        st.write(f"Focus area: {external.get('context', result.get('context', 'general'))}")

    understanding_summary = result.get("parsed_input", {}).get("understanding_summary", "")
    if understanding_summary:
        st.info("Profile used: " + understanding_summary)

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
    recommendation = result.get("recommendation_final", {})
    cost = recommendation.get("cost_estimate", {})
    co2 = recommendation.get("co2_estimate", {})
    weather = result.get("external_context", {}).get("weather", {})

    with st.expander("More details"):
        st.markdown("**Tradeoff summary**")
        st.write(cost.get("summary", "No tradeoff summary available."))

        st.markdown("**CO2 estimate assumptions**")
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
        st.write(
            f"Weather source: {weather.get('source', 'unknown')}"
        )

        st.markdown("**Technical trace**")
        st.code(result.get("explainability", {}).get("technical_trace", ""), language="text")


st.set_page_config(page_title="Agentic Sustainability Assistant", layout="wide")
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #f6f1e8 0%, #fbfaf6 100%);
    }
    div[data-testid="stMetric"] {
        background: rgba(255,255,255,0.72);
        border: 1px solid #e3d7c4;
        padding: 0.6rem;
        border-radius: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Agentic Sustainability Assistant")
st.caption("Personalized sustainability recommendations that adapt to your habits, context, and practical constraints.")

profile, context, submitted = _build_form()

if submitted:
    with st.spinner("Generating your recommendation..."):
        result = _run_pipeline(profile, context)

    _render_summary_cards(result)
    _render_context_snapshot(result)
    _render_supporting_details(result)

    weather = result.get("external_context", {}).get("weather", {})
    if weather.get("source") == "mock":
        st.info("Live weather was unavailable, so the assistant used a local fallback weather estimate for reliability.")
else:
    st.info("Fill in the form and click `Get recommendation` to receive a personalized suggestion.")
