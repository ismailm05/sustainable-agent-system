import os
import re
import sys
from typing import Any, Dict, List, Sequence, Tuple

import streamlit as st

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from orchestrator.orchestrator import run_pipeline


CONTEXT_KEYWORDS = {
    "digital": ("digital", "streaming", "4k", "hd", "data", "device"),
    "mobility": ("mobility", "transport", "weather", "bike", "walking", "commute", "carpool"),
    "energy": ("energy", "electricity", "appliance", "renewable", "household", "heating", "cooling"),
}


def _clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _normalize_list(values: Sequence[str]) -> List[str]:
    seen: set[str] = set()
    result: List[str] = []
    for value in values:
        cleaned = _clean_text(value)
        if not cleaned:
            continue
        normalized = cleaned.lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        result.append(cleaned)
    return result


def format_external_data_for_display(
    context: str,
    external_data: Dict[str, Any],
    profile: Dict[str, Any],
) -> List[Tuple[str, str]]:
    items: List[Tuple[str, str]] = []
    location = external_data.get("location") or profile.get("location")

    if context == "mobility":
        if location:
            items.append(("Location", str(location)))
        if profile.get("commute_distance_km") is not None:
            items.append(("Commute distance", f"{profile['commute_distance_km']} km"))

        weather = external_data.get("weather", {})
        if weather.get("condition"):
            items.append(("Weather", str(weather["condition"]).title()))
        if weather.get("temperature_c") is not None:
            items.append(("Temperature", f"{weather['temperature_c']}°C"))

        transport = external_data.get("transport", {})
        if transport:
            items.append(
                (
                    "Public transport",
                    "Available" if transport.get("public_transport_available") else "Limited",
                )
            )
            items.append(("Bike friendly", "Yes" if transport.get("bike_friendly") else "No"))
            alternatives = transport.get("alternatives", [])
            if alternatives:
                items.append(("Alternatives", ", ".join(alternatives)))

    elif context == "digital":
        if location and str(location).strip():
            items.append(("Location", str(location)))
        items.append(("Streaming quality", str(profile.get("streaming", "unknown")).upper()))
        items.append(
            (
                "Digital focus",
                "Data usage, streaming quality, and device-related energy demand",
            )
        )

    elif context == "energy":
        items.append(("Energy usage", str(profile.get("energy_use", "unknown")).title()))
        items.append(("Home focus", "Appliances, electricity use, heating/cooling"))
        if location and str(location).strip():
            items.append(("Location", str(location)))

    return items


def format_knowledge_for_display(context: str, knowledge_used: Any) -> List[str]:
    if isinstance(knowledge_used, str):
        raw_items = [knowledge_used]
    else:
        raw_items = [str(item).strip() for item in knowledge_used or []]

    compact_points: List[str] = []
    for raw_item in raw_items:
        if not raw_item:
            continue
        blocks: List[str] = []
        current_block: List[str] = []
        for raw_line in raw_item.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("- "):
                if current_block:
                    blocks.append(" ".join(current_block))
                current_block = [line[2:].strip()]
            else:
                current_block.append(line)
        if current_block:
            blocks.append(" ".join(current_block))

        for block in blocks:
            point = block
            if ":" in point:
                _, detail = point.split(":", 1)
                point = detail.strip() or point
            point = _clean_text(point)
            sentences = re.split(r"(?<=[.!?])\s+", point)
            compact_points.append(sentences[0].strip() if sentences else point)

    compact_points = _normalize_list(compact_points)
    keywords = CONTEXT_KEYWORDS.get(context, ())

    relevant = [
        point
        for point in compact_points
        if any(keyword in point.lower() for keyword in keywords) or "accessibility" in point.lower()
    ]
    selected = relevant or compact_points
    return selected[:3]


def _render_fact_grid(items: List[Tuple[str, str]], columns_count: int = 2) -> None:
    if not items:
        st.info("No additional context was needed for this recommendation.")
        return

    columns = st.columns(columns_count)
    for index, (label, value) in enumerate(items):
        with columns[index % columns_count]:
            st.markdown(f"**{label}**")
            st.write(value)


st.set_page_config(page_title="Intelligent Recommendation System", layout="centered")
st.markdown(
    """
    <style>
    .app-badge {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        border-radius: 999px;
        background: #eef4ff;
        color: #21407a;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="app-badge">AI Sustainability Assistant</div>', unsafe_allow_html=True)
st.title("Intelligent Recommendation System")
st.caption(
    "Enter your profile and choose a focus area to receive a tailored, context-aware sustainability recommendation."
)

contexts = ["mobility", "energy", "digital"]

with st.container(border=True):
    with st.form("recommendation_form"):
        st.subheader("Mobility")
        mobility_col1, mobility_col2 = st.columns(2)
        with mobility_col1:
            transport = st.selectbox(
                "Transport mode",
                ["car", "public_transport", "bike", "walking"],
            )
            location = st.text_input("Location", value="Tunis")
        with mobility_col2:
            commute_distance_km = st.slider(
                "Commute distance (km)",
                min_value=0,
                max_value=30,
                value=8,
            )
            mobility_aid = st.checkbox("I have mobility constraints")

        st.subheader("Digital")
        streaming = st.selectbox("Streaming quality", ["sd", "hd", "4k"], index=1)

        st.subheader("Energy")
        energy_use = st.selectbox("Energy usage", ["low", "medium", "high"], index=1)

        st.subheader("Recommendation Context")
        context = st.selectbox("Focus area", contexts)

        submitted = st.form_submit_button("Generate recommendation")

if submitted:
    profile = {
        "transport": transport,
        "location": location.strip() or "Tunis",
        "commute_distance_km": commute_distance_km,
        "streaming": streaming,
        "energy_use": energy_use,
        "mobility_aid": mobility_aid,
    }

    result = run_pipeline(profile, context)
    rec = result["recommendation"]
    footprint = result["footprint"]
    knowledge_points = format_knowledge_for_display(context, rec.get("knowledge_used", result["knowledge"]))
    display_context = format_external_data_for_display(context, result["external_data"], result["profile"])

    with st.container(border=True):
        st.subheader("AI Recommendation")
        st.success(rec["recommendation"])

        main_col1, main_col2 = st.columns([1.8, 1.2])
        with main_col1:
            st.markdown("**Why the AI chose this**")
            st.write(rec["reasoning"])
            st.markdown("**Quick explanation**")
            st.write(result["explanation"])
        with main_col2:
            st.markdown("**Expected environmental benefit**")
            st.info(rec["environmental_benefit"])
            st.markdown("**Motivation**")
            st.write(result["motivation"])

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("Sustainability", f"{rec['sustainability_score']:.2f}")
    metric_col2.metric("Confidence", f"{rec['confidence_score']:.2f}")
    metric_col3.metric(
        "Context alignment",
        f"{rec.get('context_alignment_score', 0.0):.2f}",
    )

    with st.container(border=True):
        st.subheader("Footprint Snapshot")
        footprint_col1, footprint_col2, footprint_col3, footprint_col4 = st.columns(4)
        footprint_col1.metric("Transport", f"{footprint['transport']:.1f}")
        footprint_col2.metric("Energy", f"{footprint['energy']:.1f}")
        footprint_col3.metric("Digital", f"{footprint['digital']:.1f}")
        footprint_col4.metric("Total", f"{footprint['total']:.1f}")

    with st.container(border=True):
        st.subheader("Supporting Knowledge")
        for point in knowledge_points:
            st.markdown(f"- {point}")

    with st.container(border=True):
        st.subheader("Relevant Context")
        _render_fact_grid(display_context)

    with st.expander("Advanced details"):
        ethics = result["ethics"]
        if ethics["status"] == "warning":
            st.warning(ethics["reason"])
        else:
            st.info("Ethical check passed.")

        st.markdown("**External data used**")
        st.json(result["external_data"])

        st.markdown("**Raw result**")
        st.json(result)
else:
    st.info("Complete the form and click Generate recommendation to receive a tailored recommendation.")
