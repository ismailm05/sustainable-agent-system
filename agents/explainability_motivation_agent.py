"""Explainability and motivation agent."""

from __future__ import annotations

import re
from typing import Any, Dict, List


KNOWLEDGE_KEYWORDS = {
    "digital": ("digital", "streaming", "4k", "hd", "data", "device"),
    "mobility": ("mobility", "transport", "weather", "bike", "walking", "commute", "carpool"),
    "energy": ("energy", "electricity", "appliance", "renewable", "household", "heating", "cooling"),
}


def _split_sentences(text: str) -> List[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", cleaned) if part.strip()]


def _extract_knowledge_points(knowledge: str) -> List[str]:
    blocks: List[str] = []
    current_block: List[str] = []

    for raw_line in knowledge.splitlines():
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

    points: List[str] = []
    for block in blocks:
        if ":" in block:
            _, detail = block.split(":", 1)
            candidate = detail.strip() or block
        else:
            candidate = block
        sentences = _split_sentences(candidate)
        points.append(sentences[0] if sentences else candidate)
    return points


def _select_knowledge_points(context: str, knowledge: str, limit: int = 1) -> List[str]:
    keywords = KNOWLEDGE_KEYWORDS.get(context, ())
    selected: List[str] = []
    seen: set[str] = set()

    for point in _extract_knowledge_points(knowledge):
        normalized = point.lower()
        if normalized in seen:
            continue
        if any(keyword in normalized for keyword in keywords) or "accessibility" in normalized:
            selected.append(point)
            seen.add(normalized)
        if len(selected) >= limit:
            return selected

    for point in _extract_knowledge_points(knowledge):
        normalized = point.lower()
        if normalized in seen:
            continue
        selected.append(point)
        if len(selected) >= limit:
            break
    return selected


def _build_context_note(
    context: str,
    recommendation: Dict[str, Any],
    footprint: Dict[str, float],
) -> str:
    external_data = recommendation.get("external_data", {})

    if context == "mobility":
        weather = external_data.get("weather", {}).get("condition")
        alternatives = external_data.get("transport", {}).get("alternatives", [])
        notes: List[str] = []
        if weather and weather != "unknown":
            notes.append(f"Current weather is {weather}.")
        if alternatives:
            notes.append(f"Local options include {', '.join(alternatives[:3])}.")
        return " ".join(notes[:2])

    if context == "digital":
        return (
            f"Your digital footprint is estimated at {footprint['digital']:.1f}, "
            "so the recommendation stays focused on streaming, data demand, and device-related impact."
        )

    return (
        f"Your energy footprint is estimated at {footprint['energy']:.1f}, "
        "so the recommendation stays focused on household electricity use and appliances."
    )


def explainability_motivation_agent(
    recommendation: Dict[str, Any],
    footprint: Dict[str, float],
    knowledge: str,
    ethics: Dict[str, Any],
) -> Dict[str, str]:
    """Construct a concise, context-aware explanation and motivational message."""

    context = recommendation.get("external_data", {}).get("context", "general")
    explanation_sentences: List[str] = []

    explanation_sentences.extend(_split_sentences(recommendation.get("reasoning", ""))[:2])
    benefit = recommendation.get("environmental_benefit", "").strip()
    if benefit:
        explanation_sentences.append(benefit)

    context_note = _build_context_note(context, recommendation, footprint)
    if context_note:
        explanation_sentences.extend(_split_sentences(context_note)[:2])

    knowledge_points = _select_knowledge_points(context, knowledge, limit=1)
    if knowledge_points:
        explanation_sentences.append(f"Supporting knowledge: {knowledge_points[0]}")

    if ethics.get("status") == "warning":
        explanation_sentences.append(
            f"Ethical note: {ethics.get('reason', 'An ethical issue was detected.')}"
        )

    explanation = " ".join(explanation_sentences[:5])
    motivation = (
        f"This {context} recommendation is designed to be practical and low-friction. "
        f"Even a small change can improve on your current total footprint of {footprint['total']:.1f}."
    )
    return {"explanation": explanation, "motivation": motivation}
