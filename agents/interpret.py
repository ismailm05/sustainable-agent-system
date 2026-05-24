"""Deep natural language understanding for user free-text input.

Extracts structured behavioral and contextual signals from free text
without overwriting the authoritative structured profile fields.
"""

from __future__ import annotations

import json
from typing import Any, Dict

from mcp_server.tools import (
    OLLAMA_AGENT_MODEL,
    _call_ollama_object_with_repair,
)


_EMPTY_INTERPRETATION: Dict[str, Any] = {
    "goals": [],
    "constraints": [],
    "preferences": [],
    "behaviors": [],
    "past_failures": [],
    "motivation_level": "medium",
    "contradictions": [],
    "risk_flags": [],
    "understanding_summary": "",
}


def _interpretation_prompt(raw_input: str, profile: Dict[str, Any]) -> str:
    """Build the LLM prompt for deep text interpretation."""

    return f"""
You are a behavioral analysis module for a sustainability assistant.
Your job is to deeply understand what the user is really saying — their goals,
constraints, preferences, past behavior, contradictions, and motivation level.

IMPORTANT RULES:
- Do NOT hallucinate facts that are not in the input.
- Do NOT override or repeat the structured profile fields.
- Focus on behavioral, emotional, and contextual signals from the free text.
- Detect contradictions (e.g. "I want to be eco-friendly but I love my car").
- Detect unrealistic expectations (e.g. "I want zero carbon with no changes").
- Detect resistance to change (e.g. "I don't want to change my habits").
- Detect past failures (e.g. "I tried biking but stopped after a week").
- Detect emotional signals (e.g. guilt, frustration, enthusiasm, apathy).
- Infer effort tolerance: low (wants easy changes only), medium (willing to adapt somewhat), high (ready for significant lifestyle changes).
- Detect risk flags (health issues, financial stress, accessibility needs).

Structured profile (authoritative — do NOT contradict these):
{json.dumps(profile, indent=2, default=str)}

User's free text input:
\"\"\"{raw_input}\"\"\"

Return JSON only. No markdown. No prose outside the JSON object.

Required JSON shape:
{{
  "goals": ["what the user wants to achieve"],
  "constraints": ["hard limitations the user mentioned"],
  "preferences": ["soft preferences the user expressed"],
  "behaviors": ["current habits or behaviors mentioned"],
  "past_failures": ["things the user tried and abandoned"],
  "motivation_level": "low | medium | high",
  "contradictions": ["any contradictions detected between stated goals and behaviors"],
  "risk_flags": ["health, financial, accessibility, or safety concerns"],
  "understanding_summary": "A 2-3 sentence human-readable summary of what the AI understood about this user"
}}

Every field must be present. Use empty arrays when nothing applies.
motivation_level must be exactly one of: low, medium, high.
understanding_summary must be a concise but insightful paragraph — not just a restatement of the input.
""".strip()


def _validate_interpretation(result: Dict[str, Any]) -> bool:
    """Validate the shape of the interpretation output."""

    if not isinstance(result, dict):
        return False
    for key in ("goals", "constraints", "preferences", "behaviors", "past_failures", "contradictions", "risk_flags"):
        if not isinstance(result.get(key, None), list):
            return False
    if result.get("motivation_level") not in {"low", "medium", "high"}:
        return False
    if not isinstance(result.get("understanding_summary", ""), str):
        return False
    return True


def interpret_user_input(raw_input: str, profile: Dict[str, Any]) -> Dict[str, Any]:
    """Use the LLM to extract structured meaning from user free text.

    Returns the rich NLU output. Falls back to a safe empty structure
    if the LLM is unavailable or produces unusable output.

    Does NOT overwrite structured profile fields — this is an enrichment layer.
    """

    raw_input = (raw_input or "").strip()
    if not raw_input:
        return dict(_EMPTY_INTERPRETATION)

    prompt = _interpretation_prompt(raw_input, profile)

    schema = """
- goals: array of strings
- constraints: array of strings
- preferences: array of strings
- behaviors: array of strings
- past_failures: array of strings
- motivation_level: one of low, medium, high
- contradictions: array of strings
- risk_flags: array of strings
- understanding_summary: string
""".strip()

    try:
        result = _call_ollama_object_with_repair(
            prompt,
            validator=_validate_interpretation,
            schema_instructions=schema,
            model=OLLAMA_AGENT_MODEL,
        )
        # Normalize all list fields to string lists
        for key in ("goals", "constraints", "preferences", "behaviors", "past_failures", "contradictions", "risk_flags"):
            result[key] = [_clean_signal(item) for item in result.get(key, []) if _clean_signal(item)]
        result["motivation_level"] = str(result.get("motivation_level", "medium")).strip().lower()
        if result["motivation_level"] not in {"low", "medium", "high"}:
            result["motivation_level"] = "medium"
        result["understanding_summary"] = str(result.get("understanding_summary", "")).strip()
        return result
    except Exception:
        return dict(_EMPTY_INTERPRETATION)


def _clean_signal(value: Any) -> str:
    cleaned = str(value).strip()
    lowered = cleaned.lower()
    empty_markers = {
        "none",
        "n/a",
        "not specified",
        "not mentioned",
        "no past failures mentioned",
        "current habits and behaviors are not specified",
    }
    return "" if lowered in empty_markers else cleaned
