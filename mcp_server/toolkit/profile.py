"""Profile parsing, normalization, and scoring helpers."""

from __future__ import annotations

from typing import Any, Dict

from .shared import ensure_list


TRANSPORTS = {"car", "public_transport", "bike", "walking"}
STREAMING_LEVELS = {"sd", "hd", "4k"}
LEVELS = {"low", "medium", "high"}


def _pick_level(value: Any, *, default: str, invalid_fallback: str | None = None) -> str:
    lowered = str(value or "").strip().lower()
    if lowered in LEVELS:
        return lowered
    synonyms = {
        "tight": "high",
        "confort": "high",
        "gradual": "low",
        "friendly": "gentle",
    }
    mapped = synonyms.get(lowered)
    if mapped in LEVELS:
        return mapped
    return invalid_fallback or default


def normalize_user_profile(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a user profile into the internal schema."""

    profile = dict(profile or {})
    transport = str(profile.get("transport", "car")).strip().lower()
    if transport not in TRANSPORTS:
        transport = "car"

    streaming = str(profile.get("streaming", "hd")).strip().lower()
    if streaming not in STREAMING_LEVELS:
        streaming = "hd"

    normalized = {
        "transport": transport,
        "location": str(profile.get("location", "Tunis")).strip() or "Tunis",
        "commute_distance_km": max(0, int(profile.get("commute_distance_km", 0) or 0)),
        "streaming": streaming,
        "energy_use": _pick_level(profile.get("energy_use"), default="medium", invalid_fallback="medium"),
        "mobility_aid": bool(profile.get("mobility_aid", False)),
        "budget_sensitivity": _pick_level(profile.get("budget_sensitivity"), default="medium", invalid_fallback="high"),
        "comfort_preference": _pick_level(profile.get("comfort_preference"), default="medium", invalid_fallback="high"),
        "openness_to_change": _pick_level(profile.get("openness_to_change"), default="medium", invalid_fallback="low"),
        "preferred_notification_style": "gentle"
        if str(profile.get("preferred_notification_style", "gentle")).strip().lower() not in {"gentle", "direct"}
        else str(profile.get("preferred_notification_style", "gentle")).strip().lower(),
        "soft_constraints": ensure_list(profile.get("soft_constraints", [])),
        "hard_constraints": ensure_list(profile.get("hard_constraints", [])),
        "preference_notes": ensure_list(profile.get("preference_notes", [])),
        "lifestyle_notes": ensure_list(profile.get("lifestyle_notes", [])),
        "goals": ensure_list(profile.get("goals", [])),
        "past_failures": ensure_list(profile.get("past_failures", [])),
        "contradictions": ensure_list(profile.get("contradictions", [])),
    }
    if "transit_availability_override" in profile:
        normalized["transit_availability_override"] = bool(profile.get("transit_availability_override"))
    if "bike_availability_override" in profile:
        normalized["bike_availability_override"] = bool(profile.get("bike_availability_override"))
    return normalized


def build_structured_parsed_input(structured_profile: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Build a parsed-input object from structured form data only."""

    normalized = normalize_user_profile(structured_profile or {})
    return {
        "normalized_profile": normalized,
        "parsing_mode": "structured_only",
        "confidence": 1.0,
        "ambiguities": [],
        "used_free_text_signals": [],
        "understanding_summary": "The assistant relied on the structured inputs provided in the form.",
        "goals": [],
        "constraints": [],
        "preferences": [],
        "behaviors": [],
        "past_failures": [],
        "contradictions": [],
        "risk_flags": [],
        "motivation_level": "medium",
    }


def compute_sustainability_score(activity: str) -> float:
    mapping = {
        "bike": 0.95,
        "walking": 0.98,
        "public_transport": 0.78,
        "public_transport_trial": 0.78,
        "carpool": 0.7,
        "eco_driving": 0.5,
        "peak_trip_avoidance": 0.62,
        "trip_consolidation": 0.68,
        "trip_batching": 0.68,
        "bike_walk_trial": 0.9,
        "switch_to_hd_streaming": 0.55,
        "reduce_streaming_resolution": 0.55,
        "shift_digital_load": 0.6,
        "disable_autoplay": 0.48,
        "reduce_energy_consumption": 0.72,
        "use_renewable_energy": 0.82,
        "shift_flexible_load": 0.72,
        "tune_hvac": 0.72,
        "cut_standby": 0.58,
        "generic_small_reduction": 0.55,
        "generic_timing_or_batching": 0.6,
        "generic_replacement_experiment": 0.65,
    }
    return float(mapping.get(str(activity or "").strip(), 0.5))


def compute_footprint(profile: Dict[str, Any]) -> Dict[str, float]:
    profile = normalize_user_profile(profile)
    commute = float(profile.get("commute_distance_km", 0) or 0)
    transport = profile.get("transport", "car")
    transport_factor = {
        "car": 0.19,
        "public_transport": 0.08,
        "bike": 0.0,
        "walking": 0.0,
    }.get(transport, 0.1)
    streaming_factor = {"sd": 0.5, "hd": 1.0, "4k": 1.8}.get(profile.get("streaming", "hd"), 1.0)
    energy_factor = {"low": 2.0, "medium": 3.5, "high": 5.0}.get(profile.get("energy_use", "medium"), 3.5)
    return {
        "transport_kg_co2_per_week": round(commute * 5 * transport_factor, 2),
        "digital_kg_co2_per_week": round(streaming_factor, 2),
        "home_energy_kg_co2_per_week": round(energy_factor, 2),
        "total_kg_co2_per_week": round(commute * 5 * transport_factor + streaming_factor + energy_factor, 2),
    }
