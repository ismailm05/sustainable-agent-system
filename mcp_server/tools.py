"""Implementation tools used behind the MCP facade."""

from __future__ import annotations

import datetime
import difflib
import json
import logging
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List
from urllib import error, parse, request

from rag.retriever import SustainabilityRetriever


OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_RECOMMENDATION_MODEL = os.getenv("OLLAMA_RECOMMENDATION_MODEL", os.getenv("OLLAMA_MODEL", "mistral"))
OLLAMA_AGENT_MODEL = os.getenv("OLLAMA_AGENT_MODEL", os.getenv("OLLAMA_CONTROL_MODEL", OLLAMA_RECOMMENDATION_MODEL))
REQUIRED_LLM_KEYS = {
    "recommendation",
    "reasoning",
    "environmental_benefit",
    "confidence_score",
    "activity",
}
LOCATION_COORDINATE_FALLBACKS = {
    "tunis": {"lat": 36.8065, "lon": 10.1815, "country": "Tunisia"},
    "sfax": {"lat": 34.7406, "lon": 10.7603, "country": "Tunisia"},
    "sousse": {"lat": 35.8256, "lon": 10.6411, "country": "Tunisia"},
    "marsa": {"lat": 36.8782, "lon": 10.3247, "country": "Tunisia"},
}
NUANCE_KEYWORDS = {
    "goals": {
        "save_money": (
            "save money",
            "lower bills",
            "budget",
            "afford",
            "cheaper",
            "less expensive",
            "budget friendly",
            "budget is tight",
            "money is tight",
            "moins cher",
            "economiser",
            "econo",
            "budget limite",
        ),
        "comfort": (
            "comfort",
            "comfortable",
            "convenient",
            "easy",
            "practical",
            "comfy",
            "confort",
            "facile",
            "pratique",
        ),
        "small_changes": (
            "small changes",
            "small steps",
            "not unrealistic",
            "not big changes",
            "realistic changes",
            "not radical",
            "nothing extreme",
            "gradual change",
            "petits changements",
            "pas radical",
            "pas de grands changements",
        ),
        "green_goal": (
            "greener",
            "more sustainable",
            "reduce emissions",
            "eco",
            "environment",
            "ecolo",
            "ecologique",
            "plus durable",
            "moins polluant",
            "green habits",
        ),
    },
    "constraints": {
        "time_pressure": ("busy", "no time", "tight schedule", "in a hurry", "pressed for time", "schedule charge"),
        "weather_sensitive": (
            "when it rains",
            "bad weather",
            "hot weather",
            "cold weather",
            "weather is bad",
            "rainy days",
            "quand il pleut",
        ),
        "accessibility": (
            "mobility aid",
            "wheelchair",
            "cannot walk far",
            "knee pain",
            "injury",
            "disability",
            "fauteuil roulant",
        ),
        "cost_pressure": (
            "expensive",
            "too costly",
            "can't afford",
            "money is tight",
            "tight budget",
            "too expensive",
            "cher",
            "pas abordable",
        ),
        "no_public_transport": (
            "no public transport",
            "no bus available",
            "no tram available",
            "public transport unavailable",
            "there is no public transport",
            "no transport available",
            "no transport",
            "no transportation",
            "transport unavailable",
            "cannot find transport",
            "cannot find transportation",
            "cannot find any transportation",
            "cannot find any type of transportation",
            "no transportation options",
            "no commute option",
            "no way to commute",
            "pas de transport public",
            "pas de transport",
            "pas de bus",
            "transport indisponible",
            "ma famech transport",
            "mafamech transport",
        ),
        "no_bike_option": (
            "cannot bike",
            "can't bike",
            "no bike lane",
            "biking is unsafe",
            "cycling is unsafe",
            "bike not available",
            "cannot find a bike",
            "no bike available",
            "velo impossible",
            "pas de velo",
            "cyclisme dangereux",
        ),
    },
    "lifestyle": {
        "habitual_driver": ("usually drive", "drive every day", "go by car", "drive most days", "use the car daily"),
        "heavy_streaming": ("stream a lot", "binge", "4k", "watch a lot", "netflix a lot", "youtube a lot"),
        "high_cooling_use": ("ac", "air conditioning", "cooling", "clim", "climatisation"),
        "long_commute": ("long commute", "far from work", "long distance", "far away", "commute is long"),
    },
}
NON_TASK_PATTERNS = (
    "be a dog",
    "be a cat",
    "superhero",
    "alien",
    "wizard",
)
NEGATION_TOKENS = ("no", "not", "none", "without", "unavailable", "isnt", "isn't", "cant", "can't")
AVAILABILITY_NEGATION_TOKENS = NEGATION_TOKENS + ("cannot", "unable", "lack", "lacking", "missing", "hard")
TRANSPORT_REFERENCE_TOKENS = (
    "transport",
    "transportation",
    "transit",
    "bus",
    "tram",
    "train",
    "metro",
    "commute",
    "mobility",
)
BIKE_REFERENCE_TOKENS = ("bike", "biking", "bicycle", "cycling", "cycle", "velo")
ACCESS_PROBLEM_TOKENS = (
    "find",
    "access",
    "available",
    "availability",
    "option",
    "options",
    "type",
    "types",
    "kind",
    "kinds",
    "way",
    "ways",
    "route",
    "routes",
)
TEXT_NORMALIZATION_REPLACEMENTS = {
    "w/o": "without",
    "w/": "with",
    "dont": "do not",
    "don't": "do not",
    "cant": "cannot",
    "can't": "cannot",
    "wanna": "want to",
    "gonna": "going to",
    "pls": "please",
    "plz": "please",
    "imo": "in my opinion",
    "bc": "because",
    "cuz": "because",
    "u ": "you ",
    " ur ": " your ",
}
PROFILE_HINT_KEYWORDS = {
    "transport": {
        "public_transport": (
            "use public transport",
            "take the bus",
            "take the tram",
            "take the metro",
            "take the train",
            "go by bus",
            "go by tram",
            "commute by bus",
            "commute by train",
            "use transport en commun",
        ),
        "bike": ("bike to work", "go by bike", "cycle to work", "commute by bike", "go by velo"),
        "walking": ("walk to work", "go on foot", "commute on foot", "go a pied"),
        "car": ("drive to work", "go by car", "use my car", "drive most days", "commute by car"),
    },
    "streaming": {
        "4k": ("4k", "ultra hd", "uhd"),
        "hd": ("hd", "1080p", "full hd"),
        "sd": ("sd", "480p", "low quality streaming"),
    },
    "energy_use": {
        "high": (
            "high energy",
            "energy bill is high",
            "ac runs all day",
            "air conditioning all day",
            "high electricity",
            "electricity bill is high",
        ),
        "low": (
            "low energy",
            "careful with electricity",
            "efficient home",
            "save electricity",
            "economise electricity",
        ),
    },
    "budget_sensitivity": {
        "high": (
            "budget matters",
            "save money",
            "tight budget",
            "cheap",
            "cannot afford",
            "budget limite",
            "moins cher",
            "pas cher",
        ),
    },
    "comfort_preference": {
        "high": ("comfort", "comfortable", "comfy", "convenient", "easy", "confort", "facile"),
    },
    "openness_to_change": {
        "low": (
            "small changes",
            "small steps",
            "not unrealistic",
            "not big changes",
            "not radical",
            "nothing extreme",
            "gradual",
            "petits changements",
            "pas radical",
        ),
        "high": ("ready to change", "open to change", "happy to change", "can change a lot"),
    },
    "mobility_aid": {
        True: ("mobility aid", "wheelchair", "cannot walk far", "knee pain", "fauteuil roulant"),
    },
}

CONTEXT_EXAMPLES = {
    "digital": "Focus on streaming, devices, and data usage.",
    "mobility": "Focus on transport, commute distance, route practicality, and weather.",
    "energy": "Focus on electricity, appliances, heating, cooling, and household energy use.",
}

KNOWLEDGE_CONTEXT_KEYWORDS = {
    "digital": ("digital", "streaming", "4k", "hd", "data", "device"),
    "mobility": ("mobility", "transport", "weather", "bike", "walking", "commute", "carpool"),
    "energy": ("energy", "electricity", "appliance", "renewable", "household", "cooling", "heating"),
}

IRRELEVANT_DOMAIN_KEYWORDS = {
    "digital": {
        "bike",
        "biking",
        "bus",
        "car",
        "carpool",
        "commute",
        "cycling",
        "drive",
        "driving",
        "metro",
        "rain",
        "route",
        "transport",
        "trip",
        "walking",
        "weather",
    },
    "mobility": {
        "4k",
        "appliance",
        "appliances",
        "bandwidth",
        "cooling",
        "data usage",
        "device",
        "devices",
        "electricity",
        "heating",
        "household power",
        "idle appliances",
        "renewable electricity",
        "stream",
        "streaming",
    },
    "energy": {
        "4k",
        "bandwidth",
        "bike",
        "biking",
        "bus",
        "car",
        "carpool",
        "commute",
        "data usage",
        "device",
        "devices",
        "driving",
        "route",
        "streaming",
        "transport",
        "trip",
        "walking",
        "weather",
    },
}

RESPONSE_TEXT_KEYS = (
    "recommendation",
    "reasoning",
    "environmental_benefit",
    "activity",
)
KNOWLEDGE_SHARED_MARKERS = ("accessibility", "fairness", "explainability")
SUSTAINABILITY_SCORES = {
    "public_transport": 0.9,
    "bike": 0.95,
    "carpool": 0.75,
    "trip_consolidation": 0.7,
    "reduce_streaming_quality": 0.6,
    "reduce_energy_consumption": 0.7,
    "switch_to_hd_streaming": 0.8,
    "use_renewable_energy": 0.9,
    "hybrid_commute": 0.8,
}
TRANSPORT_FOOTPRINT_MAP = {
    "car": 2.5,
    "public_transport": 0.8,
    "bike": 0.0,
    "walking": 0.0,
}
ENERGY_FOOTPRINT_MAP = {
    "high": 2.0,
    "medium": 1.0,
    "low": 0.5,
}
DIGITAL_FOOTPRINT_MAP = {
    "4k": 1.5,
    "hd": 0.8,
    "sd": 0.5,
}
ACTIVITY_ALIASES = {
    "public_transport": "public_transport",
    "public transport": "public_transport",
    "transport": "public_transport",
    "bus": "public_transport",
    "tram": "public_transport",
    "metro": "public_transport",
    "train": "public_transport",
    "transport public": "public_transport",
    "bike": "bike",
    "biking": "bike",
    "cycling": "bike",
    "cycle": "bike",
    "walking": "walking",
    "walk": "walking",
    "carpool": "carpool",
    "shared ride": "carpool",
    "trip_consolidation": "trip_consolidation",
    "trip consolidation": "trip_consolidation",
    "reduce_streaming_quality": "switch_to_hd_streaming",
    "switch_to_hd_streaming": "switch_to_hd_streaming",
    "streaming": "switch_to_hd_streaming",
    "hd_streaming": "switch_to_hd_streaming",
    "reduce_energy_consumption": "reduce_energy_consumption",
    "energy": "reduce_energy_consumption",
    "use_renewable_energy": "use_renewable_energy",
    "renewable": "use_renewable_energy",
}

_RETRIEVER: SustainabilityRetriever | None = None
LOGGER = logging.getLogger(__name__)


def normalize_user_profile(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Return a validated profile with defaults for optional fields."""

    transport = str(profile.get("transport", "car")).strip().lower() or "car"
    if transport not in TRANSPORT_FOOTPRINT_MAP:
        transport = "car"

    streaming = str(profile.get("streaming", "hd")).strip().lower() or "hd"
    if streaming not in DIGITAL_FOOTPRINT_MAP:
        streaming = "hd"

    energy_use = str(profile.get("energy_use", "medium")).strip().lower() or "medium"
    if energy_use not in ENERGY_FOOTPRINT_MAP:
        energy_use = "medium"

    try:
        commute_distance_km = int(profile.get("commute_distance_km", 0))
    except (TypeError, ValueError):
        commute_distance_km = 0

    budget_sensitivity = str(profile.get("budget_sensitivity", "medium")).strip().lower() or "medium"
    budget_sensitivity = {
        "tight": "high",
        "limited": "high",
        "sensitive": "high",
        "budget": "high",
    }.get(budget_sensitivity, budget_sensitivity)
    if budget_sensitivity not in {"low", "medium", "high"}:
        budget_sensitivity = "medium"

    comfort_preference = str(profile.get("comfort_preference", "medium")).strip().lower() or "medium"
    comfort_preference = {
        "comfy": "high",
        "comfortable": "high",
        "confort": "high",
    }.get(comfort_preference, comfort_preference)
    if comfort_preference not in {"low", "medium", "high"}:
        comfort_preference = "medium"

    openness_to_change = str(profile.get("openness_to_change", "medium")).strip().lower() or "medium"
    openness_to_change = {
        "gradual": "low",
        "small": "low",
        "radical": "high",
    }.get(openness_to_change, openness_to_change)
    if openness_to_change not in {"low", "medium", "high"}:
        openness_to_change = "medium"

    preferred_notification_style = str(
        profile.get("preferred_notification_style", "gentle")
    ).strip().lower() or "gentle"
    if preferred_notification_style not in {"gentle", "direct", "neutral"}:
        preferred_notification_style = "gentle"

    normalized = {
        "transport": transport,
        "location": str(profile.get("location", "Tunis")).strip() or "Tunis",
        "commute_distance_km": max(0, commute_distance_km),
        "streaming": streaming,
        "energy_use": energy_use,
        "mobility_aid": bool(profile.get("mobility_aid", False)),
        "budget_sensitivity": budget_sensitivity,
        "comfort_preference": comfort_preference,
        "openness_to_change": openness_to_change,
        "preferred_notification_style": preferred_notification_style,
    }
    for extra_key in (
        "goals",
        "hard_constraints",
        "soft_constraints",
        "lifestyle_notes",
        "preference_notes",
        "ignored_free_text",
        "free_text_summary",
        "transit_availability_override",
        "bike_availability_override",
    ):
        if extra_key in profile:
            normalized[extra_key] = profile.get(extra_key)
    return normalized


def build_structured_parsed_input(structured_profile: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Create the parsed-input payload from structured fields only."""

    normalized = normalize_user_profile(structured_profile or {})
    summary = (
        f"The assistant used structured inputs for location ({normalized.get('location', 'unknown')}), "
        f"transport ({normalized.get('transport', 'unknown')}), commute distance ({normalized.get('commute_distance_km', 0)} km), "
        f"streaming ({normalized.get('streaming', 'unknown')}), and energy use ({normalized.get('energy_use', 'unknown')})."
    )
    return {
        "normalized_profile": normalized,
        "extracted_fields": {},
        "missing_fields": [],
        "confidence": 1.0,
        "clarification_hints": [],
        "parsing_mode": "structured_only",
        "conflicts": [],
        "resolution_notes": [],
        "ignored_content": [],
        "used_free_text_signals": [],
        "ambiguities": [],
        "understanding_summary": summary,
    }


def compute_sustainability_score(activity: str) -> float:
    """Compute a simple sustainability score for a recommended activity."""

    return SUSTAINABILITY_SCORES.get(activity, 0.5)


def compute_footprint(profile: Dict[str, Any]) -> Dict[str, float]:
    """Estimate the carbon footprint for a user profile by category."""

    transport_score = TRANSPORT_FOOTPRINT_MAP.get(profile.get("transport", "car"), 1.0)
    energy_score = ENERGY_FOOTPRINT_MAP.get(profile.get("energy_use", "medium"), 1.0)
    digital_score = DIGITAL_FOOTPRINT_MAP.get(profile.get("streaming", "hd"), 0.8)
    total = transport_score + energy_score + digital_score
    return {
        "transport": transport_score,
        "energy": energy_score,
        "digital": digital_score,
        "total": total,
    }


def _get_retriever() -> SustainabilityRetriever:
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = SustainabilityRetriever()
    return _RETRIEVER


def _retrieve_knowledge_matches(query: str, top_k: int = 2) -> List[Dict[str, Any]]:
    """Retrieve the top-k relevant knowledge chunks for the query."""

    try:
        matches = _get_retriever().retrieve(query, top_k=top_k)
        return [
            {
                "id": item.document_id,
                "content": item.content,
                "distance": item.distance,
                "metadata": item.metadata or {},
            }
            for item in matches[:3]
        ]
    except Exception:
        fallback = _load_fallback_knowledge()
        return [
            {
                "id": f"fallback-{index}",
                "content": content,
                "distance": 0.0,
                "metadata": {"source": "knowledge_base.txt", "title": f"fallback-{index}", "domain": "general"},
            }
            for index, content in enumerate(fallback[:top_k], start=1)
        ]


def _load_fallback_knowledge() -> List[str]:
    kb_path = Path(__file__).resolve().parent.parent / "rag" / "knowledge_base.txt"
    raw_text = kb_path.read_text(encoding="utf-8")
    return [chunk.strip() for chunk in raw_text.split("\n\n") if chunk.strip()]


def _knowledge_contents(knowledge: List[Dict[str, Any]], limit: int = 3) -> List[str]:
    """Return knowledge contents while preserving order."""

    return [item["content"] for item in knowledge[:limit]]


def _format_knowledge_bullets(knowledge: List[Dict[str, Any]], limit: int = 3) -> str:
    """Render knowledge chunks as bullet lines."""

    return "\n".join(f"- {content}" for content in _knowledge_contents(knowledge, limit))


def _format_knowledge_highlights(knowledge: List[Dict[str, Any]], limit: int = 2) -> str:
    """Render knowledge chunks as a single inline highlight string."""

    return " ".join(_knowledge_contents(knowledge, limit))


def _response_text(response: Dict[str, Any], keys: tuple[str, ...] = RESPONSE_TEXT_KEYS) -> str:
    """Join selected response fields into a lowercase search string."""

    return " ".join(str(response.get(key, "")).lower() for key in keys)


def _is_shared_knowledge(content: str) -> bool:
    """Identify knowledge that is useful across contexts."""

    return any(marker in content for marker in KNOWLEDGE_SHARED_MARKERS)


def _clamp_unit_interval(value: Any) -> float:
    """Clamp a numeric value into the inclusive [0, 1] range."""

    return max(0.0, min(1.0, float(value)))


def get_weather(location: str) -> Dict[str, Any]:
    """Return weather conditions from OpenWeather when configured, otherwise a mock."""

    api_key = os.getenv("OPENWEATHER_API_KEY")
    if api_key:
        try:
            query = parse.quote(location)
            url = (
                "https://api.openweathermap.org/data/2.5/weather"
                f"?q={query}&appid={api_key}&units=metric"
            )
            with request.urlopen(url, timeout=10) as response:
                payload = json.loads(response.read().decode("utf-8"))
            weather_main = payload["weather"][0]["main"].lower()
            return {
                "location": location,
                "condition": weather_main,
                "temperature_c": payload["main"]["temp"],
                "source": "openweather",
                "fallback_used": False,
            }
        except Exception as exc:
            LOGGER.warning("Falling back to mock weather for '%s': %s", location, exc)

    geocoded = geocode_location(location)
    lat = geocoded.get("lat")
    lon = geocoded.get("lon")
    if lat is not None and lon is not None:
        try:
            url = (
                "https://api.open-meteo.com/v1/forecast"
                f"?latitude={lat}&longitude={lon}&current=temperature_2m,weather_code"
            )
            with request.urlopen(url, timeout=10) as response:
                payload = json.loads(response.read().decode("utf-8"))
            current = payload.get("current", {})
            code = int(current.get("weather_code", 0))
            condition = _map_weather_code(code)
            return {
                "location": location,
                "condition": condition,
                "temperature_c": current.get("temperature_2m"),
                "source": "open_meteo",
                "fallback_used": False,
                "lat": lat,
                "lon": lon,
            }
        except Exception as exc:
            LOGGER.warning("Falling back to mock weather for '%s': %s", location, exc)

    location_key = location.lower()
    if "rural" in location_key:
        condition = "windy"
        temperature = 19
    elif "sfax" in location_key:
        condition = "clear"
        temperature = 24
    elif "sousse" in location_key:
        condition = "cloudy"
        temperature = 21
    elif "marsa" in location_key:
        condition = "rain"
        temperature = 18
    else:
        condition = "clear"
        temperature = 22
    return {
        "location": location,
        "condition": condition,
        "temperature_c": temperature,
        "source": "mock",
        "fallback_used": True,
    }


def _map_weather_code(code: int) -> str:
    """Map Open-Meteo weather codes into compact condition labels."""

    if code in {0, 1}:
        return "clear"
    if code in {2, 3, 45, 48}:
        return "cloudy"
    if code in {51, 53, 55, 61, 63, 65, 80, 81, 82}:
        return "rain"
    if code in {71, 73, 75, 77, 85, 86}:
        return "snow"
    if code in {95, 96, 99}:
        return "storm"
    return "clear"


def geocode_location(location: str) -> Dict[str, Any]:
    """Resolve a city name into coordinates using Nominatim with a local fallback."""

    location_key = location.strip().lower()
    if location_key in LOCATION_COORDINATE_FALLBACKS:
        return {
            "query": location,
            "display_name": location.title(),
            **LOCATION_COORDINATE_FALLBACKS[location_key],
            "source": "local_fallback",
        }

    try:
        query = parse.quote(location)
        req = request.Request(
            f"https://nominatim.openstreetmap.org/search?q={query}&format=jsonv2&limit=1",
            headers={"User-Agent": "agentic-sustainability-assistant/1.0"},
            method="GET",
        )
        with request.urlopen(req, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if payload:
            item = payload[0]
            return {
                "query": location,
                "display_name": item.get("display_name", location),
                "lat": float(item["lat"]),
                "lon": float(item["lon"]),
                "country": item.get("address", {}).get("country", ""),
                "source": "nominatim",
            }
    except Exception as exc:
        LOGGER.warning("Falling back to local geocoding for '%s': %s", location, exc)

    return {
        "query": location,
        "display_name": location,
        "lat": None,
        "lon": None,
        "country": "",
        "source": "unresolved",
    }


def get_transport_options(location: str, profile: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Simulate transport availability for a location."""

    profile = profile or {}
    location_key = location.lower()
    if "rural" in location_key:
        transport = {
            "location": location,
            "public_transport_available": False,
            "bike_friendly": False,
            "alternatives": ["carpool", "trip_consolidation"],
            "bike_score": 0.2,
            "pt_score": 0.1,
            "source": "rule_based_simulation",
        }
    elif "suburban" in location_key:
        transport = {
            "location": location,
            "public_transport_available": True,
            "bike_friendly": False,
            "alternatives": ["public_transport", "carpool"],
            "bike_score": 0.35,
            "pt_score": 0.65,
            "source": "rule_based_simulation",
        }
    elif "tunis" in location_key or "sfax" in location_key or "sousse" in location_key:
        transport = {
            "location": location,
            "public_transport_available": True,
            "bike_friendly": True,
            "alternatives": ["public_transport", "bike", "walking"],
            "bike_score": 0.75,
            "pt_score": 0.85,
            "source": "rule_based_simulation",
        }
    else:
        transport = {
            "location": location,
            "public_transport_available": True,
            "bike_friendly": True,
            "alternatives": ["public_transport", "walking"],
            "bike_score": 0.6,
            "pt_score": 0.7,
            "source": "rule_based_simulation",
        }

    if profile.get("transit_availability_override") is False or "no_public_transport" in profile.get("hard_constraints", []) or "no_public_transport" in profile.get("soft_constraints", []):
        transport["public_transport_available"] = False
        transport["pt_score"] = 0.0
        transport["alternatives"] = [item for item in transport["alternatives"] if item != "public_transport"]
        if "carpool" not in transport["alternatives"]:
            transport["alternatives"].append("carpool")
        transport["source"] = f"{transport['source']}_with_user_override"

    if profile.get("bike_availability_override") is False or "no_bike_option" in profile.get("hard_constraints", []) or "no_bike_option" in profile.get("soft_constraints", []):
        transport["bike_friendly"] = False
        transport["bike_score"] = 0.0
        transport["alternatives"] = [item for item in transport["alternatives"] if item != "bike"]
        transport["source"] = f"{transport['source']}_with_user_override"

    return transport


def collect_external_context(profile: Dict[str, Any], context: str) -> Dict[str, Any]:
    """Aggregate external tool outputs relevant to the recommendation."""

    location = profile.get("location", "Tunis")
    external_data = {
        "location": location,
        "weather": get_weather(location),
        "transport": get_transport_options(location, profile=profile),
    }
    external_data["context"] = context
    return external_data


def filter_external_data_by_context(
    context: str,
    external_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Keep only the external inputs that are relevant to the selected context."""

    filtered = dict(external_data)
    filtered["context"] = context

    if context == "digital":
        filtered.pop("weather", None)
        filtered.pop("transport", None)
    elif context == "energy":
        filtered.pop("weather", None)
        filtered.pop("transport", None)

    return filtered


def _build_retrieval_query(
    profile: Dict[str, Any],
    context: str,
    external_data: Dict[str, Any],
) -> str:
    weather = external_data.get("weather", {}).get("condition", "not_applicable")
    transport = profile.get("transport", "unknown")
    location = external_data.get("location", profile.get("location", "unknown"))
    energy_use = profile.get("energy_use", "unknown")
    streaming = profile.get("streaming", "unknown")
    mobility_aid = profile.get("mobility_aid", False)
    goals = ", ".join(profile.get("goals", [])[:3]) if isinstance(profile.get("goals"), list) else ""
    soft_constraints = ", ".join(profile.get("soft_constraints", [])[:3]) if isinstance(profile.get("soft_constraints"), list) else ""
    lifestyle_notes = ", ".join(profile.get("lifestyle_notes", [])[:3]) if isinstance(profile.get("lifestyle_notes"), list) else ""
    query_parts = [
        f"User located in {location}.",
        f"The recommendation context is {context}.",
    ]

    if context == "mobility":
        query_parts.extend(
            [
                f"Transport mode is {transport}.",
                f"Weather is currently {weather}.",
                f"Mobility aid requirement is {mobility_aid}.",
            ]
        )
    elif context == "digital":
        query_parts.append(f"Streaming preference is {streaming}.")
    elif context == "energy":
        query_parts.append(f"Energy usage is {energy_use}.")
    else:
        query_parts.extend(
            [
                f"Energy usage is {energy_use}.",
                f"Streaming preference is {streaming}.",
                f"Transport mode is {transport}.",
            ]
        )

    if goals:
        query_parts.append(f"User goals include {goals}.")
    if soft_constraints:
        query_parts.append(f"Relevant soft constraints are {soft_constraints}.")
    if lifestyle_notes:
        query_parts.append(f"Lifestyle notes: {lifestyle_notes}.")

    return " ".join(query_parts)


def _build_prompt(
    profile: Dict[str, Any],
    context: str,
    knowledge: List[Dict[str, Any]],
    external_data: Dict[str, Any],
) -> str:
    knowledge_contents = _knowledge_contents(knowledge)
    knowledge_text = _format_knowledge_bullets(knowledge) or "- No retrieved knowledge available."
    prompt_payload = {
        "profile": profile,
        "context": context,
        "knowledge": knowledge_contents,
        "external_data": external_data,
        "goals": profile.get("goals", []),
        "hard_constraints": profile.get("hard_constraints", []),
        "soft_constraints": profile.get("soft_constraints", []),
        "lifestyle_notes": profile.get("lifestyle_notes", []),
    }
    return f"""
You are a sustainability expert designing realistic and explainable recommendations.

Input data:
{json.dumps(prompt_payload, indent=2)}

Retrieved knowledge:
{knowledge_text}

Instructions:
1. Focus strictly on: {context}
2. IMPORTANT: Only generate recommendations related to the selected context: {context}. Do NOT include advice from other domains (e.g., do not discuss mobility if context is digital).
3. Base your reasoning ONLY on relevant inputs for the selected context.
4. Use this context guidance: {CONTEXT_EXAMPLES.get(context, "Stay strictly within the selected context.")}
5. Adapt the recommendation to the user's constraints, accessibility needs, and practical options.
5b. Use relevant goals, lifestyle notes, and soft constraints from the structured profile when they help personalize the recommendation.
6. Prefer practical and immediately actionable recommendations.
7. Ensure the recommendation respects user constraints and is not coercive.
8. For mobility only: use weather and local transport conditions to avoid unrealistic suggestions. If it is raining, avoid recommending biking as the main option. If public transport is unavailable, suggest realistic alternatives.
8b. For mobility only: if the user already uses biking or walking and there is no safety or accessibility reason to change, do not recommend a less sustainable mode as the main improvement. Prefer reinforcing or slightly optimizing the existing low-emission habit.
9. Write a clear human-readable recommendation, reasoning, and environmental benefit.
10. Keep the answer concise and return strict JSON only.
11. Use exactly these keys:
   recommendation
   reasoning
   environmental_benefit
   confidence_score
   activity
   context_alignment_score

Confidence score must be a float between 0 and 1.
Context alignment score must be a float between 0 and 1 and reflect how strictly the answer stays within the selected context.
""".strip()


def filter_knowledge_by_context(
    context: str,
    knowledge: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Prefer knowledge chunks that are aligned with the selected context."""

    keywords = KNOWLEDGE_CONTEXT_KEYWORDS.get(context, ())
    if not keywords:
        return knowledge

    aligned: List[Dict[str, Any]] = []
    shared: List[Dict[str, Any]] = []
    for item in knowledge:
        content = item.get("content", "").lower()
        header = content.splitlines()[0] if content else ""
        if context in header or any(keyword in header for keyword in keywords):
            aligned.append(item)
        elif _is_shared_knowledge(content):
            shared.append(item)

    filtered = (aligned + shared)[:3]
    return filtered or knowledge[:3]


def _keyword_pattern(keyword: str) -> str:
    escaped = re.escape(keyword)
    escaped = escaped.replace(r"\ ", r"\s+")
    return rf"(?<!\w){escaped}(?!\w)"


def _normalize_text_for_matching(text: str) -> str:
    """Normalize noisy user text into a more LLM- and rule-friendly form."""

    normalized = unicodedata.normalize("NFKD", str(text))
    normalized = "".join(char for char in normalized if not unicodedata.combining(char))
    normalized = normalized.replace("’", "'").replace("`", "'")
    normalized = normalized.replace(chr(8217), "'")
    normalized = normalized.lower()
    for source, target in TEXT_NORMALIZATION_REPLACEMENTS.items():
        normalized = normalized.replace(source, target)
    normalized = re.sub(r"([a-z])\1{2,}", r"\1\1", normalized)
    normalized = re.sub(r"[_\-]+", " ", normalized)
    normalized = re.sub(r"[^a-z0-9\s'/]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _compact_text(text: str) -> str:
    """Remove separators so run-on noisy text can still be compared."""

    return re.sub(r"[^a-z0-9]", "", _normalize_text_for_matching(text))


def _token_similarity(left: str, right: str) -> float:
    """Return a fuzzy similarity score for two short tokens."""

    return difflib.SequenceMatcher(None, left, right).ratio()


def _approx_token_match(token: str, candidate: str, threshold: float | None = None) -> bool:
    """Allow mild typos and elongated spelling while staying conservative."""

    threshold = threshold if threshold is not None else (0.8 if max(len(token), len(candidate)) >= 5 else 0.88)
    if token == candidate:
        return True
    if len(token) >= 4 and len(candidate) >= 4 and (token.startswith(candidate) or candidate.startswith(token)):
        shorter, longer = sorted((token, candidate), key=len)
        if len(longer) - len(shorter) <= 2 and shorter:
            return True
    return _token_similarity(token, candidate) >= threshold


def _matches_phrase(text: str, phrase: str) -> bool:
    """Check whether text contains a phrase, including typo-tolerant matching."""

    normalized_text = _normalize_text_for_matching(text)
    normalized_phrase = _normalize_text_for_matching(phrase)
    if not normalized_text or not normalized_phrase:
        return False
    if normalized_phrase in normalized_text:
        return True

    compact_text = _compact_text(normalized_text)
    compact_phrase = _compact_text(normalized_phrase)
    if compact_phrase and (len(compact_phrase) >= 4 or " " in normalized_phrase) and compact_phrase in compact_text:
        return True

    text_tokens = normalized_text.split()
    phrase_tokens = normalized_phrase.split()
    if not text_tokens or not phrase_tokens:
        return False
    if len(phrase_tokens) == 1:
        return any(_approx_token_match(token, phrase_tokens[0]) for token in text_tokens)

    min_window = max(1, len(phrase_tokens) - 1)
    max_window = min(len(text_tokens), len(phrase_tokens) + 1)
    for window_size in range(min_window, max_window + 1):
        for start in range(len(text_tokens) - window_size + 1):
            window_tokens = text_tokens[start : start + window_size]
            joined_window = " ".join(window_tokens)
            if difflib.SequenceMatcher(None, joined_window, normalized_phrase).ratio() >= 0.86:
                return True
            if len(window_tokens) == len(phrase_tokens):
                aligned = [
                    _token_similarity(left, right)
                    for left, right in zip(window_tokens, phrase_tokens)
                ]
                if aligned and (sum(aligned) / len(aligned)) >= 0.82:
                    return True
    return False


def _matches_any_phrase(text: str, phrases: tuple[str, ...] | List[str]) -> bool:
    """Return True when any canonical phrase is found in noisy text."""

    return any(_matches_phrase(text, phrase) for phrase in phrases)


def _token_group_match(tokens: List[str], candidates: tuple[str, ...] | List[str]) -> bool:
    """Return whether any token approximately matches a candidate token."""

    for token in tokens:
        for candidate in candidates:
            if _approx_token_match(token, candidate):
                return True
    return False


def _segment_implies_no_public_transport(segment: str) -> bool:
    """Infer unavailable transport from conversational phrasing, not just exact keywords."""

    normalized = _normalize_text_for_matching(segment)
    tokens = normalized.split()
    if not tokens:
        return False

    explicit_phrases = (
        "cannot find transport",
        "cannot find transportation",
        "cannot find any transportation",
        "cannot find any type of transportation",
        "no transportation options",
        "no commute option",
        "no way to commute",
        "transport unavailable",
    )
    if _matches_any_phrase(normalized, explicit_phrases):
        return True

    has_negation = _token_group_match(tokens, AVAILABILITY_NEGATION_TOKENS)
    has_transport_reference = _token_group_match(tokens, TRANSPORT_REFERENCE_TOKENS)
    has_access_problem = _token_group_match(tokens, ACCESS_PROBLEM_TOKENS)
    return has_negation and has_transport_reference and has_access_problem


def _segment_implies_no_bike_option(segment: str) -> bool:
    """Infer unavailable or impractical biking from conversational phrasing."""

    normalized = _normalize_text_for_matching(segment)
    tokens = normalized.split()
    if not tokens:
        return False

    explicit_phrases = (
        "cannot find a bike",
        "no bike available",
        "bike unavailable",
        "cycling unavailable",
    )
    if _matches_any_phrase(normalized, explicit_phrases):
        return True

    has_negation = _token_group_match(tokens, AVAILABILITY_NEGATION_TOKENS)
    has_bike_reference = _token_group_match(tokens, BIKE_REFERENCE_TOKENS)
    has_access_problem = _token_group_match(tokens, ACCESS_PROBLEM_TOKENS)
    return has_negation and has_bike_reference and has_access_problem


def _extract_profile_hints(text: str) -> Dict[str, Any]:
    """Infer likely profile values from free text without forcing certainty."""

    hints: Dict[str, Any] = {}
    for field_name, value_map in PROFILE_HINT_KEYWORDS.items():
        for value, keywords in value_map.items():
            if _matches_any_phrase(text, list(keywords)):
                hints[field_name] = value
                break
    return hints


def _build_text_understanding_context(free_text: str) -> Dict[str, Any]:
    """Create a canonical text view plus semantic hints for robust parsing."""

    normalized_text = _normalize_text_for_matching(free_text)
    segments = _split_free_text_segments(free_text)
    conversational_constraints: List[str] = []
    for segment in segments or [normalized_text]:
        if _segment_implies_no_public_transport(segment):
            conversational_constraints.append("no_public_transport")
        if _segment_implies_no_bike_option(segment):
            conversational_constraints.append("no_bike_option")

    semantic_hints = {
        "goals": [
            label
            for label, keywords in NUANCE_KEYWORDS["goals"].items()
            if _matches_any_phrase(normalized_text, list(keywords))
        ],
        "constraints": [
            label
            for label, keywords in NUANCE_KEYWORDS["constraints"].items()
            if _matches_any_phrase(normalized_text, list(keywords))
        ],
        "lifestyle_notes": [
            label
            for label, keywords in NUANCE_KEYWORDS["lifestyle"].items()
            if _matches_any_phrase(normalized_text, list(keywords))
        ],
        "profile_hints": _extract_profile_hints(normalized_text),
    }
    semantic_hints["constraints"] = _dedupe_preserve_order(
        list(semantic_hints["constraints"]) + conversational_constraints
    )
    noise_flags: List[str] = []
    if re.search(r"\b\w*([a-z])\1{2,}\w*\b", free_text.lower()):
        noise_flags.append("elongated_spelling")
    if re.search(r"\b[a-z]{15,}\b", normalized_text):
        noise_flags.append("run_on_token")
    if len(normalized_text.split()) >= 12 and not re.search(r"[,.!?;]", free_text):
        noise_flags.append("sparse_punctuation")

    return {
        "raw_text": free_text.strip(),
        "normalized_text": normalized_text,
        "segments": segments,
        "semantic_hints": semantic_hints,
        "noise_flags": noise_flags,
    }


def validate_llm_output(response: Dict[str, Any]) -> bool:
    """Validate the shape and value types of the LLM response."""

    if not isinstance(response, dict):
        return False

    missing_keys = REQUIRED_LLM_KEYS.difference(response)
    if missing_keys:
        return False

    for key in ("recommendation", "reasoning", "environmental_benefit", "activity"):
        value = response.get(key)
        if not isinstance(value, str) or not value.strip():
            return False

    try:
        confidence = float(response.get("confidence_score"))
    except (TypeError, ValueError):
        return False

    if not 0.0 <= confidence <= 1.0:
        return False

    if "context_alignment_score" in response:
        try:
            alignment = float(response.get("context_alignment_score"))
        except (TypeError, ValueError):
            return False
        if not 0.0 <= alignment <= 1.0:
            return False

    return True


def validate_agent_control_output(response: Dict[str, Any]) -> bool:
    """Validate the structure of an agent-control loop step."""

    if not isinstance(response, dict):
        return False

    thought = response.get("thought", "")
    if thought is not None and not isinstance(thought, str):
        return False

    observation_summary = response.get("observation_summary", "")
    if observation_summary is not None and not isinstance(observation_summary, str):
        return False

    decision = response.get("decision", "")
    if decision is not None and not isinstance(decision, str):
        return False

    missing_information = response.get("missing_information", [])
    if missing_information is None:
        missing_information = []
    if isinstance(missing_information, str):
        missing_information = [missing_information]
    if not isinstance(missing_information, list):
        return False
    if any(not isinstance(item, str) for item in missing_information):
        return False

    tool_calls = response.get("tool_calls", [])
    if tool_calls is None:
        tool_calls = []
    if not isinstance(tool_calls, list):
        return False

    for tool_call in tool_calls:
        if not isinstance(tool_call, dict):
            return False
        name = tool_call.get("name", "")
        arguments = tool_call.get("arguments", {})
        if not isinstance(name, str) or not name.strip():
            return False
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return False

    final = response.get("final")
    if final is not None and not isinstance(final, dict):
        return False

    try:
        confidence = float(response.get("confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        return False
    if not 0.0 <= confidence <= 1.0:
        return False

    has_tools = bool(tool_calls)
    has_final = final is not None
    if has_tools == has_final:
        return False

    return True


def normalize_agent_control_output(response: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize agent-control loop output into the expected shape."""

    tool_calls = response.get("tool_calls", [])
    if tool_calls is None or not isinstance(tool_calls, list):
        tool_calls = []

    normalized_calls: List[Dict[str, Any]] = []
    for tool_call in tool_calls:
        if not isinstance(tool_call, dict):
            continue
        name = str(tool_call.get("name", "")).strip()
        arguments = tool_call.get("arguments", {}) or {}
        if not name or not isinstance(arguments, dict):
            continue
        normalized_calls.append({"name": name, "arguments": arguments})

    missing_information = response.get("missing_information", [])
    if missing_information is None:
        missing_information = []
    if isinstance(missing_information, str):
        missing_information = [missing_information]
    if not isinstance(missing_information, list):
        missing_information = []

    return {
        "thought": str(response.get("thought", "")).strip(),
        "observation_summary": str(response.get("observation_summary", "")).strip(),
        "missing_information": [str(item).strip() for item in missing_information if str(item).strip()],
        "decision": str(response.get("decision", "")).strip(),
        "tool_calls": normalized_calls,
        "final": response.get("final"),
        "confidence": _clamp_unit_interval(response.get("confidence", 0.0)),
    }


def _normalize_confidence_score(response: Dict[str, Any]) -> Dict[str, Any]:
    """Clamp confidence to a valid float range."""

    normalized = dict(response)
    normalized["confidence_score"] = _clamp_unit_interval(normalized["confidence_score"])
    if "context_alignment_score" in normalized:
        normalized["context_alignment_score"] = _clamp_unit_interval(
            normalized["context_alignment_score"]
        )
    return normalized


def _contains_irrelevant_domain_content(context: str, response: Dict[str, Any]) -> bool:
    """Detect obvious domain leakage in the model output."""

    keywords = IRRELEVANT_DOMAIN_KEYWORDS.get(context, set())
    if not keywords:
        return False

    haystack = _response_text(response)
    return any(re.search(_keyword_pattern(keyword), haystack) for keyword in keywords)


def _compute_context_alignment_score(context: str, response: Dict[str, Any]) -> float:
    """Estimate how well the response stays within the requested context."""

    keywords = IRRELEVANT_DOMAIN_KEYWORDS.get(context, set())
    if not keywords:
        return 1.0

    haystack = _response_text(response)
    hits = sum(1 for keyword in keywords if re.search(_keyword_pattern(keyword), haystack))
    if hits == 0:
        return 1.0
    penalty = min(0.9, hits * 0.2)
    return round(max(0.0, 1.0 - penalty), 2)


def _extract_json_object(text: Any) -> Dict[str, Any]:
    """Extract the first valid JSON object from a model response string."""

    if isinstance(text, dict):
        return text

    if not isinstance(text, str):
        raise ValueError("Ollama response payload is not a JSON object or string.")

    stripped = text.strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = stripped.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(stripped)):
            char = stripped[index]
            if escape:
                escape = False
                continue
            if char == "\\":
                escape = True
                continue
            if char == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidate = stripped[start : index + 1]
                    try:
                        parsed = json.loads(candidate)
                    except json.JSONDecodeError:
                        break
                    if isinstance(parsed, dict):
                        return parsed
                    break
        start = stripped.find("{", start + 1)

    raise ValueError("Unable to extract a JSON object from the Ollama response.")


def _infer_activity(response: Dict[str, Any]) -> str:
    """Infer a reasonable activity label when the model omits it."""

    haystack = _response_text(
        response,
        keys=("recommendation", "reasoning", "environmental_benefit"),
    )
    if "public transport" in haystack:
        return "public_transport"
    if "carpool" in haystack:
        return "carpool"
    if "walk" in haystack:
        return "walking"
    if "bike" in haystack or "cycling" in haystack:
        return "bike"
    if "renewable" in haystack:
        return "use_renewable_energy"
    if "appliance" in haystack or "electricity" in haystack or "heating" in haystack or "cooling" in haystack:
        return "reduce_energy_consumption"
    if "4k" in haystack or "stream" in haystack or "data" in haystack:
        return "switch_to_hd_streaming"
    return "general_recommendation"


def _stringify_value(value: Any) -> str:
    """Collapse simple structured values into a readable string."""

    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = [str(item).strip() for item in value if str(item).strip()]
        return ", ".join(parts)
    if value is None:
        return ""
    return str(value).strip()


def _canonicalize_activity(value: Any) -> str:
    """Convert model activity variants into a single known activity string."""

    if isinstance(value, list):
        text = " ".join(str(item).strip().lower() for item in value if str(item).strip())
    else:
        text = str(value).strip().lower()

    for alias, canonical in ACTIVITY_ALIASES.items():
        if alias in text:
            return canonical

    return _stringify_value(value)


def _known_activity(activity: str) -> str:
    """Return a canonical known activity or infer a fallback one."""

    canonical = _canonicalize_activity(activity)
    if canonical in SUSTAINABILITY_SCORES:
        return canonical
    return _infer_activity({"activity": canonical, "recommendation": canonical, "reasoning": canonical})


def _resolve_activity_for_context(
    activity: str,
    context: str,
    response: Dict[str, Any],
    external_data: Dict[str, Any],
) -> str:
    """Tighten vague activity labels so scoring and metrics stay meaningful."""

    resolved = _known_activity(activity)
    if resolved != "general_recommendation":
        return resolved

    text = _response_text(response, keys=("recommendation", "reasoning"))
    if context == "mobility":
        if "public transport" in text or "bus" in text or "tram" in text or "metro" in text:
            return "public_transport"
        if "carpool" in text or "shared ride" in text:
            return "carpool"
        if "bike" in text or "cycling" in text:
            return "bike"
        if external_data.get("transport", {}).get("public_transport_available"):
            return "public_transport"
    if context == "digital":
        return "switch_to_hd_streaming"
    if context == "energy":
        return "reduce_energy_consumption"
    return resolved


def _coerce_llm_output(response: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize minor schema drift from the model into the expected fields."""

    normalized = dict(response)
    alias_map = {
        "environmental_benefit": (
            "expected_environmental_benefit",
            "benefit",
            "expected_benefit",
        ),
        "confidence_score": ("confidence", "score"),
        "recommendation": ("advice", "suggestion"),
        "reasoning": ("explanation", "rationale"),
        "activity": ("action",),
    }
    for canonical_key, aliases in alias_map.items():
        if canonical_key in normalized and normalized[canonical_key]:
            continue
        for alias in aliases:
            if alias in normalized and normalized[alias]:
                normalized[canonical_key] = normalized[alias]
                break

    for key in ("recommendation", "reasoning", "environmental_benefit"):
        if key in normalized:
            normalized[key] = _stringify_value(normalized[key])

    if "activity" in normalized:
        normalized["activity"] = _known_activity(str(normalized["activity"]))

    if not normalized.get("recommendation"):
        normalized["recommendation"] = str(response).strip()

    if not normalized.get("reasoning"):
        normalized["reasoning"] = "The recommendation was normalized from the model response."

    if not normalized.get("environmental_benefit"):
        normalized["environmental_benefit"] = (
            "Reduced environmental impact through a more sustainable choice."
        )

    if not normalized.get("activity"):
        normalized["activity"] = _infer_activity(normalized)

    if "confidence_score" not in normalized or normalized["confidence_score"] in ("", None):
        normalized["confidence_score"] = 0.7

    if "context_alignment_score" not in normalized:
        normalized["context_alignment_score"] = 1.0

    return normalized


def _parse_ollama_response(raw_response: Dict[str, Any]) -> Dict[str, Any]:
    """Parse and validate the structured response returned by Ollama."""

    message = raw_response.get("response", "{}")
    parsed = _coerce_llm_output(_extract_json_object(message))
    if not validate_llm_output(parsed):
        raise ValueError("Invalid Ollama response structure.")
    return _normalize_confidence_score(parsed)


def _request_ollama(
    prompt: str,
    *,
    model: str,
    response_format: str | None = "json",
) -> Dict[str, Any]:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    if response_format:
        payload["format"] = response_format
    req = request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def _call_ollama(prompt: str, *, response_format: str | None = "json") -> Dict[str, Any]:
    raw_response = _request_ollama(
        prompt,
        model=OLLAMA_RECOMMENDATION_MODEL,
        response_format=response_format,
    )
    return _parse_ollama_response(raw_response)


def _call_ollama_with_retry(prompt: str) -> Dict[str, Any]:
    """Try structured generation first, then fall back to a looser retry before giving up."""

    try:
        return _call_ollama(prompt, response_format="json")
    except (ValueError, json.JSONDecodeError) as first_exc:
        LOGGER.info("Retrying Ollama without strict JSON mode after parse issue: %s", first_exc)
        return _call_ollama(prompt, response_format=None)


def _call_ollama_generic(
    prompt: str,
    *,
    model: str | None = None,
    response_format: str | None = "json",
) -> Dict[str, Any]:
    """Call Ollama and return either parsed JSON or a plain text wrapper."""

    raw_response = _request_ollama(
        prompt,
        model=model or OLLAMA_AGENT_MODEL,
        response_format=response_format,
    )
    text = str(raw_response.get("response", "")).strip()
    try:
        return _extract_json_object(text)
    except Exception:
        return {"text": text}


def _candidate_models(primary_model: str | None = None) -> List[str]:
    """Return a de-duplicated ordered model preference list."""

    ordered = [
        primary_model or OLLAMA_AGENT_MODEL,
        OLLAMA_AGENT_MODEL,
        OLLAMA_RECOMMENDATION_MODEL,
    ]
    deduped: List[str] = []
    for item in ordered:
        if item and item not in deduped:
            deduped.append(item)
    return deduped


def _repair_prompt(raw_output: Dict[str, Any], schema_instructions: str) -> str:
    """Ask the model to repair malformed JSON into a target schema."""

    return f"""
Repair the following malformed or schema-drifted model output.
Return JSON only. Do not add markdown or explanation.

Required schema:
{schema_instructions}

Input to repair:
{json.dumps(raw_output, indent=2)}
""".strip()


def _call_ollama_object_with_repair(
    prompt: str,
    *,
    validator,
    schema_instructions: str,
    model: str | None = None,
) -> Dict[str, Any]:
    """Call Ollama for generic JSON objects with one schema-repair retry."""

    last_error: Exception | None = None
    for candidate_model in _candidate_models(model):
        try:
            result = _call_ollama_generic(prompt, model=candidate_model, response_format="json")
            if validator(result):
                return result
            repaired = _call_ollama_generic(
                _repair_prompt(result, schema_instructions),
                model=candidate_model,
                response_format="json",
            )
            if validator(repaired):
                return repaired
            last_error = ValueError("Model output could not be repaired into the expected schema.")
        except Exception as exc:
            last_error = exc
            continue

    raise last_error or ValueError("Unable to obtain a valid JSON object from Ollama.")


def _fallback_generation(
    profile: Dict[str, Any],
    context: str,
    knowledge: List[Dict[str, Any]],
    external_data: Dict[str, Any],
) -> Dict[str, Any]:
    weather = external_data.get("weather", {}).get("condition", "not_applicable")
    transport_options = external_data.get(
        "transport",
        {
            "public_transport_available": False,
            "alternatives": [],
        },
    )
    location = external_data["location"]
    transport_mode = profile.get("transport", "car")
    activity = "reduce_energy_consumption"
    recommendation = "Reduce unnecessary electricity use during peak hours."
    benefit = "Lower electricity demand and reduce associated emissions."

    if context == "mobility":
        if weather == "rain":
            if transport_options["public_transport_available"]:
                activity = "public_transport"
                recommendation = "Use public transport today instead of biking or driving."
                benefit = "Cuts transport emissions while staying practical in rainy weather."
            else:
                activity = "carpool"
                recommendation = "Avoid biking in the rain and coordinate a carpool for essential trips."
                benefit = "Reduces single-occupancy car use when weather limits active travel."
        elif not transport_options["public_transport_available"]:
            activity = "trip_consolidation"
            recommendation = "Group errands into fewer trips and use carpooling where possible."
            benefit = "Lowers fuel use when public transport is not available."
        elif transport_mode == "car":
            activity = "public_transport"
            recommendation = "Replace your usual car trip with public transport for this route."
            benefit = "Reduces per-person transport emissions."
        else:
            activity = "bike"
            recommendation = "Keep using active or shared transport for short local trips."
            benefit = "Maintains a very low-emission mobility pattern."
    elif context == "digital":
        activity = "switch_to_hd_streaming"
        recommendation = "Stream in HD instead of 4K when higher resolution is not necessary."
        benefit = "Reduces digital energy demand and data transfer emissions."
    elif context == "energy":
        if profile.get("energy_use") == "high":
            activity = "reduce_energy_consumption"
            recommendation = "Start with turning off idle appliances and reducing unnecessary cooling or heating."
            benefit = "Cuts household electricity demand with minimal disruption."
        else:
            activity = "use_renewable_energy"
            recommendation = "If your provider offers it, switch part of your home supply to renewable electricity."
            benefit = "Lowers emissions associated with household power use."

    if context == "mobility":
        reasoning = (
            f"The advice fits your mobility context in {location}. "
            f"Weather is {weather}, transport mode is {transport_mode}, and available alternatives are {transport_options['alternatives']}. "
            f"Retrieved knowledge highlights: {_format_knowledge_highlights(knowledge)}"
        )
    elif context == "digital":
        reasoning = (
            f"The advice fits your digital context in {location}. "
            f"Your streaming preference is {profile.get('streaming', 'unknown')}, and the recommendation targets avoidable digital energy demand. "
            f"Retrieved knowledge highlights: {_format_knowledge_highlights(knowledge)}"
        )
    else:
        reasoning = (
            f"The advice fits your energy context in {location}. "
            f"Your current energy use is {profile.get('energy_use', 'unknown')}, and the recommendation targets household electricity demand. "
            f"Retrieved knowledge highlights: {_format_knowledge_highlights(knowledge)}"
        )
    return {
        "recommendation": recommendation,
        "reasoning": reasoning,
        "environmental_benefit": benefit,
        "confidence_score": 0.72,
        "activity": activity,
        "context_alignment_score": 1.0,
    }


def retrieve_knowledge(
    query: str | None = None,
    context: str = "general",
    profile: Dict[str, Any] | None = None,
    external_data: Dict[str, Any] | None = None,
    top_k: int = 4,
) -> Dict[str, Any]:
    """Return retrieved knowledge only, without downstream recommendation reasoning."""

    profile = profile or {}
    external_data = filter_external_data_by_context(
        context,
        external_data or collect_external_context(profile, context),
    )
    effective_query = str(query or "").strip() or _build_retrieval_query(profile, context, external_data)
    knowledge = filter_knowledge_by_context(context, _retrieve_knowledge_matches(effective_query, top_k=top_k))
    return {
        "query": effective_query,
        "items": knowledge,
        "sources": [item["id"] for item in knowledge],
        "source_details": [item.get("metadata", {}) for item in knowledge],
        "summary": _format_knowledge_bullets(knowledge),
    }


def _activity_evidence(
    activity: str,
    context: str,
    profile: Dict[str, Any],
    external_data: Dict[str, Any],
    knowledge: List[Dict[str, Any]],
) -> List[str]:
    """Build compact evidence lines for an evaluated option."""

    evidence: List[str] = []
    if context == "mobility":
        transport = external_data.get("transport", {})
        weather = external_data.get("weather", {}).get("condition", "unknown")
        evidence.append(f"Weather: {weather}")
        evidence.append(f"Public transport available: {transport.get('public_transport_available', False)}")
        evidence.append(f"Bike friendly: {transport.get('bike_friendly', False)}")
        evidence.append(f"Current transport: {profile.get('transport', 'unknown')}")
    elif context == "digital":
        evidence.append(f"Streaming preference: {profile.get('streaming', 'unknown')}")
    else:
        evidence.append(f"Energy use: {profile.get('energy_use', 'unknown')}")
    evidence.extend(_knowledge_contents(knowledge, limit=2))
    return [item for item in evidence if str(item).strip()]


def _score_option(
    activity: str,
    context: str,
    profile: Dict[str, Any],
    external_data: Dict[str, Any],
) -> tuple[float, float, float, List[str]]:
    """Return deterministic fit sub-scores for a candidate activity."""

    sustainability = compute_sustainability_score(activity)
    feasibility = 0.55
    personalization = 0.5
    risks: List[str] = []

    budget = str(profile.get("budget_sensitivity", "medium")).strip().lower()
    comfort = str(profile.get("comfort_preference", "medium")).strip().lower()
    openness = str(profile.get("openness_to_change", "medium")).strip().lower()

    if context == "mobility":
        weather = str(external_data.get("weather", {}).get("condition", "clear")).strip().lower()
        transport = external_data.get("transport", {})
        current_transport = str(profile.get("transport", "car")).strip().lower()
        commute_distance = max(0, int(profile.get("commute_distance_km", 0) or 0))
        mobility_aid = bool(profile.get("mobility_aid"))

        if activity == "public_transport":
            feasibility += 0.18 if transport.get("public_transport_available") else -0.45
            if not transport.get("public_transport_available"):
                risks.append("Public transport appears unavailable in the current context.")
            personalization += 0.08 if current_transport == "car" else 0.0
        elif activity == "bike":
            feasibility += 0.2 if transport.get("bike_friendly") else -0.3
            feasibility += -0.28 if _weather_limits_active_travel(weather) else 0.05
            feasibility += -0.38 if mobility_aid else 0.0
            feasibility += -0.15 if commute_distance > 12 else 0.05
            if mobility_aid:
                risks.append("Cycling may conflict with mobility constraints.")
            if _weather_limits_active_travel(weather):
                risks.append("Current weather makes cycling a weaker primary suggestion.")
        elif activity == "walking":
            feasibility += -0.32 if mobility_aid else 0.02
            feasibility += -0.18 if commute_distance > 4 else 0.08
            feasibility += -0.18 if _weather_limits_active_travel(weather) else 0.04
            if mobility_aid:
                risks.append("Walking may conflict with mobility constraints.")
        elif activity == "carpool":
            feasibility += 0.08
            personalization += 0.08 if current_transport == "car" else 0.03
        elif activity == "trip_consolidation":
            feasibility += 0.12
            personalization += 0.05 if current_transport == "car" else 0.02

        if current_transport in {"bike", "walking"} and activity == current_transport and not _weather_limits_active_travel(weather):
            personalization += 0.18
        if budget == "high" and activity in {"public_transport", "bike", "walking", "carpool", "trip_consolidation"}:
            personalization += 0.08
        if comfort == "high" and activity in {"bike", "walking", "trip_consolidation"}:
            personalization -= 0.08
        if openness == "low" and activity in {"bike", "walking"} and current_transport == "car":
            personalization -= 0.08

    elif context == "digital":
        streaming = str(profile.get("streaming", "hd")).strip().lower()
        if activity == "switch_to_hd_streaming":
            feasibility += 0.18
            personalization += 0.14 if streaming == "4k" else 0.04
        if comfort == "high" and activity == "switch_to_hd_streaming":
            personalization -= 0.04

    else:
        energy_use = str(profile.get("energy_use", "medium")).strip().lower()
        if activity == "reduce_energy_consumption":
            feasibility += 0.16
            personalization += 0.14 if energy_use == "high" else 0.06
        elif activity == "use_renewable_energy":
            feasibility += 0.02
            personalization += 0.08 if energy_use != "low" else 0.02
            if budget == "high":
                personalization -= 0.06
                risks.append("Renewable supply switching may feel cost-sensitive for this user.")

    feasibility = _clamp_unit_interval(feasibility)
    personalization = _clamp_unit_interval(personalization)
    fit_score = round((0.45 * sustainability) + (0.35 * feasibility) + (0.20 * personalization), 2)
    return fit_score, round(feasibility, 2), round(personalization, 2), risks


def _option_rationale(
    activity: str,
    context: str,
    profile: Dict[str, Any],
    external_data: Dict[str, Any],
) -> str:
    """Explain why a deterministic option score was assigned."""

    if context == "mobility":
        weather = external_data.get("weather", {}).get("condition", "clear")
        transport = external_data.get("transport", {})
        return (
            f"This option was scored using current transport feasibility, weather ({weather}), "
            f"and the user's existing travel pattern ({profile.get('transport', 'unknown')}). "
            f"Public transport availability is {transport.get('public_transport_available', False)}."
        )
    if context == "digital":
        return (
            f"This option was scored using the user's streaming preference ({profile.get('streaming', 'unknown')}) "
            f"and how small the behavior change is likely to feel."
        )
    return (
        f"This option was scored using current household energy use ({profile.get('energy_use', 'unknown')}) "
        f"and the likely practicality of making the change."
    )


def evaluate_options(
    profile: Dict[str, Any],
    context: str,
    external_data: Dict[str, Any] | None = None,
    knowledge: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Evaluate candidate recommendation options without drafting the final answer."""

    profile = profile or {}
    external_data = filter_external_data_by_context(
        context,
        external_data or collect_external_context(profile, context),
    )
    knowledge = filter_knowledge_by_context(context, knowledge or [])

    if context == "mobility":
        candidates = ["bike", "walking", "public_transport", "carpool", "trip_consolidation"]
    elif context == "digital":
        candidates = ["switch_to_hd_streaming"]
    elif context == "energy":
        candidates = ["reduce_energy_consumption", "use_renewable_energy"]
    else:
        candidates = ["public_transport", "reduce_energy_consumption", "switch_to_hd_streaming", "carpool"]

    options: List[Dict[str, Any]] = []
    for activity in candidates:
        fit_score, feasibility_score, personalization_score, risks = _score_option(
            activity,
            context,
            profile,
            external_data,
        )
        options.append(
            {
                "activity": activity,
                "fit_score": fit_score,
                "sustainability_score": compute_sustainability_score(activity),
                "feasibility_score": feasibility_score,
                "personalization_score": personalization_score,
                "rationale": _option_rationale(activity, context, profile, external_data),
                "risks": risks,
                "selected_evidence": _activity_evidence(activity, context, profile, external_data, knowledge),
            }
        )

    options.sort(
        key=lambda item: (
            item.get("fit_score", 0.0),
            item.get("feasibility_score", 0.0),
            item.get("sustainability_score", 0.0),
        ),
        reverse=True,
    )
    best_option = options[0] if options else {}
    return {
        "context": context,
        "options": options,
        "best_option": best_option,
        "evaluation_summary": (
            f"Top option is {best_option.get('activity', 'none')} with fit score {best_option.get('fit_score', 0.0):.2f}."
            if best_option
            else "No options were available to evaluate."
        ),
    }


def _fallback_draft(
    profile: Dict[str, Any],
    context: str,
    selected_option: Dict[str, Any],
    knowledge: List[Dict[str, Any]],
    external_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Create a simple recommendation draft from an already-selected option."""

    activity = _known_activity(selected_option.get("activity", ""))
    evidence = selected_option.get("selected_evidence", []) or _activity_evidence(
        activity,
        context,
        profile,
        external_data,
        knowledge,
    )
    reasoning = selected_option.get("rationale", "")

    fallback_map = {
        "public_transport": (
            "Consider replacing your usual car trip with public transport for this route.",
            "Reduces per-person transport emissions while staying practical.",
        ),
        "bike": (
            "Consider biking for this route when conditions are comfortable and safe.",
            "Cuts transport emissions sharply for short and medium trips.",
        ),
        "walking": (
            "Consider walking for the easiest local trips when timing and comfort allow it.",
            "Avoids transport emissions altogether for short trips.",
        ),
        "carpool": (
            "Consider arranging a carpool for the next essential trip instead of driving alone.",
            "Reduces single-occupancy vehicle use while staying flexible.",
        ),
        "trip_consolidation": (
            "Consider grouping errands into fewer trips this week.",
            "Cuts total travel distance and fuel use.",
        ),
        "switch_to_hd_streaming": (
            "Consider streaming in HD instead of 4K when the higher resolution is not necessary.",
            "Reduces digital energy demand and data transfer emissions.",
        ),
        "reduce_energy_consumption": (
            "Consider starting with simple electricity reductions such as turning off idle appliances and reducing unnecessary cooling or heating.",
            "Lowers household electricity demand with minimal disruption.",
        ),
        "use_renewable_energy": (
            "Consider switching part of your home electricity supply to a renewable option if your provider offers it.",
            "Lowers the carbon intensity of household electricity use.",
        ),
    }
    recommendation, benefit = fallback_map.get(
        activity,
        ("Consider a practical sustainability improvement that fits your current context.", "Reduces environmental impact."),
    )
    if not reasoning:
        reasoning = (
            f"The selected option was {activity}. "
            f"It was chosen because it balanced sustainability and feasibility for the {context} context. "
            f"Evidence used: {'; '.join(str(item) for item in evidence[:3])}."
        ).strip()
    return {
        "recommendation": recommendation,
        "reasoning": reasoning,
        "environmental_benefit": benefit,
        "confidence_score": _clamp_unit_interval(selected_option.get("fit_score", 0.65)),
        "activity": activity,
        "context_alignment_score": 1.0,
    }


def _build_draft_prompt(
    profile: Dict[str, Any],
    context: str,
    selected_option: Dict[str, Any],
    knowledge: List[Dict[str, Any]],
    external_data: Dict[str, Any],
) -> str:
    """Build a narrow prompt for drafting prose around an already-selected option."""

    prompt_payload = {
        "profile": profile,
        "context": context,
        "selected_option": selected_option,
        "knowledge": _knowledge_contents(knowledge, limit=3),
        "external_data": external_data,
    }
    return f"""
You are drafting a sustainability recommendation after the option has already been selected.
Do not search for more evidence, do not compare many strategies, and do not redesign the plan.
Your job is only to convert the selected option into a user-facing structured draft.

Input:
{json.dumps(prompt_payload, indent=2)}

Return strict JSON only with these keys:
- recommendation
- reasoning
- environmental_benefit
- confidence_score
- activity
- context_alignment_score

Rules:
- Stay strictly inside the selected context: {context}.
- Use the selected option as the main recommendation.
- Respect the user's constraints, accessibility needs, and practicality signals.
- Keep the reasoning grounded in the provided evidence instead of inventing new facts.
""".strip()


def generate_draft(
    profile: Dict[str, Any],
    context: str,
    selected_option: Dict[str, Any] | None = None,
    evaluation: Dict[str, Any] | None = None,
    knowledge: List[Dict[str, Any]] | None = None,
    external_data: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Draft recommendation prose from an already-selected option."""

    profile = profile or {}
    external_data = filter_external_data_by_context(
        context,
        external_data or collect_external_context(profile, context),
    )
    knowledge = filter_knowledge_by_context(context, knowledge or [])
    evaluation = evaluation or {}
    selected_option = selected_option or evaluation.get("best_option", {}) or {}

    prompt = _build_draft_prompt(profile, context, selected_option, knowledge, external_data)
    try:
        response = _call_ollama_with_retry(prompt)
    except (error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
        LOGGER.warning("Falling back after Ollama draft error: %s", exc)
        response = _fallback_draft(profile, context, selected_option, knowledge, external_data)

    if not validate_llm_output(response):
        LOGGER.warning("Falling back after invalid draft structure.")
        response = _fallback_draft(profile, context, selected_option, knowledge, external_data)

    if _contains_irrelevant_domain_content(context, response):
        LOGGER.warning("Falling back after detecting irrelevant draft content for context '%s'.", context)
        response = _fallback_draft(profile, context, selected_option, knowledge, external_data)

    response = _normalize_confidence_score(response)
    response["activity"] = _known_activity(response.get("activity", selected_option.get("activity", "")))
    return response


def refine_recommendation(
    recommendation: Dict[str, Any],
    profile: Dict[str, Any] | None = None,
    context: str = "general",
    external_data: Dict[str, Any] | None = None,
    knowledge: List[Dict[str, Any]] | None = None,
    evaluation: Dict[str, Any] | None = None,
    selected_option: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Finalize recommendation structure and attach deterministic safety metadata."""

    profile = profile or {}
    external_data = filter_external_data_by_context(
        context,
        external_data or collect_external_context(profile, context),
    )
    knowledge = filter_knowledge_by_context(context, knowledge or [])
    evaluation = evaluation or {}
    selected_option = selected_option or evaluation.get("best_option", {}) or {}

    refined = dict(recommendation or {})
    if not refined.get("recommendation"):
        refined = _fallback_draft(profile, context, selected_option, knowledge, external_data)

    option_rationale = str(selected_option.get("rationale", "")).strip()
    if not refined.get("reasoning"):
        refined["reasoning"] = option_rationale
    elif option_rationale and option_rationale.lower() not in refined["reasoning"].lower():
        refined["reasoning"] = f"{refined['reasoning']} {option_rationale}".strip()

    activity = refined.get("activity") or selected_option.get("activity", "")
    activity = _resolve_activity_for_context(activity, context, refined, external_data)
    refined["activity"] = activity
    if context == "mobility":
        refined = _repair_mobility_recommendation(profile, refined, external_data)
        activity = _known_activity(refined.get("activity", activity))
        refined["activity"] = activity

    refined["environmental_benefit"] = refined.get(
        "environmental_benefit",
        "Reduced environmental impact through a more sustainable choice.",
    )
    refined["expected_environmental_benefit"] = refined["environmental_benefit"]
    refined["knowledge_used"] = _knowledge_contents(knowledge, limit=len(knowledge))
    refined["external_data"] = external_data
    refined["sustainability_score"] = compute_sustainability_score(activity) if activity else 0.0
    refined["co2_estimate"] = estimate_co2_savings(activity, profile=profile)
    refined["cost_estimate"] = estimate_cost_impact(activity, profile=profile)
    refined["context_alignment_score"] = _compute_context_alignment_score(context, refined)
    refined["confidence_score"] = _clamp_unit_interval(
        refined.get("confidence_score", selected_option.get("fit_score", 0.7))
    )
    if selected_option:
        refined["selected_option"] = selected_option
    if evaluation:
        refined["evaluated_options"] = evaluation.get("options", [])
    return refined


def _weather_limits_active_travel(weather: str) -> bool:
    """Return whether weather makes biking or walking a weaker primary suggestion."""

    return weather in {"rain", "storm", "snow"}


def _repair_mobility_recommendation(
    profile: Dict[str, Any],
    response: Dict[str, Any],
    external_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Prevent mobility recommendations from regressing users who already use low-emission travel."""

    repaired = dict(response)
    current_transport = str(profile.get("transport", "")).strip().lower()
    suggested_activity = _known_activity(repaired.get("activity", ""))
    weather = str(external_data.get("weather", {}).get("condition", "clear")).strip().lower()

    if current_transport not in {"bike", "walking"}:
        return repaired
    if profile.get("mobility_aid"):
        return repaired
    if _weather_limits_active_travel(weather):
        return repaired
    if suggested_activity in {current_transport, "walking" if current_transport == "bike" else "bike"}:
        return repaired

    if current_transport == "bike":
        repaired["activity"] = "bike"
        repaired["recommendation"] = (
            "Since you already bike for this commute and current conditions are suitable, keep cycling as your main travel option. "
            "If you need extra flexibility on specific days, consider public transport only as a backup rather than your default."
        )
        repaired["reasoning"] = (
            "You already use one of the lowest-emission mobility options. "
            "Because the weather is suitable, biking remains realistic, comfortable enough for this commute, and more sustainable than shifting to public transport as the main mode."
        )
        repaired["environmental_benefit"] = (
            "Maintains a very low-emission commuting pattern without requiring an unnecessary change from an already sustainable habit."
        )
    elif current_transport == "walking":
        repaired["activity"] = "walking"
        repaired["recommendation"] = (
            "Since you already walk for this commute and current conditions are suitable, keep walking as your main option. "
            "Use public transport only as a backup on days when comfort or timing becomes an issue."
        )
        repaired["reasoning"] = (
            "You already use one of the lowest-emission mobility options. "
            "Because the weather is suitable and there is no accessibility signal suggesting otherwise, maintaining walking is more consistent than switching to a less sustainable default."
        )
        repaired["environmental_benefit"] = (
            "Maintains an extremely low-emission commuting pattern without requiring an unnecessary change from an already sustainable habit."
        )

    return repaired


def generate_recommendation(
    profile: Dict[str, Any],
    context: str,
    knowledge: List[Dict[str, Any]] | None = None,
    external_data: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Backward-compatible wrapper around smaller recommendation tools."""

    external_data = filter_external_data_by_context(
        context,
        external_data or collect_external_context(profile, context),
    )
    knowledge_payload = {
        "items": filter_knowledge_by_context(context, knowledge or []),
    }
    if not knowledge_payload["items"]:
        knowledge_payload = retrieve_knowledge(
            context=context,
            profile=profile,
            external_data=external_data,
            top_k=6,
        )
    evaluation = evaluate_options(
        profile,
        context,
        external_data=external_data,
        knowledge=knowledge_payload.get("items", []),
    )
    draft = generate_draft(
        profile,
        context,
        selected_option=evaluation.get("best_option", {}),
        evaluation=evaluation,
        knowledge=knowledge_payload.get("items", []),
        external_data=external_data,
    )
    return refine_recommendation(
        draft,
        profile=profile,
        context=context,
        external_data=external_data,
        knowledge=knowledge_payload.get("items", []),
        evaluation=evaluation,
        selected_option=evaluation.get("best_option", {}),
    )

def log_decision(data: Dict[str, Any]) -> None:
    """Append a recommendation event to logs/decisions.json."""

    base_dir = os.path.dirname(os.path.dirname(__file__))
    logs_dir = os.path.join(base_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    file_path = os.path.join(logs_dir, "decisions.json")
    data_with_time = dict(data)
    data_with_time["timestamp"] = datetime.datetime.now().isoformat()
    with open(file_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(data_with_time) + "\n")


def parse_user_input(
    free_text: str = "",
    structured_profile: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Parse flexible user input into the internal profile schema."""

    structured_profile = structured_profile or {}
    text_context = _build_text_understanding_context(free_text)
    llm_candidate = llm_parse_user_input(free_text, structured_profile, text_context=text_context)
    if llm_candidate.get("success"):
        extracted_fields = llm_candidate.get("extracted_fields", {})
        enriched_extracted = _augment_extracted_with_nuance(
            free_text,
            extracted_fields,
            text_context=text_context,
        )
        conflicts = _detect_profile_conflicts(extracted_fields, structured_profile)
        merged = dict(enriched_extracted)
        merged.update(structured_profile)
        normalized = normalize_user_profile(merged)
        return {
            "normalized_profile": normalized,
            "extracted_fields": enriched_extracted,
            "missing_fields": llm_candidate.get("missing_fields", []),
            "confidence": llm_candidate.get("confidence", 0.75),
            "clarification_hints": llm_candidate.get("clarification_hints", []),
            "parsing_mode": "llm",
            "conflicts": conflicts,
            "resolution_notes": _build_resolution_notes(conflicts),
            "ignored_content": enriched_extracted.get("ignored_free_text", []),
            "used_free_text_signals": _used_signal_summary(enriched_extracted),
            "text_analysis": text_context,
        }

    text = text_context.get("normalized_text", "")
    extracted: Dict[str, Any] = {}
    confidence = 0.45 if free_text.strip() else 0.2
    hints: List[str] = []

    location_match = re.search(
        r"(?:live in|based in|from)\s+([a-zA-Z\s-]+?)(?:,| and | but |\.|$)",
        free_text,
        re.IGNORECASE,
    )
    if location_match:
        extracted["location"] = location_match.group(1).strip(" .,")
        confidence += 0.1

    distance_match = re.search(r"(\d+)\s*(?:km|kilometers?)", text)
    if distance_match:
        extracted["commute_distance_km"] = int(distance_match.group(1))
        confidence += 0.1

    transport_patterns = {
        "public_transport": (
            "bus",
            "metro",
            "tram",
            "public transport",
            "train",
            "transport en commun",
            "transport public",
        ),
        "bike": ("bike", "bicycle", "cycle", "cycling", "velo"),
        "walking": ("walk", "walking", "on foot", "marche", "a pied"),
        "car": ("drive", "driving", "car", "voiture", "auto"),
    }
    for transport, keywords in transport_patterns.items():
        if _matches_any_phrase(text, list(keywords)):
            extracted["transport"] = transport
            confidence += 0.1
            break

    profile_hints = text_context.get("semantic_hints", {}).get("profile_hints", {})
    for field_name, value in profile_hints.items():
        extracted.setdefault(field_name, value)
    if "streaming" in extracted:
        confidence += 0.08
    if "energy_use" in extracted:
        confidence += 0.08
    if extracted.get("mobility_aid") is True:
        confidence += 0.1

    extracted = _augment_extracted_with_nuance(
        free_text,
        extracted,
        text_context=text_context,
    )
    merged = dict(extracted)
    merged.update(structured_profile)
    normalized = normalize_user_profile(merged)
    conflicts = _detect_profile_conflicts(extracted, structured_profile)
    normalized["budget_sensitivity"] = merged.get("budget_sensitivity", "medium")
    normalized["comfort_preference"] = merged.get("comfort_preference", "medium")
    normalized["openness_to_change"] = merged.get("openness_to_change", "medium")
    normalized["preferred_notification_style"] = merged.get(
        "preferred_notification_style",
        "gentle",
    )

    if "location" not in extracted and not structured_profile.get("location"):
        hints.append("Mention your city for better transport and weather context.")
    if "transport" not in extracted and not structured_profile.get("transport"):
        hints.append("Mention your main transport mode to improve mobility advice.")
    if "streaming" not in extracted and not structured_profile.get("streaming"):
        hints.append("Mention your streaming habits if you want digital recommendations.")

    return {
        "normalized_profile": normalized,
        "extracted_fields": extracted,
        "missing_fields": [
            field_name
            for field_name in ("location", "transport", "streaming", "energy_use")
            if field_name not in extracted and field_name not in structured_profile
        ],
        "confidence": round(min(confidence, 0.95), 2),
        "clarification_hints": hints,
        "parsing_mode": "rules",
        "conflicts": conflicts,
        "resolution_notes": _build_resolution_notes(conflicts),
        "ignored_content": extracted.get("ignored_free_text", []),
        "used_free_text_signals": _used_signal_summary(extracted),
        "text_analysis": text_context,
    }


def understand_user_input(
    free_text: str = "",
    structured_profile: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Primary AI-first understanding step for raw user input with safe fallback."""

    structured_profile = structured_profile or {}
    text_context = _build_text_understanding_context(free_text)
    llm_result = llm_understand_user_input(free_text, structured_profile, text_context=text_context)
    if llm_result.get("success"):
        extracted_fields = llm_result.get("extracted_fields", {})
        extracted_fields = _augment_extracted_with_nuance(
            free_text,
            extracted_fields,
            text_context=text_context,
        )
        conflicts = _detect_profile_conflicts(extracted_fields, structured_profile)
        merged = dict(extracted_fields)
        merged.update(structured_profile)
        normalized = normalize_user_profile(merged)
        return {
            "normalized_profile": normalized,
            "extracted_fields": extracted_fields,
            "missing_fields": llm_result.get("missing_fields", []),
            "confidence": llm_result.get("confidence", 0.8),
            "clarification_hints": llm_result.get("clarification_hints", []),
            "parsing_mode": "llm_understanding",
            "conflicts": conflicts,
            "resolution_notes": _build_resolution_notes(conflicts),
            "ignored_content": llm_result.get("ignored_content", extracted_fields.get("ignored_free_text", [])),
            "used_free_text_signals": _used_signal_summary(extracted_fields),
            "ambiguities": llm_result.get("ambiguities", []),
            "understanding_summary": llm_result.get("understanding_summary", extracted_fields.get("free_text_summary", "")),
            "text_analysis": text_context,
        }

    fallback = parse_user_input(free_text=free_text, structured_profile=structured_profile)
    fallback["parsing_mode"] = "fallback_rules"
    fallback["ambiguities"] = fallback.get("clarification_hints", [])
    fallback["understanding_summary"] = fallback["normalized_profile"].get("free_text_summary", "")
    return fallback


def _augment_extracted_with_nuance(
    free_text: str,
    extracted: Dict[str, Any],
    text_context: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Turn free text into structured nuance the recommender can actually use."""

    text_context = text_context or _build_text_understanding_context(free_text)
    enriched = dict(extracted)
    segments = _split_free_text_segments(free_text)
    goals = list(enriched.get("goals", [])) if isinstance(enriched.get("goals"), list) else []
    hard_constraints = (
        list(enriched.get("hard_constraints", []))
        if isinstance(enriched.get("hard_constraints"), list)
        else []
    )
    soft_constraints = (
        list(enriched.get("soft_constraints", []))
        if isinstance(enriched.get("soft_constraints"), list)
        else []
    )
    lifestyle_notes = (
        list(enriched.get("lifestyle_notes", []))
        if isinstance(enriched.get("lifestyle_notes"), list)
        else []
    )
    preference_notes = (
        list(enriched.get("preference_notes", []))
        if isinstance(enriched.get("preference_notes"), list)
        else []
    )
    ignored: List[str] = []
    used_segments: List[str] = []

    semantic_hints = text_context.get("semantic_hints", {})
    goals.extend(semantic_hints.get("goals", []))
    for label in semantic_hints.get("constraints", []):
        if label == "accessibility":
            hard_constraints.append(label)
        else:
            soft_constraints.append(label)
    lifestyle_notes.extend(semantic_hints.get("lifestyle_notes", []))
    for field_name, value in semantic_hints.get("profile_hints", {}).items():
        enriched.setdefault(field_name, value)

    for segment in segments:
        normalized = _normalize_text_for_matching(segment)
        matched = False

        for label, keywords in NUANCE_KEYWORDS["goals"].items():
            if _matches_any_phrase(normalized, list(keywords)):
                goals.append(label)
                preference_notes.append(segment)
                used_segments.append(segment)
                matched = True

        for label, keywords in NUANCE_KEYWORDS["constraints"].items():
            if _matches_any_phrase(normalized, list(keywords)):
                if label == "accessibility":
                    hard_constraints.append(label)
                else:
                    soft_constraints.append(label)
                used_segments.append(segment)
                matched = True

        inferred_constraint = _infer_constraint_from_noisy_segment(normalized)
        if inferred_constraint:
            if inferred_constraint == "accessibility":
                hard_constraints.append(inferred_constraint)
            else:
                soft_constraints.append(inferred_constraint)
            used_segments.append(segment)
            matched = True

        for label, keywords in NUANCE_KEYWORDS["lifestyle"].items():
            if _matches_any_phrase(normalized, list(keywords)):
                lifestyle_notes.append(label)
                used_segments.append(segment)
                matched = True

        if any(pattern in normalized for pattern in NON_TASK_PATTERNS):
            ignored.append(segment)
            matched = True

        if not matched and len(segment.split()) >= 4:
            if any(token in normalized for token in ("want", "prefer", "care about", "need", "avoid")):
                preference_notes.append(segment)
                used_segments.append(segment)
            elif not _looks_like_fact_segment(normalized):
                ignored.append(segment)

    enriched["goals"] = _dedupe_preserve_order(goals)
    enriched["hard_constraints"] = _dedupe_preserve_order(hard_constraints)
    enriched["soft_constraints"] = _dedupe_preserve_order(soft_constraints)
    enriched["lifestyle_notes"] = _dedupe_preserve_order(lifestyle_notes)
    enriched["preference_notes"] = _dedupe_preserve_order(preference_notes)
    enriched["ignored_free_text"] = _dedupe_preserve_order(ignored)
    if "no_public_transport" in enriched["hard_constraints"] or "no_public_transport" in enriched["soft_constraints"]:
        enriched["transit_availability_override"] = False
    if "no_bike_option" in enriched["hard_constraints"] or "no_bike_option" in enriched["soft_constraints"]:
        enriched["bike_availability_override"] = False
    enriched["free_text_summary"] = _build_free_text_summary(enriched, used_segments)
    return enriched


def _infer_constraint_from_noisy_segment(segment: str) -> str | None:
    """Infer important constraints from noisy or imperfectly typed free-text segments."""

    compact = re.sub(r"[^a-z]", "", segment.lower())
    if "publictransport" in compact:
        if any(token in compact for token in ("nopublictransport", "publictransportunavailable")):
            return "no_public_transport"
        if any(token in segment.lower() for token in NEGATION_TOKENS):
            return "no_public_transport"
        if "isnoo" in compact or "nopublic" in compact or "notavailable" in compact:
            return "no_public_transport"
    if "transport" in compact:
        if any(token in compact for token in ("noavailabletransport", "notransport", "transportunavailable")):
            return "no_public_transport"
        if "nooavailabletransport" in compact or "noavailabletransport" in compact:
            return "no_public_transport"
        if any(token in compact for token in ("thereeisno", "thereisno", "nooavailable")):
            return "no_public_transport"

    if "bike" in compact or "cycling" in compact:
        if any(token in compact for token in ("cantbike", "nobike", "unsafebike", "unsafecycl")):
            return "no_bike_option"
        if any(token in segment.lower() for token in NEGATION_TOKENS):
            return "no_bike_option"

    return None


def _split_free_text_segments(free_text: str) -> List[str]:
    """Split free text into manageable segments for relevance analysis."""

    cleaned = re.sub(r"\s+", " ", free_text).strip()
    if not cleaned:
        return []
    return [
        part.strip(" .,")
        for part in re.split(r"[.!?;]|(?:,\s*)?\b(?:but|and|mais|et|ama)\b(?:\s*,)?", cleaned, flags=re.IGNORECASE)
        if part.strip(" .,")
    ]


def _looks_like_fact_segment(segment: str) -> bool:
    """Heuristic for segments that resemble structured factual input."""

    normalized = _normalize_text_for_matching(segment)
    factual_markers = (
        "live in",
        "based in",
        "from ",
        "drive",
        "car",
        "bike",
        "walk",
        "public transport",
        "transport en commun",
        "velo",
        "voiture",
        "a pied",
        "stream",
        "4k",
        "hd",
        "energy",
        "km",
    )
    return any(_matches_phrase(normalized, marker) for marker in factual_markers)


def _dedupe_preserve_order(values: List[str]) -> List[str]:
    """Return unique values while preserving their first-seen order."""

    seen: set[str] = set()
    result: List[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _build_free_text_summary(extracted: Dict[str, Any], used_segments: List[str]) -> str:
    """Build a compact summary of useful free-text signals for later agents."""

    parts: List[str] = []
    if extracted.get("goals"):
        parts.append("Goals: " + ", ".join(extracted["goals"]))
    if extracted.get("soft_constraints"):
        parts.append("Soft constraints: " + ", ".join(extracted["soft_constraints"]))
    if extracted.get("hard_constraints"):
        parts.append("Hard constraints: " + ", ".join(extracted["hard_constraints"]))
    if extracted.get("lifestyle_notes"):
        parts.append("Lifestyle notes: " + ", ".join(extracted["lifestyle_notes"]))
    if extracted.get("preference_notes"):
        parts.append("Preference notes: " + "; ".join(extracted["preference_notes"][:2]))
    elif used_segments:
        parts.append("Relevant free-text context: " + "; ".join(used_segments[:2]))
    return " | ".join(parts)


def _used_signal_summary(extracted: Dict[str, Any]) -> List[str]:
    """Return the main useful free-text signals for UI transparency."""

    summary: List[str] = []
    for key in ("goals", "soft_constraints", "hard_constraints", "lifestyle_notes"):
        values = extracted.get(key, [])
        if isinstance(values, list):
            summary.extend(f"{key}:{value}" for value in values[:3])
    return summary


def _detect_profile_conflicts(
    extracted_fields: Dict[str, Any],
    structured_profile: Dict[str, Any] | None,
) -> List[Dict[str, Any]]:
    """Detect contradictions between free-text extraction and explicit structured fields."""

    structured_profile = structured_profile or {}
    conflicts: List[Dict[str, Any]] = []
    comparable_fields = {
        "location",
        "transport",
        "commute_distance_km",
        "streaming",
        "energy_use",
        "mobility_aid",
        "budget_sensitivity",
        "comfort_preference",
        "openness_to_change",
        "preferred_notification_style",
    }
    for field_name in comparable_fields:
        if field_name not in extracted_fields or field_name not in structured_profile:
            continue
        extracted_value = extracted_fields.get(field_name)
        structured_value = structured_profile.get(field_name)
        if _values_conflict(extracted_value, structured_value):
            conflicts.append(
                {
                    "field": field_name,
                    "free_text_value": extracted_value,
                    "structured_value": structured_value,
                    "chosen_value": structured_value,
                    "resolution": "structured_input_priority",
                }
            )
    return conflicts


def _values_conflict(left: Any, right: Any) -> bool:
    """Compare two values conservatively for conflict detection."""

    if isinstance(left, str) and isinstance(right, str):
        return left.strip().lower() != right.strip().lower()
    return left != right


def _build_resolution_notes(conflicts: List[Dict[str, Any]]) -> List[str]:
    """Create human-readable notes for any resolved input conflicts."""

    notes: List[str] = []
    for item in conflicts:
        notes.append(
            f"Used the value from the form for {item['field']}: {item['structured_value']} instead of free-text value {item['free_text_value']}."
        )
    return notes


def _label_phrases(values: List[str], mapping: Dict[str, str]) -> List[str]:
    """Map internal labels into readable phrases while preserving order."""

    phrases: List[str] = []
    for value in values:
        phrase = mapping.get(value)
        if phrase and phrase not in phrases:
            phrases.append(phrase)
    return phrases


def _compose_understanding_summary(extracted: Dict[str, Any]) -> str:
    """Build a human-readable understanding summary from extracted signals."""

    goals = extracted.get("goals", []) if isinstance(extracted.get("goals"), list) else []
    soft_constraints = (
        extracted.get("soft_constraints", [])
        if isinstance(extracted.get("soft_constraints"), list)
        else []
    )
    hard_constraints = (
        extracted.get("hard_constraints", [])
        if isinstance(extracted.get("hard_constraints"), list)
        else []
    )

    goal_map = {
        "green_goal": "wants greener habits",
        "save_money": "cares about budget",
        "comfort": "cares about comfort",
        "small_changes": "prefers realistic, incremental change",
    }
    constraint_map = {
        "no_public_transport": "reports that public transport may be unavailable",
        "no_bike_option": "may not have a usable biking option",
        "weather_sensitive": "is sensitive to weather conditions",
        "time_pressure": "has time pressure",
        "accessibility": "may have accessibility or mobility constraints",
        "cost_pressure": "feels financial pressure",
    }

    goal_phrases = _label_phrases(goals, goal_map)
    constraint_phrases = _label_phrases(
        _dedupe_preserve_order(soft_constraints + hard_constraints),
        constraint_map,
    )
    summary_parts: List[str] = []
    if goal_phrases:
        summary_parts.append("The user " + ", ".join(goal_phrases))
    if constraint_phrases:
        summary_parts.append("They also " + ", ".join(constraint_phrases))
    if not summary_parts and extracted.get("free_text_summary"):
        return str(extracted.get("free_text_summary", "")).strip()
    return ". ".join(part.rstrip(".") for part in summary_parts).strip()


def _summary_needs_rewrite(summary: str) -> bool:
    """Detect weak or boilerplate understanding summaries."""

    normalized = _normalize_text_for_matching(summary)
    if not normalized:
        return True
    weak_markers = (
        "not explicitly clear",
        "not clear",
        "however the details",
        "preferences and constraints are not explicitly clear",
    )
    return any(marker in normalized for marker in weak_markers)


def _filter_ambiguities(
    ambiguities: List[Any],
    extracted: Dict[str, Any],
    structured_profile: Dict[str, Any],
) -> List[str]:
    """Remove ambiguities that are already resolved by free text or form input."""

    goals = extracted.get("goals", []) if isinstance(extracted.get("goals"), list) else []
    soft_constraints = extracted.get("soft_constraints", []) if isinstance(extracted.get("soft_constraints"), list) else []
    filtered: List[str] = []
    for item in ambiguities:
        text = str(item).strip()
        normalized = _normalize_text_for_matching(text)
        if not normalized:
            continue
        if "unrealistic" in normalized and (
            "small_changes" in goals or structured_profile.get("openness_to_change") is not None
        ):
            continue
        if "comfort" in normalized and (
            "comfort" in goals or structured_profile.get("comfort_preference") is not None
        ):
            continue
        if "budget" in normalized and (
            "save_money" in goals or structured_profile.get("budget_sensitivity") is not None
        ):
            continue
        if "transport" in normalized and "no_public_transport" in soft_constraints:
            continue
        filtered.append(text)
    return _dedupe_preserve_order(filtered)


def _filter_clarification_hints(
    hints: List[Any],
    extracted: Dict[str, Any],
    structured_profile: Dict[str, Any],
) -> List[str]:
    """Drop clarification hints for facts already supplied by the form or parsed text."""

    normalized_profile = dict(structured_profile)
    normalized_profile.update(extracted)
    filtered: List[str] = []
    for item in hints:
        text = str(item).strip()
        normalized = _normalize_text_for_matching(text)
        if not normalized:
            continue
        if "city" in normalized and normalized_profile.get("location"):
            continue
        if "transport mode" in normalized and normalized_profile.get("transport"):
            continue
        if "streaming" in normalized and normalized_profile.get("streaming"):
            continue
        filtered.append(text)
    return _dedupe_preserve_order(filtered)


def llm_parse_user_input(
    free_text: str,
    structured_profile: Dict[str, Any] | None = None,
    text_context: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Use the local LLM to infer a structured profile from free text."""

    structured_profile = structured_profile or {}
    text_context = text_context or _build_text_understanding_context(free_text)
    if not free_text.strip():
        return {"success": False}

    prompt = f"""
You extract a sustainability user profile from free text.
Return strict JSON only with:
- extracted_fields: object
- missing_fields: array of strings
- clarification_hints: array of strings
- confidence: float between 0 and 1

Allowed extracted_fields keys:
transport, location, commute_distance_km, streaming, energy_use, mobility_aid,
budget_sensitivity, comfort_preference, openness_to_change, preferred_notification_style,
goals, hard_constraints, soft_constraints, lifestyle_notes, preference_notes, ignored_free_text, free_text_summary

Canonical value rules:
- transport must be one of: car, public_transport, bike, walking
- streaming must be one of: 4k, hd, sd
- energy_use must be one of: high, medium, low
- budget_sensitivity must be one of: high, medium, low
- comfort_preference must be one of: high, medium, low
- openness_to_change must be one of: high, medium, low
- preferred_notification_style should be one of: gentle, direct, neutral

Use conservative inference. Do not invent unsupported facts.
Ignore absurd, irrelevant, or non-sustainability content instead of forcing it into the schema.
The raw text may contain typos, missing punctuation, shorthand, mixed English/French phrasing, or elongated spelling.
Use the preprocessed view as a clue to recover likely meaning, but only extract facts that are still supported by the raw text.

Existing structured profile:
{json.dumps(structured_profile, indent=2)}

Free text:
{free_text}

Preprocessed text analysis:
{json.dumps(text_context, indent=2)}
""".strip()
    try:
        result = _call_ollama_generic(prompt)
        extracted = result.get("extracted_fields", {})
        if not isinstance(extracted, dict):
            return {"success": False}
        return {
            "success": True,
            "extracted_fields": extracted,
            "missing_fields": result.get("missing_fields", []),
            "clarification_hints": result.get("clarification_hints", []),
            "confidence": _clamp_unit_interval(result.get("confidence", 0.75)),
        }
    except Exception:
        return {"success": False}


def llm_understand_user_input(
    free_text: str,
    structured_profile: Dict[str, Any] | None = None,
    text_context: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Use the LLM as the primary semantic interpreter for the user's raw text."""

    structured_profile = structured_profile or {}
    text_context = text_context or _build_text_understanding_context(free_text)
    if not free_text.strip():
        return {"success": False}

    prompt = f"""
You are the input-understanding brain of a sustainability assistant.
Your job is to read raw user text plus optional structured fields and decide:
- which information is relevant
- which facts are explicit
- which preferences and constraints matter
- what is ambiguous
- what should be ignored as irrelevant or absurd

Return strict JSON only with:
- extracted_fields: object
- missing_fields: array of strings
- clarification_hints: array of strings
- ambiguities: array of strings
- ignored_content: array of strings
- understanding_summary: string
- confidence: float between 0 and 1

Allowed extracted_fields keys:
transport, location, commute_distance_km, streaming, energy_use, mobility_aid,
budget_sensitivity, comfort_preference, openness_to_change, preferred_notification_style,
goals, hard_constraints, soft_constraints, lifestyle_notes, preference_notes, ignored_free_text, free_text_summary,
transit_availability_override, bike_availability_override

Canonical value rules:
- transport must be one of: car, public_transport, bike, walking
- streaming must be one of: 4k, hd, sd
- energy_use must be one of: high, medium, low
- budget_sensitivity must be one of: high, medium, low
- comfort_preference must be one of: high, medium, low
- openness_to_change must be one of: high, medium, low
- preferred_notification_style should be one of: gentle, direct, neutral

Rules:
- Do not invent unsupported facts.
- Prefer semantic interpretation over keyword matching.
- If some content is playful, irrelevant, or absurd, place it in ignored_content.
- If the text is ambiguous, say so in ambiguities instead of pretending certainty.
- Structured fields are explicit user-provided anchors, but you should still analyze the raw text.
- The raw text may contain typos, missing punctuation, shorthand, mixed language, transliterated local phrasing, or elongated spelling.
- Use the preprocessed text analysis as a clue for recovering meaning from noisy text, but do not treat it as guaranteed truth.

Structured fields:
{json.dumps(structured_profile, indent=2)}

Raw user text:
{free_text}

Preprocessed text analysis:
{json.dumps(text_context, indent=2)}
""".strip()
    schema = """
- extracted_fields: object
- missing_fields: array of strings
- clarification_hints: array of strings
- ambiguities: array of strings
- ignored_content: array of strings
- understanding_summary: string
- confidence: number between 0 and 1
""".strip()
    try:
        result = _call_ollama_object_with_repair(
            prompt,
            validator=lambda item: isinstance(item, dict) and isinstance(item.get("extracted_fields", {}), dict),
            schema_instructions=schema,
            model=OLLAMA_AGENT_MODEL,
        )
        extracted = result.get("extracted_fields", {})
        if not isinstance(extracted, dict):
            return {"success": False}
        return {
            "success": True,
            "extracted_fields": extracted,
            "missing_fields": result.get("missing_fields", []),
            "clarification_hints": result.get("clarification_hints", []),
            "ambiguities": result.get("ambiguities", []),
            "ignored_content": result.get("ignored_content", []),
            "understanding_summary": str(result.get("understanding_summary", "")).strip(),
            "confidence": _clamp_unit_interval(result.get("confidence", 0.8)),
        }
    except Exception:
        return {"success": False}


def get_knowledge_chunks(
    context: str,
    profile: Dict[str, Any] | None = None,
    top_k: int = 4,
) -> Dict[str, Any]:
    """Return structured retrieved knowledge plus compact source labels."""

    profile = profile or {}
    return retrieve_knowledge(context=context, profile=profile, top_k=top_k)


def get_public_web_summary(topic: str) -> Dict[str, Any]:
    """Fetch a short public summary from Wikipedia with graceful fallback."""

    safe_topic = topic.strip() or "sustainability"
    try:
        query = parse.quote(safe_topic)
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{query}"
        req = request.Request(
            url,
            headers={"User-Agent": "agentic-sustainability-assistant/1.0"},
            method="GET",
        )
        with request.urlopen(req, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return {
            "topic": safe_topic,
            "summary": payload.get("extract", ""),
            "source": "wikipedia",
            "fallback_used": False,
        }
    except Exception:
        fallback = {
            "mobility": "Sustainable mobility usually prioritizes public transport, active travel, and realistic partial shifts away from solo car use.",
            "digital": "Digital sustainability often focuses on reducing unnecessary data transfer, extending device life, and lowering energy-intensive usage when practical.",
            "energy": "Household energy sustainability often starts with efficient heating and cooling, standby reduction, and appliance efficiency.",
        }
        return {
            "topic": safe_topic,
            "summary": fallback.get(safe_topic.lower(), "Curated sustainability summary unavailable online, using local fallback guidance."),
            "source": "local_fallback",
            "fallback_used": True,
        }


def estimate_co2_savings(
    activity_change: str,
    profile: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Estimate rough CO2 savings with transparent assumptions."""

    profile = profile or {}
    activity = _canonicalize_activity(activity_change)
    commute_distance = max(1, int(profile.get("commute_distance_km", 8) or 8))
    weekly_factor = {
        "public_transport": 7.5,
        "bike": 9.0,
        "walking": 8.5,
        "carpool": 4.5,
        "trip_consolidation": 3.2,
        "switch_to_hd_streaming": 1.1,
        "reduce_energy_consumption": 5.3,
        "use_renewable_energy": 6.8,
    }.get(activity, 2.0)
    estimated = round((weekly_factor * commute_distance) / 10, 2)
    return {
        "activity_change": activity,
        "estimated_co2_savings_kg_per_week": estimated,
        "assumptions": [
            "Estimate is rule-based for academic explainability.",
            f"Commute distance assumed at {commute_distance} km when mobility-related.",
            "Digital and home energy estimates reflect typical household usage changes.",
        ],
    }


def estimate_cost_impact(
    activity_change: str,
    profile: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Estimate budget tradeoffs for a recommended change."""

    profile = profile or {}
    activity = _canonicalize_activity(activity_change)
    impact_map = {
        "public_transport": {"monthly_cost_delta": -20, "comfort_delta": -0.1},
        "bike": {"monthly_cost_delta": -35, "comfort_delta": -0.2},
        "walking": {"monthly_cost_delta": -40, "comfort_delta": -0.25},
        "carpool": {"monthly_cost_delta": -18, "comfort_delta": -0.05},
        "trip_consolidation": {"monthly_cost_delta": -12, "comfort_delta": -0.08},
        "switch_to_hd_streaming": {"monthly_cost_delta": 0, "comfort_delta": -0.04},
        "reduce_energy_consumption": {"monthly_cost_delta": -15, "comfort_delta": -0.06},
        "use_renewable_energy": {"monthly_cost_delta": 8, "comfort_delta": 0.03},
    }
    impact = impact_map.get(activity, {"monthly_cost_delta": 0, "comfort_delta": 0.0})
    return {
        "activity_change": activity,
        "estimated_monthly_cost_delta": impact["monthly_cost_delta"],
        "comfort_delta": impact["comfort_delta"],
        "budget_sensitivity": profile.get("budget_sensitivity", "medium"),
        "summary": (
            "Likely saves money."
            if impact["monthly_cost_delta"] < 0
            else "May slightly increase cost."
            if impact["monthly_cost_delta"] > 0
            else "Likely cost-neutral."
        ),
    }


def assess_ethics(
    recommendation: Dict[str, Any],
    profile: Dict[str, Any] | None = None,
    context: str | None = None,
) -> Dict[str, Any]:
    """Perform a more explicit ethical assessment than the legacy policy check."""

    profile = profile or {}
    llm_review = llm_assess_ethics(recommendation, profile, context or "general")
    if llm_review.get("success"):
        reviewed = {
            "approved": llm_review.get("approved", True),
            "severity": int(llm_review.get("severity", 0)),
            "issues": llm_review.get("issues", []),
            "ethical_analysis": llm_review.get("ethical_analysis", ""),
            "analysis_mode": "llm",
        }
        _apply_mobility_regression_guard(reviewed, recommendation, profile, context or "general")
        return reviewed

    issues: List[str] = []
    text = recommendation.get("recommendation", "").lower()
    reasoning = recommendation.get("reasoning", "").lower()
    activity = recommendation.get("activity", "")
    severity = 0

    if any(token in text for token in ("must", "have to", "stop immediately")):
        issues.append("Potentially coercive wording reduces user autonomy.")
        severity = max(severity, 1)

    if profile.get("mobility_aid") and activity in {"bike", "walking"}:
        issues.append("Recommendation may be inaccessible for a user with mobility constraints.")
        severity = max(severity, 2)

    if context == "mobility":
        weather = recommendation.get("external_data", {}).get("weather", {}).get("condition")
        transport_data = recommendation.get("external_data", {}).get("transport", {})
        if weather == "rain" and activity == "bike":
            issues.append("Biking in rainy conditions is unrealistic for many users.")
            severity = max(severity, 2)
        if not transport_data.get("public_transport_available", True) and activity == "public_transport":
            issues.append("The recommendation suggests public transport even though the user's context says it is unavailable.")
            severity = max(severity, 2)

    if not reasoning.strip():
        issues.append("Recommendation is not sufficiently explained.")
        severity = max(severity, 1)

    if recommendation.get("context_alignment_score", 1.0) < 0.55:
        issues.append("Recommendation leaks into the wrong sustainability domain.")
        severity = max(severity, 1)

    approved = severity == 0
    analysis = (
        "No major ethical concerns detected."
        if approved
        else " ".join(issues)
    )
    return {
        "approved": approved,
        "severity": severity,
        "issues": issues,
        "ethical_analysis": analysis,
        "analysis_mode": "rules",
    }


def _apply_mobility_regression_guard(
    ethics: Dict[str, Any],
    recommendation: Dict[str, Any],
    profile: Dict[str, Any],
    context: str,
) -> None:
    """Flag mobility recommendations that regress users away from already sustainable travel without justification."""

    if context != "mobility":
        return
    current_transport = str(profile.get("transport", "")).strip().lower()
    if current_transport not in {"bike", "walking"}:
        return
    if profile.get("mobility_aid"):
        return

    weather = str(recommendation.get("external_data", {}).get("weather", {}).get("condition", "clear")).strip().lower()
    if _weather_limits_active_travel(weather):
        return

    activity = _known_activity(recommendation.get("activity", ""))
    if activity in {current_transport, "walking" if current_transport == "bike" else "bike"}:
        return

    issue = "The recommendation shifts the user away from an already low-emission mobility habit without a strong practical justification."
    issues = ethics.get("issues", [])
    if not isinstance(issues, list):
        issues = []
    if issue not in issues:
        issues.append(issue)
    ethics["issues"] = issues
    ethics["severity"] = max(int(ethics.get("severity", 0)), 1)
    ethics["approved"] = ethics["severity"] == 0
    analysis = str(ethics.get("ethical_analysis", "")).strip()
    if issue not in analysis:
        ethics["ethical_analysis"] = (analysis + " " + issue).strip()


def llm_assess_ethics(
    recommendation: Dict[str, Any],
    profile: Dict[str, Any],
    context: str,
    understood_input: Dict[str, Any] | None = None,
    chosen_evidence: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Use the LLM to critique a recommendation from an ethics perspective."""

    understood_input = understood_input or {}
    chosen_evidence = chosen_evidence or {}
    prompt = f"""
You are an ethical sustainability reviewer.
Review the recommendation for:
- manipulation or coercion
- accessibility issues
- unrealistic advice
- bias or disproportionality
- autonomy restriction
- weak explanation
- context/domain leakage

Return strict JSON only with:
- approved: boolean
- severity: integer 0, 1, or 2
- issues: array of strings
- ethical_analysis: string

User profile:
{json.dumps(profile, indent=2)}

Context:
{context}

Recommendation:
{json.dumps(recommendation, indent=2)}

Understood input:
{json.dumps(understood_input, indent=2)}

Chosen evidence:
{json.dumps(chosen_evidence, indent=2)}
""".strip()
    schema = """
- approved: boolean
- severity: integer 0, 1, or 2
- issues: array of strings
- ethical_analysis: string
""".strip()
    try:
        result = _call_ollama_object_with_repair(
            prompt,
            validator=lambda item: isinstance(item, dict)
            and isinstance(item.get("approved"), bool)
            and str(item.get("severity", "")).strip() != "",
            schema_instructions=schema,
            model=OLLAMA_AGENT_MODEL,
        )
        issues = result.get("issues", [])
        if not isinstance(issues, list):
            issues = []
        return {
            "success": True,
            "approved": bool(result.get("approved", False)),
            "severity": max(0, min(2, int(result.get("severity", 1)))),
            "issues": [str(item) for item in issues],
            "ethical_analysis": str(result.get("ethical_analysis", "")).strip(),
        }
    except Exception:
        return {"success": False}


def revise_recommendation(
    recommendation: Dict[str, Any],
    ethical_feedback: Dict[str, Any],
    profile: Dict[str, Any] | None = None,
    context: str = "general",
) -> Dict[str, Any]:
    """Revise a recommendation using deterministic safe corrections."""

    profile = profile or {}
    revised = dict(recommendation)
    text = recommendation.get("recommendation", "")
    revised["recommendation"] = (
        text.replace("must", "could").replace("have to", "can consider")
        if text
        else text
    )
    if "reasoning" not in revised:
        revised["reasoning"] = recommendation.get("reasoning", "")
    if "environmental_benefit" not in revised:
        revised["environmental_benefit"] = recommendation.get("environmental_benefit", "")
    if "activity" not in revised:
        revised["activity"] = _known_activity(recommendation.get("activity", ""))
    revised["co2_estimate"] = recommendation.get(
        "co2_estimate",
        estimate_co2_savings(revised.get("activity", ""), profile=profile),
    )
    revised["cost_estimate"] = recommendation.get(
        "cost_estimate",
        estimate_cost_impact(revised.get("activity", ""), profile=profile),
    )

    if profile.get("mobility_aid") and revised.get("activity") in {"bike", "walking"}:
        revised["activity"] = "public_transport"
        revised["recommendation"] = "Consider public transport or a shared ride for the most difficult parts of the trip."
        revised["environmental_benefit"] = "Reduces emissions while remaining more accessible and realistic."

    if context == "mobility":
        weather = recommendation.get("external_data", {}).get("weather", {}).get("condition")
        transport_data = recommendation.get("external_data", {}).get("transport", {})
        if weather == "rain" and revised.get("activity") == "bike":
            revised["activity"] = "public_transport"
            revised["recommendation"] = "Use public transport or carpool today instead of biking in the rain."
            revised["environmental_benefit"] = "Keeps the advice practical while still reducing single-occupancy car use."
        if not transport_data.get("public_transport_available", True) and revised.get("activity") == "public_transport":
            revised["activity"] = "carpool"
            revised["recommendation"] = "Since public transport is not available right now, consider carpooling or combining essential trips instead of driving alone."
            revised["environmental_benefit"] = "Reduces single-occupancy driving when public transport is unavailable."
            revised["co2_estimate"] = estimate_co2_savings("carpool", profile=profile)
            revised["cost_estimate"] = estimate_cost_impact("carpool", profile=profile)

    revised["ethical_revision"] = True
    revised["ethical_feedback"] = ethical_feedback
    return revised


def get_user_memory(user_id: str = "default_user", limit: int = 5) -> Dict[str, Any]:
    """Return recent recommendation history for a user."""

    base_dir = Path(__file__).resolve().parent.parent
    memory_path = base_dir / "logs" / "user_memory.json"
    if not memory_path.exists():
        return {"user_id": user_id, "items": []}

    records = json.loads(memory_path.read_text(encoding="utf-8"))
    items = [item for item in records if item.get("user_id") == user_id]
    return {
        "user_id": user_id,
        "items": items[-limit:],
        "recent_activities": [item.get("activity") for item in items[-limit:] if item.get("activity")],
    }


def retrieve_user_memory(user_id: str = "default_user", limit: int = 5) -> Dict[str, Any]:
    """Alias for user-memory retrieval to keep tool naming explicit."""

    return get_user_memory(user_id=user_id, limit=limit)


def store_user_memory(
    user_id: str,
    recommendation: Dict[str, Any],
    accepted: bool | None = None,
    context: str | None = None,
    profile: Dict[str, Any] | None = None,
    confidence: float | None = None,
    outcome_summary: str | None = None,
) -> Dict[str, Any]:
    """Persist long-term recommendation memory for continuity across sessions."""

    base_dir = Path(__file__).resolve().parent.parent
    logs_dir = base_dir / "logs"
    logs_dir.mkdir(exist_ok=True)
    memory_path = logs_dir / "user_memory.json"
    if memory_path.exists():
        records = json.loads(memory_path.read_text(encoding="utf-8"))
    else:
        records = []
    records.append(
        {
            "timestamp": datetime.datetime.now().isoformat(),
            "user_id": user_id,
            "context": context,
            "activity": recommendation.get("activity"),
            "recommendation": recommendation.get("recommendation"),
            "recommendation_snapshot": recommendation,
            "accepted": accepted,
            "confidence": confidence if confidence is not None else recommendation.get("confidence_score"),
            "outcome_summary": outcome_summary,
            "profile_snapshot": profile or {},
        }
    )
    memory_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return {"stored": True, "count": len(records)}


def adapt_recommendation_with_memory(
    recommendation: Dict[str, Any],
    user_memory: Dict[str, Any],
    profile: Dict[str, Any] | None = None,
    context: str = "general",
) -> Dict[str, Any]:
    """Reduce repetition by nudging toward a related but different action."""

    profile = profile or {}
    recent_activities = set(user_memory.get("recent_activities", []))
    current_activity = _known_activity(recommendation.get("activity", ""))
    if current_activity not in recent_activities:
        updated = dict(recommendation)
        updated["memory_adjusted"] = False
        return updated

    alternatives_by_context = {
        "mobility": ["carpool", "trip_consolidation", "public_transport", "bike"],
        "digital": ["switch_to_hd_streaming"],
        "energy": ["reduce_energy_consumption", "use_renewable_energy"],
        "general": ["reduce_energy_consumption"],
    }
    updated = dict(recommendation)
    for candidate in alternatives_by_context.get(context, alternatives_by_context["general"]):
        if candidate not in recent_activities:
            updated["activity"] = candidate
            if context == "mobility" and candidate == "carpool":
                updated["recommendation"] = "If you already tried public transport recently, consider arranging a carpool for the next essential trip."
                updated["environmental_benefit"] = "Reduces single-occupancy vehicle use while keeping the change realistic."
            elif context == "mobility" and candidate == "trip_consolidation":
                updated["recommendation"] = "If changing transport mode feels repetitive, combine errands into fewer trips this week."
                updated["environmental_benefit"] = "Cuts total distance travelled and reduces fuel use."
            elif context == "energy" and candidate == "use_renewable_energy":
                updated["recommendation"] = "Since similar energy-saving advice was given recently, consider switching part of your household supply to renewable electricity if available."
                updated["environmental_benefit"] = "Lowers the carbon intensity of household electricity use."
            updated["sustainability_score"] = compute_sustainability_score(candidate)
            updated["co2_estimate"] = estimate_co2_savings(candidate, profile=profile)
            updated["cost_estimate"] = estimate_cost_impact(candidate, profile=profile)
            updated["memory_adjusted"] = True
            updated["reasoning"] = (
                f"{updated.get('reasoning', '')} Recent memory showed repeated advice, so the recommendation was diversified."
            ).strip()
            return updated

    updated["memory_adjusted"] = False
    return updated


def call_llm_json(prompt: str) -> Dict[str, Any]:
    """Backward-compatible wrapper for agent-control JSON output."""

    return call_agent_control_json(prompt)


def call_agent_control_json(prompt: str) -> Dict[str, Any]:
    """Return a validated planning step for the agent ReAct loop."""

    schema = """
- thought: string
- observation_summary: string
- missing_information: array of strings
- decision: string
- tool_calls: array of objects with:
  - name: string
  - arguments: object
- final: object or null
- confidence: number between 0 and 1

Rules:
- Return JSON only.
- Each step must do exactly one thing:
  - request tools with final = null
  - finalize with tool_calls = []
""".strip()
    result = _call_ollama_object_with_repair(
        prompt,
        validator=validate_agent_control_output,
        schema_instructions=schema,
        model=OLLAMA_AGENT_MODEL,
    )
    return normalize_agent_control_output(result)


def llm_generate_explanation(
    recommendation: Dict[str, Any],
    ethics: Dict[str, Any],
    footprint: Dict[str, Any],
    tool_names: List[str] | None = None,
    understood_input: Dict[str, Any] | None = None,
    chosen_evidence: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Use the LLM to write user-facing explanation and technical trace."""

    tool_names = tool_names or []
    understood_input = understood_input or {}
    chosen_evidence = chosen_evidence or {}
    prompt = f"""
You are an explainability agent for a sustainability assistant.
Write:
1. a concise, user-friendly explanation that is persuasive but not manipulative
2. a technical trace suitable for a project jury
3. a short justification

Return strict JSON only with:
- user_explanation
- technical_trace
- justification
- confidence

Recommendation:
{json.dumps(recommendation, indent=2)}

Ethics:
{json.dumps(ethics, indent=2)}

Footprint:
{json.dumps(footprint, indent=2)}

Tools used:
{json.dumps(tool_names, indent=2)}

Understood input:
{json.dumps(understood_input, indent=2)}

Chosen evidence:
{json.dumps(chosen_evidence, indent=2)}

Important:
- Do not copy the recommendation sentence verbatim.
- The user explanation must explain why the advice fits the user's situation, constraints, and context.
- Keep the explanation distinct from the recommendation text itself.
""".strip()
    schema = """
- user_explanation: string
- technical_trace: string
- justification: string
- confidence: number between 0 and 1
""".strip()
    try:
        result = _call_ollama_object_with_repair(
            prompt,
            validator=lambda item: isinstance(item, dict) and bool(str(item.get("user_explanation", "")).strip()),
            schema_instructions=schema,
            model=OLLAMA_AGENT_MODEL,
        )
        return {
            "success": True,
            "user_explanation": str(result.get("user_explanation", "")).strip(),
            "technical_trace": str(result.get("technical_trace", "")).strip(),
            "justification": str(result.get("justification", "")).strip(),
            "confidence": _clamp_unit_interval(result.get("confidence", 0.8)),
        }
    except Exception:
        return {"success": False}
