"""Implementation tools used behind the MCP facade."""

from __future__ import annotations

import datetime
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List
from urllib import error, parse, request

from rag.retriever import SustainabilityRetriever


OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "mistral"
REQUIRED_LLM_KEYS = {
    "recommendation",
    "reasoning",
    "environmental_benefit",
    "confidence_score",
    "activity",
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
    "transport public": "public_transport",
    "bike": "bike",
    "biking": "bike",
    "cycling": "bike",
    "cycle": "bike",
    "walking": "bike",
    "carpool": "carpool",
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

    return {
        "transport": profile.get("transport", "car"),
        "location": str(profile.get("location", "Tunis")).strip() or "Tunis",
        "commute_distance_km": int(profile.get("commute_distance_km", 0)),
        "streaming": profile.get("streaming", "hd"),
        "energy_use": profile.get("energy_use", "medium"),
        "mobility_aid": bool(profile.get("mobility_aid", False)),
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


def retrieve_knowledge(query: str, top_k: int = 2) -> List[Dict[str, Any]]:
    """Retrieve the top-k relevant knowledge chunks for the query."""

    try:
        matches = _get_retriever().retrieve(query, top_k=top_k)
        return [
            {
                "id": item.document_id,
                "content": item.content,
                "distance": item.distance,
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
            }
        except Exception:
            pass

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
    }


def get_transport_options(location: str) -> Dict[str, Any]:
    """Simulate transport availability for a location."""

    location_key = location.lower()
    if "rural" in location_key:
        return {
            "location": location,
            "public_transport_available": False,
            "bike_friendly": False,
            "alternatives": ["carpool", "trip_consolidation"],
        }
    if "suburban" in location_key:
        return {
            "location": location,
            "public_transport_available": True,
            "bike_friendly": False,
            "alternatives": ["public_transport", "carpool"],
        }
    if "tunis" in location_key or "sfax" in location_key or "sousse" in location_key:
        return {
            "location": location,
            "public_transport_available": True,
            "bike_friendly": True,
            "alternatives": ["public_transport", "bike", "walking"],
        }
    return {
        "location": location,
        "public_transport_available": True,
        "bike_friendly": True,
        "alternatives": ["public_transport", "walking"],
    }


def collect_external_context(profile: Dict[str, Any], context: str) -> Dict[str, Any]:
    """Aggregate external tool outputs relevant to the recommendation."""

    location = profile.get("location", "Tunis")
    external_data = {
        "location": location,
        "weather": get_weather(location),
        "transport": get_transport_options(location),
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
6. Prefer practical and immediately actionable recommendations.
7. Ensure the recommendation respects user constraints and is not coercive.
8. For mobility only: use weather and local transport conditions to avoid unrealistic suggestions. If it is raining, avoid recommending biking as the main option. If public transport is unavailable, suggest realistic alternatives.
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
        normalized["activity"] = _canonicalize_activity(normalized["activity"])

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


def _call_ollama(prompt: str, *, response_format: str | None = "json") -> Dict[str, Any]:
    payload = {
        "model": OLLAMA_MODEL,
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
        raw_response = json.loads(response.read().decode("utf-8"))
    return _parse_ollama_response(raw_response)


def _call_ollama_with_retry(prompt: str) -> Dict[str, Any]:
    """Try structured generation first, then fall back to a looser retry before giving up."""

    try:
        return _call_ollama(prompt, response_format="json")
    except (ValueError, json.JSONDecodeError) as first_exc:
        LOGGER.info("Retrying Ollama without strict JSON mode after parse issue: %s", first_exc)
        return _call_ollama(prompt, response_format=None)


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


def generate_recommendation(
    profile: Dict[str, Any],
    context: str,
    knowledge: List[Dict[str, Any]] | None = None,
    external_data: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Generate a recommendation using RAG, external tools, and Ollama."""

    external_data = external_data or collect_external_context(profile, context)
    external_data = filter_external_data_by_context(context, external_data)
    knowledge = knowledge or retrieve_knowledge(
        _build_retrieval_query(profile, context, external_data),
        top_k=6,
    )
    knowledge = filter_knowledge_by_context(context, knowledge)
    prompt = _build_prompt(profile, context, knowledge, external_data)
    try:
        response = _call_ollama_with_retry(prompt)
    except (error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
        LOGGER.warning("Falling back after Ollama response error: %s", exc)
        response = _fallback_generation(profile, context, knowledge, external_data)

    if not validate_llm_output(response):
        LOGGER.warning("Falling back after invalid recommendation structure.")
        response = _fallback_generation(profile, context, knowledge, external_data)

    if _contains_irrelevant_domain_content(context, response):
        LOGGER.warning("Falling back after detecting irrelevant domain content for context '%s'.", context)
        response = _fallback_generation(profile, context, knowledge, external_data)

    response = _normalize_confidence_score(response)
    response["context_alignment_score"] = _compute_context_alignment_score(context, response)

    activity = response.get("activity", "")
    response["environmental_benefit"] = response.get(
        "environmental_benefit",
        "Reduced environmental impact through a more sustainable choice.",
    )
    response["expected_environmental_benefit"] = response["environmental_benefit"]
    response["knowledge_used"] = _knowledge_contents(knowledge, limit=len(knowledge))
    response["external_data"] = external_data
    response["sustainability_score"] = compute_sustainability_score(activity) if activity else 0.0
    return response


def get_knowledge(context: str, profile: Dict[str, Any] | None = None) -> str:
    """Return concise retrieved knowledge as a human-readable string."""

    profile = profile or {}
    external_data = collect_external_context(profile, context)
    query = _build_retrieval_query(profile, context, external_data)
    knowledge = filter_knowledge_by_context(context, retrieve_knowledge(query, top_k=6))
    return _format_knowledge_bullets(knowledge)


def policy_constraints(recommendation: Dict[str, Any]) -> Dict[str, str]:
    """Check a recommendation for basic ethical policy violations."""

    text = recommendation.get("recommendation", "")
    reasoning = recommendation.get("reasoning", "")
    if "must" in text.lower():
        return {"status": "warning", "reason": "Possible manipulation detected."}
    if not reasoning:
        return {"status": "warning", "reason": "Recommendation is missing an explanation."}
    return {"status": "ok"}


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
