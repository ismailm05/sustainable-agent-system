"""Compatibility exports for the new evidence-grounded tool layer."""

from __future__ import annotations

from .toolkit.external import (
    ELECTRICITYMAPS_API_KEY,
    NEWSAPI_API_KEY,
    OPENROUTESERVICE_API_KEY,
    OPENWEATHER_API_KEY,
    fetch_grid_carbon_intensity,
    fetch_news_briefs,
    fetch_route_options,
    fetch_weather,
    resolve_location,
)
from .toolkit.llm import (
    LLMRequestError,
    LLMTimeoutError,
    OLLAMA_AGENT_MODEL,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_SECONDS,
    OLLAMA_URL,
    _call_ollama_object_with_repair,
    _parse_ollama_response,
    _request_ollama,
    call_llm_json,
)
from .toolkit.memory import (
    load_user_memory,
    load_user_profile,
    log_decision_run,
    log_evidence_record,
    save_user_profile,
    store_user_feedback,
)
from .toolkit.profile import (
    build_structured_parsed_input,
    compute_footprint,
    compute_sustainability_score,
    normalize_user_profile,
)
from .toolkit.retrieval import retrieve_trusted_documents
from services.explainability_service import build_decision_package
from services.recommendation_service import build_candidate_actions

__all__ = [
    "ELECTRICITYMAPS_API_KEY",
    "LLMRequestError",
    "LLMTimeoutError",
    "NEWSAPI_API_KEY",
    "OLLAMA_AGENT_MODEL",
    "OLLAMA_MODEL",
    "OLLAMA_TIMEOUT_SECONDS",
    "OLLAMA_URL",
    "OPENROUTESERVICE_API_KEY",
    "OPENWEATHER_API_KEY",
    "_call_ollama_object_with_repair",
    "_parse_ollama_response",
    "_request_ollama",
    "build_structured_parsed_input",
    "build_candidate_actions",
    "build_decision_package",
    "call_llm_json",
    "compute_footprint",
    "compute_sustainability_score",
    "fetch_grid_carbon_intensity",
    "fetch_news_briefs",
    "fetch_route_options",
    "fetch_weather",
    "load_user_memory",
    "load_user_profile",
    "log_decision_run",
    "log_evidence_record",
    "normalize_user_profile",
    "resolve_location",
    "retrieve_trusted_documents",
    "save_user_profile",
    "store_user_feedback",
]
