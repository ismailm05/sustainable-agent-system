"""Real external API tools used by the evidence-grounded agent."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable
from urllib import parse, request

from .shared import utc_now_iso


OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "").strip()
OPENROUTESERVICE_API_KEY = os.getenv("OPENROUTESERVICE_API_KEY", "").strip()
ELECTRICITYMAPS_API_KEY = os.getenv("ELECTRICITYMAPS_API_KEY", "").strip()
NEWSAPI_API_KEY = os.getenv("NEWSAPI_API_KEY", "").strip()

OPENWEATHER_GEO_URL = "https://api.openweathermap.org/geo/1.0/direct"
OPENWEATHER_WEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"
OPENROUTESERVICE_URL = "https://api.openrouteservice.org/v2/directions"
ELECTRICITYMAPS_URL = "https://api.electricitymap.org/v3/carbon-intensity/latest"
NEWSAPI_URL = "https://newsapi.org/v2/everything"


def _request_json(
    url: str,
    *,
    method: str = "GET",
    payload: Dict[str, Any] | None = None,
    headers: Dict[str, str] | None = None,
) -> Dict[str, Any]:
    body = None
    request_headers = {"User-Agent": "PFA-SRI/2.0"}
    if headers:
        request_headers.update(headers)
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        request_headers.setdefault("Content-Type", "application/json")
    req = request.Request(url, data=body, headers=request_headers, method=method)
    with request.urlopen(req, timeout=12) as response:
        return json.loads(response.read().decode("utf-8"))


def _redact_url(url: str) -> str:
    parsed = parse.urlsplit(str(url or ""))
    query = parse.parse_qsl(parsed.query, keep_blank_values=True)
    sensitive = {"appid", "apikey", "apiKey", "auth-token"}
    redacted_query = [
        (key, "REDACTED" if key in sensitive or key.lower() in {item.lower() for item in sensitive} else value)
        for key, value in query
    ]
    return parse.urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path,
            parse.urlencode(redacted_query),
            parsed.fragment,
        )
    )


def _require_api_key(name: str, value: str) -> None:
    if not value:
        raise RuntimeError(f"Missing API key: set {name} in the environment.")


def resolve_location(query: str) -> Dict[str, Any]:
    _require_api_key("OPENWEATHER_API_KEY", OPENWEATHER_API_KEY)
    cleaned_query = str(query or "").strip()
    if not cleaned_query:
        raise RuntimeError("Location query is required.")
    params = parse.urlencode({"q": cleaned_query, "limit": 1, "appid": OPENWEATHER_API_KEY})
    url = f"{OPENWEATHER_GEO_URL}?{params}"
    payload = _request_json(url)
    if not isinstance(payload, list) or not payload:
        raise RuntimeError(f"No location match found for '{cleaned_query}'.")
    top = payload[0]
    resolved_name = str(top.get("name", cleaned_query)).strip() or cleaned_query
    country = str(top.get("country", "")).strip()
    state = str(top.get("state", "")).strip()
    label = ", ".join(part for part in (resolved_name, state, country) if part)
    citation = {
        "source": "OpenWeather Geocoding API",
        "url": _redact_url(url),
        "retrieved_at": utc_now_iso(),
        "title": label or resolved_name,
    }
    return {
        "query": cleaned_query,
        "resolved_name": resolved_name,
        "lat": float(top["lat"]),
        "lon": float(top["lon"]),
        "country": country,
        "state": state,
        "label": label or resolved_name,
        "citation": citation,
    }


def fetch_weather(lat: float, lon: float, units: str = "metric") -> Dict[str, Any]:
    _require_api_key("OPENWEATHER_API_KEY", OPENWEATHER_API_KEY)
    params = parse.urlencode({"lat": lat, "lon": lon, "units": units, "appid": OPENWEATHER_API_KEY})
    url = f"{OPENWEATHER_WEATHER_URL}?{params}"
    payload = _request_json(url)
    weather_items = payload.get("weather", []) if isinstance(payload.get("weather"), list) else []
    main = payload.get("main", {}) if isinstance(payload.get("main"), dict) else {}
    wind = payload.get("wind", {}) if isinstance(payload.get("wind"), dict) else {}
    return {
        "temperature_c": float(main.get("temp", 0.0) or 0.0),
        "feels_like_c": float(main.get("feels_like", 0.0) or 0.0),
        "humidity_pct": int(main.get("humidity", 0) or 0),
        "wind_speed_mps": float(wind.get("speed", 0.0) or 0.0),
        "condition": str((weather_items[0] if weather_items else {}).get("main", "")).strip(),
        "description": str((weather_items[0] if weather_items else {}).get("description", "")).strip(),
        "citation": {
            "source": "OpenWeather Current Weather API",
            "url": _redact_url(url),
            "retrieved_at": utc_now_iso(),
            "title": "Current local weather",
        },
    }


def fetch_route_options(
    origin_lat: float,
    origin_lon: float,
    destination_query: str,
    travel_modes: Iterable[str] | None = None,
) -> Dict[str, Any]:
    _require_api_key("OPENROUTESERVICE_API_KEY", OPENROUTESERVICE_API_KEY)
    destination = resolve_location(destination_query)
    modes = list(travel_modes or ("driving-car", "cycling-regular", "foot-walking"))
    options = []
    citations = []
    for mode in modes:
        url = f"{OPENROUTESERVICE_URL}/{mode}"
        payload = {
            "coordinates": [
                [float(origin_lon), float(origin_lat)],
                [float(destination["lon"]), float(destination["lat"])],
            ]
        }
        response = _request_json(
            url,
            method="POST",
            payload=payload,
            headers={"Authorization": OPENROUTESERVICE_API_KEY},
        )
        features = response.get("features", []) if isinstance(response.get("features"), list) else []
        if not features:
            continue
        summary = (((features[0] or {}).get("properties") or {}).get("summary") or {})
        distance_km = round(float(summary.get("distance", 0.0) or 0.0) / 1000.0, 2)
        duration_minutes = round(float(summary.get("duration", 0.0) or 0.0) / 60.0, 1)
        option = {
            "mode": mode,
            "distance_km": distance_km,
            "duration_minutes": duration_minutes,
        }
        citation = {
            "source": "openrouteservice Directions API",
            "url": url,
            "retrieved_at": utc_now_iso(),
            "title": f"Route option via {mode}",
        }
        option["citation"] = citation
        options.append(option)
        citations.append(citation)

    if not options:
        raise RuntimeError("No route options could be generated for the destination.")

    return {
        "destination": destination,
        "options": options,
        "citations": citations,
    }


def fetch_grid_carbon_intensity(lat: float, lon: float) -> Dict[str, Any]:
    _require_api_key("ELECTRICITYMAPS_API_KEY", ELECTRICITYMAPS_API_KEY)
    params = parse.urlencode({"lat": lat, "lon": lon})
    url = f"{ELECTRICITYMAPS_URL}?{params}"
    payload = _request_json(url, headers={"auth-token": ELECTRICITYMAPS_API_KEY})
    return {
        "zone": str(payload.get("zone", "")).strip(),
        "carbon_intensity_gco2eq_kwh": float(payload.get("carbonIntensity", 0.0) or 0.0),
        "renewable_percentage": float(payload.get("renewablePercentage", 0.0) or 0.0),
        "fossil_free_percentage": float(payload.get("fossilFreePercentage", 0.0) or 0.0),
        "citation": {
            "source": "Electricity Maps API",
            "url": _redact_url(url),
            "retrieved_at": utc_now_iso(),
            "title": "Grid carbon intensity",
        },
    }


def fetch_news_briefs(query: str, page_size: int = 5) -> Dict[str, Any]:
    _require_api_key("NEWSAPI_API_KEY", NEWSAPI_API_KEY)
    cleaned_query = str(query or "").strip()
    if not cleaned_query:
        raise RuntimeError("News search query is required.")
    requested_size = max(1, min(int(page_size), 10))
    url, payload = _fetch_news_payload(cleaned_query, requested_size)
    articles = payload.get("articles", []) if isinstance(payload.get("articles"), list) else []
    effective_query = cleaned_query
    if not articles:
        broader_query = _broaden_news_query(cleaned_query)
        if broader_query and broader_query != cleaned_query:
            fallback_url, fallback_payload = _fetch_news_payload(broader_query, requested_size)
            fallback_articles = (
                fallback_payload.get("articles", [])
                if isinstance(fallback_payload.get("articles"), list)
                else []
            )
            if fallback_articles:
                url = fallback_url
                payload = fallback_payload
                articles = fallback_articles
                effective_query = broader_query
    normalized = _normalize_news_articles(articles)
    return {
        "query": effective_query,
        "original_query": cleaned_query,
        "articles": normalized,
        "citation": {
            "source": "NewsAPI",
            "url": _redact_url(url),
            "retrieved_at": utc_now_iso(),
            "title": f"Recent news for {effective_query}",
        },
    }


def _fetch_news_payload(query: str, page_size: int) -> tuple[str, Dict[str, Any]]:
    params = parse.urlencode(
        {
            "q": query,
            "pageSize": page_size,
            "language": "en",
            "sortBy": "publishedAt",
            "apiKey": NEWSAPI_API_KEY,
        }
    )
    url = f"{NEWSAPI_URL}?{params}"
    return url, _request_json(url)


def _broaden_news_query(query: str) -> str:
    tokens = [
        token
        for token in str(query).replace("|", " ").split()
        if len(token) > 2
        and token.lower()
        not in {
            "dislike",
            "dont",
            "don't",
            "hate",
            "avoid",
            "ecological",
            "behavior",
        }
    ]
    priority = []
    for token in tokens:
        lowered = token.lower().strip(",.;:")
        if lowered not in priority:
            priority.append(lowered)
    return " ".join(priority[:7])


def _normalize_news_articles(articles: list[Dict[str, Any]]) -> list[Dict[str, str]]:
    normalized = []
    for article in articles:
        normalized.append(
            {
                "title": str(article.get("title", "")).strip(),
                "description": str(article.get("description", "")).strip(),
                "url": str(article.get("url", "")).strip(),
                "published_at": str(article.get("publishedAt", "")).strip(),
                "source_name": str((article.get("source") or {}).get("name", "")).strip(),
            }
        )
    return normalized
