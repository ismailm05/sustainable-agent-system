"""Tests for external-tool normalization without live network calls."""

from mcp_server.toolkit import external


def test_resolve_location_uses_openweather_shape(monkeypatch) -> None:
    monkeypatch.setattr(external, "OPENWEATHER_API_KEY", "demo-key")

    def fake_request_json(url: str, **kwargs):
        del kwargs
        assert "api.openweathermap.org/geo/1.0/direct" in url
        return [{"name": "Paris", "lat": 48.8566, "lon": 2.3522, "country": "FR", "state": "Ile-de-France"}]

    monkeypatch.setattr(external, "_request_json", fake_request_json)
    result = external.resolve_location("Paris")

    assert result["resolved_name"] == "Paris"
    assert result["country"] == "FR"
    assert result["citation"]["source"] == "OpenWeather Geocoding API"
    assert "demo-key" not in result["citation"]["url"]


def test_fetch_weather_normalizes_openweather_payload(monkeypatch) -> None:
    monkeypatch.setattr(external, "OPENWEATHER_API_KEY", "demo-key")

    def fake_request_json(url: str, **kwargs):
        del kwargs
        assert "api.openweathermap.org/data/2.5/weather" in url
        return {
            "weather": [{"main": "Clear", "description": "clear sky"}],
            "main": {"temp": 25.0, "feels_like": 24.5, "humidity": 40},
            "wind": {"speed": 3.5},
        }

    monkeypatch.setattr(external, "_request_json", fake_request_json)
    result = external.fetch_weather(36.8, 10.1)

    assert result["condition"] == "Clear"
    assert result["temperature_c"] == 25.0
    assert result["citation"]["source"] == "OpenWeather Current Weather API"
    assert "demo-key" not in result["citation"]["url"]


def test_fetch_news_briefs_retries_with_broader_query_when_empty(monkeypatch) -> None:
    monkeypatch.setattr(external, "NEWSAPI_API_KEY", "demo-key")
    calls = []

    def fake_request_json(url: str, **kwargs):
        del kwargs
        calls.append(url)
        if len(calls) == 1:
            return {"articles": []}
        return {
            "articles": [
                {
                    "title": "Traffic disruption affects Tunis mobility",
                    "description": "Congestion and fuel prices are affecting commuters.",
                    "url": "https://example.com/news",
                    "publishedAt": "2026-04-27T10:00:00Z",
                    "source": {"name": "Example News"},
                }
            ]
        }

    monkeypatch.setattr(external, "_request_json", fake_request_json)
    result = external.fetch_news_briefs(
        "transport mobility traffic transit dislike for public transport Tunis",
        page_size=4,
    )

    assert len(calls) == 2
    assert result["original_query"] != result["query"]
    assert result["articles"][0]["source_name"] == "Example News"
    assert "demo-key" not in result["citation"]["url"]
