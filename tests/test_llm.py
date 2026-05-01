"""Tests for local LLM request helpers."""

import pytest

from mcp_server.toolkit import llm


def test_request_ollama_raises_clear_timeout(monkeypatch) -> None:
    monkeypatch.setattr(llm, "OLLAMA_TIMEOUT_SECONDS", 1.0)

    def fake_urlopen(req, timeout):
        del req
        assert timeout == 1.0
        raise TimeoutError("timed out")

    monkeypatch.setattr(llm.request, "urlopen", fake_urlopen)

    with pytest.raises(llm.LLMTimeoutError) as exc_info:
        llm._request_ollama("{}", model="mistral")

    message = str(exc_info.value)
    assert "Ollama timed out after 1s" in message
    assert "OLLAMA_TIMEOUT_SECONDS" in message
