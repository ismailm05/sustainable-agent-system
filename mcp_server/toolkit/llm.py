"""LLM helpers for profile interpretation and decision synthesis."""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict
from urllib import error, request


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


class LLMRequestError(RuntimeError):
    """Raised when the local LLM endpoint cannot complete a request."""


class LLMTimeoutError(LLMRequestError):
    """Raised when the local LLM endpoint takes too long to respond."""


OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")
OLLAMA_AGENT_MODEL = os.getenv("OLLAMA_AGENT_MODEL", OLLAMA_MODEL)
OLLAMA_TIMEOUT_SECONDS = _env_float("OLLAMA_TIMEOUT_SECONDS", _env_float("OLLAMA_TIMEOUT", 90.0))
OLLAMA_JSON_MODE = os.getenv("OLLAMA_JSON_MODE", "true").strip().lower() not in {"0", "false", "no", "off"}


def _extract_json_object(text: Any) -> Dict[str, Any]:
    if isinstance(text, dict):
        return dict(text)
    raw = str(text or "").strip()
    if not raw:
        raise ValueError("Empty JSON payload.")
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found.")
    return json.loads(raw[start : end + 1])


def _parse_ollama_response(raw_response: Dict[str, Any]) -> Dict[str, Any]:
    return _extract_json_object(raw_response.get("response", ""))


def _request_ollama(prompt: str, *, model: str) -> Dict[str, Any]:
    request_payload: Dict[str, Any] = {"model": model, "prompt": prompt, "stream": False}
    if OLLAMA_JSON_MODE:
        request_payload["format"] = "json"
    payload = json.dumps(request_payload).encode("utf-8")
    req = request.Request(OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"})
    try:
        with request.urlopen(req, timeout=OLLAMA_TIMEOUT_SECONDS) as response:
            return json.loads(response.read().decode("utf-8"))
    except TimeoutError as exc:
        raise LLMTimeoutError(
            f"Ollama timed out after {OLLAMA_TIMEOUT_SECONDS:g}s while using model '{model}'. "
            "Start or warm up Ollama, use a smaller/faster model, or increase OLLAMA_TIMEOUT_SECONDS in .env."
        ) from exc
    except error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise LLMTimeoutError(
                f"Ollama timed out after {OLLAMA_TIMEOUT_SECONDS:g}s while using model '{model}'. "
                "Start or warm up Ollama, use a smaller/faster model, or increase OLLAMA_TIMEOUT_SECONDS in .env."
            ) from exc
        raise LLMRequestError(f"Could not reach Ollama at {OLLAMA_URL}: {exc}") from exc


def call_llm_json(
    prompt: str,
    *,
    validator: Callable[[Dict[str, Any]], bool] | None = None,
    model: str = OLLAMA_MODEL,
) -> Dict[str, Any]:
    result = _parse_ollama_response(_request_ollama(prompt, model=model))
    if validator is not None and not validator(result):
        raise ValueError("The model returned JSON but it did not match the expected schema.")
    return result


def _call_ollama_object_with_repair(
    prompt: str,
    *,
    validator: Callable[[Dict[str, Any]], bool],
    schema_instructions: str,
    model: str,
) -> Dict[str, Any]:
    try:
        result = call_llm_json(prompt, validator=validator, model=model)
        if validator(result):
            return result
    except LLMTimeoutError:
        return {}
    except Exception:
        pass
    repair_prompt = (
        prompt
        + "\n\nYour previous answer was invalid. Return ONLY one JSON object that satisfies this schema:\n"
        + schema_instructions
    )
    try:
        result = call_llm_json(repair_prompt, validator=validator, model=model)
        if validator(result):
            return result
    except LLMTimeoutError:
        return {}
    except Exception:
        pass
    return {}
