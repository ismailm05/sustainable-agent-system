"""LLM helpers for profile interpretation and decision synthesis."""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict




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

# OLLAMA_NUM_CTX no longer used cuz Groq handles context
# but kept for compatibility if switching back to Ollama
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "2048"))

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
    import requests
    import time
    groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not groq_api_key:
        raise LLMRequestError("Missing GROQ_API_KEY in .env")
    
    for attempt in range(3):  # try 3 times
        try:
            response = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {groq_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                },
                timeout=60,
            )
            if response.status_code == 429:
                wait = 30 * (attempt + 1)  # wait 30s, 60s, 90s
                print(f"Rate limited. Waiting {wait}s before retry...")
                time.sleep(wait)
                continue
            response.raise_for_status()
            text = response.json()["choices"][0]["message"]["content"]
            return {"response": text}
        except Exception as exc:
            if attempt == 2:  # last attempt
                raise LLMRequestError(f"Groq API error: {exc}") from exc
            time.sleep(30)
    raise LLMRequestError("Groq API failed after 3 attempts")
    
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
