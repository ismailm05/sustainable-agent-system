"""Persistent memory and decision logging backed by Firebase Realtime Database."""

from __future__ import annotations

import re
from typing import Any, Dict

from .shared import ensure_list, get_db_reference, utc_now_iso


def load_user_profile(user_id: str = "default_user") -> Dict[str, Any]:
    try:
        profile = get_db_reference(f"users/{user_id}/profile").get() or {}
    except Exception as exc:
        return {
            "user_id": user_id,
            "profile": {},
            "firebase_available": False,
            "warning": str(exc),
        }
    if not isinstance(profile, dict):
        profile = {}
    return {
        "user_id": user_id,
        "profile": dict(profile),
        "firebase_available": True,
    }


def save_user_profile(user_id: str, profile: Dict[str, Any]) -> Dict[str, Any]:
    payload = {
        **dict(profile or {}),
        "user_id": user_id,
        "updated_at": utc_now_iso(),
    }
    try:
        get_db_reference(f"users/{user_id}/profile").set(payload)
        return {"stored": True, "firebase_available": True, "profile": payload}
    except Exception as exc:
        return {"stored": False, "firebase_available": False, "warning": str(exc), "profile": payload}


def load_user_memory(user_id: str = "default_user", limit: int = 8) -> Dict[str, Any]:
    try:
        profile_raw = get_db_reference(f"users/{user_id}/profile").get() or {}
        feedback_raw = get_db_reference(f"users/{user_id}/feedback").get() or {}
        sessions_raw = get_db_reference(f"users/{user_id}/sessions").get() or {}
    except Exception as exc:
        return {
            "user_id": user_id,
            "profile": {},
            "feedback": [],
            "recent_decisions": [],
            "rejected_actions": [],
            "successful_actions": [],
            "failure_keywords": [],
            "firebase_available": False,
            "warning": str(exc),
        }

    feedback_items = sorted(
        [dict(item) for item in feedback_raw.values() if isinstance(item, dict)],
        key=lambda item: str(item.get("created_at", "")),
        reverse=True,
    )[:limit]
    recent_sessions = sorted(
        [dict(item) for item in sessions_raw.values() if isinstance(item, dict)],
        key=lambda item: str(item.get("created_at", "")),
        reverse=True,
    )[:limit]

    rejected_actions: list[str] = []
    successful_actions: list[str] = []
    for item in feedback_items:
        if item.get("accepted") is False:
            rejected_actions.append(str(item.get("action_id", "")).strip())
        if item.get("accepted") is True:
            successful_actions.append(str(item.get("action_id", "")).strip())

    return {
        "user_id": user_id,
        "profile": dict(profile_raw) if isinstance(profile_raw, dict) else {},
        "feedback": feedback_items,
        "recent_decisions": recent_sessions,
        "rejected_actions": list(dict.fromkeys(item for item in rejected_actions if item)),
        "successful_actions": list(dict.fromkeys(item for item in successful_actions if item)),
        "failure_keywords": _derive_failure_keywords(feedback_items),
    }


def store_user_feedback(
    user_id: str,
    session_id: str,
    action_id: str,
    accepted: bool | None,
    difficulty_score: int | None,
    outcome_summary: str,
) -> Dict[str, Any]:
    payload = {
        "user_id": user_id,
        "session_id": session_id,
        "action_id": action_id,
        "accepted": accepted,
        "difficulty_score": difficulty_score,
        "outcome_summary": outcome_summary.strip(),
        "created_at": utc_now_iso(),
    }
    try:
        get_db_reference(f"users/{user_id}/feedback").push(payload)
        return {"stored": True, "firebase_available": True}
    except Exception as exc:
        return {"stored": False, "firebase_available": False, "warning": str(exc)}


def log_decision_run(
    session_id: str,
    user_id: str,
    context: str,
    raw_input: str,
    profile: Dict[str, Any],
    parsed_input: Dict[str, Any],
    decision_package: Dict[str, Any],
) -> Dict[str, Any]:
    payload = {
        "session_id": session_id,
        "user_id": user_id,
        "context": context,
        "raw_input": raw_input,
        "profile": profile,
        "parsed_input": parsed_input,
        "decision_package": decision_package,
        "created_at": utc_now_iso(),
    }
    try:
        get_db_reference(f"sessions/{session_id}").set(payload)
        get_db_reference(f"users/{user_id}/sessions/{session_id}").set(
            {
                "session_id": session_id,
                "context": context,
                "created_at": payload["created_at"],
                "best_action_id": str((decision_package.get("best_action") or {}).get("id", "")).strip(),
                "best_action_title": str((decision_package.get("best_action") or {}).get("title", "")).strip(),
            }
        )
        return {"logged": True, "firebase_available": True}
    except Exception as exc:
        return {"logged": False, "firebase_available": False, "warning": str(exc)}


def log_evidence_record(
    session_id: str,
    tool_name: str,
    source_name: str,
    source_url: str,
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    try:
        get_db_reference(f"sessions/{session_id}/evidence").push(
            {
                "tool_name": tool_name,
                "source_name": source_name,
                "source_url": source_url,
                "payload": payload,
                "retrieved_at": utc_now_iso(),
            }
        )
        return {"logged": True, "firebase_available": True}
    except Exception as exc:
        return {"logged": False, "firebase_available": False, "warning": str(exc)}


def _derive_failure_keywords(feedback_items: list[dict[str, Any]]) -> list[str]:
    keywords: list[str] = []
    for item in feedback_items:
        if item.get("accepted") is not False:
            continue
        keywords.extend(ensure_list(item.get("action_id")))
        text = str(item.get("outcome_summary", "")).strip().lower()
        keywords.extend(_feedback_terms(text))
    return list(dict.fromkeys(keywords))


def _feedback_terms(text: str) -> list[str]:
    stopwords = {
        "about",
        "after",
        "also",
        "and",
        "because",
        "but",
        "for",
        "have",
        "that",
        "the",
        "this",
        "with",
        "without",
    }
    return [
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) >= 4 and token not in stopwords
    ][:12]
