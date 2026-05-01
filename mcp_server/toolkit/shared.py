"""Shared helpers for tool implementations and Firebase persistence."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIREBASE_DATABASE_URL = os.getenv("FIREBASE_DATABASE_URL", "").strip()
FIREBASE_SERVICE_ACCOUNT_PATH = os.getenv("FIREBASE_SERVICE_ACCOUNT_PATH", "").strip()
FIREBASE_SERVICE_ACCOUNT_JSON = os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def clamp_unit_interval(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        result = 0.0
    return max(0.0, min(1.0, result))


def normalize_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def ensure_list(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def json_dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=True)


def get_firebase_app():
    import firebase_admin
    from firebase_admin import credentials

    if not FIREBASE_DATABASE_URL:
        raise RuntimeError("Missing FIREBASE_DATABASE_URL environment variable.")
    try:
        return firebase_admin.get_app()
    except ValueError:
        credential_obj = _load_firebase_credential()
        return firebase_admin.initialize_app(
            credential_obj,
            {
                "databaseURL": FIREBASE_DATABASE_URL,
            },
        )


def get_db_reference(path: str):
    from firebase_admin import db

    get_firebase_app()
    normalized_path = "/" + str(path or "").strip().lstrip("/")
    return db.reference(normalized_path)


def _load_firebase_credential():
    from firebase_admin import credentials

    if FIREBASE_SERVICE_ACCOUNT_JSON:
        return credentials.Certificate(json.loads(FIREBASE_SERVICE_ACCOUNT_JSON))
    if FIREBASE_SERVICE_ACCOUNT_PATH:
        return credentials.Certificate(FIREBASE_SERVICE_ACCOUNT_PATH)
    default_path = PROJECT_ROOT / "firebase-service-account.json"
    if default_path.exists():
        return credentials.Certificate(str(default_path))
    return credentials.ApplicationDefault()
