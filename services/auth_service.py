"""Simple Firebase-backed account service for Streamlit sessions."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from typing import Any, Dict

from mcp_server.toolkit.shared import get_db_reference, normalize_text, utc_now_iso


PBKDF2_ITERATIONS = 210_000


def _normalize_email(email: str) -> str:
    return normalize_text(email)


def _user_id_for_email(email: str) -> str:
    digest = hashlib.sha256(_normalize_email(email).encode("utf-8")).hexdigest()
    return f"user-{digest[:24]}"


def _hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        str(password).encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    return salt.hex(), digest.hex()


def _verify_password(password: str, salt_hex: str, expected_hash: str) -> bool:
    _, actual_hash = _hash_password(password, salt_hex)
    return hmac.compare_digest(actual_hash, str(expected_hash or ""))


def register_user(email: str, password: str, display_name: str = "") -> Dict[str, Any]:
    normalized_email = _normalize_email(email)
    cleaned_name = str(display_name or "").strip()
    if not normalized_email or "@" not in normalized_email:
        return {"ok": False, "error": "Enter a valid email address."}
    if len(str(password or "")) < 8:
        return {"ok": False, "error": "Password must be at least 8 characters."}

    user_id = _user_id_for_email(normalized_email)
    try:
        ref = get_db_reference(f"auth_users/{user_id}")
        if ref.get():
            return {"ok": False, "error": "An account already exists for this email."}
    except Exception as exc:
        return {"ok": False, "error": f"Account storage is unavailable: {exc}"}

    salt, password_hash = _hash_password(password)
    now = utc_now_iso()
    auth_record = {
        "user_id": user_id,
        "email": normalized_email,
        "display_name": cleaned_name or normalized_email.split("@", 1)[0],
        "password_salt": salt,
        "password_hash": password_hash,
        "created_at": now,
        "last_login_at": now,
    }
    try:
        ref.set(auth_record)
        _ensure_profile_seed(user_id, auth_record)
    except Exception as exc:
        return {"ok": False, "error": f"Account storage is unavailable: {exc}"}
    return _session_payload(auth_record)


def login_user(email: str, password: str) -> Dict[str, Any]:
    normalized_email = _normalize_email(email)
    if not normalized_email or not password:
        return {"ok": False, "error": "Enter your email and password."}

    user_id = _user_id_for_email(normalized_email)
    try:
        ref = get_db_reference(f"auth_users/{user_id}")
        auth_record = ref.get() or {}
    except Exception as exc:
        return {"ok": False, "error": f"Account storage is unavailable: {exc}"}
    if not isinstance(auth_record, dict) or not auth_record:
        return {"ok": False, "error": "No account found for this email."}

    if not _verify_password(
        password,
        str(auth_record.get("password_salt", "")),
        str(auth_record.get("password_hash", "")),
    ):
        return {"ok": False, "error": "Incorrect password."}

    auth_record["last_login_at"] = utc_now_iso()
    try:
        ref.set(auth_record)
    except Exception as exc:
        return {"ok": False, "error": f"Account storage is unavailable: {exc}"}
    return _session_payload(auth_record)


def _ensure_profile_seed(user_id: str, auth_record: Dict[str, Any]) -> None:
    profile_ref = get_db_reference(f"users/{user_id}/profile")
    existing = profile_ref.get()
    if isinstance(existing, dict) and existing:
        return
    profile_ref.set(
        {
            "user_id": user_id,
            "email": auth_record["email"],
            "display_name": auth_record["display_name"],
            "created_at": auth_record["created_at"],
            "updated_at": auth_record["created_at"],
        }
    )


def _session_payload(auth_record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "ok": True,
        "user_id": str(auth_record.get("user_id", "")).strip(),
        "email": str(auth_record.get("email", "")).strip(),
        "display_name": str(auth_record.get("display_name", "")).strip(),
    }
