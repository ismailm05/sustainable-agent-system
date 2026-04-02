"""Session state helpers for the orchestrator."""

from __future__ import annotations

from uuid import uuid4

from orchestrator.models import PipelineMode, SessionState, utc_now_iso


def build_session_state(raw_input: str, context: str, mode: PipelineMode, user_id: str = "default_user") -> SessionState:
    """Create a fresh orchestration state object."""

    return SessionState(
        session_id=f"session-{uuid4().hex[:12]}",
        created_at=utc_now_iso(),
        raw_input=raw_input,
        context=context,
        mode=mode,
        user_id=user_id,
    )
