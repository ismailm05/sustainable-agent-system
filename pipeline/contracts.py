"""Typed models shared across the evidence-grounded pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


@dataclass
class PipelineResult:
    session_id: str
    context: str
    profile: Dict[str, Any]
    parsed_input: Dict[str, Any]
    memory: Dict[str, Any]
    evidence_bundle: Dict[str, Any]
    candidate_actions: List[Dict[str, Any]]
    rejected_actions: List[Dict[str, Any]]
    decision_package: Dict[str, Any]
    tool_calls: List[Dict[str, Any]]
    pipeline_trace: List[Dict[str, Any]]
    execution_time_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SessionState:
    session_id: str
    created_at: str
    user_id: str
    raw_input: str
    context: str
    profile: Dict[str, Any] = field(default_factory=dict)
    parsed_input: Dict[str, Any] = field(default_factory=dict)
    memory: Dict[str, Any] = field(default_factory=dict)
    evidence_bundle: Dict[str, Any] = field(default_factory=dict)
    tool_results: List[Dict[str, Any]] = field(default_factory=list)
    pipeline_trace: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
