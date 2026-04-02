"""Typed models shared across the orchestration layer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional


SeverityLevel = Literal[0, 1, 2]
PipelineMode = Literal["baseline", "multi_agent"]
NextAction = Literal["call_agent", "call_tool", "self_reflect", "finish"]


@dataclass
class ToolCallRecord:
    """Trace entry for one MCP tool invocation."""

    agent: str
    tool_name: str
    arguments: Dict[str, Any]
    result: Dict[str, Any]
    success: bool
    started_at: str
    finished_at: str


@dataclass
class AgentTrace:
    """Execution trace for one agent run."""

    agent_name: str
    objective: str
    reasoning: List[str] = field(default_factory=list)
    step_history: List[Dict[str, Any]] = field(default_factory=list)
    tool_calls: List[ToolCallRecord] = field(default_factory=list)
    confidence: float = 0.0
    uncertainty_reason: str = ""
    memory_influence: str = ""
    fallback_triggered: bool = False
    raw_output: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EthicalAssessment:
    """Ethical validation result."""

    approved: bool
    severity: SeverityLevel
    issues: List[str]
    ethical_analysis: str
    final_recommendation: Dict[str, Any]
    uncertainty_reason: str = ""
    memory_influence: str = ""
    confidence: float = 0.0


@dataclass
class ExplainabilityBundle:
    """User-facing and technical explainability payload."""

    user_explanation: str
    technical_trace: str
    tools_used: List[str]
    justification: str
    memory_influence: str = ""
    uncertainty_reason: str = ""
    confidence: float = 0.0


@dataclass
class OrchestratorDecision:
    """One planner decision in the dynamic execution loop."""

    plan: List[str] = field(default_factory=list)
    current_step: str = ""
    observation_summary: str = ""
    known_information: List[str] = field(default_factory=list)
    missing_information: List[str] = field(default_factory=list)
    next_action: NextAction = "finish"
    target: str = "none"
    input: Dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    alternatives_considered: List[str] = field(default_factory=list)
    plan_change_summary: str = ""
    confidence: float = 0.0
    uncertainty_reason: str = ""
    memory_influence: str = ""


@dataclass
class SessionState:
    """Shared state carried between agents."""

    session_id: str
    created_at: str
    raw_input: str
    context: str
    mode: PipelineMode
    user_id: str = "default_user"
    profile: Dict[str, Any] = field(default_factory=dict)
    parsed_input: Dict[str, Any] = field(default_factory=dict)
    short_term_memory: Dict[str, Any] = field(default_factory=dict)
    long_term_memory: Dict[str, Any] = field(default_factory=dict)
    current_plan: List[str] = field(default_factory=list)
    current_step: str = ""
    reflection_notes: List[Dict[str, Any]] = field(default_factory=list)
    footprint: Dict[str, Any] = field(default_factory=dict)
    external_context: Dict[str, Any] = field(default_factory=dict)
    knowledge_source_details: List[Dict[str, Any]] = field(default_factory=list)
    tool_results: List[Dict[str, Any]] = field(default_factory=list)
    knowledge_items: List[Dict[str, Any]] = field(default_factory=list)
    candidate_options: Dict[str, Any] = field(default_factory=dict)
    working_recommendation: Dict[str, Any] = field(default_factory=dict)
    evidence_bundle: Dict[str, Any] = field(default_factory=dict)
    ethical_tool_result: Dict[str, Any] = field(default_factory=dict)
    revised_recommendation: Dict[str, Any] = field(default_factory=dict)
    ethical_assessment: Optional[EthicalAssessment] = None
    explainability: Optional[ExplainabilityBundle] = None
    agent_traces: List[AgentTrace] = field(default_factory=list)
    orchestrator_trace: List[OrchestratorDecision] = field(default_factory=list)
    tool_calls: List[ToolCallRecord] = field(default_factory=list)
    knowledge_sources: List[str] = field(default_factory=list)
    external_data: Dict[str, Any] = field(default_factory=dict)
    fallback_flags: Dict[str, Any] = field(default_factory=dict)
    uncertainty_summary: Dict[str, Any] = field(default_factory=dict)
    fallback_triggered: bool = False
    loopbacks: int = 0
    execution_time_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable state representation."""

        return asdict(self)


@dataclass
class PipelineResult:
    """Top-level payload returned to the UI and experiments."""

    session_id: str
    mode: PipelineMode
    context: str
    profile: Dict[str, Any]
    parsed_input: Dict[str, Any]
    footprint: Dict[str, Any]
    external_context: Dict[str, Any]
    working_recommendation: Dict[str, Any]
    ethical_assessment: Dict[str, Any]
    explainability: Dict[str, Any]
    agent_traces: List[Dict[str, Any]]
    orchestrator_trace: List[Dict[str, Any]]
    tool_calls: List[Dict[str, Any]]
    knowledge_sources: List[str]
    short_term_memory: Dict[str, Any]
    long_term_memory: Dict[str, Any]
    uncertainty_summary: Dict[str, Any]
    fallback_triggered: bool
    loopbacks: int
    execution_time_ms: float
    log_record: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable result payload."""

        return asdict(self)


def utc_now_iso() -> str:
    """Return a timezone-agnostic ISO timestamp for logs and traces."""

    return datetime.utcnow().isoformat(timespec="seconds")
