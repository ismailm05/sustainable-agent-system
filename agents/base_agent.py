"""Base class for local LLM agents with shared MCP tool access."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List

from agents.prompts import build_agent_prompt
from agents.react_loop import history_entry, normalize_agent_step
from mcp_client.client import LocalMCPClient
from mcp_server import tools as tool_impl
from orchestrator.models import AgentTrace, ToolCallRecord, utc_now_iso


class BaseLLMAgent:
    """Common agent loop with deterministic execution and optional LLM control."""

    agent_name = "base_agent"
    objective = "generic reasoning"
    max_steps = 3
    use_llm_controller = False
    max_control_calls = 0

    def __init__(self, client: LocalMCPClient | None = None) -> None:
        self.client = client or LocalMCPClient()
        self.available_tools = self.client.list_tools()

    def system_prompt(self) -> str:
        raise NotImplementedError

    def fallback_step(
        self,
        task: Dict[str, Any],
        state: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        raise NotImplementedError

    def terminal_fallback(
        self,
        task: Dict[str, Any],
        state: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Return a last-resort final payload when the loop budget is exhausted."""

        return {"confidence": 0.0}

    def sanitize_final_payload(
        self,
        payload: Dict[str, Any] | None,
        task: Dict[str, Any],
        state: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Return a contract-safe final payload."""

        return payload or {}

    def is_final_payload_usable(
        self,
        payload: Dict[str, Any],
        task: Dict[str, Any],
        state: Dict[str, Any],
    ) -> bool:
        """Return whether the final payload is good enough to stop reasoning."""

        return True

    def _controller_step(
        self,
        task: Dict[str, Any],
        state: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> Dict[str, Any] | None:
        """Optionally ask the controller LLM for the next step."""

        if not self.use_llm_controller:
            return None
        prompt = build_agent_prompt(
            system_prompt=self.system_prompt(),
            task=task,
            state=state,
            history=history,
        )
        raw_output = tool_impl.call_agent_control_json(prompt)
        step = normalize_agent_step(raw_output)
        if step.get("final") is not None:
            candidate_payload = self.sanitize_final_payload(step.get("final"), task, state)
            if self.is_final_payload_usable(candidate_payload, task, state):
                step["final"] = candidate_payload
                return step
            return None
        if step.get("tool_calls"):
            return step
        return None

    def run(self, task: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
        """Run the agent loop and return a typed trace plus final payload."""

        trace = AgentTrace(agent_name=self.agent_name, objective=self.objective)
        history: List[Dict[str, Any]] = []
        final_payload: Dict[str, Any] | None = None
        control_calls_used = 0

        for _ in range(self.max_steps):
            step: Dict[str, Any] | None = None
            if self.use_llm_controller and control_calls_used < self.max_control_calls:
                control_calls_used += 1
                try:
                    step = self._controller_step(task, state, history)
                except Exception:
                    step = None

            if step is None:
                step = self.fallback_step(task, state, history)

            if step.get("final") is not None:
                candidate_payload = self.sanitize_final_payload(step.get("final"), task, state)
                if self.is_final_payload_usable(candidate_payload, task, state):
                    step["final"] = candidate_payload
                else:
                    step = self.fallback_step(task, state, history)

            thought = step.get("thought", "")
            if thought:
                trace.reasoning.append(thought)

            tool_results: List[Dict[str, Any]] = []
            for tool_call in step.get("tool_calls", []):
                name = tool_call.get("name", "")
                arguments = tool_call.get("arguments", {}) or {}
                started_at = utc_now_iso()
                response = self.client.call_tool(name, arguments)
                finished_at = utc_now_iso()
                tool_results.append(response)
                trace.tool_calls.append(
                    ToolCallRecord(
                        agent=self.agent_name,
                        tool_name=name,
                        arguments=arguments,
                        result=response.get("payload", {}),
                        success=bool(response.get("success")),
                        started_at=started_at,
                        finished_at=finished_at,
                    )
                )
                state.setdefault("tool_results", []).append(response)
                self._sync_state_from_tool_response(state, response)

            history.append(history_entry(thought, tool_results))
            if step.get("final") is not None:
                final_payload = step["final"]
                break

        if final_payload is None:
            trace.fallback_triggered = True
            final_payload = self.fallback_step(task, state, history).get("final")
            if final_payload is None:
                final_payload = self.terminal_fallback(task, state, history)

        final_payload = self.sanitize_final_payload(final_payload, task, state)
        trace.raw_output = final_payload
        trace.confidence = float(final_payload.get("confidence", 0.0) or 0.0)
        trace.uncertainty_reason = str(final_payload.get("uncertainty_reason", "")).strip()
        trace.memory_influence = str(final_payload.get("memory_influence", "")).strip()
        return {
            "trace": asdict(trace),
            "final": final_payload,
        }

    @staticmethod
    def _sync_state_from_tool_response(state: Dict[str, Any], response: Dict[str, Any]) -> None:
        """Promote tool outputs into shared agent state."""

        if not response.get("success"):
            return

        tool_name = response.get("tool_name")
        payload = response.get("payload", {})
        if tool_name == "normalize_user_profile":
            state["profile"] = payload
            state["profile_normalized"] = True
        elif tool_name == "compute_footprint":
            state["footprint"] = payload
        elif tool_name == "collect_external_context":
            state["external_context"] = payload
        elif tool_name == "get_knowledge_chunks":
            state["knowledge_items"] = payload.get("items", [])
            state["knowledge_sources"] = payload.get("sources", [])
            state["knowledge_source_details"] = payload.get("source_details", [])
        elif tool_name == "geocode_location":
            state["geocoded_location"] = payload
        elif tool_name == "get_public_web_summary":
            state.setdefault("web_summaries", []).append(payload)
        elif tool_name == "generate_recommendation":
            state["recommendation_initial"] = payload
        elif tool_name in {"assess_ethics", "llm_assess_ethics"}:
            if state.get("revised_recommendation"):
                state["revised_ethical_tool_result"] = payload
            else:
                state["ethical_tool_result"] = payload
        elif tool_name == "revise_recommendation":
            state["revised_recommendation"] = payload
        elif tool_name == "get_user_memory":
            state["user_memory"] = payload
            state["long_term_memory"] = payload
        elif tool_name == "retrieve_user_memory":
            state["user_memory"] = payload
            state["long_term_memory"] = payload
        elif tool_name == "adapt_recommendation_with_memory":
            state["recommendation_initial"] = payload
        elif tool_name == "llm_generate_explanation":
            state["llm_explanation"] = payload
