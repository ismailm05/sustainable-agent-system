"""Base class for local LLM agents with shared MCP tool access."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any, Dict, List

from agents.prompts import build_agent_prompt
from agents.react_loop import history_entry, normalize_agent_step
from mcp_client.client import LocalMCPClient
from mcp_server import tools as tool_impl
from orchestrator.models import AgentTrace, ToolCallRecord, utc_now_iso


class BaseLLMAgent:
    """Common agent loop with deterministic execution around an LLM-controlled policy."""

    agent_name = "base_agent"
    objective = "generic reasoning"
    max_steps = 3
    use_llm_controller = True
    max_control_calls: int | None = None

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

        if not payload:
            return False
        # Soft validation without hard global confidence threshold
        return len(str(payload).strip()) > 5

    def _controller_budget_available(self, control_calls_used: int) -> bool:
        """Keep controller usage deterministic while making it the default brain."""

        if not self.use_llm_controller:
            return False
        if self.max_control_calls is None:
            return True
        return control_calls_used < self.max_control_calls

    def _normalize_and_validate_step(
        self,
        raw_step: Dict[str, Any] | None,
        task: Dict[str, Any],
        state: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> Dict[str, Any] | None:
        """Normalize a controller or emergency step and reject unusable actions.

        Reflection and reroute decisions are passed through as valid non-final steps.
        They are NOT converted into final payloads here.
        """

        step = normalize_agent_step(raw_step)
        has_tool_calls = bool(step.get("tool_calls"))
        has_final = step.get("final") is not None

        if has_tool_calls and has_final:
            return None

        if has_final:
            candidate_payload = self.sanitize_final_payload(step.get("final"), task, state)
            if not history and not self._immediate_finalization_allowed(task, state, candidate_payload):
                return None
            if not self.is_final_payload_usable(candidate_payload, task, state):
                return None
            step["final"] = candidate_payload
            step["tool_calls"] = []
            return step

        if has_tool_calls:
            return step

        # Reflection and reroute are valid non-final, non-tool loop actions.
        if step.get("decision") in {"self_reflect", "reject_and_request_revision", "request_recomputation"}:
            step["tool_calls"] = []
            step["final"] = None
            return step

        return None

    def _immediate_finalization_allowed(
        self,
        task: Dict[str, Any],
        state: Dict[str, Any],
        candidate_payload: Dict[str, Any],
    ) -> bool:
        """Prevent trivial one-step finishes unless the shared state is already grounded."""

        del task, candidate_payload
        return bool(
            any(item.get("success") for item in state.get("tool_results", []))
            or state.get("agent_traces")
            or state.get("working_recommendation")
            or state.get("ethical_assessment")
            or state.get("explainability")
        )

    def _controller_step(
        self,
        task: Dict[str, Any],
        state: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> Dict[str, Any] | None:
        """Ask the controller LLM for the next step and validate the contract."""

        prompt = build_agent_prompt(
            system_prompt=self.system_prompt(),
            task=task,
            state=state,
            history=history,
        )
        raw_output = tool_impl.call_agent_control_json(prompt)
        return self._normalize_and_validate_step(raw_output, task, state, history)

    @staticmethod
    def _tool_call_signature(name: str, arguments: Dict[str, Any]) -> str:
        """Create a deterministic signature for duplicate-call protection."""

        serialized_arguments = json.dumps(arguments, sort_keys=True, ensure_ascii=True, default=str)
        return f"{name}:{serialized_arguments}"

    def _build_duplicate_tool_response(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Explain duplicate-call blocking back to the controller as an observation."""

        return {
            "tool_name": name,
            "arguments": arguments,
            "success": False,
            "payload": {},
            "error": "Repeated identical tool call blocked by the Python safety layer. Reuse prior results or change the arguments.",
        }

    def _execute_tool_calls(
        self,
        step: Dict[str, Any],
        state: Dict[str, Any],
        trace: AgentTrace,
        seen_tool_signatures: set[str],
    ) -> List[Dict[str, Any]]:
        """Execute tool calls deterministically while the LLM remains the planner."""

        tool_results: List[Dict[str, Any]] = []
        for tool_call in step.get("tool_calls", []):
            name = tool_call.get("name", "")
            arguments = tool_call.get("arguments", {}) or {}
            signature = self._tool_call_signature(name, arguments)

            if signature in seen_tool_signatures:
                response = self._build_duplicate_tool_response(name, arguments)
            else:
                started_at = utc_now_iso()
                response = dict(self.client.call_tool(name, arguments))
                finished_at = utc_now_iso()
                response["arguments"] = arguments
                seen_tool_signatures.add(signature)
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
                tool_results.append(response)
                continue

            state.setdefault("tool_results", []).append(response)
            tool_results.append(response)

        return tool_results

    def run(self, task: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
        """Run the agent loop with LLM control and deterministic safety rails.

        The loop supports four step types:
        1. Tool-calling steps — execute tools and continue.
        2. Finalization steps — agent picks a final payload and exits.
        3. Reflection steps — no tools, no final; the step is appended to history
           and the LLM gets another turn with fresh context. LLM-driven only.
        4. Reroute steps — the agent explicitly requests revision or recomputation.
           Returns a structured control_signal instead of a final payload.
        """

        trace = AgentTrace(agent_name=self.agent_name, objective=self.objective)
        history: List[Dict[str, Any]] = []
        final_payload: Dict[str, Any] | None = None
        control_signal: Dict[str, Any] | None = None
        control_calls_used = 0
        fallback_used = False
        seen_tool_signatures: set[str] = set()

        for tool_result in state.get("tool_results", []):
            if not isinstance(tool_result, dict):
                continue
            name = str(tool_result.get("tool_name", "")).strip()
            arguments = tool_result.get("arguments")
            if not name or not isinstance(arguments, dict):
                continue
            seen_tool_signatures.add(self._tool_call_signature(name, arguments))

        for _ in range(self.max_steps):
            # The LLM is the planning brain: it decides the next step from task, state, and history.
            step_source = "controller"
            step: Dict[str, Any] | None = None

            if self._controller_budget_available(control_calls_used):
                control_calls_used += 1
                try:
                    step = self._controller_step(task, state, history)
                except Exception:
                    step = None

            if step is None:
                fallback_used = True
                step_source = "emergency_fallback"
                try:
                    step = self._normalize_and_validate_step(self.fallback_step(task, state, history), task, state, history)
                except Exception:
                    step = None

            if step is None:
                break

            thought = step.get("thought", "")
            if thought:
                trace.reasoning.append(thought)

            decision = step.get("decision", "")

            # --- Self-reflect: LLM-driven reflective turn ---
            # No tools, no finalization. Append the reflection to history so the LLM
            # gets another turn with updated context. Python does not invent a new plan.
            if decision == "self_reflect":
                step_record = history_entry(step, [], source=step_source)
                history.append(step_record)
                trace.step_history.append(step_record)
                continue

            # --- Reroute signals: structured early exit ---
            if decision in {"reject_and_request_revision", "request_recomputation"}:
                step_record = history_entry(step, [], source=step_source)
                history.append(step_record)
                trace.step_history.append(step_record)
                control_signal = {
                    "type": decision,
                    "source_agent": self.agent_name,
                    "reason": thought,
                    "confidence": step.get("confidence", 0.0),
                }
                break

            # --- Normal tool execution ---
            tool_results = self._execute_tool_calls(step, state, trace, seen_tool_signatures)
            step_record = history_entry(step, tool_results, source=step_source)
            history.append(step_record)
            trace.step_history.append(step_record)

            if step.get("final") is not None:
                final_payload = step["final"]
                break

        # --- Build return value ---
        if control_signal is not None:
            # Agent requested a reroute. Do not fake-finalize.
            trace.confidence = control_signal.get("confidence", 0.0)
            trace.uncertainty_reason = control_signal.get("reason", "")
            trace.fallback_triggered = fallback_used
            trace.raw_output = {"control_signal": control_signal}
            return {
                "trace": asdict(trace),
                "final": None,
                "control_signal": control_signal,
            }

        if final_payload is None:
            fallback_used = True
            final_payload = self.terminal_fallback(task, state, history)

        final_payload = self.sanitize_final_payload(final_payload, task, state)
        trace.confidence = float(final_payload.get("confidence", 0.0) or 0.0)
        trace.uncertainty_reason = str(final_payload.get("uncertainty_reason", "")).strip()
        trace.memory_influence = str(final_payload.get("memory_influence", "")).strip()
        trace.fallback_triggered = fallback_used
        trace.raw_output = final_payload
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
        elif tool_name in {"get_knowledge_chunks", "retrieve_knowledge"}:
            state["knowledge_items"] = payload.get("items", [])
            state["knowledge_sources"] = payload.get("sources", [])
            state["knowledge_source_details"] = payload.get("source_details", [])
        elif tool_name == "geocode_location":
            state["geocoded_location"] = payload
        elif tool_name == "get_public_web_summary":
            state.setdefault("web_summaries", []).append(payload)
        elif tool_name == "evaluate_options":
            state["candidate_options"] = payload
        elif tool_name == "generate_draft":
            state["working_recommendation"] = payload
        elif tool_name == "refine_recommendation":
            state["working_recommendation"] = payload
        elif tool_name in {"assess_ethics", "llm_assess_ethics"}:
            if state.get("revised_recommendation"):
                state["revised_ethical_tool_result"] = payload
            else:
                state["ethical_tool_result"] = payload
        elif tool_name == "revise_recommendation":
            state["working_recommendation"] = payload
        elif tool_name == "get_user_memory":
            state["user_memory"] = payload
            state["long_term_memory"] = payload
        elif tool_name == "retrieve_user_memory":
            state["user_memory"] = payload
            state["long_term_memory"] = payload
        elif tool_name == "adapt_recommendation_with_memory":
            state["working_recommendation"] = payload
        elif tool_name == "llm_generate_explanation":
            state["llm_explanation"] = payload
