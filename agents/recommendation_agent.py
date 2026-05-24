"""LLM-driven controller agent with dynamic tool use."""

from __future__ import annotations

import json
from hashlib import sha1
from typing import Any, Callable, Dict, List

from mcp_client.client import LocalMCPClient
from mcp_server.toolkit.llm import LLMTimeoutError, OLLAMA_AGENT_MODEL, call_llm_json
from services.explainability_service import build_decision_package


TraceCallback = Callable[[Dict[str, Any]], None]


class RecommendationAgent:
    """One strong controller agent that reasons, calls tools, and finalizes."""

    agent_name = "decision_agent"
    objective = "reason over state, call real tools dynamically, and finalize one grounded decision package"
    max_steps = 8
    max_tool_repair_attempts = 3
    blocked_tools = {"store_user_feedback", "log_decision_run", "log_evidence_record"}

    def __init__(self, client: LocalMCPClient | None = None, trace_callback: TraceCallback | None = None) -> None:
        self.client = client or LocalMCPClient()
        self.trace_callback = trace_callback
        self.available_tools = [tool for tool in self.client.list_tools() if tool["name"] not in self.blocked_tools]
        self.tool_index = {tool["name"]: tool for tool in self.available_tools}

    def run(
        self,
        *,
        session_id: str,
        user_id: str,
        raw_input: str,
        context: str,
        profile: Dict[str, Any],
        parsed_input: Dict[str, Any],
    ) -> Dict[str, Any]:
        state: Dict[str, Any] = {
            "session_id": session_id,
            "user_id": user_id,
            "raw_input": raw_input,
            "context": context,
            "profile": profile,
            "parsed_input": parsed_input,
            "memory": {},
            "evidence_bundle": {},
            "ranking": {},
            "tool_results": [],
        }
        step_history: List[Dict[str, Any]] = []
        seen_signatures: set[str] = set()

        for step_index in range(1, self.max_steps + 1):
            step = self._controller_step(state, step_history, remaining_steps=self.max_steps - step_index + 1)
            self._emit(
                {
                    "type": "agent_decision",
                    "step": step_index,
                    "thought": step.get("thought", ""),
                    "decision": step.get("decision", ""),
                    "tool_name": step.get("tool_name", ""),
                    "reason": step.get("reason", ""),
                }
            )

            if step["decision"] == "call_tool":
                tool_name = step["tool_name"]
                arguments = self._prepare_tool_arguments(tool_name, step.get("arguments", {}), state)
                signature = self._tool_signature(tool_name, arguments)
                if signature in seen_signatures:
                    tool_result = {
                        "tool_name": tool_name,
                        "success": False,
                        "payload": {},
                        "arguments": arguments,
                        "error": "Repeated identical tool call blocked to prevent loops.",
                    }
                else:
                    self._emit(
                        {
                            "type": "tool_call",
                            "step": step_index,
                            "tool_name": tool_name,
                            "arguments": arguments,
                        }
                    )
                    tool_result = self.client.call_tool(tool_name, arguments)
                    tool_result["arguments"] = arguments
                    seen_signatures.add(signature)
                state["tool_results"].append(tool_result)
                self._sync_state_from_tool_result(state, tool_result)
                step_history.append(
                    {
                        "step": step_index,
                        "thought": step.get("thought", ""),
                        "decision": "call_tool",
                        "tool_name": tool_name,
                        "arguments": arguments,
                        "success": tool_result.get("success", False),
                        "result_summary": self._summarize_tool_result(tool_result),
                    }
                )
                self._emit(
                    {
                        "type": "tool_result",
                        "step": step_index,
                        "tool_name": tool_name,
                        "success": tool_result.get("success", False),
                        "summary": self._summarize_tool_result(tool_result),
                    }
                )
                continue

            if not state.get("ranking"):
                raise RuntimeError("The agent tried to finalize before generating ranked candidate actions.")

            final_payload = self._finalize(state, step)
            step_history.append(
                {
                    "step": step_index,
                    "thought": step.get("thought", ""),
                    "decision": "finalize",
                    "selected_action_id": final_payload["best_action"].get("id", ""),
                }
            )
            self._emit(
                {
                    "type": "finalize",
                    "step": step_index,
                    "selected_action_id": final_payload["best_action"].get("id", ""),
                    "summary": final_payload.get("reasoning_summary", ""),
                }
            )
            return {
                "trace": {
                    "agent_name": self.agent_name,
                    "objective": self.objective,
                    "reasoning": [entry.get("thought", "") for entry in step_history if entry.get("thought")],
                    "step_history": step_history,
                    "tool_calls": state["tool_results"],
                    "confidence": float(final_payload.get("uncertainty", {}).get("confidence", 0.0) or 0.0),
                    "fallback_triggered": False,
                    "raw_output": final_payload,
                },
                "final": final_payload,
                "state": state,
            }

        if not state.get("ranking"):
            fallback_arguments = self._prepare_tool_arguments("build_candidate_actions", {}, state)
            fallback_result = self.client.call_tool("build_candidate_actions", fallback_arguments)
            fallback_result["arguments"] = fallback_arguments
            state["tool_results"].append(fallback_result)
            self._sync_state_from_tool_result(state, fallback_result)
            step_history.append(
                {
                    "step": self.max_steps + 1,
                    "thought": "The agent exhausted its budget, so the controller forced recommendation synthesis from gathered evidence.",
                    "decision": "call_tool",
                    "tool_name": "build_candidate_actions",
                    "arguments": fallback_arguments,
                    "success": fallback_result.get("success", False),
                    "result_summary": self._summarize_tool_result(fallback_result),
                }
            )
        if state.get("ranking"):
            final_payload = self._finalize(
                state,
                {
                    "selected_action_id": "",
                    "final_reasoning_summary": (
                        "The controller exhausted its step budget and finalized from the best available evidence and synthesized actions."
                    ),
                    "next_feedback_question": "",
                },
            )
            return {
                "trace": {
                    "agent_name": self.agent_name,
                    "objective": self.objective,
                    "reasoning": [entry.get("thought", "") for entry in step_history if entry.get("thought")],
                    "step_history": step_history,
                    "tool_calls": state["tool_results"],
                    "confidence": float(final_payload.get("uncertainty", {}).get("confidence", 0.0) or 0.0),
                    "fallback_triggered": True,
                    "raw_output": final_payload,
                },
                "final": final_payload,
                "state": state,
            }
        raise RuntimeError("The agent hit its step budget without producing a final decision package.")

    def _prompt_for_step(self, state: Dict[str, Any], history: List[Dict[str, Any]], *, remaining_steps: int) -> str:
        tool_catalog = [
            {
                "name": tool["name"],
                "description": tool["description"],
                "input_schema": tool.get("input_schema", {}),
                "tags": tool.get("tags", []),
            }
            for tool in self._tools_for_state(state)
        ]
        compact_state = {
            "context": state["context"],
            "raw_input": state["raw_input"],
            "profile": state["profile"],
            "parsed_input": state["parsed_input"],
            "destination_available": bool(str(state["profile"].get("destination", "")).strip()),
            "memory_loaded": bool(state.get("memory")),
            "evidence_keys": sorted(state.get("evidence_bundle", {}).keys()),
            "ranking_ready": bool(state.get("ranking")),
            "candidate_count": len((state.get("ranking") or {}).get("candidate_actions", [])),
            "allowed_tools_now": [tool["name"] for tool in self._tools_for_state(state)],
            "unavailable_tools_now": self._unavailable_tool_report(state),
            "recent_tool_failures": self._recent_tool_failures(state),
            "empty_tool_results": self._empty_tool_results(state),
            "synthesis_ready": self._has_synthesis_evidence(state),
        }
        if state.get("ranking"):
            compact_state["ranking_preview"] = [
                {
                    "id": item.get("id", ""),
                    "title": item.get("title", ""),
                    "score": item.get("total_score", 0.0),
                }
                for item in state["ranking"].get("candidate_actions", [])[:3]
            ]
        if state.get("evidence_bundle"):
            compact_state["evidence_preview"] = {
                key: self._summarize_payload(value)
                for key, value in state["evidence_bundle"].items()
            }

        return f"""
You are the main controller in an LLM-driven sustainability agent system.
You must reason step by step, choose tools dynamically, and make the live tool use visible.

Rules:
- Return JSON only.
- Use only exact tool names from the provided tool list.
- Choose tools by matching each tool description and input_schema to the evidence you still need.
- The tool descriptions are the source of truth for what each tool does; do not follow a fixed domain-specific order.
- Do not simulate data or imagine tool results.
- Prefer real external tools when their descriptions show they can materially improve the recommendation.
- You may call one tool per step.
- You must call `build_candidate_actions` before finalizing.
- If `ranking_ready` is true, you must finalize now and must not call another tool.
- `build_candidate_actions` is the LLM recommendation synthesis tool. Call it when the gathered evidence is sufficient to create grounded actions from the profile, memory, trusted documents, and live evidence.
- Before calling `build_candidate_actions`, gather at least one relevant evidence source beyond the raw profile when an available tool description shows how to get it.
- If `synthesis_ready` is true, prefer `build_candidate_actions` over extra optional news or context tools.
- You do not need every possible tool. Use a tool only when its description makes it relevant to this user's situation.
- If a needed tool is unavailable because required inputs are missing, call a prerequisite tool only when its description can provide those inputs.
- Do not retry a tool that already failed or was blocked for repetition unless the state changed in a way that makes the call materially different.
- If a tool returned no useful evidence, do not call it again just with a different broad query unless the user's request explicitly needs current events.
- Do not compensate for an unavailable tool by calling unrelated tools.
- If a tool is not in `allowed_tools_now`, you must choose a different tool or finalize if ranking is ready.
- When a tool already failed for a structural reason, do not retry the same tool with the same or similar arguments unless new state clearly changes the call.
- If enough evidence exists and one tool is unavailable, continue with the remaining grounded evidence and finalize.

Return this JSON shape exactly:
{{
  "thought": "brief reasoning for the next move",
  "decision": "call_tool or finalize",
  "tool_name": "exact tool name or empty string",
  "arguments": {{}},
  "reason": "why this move is justified now",
  "selected_action_id": "candidate id to choose when finalizing, else empty string",
  "final_reasoning_summary": "filled only when finalizing",
  "next_feedback_question": "filled only when finalizing",
  "confidence": 0.0
}}

Available tools:
{json.dumps(tool_catalog, indent=2, ensure_ascii=True)}

Current compact state:
{json.dumps(compact_state, indent=2, ensure_ascii=True)}

Recent history:
{json.dumps(history[-4:], indent=2, ensure_ascii=True)}

Remaining steps: {remaining_steps}
""".strip()

    def _prepare_tool_arguments(self, tool_name: str, provided: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
        arguments = dict(provided or {})
        profile = state["profile"]
        evidence = state.get("evidence_bundle", {})
        if tool_name == "load_user_memory":
            arguments["user_id"] = state.get("user_id", "default_user")
            arguments["limit"] = 8
        elif tool_name == "resolve_location":
            arguments["query"] = profile.get("location", "")
        elif tool_name == "fetch_weather":
            location = evidence.get("location", {})
            arguments["lat"] = location.get("lat")
            arguments["lon"] = location.get("lon")
        elif tool_name == "fetch_grid_carbon_intensity":
            location = evidence.get("location", {})
            arguments["lat"] = location.get("lat")
            arguments["lon"] = location.get("lon")
        elif tool_name == "fetch_route_options":
            location = evidence.get("location", {})
            arguments["origin_lat"] = location.get("lat")
            arguments["origin_lon"] = location.get("lon")
            arguments["destination_query"] = profile.get("destination", "")
        elif tool_name == "retrieve_trusted_documents":
            arguments["query"] = self._build_trusted_query(state)
            arguments["domain"] = state.get("context", "general")
            arguments["top_k"] = 5
        elif tool_name == "fetch_news_briefs":
            arguments["query"] = self._build_news_query(state)
            arguments["page_size"] = 4
        elif tool_name == "compute_footprint":
            arguments["profile"] = profile
        elif tool_name == "build_candidate_actions":
            arguments["profile"] = profile
            arguments["parsed_input"] = state.get("parsed_input", {})
            arguments["context"] = state.get("context", "")
            arguments["evidence_bundle"] = evidence
            arguments["memory"] = state.get("memory", {})
        return self._prune_tool_arguments(tool_name, {key: value for key, value in arguments.items() if value not in (None, "")})

    def _sync_state_from_tool_result(self, state: Dict[str, Any], tool_result: Dict[str, Any]) -> None:
        if not tool_result.get("success"):
            return
        payload = tool_result.get("payload", {})
        tool_name = tool_result.get("tool_name")
        if tool_name == "load_user_memory":
            state["memory"] = payload
            if payload.get("warning"):
                state.setdefault("tool_warnings", {})[tool_name] = payload["warning"]
        elif tool_name == "resolve_location":
            state.setdefault("evidence_bundle", {})["location"] = payload
        elif tool_name == "fetch_weather":
            state.setdefault("evidence_bundle", {})["weather"] = payload
        elif tool_name == "fetch_grid_carbon_intensity":
            state.setdefault("evidence_bundle", {})["grid_intensity"] = payload
        elif tool_name == "fetch_route_options":
            state.setdefault("evidence_bundle", {})["route_options"] = payload
        elif tool_name == "retrieve_trusted_documents":
            state.setdefault("evidence_bundle", {})["trusted_documents"] = payload
        elif tool_name == "fetch_news_briefs":
            state.setdefault("evidence_bundle", {})["news_briefs"] = payload
        elif tool_name == "compute_footprint":
            state.setdefault("evidence_bundle", {})["footprint"] = payload
        elif tool_name == "build_candidate_actions":
            state["ranking"] = payload

    def _finalize(self, state: Dict[str, Any], step: Dict[str, Any]) -> Dict[str, Any]:
        return build_decision_package(
            context=state["context"],
            profile=state["profile"],
            parsed_input=state["parsed_input"],
            memory=state.get("memory", {}),
            evidence_bundle=state.get("evidence_bundle", {}),
            ranking=state.get("ranking", {}),
            tool_results=state.get("tool_results", []),
            selected_action_id=str(step.get("selected_action_id", "")).strip(),
            reasoning_override=str(step.get("final_reasoning_summary", "")).strip(),
            next_feedback_override=str(step.get("next_feedback_question", "")).strip(),
        )

    def _emit(self, event: Dict[str, Any]) -> None:
        if self.trace_callback is not None:
            self.trace_callback(event)

    def _validate_step(self, payload: Dict[str, Any]) -> bool:
        if not isinstance(payload, dict):
            return False
        decision = payload.get("decision")
        if not isinstance(decision, str):
            return False
        if decision not in {"call_tool", "finalize"}:
            return False
        tool_name = payload.get("tool_name", "")
        if not isinstance(tool_name, str):
            return False
        if not isinstance(payload.get("thought", ""), str):
            return False
        if not isinstance(payload.get("reason", ""), str):
            return False
        if not isinstance(payload.get("arguments", {}), dict):
            return False
        if not isinstance(payload.get("selected_action_id", ""), str):
            return False
        if not isinstance(payload.get("final_reasoning_summary", ""), str):
            return False
        if not isinstance(payload.get("next_feedback_question", ""), str):
            return False
        try:
            confidence = float(payload.get("confidence", 0.0))
        except (TypeError, ValueError):
            return False
        if confidence < 0.0 or confidence > 1.0:
            return False
        if decision == "call_tool":
            return bool(tool_name.strip())
        return True

    def _tools_for_state(self, state: Dict[str, Any]) -> List[Dict[str, Any]]:
        if state.get("ranking"):
            return []
        filtered: List[Dict[str, Any]] = []
        for tool in self.available_tools:
            status = self._tool_status(tool, state)
            if status["status"] != "ready":
                continue
            filtered.append(tool)
        return filtered

    def _unavailable_tool_report(self, state: Dict[str, Any]) -> List[Dict[str, Any]]:
        report: List[Dict[str, Any]] = []
        for tool in self.available_tools:
            status = self._tool_status(tool, state)
            if status["status"] == "ready":
                continue
            report.append(
                {
                    "name": tool["name"],
                    "reason": status["status"],
                    "missing_inputs": status.get("missing_inputs", []),
                }
            )
        return report

    def _tool_status(self, tool: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
        tool_name = str(tool.get("name", "")).strip()
        if tool_name == "build_candidate_actions" and not self._memory_available_or_attempted(state):
            return {"status": "memory_not_checked", "missing_inputs": []}
        if self._tool_already_satisfied(tool_name, state):
            return {"status": "already_satisfied", "missing_inputs": []}
        if self._tool_failed_structurally(tool_name, state):
            return {"status": "failed_structurally", "missing_inputs": []}
        if self._tool_not_relevant_to_state(tool_name, state):
            return {"status": "not_relevant_to_current_state", "missing_inputs": []}

        input_schema = tool.get("input_schema", {}) if isinstance(tool, dict) else {}
        required = input_schema.get("required", []) if isinstance(input_schema, dict) else []
        if not isinstance(required, list):
            required = []

        prepared = self._prepare_tool_arguments(tool_name, {}, state)
        missing_inputs = [
            str(name)
            for name in required
            if self._argument_missing(prepared.get(str(name)))
        ]
        if missing_inputs:
            return {"status": "missing_required_inputs", "missing_inputs": missing_inputs}
        if self._same_tool_call_already_attempted(tool_name, prepared, state):
            return {"status": "already_attempted", "missing_inputs": []}
        return {"status": "ready", "missing_inputs": []}

    @staticmethod
    def _argument_missing(value: Any) -> bool:
        return value is None or (isinstance(value, str) and not value.strip())

    def _should_force_synthesis(self, state: Dict[str, Any], remaining_steps: int) -> bool:
        if state.get("ranking") or not self._has_synthesis_evidence(state):
            return False
        if not self._memory_available_or_attempted(state):
            return False
        allowed_tools = {tool["name"] for tool in self._tools_for_state(state)}
        if "build_candidate_actions" not in allowed_tools:
            return False
        return remaining_steps <= 4

    @staticmethod
    def _forced_synthesis_step(reason: str) -> Dict[str, Any]:
        return {
            "thought": "The evidence gathered so far is enough to synthesize grounded recommendations without chasing optional context.",
            "decision": "call_tool",
            "tool_name": "build_candidate_actions",
            "arguments": {},
            "reason": reason,
            "selected_action_id": "",
            "final_reasoning_summary": "",
            "next_feedback_question": "",
            "confidence": 0.76,
        }

    def _has_synthesis_evidence(self, state: Dict[str, Any]) -> bool:
        if not self._memory_available_or_attempted(state):
            return False
        available = self._available_evidence_keys(state)
        contextual_evidence = available - {"location"}
        if "trusted_documents" in available:
            return True
        trusted_docs_unavailable = self._tool_failed_structurally("retrieve_trusted_documents", state)
        return trusted_docs_unavailable and bool(contextual_evidence)

    def _should_load_memory_first(self, state: Dict[str, Any]) -> bool:
        if state.get("ranking") or self._memory_available_or_attempted(state):
            return False
        tool = self.tool_index.get("load_user_memory")
        if not tool:
            return False
        status = self._tool_status(tool, state)
        return status["status"] == "ready"

    def _memory_available_or_attempted(self, state: Dict[str, Any]) -> bool:
        if "load_user_memory" not in self.tool_index:
            return True
        memory = state.get("memory", {})
        if isinstance(memory, dict) and memory:
            return True
        return any(str(item.get("tool_name", "")).strip() == "load_user_memory" for item in state.get("tool_results", []))

    def _same_tool_call_already_attempted(self, tool_name: str, arguments: Dict[str, Any], state: Dict[str, Any]) -> bool:
        signature = self._tool_signature(tool_name, arguments)
        for item in state.get("tool_results", []):
            if self._tool_signature(str(item.get("tool_name", "")).strip(), item.get("arguments", {})) == signature:
                return True
        return False

    def _tool_failed_structurally(self, tool_name: str, state: Dict[str, Any]) -> bool:
        structural_markers = (
            "unauthorized",
            "forbidden",
            "missing api key",
            "repeated identical tool call",
            "required",
        )
        for item in state.get("tool_results", []):
            if str(item.get("tool_name", "")).strip() != tool_name or item.get("success"):
                continue
            error = str(item.get("error", "")).strip().lower()
            if any(marker in error for marker in structural_markers):
                return True
        return False

    def _tool_not_relevant_to_state(self, tool_name: str, state: Dict[str, Any]) -> bool:
        haystack = self._state_text(state)
        if tool_name == "fetch_grid_carbon_intensity":
            context = str(state.get("context", "")).strip().lower()
            electric_markers = ("ev", "electric vehicle", "charging", "charge my car", "e-bike", "ebike", "electric scooter")
            return context == "mobility" and not any(marker in haystack for marker in electric_markers)
        if tool_name == "fetch_news_briefs":
            return not self._current_events_can_change_answer(state)
        return False

    def _current_events_can_change_answer(self, state: Dict[str, Any]) -> bool:
        haystack = self._state_text(state)
        current_markers = (
            "today",
            "latest",
            "news",
            "outage",
            "price",
            "fuel",
            "strike",
            "disruption",
            "traffic",
            "policy",
            "roadwork",
            "weather alert",
        )
        return any(marker in haystack for marker in current_markers)

    @staticmethod
    def _state_text(state: Dict[str, Any]) -> str:
        profile = state.get("profile") or {}
        parsed = state.get("parsed_input") or {}
        parts = [
            str(state.get("context", "")),
            str(state.get("raw_input", "")),
            str(profile.get("transport", "")),
            str(profile.get("destination", "")),
            str(profile.get("energy_use", "")),
        ]
        for key in ("goals", "constraints", "preferences", "behaviors", "past_failures", "risk_flags"):
            value = parsed.get(key, [])
            if isinstance(value, list):
                parts.extend(str(item) for item in value)
            else:
                parts.append(str(value))
        return " ".join(parts).lower()

    def _controller_step(self, state: Dict[str, Any], history: List[Dict[str, Any]], *, remaining_steps: int) -> Dict[str, Any]:
        if self._should_load_memory_first(state):
            return {
                "thought": "The agent needs prior feedback before synthesis so it can avoid actions the user already rejected.",
                "decision": "call_tool",
                "tool_name": "load_user_memory",
                "arguments": {},
                "reason": "Persistent memory can contain rejected actions and barriers that should change the recommendation.",
                "selected_action_id": "",
                "final_reasoning_summary": "",
                "next_feedback_question": "",
                "confidence": 0.72,
            }

        prompt = self._prompt_for_step(state, history, remaining_steps=remaining_steps)
        try:
            step = call_llm_json(
                prompt,
                validator=lambda payload: self._validate_step(payload),
                model=OLLAMA_AGENT_MODEL,
            )
        except LLMTimeoutError:
            raise
        except Exception:
            repair_prompt = (
                prompt
                + "\n\nYour previous answer was invalid. Return ONLY one valid JSON object that matches the schema exactly."
            )
            try:
                step = call_llm_json(
                    repair_prompt,
                    validator=lambda payload: self._validate_step(payload),
                    model=OLLAMA_AGENT_MODEL,
                )
            except Exception:
                if state.get("ranking"):
                    return self._schema_recovery_finalize_step(state, reason="The controller repaired an invalid final response using the ranked evidence already gathered.")
                raise

        if self._should_force_synthesis(state, remaining_steps) and step.get("decision") == "call_tool":
            requested_tool = str(step.get("tool_name", "")).strip()
            if requested_tool != "build_candidate_actions":
                return self._forced_synthesis_step(
                    "The gathered evidence is already sufficient, and the remaining step budget should be reserved for recommendation synthesis."
                )

        if state.get("ranking") and step.get("decision") != "finalize":
            finalize_prompt = (
                prompt
                + "\n\nRanking is already available. Return ONLY a valid finalization JSON object now."
            )
            try:
                step = call_llm_json(
                    finalize_prompt,
                    validator=lambda payload: self._validate_step(payload),
                    model=OLLAMA_AGENT_MODEL,
                )
            except Exception:
                return self._schema_recovery_finalize_step(state, reason="The controller repaired an invalid final response using the ranked evidence already gathered.")

        if step.get("decision") == "call_tool":
            step = self._repair_step_to_allowed_tool(state, prompt, step)
        return step

    def _available_evidence_keys(self, state: Dict[str, Any]) -> set[str]:
        evidence_bundle = state.get("evidence_bundle", {})
        available: set[str] = set()
        for key, value in evidence_bundle.items():
            if self._has_evidence_payload(key, value):
                available.add(key)
        return available

    def _tool_already_satisfied(self, tool_name: str, state: Dict[str, Any]) -> bool:
        evidence_bundle = state.get("evidence_bundle", {})
        memory = state.get("memory", {})
        if tool_name == "load_user_memory":
            return isinstance(memory, dict) and bool(memory.get("user_id")) and "warning" not in memory
        evidence_key = self._tool_evidence_key(tool_name)
        if evidence_key is None:
            return False
        return self._has_evidence_payload(evidence_key, evidence_bundle.get(evidence_key))

    @staticmethod
    def _tool_evidence_key(tool_name: str) -> str | None:
        tool_to_evidence = {
            "resolve_location": "location",
            "fetch_weather": "weather",
            "fetch_grid_carbon_intensity": "grid_intensity",
            "fetch_route_options": "route_options",
            "retrieve_trusted_documents": "trusted_documents",
            "fetch_news_briefs": "news_briefs",
            "compute_footprint": "footprint",
        }
        return tool_to_evidence.get(tool_name)

    @staticmethod
    def _recent_tool_failures(state: Dict[str, Any]) -> List[Dict[str, str]]:
        failures: List[Dict[str, str]] = []
        for item in state.get("tool_results", [])[-4:]:
            if item.get("success"):
                continue
            failures.append(
                {
                    "tool_name": str(item.get("tool_name", "")).strip(),
                    "error": str(item.get("error", "")).strip(),
                }
            )
        return failures

    def _empty_tool_results(self, state: Dict[str, Any]) -> List[Dict[str, str]]:
        empty_results: List[Dict[str, str]] = []
        for item in state.get("tool_results", []):
            if not item.get("success"):
                continue
            tool_name = str(item.get("tool_name", "")).strip()
            evidence_key = self._tool_evidence_key(tool_name)
            if evidence_key is None:
                continue
            if self._has_evidence_payload(evidence_key, item.get("payload", {})):
                continue
            empty_results.append(
                {
                    "tool_name": tool_name,
                    "reason": "tool returned successfully but provided no usable evidence for this run",
                }
            )
        return empty_results

    def _build_trusted_query(self, state: Dict[str, Any]) -> str:
        parsed = state.get("parsed_input", {})
        profile = state.get("profile", {})
        parts: List[str] = [str(state.get("context", "")).strip()]
        transport = str(profile.get("transport", "")).strip()
        location = str(profile.get("location", "")).strip()
        if transport:
            parts.append(f"transport {transport}")
        if location:
            parts.append(location)
        parts.extend(str(item).strip() for item in parsed.get("goals", [])[:2] if str(item).strip())
        parts.extend(str(item).strip() for item in parsed.get("constraints", [])[:3] if str(item).strip())
        parts.extend(str(item).strip() for item in parsed.get("past_failures", [])[:2] if str(item).strip())
        if not any(parts):
            parts.append(str(state.get("raw_input", "")).strip())
        return " | ".join(part for part in parts if part)

    def _build_news_query(self, state: Dict[str, Any]) -> str:
        context = str(state.get("context", "")).strip()
        profile = state.get("profile", {})
        location = str(profile.get("location", "")).strip()
        destination = str(profile.get("destination", "")).strip()
        parsed = state.get("parsed_input", {})
        terms: List[str] = [context]
        terms.extend(str(item).strip() for item in parsed.get("goals", [])[:2] if str(item).strip())
        terms.extend(
            cleaned
            for cleaned in (self._clean_news_constraint(str(item)) for item in parsed.get("constraints", [])[:2])
            if cleaned
        )
        terms.extend(str(item).strip() for item in parsed.get("behaviors", [])[:2] if str(item).strip())
        if location:
            terms.append(location)
        if destination:
            terms.append(destination)
        query = " ".join(dict.fromkeys(term for term in terms if term))
        return query or str(state.get("raw_input", "")).strip()

    @staticmethod
    def _clean_news_constraint(value: str) -> str:
        lowered = value.strip().lower()
        noisy_markers = ("dislike", "dont like", "don't like", "do not like", "hate", "avoid")
        if any(marker in lowered for marker in noisy_markers):
            return ""
        return value.strip()

    def _repair_step_to_allowed_tool(self, state: Dict[str, Any], prompt: str, step: Dict[str, Any]) -> Dict[str, Any]:
        current_step = dict(step)
        for _ in range(self.max_tool_repair_attempts):
            if current_step.get("decision") != "call_tool":
                return current_step
            allowed_tools = {tool["name"] for tool in self._tools_for_state(state)}
            tool_name = str(current_step.get("tool_name", "")).strip()
            if tool_name in allowed_tools:
                return current_step
            if not allowed_tools:
                if state.get("ranking"):
                    return self._schema_recovery_finalize_step(
                        state,
                        reason="The controller finalized because no further tools were valid once ranking was already available.",
                    )
                break
            repair_prompt = (
                prompt
                + "\n\nYour selected tool is not allowed in the current state: "
                + tool_name
                + ". Allowed tools now: "
                + ", ".join(sorted(allowed_tools))
                + ". Evidence already satisfied means those tools must not be called again. Choose ONE valid next tool from the allowed list, or finalize only if ranking is ready. Return ONLY a valid JSON object."
            )
            try:
                current_step = call_llm_json(
                    repair_prompt,
                    validator=lambda payload: self._validate_step(payload),
                    model=OLLAMA_AGENT_MODEL,
                )
            except Exception:
                if state.get("ranking"):
                    return self._schema_recovery_finalize_step(
                        state,
                        reason="The controller repaired an invalid tool-selection response using the ranked evidence already gathered.",
                    )
                break
        if state.get("ranking"):
            return self._schema_recovery_finalize_step(
                state,
                reason="The controller finalized after repeated invalid tool choices once ranking was already available.",
            )
        allowed_tools = {tool["name"] for tool in self._tools_for_state(state)}
        if "build_candidate_actions" in allowed_tools:
            return self._forced_synthesis_step(
                "The evidence state already supports recommendation synthesis and the model failed to produce a new valid unsatisfied tool choice."
            )
        raise ValueError("The controller could not repair an invalid tool choice into any allowed next step.")

    @staticmethod
    def _state_signature(state: Dict[str, Any]) -> str:
        payload = {
            "memory_keys": sorted((state.get("memory") or {}).keys()),
            "evidence_keys": sorted((state.get("evidence_bundle") or {}).keys()),
            "ranking_ready": bool(state.get("ranking")),
        }
        return sha1(json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()

    @staticmethod
    def _schema_recovery_finalize_step(state: Dict[str, Any], *, reason: str) -> Dict[str, Any]:
        ranking = state.get("ranking", {})
        best_action = ranking.get("best_action", {}) if isinstance(ranking, dict) else {}
        selected_action_id = str(best_action.get("id", "")).strip()
        action_title = str(best_action.get("title", "the best synthesized action")).strip() or "the best synthesized action"
        reasoning_summary = str((ranking or {}).get("reasoning_summary", "")).strip()
        if not reasoning_summary:
            reasoning_summary = (
                f"The system finalized on '{action_title}' after evidence collection and recommendation synthesis "
                "had already completed successfully."
            )
        return {
            "thought": "The synthesized recommendation set is already available, so the controller can safely finalize from that grounded state.",
            "decision": "finalize",
            "tool_name": "",
            "arguments": {},
            "reason": reason,
            "selected_action_id": selected_action_id,
            "final_reasoning_summary": reasoning_summary,
            "next_feedback_question": "",
            "confidence": 0.75,
        }

    @staticmethod
    def _has_evidence_payload(key: str, value: Any) -> bool:
        if not isinstance(value, dict):
            return False
        if key == "trusted_documents":
            return bool(value.get("items"))
        if key == "route_options":
            return bool(value.get("options"))
        if key == "news_briefs":
            return bool(value.get("articles"))
        return bool(value)

    def _prune_tool_arguments(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        tool = self.tool_index.get(tool_name, {})
        input_schema = tool.get("input_schema", {}) if isinstance(tool, dict) else {}
        properties = input_schema.get("properties", {}) if isinstance(input_schema, dict) else {}
        if not isinstance(properties, dict) or not properties:
            return arguments
        return {key: value for key, value in arguments.items() if key in properties}

    @staticmethod
    def _tool_signature(tool_name: str, arguments: Dict[str, Any]) -> str:
        return f"{tool_name}:{json.dumps(arguments, sort_keys=True, ensure_ascii=True)}"

    @staticmethod
    def _summarize_tool_result(tool_result: Dict[str, Any]) -> str:
        if not tool_result.get("success"):
            return str(tool_result.get("error", "tool failed"))
        payload = tool_result.get("payload", {})
        if "citation" in payload:
            citation = payload.get("citation", {})
            return f"Retrieved {citation.get('title', tool_result.get('tool_name', 'result'))}."
        if "items" in payload:
            return f"Retrieved {len(payload.get('items', []))} evidence items."
        if "articles" in payload:
            return f"Retrieved {len(payload.get('articles', []))} recent articles."
        if "candidate_actions" in payload:
            return f"Generated and compared {len(payload.get('candidate_actions', []))} candidate actions."
        return "Tool executed successfully."

    @staticmethod
    def _summarize_payload(payload: Any) -> Any:
        if isinstance(payload, dict):
            summary: Dict[str, Any] = {}
            for key, value in payload.items():
                if isinstance(value, list):
                    summary[key] = f"list[{len(value)}]"
                elif isinstance(value, dict):
                    summary[key] = f"dict[{len(value)}]"
                else:
                    summary[key] = value
            return summary
        return payload


def recommendation_agent(**kwargs: Any) -> Dict[str, Any]:
    trace_callback = kwargs.pop("trace_callback", None)
    client = kwargs.pop("client", None)
    return RecommendationAgent(client=client, trace_callback=trace_callback).run(**kwargs)
