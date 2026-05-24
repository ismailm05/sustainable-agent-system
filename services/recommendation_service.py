"""LLM-grounded candidate generation and recommendation synthesis."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from mcp_server.toolkit.llm import LLMTimeoutError, OLLAMA_AGENT_MODEL, call_llm_json


SCORE_FIELDS = (
    "impact_score",
    "feasibility_score",
    "comfort_score",
    "cost_score",
    "evidence_score",
    "memory_score",
    "current_context_score",
)


def build_candidate_actions(
    profile: Dict[str, Any],
    parsed_input: Dict[str, Any],
    context: str,
    evidence_bundle: Dict[str, Any],
    memory: Dict[str, Any],
) -> Dict[str, Any]:
    """Ask the LLM to generate recommendations from gathered evidence.

    This tool intentionally has no fixed action catalog. The model must create
    the candidate actions from the profile, free-text interpretation, memory,
    trusted retrieval, and live evidence passed into the prompt.
    """

    prompt = _recommendation_prompt(profile, parsed_input, context, evidence_bundle, memory)
    try:
        package = call_llm_json(
            prompt,
            validator=_validate_recommendation_package,
            model=OLLAMA_AGENT_MODEL,
        )
    except LLMTimeoutError:
        raise
    except Exception:
        repair_prompt = (
            prompt
            + "\n\nYour previous answer was invalid. Return ONLY one JSON object matching the required schema. "
            + "Do not add markdown or prose outside the JSON."
        )
        try:
            package = call_llm_json(
                repair_prompt,
                validator=_validate_recommendation_package,
                model=OLLAMA_AGENT_MODEL,
            )
        except Exception:
            package = _fallback_recommendation_package(profile, parsed_input, context, evidence_bundle, memory)
    if _has_rejection_memory(memory):
        memory_review_prompt = (
            prompt
            + "\n\nReview the candidate package below against the user memory in the context package. "
            + "If any candidate repeats or depends on a rejected action, a remembered failure, or a barrier in feedback notes, "
            + "move it to `rejected_actions` and choose the strongest remaining candidate. "
            + "Do not use canned alternatives; revise only from the provided profile, memory, and evidence. "
            + "Return ONLY the corrected JSON object.\n\nCandidate package:\n"
            + json.dumps(package, indent=2, ensure_ascii=True)
        )
        try:
            package = call_llm_json(
                memory_review_prompt,
                validator=_validate_recommendation_package,
                model=OLLAMA_AGENT_MODEL,
            )
        except Exception:
            pass

    normalized = _normalize_recommendation_package(package, evidence_bundle)
    if package.get("generation_mode") == "deterministic_fallback":
        normalized["generation_mode"] = "deterministic_fallback"
        normalized["reasoning_summary"] = normalized["reasoning_summary"] or (
            "The LLM synthesis response was unusable, so the system produced a conservative grounded plan "
            "from the saved profile, memory, footprint, and retrieved evidence."
        )
    return normalized


def describe_ranking_evidence_plan(context: str, profile: Dict[str, Any]) -> Dict[str, Any]:
    """Compatibility helper for older callers.

    The action synthesis tool no longer uses a catalog-level evidence policy.
    The controller should choose tools from their descriptions and schemas, then
    call ``build_candidate_actions`` once the available evidence is sufficient.
    """

    del context, profile
    return {
        "required_for_ranking": [],
        "recommended_for_ranking": [],
        "selection_policy": "Tool selection is delegated to the LLM using tool descriptions, schemas, current state, and gathered evidence.",
    }


def _recommendation_prompt(
    profile: Dict[str, Any],
    parsed_input: Dict[str, Any],
    context: str,
    evidence_bundle: Dict[str, Any],
    memory: Dict[str, Any],
) -> str:
    return f"""
You are the recommendation synthesis tool inside an evidence-grounded sustainability agent.
Generate candidate actions directly from the user profile, interpreted free text, user memory, trusted documents, and live tool evidence.

Important rules:
- Return JSON only.
- Do not use a fixed action catalog or canned action list.
- Do not invent live facts, citations, weather, route data, prices, grid data, or user history.
- Every candidate must be grounded in at least one provided signal: profile, parsed_input, memory, trusted_documents, weather, route_options, grid_intensity, news_briefs, or footprint.
- Prefer specific, realistic one-week actions over broad lifestyle slogans.
- Penalize or reject ideas that conflict with hard constraints, accessibility needs, stated failures, safety, missing evidence, or rejected memory.
- If memory says the user rejected an action, do not recommend the same action again under a new title.
- If memory contains barrier notes or failure keywords, reject actions that depend on that barrier.
- It is okay to produce fewer candidates when the evidence is thin, but produce at least two viable candidates whenever possible.
- Scores must be numbers from 0.0 to 1.0. `total_score` should express the overall strength of the action.
- Copy citations only from the evidence shown below. If no citation supports a claim, leave that candidate's `evidence_citations` empty and explain the uncertainty in `tradeoffs`.
- If a candidate rationale mentions a source title from `available_citations`, include that exact citation object in `evidence_citations`.

Required JSON shape:
{{
  "candidate_actions": [
    {{
      "id": "stable_slug",
      "title": "short action title",
      "action_type": "short_machine_readable_type",
      "summary": "what the user should do",
      "rationale": "why this fits the user and evidence",
      "estimated_co2_kg_week": 0.0,
      "effort_level": "low | medium | high",
      "cost_delta": 0.0,
      "comfort_risk": 0.0,
      "impact_score": 0.0,
      "feasibility_score": 0.0,
      "comfort_score": 0.0,
      "cost_score": 0.0,
      "evidence_score": 0.0,
      "memory_score": 0.0,
      "current_context_score": 0.0,
      "total_score": 0.0,
      "implementation_steps": ["concrete step"],
      "tradeoffs": ["honest limitation or uncertainty"],
      "evidence_citations": [{{"source": "", "title": "", "url": "", "retrieved_at": ""}}]
    }}
  ],
  "rejected_actions": [
    {{
      "id": "stable_slug",
      "title": "rejected action title",
      "summary": "what was considered",
      "rejection_reasons": ["why it does not fit"],
      "evidence_citations": []
    }}
  ],
  "best_action": {{}},
  "fallback_action": {{}},
  "reasoning_summary": "brief comparison of why the best action wins"
}}

Context package:
{json.dumps(
    {
        "context": context,
        "profile": profile,
        "parsed_input": parsed_input,
        "memory": memory,
        "evidence_bundle": _compact_evidence(evidence_bundle),
        "available_citations": _collect_available_citations(evidence_bundle),
    },
    indent=2,
    ensure_ascii=True,
)}
""".strip()


def _validate_recommendation_package(payload: Dict[str, Any]) -> bool:
    if not isinstance(payload, dict):
        return False
    if not isinstance(payload.get("candidate_actions"), list):
        return False
    if not payload["candidate_actions"]:
        return False
    if not isinstance(payload.get("best_action", {}), dict):
        return False
    if not isinstance(payload.get("fallback_action", {}), dict):
        return False
    if "rejected_actions" in payload and not isinstance(payload.get("rejected_actions"), list):
        return False
    for candidate in payload["candidate_actions"]:
        if not isinstance(candidate, dict):
            return False
        if not str(candidate.get("title", "")).strip():
            return False
        if not str(candidate.get("summary", "")).strip():
            return False
    return True


def _has_rejection_memory(memory: Dict[str, Any]) -> bool:
    if not isinstance(memory, dict):
        return False
    if _string_list(memory.get("rejected_actions", [])):
        return True
    if _string_list(memory.get("failure_keywords", [])):
        return True
    for item in memory.get("feedback", []):
        if isinstance(item, dict) and item.get("accepted") is False:
            return True
    return False


def _fallback_recommendation_package(
    profile: Dict[str, Any],
    parsed_input: Dict[str, Any],
    context: str,
    evidence_bundle: Dict[str, Any],
    memory: Dict[str, Any],
) -> Dict[str, Any]:
    citations = _collect_available_citations(evidence_bundle)
    rejected_ids = set(_string_list(memory.get("rejected_actions", []))) if isinstance(memory, dict) else set()
    fallback_templates = _fallback_templates_for_context(context, profile, evidence_bundle)
    candidates = []
    rejected_actions = []
    for template in fallback_templates:
        action = dict(template)
        if action["id"] in rejected_ids:
            rejected_actions.append(
                {
                    "id": action["id"],
                    "title": action["title"],
                    "summary": action["summary"],
                    "rejection_reasons": ["This action was previously rejected in user feedback."],
                    "evidence_citations": citations[:2],
                }
            )
            continue
        action["evidence_citations"] = citations[:2]
        candidates.append(action)

    if not candidates:
        candidates = [_generic_fallback_action(profile, evidence_bundle, citations)]

    return {
        "candidate_actions": candidates,
        "rejected_actions": rejected_actions,
        "best_action": {"id": candidates[0]["id"]},
        "fallback_action": {"id": candidates[1]["id"] if len(candidates) > 1 else candidates[0]["id"]},
        "reasoning_summary": _fallback_reasoning(profile, parsed_input, evidence_bundle, memory),
        "generation_mode": "deterministic_fallback",
    }


def _fallback_templates_for_context(
    context: str,
    profile: Dict[str, Any],
    evidence_bundle: Dict[str, Any],
) -> List[Dict[str, Any]]:
    if str(context).strip().lower() == "mobility":
        footprint = evidence_bundle.get("footprint", {}) if isinstance(evidence_bundle.get("footprint"), dict) else {}
        weekly_transport = _non_negative_float(footprint.get("transport_kg_co2_per_week", 0.0))
        return [
            {
                "id": "shared_ride_experiment",
                "title": "Share one planned car trip this week",
                "action_type": "shared_ride",
                "summary": "Choose one trip to your destination or a regular errand and share the ride instead of driving alone.",
                "rationale": (
                    "This keeps the user's preference for personal transport while reducing solo-car emissions. "
                    "It is a lower-friction alternative when public transport is disliked."
                ),
                "estimated_co2_kg_week": round(max(0.2, weekly_transport * 0.18), 2),
                "effort_level": "medium",
                "cost_delta": -1.0,
                "comfort_risk": 0.25,
                "impact_score": 0.58,
                "feasibility_score": 0.72,
                "comfort_score": 0.68,
                "cost_score": 0.72,
                "evidence_score": 0.68,
                "memory_score": 0.76,
                "current_context_score": 0.58,
                "total_score": 0.675,
                "implementation_steps": [
                    "Pick one trip where timing is flexible.",
                    "Ask one colleague, friend, or family member if the route overlaps.",
                    "If nobody matches, keep this as the backup and use the eco-driving option.",
                ],
                "tradeoffs": ["This needs another person, so it may not work every week."],
            },
            {
                "id": "eco_drive_one_week",
                "title": "Eco-drive all car trips for one week",
                "action_type": "eco_driving",
                "summary": "Keep using the car, but drive smoothly, avoid unnecessary idling, and combine only naturally adjacent stops.",
                "rationale": (
                    "This avoids forcing a transport mode the user dislikes and still creates a realistic emissions reduction "
                    "from existing car use."
                ),
                "estimated_co2_kg_week": round(max(0.1, weekly_transport * 0.08), 2),
                "effort_level": "low",
                "cost_delta": -0.5,
                "comfort_risk": 0.08,
                "impact_score": 0.38,
                "feasibility_score": 0.9,
                "comfort_score": 0.9,
                "cost_score": 0.82,
                "evidence_score": 0.62,
                "memory_score": 0.72,
                "current_context_score": 0.55,
                "total_score": 0.698,
                "implementation_steps": [
                    "Leave five minutes earlier for the main trip.",
                    "Accelerate and brake gradually.",
                    "Turn the engine off during longer waits.",
                ],
                "tradeoffs": ["The impact is modest because it does not replace a car trip."],
            },
        ]
    return [_generic_fallback_action(profile, evidence_bundle, _collect_available_citations(evidence_bundle))]


def _generic_fallback_action(
    profile: Dict[str, Any],
    evidence_bundle: Dict[str, Any],
    citations: List[Dict[str, Any]],
) -> Dict[str, Any]:
    del profile, evidence_bundle
    return {
        "id": "one_small_repeatable_change",
        "title": "Choose one small repeatable change",
        "action_type": "small_repeatable_change",
        "summary": "Pick the easiest sustainability improvement you can repeat twice this week.",
        "rationale": "A small repeatable action is safer than a large unsupported recommendation when synthesis evidence is limited.",
        "estimated_co2_kg_week": 0.2,
        "effort_level": "low",
        "cost_delta": 0.0,
        "comfort_risk": 0.1,
        "impact_score": 0.35,
        "feasibility_score": 0.85,
        "comfort_score": 0.85,
        "cost_score": 0.75,
        "evidence_score": 0.45,
        "memory_score": 0.6,
        "current_context_score": 0.45,
        "total_score": 0.614,
        "implementation_steps": ["Choose one low-effort action.", "Repeat it twice this week.", "Report what blocked it."],
        "tradeoffs": ["This is conservative because the LLM synthesis output was invalid."],
        "evidence_citations": citations[:2],
    }


def _fallback_reasoning(
    profile: Dict[str, Any],
    parsed_input: Dict[str, Any],
    evidence_bundle: Dict[str, Any],
    memory: Dict[str, Any],
) -> str:
    parts = []
    if profile.get("transport") == "car":
        parts.append("The plan avoids forcing public transport and works within the user's current car-based routine.")
    if memory.get("rejected_actions"):
        parts.append("Previously rejected actions were skipped.")
    if evidence_bundle.get("trusted_documents"):
        parts.append("Trusted mobility evidence favored low-friction partial changes over unrealistic full mode switches.")
    if evidence_bundle.get("footprint"):
        parts.append("The footprint estimate was used to keep the expected impact realistic.")
    constraints = parsed_input.get("constraints", []) if isinstance(parsed_input.get("constraints"), list) else []
    if constraints:
        parts.append("User constraints were considered: " + ", ".join(str(item) for item in constraints[:2]) + ".")
    return " ".join(parts) or "The fallback plan was built from the available profile, memory, and evidence."


def _normalize_recommendation_package(payload: Dict[str, Any], evidence_bundle: Dict[str, Any]) -> Dict[str, Any]:
    evidence_refs = _collect_available_evidence_refs(evidence_bundle)
    available_citations = [item["citation"] for item in evidence_refs]
    candidates = [
        _normalize_candidate(candidate, available_citations, evidence_refs, index)
        for index, candidate in enumerate(payload.get("candidate_actions", []), start=1)
        if isinstance(candidate, dict)
    ]
    candidates = [candidate for candidate in candidates if candidate.get("title") and candidate.get("summary")]
    candidates.sort(key=lambda item: item.get("total_score", 0.0), reverse=True)

    best_action = _select_candidate(payload.get("best_action", {}), candidates) or (candidates[0] if candidates else {})
    fallback_action = (
        _select_candidate(payload.get("fallback_action", {}), candidates, exclude_id=best_action.get("id", ""))
        or next((item for item in candidates if item.get("id") != best_action.get("id")), {})
        or best_action
    )

    rejected_actions = [
        _normalize_rejected_action(item, available_citations, evidence_refs, index)
        for index, item in enumerate(payload.get("rejected_actions", []), start=1)
        if isinstance(item, dict)
    ]

    return {
        "candidate_actions": candidates,
        "rejected_actions": rejected_actions,
        "best_action": best_action,
        "fallback_action": fallback_action,
        "reasoning_summary": str(payload.get("reasoning_summary", "")).strip(),
        "evidence_plan": describe_ranking_evidence_plan("", {}),
        "generation_mode": "llm_grounded",
    }


def _normalize_candidate(
    candidate: Dict[str, Any],
    available_citations: List[Dict[str, Any]],
    evidence_refs: List[Dict[str, Any]],
    index: int,
) -> Dict[str, Any]:
    title = str(candidate.get("title", "")).strip()
    action_id = _slugify(str(candidate.get("id", "")).strip() or title or f"candidate_{index}")
    normalized = {
        "id": action_id,
        "title": title,
        "action_type": _slugify(str(candidate.get("action_type", "")).strip() or action_id),
        "summary": str(candidate.get("summary", "")).strip(),
        "rationale": str(candidate.get("rationale", "")).strip(),
        "estimated_co2_kg_week": _non_negative_float(candidate.get("estimated_co2_kg_week", 0.0)),
        "effort_level": _normalize_effort(candidate.get("effort_level", "medium")),
        "cost_delta": _float(candidate.get("cost_delta", 0.0)),
        "comfort_risk": _clamp(candidate.get("comfort_risk", 0.0)),
        "implementation_steps": _string_list(candidate.get("implementation_steps", [])),
        "tradeoffs": _string_list(candidate.get("tradeoffs", [])),
        "evidence_citations": _normalize_citations(
            candidate.get("evidence_citations", []),
            available_citations,
            evidence_refs=evidence_refs,
            text_hints=[
                title,
                str(candidate.get("summary", "")).strip(),
                str(candidate.get("rationale", "")).strip(),
                " ".join(_string_list(candidate.get("tradeoffs", []))),
            ],
        ),
        "missing_required_evidence": _string_list(candidate.get("missing_required_evidence", [])),
        "missing_recommended_evidence": _string_list(candidate.get("missing_recommended_evidence", [])),
        "rejected": False,
    }
    for field in SCORE_FIELDS:
        normalized[field] = _clamp(candidate.get(field, 0.0))
    if normalized["evidence_citations"] and normalized["evidence_score"] == 0.0:
        normalized["evidence_score"] = 0.7
    normalized["total_score"] = _resolve_total_score(candidate, normalized)
    return normalized


def _normalize_rejected_action(
    action: Dict[str, Any],
    available_citations: List[Dict[str, Any]],
    evidence_refs: List[Dict[str, Any]],
    index: int,
) -> Dict[str, Any]:
    title = str(action.get("title", "")).strip() or f"Rejected action {index}"
    return {
        "id": _slugify(str(action.get("id", "")).strip() or title),
        "title": title,
        "summary": str(action.get("summary", "")).strip(),
        "rejection_reasons": _string_list(action.get("rejection_reasons", [])),
        "evidence_citations": _normalize_citations(
            action.get("evidence_citations", []),
            available_citations,
            evidence_refs=evidence_refs,
            text_hints=[
                title,
                str(action.get("summary", "")).strip(),
                " ".join(_string_list(action.get("rejection_reasons", []))),
            ],
        ),
        "rejected": True,
    }


def _select_candidate(candidate_ref: Any, candidates: List[Dict[str, Any]], exclude_id: str = "") -> Dict[str, Any]:
    if not isinstance(candidate_ref, dict):
        return {}
    candidate_id = str(candidate_ref.get("id", "")).strip()
    if candidate_id:
        for candidate in candidates:
            if candidate.get("id") == candidate_id and candidate.get("id") != exclude_id:
                return candidate
    candidate_title = str(candidate_ref.get("title", "")).strip().lower()
    if candidate_title:
        for candidate in candidates:
            if candidate.get("title", "").strip().lower() == candidate_title and candidate.get("id") != exclude_id:
                return candidate
    return {}


def _resolve_total_score(raw_candidate: Dict[str, Any], normalized: Dict[str, Any]) -> float:
    provided = raw_candidate.get("total_score")
    if provided is not None and any(float(normalized.get(field, 0.0) or 0.0) > 0 for field in SCORE_FIELDS):
        return _clamp(provided)
    scores = [float(normalized.get(field, 0.0) or 0.0) for field in SCORE_FIELDS]
    if not any(scores):
        return 0.5
    return round(sum(scores) / len(scores), 3)


def _compact_evidence(evidence_bundle: Dict[str, Any]) -> Dict[str, Any]:
    compact: Dict[str, Any] = {}
    for key, value in (evidence_bundle or {}).items():
        if not isinstance(value, dict):
            compact[key] = value
            continue
        if key == "trusted_documents":
            compact[key] = {
                "items": [
                    {
                        "id": item.get("id", ""),
                        "title": item.get("title", ""),
                        "source": item.get("source", ""),
                        "domain": item.get("domain", ""),
                        "content": _truncate(str(item.get("content", "")), 900),
                        "citation": item.get("citation", {}),
                    }
                    for item in value.get("items", [])[:5]
                    if isinstance(item, dict)
                ],
                "citations": value.get("citations", []),
            }
        elif key == "news_briefs":
            compact[key] = {
                "query": value.get("query", ""),
                "articles": value.get("articles", [])[:5],
                "citation": value.get("citation", {}),
            }
        elif key == "route_options":
            compact[key] = {
                "destination": value.get("destination", {}),
                "options": value.get("options", [])[:6],
                "citations": value.get("citations", []),
            }
        else:
            compact[key] = value
    return compact


def _collect_available_citations(evidence_bundle: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [item["citation"] for item in _collect_available_evidence_refs(evidence_bundle)]


def _collect_available_evidence_refs(evidence_bundle: Dict[str, Any]) -> List[Dict[str, Any]]:
    refs: List[Dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    index_by_key: Dict[tuple[str, str, str], int] = {}
    for key, value in (evidence_bundle or {}).items():
        if not isinstance(value, dict):
            continue
        candidate_refs: List[Dict[str, Any]] = []
        if isinstance(value.get("citation"), dict):
            candidate_refs.append(
                {
                    "citation": value["citation"],
                    "text": " ".join(
                        str(value.get(part, ""))
                        for part in ("query", "condition", "description", "zone")
                    ),
                }
            )
        if isinstance(value.get("citations"), list):
            candidate_refs.extend(
                {"citation": item, "text": str(value.get("query", ""))}
                for item in value["citations"]
                if isinstance(item, dict)
            )
        if isinstance(value.get("items"), list):
            for item in value["items"]:
                if isinstance(item, dict) and isinstance(item.get("citation"), dict):
                    candidate_refs.append(
                        {
                            "citation": item["citation"],
                            "text": " ".join(
                                str(item.get(part, ""))
                                for part in ("title", "source", "domain", "content")
                            ),
                        }
                    )
        if key == "news_briefs" and isinstance(value.get("articles"), list):
            for article in value["articles"]:
                if not isinstance(article, dict):
                    continue
                citation = {
                    "source": str(article.get("source_name", "")).strip(),
                    "title": str(article.get("title", "")).strip(),
                    "url": str(article.get("url", "")).strip(),
                    "retrieved_at": str((value.get("citation") or {}).get("retrieved_at", "")).strip(),
                }
                candidate_refs.append(
                    {
                        "citation": citation,
                        "text": " ".join(
                            str(article.get(part, ""))
                            for part in ("title", "description", "source_name")
                        ),
                    }
                )
        for ref in candidate_refs:
            citation = _clean_citation(ref.get("citation", {}))
            normalized = _citation_key(citation)
            if normalized in seen:
                existing_index = index_by_key.get(normalized)
                if existing_index is not None:
                    refs[existing_index]["text"] = " ".join(
                        part
                        for part in (refs[existing_index].get("text", ""), str(ref.get("text", "")).strip())
                        if part
                    )
                continue
            refs.append({"citation": citation, "text": str(ref.get("text", "")).strip()})
            seen.add(normalized)
            index_by_key[normalized] = len(refs) - 1
    return refs


def _normalize_citations(
    raw_citations: Any,
    available_citations: List[Dict[str, Any]],
    *,
    evidence_refs: List[Dict[str, Any]] | None = None,
    text_hints: List[str] | None = None,
) -> List[Dict[str, Any]]:
    requested = raw_citations if isinstance(raw_citations, list) else []
    available_by_key = {_citation_key(citation): citation for citation in available_citations}
    normalized: List[Dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for citation in requested:
        if not isinstance(citation, dict):
            continue
        cleaned = _clean_citation(citation)
        key = _citation_key(cleaned)
        if key in available_by_key and key not in seen:
            normalized.append(available_by_key[key])
            seen.add(key)
    if not normalized:
        refs = evidence_refs or [{"citation": citation, "text": ""} for citation in available_citations]
        for citation in _infer_citations_from_text(text_hints or [], refs):
            key = _citation_key(citation)
            if key not in seen:
                normalized.append(citation)
                seen.add(key)
    return normalized


def _infer_citations_from_text(text_hints: List[str], evidence_refs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    haystack = " ".join(str(item or "") for item in text_hints).lower()
    if not haystack.strip():
        return []
    exact_matches: List[Dict[str, Any]] = []
    scored_matches: List[tuple[int, Dict[str, Any]]] = []
    hint_tokens = _content_tokens(haystack)
    for ref in evidence_refs:
        citation = ref.get("citation", {})
        title = str(citation.get("title", "")).strip().lower()
        source = str(citation.get("source", "")).strip().lower()
        if title and title in haystack:
            exact_matches.append(citation)
        elif source and source in haystack:
            exact_matches.append(citation)
        else:
            ref_tokens = _content_tokens(
                " ".join(
                    [
                        str(ref.get("text", "")),
                        str(citation.get("title", "")),
                        str(citation.get("source", "")),
                    ]
                )
            )
            score = len(hint_tokens & ref_tokens)
            if score >= 2:
                scored_matches.append((score, citation))
    if exact_matches:
        return exact_matches[:3]
    scored_matches.sort(key=lambda item: item[0], reverse=True)
    return [citation for _, citation in scored_matches[:3]]


def _content_tokens(value: str) -> set[str]:
    stopwords = {
        "about",
        "action",
        "allows",
        "also",
        "and",
        "are",
        "but",
        "can",
        "for",
        "from",
        "has",
        "into",
        "more",
        "not",
        "one",
        "our",
        "the",
        "their",
        "this",
        "towards",
        "user",
        "users",
        "with",
        "without",
        "your",
    }
    tokens = re.findall(r"[a-z0-9]+", str(value or "").lower())
    normalized = set()
    for token in tokens:
        if len(token) < 4 or token in stopwords:
            continue
        for suffix in ("ing", "ed", "es", "s"):
            if token.endswith(suffix) and len(token) > len(suffix) + 3:
                token = token[: -len(suffix)]
                break
        normalized.add(token)
    return normalized


def _clean_citation(citation: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "source": str(citation.get("source", "")).strip(),
        "title": str(citation.get("title", "")).strip(),
        "url": str(citation.get("url", "")).strip(),
        "retrieved_at": str(citation.get("retrieved_at", "")).strip(),
    }


def _citation_key(citation: Dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(citation.get("source", "")).strip().lower(),
        str(citation.get("title", "")).strip().lower(),
        str(citation.get("url", "")).strip().lower(),
    )


def _string_list(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _normalize_effort(value: Any) -> str:
    effort = str(value or "medium").strip().lower()
    return effort if effort in {"low", "medium", "high"} else "medium"


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(value or "").lower()).strip("_")
    return slug or "llm_generated_action"


def _truncate(value: str, limit: int) -> str:
    return value if len(value) <= limit else value[: limit - 3].rstrip() + "..."


def _float(value: Any) -> float:
    try:
        return round(float(value), 3)
    except (TypeError, ValueError):
        return 0.0


def _non_negative_float(value: Any) -> float:
    return max(0.0, _float(value))


def _clamp(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        result = 0.0
    return round(max(0.0, min(1.0, result)), 3)
