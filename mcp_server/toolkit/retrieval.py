"""Trusted document retrieval for evidence-grounded recommendation work."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List

from rag.retriever import SustainabilityRetriever
from .shared import utc_now_iso


@lru_cache(maxsize=1)
def _get_retriever() -> SustainabilityRetriever:
    return SustainabilityRetriever()


def retrieve_trusted_documents(query: str, domain: str = "general", top_k: int = 5) -> Dict[str, Any]:
    cleaned_query = " ".join(part for part in (str(domain).strip(), str(query).strip()) if part).strip()
    if not cleaned_query:
        raise RuntimeError("A retrieval query is required.")
    normalized_domain = str(domain or "general").strip().lower() or "general"
    matches = _get_retriever().retrieve(
        cleaned_query,
        top_k=max(1, min(int(top_k), 8)),
        domain=normalized_domain,
    )
    items: List[Dict[str, Any]] = []
    citations: List[Dict[str, Any]] = []
    for match in matches:
        metadata = match.metadata or {}
        title = str(metadata.get("title", match.document_id)).strip()
        source = str(metadata.get("source", "Trusted local corpus")).strip()
        citation = {
            "source": source,
            "url": "",
            "retrieved_at": utc_now_iso(),
            "title": title,
        }
        item = {
            "id": match.document_id,
            "content": match.content,
            "distance": float(match.distance),
            "source": source,
            "title": title,
            "domain": str(metadata.get("domain", normalized_domain)).strip() or normalized_domain,
            "citation": citation,
        }
        items.append(item)
        citations.append(citation)

    return {
        "query": cleaned_query,
        "domain_filter": normalized_domain,
        "items": items,
        "citations": citations,
    }
