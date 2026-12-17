"""Clean and chunk curated sustainability source notes."""

from __future__ import annotations

from typing import Any, Dict, List


def clean_and_chunk_sources(sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Turn curated source notes into retrieval-friendly chunks."""

    chunks: List[Dict[str, Any]] = []
    for source in sources:
        body = " ".join(str(source.get("content", "")).split())
        paragraphs = [part.strip() for part in body.split("||") if part.strip()]
        for index, paragraph in enumerate(paragraphs, start=source.get("first_chunk", 1)):
            chunks.append(
                {
                    "id": f"{source['id']}_chunk_{index}",
                    "title": source["title"],
                    "source": source["source"],
                    "domain": source["domain"],
                    "content": f"{source['title']}:\n{paragraph}",
                }
            )
    return chunks
