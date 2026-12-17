"""Build a JSONL corpus file consumable by the retriever."""

from __future__ import annotations

import json
from pathlib import Path

from rag.ingest.clean_chunks import clean_and_chunk_sources
from rag.ingest.scrape_sources import load_curated_sources


def build_structured_corpus() -> Path:
    """Write the cleaned corpus to rag/knowledge_chunks.jsonl."""

    chunks = clean_and_chunk_sources(load_curated_sources())
    output_path = Path(__file__).resolve().parent.parent / "knowledge_chunks.jsonl"
    output_path.write_text(
        "\n".join(json.dumps(chunk, ensure_ascii=True) for chunk in chunks) + "\n",
        encoding="utf-8",
    )
    return output_path


if __name__ == "__main__":
    print(build_structured_corpus())
