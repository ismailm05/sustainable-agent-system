"""Retriever utilities backed by ChromaDB and SentenceTransformers."""

from __future__ import annotations

import contextlib
import io
import json
import logging
from dataclasses import dataclass
from hashlib import sha1
from pathlib import Path
from typing import Dict, List


DEFAULT_COLLECTION = "sustainability_knowledge"
DEFAULT_MODEL = "all-MiniLM-L6-v2"
LOGGER = logging.getLogger(__name__)


@dataclass
class RetrievedDocument:
    """Simple container for retrieved text chunks."""

    document_id: str
    content: str
    distance: float
    metadata: Dict[str, str] | None = None


def _title_from_chunk(chunk: str, index: int) -> str:
    first_line = chunk.splitlines()[0].strip() if chunk.splitlines() else ""
    return first_line.rstrip(":") or f"knowledge-chunk-{index}"


def _domain_from_chunk(chunk: str) -> str:
    lowered = chunk.lower()
    for domain, markers in {
        "mobility": ("mobility", "transport", "cycling", "walking", "route"),
        "energy": ("household energy", "grid", "electricity", "cooling", "heating", "standby"),
        "digital": ("digital", "streaming", "downloads", "background sync"),
    }.items():
        if any(marker in lowered for marker in markers):
            return domain
    return "general"


def _domain_matches(metadata: Dict[str, str] | None, requested_domain: str) -> bool:
    requested = str(requested_domain or "").strip().lower()
    if not requested or requested == "general":
        return True
    actual = str((metadata or {}).get("domain", "")).strip().lower()
    return actual in {requested, "general"}


class SustainabilityRetriever:
    """Load a text knowledge base and expose top-k retrieval."""

    def __init__(
        self,
        knowledge_base_path: str | Path | None = None,
        structured_knowledge_path: str | Path | None = None,
        persist_directory: str | Path | None = None,
        embedding_model_name: str = DEFAULT_MODEL,
        collection_name: str = DEFAULT_COLLECTION,
    ) -> None:
        base_dir = Path(__file__).resolve().parent
        self.knowledge_base_path = Path(knowledge_base_path or base_dir / "knowledge_base.txt")
        self.structured_knowledge_path = Path(
            structured_knowledge_path or base_dir / "knowledge_chunks.jsonl"
        )
        self.persist_directory = Path(persist_directory or base_dir / "chroma_store")
        self.embedding_model_name = embedding_model_name
        self.collection_name = collection_name
        self._collection = None
        self._manifest_path = self.persist_directory / "collection_manifest.json"
        self._loaded_signature = ""

    def _build_collection(self):
        import chromadb
        from chromadb.utils import embedding_functions

        client = chromadb.PersistentClient(path=str(self.persist_directory))

        # Some embedding backends print noisy model load reports directly to stdout/stderr.
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=self.embedding_model_name
            )

        collection = client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=embedding_function,
        )
        current_signature = self._knowledge_signature()
        stored_signature = self._read_manifest_signature()
        if collection.count() == 0 or stored_signature != current_signature:
            if collection.count() > 0:
                client.delete_collection(self.collection_name)
                collection = client.get_or_create_collection(
                    name=self.collection_name,
                    embedding_function=embedding_function,
                )
            self._seed_collection(collection)
            self._write_manifest_signature(current_signature)
        self._loaded_signature = current_signature
        LOGGER.debug(
            "Initialized retriever collection '%s' with model '%s'.",
            self.collection_name,
            self.embedding_model_name,
        )
        return collection

    def _seed_collection(self, collection) -> None:
        records = self._load_records()
        chunks = [record["content"] for record in records]
        ids = [record["id"] for record in records]
        metadatas = [record["metadata"] for record in records]
        collection.add(ids=ids, documents=chunks, metadatas=metadatas)

    def _load_records(self) -> List[Dict[str, Dict[str, str] | str]]:
        records: List[Dict[str, Dict[str, str] | str]] = []
        seen_ids: set[str] = set()
        if self.structured_knowledge_path.exists():
            for line in self.structured_knowledge_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                record_id = str(record["id"])
                if record_id in seen_ids:
                    continue
                seen_ids.add(record_id)
                records.append(
                    {
                        "id": record_id,
                        "content": str(record["content"]),
                        "metadata": {
                            "source": str(record.get("source", "curated_corpus")),
                            "title": str(record.get("title", record["id"])),
                            "domain": str(record.get("domain", "general")),
                        },
                    }
                )

        if self.knowledge_base_path.exists():
            raw_text = self.knowledge_base_path.read_text(encoding="utf-8")
            chunks = [chunk.strip() for chunk in raw_text.split("\n\n") if chunk.strip()]
            for index, chunk in enumerate(chunks, start=1):
                record_id = f"knowledge-base-{index}"
                if record_id in seen_ids:
                    continue
                records.append(
                    {
                        "id": record_id,
                        "content": chunk,
                        "metadata": {
                            "source": str(self.knowledge_base_path.name),
                            "title": _title_from_chunk(chunk, index),
                            "domain": _domain_from_chunk(chunk),
                        },
                    }
                )
        return records

    @property
    def collection(self):
        if self._collection is None or self._loaded_signature != self._knowledge_signature():
            self._collection = self._build_collection()
        return self._collection

    def retrieve(self, query: str, top_k: int = 2, domain: str | None = None) -> List[RetrievedDocument]:
        """Return the top-k relevant chunks for the query."""

        count = self.collection.count()
        if count <= 0:
            return []
        n_results = min(count, max(top_k, top_k * 4 if domain else top_k))
        result = self.collection.query(query_texts=[query], n_results=n_results)
        documents = result.get("documents", [[]])[0]
        ids = result.get("ids", [[]])[0]
        distances = result.get("distances", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        matches = [
            RetrievedDocument(
                document_id=doc_id,
                content=document,
                distance=float(distance),
                metadata=metadata if isinstance(metadata, dict) else None,
            )
            for doc_id, document, distance, metadata in zip(ids, documents, distances, metadatas)
        ]
        if domain:
            filtered = [match for match in matches if _domain_matches(match.metadata, domain)]
            if filtered:
                return filtered[:top_k]
        return matches[:top_k]

    def _knowledge_signature(self) -> str:
        payload = ""
        if self.structured_knowledge_path.exists():
            payload += self.structured_knowledge_path.read_text(encoding="utf-8")
        if self.knowledge_base_path.exists():
            payload += "\n" + self.knowledge_base_path.read_text(encoding="utf-8")
        return sha1(payload.encode("utf-8")).hexdigest()

    def _read_manifest_signature(self) -> str:
        if not self._manifest_path.exists():
            return ""
        try:
            payload = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return ""
        return str(payload.get("knowledge_signature", "")).strip()

    def _write_manifest_signature(self, signature: str) -> None:
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self._manifest_path.write_text(
            json.dumps({"knowledge_signature": signature}, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )
