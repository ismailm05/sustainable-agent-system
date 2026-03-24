"""Retriever utilities backed by ChromaDB and SentenceTransformers."""

from __future__ import annotations

import contextlib
import io
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List


DEFAULT_COLLECTION = "sustainability_knowledge"
DEFAULT_MODEL = "all-MiniLM-L6-v2"
LOGGER = logging.getLogger(__name__)


@dataclass
class RetrievedDocument:
    """Simple container for retrieved text chunks."""

    document_id: str
    content: str
    distance: float


class SustainabilityRetriever:
    """Load a text knowledge base and expose top-k retrieval."""

    def __init__(
        self,
        knowledge_base_path: str | Path | None = None,
        persist_directory: str | Path | None = None,
        embedding_model_name: str = DEFAULT_MODEL,
        collection_name: str = DEFAULT_COLLECTION,
    ) -> None:
        base_dir = Path(__file__).resolve().parent
        self.knowledge_base_path = Path(knowledge_base_path or base_dir / "knowledge_base.txt")
        self.persist_directory = Path(persist_directory or base_dir / "chroma_store")
        self.embedding_model_name = embedding_model_name
        self.collection_name = collection_name
        self._collection = None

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
        if collection.count() == 0:
            self._seed_collection(collection)
        LOGGER.debug(
            "Initialized retriever collection '%s' with model '%s'.",
            self.collection_name,
            self.embedding_model_name,
        )
        return collection

    def _seed_collection(self, collection) -> None:
        raw_text = self.knowledge_base_path.read_text(encoding="utf-8")
        chunks = [chunk.strip() for chunk in raw_text.split("\n\n") if chunk.strip()]
        ids = [f"doc-{index}" for index, _ in enumerate(chunks, start=1)]
        metadatas = [{"source": str(self.knowledge_base_path.name)} for _ in chunks]
        collection.add(ids=ids, documents=chunks, metadatas=metadatas)

    @property
    def collection(self):
        if self._collection is None:
            self._collection = self._build_collection()
        return self._collection

    def retrieve(self, query: str, top_k: int = 2) -> List[RetrievedDocument]:
        """Return the top-k relevant chunks for the query."""

        result = self.collection.query(query_texts=[query], n_results=top_k)
        documents = result.get("documents", [[]])[0]
        ids = result.get("ids", [[]])[0]
        distances = result.get("distances", [[]])[0]
        return [
            RetrievedDocument(
                document_id=doc_id,
                content=document,
                distance=float(distance),
            )
            for doc_id, document, distance in zip(ids, documents, distances)
        ]
