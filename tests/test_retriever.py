from mcp_server.toolkit import retrieval
from rag.retriever import SustainabilityRetriever


def test_retriever_loads_structured_chunks_and_plain_knowledge_base() -> None:
    retriever = SustainabilityRetriever()
    records = retriever._load_records()

    ids = {record["id"] for record in records}
    assert "ademe_mobility_chunk_1" in ids
    assert any(str(record["id"]).startswith("knowledge-base-") for record in records)
    assert any(record["metadata"]["source"] == "knowledge_base.txt" for record in records)


def test_retrieve_trusted_documents_passes_domain_filter(monkeypatch) -> None:
    calls = {}

    class FakeRetriever:
        def retrieve(self, query: str, top_k: int, domain: str):
            calls["query"] = query
            calls["top_k"] = top_k
            calls["domain"] = domain
            return []

    monkeypatch.setattr(retrieval, "_get_retriever", lambda: FakeRetriever())

    result = retrieval.retrieve_trusted_documents("meal planning", domain="food", top_k=3)

    assert calls["domain"] == "food"
    assert calls["top_k"] == 3
    assert result["domain_filter"] == "food"
