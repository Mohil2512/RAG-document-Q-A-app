"""Tests for persistent Chroma vector search."""

from app.services.ingestion import DocumentChunk
from app.vectorstore.store import ChromaVectorStore


def test_chroma_ranks_matching_chunk_and_deletes_document(tmp_path) -> None:
    """Semantic ranking preserves source metadata and deletion removes vectors."""
    store = ChromaVectorStore(str(tmp_path / "chroma"))
    chunks = [
        DocumentChunk("alpha.pdf", 2, "p2-c0", "matching content"),
        DocumentChunk("alpha.pdf", 5, "p5-c0", "unrelated content"),
    ]
    store.add_document("doc-1", "alpha.pdf", chunks, [[1.0, 0.0], [0.0, 1.0]])

    results = store.query([1.0, 0.0], top_k=2)

    assert [result.text for result in results] == ["matching content", "unrelated content"]
    assert results[0].document_id == "doc-1"
    assert results[0].document_name == "alpha.pdf"
    assert results[0].page_number == 2
    assert results[0].score > results[1].score
    assert len(store.query([1.0, 0.0], top_k=5)) == 2
    assert [document.document_id for document in store.list_documents()] == ["doc-1"]

    store.delete_document("doc-1")

    assert store.query([1.0, 0.0], top_k=2) == []
    assert store.list_documents() == []