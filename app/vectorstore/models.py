"""Provider-independent vector search results and document records."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievedChunk:
    """A ranked text chunk returned by semantic search."""

    document_id: str
    document_name: str
    page_number: int
    chunk_id: str
    text: str
    score: float


@dataclass(frozen=True)
class StoredDocument:
    """A document represented by one or more stored chunks."""

    document_id: str
    document_name: str
    uploaded_at: str