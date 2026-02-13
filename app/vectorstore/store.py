"""Vector-store contract and persistent ChromaDB implementation."""

from datetime import UTC, datetime
from typing import Protocol

import chromadb

from app.services.ingestion import DocumentChunk
from app.vectorstore.models import RetrievedChunk, StoredDocument


class VectorStore(Protocol):
    """Storage operations required by document and retrieval services."""

    def add_document(
        self,
        document_id: str,
        document_name: str,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Persist all chunks and their vectors for one document."""

    def query(self, embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        """Return the closest stored chunks in descending similarity order."""

    def delete_document(self, document_id: str) -> None:
        """Delete every stored chunk belonging to a document."""

    def list_documents(self) -> list[StoredDocument]:
        """Return stored documents, newest first."""


class ChromaVectorStore:
    """Persistent local vector storage backed by a Chroma collection."""

    def __init__(self, persist_directory: str) -> None:
        self._client = chromadb.PersistentClient(path=persist_directory)
        self._collection = self._client.get_or_create_collection(
            name="documind_documents",
            metadata={"hnsw:space": "cosine"},
        )

    def add_document(
        self,
        document_id: str,
        document_name: str,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Persist chunks with source metadata and an upload timestamp."""
        if len(chunks) != len(embeddings):
            raise ValueError("Each document chunk must have exactly one embedding.")
        if not chunks:
            raise ValueError("A document must contain at least one text chunk.")

        uploaded_at = datetime.now(UTC).isoformat()
        self._collection.add(
            ids=[f"{document_id}:{chunk.chunk_id}" for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=embeddings,
            metadatas=[
                {
                    "document_id": document_id,
                    "document_name": document_name,
                    "page_number": chunk.page_number,
                    "chunk_id": chunk.chunk_id,
                    "uploaded_at": uploaded_at,
                }
                for chunk in chunks
            ],
        )

    def query(self, embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        """Search Chroma and convert cosine distance into a similarity score."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if self._collection.count() == 0:
            return []
        result = self._collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]
        return [
            RetrievedChunk(
                document_id=str(metadata["document_id"]),
                document_name=str(metadata["document_name"]),
                page_number=int(metadata["page_number"]),
                chunk_id=str(metadata["chunk_id"]),
                text=text,
                score=max(0.0, min(1.0, 1.0 - float(distance))),
            )
            for text, metadata, distance in zip(documents, metadatas, distances, strict=True)
        ]

    def delete_document(self, document_id: str) -> None:
        """Remove all chunks indexed under a document ID."""
        result = self._collection.get(where={"document_id": document_id}, include=[])
        if result["ids"]:
            self._collection.delete(ids=result["ids"])

    def list_documents(self) -> list[StoredDocument]:
        """Group indexed chunks into unique documents, newest upload first."""
        result = self._collection.get(include=["metadatas"])
        documents: dict[str, StoredDocument] = {}
        for metadata in result["metadatas"] or []:
            document_id = str(metadata["document_id"])
            documents[document_id] = StoredDocument(
                document_id=document_id,
                document_name=str(metadata["document_name"]),
                uploaded_at=str(metadata["uploaded_at"]),
            )
        return sorted(documents.values(), key=lambda document: document.uploaded_at, reverse=True)