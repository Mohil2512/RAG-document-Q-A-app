"""Tests for the document and question API routes with injected clients."""

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.llm.client import ProviderUnavailableError
from app.main import create_app
from app.models.qa import ConversationTurn
from app.services.ingestion import DocumentIngestionError, ExtractedPage
from app.services.qa import QuestionAnsweringService
from app.vectorstore.models import RetrievedChunk, StoredDocument


class FakeEmbeddingClient:
    """Deterministic embeddings for API tests."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return [1.0, 0.0]


class FakeLLMClient:
    """Captures prompt calls and returns a fixed response."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return "The launch was in 2024. [S1]"


class RewritingLLMClient(FakeLLMClient):
    """Returns a standalone query first, then the final answer."""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        if "Rewrite the latest question" in system_prompt:
            return "launch date"
        return "The launch was in 2024. [S1]"


class StreamingLLMClient(FakeLLMClient):
    """Yields a response in multiple token fragments."""

    def stream(self, system_prompt: str, user_prompt: str):
        yield "The launch "
        yield "was in 2024. [S1]"


class FakeVectorStore:
    """Small in-memory implementation of the vector-store contract."""

    def __init__(self, chunks: list[RetrievedChunk] | None = None) -> None:
        self.chunks = chunks or []
        self.documents: list[StoredDocument] = []
        self.added_chunks = []

    def add_document(self, document_id, document_name, chunks, embeddings) -> None:
        self.added_chunks = chunks
        self.documents.append(
            StoredDocument(document_id, document_name, "2026-11-30T00:00:00+00:00")
        )

    def query(self, embedding, top_k) -> list[RetrievedChunk]:
        return self.chunks[:top_k]

    def delete_document(self, document_id: str) -> None:
        self.documents = [
            document for document in self.documents if document.document_id != document_id
        ]

    def list_documents(self) -> list[StoredDocument]:
        return self.documents


def make_client(
    vector_store: FakeVectorStore,
    llm_client: FakeLLMClient | None = None,
) -> tuple[TestClient, FakeLLMClient]:
    """Build a test API with no external services."""
    model = llm_client or FakeLLMClient()
    application = create_app(
        settings=Settings(chroma_persist_directory="unused", retrieval_min_score=0.1),
        llm_client=model,
        embedding_client=FakeEmbeddingClient(),
        vector_store=vector_store,
    )
    return TestClient(application), model


def test_ask_returns_answer_and_ranked_sources() -> None:
    """The API returns model output alongside source citation metadata."""
    store = FakeVectorStore(
        [RetrievedChunk("doc-1", "guide.pdf", 2, "p2-c0", "Launch date: 2024.", 0.91)]
    )
    client, model = make_client(store)

    response = client.post("/ask", json={"question": "When was launch?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "The launch was in 2024. [S1]",
        "sources": [
            {
                "document": "guide.pdf",
                "page": 2,
                "snippet": "Launch date: 2024.",
                "score": 0.91,
            }
        ],
    }
    assert "Launch date: 2024." in model.calls[0][1]


def test_ask_returns_not_found_without_calling_llm() -> None:
    """No retrieved context produces the exact fallback instead of a guess."""
    client, model = make_client(FakeVectorStore())

    response = client.post("/ask", json={"question": "A question with no matching source"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "I couldn't find this in the uploaded documents",
        "sources": [],
    }
    assert model.calls == []


def test_upload_and_list_documents(monkeypatch) -> None:
    """Upload stores extracted chunks and returns the sanitized document name."""
    store = FakeVectorStore()
    client, _ = make_client(store)
    monkeypatch.setattr(
        "app.api.documents.extract_pdf_pages",
        lambda filename, content, max_size_bytes: [ExtractedPage(1, "Indexed text")],
    )

    response = client.post(
        "/documents",
        files={"file": (r"C:\\private\\guide.pdf", b"pdf", "application/pdf")},
    )

    assert response.status_code == 201
    assert response.json()["name"] == "guide.pdf"
    assert response.json()["chunks"] == 1
    listed = client.get("/documents")
    assert listed.status_code == 200
    assert listed.json()[0]["id"] == response.json()["id"]
    assert store.added_chunks[0].text == "Indexed text"


def test_upload_maps_document_validation_to_bad_request(monkeypatch) -> None:
    """Document validation errors use the centralized client error response."""
    client, _ = make_client(FakeVectorStore())

    def reject_upload(filename: str, content: bytes, max_size_bytes: int) -> list[ExtractedPage]:
        raise DocumentIngestionError("Only PDF files are accepted.")

    monkeypatch.setattr("app.api.documents.extract_pdf_pages", reject_upload)
    response = client.post(
        "/documents",
        files={"file": ("bad.txt", b"text", "text/plain")},
    )

    assert response.status_code == 400
    assert response.json() == {
        "error": {"code": "invalid_document", "message": "Only PDF files are accepted."}
    }


def test_upload_maps_embedding_provider_failure_to_actionable_503(monkeypatch) -> None:
    """The UI receives the model-service setup error rather than a generic 500."""
    client, _ = make_client(FakeVectorStore())
    monkeypatch.setattr(
        "app.api.documents.extract_pdf_pages",
        lambda filename, content, max_size_bytes: [ExtractedPage(1, "Indexed text")],
    )

    class UnavailableEmbeddingClient(FakeEmbeddingClient):
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            raise ProviderUnavailableError(
                "Ollama embedding request failed. Start Ollama and run "
                "'ollama pull nomic-embed-text'."
            )

    client.app.state.embedding_client = UnavailableEmbeddingClient()
    response = client.post("/documents", files={"file": ("guide.pdf", b"pdf", "application/pdf")})

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "provider_unavailable"
    assert "ollama pull nomic-embed-text" in response.json()["error"]["message"]


def test_ask_stream_emits_source_tokens_and_final_answer() -> None:
    """Streaming providers return source metadata before token events."""
    store = FakeVectorStore(
        [RetrievedChunk("doc-1", "guide.pdf", 2, "p2-c0", "Launch date: 2024.", 0.91)]
    )
    client, _ = make_client(store, StreamingLLMClient())

    response = client.post("/ask?stream=true", json={"question": "When was launch?"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text.index("event: sources") < response.text.index("event: token")
    assert '"token": "The launch "' in response.text
    assert '"answer": "The launch was in 2024. [S1]"' in response.text


def test_ask_stream_falls_back_to_single_completion() -> None:
    """A client without a stream method still receives a valid SSE answer."""
    store = FakeVectorStore(
        [RetrievedChunk("doc-1", "guide.pdf", 2, "p2-c0", "Launch date: 2024.", 0.91)]
    )
    client, model = make_client(store)

    response = client.post("/ask?stream=true", json={"question": "When was launch?"})

    assert response.status_code == 200
    assert response.text.count("event: token") == 1
    assert "The launch was in 2024. [S1]" in response.text
    assert len(model.calls) == 1


def test_follow_up_is_rewritten_before_embedding() -> None:
    """The latest question is rewritten from the last conversation turns."""
    store = FakeVectorStore(
        [RetrievedChunk("doc-1", "guide.pdf", 2, "p2-c0", "Launch date: 2024.", 0.91)]
    )
    model = RewritingLLMClient()
    embedding = FakeEmbeddingClient()
    service = QuestionAnsweringService(model, embedding, store)
    history = [
        ConversationTurn(role="user", content="When did the launch happen?"),
        ConversationTurn(role="assistant", content="It happened in 2024. [S1]"),
    ]

    response = service.ask("What month?", history)

    assert response.sources[0].page == 2
    assert embedding.queries == ["launch date"]
    assert model.calls[0][0].startswith("Rewrite the latest question")
    assert model.calls[1][0].startswith("Answer questions")


def test_delete_document_removes_it_and_unknown_id_returns_404() -> None:
    """The delete route removes stored documents and reports unknown IDs."""
    store = FakeVectorStore()
    store.documents.append(StoredDocument("doc-1", "guide.pdf", "2026-11-30T00:00:00+00:00"))
    client, _ = make_client(store)

    deleted = client.delete("/documents/doc-1")
    missing = client.delete("/documents/unknown")

    assert deleted.status_code == 204
    assert store.documents == []
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"