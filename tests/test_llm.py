"""Tests for provider adapters and provider selection."""

from types import SimpleNamespace

import httpx
import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.llm.client import ProviderUnavailableError
from app.llm.factory import create_embedding_client, create_llm_client
from app.llm.providers import OllamaChatClient, OllamaEmbeddingClient, OpenAIEmbeddingClient


def test_openai_embedding_client_preserves_input_order() -> None:
    """Embedding results are returned in the order texts were submitted."""
    client = SimpleNamespace(
        embeddings=SimpleNamespace(
            create=lambda **_: SimpleNamespace(
                data=[
                    SimpleNamespace(index=1, embedding=[0.0, 1.0]),
                    SimpleNamespace(index=0, embedding=[1.0, 0.0]),
                ]
            )
        )
    )

    embeddings = OpenAIEmbeddingClient(client, "fake-model").embed_texts(["a", "b"])

    assert embeddings == [[1.0, 0.0], [0.0, 1.0]]


def test_ollama_chat_client_sends_system_and_user_prompts() -> None:
    """Ollama receives separate system and user messages without streaming."""
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"message": {"content": "Grounded"}})

    client = httpx.Client(
        base_url="http://ollama.test",
        transport=httpx.MockTransport(respond),
    )
    result = OllamaChatClient("http://ollama.test", "test-model", client).complete(
        "system rules", "question"
    )

    assert result == "Grounded"
    assert requests[0].url.path == "/api/chat"
    assert requests[0].read() == (
        b'{"model":"test-model","stream":false,"messages":'
        b'[{"role":"system","content":"system rules"},{"role":"user","content":"question"}]}'
    )
    client.close()


def test_ollama_embedding_client_returns_vectors() -> None:
    """Ollama batch embedding responses are converted to float vectors."""
    client = httpx.Client(
        base_url="http://ollama.test",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, json={"embeddings": [[1, 0], [0, 1]]})
        ),
    )

    embeddings = OllamaEmbeddingClient("http://ollama.test", "embed-model", client).embed_texts(
        ["first", "second"]
    )

    assert embeddings == [[1.0, 0.0], [0.0, 1.0]]
    client.close()


def test_ollama_embedding_client_reports_unavailable_provider() -> None:
    """Connection and missing-model errors include actionable setup guidance."""
    client = httpx.Client(
        base_url="http://ollama.test",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(404, json={"error": "model not found"})
        ),
    )

    with pytest.raises(ProviderUnavailableError, match="ollama pull embed-model"):
        OllamaEmbeddingClient("http://ollama.test", "embed-model", client).embed_texts(["text"])

    client.close()


def test_ollama_chat_client_streams_text_fragments() -> None:
    """Newline-delimited Ollama events become ordered answer fragments."""
    client = httpx.Client(
        base_url="http://ollama.test",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                content=(
                    b'{"message":{"content":"Grounded "},"done":false}\n'
                    b'{"message":{"content":"answer"},"done":true}\n'
                ),
            )
        ),
    )

    tokens = list(OllamaChatClient("http://ollama.test", "test-model", client).stream("sys", "q"))

    assert tokens == ["Grounded ", "answer"]
    client.close()


def test_provider_factory_selects_ollama_clients() -> None:
    """Ollama is selected without requiring API credentials."""
    settings = Settings(llm_provider="ollama")

    assert isinstance(create_llm_client(settings), OllamaChatClient)
    assert isinstance(create_embedding_client(settings), OllamaEmbeddingClient)


def test_anthropic_uses_configured_ollama_embeddings() -> None:
    """Anthropic chat uses local embeddings because Anthropic has no embedding API."""
    settings = Settings(
        llm_provider="anthropic",
        anthropic_api_key=SecretStr("test-key"),
    )

    assert isinstance(create_embedding_client(settings), OllamaEmbeddingClient)


def test_openai_provider_requires_an_api_key() -> None:
    """Missing provider credentials fail before any request is attempted."""
    settings = Settings(llm_provider="openai")

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        create_llm_client(settings)