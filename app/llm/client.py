"""Provider-neutral contracts for chat completion and text embeddings."""

from collections.abc import Iterator
from typing import Protocol


class ProviderUnavailableError(RuntimeError):
    """Raised when a configured model provider cannot serve a request."""


class LLMClient(Protocol):
    """Interface implemented by each supported chat provider."""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Return a model response for the supplied system and user prompts."""


class EmbeddingClient(Protocol):
    """Interface for embedding document and query text."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return one vector for each input text, preserving input order."""

    def embed_query(self, query: str) -> list[float]:
        """Return a vector for one search query."""


class StreamingLLMClient(LLMClient, Protocol):
    """Optional streaming contract implemented by providers that support tokens."""

    def stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """Yield generated text fragments in order."""