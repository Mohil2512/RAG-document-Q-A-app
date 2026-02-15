"""Chat and embedding adapters for supported model providers."""

import json
from collections.abc import Iterator
from typing import Any

import httpx
from anthropic import Anthropic
from openai import AzureOpenAI, OpenAI

from app.llm.client import ProviderUnavailableError


class OpenAIChatClient:
    """Chat adapter for OpenAI-compatible SDK clients."""

    def __init__(self, client: OpenAI | AzureOpenAI, model: str) -> None:
        self._client = client
        self._model = model

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Create a non-streaming chat completion."""
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content or ""

    def stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """Yield text deltas from an OpenAI-compatible streaming completion."""
        response = self._client.chat.completions.create(
            model=self._model,
            stream=True,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        for event in response:
            text = event.choices[0].delta.content
            if text:
                yield text


class OpenAIEmbeddingClient:
    """Embedding adapter for OpenAI-compatible SDK clients."""

    def __init__(self, client: OpenAI | AzureOpenAI, model: str) -> None:
        self._client = client
        self._model = model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts and preserve their original order."""
        if not texts:
            return []
        response = self._client.embeddings.create(model=self._model, input=texts)
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query."""
        return self.embed_texts([query])[0]


class AnthropicChatClient:
    """Chat adapter for Anthropic's Messages API."""

    def __init__(self, client: Anthropic, model: str) -> None:
        self._client = client
        self._model = model

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Create a non-streaming message response."""
        response = self._client.messages.create(
            model=self._model,
            max_tokens=2048,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return "".join(block.text for block in response.content if hasattr(block, "text"))

    def stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """Yield text deltas from Anthropic's Messages streaming API."""
        with self._client.messages.stream(
            model=self._model,
            max_tokens=2048,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        ) as response:
            yield from response.text_stream


class OllamaChatClient:
    """Chat adapter for a local Ollama server."""

    def __init__(
        self,
        base_url: str,
        model: str,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._client = http_client or httpx.Client(base_url=self._base_url, timeout=120)

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Create a non-streaming local chat response."""
        try:
            response = self._client.post(
                "/api/chat",
                json={
                    "model": self._model,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise ProviderUnavailableError(
                f"Ollama chat request failed at {self._base_url}. Start Ollama on the host and "
                f"run 'ollama pull {self._model}'."
            ) from error
        payload: dict[str, Any] = response.json()
        return str(payload.get("message", {}).get("content", ""))

    def stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """Yield text fragments from Ollama's newline-delimited chat stream."""
        with self._client.stream(
            "POST",
            "/api/chat",
            json={
                "model": self._model,
                "stream": True,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                payload: dict[str, Any] = json.loads(line)
                text = payload.get("message", {}).get("content", "")
                if text:
                    yield str(text)
                if payload.get("done"):
                    break


class OllamaEmbeddingClient:
    """Embedding adapter for Ollama's local embedding endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._client = http_client or httpx.Client(base_url=self._base_url, timeout=120)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed texts using Ollama's batch endpoint."""
        if not texts:
            return []
        try:
            response = self._client.post(
                "/api/embed", json={"model": self._model, "input": texts}
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise ProviderUnavailableError(
                f"Ollama embedding request failed at {self._base_url}. Start Ollama on the host "
                f"and run 'ollama pull {self._model}'."
            ) from error
        payload: dict[str, Any] = response.json()
        return [[float(value) for value in vector] for vector in payload["embeddings"]]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query."""
        return self.embed_texts([query])[0]