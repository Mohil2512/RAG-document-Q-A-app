"""Construct provider clients from validated runtime settings."""

from anthropic import Anthropic
from openai import AzureOpenAI, OpenAI

from app.core.config import Settings, get_settings
from app.llm.client import EmbeddingClient, LLMClient
from app.llm.providers import (
    AnthropicChatClient,
    OllamaChatClient,
    OllamaEmbeddingClient,
    OpenAIChatClient,
    OpenAIEmbeddingClient,
)


def _secret_value(secret: object | None, setting_name: str) -> str:
    """Unwrap a configured secret or raise a safe configuration error."""
    if secret is None:
        raise ValueError(f"{setting_name} must be configured for the selected provider.")
    return secret.get_secret_value()  # type: ignore[union-attr]


def _azure_client(settings: Settings) -> AzureOpenAI:
    """Build a shared Azure SDK client after checking required settings."""
    if not settings.azure_openai_endpoint:
        raise ValueError("AZURE_OPENAI_ENDPOINT must be configured for azure_openai.")
    return AzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=_secret_value(settings.azure_openai_api_key, "AZURE_OPENAI_API_KEY"),
        api_version=settings.azure_openai_api_version,
    )


def create_llm_client(settings: Settings | None = None) -> LLMClient:
    """Create the configured chat provider; callers may inject a test double instead."""
    config = settings or get_settings()
    if config.llm_provider == "azure_openai":
        if not config.azure_openai_chat_deployment:
            raise ValueError("AZURE_OPENAI_CHAT_DEPLOYMENT must be configured for azure_openai.")
        return OpenAIChatClient(_azure_client(config), config.azure_openai_chat_deployment)
    if config.llm_provider == "openai":
        client = OpenAI(api_key=_secret_value(config.openai_api_key, "OPENAI_API_KEY"))
        return OpenAIChatClient(client, config.openai_chat_model)
    if config.llm_provider == "anthropic":
        client = Anthropic(api_key=_secret_value(config.anthropic_api_key, "ANTHROPIC_API_KEY"))
        return AnthropicChatClient(client, config.anthropic_chat_model)
    return OllamaChatClient(config.ollama_base_url, config.ollama_chat_model)


def create_embedding_client(settings: Settings | None = None) -> EmbeddingClient:
    """Create the embedding provider selected by the configured LLM provider."""
    config = settings or get_settings()
    if config.llm_provider == "azure_openai":
        if not config.azure_openai_embedding_deployment:
            raise ValueError(
                "AZURE_OPENAI_EMBEDDING_DEPLOYMENT must be configured for azure_openai."
            )
        return OpenAIEmbeddingClient(
            _azure_client(config), config.azure_openai_embedding_deployment
        )
    if config.llm_provider == "openai":
        client = OpenAI(api_key=_secret_value(config.openai_api_key, "OPENAI_API_KEY"))
        return OpenAIEmbeddingClient(client, config.openai_embedding_model)
    # Anthropic does not expose a general-purpose embedding API; use its configured local Ollama.
    return OllamaEmbeddingClient(config.ollama_base_url, config.ollama_embedding_model)