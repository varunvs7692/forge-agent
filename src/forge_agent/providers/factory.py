"""Factory creating the configured LLM provider."""

from __future__ import annotations

from forge_agent.core.config import ForgeSettings
from forge_agent.providers.anthropic_provider import AnthropicProvider
from forge_agent.providers.base import LLMProvider, ProviderFatalError
from forge_agent.providers.hf_provider import LocalTransformersProvider
from forge_agent.providers.openai_compat import OpenAICompatProvider
from forge_agent.providers.replay_provider import ReplayCodingProvider


def build_provider(settings: ForgeSettings) -> LLMProvider:
    """Instantiate an LLMProvider from ForgeSettings."""
    if settings.provider == "replay":
        return ReplayCodingProvider(model=settings.model)
    if settings.provider == "local_hf":
        return LocalTransformersProvider(model="HuggingFaceTB/SmolLM2-135M-Instruct")
    if settings.provider == "openai":
        if not settings.openai_api_key:
            raise ProviderFatalError("FORGE_OPENAI_API_KEY must be set when FORGE_PROVIDER=openai")
        return OpenAICompatProvider(
            api_key=settings.openai_api_key,
            model=settings.model,
            base_url=settings.openai_base_url,
        )
    if settings.provider == "ollama":
        return OpenAICompatProvider(
            api_key="ollama",
            model=settings.model,
            base_url=settings.ollama_base_url,
        )
    if settings.provider == "anthropic":
        if not settings.anthropic_api_key:
            raise ProviderFatalError(
                "FORGE_ANTHROPIC_API_KEY must be set when FORGE_PROVIDER=anthropic"
            )
        return AnthropicProvider(
            api_key=settings.anthropic_api_key,
            model=settings.model,
        )
    raise ProviderFatalError(f"Unsupported provider: {settings.provider}")
