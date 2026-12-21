"""Multi-provider fallback wrappers for resilient LLM and embedding calls."""

import logging
from collections.abc import AsyncGenerator

from app.core.exceptions import ConfigurationError, ProviderError
from app.services.providers.base import EmbeddingProvider, LLMProvider

logger = logging.getLogger(__name__)


class FallbackEmbeddingProvider(EmbeddingProvider):
    """Tries embedding providers in order, failing over immediately on ProviderError."""

    def __init__(self, providers: list[EmbeddingProvider]) -> None:
        if not providers:
            raise ConfigurationError("FallbackEmbeddingProvider requires at least one provider.")
        super().__init__(model_name=providers[0].model_name, dimension=providers[0].dimension)
        self.providers = list(providers)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        last_error: ProviderError | None = None
        for idx, provider in enumerate(self.providers):
            try:
                return await provider.embed_texts(texts)
            except ProviderError as exc:
                last_error = exc
                if idx < len(self.providers) - 1:
                    logger.warning(
                        "Embedding provider %s (%s) failed (%s). Falling back to %s.",
                        type(provider).__name__,
                        provider.model_name,
                        exc.message,
                        type(self.providers[idx + 1]).__name__,
                    )
        assert last_error is not None
        raise last_error

    async def embed_query(self, query: str) -> list[float]:
        last_error: ProviderError | None = None
        for idx, provider in enumerate(self.providers):
            try:
                return await provider.embed_query(query)
            except ProviderError as exc:
                last_error = exc
                if idx < len(self.providers) - 1:
                    logger.warning(
                        "Embedding provider %s (%s) failed (%s). Falling back to %s.",
                        type(provider).__name__,
                        provider.model_name,
                        exc.message,
                        type(self.providers[idx + 1]).__name__,
                    )
        assert last_error is not None
        raise last_error


class FallbackLLMProvider(LLMProvider):
    """Tries LLM providers in order, failing over immediately on ProviderError."""

    def __init__(self, providers: list[LLMProvider]) -> None:
        if not providers:
            raise ConfigurationError("FallbackLLMProvider requires at least one provider.")
        super().__init__(model_name=providers[0].model_name)
        self.providers = list(providers)

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        last_error: ProviderError | None = None
        for idx, provider in enumerate(self.providers):
            try:
                return await provider.generate(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                )
            except ProviderError as exc:
                last_error = exc
                if idx < len(self.providers) - 1:
                    logger.warning(
                        "LLM provider %s (%s) failed (%s). Falling back to %s.",
                        type(provider).__name__,
                        provider.model_name,
                        exc.message,
                        type(self.providers[idx + 1]).__name__,
                    )
        assert last_error is not None
        raise last_error

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> AsyncGenerator[str, None]:
        last_error: ProviderError | None = None
        for idx, provider in enumerate(self.providers):
            yielded_any = False
            try:
                async for chunk in provider.generate_stream(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                ):
                    yielded_any = True
                    yield chunk
                return
            except ProviderError as exc:
                last_error = exc
                if yielded_any:
                    raise
                if idx < len(self.providers) - 1:
                    logger.warning(
                        "LLM stream provider %s (%s) failed (%s). Falling back to %s.",
                        type(provider).__name__,
                        provider.model_name,
                        exc.message,
                        type(self.providers[idx + 1]).__name__,
                    )
        assert last_error is not None
        raise last_error
