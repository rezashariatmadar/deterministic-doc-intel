"""Factory functions to instantiate configured embedding and LLM providers."""

import logging

from app.core.config import get_settings
from app.core.exceptions import ConfigurationError
from app.services.providers.base import EmbeddingProvider, LLMProvider
from app.services.providers.cloud_provider import (
    GeminiEmbeddingProvider,
    GeminiLLMProvider,
    OpenAIEmbeddingProvider,
    OpenAILLMProvider,
)
from app.services.providers.fallback import (
    FallbackEmbeddingProvider,
    FallbackLLMProvider,
)
from app.services.providers.local_provider import (
    LocalHttpEmbeddingProvider,
    LocalHttpLLMProvider,
)
from app.services.providers.pacer import (
    AsyncRatePacer,
    PacedEmbeddingProvider,
    PacedLLMProvider,
)

logger = logging.getLogger(__name__)


def _parse_provider_list(raw: str) -> list[str]:
    return [item.strip().lower() for item in raw.split(",") if item.strip()]


def _build_embedding_provider(
    ptype: str,
    model_name: str | None = None,
    dimension: int | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> EmbeddingProvider:
    settings = get_settings()
    dim = dimension or settings.EMBEDDING_DIMENSION

    if ptype == "gemini":
        key = api_key or settings.GEMINI_API_KEY
        mname = model_name or settings.GEMINI_EMBEDDING_MODEL
        return GeminiEmbeddingProvider(
            api_key=key,
            model_name=mname,
            dimension=dim,
        )

    if ptype == "openai":
        key = api_key or settings.OPENAI_API_KEY
        mname = model_name or settings.OPENAI_EMBEDDING_MODEL
        url = base_url or settings.OPENAI_BASE_URL
        return OpenAIEmbeddingProvider(
            api_key=key,
            model_name=mname,
            dimension=dim,
            base_url=url,
        )

    if ptype == "local":
        url = base_url or settings.LOCAL_EMBEDDING_BASE_URL or settings.LOCAL_LLM_BASE_URL
        mname = model_name or settings.EMBEDDING_MODEL
        return LocalHttpEmbeddingProvider(
            base_url=url,
            model_name=mname,
            dimension=dim,
        )

    raise ConfigurationError(
        f"Unsupported embedding provider '{ptype}'. Allowed options: 'gemini', 'openai', 'local'."
    )


def _build_llm_provider(
    ptype: str,
    model_name: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> LLMProvider:
    settings = get_settings()

    if ptype == "gemini":
        key = api_key or settings.GEMINI_API_KEY
        mname = model_name or settings.GEMINI_LLM_MODEL
        return GeminiLLMProvider(
            api_key=key,
            model_name=mname,
        )

    if ptype == "openai":
        key = api_key or settings.OPENAI_API_KEY
        mname = model_name or settings.OPENAI_LLM_MODEL
        url = base_url or settings.OPENAI_BASE_URL
        return OpenAILLMProvider(
            api_key=key,
            model_name=mname,
            base_url=url,
        )

    if ptype == "local":
        url = base_url or settings.LOCAL_LLM_BASE_URL
        mname = model_name or settings.LOCAL_LLM_MODEL
        return LocalHttpLLMProvider(
            base_url=url,
            model_name=mname,
        )

    raise ConfigurationError(
        f"Unsupported LLM provider '{ptype}'. Allowed options: 'gemini', 'openai', 'local'."
    )


def get_embedding_provider(
    provider_type: str | None = None,
    model_name: str | None = None,
    dimension: int | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> EmbeddingProvider:
    """Instantiate and return the appropriate EmbeddingProvider."""
    settings = get_settings()
    ptype = (provider_type or settings.EMBEDDING_PROVIDER).lower()
    primary = _build_embedding_provider(
        ptype=ptype,
        model_name=model_name,
        dimension=dimension,
        api_key=api_key,
        base_url=base_url,
    )

    provider: EmbeddingProvider = primary
    if provider_type is None and settings.EMBEDDING_FALLBACK_PROVIDERS:
        chain: list[EmbeddingProvider] = [primary]
        seen = {ptype}
        for fb_type in _parse_provider_list(settings.EMBEDDING_FALLBACK_PROVIDERS):
            if fb_type in seen:
                continue
            seen.add(fb_type)
            try:
                chain.append(_build_embedding_provider(ptype=fb_type, dimension=dimension))
            except ConfigurationError as exc:
                logger.warning(
                    "Skipping unavailable fallback embedding provider '%s': %s",
                    fb_type,
                    exc.message,
                )
        if len(chain) > 1:
            provider = FallbackEmbeddingProvider(chain)

    if settings.EMBEDDING_RATE_LIMIT_RPM > 0:
        provider = PacedEmbeddingProvider(
            inner=provider,
            pacer=AsyncRatePacer(rpm=settings.EMBEDDING_RATE_LIMIT_RPM),
        )
    return provider


def get_llm_provider(
    provider_type: str | None = None,
    model_name: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> LLMProvider:
    """Instantiate and return the appropriate LLMProvider."""
    settings = get_settings()
    ptype = (provider_type or settings.LLM_PROVIDER).lower()
    primary = _build_llm_provider(
        ptype=ptype,
        model_name=model_name,
        api_key=api_key,
        base_url=base_url,
    )

    provider: LLMProvider = primary
    if provider_type is None and settings.LLM_FALLBACK_PROVIDERS:
        chain: list[LLMProvider] = [primary]
        seen = {ptype}
        for fb_type in _parse_provider_list(settings.LLM_FALLBACK_PROVIDERS):
            if fb_type in seen:
                continue
            seen.add(fb_type)
            try:
                chain.append(_build_llm_provider(ptype=fb_type))
            except ConfigurationError as exc:
                logger.warning(
                    "Skipping unavailable fallback LLM provider '%s': %s",
                    fb_type,
                    exc.message,
                )
        if len(chain) > 1:
            provider = FallbackLLMProvider(chain)

    if settings.LLM_RATE_LIMIT_RPM > 0:
        provider = PacedLLMProvider(
            inner=provider,
            pacer=AsyncRatePacer(rpm=settings.LLM_RATE_LIMIT_RPM),
        )
    return provider
