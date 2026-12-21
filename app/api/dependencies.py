"""FastAPI dependency injection providers for database, cache, security, and AI services."""

import asyncio
from collections.abc import AsyncGenerator
from functools import lru_cache

import redis.asyncio as aioredis
from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.session import async_session_maker
from app.services.agent.memory import ConversationMemoryService
from app.services.cache.semantic_cache import SemanticCacheService
from app.services.providers.base import EmbeddingProvider, LLMProvider
from app.services.providers.factory import get_embedding_provider, get_llm_provider
from app.services.query.runner import QueryRunner, SessionFactory
from app.services.retrieval.reranker import CrossEncoderReranker
from app.services.security.guardrails import (
    PIIRedactor,
    PromptInjectionDetector,
    RateLimiter,
)

_redis_client: aioredis.Redis | None = None
_redis_loop: asyncio.AbstractEventLoop | None = None


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Dependency that yields a scoped async database session."""
    async with async_session_maker() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


def get_embedding() -> EmbeddingProvider:
    """Dependency returning the configured embedding provider singleton/instance."""
    return get_embedding_provider()


def get_llm() -> LLMProvider:
    """Dependency returning the configured LLM provider instance."""
    return get_llm_provider()


@lru_cache
def get_reranker() -> CrossEncoderReranker | None:
    """Dependency returning the shared CrossEncoderReranker instance if enabled."""
    settings = get_settings()
    if settings.ENABLE_RERANKER:
        return CrossEncoderReranker()
    return None


def get_redis_client() -> aioredis.Redis:
    """Return a shared singleton async Redis client, refreshing if event loop changes or closes."""
    global _redis_client, _redis_loop

    try:
        current_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
    except RuntimeError:
        current_loop = None

    if _redis_client is not None and (
        _redis_loop is None or _redis_loop.is_closed() or current_loop is not _redis_loop
    ):
        _redis_client = None
        _redis_loop = None

    if _redis_client is None:
        settings = get_settings()
        _redis_client = aioredis.from_url(
            settings.REDIS_URL,
            encoding="utf-8",
            decode_responses=False,
        )
        _redis_loop = current_loop
    return _redis_client


def get_semantic_cache() -> SemanticCacheService | None:
    """Dependency returning the SemanticCacheService instance if enabled."""
    settings = get_settings()
    if not settings.SEMANTIC_CACHE_ENABLED:
        return None
    try:
        redis_client = get_redis_client()
        return SemanticCacheService(
            redis=redis_client,
            threshold=settings.SEMANTIC_CACHE_THRESHOLD,
            ttl=settings.SEMANTIC_CACHE_TTL,
        )
    except Exception:
        return None


def get_rate_limiter() -> RateLimiter:
    """Dependency returning RateLimiter instance configured from application settings."""
    settings = get_settings()
    try:
        redis_client = get_redis_client()
    except Exception:
        redis_client = None
    return RateLimiter(
        redis_client=redis_client,
        limit=settings.RATE_LIMIT_REQUESTS,
        window_seconds=settings.RATE_LIMIT_WINDOW_SECONDS,
    )


def get_prompt_injection_detector() -> PromptInjectionDetector:
    """Dependency returning PromptInjectionDetector instance."""
    return PromptInjectionDetector()


def get_pii_redactor() -> PIIRedactor:
    """Dependency returning PIIRedactor instance."""
    return PIIRedactor()


def get_conversation_memory(
    llm: LLMProvider = Depends(get_llm),
) -> ConversationMemoryService:
    """Dependency returning ConversationMemoryService with Redis persistence and LLM resolution."""
    settings = get_settings()
    try:
        redis_client = get_redis_client()
    except Exception:
        redis_client = None
    return ConversationMemoryService(
        redis_client=redis_client,
        llm_provider=llm,
        max_turns=settings.CHAT_SESSION_MAX_TURNS,
        ttl=settings.CHAT_SESSION_TTL,
    )


def get_session_factory() -> SessionFactory:
    """Dependency returning the async session factory used for short-lived DB sessions."""
    return async_session_maker


def get_query_runner(
    session_factory: SessionFactory = Depends(get_session_factory),
    embedding_provider: EmbeddingProvider = Depends(get_embedding),
    llm_provider: LLMProvider = Depends(get_llm),
    reranker: CrossEncoderReranker | None = Depends(get_reranker),
    semantic_cache: SemanticCacheService | None = Depends(get_semantic_cache),
    rate_limiter: RateLimiter = Depends(get_rate_limiter),
    prompt_detector: PromptInjectionDetector = Depends(get_prompt_injection_detector),
    pii_redactor: PIIRedactor = Depends(get_pii_redactor),
    conversation_memory: ConversationMemoryService = Depends(get_conversation_memory),
) -> QueryRunner:
    """Dependency returning a QueryRunner wired with short-lived DB sessions."""
    return QueryRunner(
        session_factory=session_factory,
        embedding_provider=embedding_provider,
        llm_provider=llm_provider,
        reranker=reranker,
        semantic_cache=semantic_cache,
        rate_limiter=rate_limiter,
        prompt_detector=prompt_detector,
        pii_redactor=pii_redactor,
        conversation_memory=conversation_memory,
    )
