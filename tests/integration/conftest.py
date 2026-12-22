"""Disposable-service isolation fixtures for integration tests.

Refuses to run unless ``TEST_DATABASE_URL`` and ``TEST_REDIS_URL`` explicitly
point at disposable services distinct from ``.env``, pre-existing shell env,
and default developer endpoints, and refuses to clear Redis without verified
instance ownership.
"""

import os
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager

import pytest
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from tests.conftest import ORIGINAL_ENV
from tests.isolation import (
    IntegrationTargets,
    apply_integration_env,
    clear_owned_redis_db,
    validate_disposable_integration_urls,
)

TARGETS: IntegrationTargets = validate_disposable_integration_urls(
    test_database_url=os.environ.get("TEST_DATABASE_URL"),
    test_redis_url=os.environ.get("TEST_REDIS_URL"),
    test_broker_url=os.environ.get("TEST_CELERY_BROKER_URL"),
    test_backend_url=os.environ.get("TEST_CELERY_RESULT_BACKEND"),
    test_redis_owner_token=os.environ.get("TEST_REDIS_OWNER_TOKEN"),
    preexisting_env=ORIGINAL_ENV,
)

# Apply before importing app modules inside integration tests.
apply_integration_env(TARGETS)


@pytest.fixture(autouse=True)
def _enforce_integration_env() -> None:
    """Rebind runtime modules to disposable test services before each integration test."""
    apply_integration_env(TARGETS)


@pytest.fixture
async def db_session() -> AsyncGenerator[AsyncSession, None]:
    """Yield an isolated async database session rolled back after each test.

    Uses an outer transaction with ``join_transaction_mode='create_savepoint'``
    so calls to ``session.commit()`` inside tests or endpoints only release a
    nested savepoint and are completely rolled back when the fixture tears down.
    """
    from app.db.session import engine

    async with engine.connect() as conn:
        transaction = await conn.begin()
        session = AsyncSession(
            bind=conn,
            expire_on_commit=False,
            autoflush=False,
            join_transaction_mode="create_savepoint",
        )
        try:
            yield session
        finally:
            await session.close()
            if transaction.is_active:
                await transaction.rollback()


@pytest.fixture
async def test_redis() -> AsyncGenerator[Redis, None]:
    """Yield a Redis client bound to the validated disposable test DB.

    Refuses to clear the database unless ``TEST_REDIS_OWNER_TOKEN`` matches the
    ownership marker stored in the dedicated ownership DB of the instance.
    """
    client = Redis.from_url(TARGETS.redis_url, decode_responses=True)
    await clear_owned_redis_db(
        client,
        redis_url=TARGETS.redis_url,
        owner_token=TARGETS.redis_owner_token,
    )
    try:
        yield client
    finally:
        try:
            await clear_owned_redis_db(
                client,
                redis_url=TARGETS.redis_url,
                owner_token=TARGETS.redis_owner_token,
            )
        finally:
            await client.aclose()


def make_db_override(db_session: AsyncSession) -> Callable[[], AsyncGenerator[AsyncSession, None]]:
    """Build a FastAPI ``get_db`` override yielding the test's savepoint session."""

    async def _get_db() -> AsyncGenerator[AsyncSession, None]:
        yield db_session

    return _get_db


def make_session_factory_override(
    db_session: AsyncSession,
) -> Callable[[], Callable[..., object]]:
    """Build a FastAPI ``get_session_factory`` override returning a plain callable factory."""

    @asynccontextmanager
    async def _factory() -> AsyncGenerator[AsyncSession, None]:
        yield db_session

    # Return a plain callable so FastAPI does not treat @asynccontextmanager as a generator dep
    def _get_factory() -> Callable[..., object]:
        return _factory

    return _get_factory


def apply_isolated_app_overrides(
    *,
    db_session: AsyncSession | None = None,
    test_redis: Redis | None = None,
    embedding_provider: object | None = None,
    llm_provider: object | None = None,
) -> None:
    """Override FastAPI dependencies to stay strictly inside disposable test resources.

    When ``db_session`` is ``None``, DB dependencies continue to use the real
    ``async_session_maker`` bound to the validated disposable ``TEST_DATABASE_URL``
    so persistence tests can verify real commits from an independent session.
    """
    from app.api.dependencies import (
        get_conversation_memory,
        get_db,
        get_embedding,
        get_llm,
        get_rate_limiter,
        get_semantic_cache,
        get_session_factory,
    )
    from app.core.config import get_settings
    from app.main import app
    from app.services.agent.memory import ConversationMemoryService
    from app.services.cache.semantic_cache import SemanticCacheService
    from app.services.security.guardrails import RateLimiter

    settings = get_settings()

    if db_session is not None:
        app.dependency_overrides[get_db] = make_db_override(db_session)
        app.dependency_overrides[get_session_factory] = make_session_factory_override(db_session)
    if embedding_provider is not None:
        app.dependency_overrides[get_embedding] = lambda: embedding_provider
    if llm_provider is not None:
        app.dependency_overrides[get_llm] = lambda: llm_provider
    if test_redis is not None:
        app.dependency_overrides[get_semantic_cache] = lambda: SemanticCacheService(
            redis=test_redis,
            threshold=settings.SEMANTIC_CACHE_THRESHOLD,
            ttl=settings.SEMANTIC_CACHE_TTL,
        )
        app.dependency_overrides[get_rate_limiter] = lambda: RateLimiter(
            redis_client=test_redis,
            limit=settings.RATE_LIMIT_REQUESTS,
            window_seconds=settings.RATE_LIMIT_WINDOW_SECONDS,
        )
        app.dependency_overrides[get_conversation_memory] = lambda: ConversationMemoryService(
            redis_client=test_redis,
            llm_provider=llm_provider,  # type: ignore[arg-type]
            max_turns=settings.CHAT_SESSION_MAX_TURNS,
            ttl=settings.CHAT_SESSION_TTL,
        )
