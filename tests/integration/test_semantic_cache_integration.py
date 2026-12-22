"""Integration tests for Redis semantic cache layer and cascade invalidation."""

import os
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from urllib.parse import urlsplit, urlunsplit

import pytest
from httpx import ASGITransport, AsyncClient
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import (
    get_db,
    get_embedding,
    get_llm,
    get_semantic_cache,
    get_session_factory,
)
from app.core.config import get_settings
from app.db.models.query_log import QueryLog
from app.main import app
from app.services.cache.semantic_cache import SemanticCacheService
from tests.integration.test_api_endpoints import DummyEmbeddingProvider, DummyLLMProvider

settings = get_settings()


def _test_redis_url(base_url: str, db_index: int = 15) -> str:
    """Return a Redis URL pointing to an isolated test DB index."""
    parts = urlsplit(base_url)
    return urlunsplit((parts.scheme, parts.netloc, f"/{db_index}", parts.query, parts.fragment))


@pytest.fixture
async def integration_client(
    db_session: AsyncSession,
) -> AsyncGenerator[AsyncClient, None]:
    """Client isolated to a rolled-back DB transaction and dedicated Redis test DB."""

    async def _override_get_db() -> AsyncGenerator[AsyncSession, None]:
        yield db_session

    @asynccontextmanager
    async def _factory() -> AsyncGenerator[AsyncSession, None]:
        yield db_session

    # Return a plain callable so FastAPI does not treat @asynccontextmanager as a generator dep
    def _override_session_factory():
        return _factory

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_session_factory] = _override_session_factory
    app.dependency_overrides[get_embedding] = lambda: DummyEmbeddingProvider(
        settings.EMBEDDING_DIMENSION
    )
    app.dependency_overrides[get_llm] = lambda: DummyLLMProvider()

    # Use dedicated Redis DB 15 so live semcache:* keys on the primary DB are never flushed
    test_redis = Redis.from_url(
        _test_redis_url(settings.REDIS_URL, db_index=15),
        decode_responses=True,
    )
    test_cache = SemanticCacheService(
        redis=test_redis,
        threshold=settings.SEMANTIC_CACHE_THRESHOLD,
        ttl=settings.SEMANTIC_CACHE_TTL,
    )
    app.dependency_overrides[get_semantic_cache] = lambda: test_cache

    try:
        keys = await test_redis.keys("semcache:*")
        if keys:
            await test_redis.delete(*keys)
    except Exception:
        pass

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client

    try:
        keys = await test_redis.keys("semcache:*")
        if keys:
            await test_redis.delete(*keys)
        await test_redis.aclose()
    except Exception:
        pass

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_semantic_cache_hit_and_cascade_document_invalidation(
    integration_client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    pdf_path = "data/raw_corpus/nvidia_10k_sample.pdf"
    assert os.path.exists(pdf_path)

    # 1. Ingest document
    with open(pdf_path, "rb") as f:
        ingest_resp = await integration_client.post(
            "/api/v1/documents/ingest",
            files={"file": (f"test_cache_{uuid.uuid4().hex[:8]}.pdf", f, "application/pdf")},
            data={"category": "financial_report"},
        )
    assert ingest_resp.status_code in (200, 201)
    doc_id = ingest_resp.json()["id"]

    query_payload = {
        "query": "What was the Data Center revenue in fiscal 2024?",
        "top_k": 3,
        "search_mode": "hybrid",
    }

    # 2. First query: cache miss
    req_id_1 = f"semcache-1-{uuid.uuid4().hex[:8]}"
    resp_1 = await integration_client.post(
        "/api/v1/query",
        json=query_payload,
        headers={"X-Request-ID": req_id_1},
    )
    assert resp_1.status_code == 200
    assert resp_1.headers.get("X-Cache-Hit") == "false"
    data_1 = resp_1.json()
    assert "Data Center revenue was $47.5B" in data_1["answer"]

    # Look up each QueryLog by correlation ID (PostgreSQL func.now() is constant within a tx)
    res_1 = await db_session.execute(select(QueryLog).where(QueryLog.request_id == req_id_1))
    log_1 = res_1.scalar_one()
    assert log_1.cache_hit is False

    # 3. Second query: cache hit
    req_id_2 = f"semcache-2-{uuid.uuid4().hex[:8]}"
    resp_2 = await integration_client.post(
        "/api/v1/query",
        json=query_payload,
        headers={"X-Request-ID": req_id_2},
    )
    assert resp_2.status_code == 200
    assert resp_2.headers.get("X-Cache-Hit") == "true"
    data_2 = resp_2.json()
    assert data_2["answer"] == data_1["answer"]
    assert data_2["confidence_score"] == data_1["confidence_score"]

    # Verify telemetry query log for second query is cache_hit=True
    res_2 = await db_session.execute(select(QueryLog).where(QueryLog.request_id == req_id_2))
    log_2 = res_2.scalar_one()
    assert log_2.cache_hit is True
    assert log_2.rewrite_ms == 0.0
    assert log_2.dense_search_ms == 0.0
    assert log_2.prompt_tokens == 0
    assert log_2.completion_tokens == 0

    # 4. Delete document
    del_resp = await integration_client.delete(f"/api/v1/documents/{doc_id}")
    assert del_resp.status_code == 204

    # 5. Third query after deletion: cache miss because document was invalidated
    req_id_3 = f"semcache-3-{uuid.uuid4().hex[:8]}"
    resp_3 = await integration_client.post(
        "/api/v1/query",
        json=query_payload,
        headers={"X-Request-ID": req_id_3},
    )
    assert resp_3.status_code == 200
    assert resp_3.headers.get("X-Cache-Hit") == "false"

    res_3 = await db_session.execute(select(QueryLog).where(QueryLog.request_id == req_id_3))
    log_3 = res_3.scalar_one()
    assert log_3.cache_hit is False


@pytest.mark.asyncio
async def test_semantic_cache_disabled_fallback(
    integration_client: AsyncClient,
) -> None:
    from app.api.dependencies import get_semantic_cache

    app.dependency_overrides[get_semantic_cache] = lambda: None

    query_payload = {
        "query": "What was the Data Center revenue in fiscal 2024?",
        "top_k": 3,
        "search_mode": "hybrid",
    }

    resp = await integration_client.post("/api/v1/query", json=query_payload)
    assert resp.status_code == 200
    assert resp.headers.get("X-Cache-Hit") == "false"
