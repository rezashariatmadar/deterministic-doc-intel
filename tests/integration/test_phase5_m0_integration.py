"""Integration tests moved from unit suite for Phase 5 M0 Backend Fixes (B1-B6, M1)."""

import json
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.repositories.telemetry import TelemetryRepository
from app.main import app
from app.schemas.metrics import QueryLogCreate
from tests.integration.conftest import apply_isolated_app_overrides
from tests.integration.test_api_endpoints import DummyEmbeddingProvider, DummyLLMProvider


@pytest.mark.asyncio
async def test_b4_cors_expose_headers(
    db_session: AsyncSession,
    test_redis: Redis,
) -> None:
    """B4: CORS middleware exposes custom headers to frontend clients."""
    apply_isolated_app_overrides(db_session=db_session, test_redis=test_redis)
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get(
                "/api/v1/health",
                headers={"Origin": "http://localhost:5173"},
            )
            assert resp.status_code == 200
            exposed = resp.headers.get("access-control-expose-headers", "")
            # Should include X-Cache-Hit, X-Request-ID, Retry-After
            assert "X-Cache-Hit" in exposed
            assert "X-Request-ID" in exposed
            assert "Retry-After" in exposed
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_m1_fastapi_dashboard_mount() -> None:
    """M1: FastAPI mounts the built dashboard at /dashboard and root metadata references it."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        root_resp = await client.get("/")
        assert root_resp.status_code == 200
        root_data = root_resp.json()
        assert "dashboard" in root_data

        dash_resp = await client.get("/dashboard")
        # Should either redirect to /dashboard/ or return 200 index.html
        assert dash_resp.status_code in (200, 307)
        dash_index_resp = await client.get("/dashboard/")
        assert dash_index_resp.status_code == 200
        assert "داشبورد مهندسی رگ" in dash_index_resp.text


@pytest.mark.asyncio
async def test_b6_telemetry_stage_latency_averages_filter_non_cache(
    db_session: AsyncSession,
) -> None:
    """B6: Summary metrics average stage latencies filter out cache hits and zero-stage logs."""
    test_start = datetime.now(UTC)

    repo = TelemetryRepository(db_session)
    # Log a non-cache query with dense search 40ms
    await repo.log_query(
        QueryLogCreate(
            request_id=str(uuid4()),
            query_text="Non-cache query",
            search_mode="dense",
            cache_hit=False,
            is_answerable=True,
            confidence_score=0.9,
            rewrite_ms=10.0,
            dense_search_ms=40.0,
            sparse_search_ms=0.0,
            rerank_ms=20.0,
            total_latency_ms=100.0,
            prompt_tokens=50,
            completion_tokens=20,
            embedding_tokens=10,
            estimated_cost_usd=0.0001,
        )
    )
    # Log 5 cache hits with 0ms stage latencies
    for _ in range(5):
        await repo.log_query(
            QueryLogCreate(
                request_id=str(uuid4()),
                query_text="Cache hit query",
                search_mode="dense",
                cache_hit=True,
                is_answerable=True,
                confidence_score=0.9,
                rewrite_ms=0.0,
                dense_search_ms=0.0,
                sparse_search_ms=0.0,
                rerank_ms=0.0,
                total_latency_ms=5.0,
                prompt_tokens=0,
                completion_tokens=0,
                embedding_tokens=10,
                estimated_cost_usd=0.00001,
            )
        )

    summary = await repo.get_summary_metrics(start_time=test_start)
    # With 1 non-cache log of 40ms and 5 cache hits of 0ms, average should be 40.0, NOT 6.66ms!
    assert summary.total_queries == 6
    assert summary.stage_latencies_avg.dense_search_ms == 40.0
    assert summary.stage_latencies_avg.rerank_ms == 20.0
    assert summary.stage_latencies_avg.rewrite_ms == 10.0


@pytest.mark.asyncio
async def test_b1_b2_b3_sse_stream_verification_payload_and_bypass_cache(
    db_session: AsyncSession,
    test_redis: Redis,
) -> None:
    """B1, B2, B3: Verify SSE stream verification payload includes full sources and metadata."""
    dim = 1024
    apply_isolated_app_overrides(
        db_session=db_session,
        test_redis=test_redis,
        embedding_provider=DummyEmbeddingProvider(dimension=dim),
        llm_provider=DummyLLMProvider(),
    )

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Non-cached stream request with bypass_cache=True
            req_body = {
                "query": "What is the capital of France and what are its features?",
                "search_mode": "hybrid",
                "stream": True,
                "bypass_cache": True,
                "resolve_parents": False,
            }
            resp = await client.post("/api/v1/query/stream", json=req_body)
            assert resp.status_code == 200
            assert resp.headers.get("X-Cache-Hit") == "false"

            events = []
            for line in resp.text.split("\n"):
                if line.startswith("data: ") and not line.startswith("data: [DONE]"):
                    payload = json.loads(line[len("data: ") :])
                    events.append(payload)

            verif_events = [e for e in events if e.get("event") == "verification"]
            assert len(verif_events) == 1
            verif_data = verif_events[0]["data"]

            # Check full sources in verification payload (B2)
            assert "sources" in verif_data
            assert isinstance(verif_data["sources"], list)
            # Check stage_latencies in verification payload (B5)
            assert "stage_latencies" in verif_data
            assert isinstance(verif_data["stage_latencies"], dict)
            # Check citations have source_type (B2 & B8)
            for cit in verif_data["citations"]:
                assert "source_type" in cit
                assert "match_tier" in cit
                assert "rehomed_from" in cit

            # 2. Synchronous query with bypass_cache=True (B1)
            sync_req_body = {
                "query": "What is the capital of France and what are its features?",
                "search_mode": "hybrid",
                "bypass_cache": True,
                "resolve_parents": False,
            }
            sync_resp = await client.post("/api/v1/query", json=sync_req_body)
            assert sync_resp.status_code == 200
            assert sync_resp.headers.get("X-Cache-Hit") == "false"
            sync_data = sync_resp.json()
            assert "stage_latencies" in sync_data
            assert "sources" in sync_data
    finally:
        app.dependency_overrides.clear()
