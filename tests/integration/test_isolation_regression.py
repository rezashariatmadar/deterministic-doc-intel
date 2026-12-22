"""Regression tests proving integration tests run strictly inside disposable resources."""

from pathlib import Path
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

import app.api.v1.endpoints.health as health_endpoint
import app.db.session as db_session_module
from app.db.models.document import Document
from app.db.models.query_log import QueryLog
from app.main import app
from app.workers.celery_app import celery_app
from tests.integration.conftest import TARGETS, apply_isolated_app_overrides
from tests.integration.test_api_endpoints import DummyEmbeddingProvider, DummyLLMProvider
from tests.isolation import assert_upload_staging_is_temporary, clear_owned_redis_db


def test_runtime_clients_bound_to_disposable_urls() -> None:
    rendered_db_url = db_session_module.engine.url.render_as_string(hide_password=False)
    assert rendered_db_url == TARGETS.database_url
    assert TARGETS.redis_url == health_endpoint.settings.REDIS_URL
    assert celery_app.conf.broker_url == TARGETS.celery_broker_url
    assert celery_app.conf.result_backend == TARGETS.celery_result_backend


def test_integration_upload_staging_dirs_are_temporary(tmp_path: Path) -> None:
    assert_upload_staging_is_temporary(tmp_path)


@pytest.mark.asyncio
async def test_redis_flush_refuses_without_matching_ownership_marker(test_redis: Redis) -> None:
    probe_key = f"ownership-probe-{uuid4().hex}"
    await test_redis.set(probe_key, "keep-me")

    with pytest.raises(RuntimeError, match="ownership marker"):
        await clear_owned_redis_db(
            test_redis,
            redis_url=TARGETS.redis_url,
            owner_token="wrong-token-value",
        )

    assert await test_redis.get(probe_key) == "keep-me"


@pytest.mark.asyncio
async def test_db_session_commit_is_isolated_by_outer_savepoint(
    db_session: AsyncSession,
) -> None:
    doc_hash = uuid4().hex + uuid4().hex
    doc = Document(
        filename="isolation_probe.pdf",
        file_hash=doc_hash,
        title="Isolation Probe",
        total_pages=1,
        status="COMPLETED",
    )
    db_session.add(doc)
    await db_session.commit()

    # Visible inside the test's savepoint transaction
    inside = await db_session.execute(select(Document).where(Document.file_hash == doc_hash))
    assert inside.scalar_one_or_none() is not None

    # Invisible from an independent connection to the disposable test DB
    async with db_session_module.async_session_maker() as outside_session:
        outside = await outside_session.execute(
            select(Document).where(Document.file_hash == doc_hash)
        )
        assert outside.scalar_one_or_none() is None


@pytest.mark.asyncio
async def test_api_query_telemetry_does_not_commit_past_savepoint(
    db_session: AsyncSession,
    test_redis: Redis,
) -> None:
    apply_isolated_app_overrides(
        db_session=db_session,
        test_redis=test_redis,
        embedding_provider=DummyEmbeddingProvider(1024),
        llm_provider=DummyLLMProvider(),
    )
    req_id = f"isolation-req-{uuid4().hex[:12]}"
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/query",
                json={"query": "Isolation verification query", "top_k": 1},
                headers={"X-Request-ID": req_id},
            )
            assert resp.status_code == 200
    finally:
        app.dependency_overrides.clear()

    inside = await db_session.execute(select(QueryLog).where(QueryLog.request_id == req_id))
    assert inside.scalar_one_or_none() is not None

    async with db_session_module.async_session_maker() as outside_session:
        outside = await outside_session.execute(
            select(QueryLog).where(QueryLog.request_id == req_id)
        )
        assert outside.scalar_one_or_none() is None
