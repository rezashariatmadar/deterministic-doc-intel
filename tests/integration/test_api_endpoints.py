"""Integration tests for FastAPI application endpoints."""

import json
import math
import os
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.main import app
from app.services.providers.base import EmbeddingProvider, LLMProvider
from tests.integration.conftest import apply_isolated_app_overrides

settings = get_settings()


class DummyEmbeddingProvider(EmbeddingProvider):
    """Deterministic embedding provider for API integration tests."""

    def __init__(self, dimension: int) -> None:
        super().__init__(model_name="dummy-embed", dimension=dimension)
        self.dimension = dimension

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        vec[0] = 1.0  # Baseline component ensuring threshold > 0.35
        text_lower = text.lower()
        if (
            "data center" in text_lower
            or "217%" in text_lower
            or "47.5" in text_lower
            or "hgx" in text_lower
        ):
            vec[1] = 5.0
        norm = math.sqrt(sum(x * x for x in vec))
        return [x / norm for x in vec]

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    async def embed_query(self, query: str) -> list[float]:
        return self._embed(query)


class DummyLLMProvider(LLMProvider):
    """Deterministic LLM provider for API integration tests."""

    def __init__(self) -> None:
        super().__init__(model_name="dummy-llm")

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        return "Data Center revenue rose 217% year-over-year to $47.5 billion [1]."

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> AsyncGenerator[str, None]:
        tokens = [
            "Data Center revenue rose 217% ",
            "year-over-year to $47.5 billion [1].",
        ]
        for t in tokens:
            yield t


@pytest.fixture
async def api_client(
    db_session: AsyncSession,
    test_redis: Redis,
) -> AsyncGenerator[AsyncClient, None]:
    # Override DB, Redis, and providers so requests stay inside disposable test resources
    apply_isolated_app_overrides(
        db_session=db_session,
        test_redis=test_redis,
        embedding_provider=DummyEmbeddingProvider(settings.EMBEDDING_DIMENSION),
        llm_provider=DummyLLMProvider(),
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client

    app.dependency_overrides.clear()


@pytest.fixture
async def committed_api_client(
    test_redis: Redis,
) -> AsyncGenerator[AsyncClient, None]:
    """Client using real disposable DB commits to verify telemetry across sessions."""
    apply_isolated_app_overrides(
        db_session=None,
        test_redis=test_redis,
        embedding_provider=DummyEmbeddingProvider(settings.EMBEDDING_DIMENSION),
        llm_provider=DummyLLMProvider(),
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_health_check_endpoint(api_client: AsyncClient) -> None:
    response = await api_client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["database"] == "connected"
    assert data["redis"] == "connected"


@pytest.mark.asyncio
async def test_document_ingestion_list_query_delete_flow(
    committed_api_client: AsyncClient,
) -> None:
    pdf_path = "data/raw_corpus/nvidia_10k_sample.pdf"
    assert os.path.exists(pdf_path)
    api_client = committed_api_client
    query_text = "What was the Data Center revenue in fiscal 2024?"

    # 1. Ingest document via POST /api/v1/documents/ingest
    with open(pdf_path, "rb") as f:
        upload_resp = await api_client.post(
            "/api/v1/documents/ingest",
            files={"file": ("nvidia_sample.pdf", f, "application/pdf")},
            data={"category": "financial_report"},
        )

    assert upload_resp.status_code in [200, 201]
    doc_data = upload_resp.json()
    assert doc_data["title"] is not None
    assert doc_data["total_pages"] == 3
    assert doc_data["total_chunks"] > 0
    assert doc_data["status"] == "COMPLETED"
    assert "table_count" in doc_data["extra_metadata"]
    assert "heading_count" in doc_data["extra_metadata"]
    assert doc_data["extra_metadata"]["parser"] == "PDFLayoutParser"
    doc_id = doc_data["id"]

    try:
        # 2. Re-ingesting same file should return existing document (idempotent)
        with open(pdf_path, "rb") as f:
            dup_resp = await api_client.post(
                "/api/v1/documents/ingest",
                files={"file": ("nvidia_sample.pdf", f, "application/pdf")},
                data={"category": "financial_report"},
            )
        assert dup_resp.status_code == 200
        assert dup_resp.json()["id"] == doc_id

        # 3. List documents via GET /api/v1/documents
        list_resp = await api_client.get("/api/v1/documents")
        assert list_resp.status_code == 200
        items = list_resp.json()
        assert any(item["id"] == doc_id for item in items)

        # 4. Standard query via POST /api/v1/query with explicit correlation ID header
        custom_corr_id = f"corr-req-{uuid4().hex[:12]}"
        query_resp = await api_client.post(
            "/api/v1/query",
            json={
                "query": query_text,
                "top_k": 3,
            },
            headers={"X-Request-ID": custom_corr_id},
        )
        assert query_resp.status_code == 200
        assert query_resp.headers.get("X-Request-ID") == custom_corr_id
        query_data = query_resp.json()
        assert (
            "Data Center revenue rose 217% year-over-year to $47.5 billion" in query_data["answer"]
        )
        assert len(query_data["citations"]) >= 1
        assert query_data["confidence_score"] > 0.0
        assert len(query_data["sources"]) > 0

        # Verify QueryLog from a fresh independent session after the request session closed
        from sqlalchemy import select

        from app.db.models.query_log import QueryLog
        from app.db.session import async_session_maker

        async with async_session_maker() as verify_session:
            log_res = await verify_session.execute(
                select(QueryLog).where(QueryLog.request_id == custom_corr_id)
            )
            saved_log = log_res.scalar_one_or_none()
            assert saved_log is not None, (
                f"QueryLog with request_id={custom_corr_id} not found in DB"
            )
            assert saved_log.request_id == custom_corr_id

        # 5. Streaming query via POST /api/v1/query/stream
        stream_resp = await api_client.post(
            "/api/v1/query/stream",
            json={
                "query": query_text,
                "top_k": 3,
            },
        )
        assert stream_resp.status_code == 200
        assert "text/event-stream" in stream_resp.headers["content-type"]
        body_text = stream_resp.text
        assert "data: " in body_text

        # Parse SSE events from body text
        events: list[dict[str, Any]] = []
        for line in body_text.splitlines():
            line = line.strip()
            if line.startswith("data: ") and not line.startswith("data: [DONE]"):
                payload = json.loads(line[6:])
                events.append(payload)

        event_names = [e.get("event") for e in events]
        assert "sources" in event_names
        assert "token" in event_names
        assert "verification" in event_names

        verification_event = next(e for e in events if e.get("event") == "verification")
        v_data = verification_event["data"]
        assert v_data["is_answerable"] is True
        assert v_data["confidence_score"] > 0.0
        assert len(v_data["citations"]) >= 1
        assert "latency_ms" in v_data

        # 5b. Repeated streaming query should hit semantic cache and return X-Cache-Hit header
        cached_stream_resp = await api_client.post(
            "/api/v1/query/stream",
            json={
                "query": query_text,
                "top_k": 3,
            },
        )
        assert cached_stream_resp.status_code == 200
        assert cached_stream_resp.headers.get("X-Cache-Hit") == "true"
        assert "data: " in cached_stream_resp.text

    finally:
        # 6. Delete document via DELETE /api/v1/documents/{id} and clean up committed logs
        del_resp = await api_client.delete(f"/api/v1/documents/{doc_id}")
        assert del_resp.status_code in [200, 204]
        from sqlalchemy import delete

        from app.db.models.query_log import QueryLog
        from app.db.session import async_session_maker

        async with async_session_maker() as cleanup_session:
            await cleanup_session.execute(delete(QueryLog).where(QueryLog.query_text == query_text))
            await cleanup_session.commit()


@pytest.mark.asyncio
async def test_ingestion_failure_updates_status_and_allows_reingestion(
    api_client: AsyncClient,
) -> None:
    from unittest.mock import AsyncMock

    from app.api.dependencies import get_embedding

    pdf_path = "data/raw_corpus/nvidia_10k_sample.pdf"
    assert os.path.exists(pdf_path)

    failing_provider = AsyncMock()
    failing_provider.embed_texts.side_effect = RuntimeError("Embedding provider crashed")
    failing_provider.model_name = "failing-model"

    app.dependency_overrides[get_embedding] = lambda: failing_provider

    with open(pdf_path, "rb") as f:
        fail_resp = await api_client.post(
            "/api/v1/documents/ingest",
            files={"file": ("nvidia_sample.pdf", f, "application/pdf")},
            data={"category": "financial_report"},
        )
    assert fail_resp.status_code == 500

    # Verify document in DB is marked FAILED, not PENDING
    list_resp = await api_client.get("/api/v1/documents")
    assert list_resp.status_code == 200
    docs = list_resp.json()
    failed_doc = next((d for d in docs if d["filename"] == "nvidia_sample.pdf"), None)
    assert failed_doc is not None
    assert failed_doc["status"] == "FAILED"
    assert "Embedding provider crashed" in (failed_doc["error_message"] or "")

    # Re-attempting ingestion with working provider should re-process
    # instead of returning the broken doc
    app.dependency_overrides[get_embedding] = lambda: DummyEmbeddingProvider(
        settings.EMBEDDING_DIMENSION
    )
    with open(pdf_path, "rb") as f:
        retry_resp = await api_client.post(
            "/api/v1/documents/ingest",
            files={"file": ("nvidia_sample.pdf", f, "application/pdf")},
            data={"category": "financial_report"},
        )
    assert retry_resp.status_code in [200, 201]
    repaired_doc = retry_resp.json()
    assert repaired_doc["status"] == "COMPLETED"
    assert repaired_doc["total_chunks"] > 0

    # Cleanup
    del_resp = await api_client.delete(f"/api/v1/documents/{repaired_doc['id']}")
    assert del_resp.status_code in [200, 204]


@pytest.mark.asyncio
async def test_ingest_corrupted_file_returns_422_not_500(
    api_client: AsyncClient,
) -> None:
    corrupted_data = b"This is not a valid PDF binary header at all."
    resp = await api_client.post(
        "/api/v1/documents/ingest",
        files={"file": ("corrupt.pdf", corrupted_data, "application/pdf")},
        data={"category": "financial_report"},
    )
    assert resp.status_code == 422
    detail = resp.json().get("detail", "")
    assert "Document ingestion failed" in detail or "Failed to open" in detail


@pytest.mark.parametrize("mixed", [False, True], ids=["supported", "mixed"])
@pytest.mark.asyncio
async def test_terminal_and_replay(api_client, test_redis, monkeypatch, mixed):
    supported = "Data Center revenue rose 217% year-over-year to $47.5 billion [1]"
    draft = supported + (", and profit was 999 billion dollars." if mixed else ".")

    async def generate(self, *args, **kwargs):
        return draft

    async def generate_stream(self, *args, **kwargs):
        yield draft

    monkeypatch.setattr(DummyLLMProvider, "generate", generate)
    monkeypatch.setattr(DummyLLMProvider, "generate_stream", generate_stream)
    pdf = Path("data/raw_corpus/nvidia_10k_sample.pdf")
    uploaded = await api_client.post(
        "/api/v1/documents/ingest",
        files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")},
        data={"category": "financial_report"},
    )
    assert uploaded.status_code in (200, 201)
    q = {"query": "What was the Data Center revenue in fiscal 2024?", "top_k": 3}
    stream = await api_client.post("/api/v1/query/stream", json={**q, "session_id": "review-A"})
    assert stream.status_code == 200 and stream.headers["X-Cache-Hit"] == "false"
    frames = [json.loads(s[6:]) for s in stream.text.splitlines() if s.startswith("data: {")]
    (terminal,) = [frame["data"] for frame in frames if frame["event"] == "verification"]
    reply = await api_client.post("/api/v1/query", json={**q, "session_id": "review-B"})
    assert reply.status_code == 200
    history = [await test_redis.lrange("chat:session:review-" + s, 0, -1) for s in "AB"]
    observed = {
        "mixed": mixed,
        "stream": terminal["verified_answer"],
        "answerable": terminal["is_answerable"],
        "confidence": terminal["confidence_score"],
        "hit": reply.headers["X-Cache-Hit"],
        "replay": reply.json()["answer"],
        "memory_contains_999": ["999" in str(h) for h in history],
    }
    assert terminal["verified_answer"] == reply.json()["answer"]
    assert terminal["is_answerable"] == reply.json()["is_answerable"] == (not mixed), observed
    if mixed:
        assert terminal["confidence_score"] == 0 and not terminal["citations"]
        assert "999" not in reply.json()["answer"]
        assert reply.headers["X-Cache-Hit"] == "false"
        assert not any(observed["memory_contains_999"])
    else:
        assert terminal["citations"] and terminal["citations"][0]["page_start"] == 2
        assert reply.headers["X-Cache-Hit"] == "true"
