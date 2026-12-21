"""Unit tests for API endpoints (health status, thin SSE adapter, trusted proxy resolution)."""

import json
import uuid
from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import status
from httpx import ASGITransport, AsyncClient

from app.api.dependencies import get_query_runner
from app.api.v1.endpoints.health import determine_health_status
from app.api.v1.endpoints.query import resolve_client_id
from app.core.config import Settings
from app.main import app
from app.schemas.query import (
    Citation,
    IntentRoute,
    RAGResponse,
    RetrievedChunk,
)
from app.services.query.runner import (
    AnswerEvent,
    QueryResult,
    QueryStream,
    QueryStreamEvent,
    SourcesEvent,
    TokenEvent,
)


def test_determine_health_status_healthy() -> None:
    overall_status, code = determine_health_status("connected", "connected")
    assert overall_status == "healthy"
    assert code == status.HTTP_200_OK


def test_determine_health_status_degraded_db() -> None:
    overall_status, code = determine_health_status("disconnected", "connected")
    assert overall_status == "degraded"
    assert code == status.HTTP_503_SERVICE_UNAVAILABLE


def test_determine_health_status_degraded_redis() -> None:
    overall_status, code = determine_health_status("connected", "disconnected")
    assert overall_status == "degraded"
    assert code == status.HTTP_503_SERVICE_UNAVAILABLE


def _make_sample_chunk_and_response() -> tuple[RetrievedChunk, RAGResponse]:
    doc_id = uuid.uuid4()
    chunk = RetrievedChunk(
        source_id=1,
        chunk_id=uuid.uuid4(),
        document_id=doc_id,
        document_title="NVIDIA 10-K",
        page_start=45,
        page_end=45,
        section_path="Item 7",
        element_type="text",
        text="The revenue grew to $47.5B.",
        contextualized_text="The revenue grew to $47.5B.",
        similarity_score=0.93,
    )
    response = RAGResponse(
        answer="The revenue grew to $47.5B [1].",
        is_answerable=True,
        citations=[
            Citation(
                source_id=1,
                document_id=doc_id,
                document_title="NVIDIA 10-K",
                page_start=45,
                page_end=45,
                section_path="Item 7",
                supporting_quote="revenue grew to $47.5B",
                bbox={"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0},
                match_tier="exact",
                metadata={"block_index": 5},
            )
        ],
        sources=[chunk],
        confidence_score=0.98,
        latency_ms=12.5,
        route=IntentRoute.FAST_TRACK_HYBRID_RAG,
        crag_retry_count=1,
        rewritten_query="NVIDIA FY2024 revenue",
        stage_latencies={
            "rewrite_ms": 4.0,
            "dense_search_ms": 12.0,
            "sparse_search_ms": 6.0,
            "rerank_ms": 8.0,
        },
    )
    return chunk, response


def _parse_sse_frames(body: str) -> list[str]:
    frames: list[str] = []
    for line in body.splitlines():
        trimmed = line.strip()
        if trimmed.startswith("data: "):
            frames.append(trimmed[6:])
    return frames


@pytest.mark.asyncio
async def test_stream_endpoint_wire_framing_cache_miss() -> None:
    chunk, rag_response = _make_sample_chunk_and_response()

    async def _events() -> AsyncGenerator[QueryStreamEvent, None]:
        yield SourcesEvent(sources=[chunk])
        yield TokenEvent(content="The revenue ")
        yield TokenEvent(content="grew to $47.5B [1].")
        yield AnswerEvent(response=rag_response, cache_hit=False)

    runner = MagicMock()
    runner.stream_query = AsyncMock(return_value=QueryStream(cache_hit=False, events=_events()))

    app.dependency_overrides[get_query_runner] = lambda: runner
    try:
        transport = ASGITransport(app=app, client=("198.51.100.10", 54321))
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/query/stream",
                json={"query": "What was revenue?"},
                headers={"X-Forwarded-For": "203.0.113.99"},
            )
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers["x-cache-hit"] == "false"

    # Untrusted peer: spoofed X-Forwarded-For must be ignored
    _, kwargs = runner.stream_query.call_args
    assert kwargs["client_id"] == "198.51.100.10"

    frames = _parse_sse_frames(resp.text)
    assert frames[-1] == "[DONE]"
    parsed = [json.loads(f) for f in frames[:-1]]
    assert [p["event"] for p in parsed] == ["sources", "token", "token", "verification"]

    assert parsed[0]["data"] == [
        {
            "source_id": 1,
            "document_title": "NVIDIA 10-K",
            "page": 45,
            "section": "Item 7",
            "similarity_score": 0.93,
        }
    ]
    assert parsed[1]["content"] == "The revenue "
    assert parsed[2]["content"] == "grew to $47.5B [1]."

    verif = parsed[3]["data"]
    assert verif["is_answerable"] is True
    assert verif["verified_answer"] == "The revenue grew to $47.5B [1]."
    assert verif["confidence_score"] == 0.98
    assert verif["has_unverified"] is False
    assert verif["latency_ms"] == 12.5
    assert verif["route"] == IntentRoute.FAST_TRACK_HYBRID_RAG.value
    assert verif["crag_retry_count"] == 1
    assert verif["rewritten_query"] == "NVIDIA FY2024 revenue"
    assert verif["stage_latencies"] == {
        "rewrite_ms": 4.0,
        "dense_search_ms": 12.0,
        "sparse_search_ms": 6.0,
        "rerank_ms": 8.0,
    }
    assert verif["citations"][0]["bbox"] == {"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}
    assert verif["citations"][0]["metadata"] == {"block_index": 5}
    assert verif["citations"][0]["match_tier"] == "exact"
    assert len(verif["sources"]) == 1


@pytest.mark.asyncio
async def test_stream_endpoint_sets_cache_hit_header_true() -> None:
    chunk, rag_response = _make_sample_chunk_and_response()

    async def _events() -> AsyncGenerator[QueryStreamEvent, None]:
        yield SourcesEvent(sources=[chunk])
        yield TokenEvent(content=rag_response.answer)
        yield AnswerEvent(response=rag_response, cache_hit=True)

    runner = MagicMock()
    runner.stream_query = AsyncMock(return_value=QueryStream(cache_hit=True, events=_events()))

    app.dependency_overrides[get_query_runner] = lambda: runner
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/query/stream",
                json={"query": "What was revenue?"},
            )
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 200
    assert resp.headers["x-cache-hit"] == "true"
    frames = _parse_sse_frames(resp.text)
    assert frames[-1] == "[DONE]"


@pytest.mark.asyncio
async def test_query_and_stream_honor_trusted_proxies_exact_and_cidr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunk, rag_response = _make_sample_chunk_and_response()

    async def _events() -> AsyncGenerator[QueryStreamEvent, None]:
        yield SourcesEvent(sources=[chunk])
        yield AnswerEvent(response=rag_response, cache_hit=False)

    runner = MagicMock()
    runner.run_query = AsyncMock(return_value=QueryResult(response=rag_response, cache_hit=False))
    runner.stream_query = AsyncMock(return_value=QueryStream(cache_hit=False, events=_events()))

    trusted_settings = Settings(TRUSTED_PROXIES=["10.0.0.1", "10.10.0.0/16"])
    monkeypatch.setattr("app.api.v1.endpoints.query.get_settings", lambda: trusted_settings)

    app.dependency_overrides[get_query_runner] = lambda: runner
    try:
        # Exact IP trusted proxy on /query
        transport_exact = ASGITransport(app=app, client=("10.0.0.1", 1234))
        async with AsyncClient(transport=transport_exact, base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/query",
                json={"query": "What was revenue?"},
                headers={"X-Forwarded-For": "203.0.113.5, 10.0.0.1"},
            )
        assert resp.status_code == 200
        assert runner.run_query.call_args.kwargs["client_id"] == "203.0.113.5"

        # CIDR trusted proxy on /query/stream with invalid leading entry skipped
        transport_cidr = ASGITransport(app=app, client=("10.10.4.25", 1234))
        async with AsyncClient(transport=transport_cidr, base_url="http://test") as client:
            resp_s = await client.post(
                "/api/v1/query/stream",
                json={"query": "What was revenue?"},
                headers={"X-Forwarded-For": "invalid, 198.51.100.7, 10.10.4.25"},
            )
        assert resp_s.status_code == 200
        assert runner.stream_query.call_args.kwargs["client_id"] == "198.51.100.7"
    finally:
        app.dependency_overrides.clear()


def test_resolve_client_id_edge_cases() -> None:
    req_no_client = MagicMock()
    req_no_client.client = None
    req_no_client.headers = {"x-forwarded-for": "203.0.113.1"}
    assert resolve_client_id(req_no_client, ["127.0.0.1"]) == "127.0.0.1"

    req_bad_xff = MagicMock()
    req_bad_xff.client = MagicMock(host="10.0.0.1")
    req_bad_xff.headers = {"x-forwarded-for": "not-an-ip"}
    assert resolve_client_id(req_bad_xff, ["10.0.0.1"]) == "10.0.0.1"

    req_bad_entry = MagicMock()
    req_bad_entry.client = MagicMock(host="10.0.0.2")
    req_bad_entry.headers = {"x-forwarded-for": "203.0.113.8"}
    assert resolve_client_id(req_bad_entry, ["bad-cidr", "10.0.0.0/24"]) == "203.0.113.8"

    req_untrusted = MagicMock()
    req_untrusted.client = MagicMock(host="192.0.2.50")
    req_untrusted.headers = {"x-forwarded-for": "203.0.113.9"}
    assert resolve_client_id(req_untrusted, []) == "192.0.2.50"
    assert resolve_client_id(req_untrusted, ["10.0.0.0/8"]) == "192.0.2.50"
