"""Query endpoints for grounded answers and real-time Server-Sent Events (SSE) streaming."""

import ipaddress
import json
import logging
from collections.abc import AsyncGenerator, Sequence

from fastapi import APIRouter, BackgroundTasks, Depends, Request, Response
from fastapi.responses import StreamingResponse

from app.api.dependencies import get_query_runner
from app.core.config import get_settings
from app.schemas.query import QueryRequest, RAGResponse, RetrievedChunk
from app.services.query.runner import AnswerEvent, QueryRunner, SourcesEvent, TokenEvent

logger = logging.getLogger(__name__)

router = APIRouter()


def _peer_is_trusted(peer_ip: str, trusted_proxies: Sequence[str]) -> bool:
    """Return True if the direct TCP peer matches an IP or CIDR in ``trusted_proxies``."""
    if not trusted_proxies:
        return False
    try:
        parsed_peer = ipaddress.ip_address(peer_ip)
    except ValueError:
        return False
    for entry in trusted_proxies:
        candidate = entry.strip()
        if not candidate:
            continue
        try:
            if "/" in candidate:
                if parsed_peer in ipaddress.ip_network(candidate, strict=False):
                    return True
            elif parsed_peer == ipaddress.ip_address(candidate):
                return True
        except ValueError:
            logger.warning("Ignoring invalid TRUSTED_PROXIES entry: %s", candidate)
    return False


def resolve_client_id(http_request: Request, trusted_proxies: Sequence[str]) -> str:
    """Resolve client IP, honoring X-Forwarded-For only when the peer is a trusted proxy."""
    peer_host = (
        http_request.client.host if http_request.client and http_request.client.host else None
    )
    if peer_host is None:
        return "127.0.0.1"

    if _peer_is_trusted(peer_host, trusted_proxies):
        forwarded = http_request.headers.get("x-forwarded-for", "")
        for part in forwarded.split(","):
            candidate = part.strip()
            if not candidate:
                continue
            try:
                return str(ipaddress.ip_address(candidate))
            except ValueError:
                continue

    return peer_host


def _format_sources_sse(sources: list[RetrievedChunk]) -> str:
    payload = [
        {
            "source_id": s.source_id,
            "document_title": s.document_title,
            "page": s.page_start,
            "section": s.section_path,
            "similarity_score": s.similarity_score,
        }
        for s in sources
    ]
    return f"data: {json.dumps({'event': 'sources', 'data': payload})}\n\n"


def _format_token_sse(content: str) -> str:
    return f"data: {json.dumps({'event': 'token', 'content': content})}\n\n"


def _format_verification_sse(rag_response: RAGResponse) -> str:
    citations_payload = [
        {
            "source_id": c.source_id,
            "document_id": str(c.document_id) if c.document_id else None,
            "document_title": c.document_title,
            "page_start": c.page_start,
            "page_end": c.page_end,
            "section_path": c.section_path,
            "supporting_quote": c.supporting_quote,
            "bbox": c.bbox,
            "source_type": (
                c.source_type.value if hasattr(c.source_type, "value") else c.source_type
            ),
            "match_tier": c.match_tier,
            "rehomed_from": c.rehomed_from,
            "metadata": c.metadata,
        }
        for c in rag_response.citations
    ]
    verification_payload = {
        "is_answerable": rag_response.is_answerable,
        "verified_answer": rag_response.answer,
        "citations": citations_payload,
        "sources": [s.model_dump(mode="json") for s in rag_response.sources],
        "confidence_score": rag_response.confidence_score,
        "has_unverified": "[unverified:" in rag_response.answer,
        "latency_ms": rag_response.latency_ms,
        "candidate_facts": [f.model_dump(mode="json") for f in rag_response.candidate_facts],
        "execution_trace": [t.model_dump(mode="json") for t in rag_response.execution_trace],
        "route": rag_response.route.value if rag_response.route else None,
        "crag_retry_count": rag_response.crag_retry_count,
        "sql_query_executed": rag_response.sql_query_executed,
        "rewritten_query": rag_response.rewritten_query,
        "stage_latencies": rag_response.stage_latencies,
    }
    return f"data: {json.dumps({'event': 'verification', 'data': verification_payload})}\n\n"


@router.post("/query", response_model=RAGResponse)
async def query_rag(
    request: QueryRequest,
    response: Response,
    background_tasks: BackgroundTasks,
    http_request: Request,
    runner: QueryRunner = Depends(get_query_runner),
) -> RAGResponse:
    """Execute vector search and generate grounded answer with citations and confidence score."""
    client_id = resolve_client_id(http_request, get_settings().TRUSTED_PROXIES)

    result = await runner.run_query(
        request,
        client_id=client_id,
        schedule_background=background_tasks.add_task,
    )
    response.headers["X-Cache-Hit"] = "true" if result.cache_hit else "false"
    return result.response


@router.post("/query/stream")
async def stream_query_rag(
    request: QueryRequest,
    http_request: Request,
    runner: QueryRunner = Depends(get_query_runner),
) -> StreamingResponse:
    """Stream grounded answer tokens via Server-Sent Events (SSE)."""
    client_id = resolve_client_id(http_request, get_settings().TRUSTED_PROXIES)
    query_stream = await runner.stream_query(request, client_id=client_id)

    async def sse_event_publisher() -> AsyncGenerator[str, None]:
        async for event in query_stream.events:
            if isinstance(event, SourcesEvent):
                yield _format_sources_sse(event.sources)
            elif isinstance(event, TokenEvent):
                yield _format_token_sse(event.content)
            elif isinstance(event, AnswerEvent):
                yield _format_verification_sse(event.response)
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        sse_event_publisher(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Cache-Hit": "true" if query_stream.cache_hit else "false",
        },
    )
