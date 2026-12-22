"""Offline unit tests verifying Phase 5 Milestone M0 Backend Fixes (B1, B5, B7, B8, B9)."""

from unittest.mock import patch

import pytest

from app.schemas.query import (
    Citation,
    CitationSourceType,
    QueryRequest,
    RAGResponse,
)
from app.services.agent.external_search import ExternalSearchTool


def test_b1_b9_query_request_fields():
    """B1 & B9: QueryRequest includes bypass_cache and resolve_parents fields."""
    req = QueryRequest(query="Test query with options", bypass_cache=True, resolve_parents=False)
    assert req.bypass_cache is True
    assert req.resolve_parents is False

    req_default = QueryRequest(query="Default options query")
    assert req_default.bypass_cache is False
    assert req_default.resolve_parents is True


def test_b1_expanded_canonical_scope_hash():
    """B1: canonical_scope_hash incorporates all execution parameters deterministically."""
    from unittest.mock import AsyncMock

    from app.schemas.query import IntentRoute
    from app.services.cache.semantic_cache import SemanticCacheService

    cache = SemanticCacheService(redis=AsyncMock())

    base_hash = cache.canonical_scope_hash("hybrid", top_k=5)

    # Test each parameter variation creates a distinct hash
    assert cache.canonical_scope_hash("hybrid", top_k=5, resolve_parents=False) != base_hash
    assert cache.canonical_scope_hash("hybrid", top_k=5, enable_agent=True) != base_hash
    assert (
        cache.canonical_scope_hash(
            "hybrid", top_k=5, route_override=IntentRoute.STRUCTURED_SQL_ANALYTICS.value
        )
        != base_hash
    )
    assert cache.canonical_scope_hash("hybrid", top_k=5, enable_query_rewrite=True) != base_hash
    assert cache.canonical_scope_hash("hybrid", top_k=5, enable_hyde=True) != base_hash
    assert cache.canonical_scope_hash("hybrid", top_k=5, allow_external_fallback=True) != base_hash
    assert cache.canonical_scope_hash("hybrid", top_k=5, max_crag_retries=1) != base_hash
    assert cache.canonical_scope_hash("hybrid", top_k=5, weight_dense=0.7) != base_hash
    assert cache.canonical_scope_hash("hybrid", top_k=5, weight_sparse=0.3) != base_hash


def test_b9_agent_state_resolve_parents():
    """B9: AgentState carries resolve_parents and defaults to True."""
    from app.services.agent.orchestrator import AgentState

    state_default = AgentState(query="test", original_query="test")
    assert state_default.resolve_parents is True

    state_custom = AgentState(query="test", original_query="test", resolve_parents=False)
    assert state_custom.resolve_parents is False


def test_b5_rag_response_stage_latencies():
    """B5: RAGResponse supports stage_latencies dictionary or None."""
    resp = RAGResponse(
        answer="Sample answer",
        confidence_score=0.9,
        latency_ms=120.5,
        stage_latencies={"dense_search_ms": 15.2, "rerank_ms": 25.0},
    )
    assert resp.stage_latencies is not None
    assert resp.stage_latencies["dense_search_ms"] == 15.2
    assert resp.stage_latencies["rerank_ms"] == 25.0

    resp_none = RAGResponse(
        answer="Sample answer",
        confidence_score=0.9,
        latency_ms=120.5,
        stage_latencies=None,
    )
    assert resp_none.stage_latencies is None

    resp_default = RAGResponse(
        answer="Sample answer",
        confidence_score=0.9,
        latency_ms=120.5,
    )
    assert resp_default.stage_latencies is None


def test_b8_citation_match_tier_and_rehomed_from():
    """B8: Citation model supports match_tier and rehomed_from attributes."""
    citation = Citation(
        source_id=2,
        document_title="Sample Doc",
        page_start=1,
        page_end=1,
        section_path="Intro",
        supporting_quote="Key revenue was $50M.",
        match_tier="normalized",
        rehomed_from=1,
    )
    assert citation.match_tier == "normalized"
    assert citation.rehomed_from == 1
    assert citation.source_type == CitationSourceType.DOCUMENT


@pytest.mark.asyncio
async def test_b7_external_search_tool_returns_empty_on_failure():
    """B7: When external search encounters errors, return [] instead of synthetic chunk."""
    tool = ExternalSearchTool(timeout_seconds=0.5)
    with patch("httpx.AsyncClient.get", side_effect=Exception("Network failure")):
        results = await tool.search("Any query", allow_external_fallback=True)
        assert results == []
