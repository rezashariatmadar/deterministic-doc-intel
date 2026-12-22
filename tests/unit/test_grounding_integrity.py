"""Regression tests enforcing grounding integrity across generation, cache, runner, and agent."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from app.schemas.query import (
    Citation,
    ExtractionStatus,
    IntentRoute,
    QueryRequest,
    RAGResponse,
    RetrievedChunk,
)
from app.services.agent.grader import FactExtractorAndVerifier
from app.services.agent.orchestrator import AgentOrchestrator, AgentState
from app.services.cache.semantic_cache import SemanticCacheService
from app.services.providers.base import EmbeddingProvider, LLMProvider
from app.services.query.runner import AnswerEvent, QueryRunner
from app.services.retrieval.generator import GroundedGenerator
from app.services.security.guardrails import (
    PIIRedactor,
    PromptInjectionDetector,
    RateLimiter,
)
from tests.unit.test_semantic_cache import MockRedis

SOURCE_TEXT = "Revenue was 47 billion dollars."


def _source_chunk(source_id: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        source_id=source_id,
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_title="Fixture",
        page_start=1,
        page_end=1,
        section_path="Results",
        element_type="prose",
        text=SOURCE_TEXT,
        contextualized_text=SOURCE_TEXT,
        similarity_score=1.0,
    )


class _FixedLLM(LLMProvider):
    def __init__(self, text: str) -> None:
        super().__init__(model_name="fake-llm")
        self.text = text

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        return self.text

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> AsyncGenerator[str, None]:
        yield self.text


class _FixedEmbedding(EmbeddingProvider):
    def __init__(self) -> None:
        super().__init__(model_name="fake-embed", dimension=4)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    async def embed_query(self, query: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


class _FakeMemory:
    def __init__(self) -> None:
        self.turns: list[tuple[str, str, str]] = []

    async def contextualize_query(self, session_id: str, query: str) -> str:
        return query

    async def add_turn(self, session_id: str, user_query: str, assistant_response: str) -> None:
        self.turns.append((session_id, user_query, assistant_response))


def _make_runner(
    *,
    llm_text: str,
    chunks: list[RetrievedChunk],
    cache: SemanticCacheService,
    memory: _FakeMemory,
) -> QueryRunner:
    @asynccontextmanager
    async def _session_factory() -> AsyncGenerator[Any, None]:
        yield AsyncMock()

    class _FakeSearch:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.last_stage_latencies = {"dense_search_ms": 1.0}

        async def search(self, **kwargs: Any) -> list[RetrievedChunk]:
            return list(chunks)

    return QueryRunner(
        session_factory=_session_factory,
        embedding_provider=_FixedEmbedding(),
        llm_provider=_FixedLLM(llm_text),
        semantic_cache=cache,
        rate_limiter=RateLimiter(redis_client=None, limit=100, window_seconds=60),
        prompt_detector=PromptInjectionDetector(),
        pii_redactor=PIIRedactor(),
        conversation_memory=memory,  # type: ignore[arg-type]
        log_writer=AsyncMock(),
        search_service_factory=_FakeSearch,
    )


@pytest.mark.parametrize(
    ("name", "answer", "expected_answerable", "forbidden_fragment"),
    [
        ("correct_47b_cited", "Revenue was $47B [1].", True, None),
        ("correct_47_billion_cited", "Revenue was 47 billion dollars [1].", True, None),
        ("incorrect_999b_cited", "Revenue was 999 billion dollars [1].", False, "999"),
        ("incorrect_999b_uncited", "Revenue was 999 billion dollars.", False, "999"),
        ("correct_47b_uncited", "Revenue was 47 billion dollars.", False, "47 billion"),
        (
            "unsupported_before_supported",
            "Revenue was 999 billion dollars. Revenue was 47 billion dollars [1].",
            False,
            "999",
        ),
        (
            "unsupported_after_supported",
            "Revenue was 47 billion dollars [1]. Revenue was 999 billion dollars.",
            False,
            "999",
        ),
        (
            "cited_wrong_before_supported",
            "Revenue was 999 billion dollars [1]. Revenue was 47 billion dollars [1].",
            False,
            "999",
        ),
        (
            "wrong_company",
            "Acme Corp revenue was 47 billion dollars [1].",
            False,
            "Acme",
        ),
        (
            "wrong_year",
            "Revenue was 47 billion dollars in 2022 [1].",
            False,
            "2022",
        ),
        (
            "wrong_unit_million",
            "Revenue was 47 million dollars [1].",
            False,
            "million",
        ),
        (
            "wrong_unit_euros",
            "Revenue was 47 billion euros [1].",
            False,
            "euros",
        ),
        ("empty_output", "", False, None),
        ("whitespace_output", "   \n\t  ", False, None),
        (
            "genuine_abstention",
            "The provided documents do not contain sufficient information to answer this question.",
            False,
            None,
        ),
    ],
)
def test_finalize_stream_response_grounding_matrix(
    name: str,
    answer: str,
    expected_answerable: bool,
    forbidden_fragment: str | None,
) -> None:
    chunk = _source_chunk()
    gen = GroundedGenerator()
    result = gen.finalize_stream_response(answer, [chunk], perf_counter())

    assert result.is_answerable is expected_answerable, f"{name}: {result!r}"
    if expected_answerable:
        assert len(result.citations) >= 1, name
        assert result.confidence_score > 0.0, name
        assert "[unverified:" not in result.answer, name
    else:
        assert result.confidence_score == 0.0, name
        assert result.citations == [], name
        assert "do not contain sufficient information" in result.answer.lower(), name
        if forbidden_fragment is not None:
            assert forbidden_fragment not in result.answer, name


@pytest.mark.asyncio
async def test_sync_stream_and_agent_grounding_decisions_match() -> None:
    chunk = _source_chunk()
    unsafe_output = "Revenue was 999 billion dollars."

    # 1. Sync via QueryRunner
    cache_sync = SemanticCacheService(redis=MockRedis(), threshold=0.94)
    memory_sync = _FakeMemory()
    runner_sync = _make_runner(
        llm_text=unsafe_output, chunks=[chunk], cache=cache_sync, memory=memory_sync
    )
    req = QueryRequest(query="What was revenue?", session_id="sess-sync")
    sync_res = await runner_sync.run_query(req, client_id="127.0.0.1")

    # 2. Stream via QueryRunner
    cache_stream = SemanticCacheService(redis=MockRedis(), threshold=0.94)
    memory_stream = _FakeMemory()
    runner_stream = _make_runner(
        llm_text=unsafe_output, chunks=[chunk], cache=cache_stream, memory=memory_stream
    )
    stream = await runner_stream.stream_query(
        QueryRequest(query="What was revenue?", session_id="sess-stream"),
        client_id="127.0.0.1",
    )
    terminal_events = [ev async for ev in stream.events if isinstance(ev, AnswerEvent)]
    assert len(terminal_events) == 1
    stream_res = terminal_events[0].response

    # 3. Agentic document generation via AgentOrchestrator
    orchestrator = AgentOrchestrator(
        db=AsyncMock(),
        embedding_provider=_FixedEmbedding(),
        llm_provider=_FixedLLM(unsafe_output),
    )
    orchestrator.vector_search.search = AsyncMock(return_value=[chunk])  # type: ignore[method-assign]
    agent_res = await orchestrator.run(
        AgentState(
            query="What was revenue?",
            original_query="What was revenue?",
            route_override=IntentRoute.FAST_TRACK_HYBRID_RAG,
        )
    )

    for res in (sync_res.response, stream_res, agent_res):
        assert res.is_answerable is False
        assert res.confidence_score == 0.0
        assert res.citations == []
        assert "999" not in res.answer
        assert "do not contain sufficient information" in res.answer.lower()

    # Rejected answers must not pollute conversation memory or verified candidate facts
    assert memory_sync.turns == []
    assert memory_stream.turns == []
    assert all(f.status != ExtractionStatus.VERIFIED for f in agent_res.candidate_facts)


@pytest.mark.asyncio
async def test_supported_repeated_query_hits_cache_and_unsupported_never_replays() -> None:
    chunk = _source_chunk()
    redis = MockRedis()
    cache = SemanticCacheService(redis=redis, threshold=0.94)
    memory = _FakeMemory()

    # 1. Supported query stores and hits cache on repeat
    good_runner = _make_runner(
        llm_text="Revenue was 47 billion dollars [1].",
        chunks=[chunk],
        cache=cache,
        memory=memory,
    )
    req = QueryRequest(query="What was revenue?", session_id="sess-good")
    first = await good_runner.run_query(req, client_id="127.0.0.1")
    assert first.cache_hit is False
    assert first.response.is_answerable is True
    assert len(first.response.citations) == 1

    second = await good_runner.run_query(req, client_id="127.0.0.1")
    assert second.cache_hit is True
    assert second.response.is_answerable is True
    assert second.response.answer == first.response.answer

    # 2. Unsupported query is rejected, never stored, and never replayed
    bad_redis = MockRedis()
    bad_cache = SemanticCacheService(redis=bad_redis, threshold=0.94)
    bad_memory = _FakeMemory()
    bad_runner = _make_runner(
        llm_text="Revenue was 999 billion dollars.",
        chunks=[chunk],
        cache=bad_cache,
        memory=bad_memory,
    )
    bad_req = QueryRequest(query="What was revenue?", session_id="sess-bad")
    bad_first = await bad_runner.run_query(bad_req, client_id="127.0.0.1")
    assert bad_first.cache_hit is False
    assert bad_first.response.is_answerable is False
    assert "999" not in bad_first.response.answer
    assert bad_memory.turns == []
    assert bad_redis.hashes == {}
    assert bad_redis.strings == {}

    bad_second = await bad_runner.run_query(bad_req, client_id="127.0.0.1")
    assert bad_second.cache_hit is False
    assert bad_second.response.is_answerable is False
    assert "999" not in bad_second.response.answer


@pytest.mark.asyncio
async def test_cache_rejects_previously_cached_unsafe_legacy_entry_on_read() -> None:
    import json

    redis = MockRedis()
    cache = SemanticCacheService(redis=redis, threshold=0.94)
    scope_hash = cache.canonical_scope_hash(search_mode="hybrid")
    vec = [1.0, 0.0, 0.0, 0.0]

    # Seed a legacy poisoned entry directly into Redis (no cache_version, empty citations)
    poisoned = RAGResponse(
        answer="Revenue was 999 billion dollars.",
        is_answerable=True,
        citations=[],
        sources=[_source_chunk()],
        confidence_score=0.75,
        latency_ms=10.0,
    )
    entry_id = str(uuid4())
    await redis.set(f"semcache:resp:{entry_id}", json.dumps(poisoned.model_dump(mode="json")))
    await redis.hset(
        f"semcache:scope:{scope_hash}",
        entry_id,
        json.dumps(
            {
                "entry_id": entry_id,
                "vector": vec,
                "timestamp": 1700000000.0,
                "document_ids": [],
            }
        ),
    )

    hit, _ = await cache.lookup(vec, scope_hash)
    assert hit is None
    # Stale unsafe index entry is pruned on read without flushing Redis
    assert entry_id not in redis.hashes.get(f"semcache:scope:{scope_hash}", {})


@pytest.mark.asyncio
async def test_cache_rejects_uncited_response_on_store_even_with_high_confidence() -> None:
    redis = MockRedis()
    cache = SemanticCacheService(redis=redis, threshold=0.94)
    scope_hash = cache.canonical_scope_hash(search_mode="hybrid")
    unsafe = RAGResponse(
        answer="Revenue was 999 billion dollars.",
        is_answerable=True,
        citations=[],
        sources=[_source_chunk()],
        confidence_score=0.95,
        latency_ms=5.0,
    )
    assert await cache.store([1.0, 0.0, 0.0, 0.0], scope_hash, unsafe) is False


@pytest.mark.asyncio
async def test_cache_rejects_mixed_answer_with_one_valid_citation_on_store_and_read() -> None:
    import json

    chunk = _source_chunk()
    redis = MockRedis()
    cache = SemanticCacheService(redis=redis, threshold=0.94)
    scope_hash = cache.canonical_scope_hash(search_mode="hybrid")
    vec = [1.0, 0.0, 0.0, 0.0]

    mixed = RAGResponse(
        answer="Revenue was 999 billion dollars. Revenue was 47 billion dollars [1].",
        is_answerable=True,
        citations=[
            Citation(
                source_id=1,
                document_id=chunk.document_id,
                document_title=chunk.document_title,
                page_start=1,
                page_end=1,
                section_path="Results",
                supporting_quote=SOURCE_TEXT,
            )
        ],
        sources=[chunk],
        confidence_score=0.95,
        latency_ms=5.0,
    )
    assert await cache.store(vec, scope_hash, mixed) is False

    # Even if forced into Redis directly, lookup must refuse to replay it
    entry_id = str(uuid4())
    await redis.set(f"semcache:resp:{entry_id}", json.dumps(mixed.model_dump(mode="json")))
    await redis.hset(
        f"semcache:scope:{scope_hash}",
        entry_id,
        json.dumps(
            {
                "entry_id": entry_id,
                "cache_version": 2,
                "vector": vec,
                "timestamp": 1700000000.0,
                "document_ids": [str(chunk.document_id)],
            }
        ),
    )
    hit, _ = await cache.lookup(vec, scope_hash)
    assert hit is None


@pytest.mark.asyncio
async def test_fact_verifier_does_not_mark_uncited_term_overlap_verified() -> None:
    chunk = _source_chunk()
    verifier = FactExtractorAndVerifier()
    facts = await verifier.extract_and_verify(
        query="What was revenue?",
        answer="Revenue was 47 billion dollars.",
        chunks=[chunk],
        is_answerable=True,
    )
    assert all(f.status != ExtractionStatus.VERIFIED for f in facts)


@pytest.mark.asyncio
async def test_chitchat_route_remains_preserved() -> None:
    orchestrator = AgentOrchestrator(
        db=AsyncMock(),
        embedding_provider=_FixedEmbedding(),
        llm_provider=_FixedLLM("ignored"),
    )
    res = await orchestrator.run(
        AgentState(
            query="Hello!",
            original_query="Hello!",
            route_override=IntentRoute.CHITCHAT_OR_OUT_OF_DOMAIN,
        )
    )
    assert res.is_answerable is True
    assert res.confidence_score == 1.0
    assert res.route == IntentRoute.CHITCHAT_OR_OUT_OF_DOMAIN
