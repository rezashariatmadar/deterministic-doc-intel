"""End-to-end Query execution runner with short-lived DB sessions and cache hygiene."""

import logging
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Any, Protocol

from app.core.logging import get_correlation_id
from app.db.repositories.telemetry import TelemetryRepository
from app.schemas.metrics import QueryLogCreate
from app.schemas.query import QueryRequest, RAGResponse, RetrievedChunk
from app.services.agent.memory import ConversationMemoryService
from app.services.agent.orchestrator import AgentOrchestrator, AgentState
from app.services.cache.semantic_cache import SemanticCacheService
from app.services.providers.base import EmbeddingProvider, LLMProvider
from app.services.retrieval.generator import GroundedGenerator, is_grounding_valid
from app.services.retrieval.reranker import CrossEncoderReranker
from app.services.retrieval.vector_search import VectorSearchService
from app.services.security.guardrails import (
    PIIRedactor,
    PromptInjectionDetector,
    RateLimiter,
)
from app.services.telemetry.cost import CostEstimator

logger = logging.getLogger(__name__)


class SessionFactory(Protocol):
    """Async context manager factory yielding a short-lived database session."""

    def __call__(self) -> AbstractAsyncContextManager[Any]: ...


class LogWriter(Protocol):
    """Optional callback for persisting QueryLogCreate telemetry records."""

    async def __call__(self, log_entry: QueryLogCreate) -> Any: ...


class BackgroundScheduler(Protocol):
    """Optional scheduler for deferred post-response work (e.g. FastAPI BackgroundTasks)."""

    def __call__(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any: ...


@dataclass(slots=True)
class QueryResult:
    """Result of executing a Query through QueryRunner."""

    response: RAGResponse
    cache_hit: bool


@dataclass(slots=True)
class SourcesEvent:
    """Streaming domain event carrying retrieved source chunks before tokens arrive."""

    sources: list[RetrievedChunk]


@dataclass(slots=True)
class TokenEvent:
    """Streaming domain event carrying one generated answer token or chunk."""

    content: str


@dataclass(slots=True)
class AnswerEvent:
    """Terminal streaming domain event carrying the verified Grounded Answer."""

    response: RAGResponse
    cache_hit: bool


QueryStreamEvent = SourcesEvent | TokenEvent | AnswerEvent


@dataclass(slots=True)
class QueryStream:
    """Opened streaming Query exposing cache-hit metadata before token emission begins."""

    cache_hit: bool
    events: AsyncIterator[QueryStreamEvent]


@dataclass(slots=True)
class _PreparedQuery:
    """Validated, redacted, contextualized Query state with pre-run Scope Hash and vector."""

    sanitized_query: str
    effective_query: str
    scope_hash: str | None
    query_vector: list[float] | None

    @property
    def current_rewrite(self) -> str | None:
        return self.effective_query if self.effective_query != self.sanitized_query else None


def compute_scope_hash(
    semantic_cache: SemanticCacheService,
    request: QueryRequest,
) -> str:
    """Compute canonical Scope Hash including all Query options for semantic caching."""
    route_override_val = (
        str(request.route_override.value) if request.route_override is not None else None
    )
    return semantic_cache.canonical_scope_hash(
        search_mode=request.search_mode,
        filters=request.filters,
        top_k=request.top_k,
        enable_reranker=request.enable_reranker,
        resolve_parents=request.resolve_parents,
        enable_agent=request.enable_agent,
        route_override=route_override_val,
        enable_query_rewrite=request.enable_query_rewrite,
        enable_hyde=request.enable_hyde,
        allow_external_fallback=request.allow_external_fallback,
        max_crag_retries=request.max_crag_retries,
        weight_dense=request.weight_dense,
        weight_sparse=request.weight_sparse,
    )


def _default_search_service_factory(
    db: Any,
    embedding_provider: EmbeddingProvider,
    llm_provider: LLMProvider,
    reranker: CrossEncoderReranker | None,
) -> VectorSearchService:
    return VectorSearchService(
        session=db,
        embedding_provider=embedding_provider,
        llm_provider=llm_provider,
        reranker=reranker,
    )


def _default_orchestrator_factory(
    db: Any,
    embedding_provider: EmbeddingProvider,
    llm_provider: LLMProvider,
    reranker: CrossEncoderReranker | None,
) -> AgentOrchestrator:
    return AgentOrchestrator(
        db=db,
        embedding_provider=embedding_provider,
        llm_provider=llm_provider,
        reranker=reranker,
    )


def _default_generator_factory(llm_provider: LLMProvider) -> GroundedGenerator:
    return GroundedGenerator(llm_provider=llm_provider)


class QueryRunner:
    """
    Deep Query execution module unifying guardrails, conversational memory,
    semantic caching, standard/agentic dispatch, cost estimation, and telemetry.

    Uses a short-lived ``session_factory`` so database connections are scoped tightly
    to retrieval/agent execution and telemetry persistence instead of spanning the
    entire request lifecycle. Structured around cohesive helper stages so streaming
    execution can share the same pipeline directly.
    """

    def __init__(
        self,
        *,
        session_factory: SessionFactory,
        embedding_provider: EmbeddingProvider,
        llm_provider: LLMProvider,
        reranker: CrossEncoderReranker | None = None,
        semantic_cache: SemanticCacheService | None = None,
        rate_limiter: RateLimiter,
        prompt_detector: PromptInjectionDetector,
        pii_redactor: PIIRedactor,
        conversation_memory: ConversationMemoryService,
        log_writer: LogWriter | None = None,
        search_service_factory: Callable[..., Any] = _default_search_service_factory,
        orchestrator_factory: Callable[..., Any] = _default_orchestrator_factory,
        generator_factory: Callable[..., Any] = _default_generator_factory,
    ) -> None:
        self.session_factory = session_factory
        self.embedding_provider = embedding_provider
        self.llm_provider = llm_provider
        self.reranker = reranker
        self.semantic_cache = semantic_cache
        self.rate_limiter = rate_limiter
        self.prompt_detector = prompt_detector
        self.pii_redactor = pii_redactor
        self.conversation_memory = conversation_memory
        self.log_writer = log_writer
        self.search_service_factory = search_service_factory
        self.orchestrator_factory = orchestrator_factory
        self.generator_factory = generator_factory

    def _compute_scope_hash(self, request: QueryRequest) -> str:
        assert self.semantic_cache is not None
        return compute_scope_hash(self.semantic_cache, request)

    async def _prepare_query(
        self,
        request: QueryRequest,
        client_id: str,
    ) -> _PreparedQuery:
        """Run rate limit, guardrails, memory contextualization, Scope Hash, and query embed."""
        await self.rate_limiter.enforce(client_id)
        self.prompt_detector.validate(request.query)
        sanitized_query = self.pii_redactor.redact(request.query)

        effective_query = sanitized_query
        if request.session_id:
            effective_query = await self.conversation_memory.contextualize_query(
                request.session_id, sanitized_query
            )

        scope_hash: str | None = None
        query_vector: list[float] | None = None
        if self.semantic_cache is not None and request.search_mode != "sparse":
            try:
                scope_hash = self._compute_scope_hash(request)
            except Exception as exc:
                logger.warning("Failed to compute semantic cache scope hash: %s", exc)
            try:
                query_vector = await self.embedding_provider.embed_query(effective_query)
            except Exception as exc:
                logger.warning("Failed to embed query for semantic cache: %s", exc)

        return _PreparedQuery(
            sanitized_query=sanitized_query,
            effective_query=effective_query,
            scope_hash=scope_hash,
            query_vector=query_vector,
        )

    async def _lookup_cache(
        self,
        prepared: _PreparedQuery,
        request: QueryRequest,
    ) -> RAGResponse | None:
        """Look up a cached Grounded Answer using precomputed Scope Hash and query vector."""
        if (
            self.semantic_cache is None
            or request.bypass_cache
            or prepared.scope_hash is None
            or prepared.query_vector is None
        ):
            return None
        try:
            cached_response, _similarity = await self.semantic_cache.lookup(
                query_vector=prepared.query_vector,
                scope_hash=prepared.scope_hash,
            )
            if cached_response is not None and not is_grounding_valid(cached_response):
                return None
            return cached_response
        except Exception as exc:
            logger.warning("Semantic cache lookup encountered error: %s", exc)
            return None

    async def _retrieve_chunks(
        self,
        request: QueryRequest,
        prepared: _PreparedQuery,
    ) -> tuple[list[RetrievedChunk], dict[str, float]]:
        """Execute standard retrieval inside a short-lived DB session."""
        async with self.session_factory() as db:
            search_service = self.search_service_factory(
                db,
                self.embedding_provider,
                self.llm_provider,
                self.reranker,
            )
            chunks: list[RetrievedChunk] = await search_service.search(
                query=prepared.effective_query,
                filters=request.filters,
                top_k=request.top_k,
                search_mode=request.search_mode,
                weight_dense=request.weight_dense,
                weight_sparse=request.weight_sparse,
                enable_reranker=request.enable_reranker,
                enable_query_rewrite=request.enable_query_rewrite,
                enable_hyde=request.enable_hyde,
                resolve_parents=request.resolve_parents,
            )
            raw_latencies = getattr(search_service, "last_stage_latencies", None)
            stage_latencies = dict(raw_latencies) if raw_latencies else {}
        return chunks, stage_latencies

    async def _run_agent(
        self,
        request: QueryRequest,
        prepared: _PreparedQuery,
    ) -> tuple[RAGResponse, list[RetrievedChunk], dict[str, float]]:
        """Execute multi-agent CRAG state machine with deep-copied filters and scoped session."""
        filters_copy = (
            request.filters.model_copy(deep=True) if request.filters is not None else None
        )
        initial_state = AgentState(
            query=prepared.effective_query,
            original_query=prepared.effective_query,
            session_id=request.session_id,
            filters=filters_copy,
            top_k=request.top_k,
            search_mode=request.search_mode,
            weight_dense=request.weight_dense,
            weight_sparse=request.weight_sparse,
            enable_reranker=request.enable_reranker,
            resolve_parents=request.resolve_parents,
            allow_external_fallback=request.allow_external_fallback,
            route_override=request.route_override,
            max_crag_retries=request.max_crag_retries,
        )
        async with self.session_factory() as db:
            orchestrator = self.orchestrator_factory(
                db,
                self.embedding_provider,
                self.llm_provider,
                self.reranker,
            )
            rag_response: RAGResponse = await orchestrator.run(initial_state)

        stage_latencies = dict(rag_response.stage_latencies or {})
        rag_response.stage_latencies = stage_latencies
        return rag_response, rag_response.sources, stage_latencies

    def _finalize_cache_hit(
        self,
        cached_response: RAGResponse,
        prepared: _PreparedQuery,
        start_time: float,
    ) -> tuple[RAGResponse, float]:
        """Copy cached Grounded Answer with current request latency and rewritten_query only."""
        total_latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        finalized = cached_response.model_copy(
            update={
                "latency_ms": total_latency_ms,
                "rewritten_query": prepared.current_rewrite,
            }
        )
        return finalized, total_latency_ms

    def _finalize_miss_response(
        self,
        rag_response: RAGResponse,
        prepared: _PreparedQuery,
        start_time: float,
        stage_latencies: dict[str, float],
    ) -> tuple[RAGResponse, float]:
        """Attach final latency, Stage Latencies, and current rewrite on a fresh answer."""
        total_latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        updates: dict[str, Any] = {
            "latency_ms": total_latency_ms,
            "stage_latencies": stage_latencies,
        }
        if prepared.current_rewrite is not None and rag_response.rewritten_query is None:
            updates["rewritten_query"] = prepared.current_rewrite
        return rag_response.model_copy(update=updates), total_latency_ms

    async def _record_memory_turn(
        self,
        request: QueryRequest,
        prepared: _PreparedQuery,
        response: RAGResponse,
    ) -> None:
        if not request.session_id or not response.is_answerable:
            return
        try:
            await self.conversation_memory.add_turn(
                request.session_id, prepared.sanitized_query, response.answer
            )
        except Exception as exc:
            logger.warning("Failed to save turn to conversational memory: %s", exc)

    async def _schedule_cache_store(
        self,
        prepared: _PreparedQuery,
        rag_response: RAGResponse,
        schedule_background: BackgroundScheduler | None,
    ) -> None:
        """Persist Grounded Answer into semantic cache with rewritten_query stripped."""
        if (
            self.semantic_cache is None
            or prepared.scope_hash is None
            or prepared.query_vector is None
        ):
            return
        try:
            cache_payload = rag_response.model_copy(update={"rewritten_query": None})
            if schedule_background is not None:
                schedule_background(
                    self.semantic_cache.store,
                    query_vector=prepared.query_vector,
                    scope_hash=prepared.scope_hash,
                    response=cache_payload,
                )
            else:
                await self.semantic_cache.store(
                    query_vector=prepared.query_vector,
                    scope_hash=prepared.scope_hash,
                    response=cache_payload,
                )
        except Exception as exc:
            logger.warning("Failed to schedule semantic cache store: %s", exc)

    def _estimate_usage(
        self,
        request: QueryRequest,
        prepared: _PreparedQuery,
        rag_response: RAGResponse,
        chunks: list[RetrievedChunk],
        *,
        cache_hit: bool,
    ) -> tuple[int, int, int, float]:
        """Compute prompt, completion, embedding tokens and estimated USD cost."""
        model_name = getattr(self.llm_provider, "model_name", "gpt-4o-mini")
        if cache_hit:
            prompt_tokens = 0
            completion_tokens = 0
            embedding_tokens = CostEstimator.estimate_tokens(prepared.effective_query)
        else:
            generator_helper = self.generator_factory(self.llm_provider)
            context_xml = generator_helper.build_context_xml(chunks) if chunks else ""
            prompt_text = f"{context_xml}\n{prepared.effective_query}"
            prompt_tokens = CostEstimator.estimate_tokens(prompt_text, model=model_name)
            completion_tokens = CostEstimator.estimate_tokens(rag_response.answer, model=model_name)
            embedding_tokens = (
                CostEstimator.estimate_tokens(prepared.effective_query)
                if request.search_mode in ("hybrid", "dense")
                else 0
            )
        cost_usd = CostEstimator.estimate_cost(
            model=model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            embedding_tokens=embedding_tokens,
        )
        return prompt_tokens, completion_tokens, embedding_tokens, cost_usd

    async def _persist_telemetry(
        self,
        request: QueryRequest,
        prepared: _PreparedQuery,
        rag_response: RAGResponse,
        chunks: list[RetrievedChunk],
        stage_latencies: dict[str, float],
        total_latency_ms: float,
        *,
        cache_hit: bool,
        llm_ttft_ms: float | None = None,
    ) -> None:
        """Persist QueryLogCreate telemetry via injected log_writer or short-lived session."""
        top_reranker_score: float | None = None
        if not cache_hit and chunks:
            rerank_scores = [c.rerank_score for c in chunks if c.rerank_score is not None]
            if rerank_scores:
                top_reranker_score = max(rerank_scores)

        prompt_tokens, completion_tokens, embedding_tokens, cost_usd = self._estimate_usage(
            request, prepared, rag_response, chunks, cache_hit=cache_hit
        )

        log_entry = QueryLogCreate(
            request_id=get_correlation_id() or str(uuid.uuid4()),
            session_id=request.session_id,
            query_text=prepared.effective_query,
            search_mode=request.search_mode,
            cache_hit=cache_hit,
            is_answerable=rag_response.is_answerable,
            confidence_score=rag_response.confidence_score,
            top_reranker_score=top_reranker_score,
            rewrite_ms=stage_latencies.get("rewrite_ms", 0.0),
            dense_search_ms=stage_latencies.get("dense_search_ms", 0.0),
            sparse_search_ms=stage_latencies.get("sparse_search_ms", 0.0),
            rerank_ms=stage_latencies.get("rerank_ms", 0.0),
            llm_ttft_ms=round(llm_ttft_ms, 2) if llm_ttft_ms is not None else None,
            total_latency_ms=total_latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            embedding_tokens=embedding_tokens,
            estimated_cost_usd=cost_usd,
        )

        try:
            if self.log_writer is not None:
                await self.log_writer(log_entry)
            else:
                async with self.session_factory() as db:
                    telemetry_repo = TelemetryRepository(db)
                    await telemetry_repo.log_query(log_entry)
        except Exception as exc:
            logger.warning("Failed to persist query telemetry: %s", exc)

    async def _finalize_miss_side_effects(
        self,
        request: QueryRequest,
        prepared: _PreparedQuery,
        final_response: RAGResponse,
        chunks: list[RetrievedChunk],
        stage_latencies: dict[str, float],
        total_latency_ms: float,
        *,
        schedule_background: BackgroundScheduler | None,
        llm_ttft_ms: float | None = None,
    ) -> None:
        """Record memory turn, cache store (stripped rewrite), and telemetry on a miss."""
        await self._record_memory_turn(request, prepared, final_response)
        await self._schedule_cache_store(prepared, final_response, schedule_background)
        await self._persist_telemetry(
            request,
            prepared,
            final_response,
            chunks,
            stage_latencies,
            total_latency_ms,
            cache_hit=False,
            llm_ttft_ms=llm_ttft_ms,
        )

    async def run_query(
        self,
        request: QueryRequest,
        *,
        client_id: str,
        schedule_background: BackgroundScheduler | None = None,
    ) -> QueryResult:
        """Execute a synchronous Query end-to-end and return Grounded Answer + cache flag."""
        start_time = time.perf_counter()
        prepared = await self._prepare_query(request, client_id)

        cached_response = await self._lookup_cache(prepared, request)
        if cached_response is not None:
            final_response, total_latency_ms = self._finalize_cache_hit(
                cached_response, prepared, start_time
            )
            await self._record_memory_turn(request, prepared, final_response)
            await self._persist_telemetry(
                request,
                prepared,
                final_response,
                [],
                {},
                total_latency_ms,
                cache_hit=True,
            )
            return QueryResult(response=final_response, cache_hit=True)

        if request.enable_agent or request.route_override is not None:
            rag_response, chunks, stage_latencies = await self._run_agent(request, prepared)
        else:
            chunks, stage_latencies = await self._retrieve_chunks(request, prepared)
            generator = self.generator_factory(self.llm_provider)
            rag_response = await generator.generate(query=prepared.effective_query, chunks=chunks)

        final_response, total_latency_ms = self._finalize_miss_response(
            rag_response, prepared, start_time, stage_latencies
        )
        await self._finalize_miss_side_effects(
            request,
            prepared,
            final_response,
            chunks,
            stage_latencies,
            total_latency_ms,
            schedule_background=schedule_background,
        )
        return QueryResult(response=final_response, cache_hit=False)

    async def stream_query(
        self,
        request: QueryRequest,
        *,
        client_id: str,
        schedule_background: BackgroundScheduler | None = None,
    ) -> QueryStream:
        """Execute a streaming Query, closing retrieval/agent DB sessions before token emission.

        Returns a ``QueryStream`` whose ``cache_hit`` flag is resolved before streaming begins
        so HTTP adapters can set response headers (e.g. ``X-Cache-Hit``) up front.
        """
        start_time = time.perf_counter()
        prepared = await self._prepare_query(request, client_id)

        cached_response = await self._lookup_cache(prepared, request)
        if cached_response is not None:
            final_response, _ = self._finalize_cache_hit(cached_response, prepared, start_time)

            async def _stream_cached() -> AsyncGenerator[QueryStreamEvent, None]:
                yield SourcesEvent(sources=final_response.sources)
                yield TokenEvent(content=final_response.answer)
                yield AnswerEvent(response=final_response, cache_hit=True)
                await self._record_memory_turn(request, prepared, final_response)
                total_latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
                await self._persist_telemetry(
                    request,
                    prepared,
                    final_response,
                    [],
                    {},
                    total_latency_ms,
                    cache_hit=True,
                )

            return QueryStream(cache_hit=True, events=_stream_cached())

        if request.enable_agent or request.route_override is not None:
            rag_response, chunks, stage_latencies = await self._run_agent(request, prepared)
            final_response, _ = self._finalize_miss_response(
                rag_response, prepared, start_time, stage_latencies
            )

            async def _stream_agent() -> AsyncGenerator[QueryStreamEvent, None]:
                yield SourcesEvent(sources=chunks)
                first_token_time = time.perf_counter()
                yield TokenEvent(content=final_response.answer)
                yield AnswerEvent(response=final_response, cache_hit=False)
                ttft_ms = (first_token_time - start_time) * 1000.0
                total_latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
                await self._finalize_miss_side_effects(
                    request,
                    prepared,
                    final_response,
                    chunks,
                    stage_latencies,
                    total_latency_ms,
                    schedule_background=schedule_background,
                    llm_ttft_ms=ttft_ms,
                )

            return QueryStream(cache_hit=False, events=_stream_agent())

        chunks, stage_latencies = await self._retrieve_chunks(request, prepared)

        async def _stream_standard() -> AsyncGenerator[QueryStreamEvent, None]:
            yield SourcesEvent(sources=chunks)

            generator = self.generator_factory(self.llm_provider)
            accumulated_tokens: list[str] = []
            first_token_time: float | None = None

            async for token in generator.generate_stream(
                query=prepared.effective_query,
                chunks=chunks,
            ):
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                accumulated_tokens.append(token)
                yield TokenEvent(content=token)

            raw_text = "".join(accumulated_tokens)
            rag_response = generator.finalize_stream_response(raw_text, chunks, start_time)
            final_response, total_latency_ms = self._finalize_miss_response(
                rag_response, prepared, start_time, stage_latencies
            )
            yield AnswerEvent(response=final_response, cache_hit=False)

            ttft_ms = (
                (first_token_time - start_time) * 1000.0 if first_token_time is not None else None
            )
            await self._finalize_miss_side_effects(
                request,
                prepared,
                final_response,
                chunks,
                stage_latencies,
                total_latency_ms,
                schedule_background=schedule_background,
                llm_ttft_ms=ttft_ms,
            )

        return QueryStream(cache_hit=False, events=_stream_standard())
