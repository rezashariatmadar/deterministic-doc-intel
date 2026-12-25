"""Adapters bridging synthetic evaluation fixtures to real repo evaluators and services."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4, uuid5

from app.schemas.query import RetrievedChunk
from app.services.cache.semantic_cache import SemanticCacheService
from app.services.retrieval.generator import GroundedGenerator
from app.services.retrieval.reranker import CrossEncoderReranker
from evals import metrics as evals_metrics
from evals.schemas import GoldenDataset, GoldenQuery
from tests.unit.test_semantic_cache import MockRedis

if TYPE_CHECKING:
    from tests.evaluation.fixtures.cases import (
        AggregateCaseSpec,
        GroundingCaseSpec,
        HitSpec,
        RerankerCaseSpec,
        RetrievalCaseSpec,
    )

_DOCUMENT_NAMESPACE = UUID("6f3e8c41-9d2a-4b18-a517-3c8e1d9b4f20")
_MISSING_BACKEND_MODEL_PATH = "/nonexistent/rag-eval-missing-reranker-model"

__all__ = [
    "GroundingObservation",
    "RerankerObservation",
    "RetrievalCapabilityStatus",
    "build_golden_query",
    "build_retrieved_chunks",
    "check_retrieval_capabilities",
    "run_aggregate_ablation",
    "run_complete_evidence_at_k",
    "run_grounding_case",
    "run_recall_at_k",
    "run_reranker_case",
    "run_reranker_report",
]


@dataclass(frozen=True)
class RetrievalCapabilityStatus:
    """Runtime availability of explicit required-evidence APIs expected from #29."""

    has_required_evidence_field: bool
    has_complete_evidence_fn: bool


@dataclass(frozen=True)
class GroundingObservation:
    """Observed outcome from real GroundedGenerator finalization and SemanticCacheService."""

    is_answerable: bool
    confidence_score: float
    stored_in_cache: bool
    cache_replayed: bool
    answer: str
    unsupported_claims_count: int | None


@dataclass(frozen=True)
class RerankerObservation:
    """Observed outcome from running the real CrossEncoderReranker."""

    is_active_before_call: bool
    is_active: bool
    degraded_reason: str | None
    returned_doc_titles: tuple[str, ...]
    scores_attached: bool
    fell_back_to_input_order: bool


class _FixtureSearchService:
    """Returns pre-authored RetrievedChunk fixtures by query string without scoring."""

    def __init__(self, hits_by_query: dict[str, tuple[HitSpec, ...]]) -> None:
        self._hits_by_query = hits_by_query

    async def search(
        self,
        query: str,
        top_k: int = 10,
        **_kwargs: Any,
    ) -> list[RetrievedChunk]:
        hits = self._hits_by_query.get(query, ())
        return build_retrieved_chunks(hits)[:top_k]


class _FakeCrossEncoder:
    """Minimal CrossEncoder backend double injected into real CrossEncoderReranker."""

    def __init__(
        self,
        *,
        logits: tuple[float, ...] = (),
        error: Exception | None = None,
        delay_s: float = 0.0,
    ) -> None:
        self._logits = logits
        self._error = error
        self._delay_s = delay_s

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        if self._delay_s > 0.0:
            time.sleep(self._delay_s)
        if self._error is not None:
            raise self._error
        return [float(score) for score in self._logits[: len(pairs)]]


def check_retrieval_capabilities() -> RetrievalCapabilityStatus:
    """Check whether #29 explicit evidence schema and metric symbols exist at runtime."""
    return RetrievalCapabilityStatus(
        has_required_evidence_field="required_evidence" in GoldenQuery.model_fields,
        has_complete_evidence_fn=callable(
            getattr(evals_metrics, "calculate_complete_evidence_at_k", None)
        ),
    )


def build_golden_query(
    spec: RetrievalCaseSpec,
    *,
    require_explicit_evidence: bool = True,
) -> GoldenQuery:
    """Build a real GoldenQuery from a RetrievalCaseSpec."""
    has_field = "required_evidence" in GoldenQuery.model_fields
    if require_explicit_evidence and not has_field:
        raise AssertionError(
            "evaluator_capability_missing: "
            "GoldenQuery.required_evidence is not defined (expected from #29)"
        )

    kwargs: dict[str, Any] = {
        "id": spec.case_id,
        "category": spec.category,
        "query": spec.query_text,
        "expected_documents": list(spec.expected_documents),
        "expected_pages": list(spec.expected_pages),
        "required_substrings": list(spec.required_substrings),
        "ground_truth_answer": spec.ground_truth_answer,
        "is_answerable": spec.is_answerable,
    }
    if has_field:
        kwargs["required_evidence"] = [
            target.to_required_evidence_dict() for target in spec.required_evidence
        ]
    return GoldenQuery(**kwargs)


def build_retrieved_chunks(hits: tuple[HitSpec, ...]) -> list[RetrievedChunk]:
    """Convert HitSpec fixtures into real RetrievedChunk models with 1-based source IDs."""
    chunks: list[RetrievedChunk] = []
    for source_id, hit in enumerate(hits, start=1):
        doc_key = hit.filename or hit.document_title
        chunks.append(
            RetrievedChunk(
                source_id=source_id,
                chunk_id=uuid4(),
                document_id=uuid5(_DOCUMENT_NAMESPACE, doc_key),
                document_title=hit.document_title,
                filename=hit.filename,
                page_start=hit.page_start,
                page_end=hit.page_end,
                section_path=hit.section_path,
                element_type=hit.element_type,
                text=hit.text,
                contextualized_text=hit.text,
                similarity_score=hit.similarity_score,
                metadata=dict(hit.metadata),
            )
        )
    return chunks


def run_recall_at_k(
    spec: RetrievalCaseSpec,
    k: int,
    *,
    require_explicit_evidence: bool = True,
) -> float:
    """Execute real evals.metrics.calculate_recall_at_k against a fixture case."""
    query = build_golden_query(spec, require_explicit_evidence=require_explicit_evidence)
    chunks = build_retrieved_chunks(spec.hits)
    return float(evals_metrics.calculate_recall_at_k(chunks, query, k))


def run_complete_evidence_at_k(spec: RetrievalCaseSpec, k: int) -> float:
    """Execute real evals.metrics.calculate_complete_evidence_at_k against a fixture case."""
    fn = getattr(evals_metrics, "calculate_complete_evidence_at_k", None)
    if not callable(fn):
        raise AssertionError(
            "evaluator_capability_missing: "
            "evals.metrics.calculate_complete_evidence_at_k is not defined (expected from #29)"
        )
    query = build_golden_query(spec, require_explicit_evidence=True)
    chunks = build_retrieved_chunks(spec.hits)
    return float(fn(chunks, query, k))


def run_aggregate_ablation(agg_spec: AggregateCaseSpec) -> dict[str, float]:
    """Execute real RetrievalEvaluator.run_ablation over a fixture batch."""
    queries = [
        build_golden_query(query_spec, require_explicit_evidence=False)
        for query_spec in agg_spec.queries
    ]
    hits_by_query = {query_spec.query_text: query_spec.hits for query_spec in agg_spec.queries}
    dataset = GoldenDataset(version=agg_spec.case_id, queries=queries)
    evaluator = evals_metrics.RetrievalEvaluator(
        search_service=_FixtureSearchService(hits_by_query)
    )
    return asyncio.run(evaluator.run_ablation(dataset, config_name="hybrid_flat", top_k=10))


def run_grounding_case(spec: GroundingCaseSpec) -> GroundingObservation:
    """Run real GroundedGenerator finalization and SemanticCacheService store/lookup."""
    source = RetrievedChunk(
        source_id=1,
        chunk_id=uuid4(),
        document_id=uuid5(_DOCUMENT_NAMESPACE, spec.document_title),
        document_title=spec.document_title,
        page_start=spec.page,
        page_end=spec.page,
        section_path="Clause",
        element_type="prose",
        text=spec.source_text,
        contextualized_text=spec.source_text,
        similarity_score=0.92,
    )
    result = GroundedGenerator().finalize_stream_response(
        spec.draft_answer,
        [source],
        time.perf_counter(),
    )

    async def _exercise_cache() -> tuple[bool, bool]:
        cache = SemanticCacheService(MockRedis())
        scope = cache.canonical_scope_hash(search_mode="hybrid")
        stored = await cache.store([1.0, 0.0], scope, result)
        hit, _ = await cache.lookup([1.0, 0.0], scope)
        replayed = hit is not None and hit.answer == result.answer
        return stored, replayed

    stored_in_cache, cache_replayed = asyncio.run(_exercise_cache())
    unsupported_claims = getattr(result, "unsupported_claims", None)
    unsupported_claims_count = (
        len(unsupported_claims) if isinstance(unsupported_claims, list | tuple | set) else None
    )

    return GroundingObservation(
        is_answerable=result.is_answerable,
        confidence_score=result.confidence_score,
        stored_in_cache=stored_in_cache,
        cache_replayed=cache_replayed,
        answer=result.answer,
        unsupported_claims_count=unsupported_claims_count,
    )


def _case_reranker(spec: RerankerCaseSpec) -> CrossEncoderReranker:
    if spec.mode == "healthy":
        reranker = CrossEncoderReranker(
            model_instance=_FakeCrossEncoder(logits=spec.mock_logits),
            timeout_ms=spec.timeout_ms,
        )
    elif spec.mode == "raise":
        reranker = CrossEncoderReranker(
            model_instance=_FakeCrossEncoder(error=RuntimeError("synthetic reranker failure")),
            timeout_ms=spec.timeout_ms,
        )
    elif spec.mode == "timeout":
        logits = spec.mock_logits or (0.0,) * len(spec.hits)
        reranker = CrossEncoderReranker(
            model_instance=_FakeCrossEncoder(delay_s=0.25, logits=logits),
            timeout_ms=spec.timeout_ms,
        )
    elif spec.mode == "missing_backend":
        reranker = CrossEncoderReranker(
            model_name=_MISSING_BACKEND_MODEL_PATH,
            model_instance=None,
            timeout_ms=spec.timeout_ms,
        )
    else:
        raise ValueError(f"Unsupported reranker mode: {spec.mode!r}")

    return reranker


def run_reranker_case(spec: RerankerCaseSpec) -> RerankerObservation:
    """Run real CrossEncoderReranker under healthy, error, timeout, or missing-backend modes."""
    chunks = build_retrieved_chunks(spec.hits)
    input_doc_titles = tuple(chunk.document_title for chunk in chunks)

    reranker = _case_reranker(spec)
    is_active_before_call = reranker.is_active
    output_chunks = asyncio.run(
        reranker.rerank(
            spec.query_text,
            chunks,
            top_n=len(chunks),
            threshold=0.0,
        )
    )
    returned_doc_titles = tuple(chunk.document_title for chunk in output_chunks)
    scores_attached = bool(output_chunks) and all(
        chunk.rerank_score is not None for chunk in output_chunks
    )

    return RerankerObservation(
        is_active_before_call=is_active_before_call,
        is_active=reranker.is_active,
        degraded_reason=reranker.degraded_reason,
        returned_doc_titles=returned_doc_titles,
        scores_attached=scores_attached,
        fell_back_to_input_order=returned_doc_titles == input_doc_titles,
    )


def run_reranker_report(spec: RerankerCaseSpec) -> str:
    """Observe actual rerank output and render the evaluator's Markdown report."""
    from evals import run_retrieval_eval as cli

    model = _case_reranker(spec)

    class FixtureSearch:
        async def search(self, *, enable_reranker: bool) -> list[RetrievedChunk]:
            assert enable_reranker
            return await model.rerank(
                spec.query_text,
                build_retrieved_chunks(spec.hits),
                top_n=len(spec.hits),
                threshold=0.0,
            )

    if not hasattr(cli, "_RerankerObservingSearchProxy"):
        raise AssertionError("evaluator_capability_missing: rerank observation unavailable")
    observed = cli._RerankerObservingSearchProxy(FixtureSearch(), model)
    asyncio.run(observed.search(enable_reranker=True))
    active, provenance = cli.reranker_report(
        model, observed, rerank_requested=True, rerank_config_selected=True
    )
    return cli.format_markdown_report(
        results={"full_pipeline": {}},
        dataset_path="fixture",
        total_queries=1,
        answerable_count=1,
        reranker_active=active,
        provenance=provenance,
    )
