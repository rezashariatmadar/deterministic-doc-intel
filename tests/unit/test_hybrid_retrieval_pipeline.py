"""End-to-end unit regression tests for VectorSearchService hybrid retrieval.

Exercises real VectorSearchService orchestration (dense + sparse RRF fusion,
metadata pre-filtering, CrossEncoderReranker pass-through & circuit-breaker
fallback, hierarchical parent resolution & deduplication, and token budgeting)
using an in-memory fake ChunkRepository and fake EmbeddingProvider — no live
Postgres and no network access.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4

import pytest

from app.schemas.query import QueryFilters
from app.services.providers.base import EmbeddingProvider
from app.services.retrieval.reranker import CrossEncoderReranker
from app.services.retrieval.vector_search import VectorSearchService


@dataclass
class _FakeDocument:
    id: UUID
    title: str
    filename: str
    category: str


@dataclass
class _FakeChunk:
    id: UUID
    document_id: UUID
    document: _FakeDocument
    page_start: int
    page_end: int
    section_path: str
    element_type: str
    raw_text: str
    contextualized_text: str
    token_count: int
    embedding: list[float]
    parent_chunk_id: UUID | None = None
    chunk_metadata: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class FakeEmbeddingProvider(EmbeddingProvider):
    """Deterministic in-memory embedding provider keyed by phrase lookup."""

    def __init__(self, vectors: dict[str, list[float]], default: list[float]) -> None:
        self._vectors = vectors
        self._default = default

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._vectors.get(t, self._default) for t in texts]

    async def embed_query(self, query: str) -> list[float]:
        return self._vectors.get(query, self._default)


class FakeChunkRepository:
    """In-memory stand-in for ChunkRepository enforcing metadata pre-filters."""

    def __init__(self, chunks: list[_FakeChunk], parents: dict[UUID, _FakeChunk]) -> None:
        self._chunks = chunks
        self._parents = parents
        self.last_dense_kwargs: dict[str, Any] = {}
        self.last_sparse_kwargs: dict[str, Any] = {}

    def _matches_filters(
        self,
        chunk: _FakeChunk,
        *,
        document_id: UUID | None,
        category: str | None,
        element_types: list[str] | None,
        page_min: int | None,
        page_max: int | None,
    ) -> bool:
        if document_id is not None and chunk.document_id != document_id:
            return False
        if category is not None and chunk.document.category != category:
            return False
        if element_types is not None and chunk.element_type not in element_types:
            return False
        if page_min is not None and chunk.page_end < page_min:
            return False
        return not (page_max is not None and chunk.page_start > page_max)

    async def search_similar(
        self,
        query_vector: list[float],
        top_k: int = 5,
        threshold: float = 0.0,
        document_id: UUID | None = None,
        category: str | None = None,
        element_types: list[str] | None = None,
        page_min: int | None = None,
        page_max: int | None = None,
    ) -> list[tuple[_FakeChunk, float]]:
        self.last_dense_kwargs = {
            "top_k": top_k,
            "threshold": threshold,
            "document_id": document_id,
            "category": category,
            "element_types": element_types,
            "page_min": page_min,
            "page_max": page_max,
        }
        scored: list[tuple[_FakeChunk, float]] = []
        for ch in self._chunks:
            if not self._matches_filters(
                ch,
                document_id=document_id,
                category=category,
                element_types=element_types,
                page_min=page_min,
                page_max=page_max,
            ):
                continue
            sim = _cosine(query_vector, ch.embedding)
            if sim >= threshold:
                scored.append((ch, sim))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    async def search_lexical(
        self,
        query: str,
        top_k: int = 5,
        document_id: UUID | None = None,
        category: str | None = None,
        element_types: list[str] | None = None,
        page_min: int | None = None,
        page_max: int | None = None,
    ) -> list[tuple[_FakeChunk, float]]:
        self.last_sparse_kwargs = {
            "top_k": top_k,
            "document_id": document_id,
            "category": category,
            "element_types": element_types,
            "page_min": page_min,
            "page_max": page_max,
        }
        terms = [t.lower() for t in query.split() if t.strip()]
        if not terms:
            return []
        scored: list[tuple[_FakeChunk, float]] = []
        for ch in self._chunks:
            if not self._matches_filters(
                ch,
                document_id=document_id,
                category=category,
                element_types=element_types,
                page_min=page_min,
                page_max=page_max,
            ):
                continue
            text_l = ch.raw_text.lower()
            hits = sum(text_l.count(t) for t in terms)
            if hits > 0:
                scored.append((ch, float(hits) / len(terms)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    async def get_parents_by_ids(self, parent_ids: list[UUID]) -> dict[UUID, _FakeChunk]:
        return {pid: self._parents[pid] for pid in parent_ids if pid in self._parents}


class _FakeCrossEncoderModel:
    """Returns deterministic logits keyed by substring rules."""

    def __init__(self, logits: list[float]) -> None:
        self._logits = logits
        self.calls: list[list[tuple[str, str]]] = []

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.calls.append(pairs)
        return self._logits[: len(pairs)]


class _FailingCrossEncoderModel:
    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        raise RuntimeError("model inference crashed")


def _build_fixture_corpus() -> tuple[
    FakeChunkRepository,
    _FakeDocument,
    _FakeDocument,
    _FakeChunk,
    _FakeChunk,
    _FakeChunk,
    _FakeChunk,
]:
    doc_apple = _FakeDocument(
        id=uuid4(),
        title="Apple Inc. FY2023 Form 10-K",
        filename="Apple_10-K-Q4-2023-As-Filed.pdf",
        category="financial",
    )
    doc_paper = _FakeDocument(
        id=uuid4(),
        title="Attention Is All You Need",
        filename="Attention Is All You Need.pdf",
        category="research",
    )

    parent_apple = _FakeChunk(
        id=uuid4(),
        document_id=doc_apple.id,
        document=doc_apple,
        page_start=32,
        page_end=33,
        section_path="Item 8 > Balance Sheets",
        element_type="table",
        raw_text="Parent Balance Sheet: commercial paper 5,985 and term debt 95,281.",
        contextualized_text=(
            "Apple FY23 Balance Sheet: commercial paper 5,985 and term debt 95,281."
        ),
        token_count=40,
        embedding=[1.0, 0.0, 0.0],
        chunk_metadata={"bbox": {"x0": 10, "y0": 20, "x1": 100, "y1": 200}},
    )

    # Two sibling children pointing to parent_apple -> must deduplicate when resolve_parents=True
    child_apple_1 = _FakeChunk(
        id=uuid4(),
        document_id=doc_apple.id,
        document=doc_apple,
        page_start=33,
        page_end=33,
        section_path="Item 8 > Balance Sheets > Current",
        element_type="table",
        raw_text="commercial paper 5,985 million",
        contextualized_text="commercial paper 5,985 million",
        token_count=20,
        embedding=[0.95, 0.05, 0.0],
        parent_chunk_id=parent_apple.id,
    )
    child_apple_2 = _FakeChunk(
        id=uuid4(),
        document_id=doc_apple.id,
        document=doc_apple,
        page_start=33,
        page_end=33,
        section_path="Item 8 > Balance Sheets > Non-Current",
        element_type="table",
        raw_text="commercial paper obligations and non-current term debt 95,281 million",
        contextualized_text="commercial paper obligations and non-current term debt 95,281 million",
        token_count=20,
        embedding=[0.90, 0.10, 0.0],
        parent_chunk_id=parent_apple.id,
    )

    # Stand-alone Apple prose chunk on an earlier page
    child_apple_prose = _FakeChunk(
        id=uuid4(),
        document_id=doc_apple.id,
        document=doc_apple,
        page_start=23,
        page_end=23,
        section_path="Item 7 > MD&A",
        element_type="prose",
        raw_text="net sales decreased due to foreign currencies and commercial paper costs",
        contextualized_text="net sales decreased due to foreign currencies",
        token_count=25,
        embedding=[0.70, 0.70, 0.0],
        parent_chunk_id=None,
    )

    # Research paper chunk matching lexical & semantic orthogonal vector
    child_paper = _FakeChunk(
        id=uuid4(),
        document_id=doc_paper.id,
        document=doc_paper,
        page_start=4,
        page_end=4,
        section_path="3.2.1 > Scaled Dot-Product Attention",
        element_type="equation",
        raw_text="softmax attention scaled dot product",
        contextualized_text="softmax attention scaled dot product",
        token_count=15,
        embedding=[0.0, 0.0, 1.0],
        parent_chunk_id=None,
    )

    repo = FakeChunkRepository(
        chunks=[child_apple_1, child_apple_2, child_apple_prose, child_paper],
        parents={parent_apple.id: parent_apple},
    )
    return repo, doc_apple, doc_paper, parent_apple, child_apple_1, child_apple_2, child_paper


def _make_service(
    repo: FakeChunkRepository,
    embeddings: FakeEmbeddingProvider,
    reranker: CrossEncoderReranker | None = None,
) -> VectorSearchService:
    service = VectorSearchService(
        session=None,  # type: ignore[arg-type]
        embedding_provider=embeddings,
        reranker=reranker,
    )
    service.chunk_repo = repo  # type: ignore[assignment]
    return service


@pytest.mark.asyncio
async def test_hybrid_rrf_fusion_and_parent_deduplication() -> None:
    """Hybrid search fuses dense+sparse ranks via RRF and deduplicates sibling parents."""
    repo, _doc_apple, _doc_paper, parent_apple, _c1, _c2, _c_paper = _build_fixture_corpus()
    embeddings = FakeEmbeddingProvider(
        vectors={"commercial paper": [1.0, 0.0, 0.0]},
        default=[1.0, 0.0, 0.0],
    )
    service = _make_service(repo, embeddings)

    results = await service.search(
        query="commercial paper",
        filters=QueryFilters(min_similarity=0.1),
        top_k=5,
        search_mode="hybrid",
        enable_reranker=False,
        resolve_parents=True,
    )

    assert len(results) == 2
    # First result should be the deduplicated parent chunk with both dense_rank & sparse_rank
    first = results[0]
    assert first.source_id == 1
    assert first.text == parent_apple.raw_text
    assert first.page_start == parent_apple.page_start
    assert first.page_end == parent_apple.page_end
    assert first.bbox == {"x0": 10, "y0": 20, "x1": 100, "y1": 200}
    assert first.dense_rank is not None
    assert first.sparse_rank is not None
    assert first.rrf_score is not None and first.rrf_score > 0
    # Second result is the standalone MD&A prose chunk, re-indexed sequentially
    assert results[1].source_id == 2
    assert results[1].page_start == 23


@pytest.mark.asyncio
async def test_resolve_parents_false_preserves_distinct_children() -> None:
    """Disabling parent resolution returns individual child chunks without collapsing."""
    repo, _doc_apple, _doc_paper, _parent, c1, c2, _c_paper = _build_fixture_corpus()
    embeddings = FakeEmbeddingProvider(
        vectors={"commercial paper": [1.0, 0.0, 0.0]},
        default=[1.0, 0.0, 0.0],
    )
    service = _make_service(repo, embeddings)

    results = await service.search(
        query="commercial paper",
        filters=QueryFilters(min_similarity=0.1),
        top_k=5,
        search_mode="hybrid",
        enable_reranker=False,
        resolve_parents=False,
    )

    returned_ids = {r.chunk_id for r in results}
    assert c1.id in returned_ids
    assert c2.id in returned_ids
    assert len(results) == 3


@pytest.mark.asyncio
async def test_metadata_filters_are_forwarded_and_enforced() -> None:
    """Filters restrict both dense and sparse retrieval branches in hybrid mode."""
    repo, _doc_apple, doc_paper, _parent, _c1, _c2, c_paper = _build_fixture_corpus()
    embeddings = FakeEmbeddingProvider(
        vectors={"softmax attention": [0.0, 0.0, 1.0]},
        default=[0.0, 0.0, 1.0],
    )
    service = _make_service(repo, embeddings)

    results = await service.search(
        query="softmax attention",
        filters=QueryFilters(
            document_id=doc_paper.id,
            category="research",
            element_types=["equation"],
            page_min=4,
            page_max=4,
            min_similarity=0.5,
        ),
        top_k=5,
        search_mode="hybrid",
        enable_reranker=False,
    )

    assert len(results) == 1
    assert results[0].chunk_id == c_paper.id
    assert repo.last_dense_kwargs["document_id"] == doc_paper.id
    assert repo.last_sparse_kwargs["category"] == "research"
    assert repo.last_sparse_kwargs["element_types"] == ["equation"]
    assert repo.last_dense_kwargs["page_min"] == 4
    assert repo.last_dense_kwargs["page_max"] == 4


@pytest.mark.asyncio
async def test_reranker_reorders_candidates_and_updates_scores() -> None:
    """CrossEncoderReranker scores candidates, reorders by rerank_score, and re-indexes."""
    repo, _doc_apple, _doc_paper, _parent, _c1, _c2, _c_paper = _build_fixture_corpus()
    embeddings = FakeEmbeddingProvider(
        vectors={"commercial paper": [1.0, 0.0, 0.0]},
        default=[1.0, 0.0, 0.0],
    )
    # Give the 3rd candidate (prose chunk) the highest logit so order flips
    fake_model = _FakeCrossEncoderModel(logits=[-1.0, -2.0, 3.0])
    reranker = CrossEncoderReranker(model_instance=fake_model, timeout_ms=2000)
    service = _make_service(repo, embeddings, reranker=reranker)

    results = await service.search(
        query="commercial paper",
        filters=QueryFilters(min_similarity=0.1),
        top_k=3,
        search_mode="hybrid",
        enable_reranker=True,
        resolve_parents=False,
    )

    assert len(fake_model.calls) == 1
    assert len(results) == 3
    assert results[0].element_type == "prose"
    assert results[0].source_id == 1
    assert results[0].rerank_score is not None and results[0].rerank_score > 0.9
    assert (results[0].rerank_score or 0.0) >= (results[1].rerank_score or 0.0)


@pytest.mark.asyncio
async def test_reranker_failure_falls_back_to_rrf_order() -> None:
    """When CrossEncoder raises, circuit breaker preserves RRF ordering gracefully."""
    repo, _doc_apple, _doc_paper, _parent, _c1, _c2, _c_paper = _build_fixture_corpus()
    embeddings = FakeEmbeddingProvider(
        vectors={"commercial paper": [1.0, 0.0, 0.0]},
        default=[1.0, 0.0, 0.0],
    )
    failing_reranker = CrossEncoderReranker(
        model_instance=_FailingCrossEncoderModel(),
        timeout_ms=2000,
    )
    service = _make_service(repo, embeddings, reranker=failing_reranker)

    results = await service.search(
        query="commercial paper",
        filters=QueryFilters(min_similarity=0.1),
        top_k=3,
        search_mode="hybrid",
        enable_reranker=True,
        resolve_parents=False,
    )

    assert len(results) == 3
    # Without successful reranking, rerank_score remains None and RRF order holds
    assert all(r.rerank_score is None for r in results)
    assert results[0].element_type == "table"
    assert results[0].source_id == 1


@pytest.mark.asyncio
async def test_token_budget_and_empty_query() -> None:
    """Enforces max_tokens ceiling and short-circuits empty/whitespace queries."""
    repo, _doc_apple, _doc_paper, _parent, _c1, _c2, _c_paper = _build_fixture_corpus()
    embeddings = FakeEmbeddingProvider(
        vectors={"commercial paper": [1.0, 0.0, 0.0]},
        default=[1.0, 0.0, 0.0],
    )
    service = _make_service(repo, embeddings)

    assert await service.search("   ") == []

    # First resolved parent is 40 tokens, second prose chunk is 25 tokens (total 65 > 50).
    capped = await service.search(
        query="commercial paper",
        filters=QueryFilters(min_similarity=0.1),
        top_k=5,
        max_tokens=50,
        search_mode="hybrid",
        enable_reranker=False,
        resolve_parents=True,
    )
    assert len(capped) == 1
    assert capped[0].token_count == 40
