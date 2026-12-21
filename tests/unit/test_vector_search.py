"""Unit tests for VectorSearchService hierarchical parent resolution metadata."""

import uuid
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from app.services.retrieval.vector_search import VectorSearchService


def _make_fake_chunk(
    *,
    doc_id: uuid.UUID,
    parent_id: uuid.UUID,
    page_start: int = 2,
    page_end: int = 2,
    metadata: dict[str, Any] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=uuid.uuid4(),
        parent_chunk_id=parent_id,
        document_id=doc_id,
        document=SimpleNamespace(title="NVIDIA 10-K", filename="nvidia.pdf"),
        page_start=page_start,
        page_end=page_end,
        section_path="Item 7 > Revenue",
        element_type="prose",
        raw_text="Child text on page 2.",
        contextualized_text="[Document: NVIDIA 10-K] Child text on page 2.",
        token_count=40,
        chunk_metadata=metadata if metadata is not None else {},
    )


@pytest.mark.asyncio
async def test_parent_resolution_updates_bbox_and_metadata() -> None:
    doc_id = uuid.uuid4()
    parent_id = uuid.uuid4()
    child_meta = {"bbox": {"x0": 10.0, "y0": 20.0, "x1": 100.0, "y1": 80.0}, "block_index": 5}
    parent_bbox = {"x0": 5.0, "y0": 10.0, "x1": 500.0, "y1": 700.0}
    parent_meta = {
        "bbox": parent_bbox,
        "bboxes": [
            {"page": 1, "bbox": {"x0": 5.0, "y0": 10.0, "x1": 500.0, "y1": 300.0}},
            {"page": 2, "bbox": {"x0": 5.0, "y0": 20.0, "x1": 500.0, "y1": 700.0}},
        ],
        "block_indices": [1, 5],
    }

    child = _make_fake_chunk(doc_id=doc_id, parent_id=parent_id, metadata=child_meta)
    parent = SimpleNamespace(
        id=parent_id,
        raw_text="Full parent text spanning pages 1 and 2.",
        contextualized_text="[Document: NVIDIA 10-K] Full parent text spanning pages 1 and 2.",
        page_start=1,
        page_end=2,
        section_path="Item 7",
        token_count=120,
        chunk_metadata=parent_meta,
    )

    embedding_provider = AsyncMock()
    embedding_provider.embed_query.return_value = [0.1, 0.2, 0.3]

    service = VectorSearchService(
        session=AsyncMock(),
        embedding_provider=embedding_provider,
        reranker=None,
    )
    service.chunk_repo = AsyncMock()
    service.chunk_repo.search_similar.return_value = [(child, 0.92)]
    service.chunk_repo.get_parents_by_ids.return_value = {parent_id: parent}

    results = await service.search(
        query="revenue",
        top_k=5,
        search_mode="dense",
        enable_reranker=False,
        resolve_parents=True,
    )

    assert len(results) == 1
    resolved = results[0]
    assert resolved.page_start == 1
    assert resolved.page_end == 2
    assert resolved.section_path == "Item 7"
    assert resolved.text == parent.raw_text
    assert resolved.bbox == parent_bbox
    assert resolved.metadata == parent_meta


@pytest.mark.asyncio
async def test_parent_resolution_clears_stale_child_bbox_when_parent_has_none() -> None:
    doc_id = uuid.uuid4()
    parent_id = uuid.uuid4()
    child_meta = {"bbox": {"x0": 10.0, "y0": 20.0, "x1": 100.0, "y1": 80.0}}

    child = _make_fake_chunk(doc_id=doc_id, parent_id=parent_id, metadata=child_meta)
    parent = SimpleNamespace(
        id=parent_id,
        raw_text="Parent without bbox.",
        contextualized_text="[Document: NVIDIA 10-K] Parent without bbox.",
        page_start=1,
        page_end=2,
        section_path="Item 7",
        token_count=80,
        chunk_metadata={},
    )

    embedding_provider = AsyncMock()
    embedding_provider.embed_query.return_value = [0.1, 0.2, 0.3]

    service = VectorSearchService(
        session=AsyncMock(),
        embedding_provider=embedding_provider,
        reranker=None,
    )
    service.chunk_repo = AsyncMock()
    service.chunk_repo.search_similar.return_value = [(child, 0.88)]
    service.chunk_repo.get_parents_by_ids.return_value = {parent_id: parent}

    results = await service.search(
        query="revenue",
        top_k=5,
        search_mode="dense",
        enable_reranker=False,
        resolve_parents=True,
    )

    assert len(results) == 1
    assert results[0].bbox is None
    assert results[0].metadata == {}
