"""Unit tests for ChunkRepository bulk inserts and page-range overlap predicates."""

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.dialects import postgresql

from app.db.repositories.chunk_repo import ChunkRepository
from app.schemas.document import ParentChunkCreate


def _make_mock_session() -> AsyncMock:
    session = AsyncMock()
    session.add_all = MagicMock()
    result = MagicMock()
    result.all.return_value = []
    session.execute.return_value = result
    return session


@pytest.mark.asyncio
async def test_bulk_create_parents_does_not_call_session_refresh() -> None:
    session = _make_mock_session()
    repo = ChunkRepository(session)
    doc_id = uuid.uuid4()

    parents_in = [
        ParentChunkCreate(
            document_id=doc_id,
            parent_index=i,
            raw_text=f"Parent chunk text {i}",
            contextualized_text=f"[Doc] Parent chunk text {i}",
            token_count=100,
            page_start=i + 1,
            page_end=i + 1,
            section_path="Item 7",
            metadata={"block_index": i},
        )
        for i in range(3)
    ]

    records = await repo.bulk_create_parents(parents_in)

    assert len(records) == 3
    session.add_all.assert_called_once_with(records)
    session.commit.assert_awaited_once()
    session.refresh.assert_not_called()


@pytest.mark.asyncio
async def test_search_similar_uses_page_overlap_predicates() -> None:
    session = _make_mock_session()
    repo = ChunkRepository(session)

    await repo.search_similar(
        query_vector=[0.1, 0.2, 0.3],
        top_k=5,
        threshold=0.3,
        page_min=5,
        page_max=5,
    )

    session.execute.assert_awaited_once()
    stmt = session.execute.call_args.args[0]
    compiled = str(stmt.compile(dialect=postgresql.dialect()))  # type: ignore[no-untyped-call]

    assert "document_chunks.page_end >=" in compiled
    assert "document_chunks.page_start <=" in compiled


@pytest.mark.asyncio
async def test_search_lexical_uses_page_overlap_predicates() -> None:
    session = _make_mock_session()
    repo = ChunkRepository(session)

    await repo.search_lexical(
        query="revenue growth",
        top_k=10,
        page_min=5,
        page_max=5,
    )

    session.execute.assert_awaited_once()
    stmt = session.execute.call_args.args[0]
    compiled = str(stmt.compile(dialect=postgresql.dialect()))  # type: ignore[no-untyped-call]

    assert "document_chunks.page_end >=" in compiled
    assert "document_chunks.page_start <=" in compiled
