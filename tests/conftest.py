"""Pytest fixtures for integration tests."""

from collections.abc import AsyncGenerator
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import engine


@pytest.fixture
def sample_pdf_path() -> Path:
    """Return path to sample 10-K PDF for parsing and chunking tests."""
    return Path("data/raw_corpus/nvidia_10k_sample.pdf")


@pytest.fixture
async def db_session() -> AsyncGenerator[AsyncSession, None]:
    """Yield an isolated async database session rolled back after each test.

    Uses an outer transaction with ``join_transaction_mode='create_savepoint'``
    so calls to ``session.commit()`` inside tests or endpoints only release a
    nested savepoint and are completely rolled back when the fixture tears down.
    """
    async with engine.connect() as conn:
        transaction = await conn.begin()
        session = AsyncSession(
            bind=conn,
            expire_on_commit=False,
            autoflush=False,
            join_transaction_mode="create_savepoint",
        )
        try:
            yield session
        finally:
            await session.close()
            if transaction.is_active:
                await transaction.rollback()
