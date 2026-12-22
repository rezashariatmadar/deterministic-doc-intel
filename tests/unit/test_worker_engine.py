"""Offline unit tests for Celery worker engine configuration and task registration."""

import asyncio

from sqlalchemy.ext.asyncio import AsyncEngine
from sqlalchemy.pool import NullPool

from app.workers.tasks import get_task_scoped_session, ingest_document_task


def test_task_scoped_session_uses_nullpool():
    """Verify that get_task_scoped_session instantiates an AsyncEngine with NullPool."""

    async def _check_pool() -> bool:
        async with get_task_scoped_session() as session:
            assert isinstance(session.bind, AsyncEngine)
            return isinstance(session.bind.pool, NullPool)

    is_null_pool = asyncio.run(_check_pool())
    assert is_null_pool is True


def test_ingest_document_task_registered():
    """Verify Celery task decorator and signature."""
    assert ingest_document_task.name == "app.workers.tasks.ingest_document_task"
