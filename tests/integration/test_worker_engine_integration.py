"""Integration tests for Celery worker engine event-loop isolation against PostgreSQL."""

import asyncio

from sqlalchemy import text

from app.workers.tasks import get_task_scoped_session


def test_task_scoped_session_executes_queries_in_separate_event_loops() -> None:
    """Verify that separate asyncio.run() loops can execute queries without cross-loop errors."""

    async def _run_query() -> int:
        async with get_task_scoped_session() as session:
            result = await session.execute(text("SELECT 1"))
            return int(result.scalar_one())

    # First event loop
    res1 = asyncio.run(_run_query())
    assert res1 == 1

    # Second event loop (new loop, simulating another worker task)
    res2 = asyncio.run(_run_query())
    assert res2 == 1
