"""Unit tests for Redis client event-loop isolation in app.api.dependencies."""

import asyncio
from collections.abc import Generator
from unittest.mock import MagicMock

import pytest

from app.api import dependencies


@pytest.fixture(autouse=True)
def reset_redis_singleton() -> Generator[None, None, None]:
    dependencies._redis_client = None
    dependencies._redis_loop = None
    yield
    dependencies._redis_client = None
    dependencies._redis_loop = None


def test_get_redis_client_reuses_within_same_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[MagicMock] = []

    def fake_from_url(*args: object, **kwargs: object) -> MagicMock:
        client = MagicMock(name=f"redis-client-{len(created)}")
        created.append(client)
        return client

    monkeypatch.setattr("redis.asyncio.from_url", fake_from_url)

    async def exercise() -> tuple[object, object, asyncio.AbstractEventLoop | None]:
        c1 = dependencies.get_redis_client()
        c2 = dependencies.get_redis_client()
        return c1, c2, dependencies._redis_loop

    c1, c2, recorded_loop = asyncio.run(exercise())
    assert c1 is c2
    assert len(created) == 1
    assert recorded_loop is not None
    assert recorded_loop.is_closed()


def test_get_redis_client_recreates_across_consecutive_event_loops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[MagicMock] = []

    def fake_from_url(*args: object, **kwargs: object) -> MagicMock:
        client = MagicMock(name=f"redis-client-{len(created)}")
        created.append(client)
        return client

    monkeypatch.setattr("redis.asyncio.from_url", fake_from_url)

    async def fetch_client() -> tuple[object, asyncio.AbstractEventLoop]:
        return dependencies.get_redis_client(), asyncio.get_running_loop()

    client1, loop1 = asyncio.run(fetch_client())
    assert loop1.is_closed()

    client2, loop2 = asyncio.run(fetch_client())
    assert loop2.is_closed()
    assert loop1 is not loop2
    assert client1 is not client2
    assert len(created) == 2
    assert dependencies._redis_loop is loop2
