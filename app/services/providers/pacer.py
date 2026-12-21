"""Lightweight async request pacer for optional RPM throttling."""

import asyncio
import time
from collections.abc import AsyncGenerator

from app.services.providers.base import EmbeddingProvider, LLMProvider


class AsyncRatePacer:
    """Enforces a minimum interval between requests based on RPM.

    When ``rpm <= 0`` (the default), pacing is disabled and ``acquire()`` is a no-op.
    """

    def __init__(self, rpm: float = 0.0) -> None:
        self.rpm = max(0.0, float(rpm))
        self.min_interval_seconds = 60.0 / self.rpm if self.rpm > 0.0 else 0.0
        self._next_allowed: float = 0.0
        self._lock: asyncio.Lock | None = None

    def _get_lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def acquire(self) -> None:
        """Wait until the next request slot is available if pacing is enabled."""
        if self.min_interval_seconds <= 0.0:
            return
        async with self._get_lock():
            now = time.monotonic()
            wait = self._next_allowed - now
            if wait > 0.0:
                await asyncio.sleep(wait)
                now += wait
            self._next_allowed = max(now, self._next_allowed) + self.min_interval_seconds


class PacedEmbeddingProvider(EmbeddingProvider):
    """Wraps an EmbeddingProvider with optional async RPM pacing."""

    def __init__(self, inner: EmbeddingProvider, pacer: AsyncRatePacer) -> None:
        super().__init__(model_name=inner.model_name, dimension=inner.dimension)
        self.inner = inner
        self.pacer = pacer

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        await self.pacer.acquire()
        return await self.inner.embed_texts(texts)

    async def embed_query(self, query: str) -> list[float]:
        await self.pacer.acquire()
        return await self.inner.embed_query(query)


class PacedLLMProvider(LLMProvider):
    """Wraps an LLMProvider with optional async RPM pacing."""

    def __init__(self, inner: LLMProvider, pacer: AsyncRatePacer) -> None:
        super().__init__(model_name=inner.model_name)
        self.inner = inner
        self.pacer = pacer

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        await self.pacer.acquire()
        return await self.inner.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
        )

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> AsyncGenerator[str, None]:
        await self.pacer.acquire()
        async for chunk in self.inner.generate_stream(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
        ):
            yield chunk
