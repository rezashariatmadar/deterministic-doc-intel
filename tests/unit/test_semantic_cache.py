"""Unit tests for Redis semantic cache layer with cascade invalidation and grounding guards."""

from __future__ import annotations

import json
import math
import uuid
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest

from app.schemas.query import AgentTraceStep, Citation, RAGResponse, RetrievedChunk
from app.services.cache.semantic_cache import SemanticCacheService

if TYPE_CHECKING:
    import builtins


class MockRedis:
    """In-memory async Redis double simulating hashes, strings, and sets."""

    def __init__(self) -> None:
        self.hashes: dict[str, dict[str, Any]] = {}
        self.strings: dict[str, Any] = {}
        self.sets: dict[str, set[str]] = {}
        self.expirations: dict[str, int] = {}
        self.get_calls: list[str] = []
        self.set_calls: list[tuple[str, Any, int | None]] = []
        self.delete_calls: list[tuple[str, ...]] = []

    async def get(self, name: str) -> Any:
        self.get_calls.append(name)
        return self.strings.get(name)

    async def set(self, name: str, value: Any, ex: int | None = None) -> bool:
        self.strings[name] = value
        self.set_calls.append((name, value, ex))
        if ex is not None:
            self.expirations[name] = ex
        return True

    async def hset(self, name: str, key: str, value: Any) -> int:
        if name not in self.hashes:
            self.hashes[name] = {}
        self.hashes[name][key] = value
        return 1

    async def hgetall(self, name: str) -> dict[str, Any]:
        return dict(self.hashes.get(name, {}))

    async def hdel(self, name: str, *keys: str) -> int:
        count = 0
        if name in self.hashes:
            for k in keys:
                if k in self.hashes[name]:
                    del self.hashes[name][k]
                    count += 1
        return count

    async def sadd(self, name: str, *values: str) -> int:
        if name not in self.sets:
            self.sets[name] = set()
        count = 0
        for val in values:
            if val not in self.sets[name]:
                self.sets[name].add(val)
                count += 1
        return count

    async def smembers(self, name: str) -> builtins.set[str]:
        return set(self.sets.get(name, set()))

    async def delete(self, *names: str) -> int:
        self.delete_calls.append(names)
        count = 0
        for n in names:
            if n in self.strings:
                del self.strings[n]
                count += 1
            if n in self.hashes:
                del self.hashes[n]
                count += 1
            if n in self.sets:
                del self.sets[n]
                count += 1
        return count

    async def expire(self, name: str, time: int) -> bool:
        self.expirations[name] = time
        return True

    async def hlen(self, name: str) -> int:
        return len(self.hashes.get(name, {}))


def create_sample_rag_response(
    answer: str = "NVIDIA revenue grew to $47.5B [1].",
    is_answerable: bool = True,
    confidence_score: float = 0.95,
    doc_id: uuid.UUID | None = None,
    passage: str = "NVIDIA revenue grew to $47.5B",
) -> RAGResponse:
    target_doc_id = doc_id or uuid.uuid4()
    return RAGResponse(
        answer=answer,
        is_answerable=is_answerable,
        confidence_score=confidence_score,
        citations=[
            Citation(
                source_id=1,
                document_id=target_doc_id,
                document_title="NVIDIA 10-K",
                page_start=45,
                page_end=45,
                section_path="Item 7",
                supporting_quote=passage,
            )
        ],
        sources=[
            RetrievedChunk(
                source_id=1,
                chunk_id=uuid.uuid4(),
                document_id=target_doc_id,
                document_title="NVIDIA 10-K",
                page_start=45,
                page_end=45,
                section_path="Item 7",
                element_type="narrative_text",
                text=passage + ".",
                contextualized_text=passage + ".",
                similarity_score=0.92,
            )
        ],
        latency_ms=150.0,
    )


@pytest.mark.asyncio
async def test_cosine_similarity_hit_and_miss() -> None:
    redis = MockRedis()
    cache = SemanticCacheService(redis=redis, threshold=0.94, ttl=3600)
    scope_hash = cache.canonical_scope_hash(search_mode="hybrid")

    v1 = [1.0, 0.0, 0.0]
    response = create_sample_rag_response()

    # Empty cache lookup returns miss
    res, score = await cache.lookup(v1, scope_hash)
    assert res is None
    assert score == 0.0

    # Store entry
    stored = await cache.store(v1, scope_hash, response)
    assert stored is True

    # Exact match: similarity = 1.0 >= 0.94 -> Hit
    hit_res, hit_score = await cache.lookup(v1, scope_hash)
    assert hit_res is not None
    assert pytest.approx(hit_score, abs=1e-5) == 1.0
    assert hit_res.answer == response.answer
    assert hit_res.confidence_score == response.confidence_score

    # Near match: cos(theta) = 0.95 >= 0.94 -> Hit
    # v2 = [0.95, sqrt(1 - 0.95^2), 0.0]
    y_near = math.sqrt(1.0 - 0.95**2)
    v_near = [0.95, y_near, 0.0]
    near_res, near_score = await cache.lookup(v_near, scope_hash)
    assert near_res is not None
    assert pytest.approx(near_score, abs=1e-5) == 0.95

    # Distant match: cos(theta) = 0.90 < 0.94 -> Miss
    y_far = math.sqrt(1.0 - 0.90**2)
    v_far = [0.90, y_far, 0.0]
    far_res, far_score = await cache.lookup(v_far, scope_hash)
    assert far_res is None
    assert pytest.approx(far_score, abs=1e-5) == 0.90


@pytest.mark.asyncio
async def test_validation_guards_prevent_storage() -> None:
    redis = MockRedis()
    cache = SemanticCacheService(redis=redis, threshold=0.94)
    scope_hash = cache.canonical_scope_hash("hybrid")
    vec = [1.0, 0.0, 0.0]

    # Guard 1: Not answerable
    unanswerable = create_sample_rag_response(is_answerable=False, confidence_score=0.95)
    assert await cache.store(vec, scope_hash, unanswerable) is False

    # Guard 2: Low confidence (< 0.60)
    low_conf = create_sample_rag_response(is_answerable=True, confidence_score=0.55)
    assert await cache.store(vec, scope_hash, low_conf) is False

    # Guard 3: Contains unverified citation tag
    unverified = create_sample_rag_response(
        answer="Some unsupported statement [unverified: 1].",
        is_answerable=True,
        confidence_score=0.85,
    )
    assert await cache.store(vec, scope_hash, unverified) is False

    # Valid response stores successfully
    valid = create_sample_rag_response(is_answerable=True, confidence_score=0.85)
    assert await cache.store(vec, scope_hash, valid) is True


@pytest.mark.asyncio
async def test_document_reverse_index_tracking_and_cascade_invalidation() -> None:
    redis = MockRedis()
    cache = SemanticCacheService(redis=redis, threshold=0.94)
    scope_hash = cache.canonical_scope_hash("hybrid")
    vec = [1.0, 0.0, 0.0]

    doc_id = uuid.uuid4()
    response = create_sample_rag_response(doc_id=doc_id)

    # Store entry
    stored = await cache.store(vec, scope_hash, response)
    assert stored is True

    # Verify reverse index set was created
    doc_key = f"semcache:doc:{doc_id}"
    members = await redis.smembers(doc_key)
    assert len(members) == 1
    member = next(iter(members))
    assert member.startswith(f"{scope_hash}:")

    # Verify cache hit prior to invalidation
    hit_res, _ = await cache.lookup(vec, scope_hash)
    assert hit_res is not None

    # Invalidate document
    invalidated_count = await cache.invalidate_document(doc_id)
    assert invalidated_count == 1

    # Verify doc reverse index set is purged
    remaining_members = await redis.smembers(doc_key)
    assert len(remaining_members) == 0

    # Verify cache misses after document invalidation
    miss_res, _ = await cache.lookup(vec, scope_hash)
    assert miss_res is None


@pytest.mark.asyncio
async def test_redis_error_resilience() -> None:
    failing_redis = AsyncMock()
    failing_redis.hgetall.side_effect = ConnectionError("Redis server unreachable")
    failing_redis.hset.side_effect = ConnectionError("Redis server unreachable")
    failing_redis.smembers.side_effect = ConnectionError("Redis server unreachable")

    cache = SemanticCacheService(redis=failing_redis, threshold=0.94)
    scope_hash = cache.canonical_scope_hash("hybrid")
    vec = [1.0, 0.0, 0.0]
    response = create_sample_rag_response()

    # Lookup gracefully returns miss on connection error
    lookup_res, score = await cache.lookup(vec, scope_hash)
    assert lookup_res is None
    assert score == 0.0

    # Store gracefully returns False on connection error
    store_success = await cache.store(vec, scope_hash, response)
    assert store_success is False

    # Invalidation gracefully returns 0 on connection error
    invalidated = await cache.invalidate_document(uuid.uuid4())
    assert invalidated == 0


def test_canonical_scope_hash_determinism() -> None:
    cache = SemanticCacheService(redis=AsyncMock())

    # Filter dict order invariance
    hash1 = cache.canonical_scope_hash("hybrid", {"category": "tech", "page_min": 1})
    hash2 = cache.canonical_scope_hash("hybrid", {"page_min": 1, "category": "tech"})
    assert hash1 == hash2

    # Different search modes produce different hashes
    hash_dense = cache.canonical_scope_hash("dense", {"category": "tech", "page_min": 1})
    assert hash1 != hash_dense

    # None / empty filters are deterministic
    hash_none = cache.canonical_scope_hash("hybrid", None)
    hash_empty = cache.canonical_scope_hash("hybrid", {})
    assert hash_none == hash_empty


def test_canonical_scope_hash_top_k_and_reranker() -> None:
    cache = SemanticCacheService(redis=AsyncMock())

    # Varying top_k must produce distinct hashes
    hash_k5 = cache.canonical_scope_hash("hybrid", top_k=5)
    hash_k10 = cache.canonical_scope_hash("hybrid", top_k=10)
    assert hash_k5 != hash_k10

    # Varying enable_reranker must produce distinct hashes
    hash_rerank_off = cache.canonical_scope_hash("hybrid", top_k=5, enable_reranker=False)
    hash_rerank_on = cache.canonical_scope_hash("hybrid", top_k=5, enable_reranker=True)
    assert hash_rerank_off != hash_rerank_on


@pytest.mark.asyncio
async def test_l2_normalization_non_unit_vectors() -> None:
    redis = MockRedis()
    cache = SemanticCacheService(redis=redis, threshold=0.94)
    scope_hash = cache.canonical_scope_hash("hybrid")

    # Storing non-unit vector [5.0, 0.0, 0.0]
    stored_vec = [5.0, 0.0, 0.0]
    response = create_sample_rag_response()
    await cache.store(stored_vec, scope_hash, response)

    # Looking up with non-unit vector [10.0, 0.0, 0.0]
    # Without L2 normalization, dot product = 50.0 (wrong metric space).
    # With L2 normalization, cosine similarity = 1.0!
    lookup_vec = [10.0, 0.0, 0.0]
    hit_res, score = await cache.lookup(lookup_vec, scope_hash)
    assert hit_res is not None
    assert pytest.approx(score, abs=1e-4) == 1.0


@pytest.mark.asyncio
async def test_redis_hash_bounded_eviction_at_200() -> None:
    redis = MockRedis()
    cache = SemanticCacheService(redis=redis, threshold=0.94)
    scope_hash = cache.canonical_scope_hash("hybrid")

    # Store 205 responses into the same scope
    for i in range(205):
        resp = create_sample_rag_response(answer=f"Answer {i} [1].", passage=f"Answer {i}")
        await cache.store([1.0, float(i) * 0.001, 0.0], scope_hash, resp)

    scope_key = f"semcache:scope:{scope_hash}"
    final_len = await redis.hlen(scope_key)
    # Must be bounded at 200, oldest entries evicted along with their response payload keys
    assert final_len == 200

    remaining_ids = set(redis.hashes[scope_key].keys())
    remaining_resp_keys = {k for k in redis.strings if k.startswith("semcache:resp:")}
    assert remaining_resp_keys == {f"semcache:resp:{eid}" for eid in remaining_ids}


@pytest.mark.asyncio
async def test_split_storage_fetches_payload_only_on_hit() -> None:
    redis = MockRedis()
    cache = SemanticCacheService(redis=redis, threshold=0.94, ttl=7200)
    scope_hash = cache.canonical_scope_hash(search_mode="hybrid")
    scope_key = f"semcache:scope:{scope_hash}"

    v1 = [1.0, 0.0, 0.0]
    response = create_sample_rag_response()
    assert await cache.store(v1, scope_hash, response) is True

    # Scope hash holds only lightweight index metadata, never the full response payload
    scope_entries = await redis.hgetall(scope_key)
    assert len(scope_entries) == 1
    entry_id, raw_meta = next(iter(scope_entries.items()))
    meta = json.loads(raw_meta)
    assert set(meta.keys()) == {"entry_id", "cache_version", "vector", "timestamp", "document_ids"}
    assert meta["cache_version"] == 2
    assert meta["entry_id"] == entry_id
    assert "response" not in meta

    # Response payload stored separately with the same TTL
    resp_key = f"semcache:resp:{entry_id}"
    assert resp_key in redis.strings
    assert redis.expirations[resp_key] == 7200
    assert redis.expirations[scope_key] == 7200

    # Cache miss (below threshold) must NOT read any response payload key
    y_far = math.sqrt(1.0 - 0.85**2)
    miss_res, miss_score = await cache.lookup([0.85, y_far, 0.0], scope_hash)
    assert miss_res is None
    assert pytest.approx(miss_score, abs=1e-5) == 0.85
    assert redis.get_calls == []

    # Cache hit fetches exactly the matched entry's response payload key
    hit_res, hit_score = await cache.lookup(v1, scope_hash)
    assert hit_res is not None
    assert pytest.approx(hit_score, abs=1e-5) == 1.0
    assert hit_res.answer == response.answer
    assert redis.get_calls == [resp_key]


@pytest.mark.asyncio
async def test_missing_or_expired_payload_prunes_stale_index_entry() -> None:
    redis = MockRedis()
    cache = SemanticCacheService(redis=redis, threshold=0.94, ttl=3600)
    scope_hash = cache.canonical_scope_hash(search_mode="hybrid")
    scope_key = f"semcache:scope:{scope_hash}"

    v1 = [1.0, 0.0, 0.0]
    assert await cache.store(v1, scope_hash, create_sample_rag_response()) is True
    entry_id = next(iter(redis.hashes[scope_key].keys()))
    resp_key = f"semcache:resp:{entry_id}"

    # Simulate TTL expiration / eviction of the response payload key
    del redis.strings[resp_key]

    res, score = await cache.lookup(v1, scope_hash)
    assert res is None
    assert score == 0.0
    # Stale index entry must be pruned from the scope hash
    assert await redis.hlen(scope_key) == 0
    assert redis.get_calls == [resp_key]


@pytest.mark.asyncio
async def test_missing_payload_falls_through_to_valid_matching_entry() -> None:
    redis = MockRedis()
    cache = SemanticCacheService(redis=redis, threshold=0.94, ttl=3600)
    scope_hash = cache.canonical_scope_hash(search_mode="hybrid")
    scope_key = f"semcache:scope:{scope_hash}"

    v_exact = [1.0, 0.0, 0.0]
    y_near = math.sqrt(1.0 - 0.96**2)
    v_near = [0.96, y_near, 0.0]

    assert (
        await cache.store(
            v_exact,
            scope_hash,
            create_sample_rag_response(answer="Stale answer [1].", passage="Stale answer"),
        )
        is True
    )
    stale_id = next(iter(redis.hashes[scope_key].keys()))

    assert (
        await cache.store(
            v_near,
            scope_hash,
            create_sample_rag_response(answer="Valid answer [1].", passage="Valid answer"),
        )
        is True
    )
    valid_id = next(eid for eid in redis.hashes[scope_key] if eid != stale_id)

    # Expire only the highest-similarity entry's payload
    del redis.strings[f"semcache:resp:{stale_id}"]

    res, score = await cache.lookup(v_exact, scope_hash)
    assert res is not None
    assert res.answer == "Valid answer [1]."
    assert pytest.approx(score, abs=1e-5) == 0.96
    # Stale entry pruned, valid entry preserved
    assert stale_id not in redis.hashes[scope_key]
    assert valid_id in redis.hashes[scope_key]


@pytest.mark.asyncio
async def test_invalidate_document_deletes_index_and_response_payload() -> None:
    redis = MockRedis()
    cache = SemanticCacheService(redis=redis, threshold=0.94)
    scope_hash = cache.canonical_scope_hash("hybrid")
    scope_key = f"semcache:scope:{scope_hash}"

    doc_id = uuid.uuid4()
    other_doc_id = uuid.uuid4()
    assert (
        await cache.store([1.0, 0.0, 0.0], scope_hash, create_sample_rag_response(doc_id=doc_id))
        is True
    )
    target_id = next(iter(redis.hashes[scope_key].keys()))

    assert (
        await cache.store(
            [0.0, 1.0, 0.0], scope_hash, create_sample_rag_response(doc_id=other_doc_id)
        )
        is True
    )
    other_id = next(eid for eid in redis.hashes[scope_key] if eid != target_id)

    invalidated_count = await cache.invalidate_document(doc_id)
    assert invalidated_count == 1

    # Both index entry and response payload key removed for target doc
    assert target_id not in redis.hashes[scope_key]
    assert f"semcache:resp:{target_id}" not in redis.strings
    # Unrelated doc's index entry and payload remain intact
    assert other_id in redis.hashes[scope_key]
    assert f"semcache:resp:{other_id}" in redis.strings


@pytest.mark.asyncio
async def test_cache_strips_private_request_data_on_write_and_replay() -> None:
    redis = MockRedis()
    cache = SemanticCacheService(redis=redis)
    response = create_sample_rag_response()
    response.execution_trace = [AgentTraceStep(detail="private question")]
    response.rewritten_query = "private rewrite"
    response.sql_query_executed = "private statement"
    response.stage_latencies = {"dense_search_ms": 22.0}
    assert await cache.store([1.0], "scope", response)
    key = next(k for k in redis.strings if k.startswith("semcache:resp:"))
    assert "private" not in redis.strings[key]
    assert "dense_search_ms" not in redis.strings[key]
    # Also exercise existing payloads containing private fields.
    redis.strings[key] = response.model_dump_json()
    hit, _ = await cache.lookup([1.0], "scope")
    assert hit and hit.answer == response.answer
    assert not hit.execution_trace and hit.rewritten_query is None
    assert hit.sql_query_executed is None and hit.stage_latencies is None
    assert response.execution_trace[0].detail == "private question"
