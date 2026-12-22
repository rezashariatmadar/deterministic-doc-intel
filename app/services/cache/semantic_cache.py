"""Redis Semantic Cache Layer with In-Process Cosine Similarity and Cascade Invalidation."""

import hashlib
import json
import logging
import math
import time
import uuid
from typing import TYPE_CHECKING, Any
from uuid import UUID

from app.schemas.query import QueryFilters, RAGResponse
from app.services.retrieval.generator import is_grounding_valid

CACHE_SCHEMA_VERSION = 2

# Request traces can contain the previous user's question. Never serialize
# these fields into a shared entry, including when the caller bypasses QueryRunner.
_REQUEST_FIELDS = {"execution_trace", "rewritten_query", "stage_latencies", "sql_query_executed"}

if TYPE_CHECKING:
    from redis.asyncio import Redis

logger = logging.getLogger(__name__)


class SemanticCacheService:
    """
    Semantic cache layer storing grounded RAG answers indexed by query embeddings.

    Uses Redis hashes scoped by canonical search mode and filters as lightweight index buckets
    (entry_id, L2-normalized vector, timestamp, document_ids), evaluating in-process dot-product
    cosine similarity over up to 200 items per scope. Full serialized Grounded Answer payloads
    are stored under separate ``semcache:resp:{entry_id}`` keys and fetched only on a cache hit.
    Tracks document IDs in reverse index sets for cascade invalidation upon document deletion.
    """

    def __init__(self, redis: "Redis | Any", threshold: float = 0.94, ttl: int = 86400) -> None:
        self.redis = redis
        self.threshold = threshold
        self.ttl = ttl

    @staticmethod
    def _scope_key(scope_hash: str) -> str:
        return f"semcache:scope:{scope_hash}"

    @staticmethod
    def _response_key(entry_id: str) -> str:
        return f"semcache:resp:{entry_id}"

    @staticmethod
    def _doc_key(doc_id: str) -> str:
        return f"semcache:doc:{doc_id}"

    @staticmethod
    def _l2_normalize(vec: list[float]) -> list[float]:
        """Compute L2 unit norm of a vector for in-process cosine similarity."""
        norm = math.sqrt(math.fsum(x * x for x in vec))
        if norm <= 1e-12:
            return vec
        return [x / norm for x in vec]

    def canonical_scope_hash(
        self,
        search_mode: str,
        filters: dict[str, Any] | QueryFilters | None = None,
        top_k: int = 5,
        enable_reranker: bool | None = None,
        resolve_parents: bool | None = None,
        enable_agent: bool | None = None,
        route_override: str | None = None,
        enable_query_rewrite: bool | None = None,
        enable_hyde: bool | None = None,
        allow_external_fallback: bool | None = None,
        max_crag_retries: int | None = None,
        weight_dense: float | None = None,
        weight_sparse: float | None = None,
    ) -> str:
        """
        Produce a deterministic SHA-256 hex digest of sorted canonical filters, search mode,
        top_k, enable_reranker, and execution options (enable_agent, route_override,
        enable_query_rewrite, enable_hyde, allow_external_fallback, max_crag_retries,
        weight_dense, weight_sparse, resolve_parents).
        """
        if filters is None:
            raw_filters: dict[str, Any] = {}
        elif hasattr(filters, "model_dump"):
            raw_filters = filters.model_dump(exclude_none=True)
        elif isinstance(filters, dict):
            raw_filters = {k: v for k, v in filters.items() if v is not None}
        else:
            raw_filters = {}

        payload: dict[str, Any] = {
            "search_mode": search_mode,
            "filters": raw_filters,
            "top_k": top_k,
            "enable_reranker": enable_reranker,
        }
        if resolve_parents is not None:
            payload["resolve_parents"] = resolve_parents
        if enable_agent is not None:
            payload["enable_agent"] = enable_agent
        if route_override is not None:
            payload["route_override"] = (
                route_override.value if hasattr(route_override, "value") else str(route_override)
            )
        if enable_query_rewrite is not None:
            payload["enable_query_rewrite"] = enable_query_rewrite
        if enable_hyde is not None:
            payload["enable_hyde"] = enable_hyde
        if allow_external_fallback is not None:
            payload["allow_external_fallback"] = allow_external_fallback
        if max_crag_retries is not None:
            payload["max_crag_retries"] = max_crag_retries
        if weight_dense is not None:
            payload["weight_dense"] = weight_dense
        if weight_sparse is not None:
            payload["weight_sparse"] = weight_sparse

        serialized = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    async def lookup(
        self, query_vector: list[float], scope_hash: str
    ) -> tuple[RAGResponse | None, float]:
        """
        Look up the nearest cached answer within a scope hash using cosine similarity.

        Only lightweight index metadata is read from the scope hash during similarity scanning.
        The full Grounded Answer payload is fetched from ``semcache:resp:{entry_id}`` only when
        cosine similarity meets ``self.threshold``. If a matching index entry points to a missing
        or expired response payload key, that stale index entry is pruned and scanning continues.

        Returns (RAGResponse, similarity_score) if similarity >= threshold with a valid payload,
        or (None, max_similarity_score) on cache miss.
        Fail-open design: logs a warning and returns (None, 0.0) on Redis network errors.
        """
        try:
            scope_key = self._scope_key(scope_hash)
            entries = await self.redis.hgetall(scope_key)
            if not entries:
                return None, 0.0

            normalized_query = self._l2_normalize(query_vector)
            candidates: list[tuple[float, str, str]] = []
            best_miss_score = -float("inf")

            # Evaluate up to 200 entries per scope
            for raw_key, raw_val in list(entries.items())[:200]:
                field_key = raw_key.decode("utf-8") if isinstance(raw_key, bytes) else str(raw_key)
                if isinstance(raw_val, bytes):
                    raw_val = raw_val.decode("utf-8")
                entry = json.loads(raw_val)
                cached_vec: list[float] | None = entry.get("vector")
                if not cached_vec:
                    continue

                # In-process dot-product of L2-normalized vectors
                normalized_cached = self._l2_normalize(cached_vec)
                score = math.fsum(
                    a * b for a, b in zip(normalized_query, normalized_cached, strict=False)
                )
                entry_id = str(entry.get("entry_id") or field_key)
                if score >= self.threshold:
                    candidates.append((score, field_key, entry_id))
                elif score > best_miss_score:
                    best_miss_score = score

            if candidates:
                candidates.sort(key=lambda item: item[0], reverse=True)
                for score, field_key, entry_id in candidates:
                    raw_entry = entries.get(field_key)
                    if raw_entry is None:
                        raw_entry = entries.get(field_key.encode("utf-8"))
                    if isinstance(raw_entry, bytes):
                        raw_entry = raw_entry.decode("utf-8")
                    meta = json.loads(raw_entry) if raw_entry else {}
                    if meta.get("cache_version") != CACHE_SCHEMA_VERSION:
                        await self.redis.hdel(scope_key, field_key)
                        continue
                    raw_resp = await self.redis.get(self._response_key(entry_id))
                    if raw_resp is None:
                        await self.redis.hdel(scope_key, field_key)
                        continue
                    if isinstance(raw_resp, bytes):
                        raw_resp = raw_resp.decode("utf-8")
                    payload = json.loads(raw_resp)
                    for field in _REQUEST_FIELDS:
                        payload.pop(field, None)
                    rag_response = RAGResponse.model_validate(payload)
                    if rag_response.confidence_score < 0.60 or not is_grounding_valid(rag_response):
                        await self.redis.hdel(scope_key, field_key)
                        continue
                    return rag_response, score

            return None, (best_miss_score if best_miss_score != -float("inf") else 0.0)
        except Exception as exc:
            logger.warning("Redis error during semantic cache lookup: %s", exc)
            return None, 0.0

    async def store(
        self, query_vector: list[float], scope_hash: str, response: RAGResponse
    ) -> bool:
        """
        Store a verified RAG answer and query embedding into the semantic cache.

        Lightweight index metadata is stored in ``semcache:scope:{scope_hash}`` while the full
        serialized Grounded Answer payload is stored separately under ``semcache:resp:{entry_id}``.
        Validation guards prevent storing unanswerable answers, low confidence responses (< 0.60),
        or responses with unverified citation tags.
        Maintains reverse indices under semcache:doc:{doc_id} for cascading invalidation.
        Returns True if stored, False otherwise.
        """
        # Grounding validation guards (shared with generator/runner)
        if response.confidence_score < 0.60:
            return False
        if not is_grounding_valid(response):
            return False

        # Extract document IDs from citations and sources
        doc_ids: set[str] = set()
        for citation in response.citations:
            if citation.document_id is not None:
                doc_ids.add(str(citation.document_id))
        for source in response.sources:
            if source.document_id is not None:
                doc_ids.add(str(source.document_id))

        entry_id = str(uuid.uuid4())
        normalized_vector = self._l2_normalize(query_vector)
        index_payload = {
            "entry_id": entry_id,
            "cache_version": CACHE_SCHEMA_VERSION,
            "vector": normalized_vector,
            "timestamp": time.time(),
            "document_ids": sorted(doc_ids),
        }
        serialized_index = json.dumps(index_payload)
        serialized_response = response.model_dump_json(exclude=_REQUEST_FIELDS)

        try:
            scope_key = self._scope_key(scope_hash)

            # Bound Redis Hash size to 200 items by evicting oldest entries
            try:
                current_len = await self.redis.hlen(scope_key)
                if current_len >= 200:
                    entries = await self.redis.hgetall(scope_key)
                    parsed_entries: list[tuple[str, float]] = []
                    for k, v in entries.items():
                        k_str = k.decode("utf-8") if isinstance(k, bytes) else str(k)
                        v_str = v.decode("utf-8") if isinstance(v, bytes) else str(v)
                        try:
                            entry_data = json.loads(v_str)
                            ts = float(entry_data.get("timestamp", 0.0))
                        except Exception:
                            ts = 0.0
                        parsed_entries.append((k_str, ts))
                    parsed_entries.sort(key=lambda x: x[1])
                    excess = (current_len - 200) + 1
                    to_delete = [item[0] for item in parsed_entries[:excess]]
                    if to_delete:
                        await self.redis.hdel(scope_key, *to_delete)
                        await self.redis.delete(*(self._response_key(eid) for eid in to_delete))
            except Exception as evict_err:
                logger.debug("Failed eviction check during semantic cache store: %s", evict_err)

            await self.redis.set(self._response_key(entry_id), serialized_response, ex=self.ttl)
            await self.redis.hset(scope_key, entry_id, serialized_index)
            await self.redis.expire(scope_key, self.ttl)

            for doc_id in doc_ids:
                doc_key = self._doc_key(doc_id)
                await self.redis.sadd(doc_key, f"{scope_hash}:{entry_id}")
                await self.redis.expire(doc_key, self.ttl)

            return True
        except Exception as exc:
            logger.warning("Redis error during semantic cache store: %s", exc)
            return False

    async def invalidate_document(self, document_id: UUID | str) -> int:
        """
        Invalidate all cached scope entries referencing a given document ID.

        Reads members from semcache:doc:{doc_id}, removes each index entry from its
        respective semcache:scope:{scope_hash} and its corresponding
        semcache:resp:{entry_id} payload key, deletes the document set,
        and returns the count of invalidated entries.
        """
        doc_id_str = str(document_id)
        doc_key = self._doc_key(doc_id_str)
        try:
            members = await self.redis.smembers(doc_key)
            if not members:
                return 0

            invalidated_count = 0
            for member in members:
                if isinstance(member, bytes):
                    member = member.decode("utf-8")
                if ":" in member:
                    scope_hash, entry_id = member.split(":", 1)
                    scope_key = self._scope_key(scope_hash)
                    deleted = await self.redis.hdel(scope_key, entry_id)
                    await self.redis.delete(self._response_key(entry_id))
                    if deleted:
                        invalidated_count += 1

            await self.redis.delete(doc_key)
            return invalidated_count
        except Exception as exc:
            logger.warning("Redis error during document cache invalidation: %s", exc)
            return 0
