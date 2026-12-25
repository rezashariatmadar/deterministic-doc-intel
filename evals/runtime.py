"""Shared execution checks and provider instrumentation for both evaluation CLIs."""

import hashlib
import json
import os
import re
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.services.providers.base import EmbeddingProvider, LLMProvider


class QualityGateError(RuntimeError):
    """Raised after writing an ineligible report when enforcement was requested."""


def disable_model_downloads() -> None:
    """Set offline mode in the CLI process before lazy imports of model libraries."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def evaluation_database(mode: str, settings: Settings) -> str:
    """Require a separate local evaluation database before constructing any clients."""
    from tests.isolation import _parse_effective_postgres_target, load_settings_targets

    if mode not in ("isolated_integration", "measured_local"):
        raise RuntimeError("Refusing database access in this mode")
    if settings.EMBEDDING_PROVIDER != "local" or settings.LLM_PROVIDER not in ("local", "none"):
        raise RuntimeError("Refusing external provider configuration for local evaluation")
    if settings.EMBEDDING_FALLBACK_PROVIDERS or settings.LLM_FALLBACK_PROVIDERS:
        raise RuntimeError("Refusing provider fallback chains for local evaluation")
    for endpoint in (settings.LOCAL_LLM_BASE_URL, settings.LOCAL_EMBEDDING_BASE_URL):
        if endpoint is None:
            continue
        url = urlsplit(endpoint)
        if (
            url.scheme not in {"http", "https"}
            or url.username is not None
            or url.hostname
            not in {"localhost", "127.0.0.1", "::1", "ollama", "host.docker.internal"}
            or url.query
            or url.fragment
            or "\\" in endpoint
        ):
            raise RuntimeError("Refusing a non-local model endpoint")
    key = "TEST_DATABASE_URL" if mode == "isolated_integration" else "EVAL_DATABASE_URL"
    db = os.getenv(key) or os.getenv("TEST_DATABASE_URL")
    if not db:
        raise RuntimeError(f"Refusing default database. Set {key} to an isolated pgvector database")
    target = _parse_effective_postgres_target(db, strict=True, label=key)
    if target[0] not in {"loopback", "postgres", "db", "host.docker.internal"}:
        raise RuntimeError("Refusing a non-local evaluation database")
    for configured in (
        settings.DATABASE_URL,
        load_settings_targets()["DATABASE_URL"],
        load_settings_targets(env_file=None)["DATABASE_URL"],
    ):
        if target == _parse_effective_postgres_target(
            configured, strict=False, label="DATABASE_URL"
        ):
            raise RuntimeError("Refusing the configured or default application database")
    return db


@asynccontextmanager
async def evaluation_session(url: str) -> AsyncIterator[AsyncSession]:
    """Keep evaluation reads independent of app.db.session and dispose even on failure."""
    from sqlalchemy.engine import make_url
    from sqlalchemy.ext.asyncio import create_async_engine

    engine = create_async_engine(
        make_url(url).set(drivername="postgresql+asyncpg"),
        connect_args={"server_settings": {"default_transaction_read_only": "on"}},
    )
    try:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            yield session
    finally:
        await engine.dispose()


class IntegrationEmbedding(EmbeddingProvider):
    """Fixed test vector for checking database wiring without model calls."""

    def __init__(self, dimension: int) -> None:
        super().__init__("integration-unit-vector", dimension)

    async def embed_query(self, query: str) -> list[float]:
        return [1.0] + [0.0] * (self.dimension - 1)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed_query(t) for t in texts]


class IntegrationLLM(LLMProvider):
    """A repeatable abstention independent of the expected answers."""

    def __init__(self) -> None:
        super().__init__("integration-abstention")

    async def generate(
        self, prompt: str, system_prompt: str | None = None, temperature: float = 0.0
    ) -> str:
        return "I cannot answer based on the provided documents."

    async def generate_stream(
        self, prompt: str, system_prompt: str | None = None, temperature: float = 0.0
    ) -> AsyncGenerator[str, None]:
        yield await self.generate(prompt)


def embedding_for(mode: str, settings: Settings) -> EmbeddingProvider:
    if mode == "isolated_integration":
        return IntegrationEmbedding(settings.EMBEDDING_DIMENSION)
    from app.services.providers.factory import get_embedding_provider

    return get_embedding_provider()


def llm_for(mode: str) -> LLMProvider:
    if mode == "isolated_integration":
        return IntegrationLLM()
    from app.services.providers.factory import get_llm_provider

    return get_llm_provider()


class _ProviderCallTracker:
    """Records which provider/model actually served calls and whether failover occurred."""

    def __init__(self, primary_label: str) -> None:
        self.primary_label = primary_label
        self.call_count = 0
        self.error_count = 0
        self.served_providers: list[str] = []
        self.served_models: list[str] = []
        self.fallback_used = False
        self.fallback_reasons: list[str] = []
        self._last_error: str | None = None

    def record_error(self, provider_type: str, model_name: str, exc: Exception) -> None:
        self.error_count += 1
        self._last_error = f"{provider_type} ({model_name}) failed: {exc}"

    def record_success(self, provider_type: str, model_name: str, index: int) -> None:
        self.call_count += 1
        if provider_type not in self.served_providers:
            self.served_providers.append(provider_type)
        if model_name not in self.served_models:
            self.served_models.append(model_name)
        if index > 0:
            self.fallback_used = True
            reason = (
                f"Provider failover from {self.primary_label} to {provider_type} ({model_name})"
            )
            if self._last_error:
                reason = f"{reason} after {self._last_error}"
            if reason not in self.fallback_reasons:
                self.fallback_reasons.append(reason)
        self._last_error = None

    @property
    def effective_provider(self) -> str:
        if not self.served_providers:
            return "unknown"
        return ",".join(self.served_providers)

    @property
    def effective_model(self) -> str:
        if not self.served_models:
            return "unknown"
        return ",".join(self.served_models)


def _identify_provider(provider: Any) -> tuple[str, str]:
    """Infer normalized (provider_type, model_name) from a provider instance."""
    from app.services.providers.cloud_provider import (
        GeminiEmbeddingProvider,
        GeminiLLMProvider,
        OpenAIEmbeddingProvider,
        OpenAILLMProvider,
    )
    from app.services.providers.local_provider import (
        LocalHttpEmbeddingProvider,
        LocalHttpLLMProvider,
    )

    if isinstance(provider, (IntegrationEmbedding, IntegrationLLM)):
        provider_type = "integration_stub"
    elif isinstance(provider, (LocalHttpEmbeddingProvider, LocalHttpLLMProvider)):
        provider_type = "local"
    elif isinstance(provider, (OpenAIEmbeddingProvider, OpenAILLMProvider)):
        provider_type = "openai"
    elif isinstance(provider, (GeminiEmbeddingProvider, GeminiLLMProvider)):
        provider_type = "gemini"
    else:
        provider_type = "unknown"

    raw_model = getattr(provider, "model_name", None)
    model_name = raw_model if isinstance(raw_model, str) and raw_model.strip() else "unknown"
    return provider_type, model_name


class _TrackingEmbeddingProvider(EmbeddingProvider):
    """CLI-local wrapper that records the embedding provider/model serving each call."""

    def __init__(
        self,
        inner: EmbeddingProvider,
        index: int,
        tracker: _ProviderCallTracker,
    ) -> None:
        provider_type, model_name = _identify_provider(inner)
        raw_dim = getattr(inner, "dimension", 0)
        dimension = raw_dim if isinstance(raw_dim, int) else 0
        super().__init__(model_name=model_name, dimension=dimension)
        self._inner = inner
        self._index = index
        self._tracker = tracker
        self._provider_type = provider_type

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            result = await self._inner.embed_texts(texts)
        except Exception as exc:
            self._tracker.record_error(self._provider_type, self.model_name, exc)
            raise
        self._tracker.record_success(self._provider_type, self.model_name, self._index)
        return result

    async def embed_query(self, query: str) -> list[float]:
        try:
            result = await self._inner.embed_query(query)
        except Exception as exc:
            self._tracker.record_error(self._provider_type, self.model_name, exc)
            raise
        self._tracker.record_success(self._provider_type, self.model_name, self._index)
        return result


def _valid_rewrite(raw: str) -> bool:
    """Check the response fields consumed by QueryTransformer before raw-query fallback."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return False
    try:
        data = json.loads(match.group())
    except ValueError:
        return False
    return (
        isinstance(data, dict)
        and all(
            isinstance(data.get(k), str) and data[k].strip()
            for k in ("semantic_query", "lexical_query")
        )
        and isinstance(data.get("sub_queries"), list)
        and any(isinstance(q, str) and q.strip() for q in data["sub_queries"])
    )


class _TrackingLLMProvider(LLMProvider):
    """CLI-local wrapper that records the LLM provider/model serving each call."""

    def __init__(
        self,
        inner: LLMProvider,
        index: int,
        tracker: _ProviderCallTracker,
    ) -> None:
        provider_type, model_name = _identify_provider(inner)
        super().__init__(model_name=model_name)
        self._inner = inner
        self._index = index
        self._tracker = tracker
        self._provider_type = provider_type

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        try:
            result = await self._inner.generate(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
            )
        except Exception as exc:
            self._tracker.record_error(self._provider_type, self.model_name, exc)
            raise
        if (
            system_prompt
            and "query rewrite assistant" in system_prompt
            and not _valid_rewrite(result)
        ):
            self._tracker.fallback_used = True
            reason = "Invalid or incomplete query rewrite, raw-query fallback"
            if reason not in self._tracker.fallback_reasons:
                self._tracker.fallback_reasons.append(reason)
        self._tracker.record_success(self._provider_type, self.model_name, self._index)
        return result

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> AsyncGenerator[str, None]:
        recorded = False
        try:
            async for chunk in self._inner.generate_stream(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
            ):
                if not recorded:
                    self._tracker.record_success(self._provider_type, self.model_name, self._index)
                    recorded = True
                yield chunk
            if not recorded:
                self._tracker.record_success(self._provider_type, self.model_name, self._index)
        except Exception as exc:
            if not recorded:
                self._tracker.record_error(self._provider_type, self.model_name, exc)
            raise


def wrap_embedding_provider(provider: Any) -> tuple[EmbeddingProvider, _ProviderCallTracker]:
    """Unwrap pacing/fallback embedding wrappers and instrument leaf providers."""
    from app.services.providers.fallback import FallbackEmbeddingProvider
    from app.services.providers.pacer import PacedEmbeddingProvider

    pacer = None
    inner = provider
    if isinstance(inner, PacedEmbeddingProvider):
        pacer = inner.pacer
        inner = inner.inner

    if isinstance(inner, FallbackEmbeddingProvider):
        primary_type, primary_model = _identify_provider(inner.providers[0])
        tracker = _ProviderCallTracker(primary_label=f"{primary_type} ({primary_model})")
        wrapped_chain: list[EmbeddingProvider] = [
            _TrackingEmbeddingProvider(p, index=idx, tracker=tracker)
            for idx, p in enumerate(inner.providers)
        ]
        wrapped: EmbeddingProvider = FallbackEmbeddingProvider(wrapped_chain)
    else:
        primary_type, primary_model = _identify_provider(inner)
        tracker = _ProviderCallTracker(primary_label=f"{primary_type} ({primary_model})")
        wrapped = _TrackingEmbeddingProvider(inner, index=0, tracker=tracker)

    if pacer is not None:
        wrapped = PacedEmbeddingProvider(inner=wrapped, pacer=pacer)
    return wrapped, tracker


def wrap_llm_provider(provider: Any) -> tuple[LLMProvider, _ProviderCallTracker]:
    """Unwrap pacing/fallback LLM wrappers and instrument leaf providers."""
    from app.services.providers.fallback import FallbackLLMProvider
    from app.services.providers.pacer import PacedLLMProvider

    pacer = None
    inner = provider
    if isinstance(inner, PacedLLMProvider):
        pacer = inner.pacer
        inner = inner.inner

    if isinstance(inner, FallbackLLMProvider):
        primary_type, primary_model = _identify_provider(inner.providers[0])
        tracker = _ProviderCallTracker(primary_label=f"{primary_type} ({primary_model})")
        wrapped_chain: list[LLMProvider] = [
            _TrackingLLMProvider(p, index=idx, tracker=tracker)
            for idx, p in enumerate(inner.providers)
        ]
        wrapped: LLMProvider = FallbackLLMProvider(wrapped_chain)
    else:
        primary_type, primary_model = _identify_provider(inner)
        tracker = _ProviderCallTracker(primary_label=f"{primary_type} ({primary_model})")
        wrapped = _TrackingLLMProvider(inner, index=0, tracker=tracker)

    if pacer is not None:
        wrapped = PacedLLMProvider(inner=wrapped, pacer=pacer)
    return wrapped, tracker


EXECUTION_MODES = ("synthetic_smoke", "isolated_integration", "measured_local")


def resolve_execution_mode(mode: str | None = None, dry_run: bool = False) -> str:
    """Resolve and validate canonical execution mode from CLI flags or arguments."""
    if mode is not None and mode not in EXECUTION_MODES:
        raise ValueError(f"Invalid execution mode '{mode}'. Expected one of {EXECUTION_MODES}.")
    if dry_run:
        if mode is not None and mode != "synthetic_smoke":
            raise ValueError(
                f"--dry-run conflicts with --mode '{mode}'. "
                "--dry-run is an alias for 'synthetic_smoke'."
            )
        return "synthetic_smoke"
    if mode is None:
        return "measured_local"
    return mode


def evidence_context(
    dataset: Any, dataset_path: str, manifest_path: str | None
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Load one immutable mapping for the entire run and retain every case in its denominator."""
    from evals import metrics

    path = Path(manifest_path) if manifest_path else None
    if path is None and Path(dataset_path).resolve().parent == Path(__file__).parent / "datasets":
        path = Path(__file__).resolve().parents[1] / "data" / "raw_corpus" / "manifest.json"
    manifest = None
    meta: dict[str, Any] = {"manifest": path.name if path else None}
    if path:
        raw = path.read_bytes()
        manifest = json.loads(raw)
        if not isinstance(manifest, dict) or not isinstance(manifest.get("documents"), list):
            raise ValueError("Expected a manifest with a documents list")
        meta["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    audit = getattr(metrics, "audit_query_evidence", None)
    if audit is None:
        meta["evidence_audit"] = None
        return manifest, meta
    records = [audit(q, manifest=manifest) for q in dataset.queries if q.is_answerable]
    meta["evidence_audit"] = {
        "answerable_count": len(records),
        "needs_review_ids": [r.query_id for r in records if r.needs_review],
        "unresolved_reference_count": sum(r.unresolved_count for r in records),
        "ambiguous_reference_count": sum(r.ambiguous_count for r in records),
        "review_reasons": {r.query_id: list(r.reasons) for r in records if r.needs_review},
    }
    return manifest, meta


def audit_lines(provenance: dict[str, Any]) -> list[str]:
    audit = provenance.get("evidence_audit")
    if not audit:
        return ["- **Evidence audit:** unavailable"]
    ids = audit["needs_review_ids"]
    return [
        f"- **Manifest:** {provenance.get('manifest') or 'no manifest supplied'}",
        f"- **Evidence review required:** {len(ids)} of {audit['answerable_count']} answerable",
        f"- **Unresolved references:** {audit['unresolved_reference_count']}",
        f"- **Ambiguous references:** {audit['ambiguous_reference_count']}",
        f"- **Cases requiring review:** {', '.join(ids) or 'none'}",
    ]
