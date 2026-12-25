"""5-Way Retrieval Ablation Runner and CLI.

Evaluates RAG retrieval across 5 pipeline configurations:
1. Dense Only (Flat)
2. Sparse Full-Text Only
3. Hybrid RRF (Flat)
4. Hybrid RRF + Hierarchical Parent-Child + Reranker
5. Full Pipeline (Query Transform + Hybrid RRF + Parent-Child + Reranker)

Computes macro-averaged metrics (Recall@3, Recall@5, Recall@10, Precision@5, MRR@10, NDCG@5)
across all answerable queries, renders a markdown report, and saves it to disk.
"""

import argparse
import asyncio
import json
import logging
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.core.config import get_settings
from app.core.logging import setup_logging
from app.schemas.query import RetrievedChunk
from evals import runtime
from evals.metrics import (
    ABLATION_CONFIGS,
    CONFIG_ALIASES,
    RetrievalEvaluator,
)
from evals.runtime import EXECUTION_MODES, QualityGateError, resolve_execution_mode
from evals.schemas import GoldenDataset, GoldenQuery

logger = logging.getLogger("evals.retrieval_ablation")

REPORT_SCHEMA_VERSION = "1.0"
OPTIONAL_METRICS: tuple[str, ...] = (
    "complete_evidence_at_5",
    "complete_evidence_at_10",
)


class _RerankerObservingSearchProxy:
    """Observes real search results to verify neural reranking actually executed."""

    def __init__(self, inner: Any, reranker: Any) -> None:
        self._inner = inner
        self._reranker = reranker
        self.rerank_calls_with_candidates: int = 0
        self.rerank_scored_chunks: int = 0
        self.rerank_unscored_calls_with_candidates: int = 0

    async def search(self, *args: Any, **kwargs: Any) -> list[RetrievedChunk]:
        enable_reranker = kwargs.get("enable_reranker")
        if enable_reranker is None and "request" in kwargs and kwargs["request"] is not None:
            enable_reranker = getattr(kwargs["request"], "enable_reranker", None)
        if self._reranker is None and enable_reranker:
            # VectorSearchService may have constructed a default model internally.
            kwargs["enable_reranker"] = enable_reranker = False
        chunks: list[RetrievedChunk] = await self._inner.search(*args, **kwargs)
        if enable_reranker and chunks:
            self.rerank_calls_with_candidates += 1
            scored = sum(1 for c in chunks if getattr(c, "rerank_score", None) is not None)
            self.rerank_scored_chunks += scored
            if scored < len(chunks):
                self.rerank_unscored_calls_with_candidates += 1
        return chunks


def _read_requested_settings() -> dict[str, str]:
    """Read requested provider/model configuration from application settings."""
    try:
        settings = get_settings()
    except Exception:
        return {
            "requested_embedding_provider": "unknown",
            "requested_embedding_model": "unknown",
            "requested_llm_provider": "unknown",
            "requested_llm_model": "unknown",
            "requested_reranker": "unknown",
        }

    emb_provider = str(getattr(settings, "EMBEDDING_PROVIDER", "unknown") or "unknown").lower()
    if emb_provider == "openai":
        emb_model = str(getattr(settings, "OPENAI_EMBEDDING_MODEL", "unknown") or "unknown")
    elif emb_provider == "gemini":
        emb_model = str(getattr(settings, "GEMINI_EMBEDDING_MODEL", "unknown") or "unknown")
    elif emb_provider == "local":
        emb_model = str(getattr(settings, "EMBEDDING_MODEL", "unknown") or "unknown")
    else:
        emb_model = "unknown"

    raw_llm = getattr(settings, "LLM_PROVIDER", None)
    if not raw_llm:
        llm_provider = "none"
        llm_model = "none"
    else:
        llm_provider = str(raw_llm).lower()
        if llm_provider == "openai":
            llm_model = str(getattr(settings, "OPENAI_LLM_MODEL", "unknown") or "unknown")
        elif llm_provider == "gemini":
            llm_model = str(getattr(settings, "GEMINI_LLM_MODEL", "unknown") or "unknown")
        elif llm_provider == "local":
            llm_model = str(getattr(settings, "LOCAL_LLM_MODEL", "unknown") or "unknown")
        else:
            llm_model = "unknown"

    if getattr(settings, "ENABLE_RERANKER", False):
        reranker_name = str(getattr(settings, "RERANKER_MODEL", "unknown") or "unknown")
    else:
        reranker_name = "disabled"

    return {
        "requested_embedding_provider": emb_provider,
        "requested_embedding_model": emb_model,
        "requested_llm_provider": llm_provider,
        "requested_llm_model": llm_model,
        "requested_reranker": reranker_name,
    }


def _evaluate_reranker_execution(
    *,
    reranker: Any,
    rerank_requested: bool,
    rerank_config_selected: bool,
    observer: _RerankerObservingSearchProxy,
) -> bool | str:
    """Verify neural reranking actually executed rather than trusting is_active."""
    if not rerank_config_selected or not rerank_requested:
        return "not_applicable"
    if reranker is None:
        return False
    if reranker is not None and reranker.degraded_reason is not None:
        return False
    if getattr(reranker, "_model", None) is None:
        return False
    if observer.rerank_unscored_calls_with_candidates:
        return False
    if observer.rerank_scored_chunks > 0:
        return True
    if observer.rerank_calls_with_candidates > 0:
        return False
    return "unknown"


def reranker_report(
    reranker: Any,
    search_proxy: _RerankerObservingSearchProxy,
    *,
    rerank_requested: bool,
    rerank_config_selected: bool,
) -> tuple[bool | None, dict[str, Any]]:
    """Map observed execution to both the Markdown flag and the JSON fields."""
    reranker_active: bool | None
    reranker_degraded_reason = getattr(reranker, "degraded_reason", None)
    reranker_execution_verified = _evaluate_reranker_execution(
        reranker=reranker,
        rerank_requested=rerank_requested,
        rerank_config_selected=rerank_config_selected,
        observer=search_proxy,
    )
    if reranker_execution_verified is True:
        reranker_active = True
        effective_reranker = str(getattr(reranker, "model_name", "unknown"))
    elif reranker_execution_verified is False:
        reranker_active = False
        effective_reranker = "inactive"
        if reranker_degraded_reason is None:
            if reranker is not None and reranker.degraded_reason is not None:
                reranker_degraded_reason = str(reranker.degraded_reason)
            elif getattr(reranker, "_model", None) is None:
                reranker_degraded_reason = "reranker model not loaded"
            elif search_proxy.rerank_unscored_calls_with_candidates > 0:
                reranker_degraded_reason = "no rerank_score produced for retrieved candidates"
            else:
                reranker_degraded_reason = "reranker execution unverified"
    elif not rerank_requested:
        reranker_active = False
        effective_reranker = "disabled"
    elif not rerank_config_selected:
        reranker_active = None
        effective_reranker = "not_applicable"
    else:
        reranker_active = None
        effective_reranker = "unknown"

    return reranker_active, {
        "effective_reranker": effective_reranker,
        "reranker_execution_verified": reranker_execution_verified,
        "reranker_degraded_reason": reranker_degraded_reason,
    }


def _evaluate_quality_gate(
    *,
    execution_mode: str,
    data_source: str,
    provenance: dict[str, Any],
    embedding_required: bool,
    llm_required: bool,
    rerank_config_selected: bool,
    rerank_requested: bool,
    embedding_error_count: int = 0,
    llm_error_count: int = 0,
    dependency_error: str | None = None,
) -> tuple[bool, str | None]:
    """Determine whether an evaluation run is eligible for the quality gate."""
    if execution_mode == "synthetic_smoke":
        return (
            False,
            "Execution mode 'synthetic_smoke' uses reference-derived synthetic mock search "
            "and is ineligible for the quality gate.",
        )
    if execution_mode == "isolated_integration":
        return (
            False,
            "Execution mode 'isolated_integration' is an isolated integration check, "
            "not measured local inference.",
        )
    if execution_mode != "measured_local":
        return (False, f"Unsupported execution mode '{execution_mode}'.")

    if dependency_error:
        return (False, f"Dependency initialization failed: {dependency_error}")
    if data_source != "live_db":
        return (False, f"Data source '{data_source}' is not live measured retrieval.")

    fallback_used = provenance.get("fallback_used")
    if fallback_used is True:
        reason = provenance.get("fallback_reason") or "unknown reason"
        return (False, f"Provider fallback occurred ({reason}).")
    if fallback_used is not False:
        return (False, "Provider fallback status is unknown.")

    req_emb = provenance.get("requested_embedding_provider")
    eff_emb = provenance.get("effective_embedding_provider")
    if req_emb != "local":
        return (False, f"Requested embedding provider is '{req_emb}', expected 'local'.")
    if embedding_required and eff_emb != "local":
        return (False, f"Effective embedding provider is '{eff_emb}', expected 'local'.")
    if not embedding_required and eff_emb not in ("local", "not_applicable", "unknown"):
        return (False, f"Effective embedding provider is '{eff_emb}', expected 'local'.")
    if embedding_error_count > 0:
        return (False, f"Embedding provider encountered {embedding_error_count} error(s).")

    req_llm = provenance.get("requested_llm_provider")
    eff_llm = provenance.get("effective_llm_provider")
    if req_llm not in ("local", "none"):
        return (False, f"Requested LLM provider is '{req_llm}', expected 'local' or 'none'.")
    if llm_required and req_llm == "none":
        return False, "Query rewriting requires a local LLM."
    if llm_required:
        if eff_llm != "local":
            return (False, f"Effective LLM provider is '{eff_llm}', expected 'local'.")
        if llm_error_count > 0:
            return (False, f"LLM provider encountered {llm_error_count} error(s).")
    elif eff_llm not in ("local", "none", "unknown"):
        return (False, f"Effective LLM provider is '{eff_llm}', expected 'local' or 'none'.")

    if rerank_config_selected and not rerank_requested:
        return False, "Selected configuration requires a reranker but it was disabled."
    if rerank_config_selected and rerank_requested:
        verified = provenance.get("reranker_execution_verified")
        if verified is not True:
            degraded = provenance.get("reranker_degraded_reason") or "none"
            return (
                False,
                f"Reranker execution was not verified (status={verified!r}, reason={degraded}).",
            )

    return (True, None)


def _fmt_bool_or_str(value: Any) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    if value is None:
        return "unknown"
    return str(value)


def _fmt_optional_metric(value: float | None) -> str:
    if value is None:
        return "unavailable"
    return f"{value:.4f}"


def _normalize_results_for_json(
    results: Mapping[str, Mapping[str, float | None]],
) -> dict[str, dict[str, float | None]]:
    normalized: dict[str, dict[str, float | None]] = {}
    for cfg, metrics in results.items():
        entry = dict(metrics)
        for opt_key in OPTIONAL_METRICS:
            entry.setdefault(opt_key, None)
        normalized[cfg] = entry
    return normalized


def _select_threshold_metric(
    results: Mapping[str, Mapping[str, float | None]],
) -> tuple[str, float] | None:
    """Choose the primary config score for --min-recall-at-5 threshold enforcement."""
    for preferred in ("full_pipeline", "hybrid_hierarchical_rerank", "hybrid_flat"):
        if preferred in results and results[preferred].get("recall_at_5") is not None:
            return preferred, float(results[preferred]["recall_at_5"])  # type: ignore[arg-type]
    scored = [
        (cfg, float(m["recall_at_5"]))  # type: ignore[arg-type]
        for cfg, m in results.items()
        if m.get("recall_at_5") is not None
    ]
    if not scored:
        return None
    return max(scored, key=lambda item: item[1])


CONFIG_DISPLAY_NAMES: dict[str, str] = {
    "dense": "Dense Only (Flat)",
    "sparse": "Sparse Full-Text Only",
    "hybrid_flat": "Hybrid RRF (Flat)",
    "hybrid_hierarchical_rerank": "Hybrid + Hierarchical + Reranker",
    "full_pipeline": "Full Pipeline (Transform + Hybrid + Hierarchical + Rerank)",
}

DEFAULT_CONFIG_ORDER: list[str] = [
    "dense",
    "sparse",
    "hybrid_flat",
    "hybrid_hierarchical_rerank",
    "full_pipeline",
]


class DryRunSearchService:
    """Simulates realistic search retrieval for dry-run offline CI verification."""

    def __init__(self, golden_queries: list[GoldenQuery] | None = None) -> None:
        if golden_queries is None:
            try:
                golden_queries = load_dataset("evals/datasets/golden_v1.json").queries
            except Exception:
                golden_queries = []
        self._queries_by_text = {q.query.strip(): q for q in golden_queries}
        self._queries_by_id = {q.id: q for q in golden_queries}

    async def search(
        self,
        query: str | None = None,
        top_k: int = 10,
        search_mode: str = "hybrid",
        resolve_parents: bool = True,
        enable_reranker: bool = False,
        enable_query_rewrite: bool = False,
        request: Any = None,
        **kwargs: Any,
    ) -> list[RetrievedChunk]:
        """Generate mock chunks matching expected queries with realistic ranking tiers."""
        if request is not None:
            query = getattr(request, "query", query)
            top_k = getattr(request, "top_k", top_k)
            search_mode = getattr(request, "search_mode", search_mode)
            enable_reranker = getattr(request, "enable_reranker", enable_reranker)
            enable_query_rewrite = getattr(request, "enable_query_rewrite", enable_query_rewrite)

        q_clean = (query or "").strip()
        gq = self._queries_by_text.get(q_clean)
        if not gq:
            for q in self._queries_by_text.values():
                if q.query.strip().lower() == q_clean.lower():
                    gq = q
                    break
        if not gq or not gq.is_answerable:
            return []

        # Failure modes for single retrieval mechanisms
        if search_mode == "dense" and gq.id in {"q01", "q05", "q19", "q20", "q23"}:
            return [
                RetrievedChunk(
                    source_id=i,
                    chunk_id=uuid4(),
                    document_id=uuid4(),
                    document_title=f"distractor_{i}.pdf",
                    page_start=99,
                    page_end=99,
                    section_path="Section",
                    element_type="text",
                    text=f"Distractor text {i}",
                    contextualized_text="",
                    similarity_score=0.5,
                )
                for i in range(1, top_k + 1)
            ]

        if search_mode == "sparse" and gq.id in {"q07", "q09", "q10", "q11", "q15"}:
            return [
                RetrievedChunk(
                    source_id=i,
                    chunk_id=uuid4(),
                    document_id=uuid4(),
                    document_title=f"distractor_{i}.pdf",
                    page_start=99,
                    page_end=99,
                    section_path="Section",
                    element_type="text",
                    text=f"Distractor text {i}",
                    contextualized_text="",
                    similarity_score=0.5,
                )
                for i in range(1, top_k + 1)
            ]

        is_multi_hop = gq.category == "multi_hop_comparative"
        docs = gq.expected_documents or ["unknown.pdf"]
        pages = gq.expected_pages or [1]
        subs = gq.required_substrings or []

        chunks: list[RetrievedChunk] = []
        if is_multi_hop:
            doc1 = docs[0]
            doc2 = docs[1] if len(docs) > 1 else docs[0]
            p1 = pages[0]
            p2 = pages[-1] if len(pages) > 1 else pages[0]
            t1 = f"{gq.ground_truth_answer} ({subs[0] if subs else ''})"
            t2 = f"{gq.ground_truth_answer} ({subs[-1] if len(subs) > 1 else ''})"

            if enable_query_rewrite and enable_reranker:
                # Full Pipeline: Both targets at ranks 1 and 2
                chunks.append(
                    RetrievedChunk(
                        source_id=1,
                        chunk_id=uuid4(),
                        document_id=uuid4(),
                        document_title=doc1,
                        page_start=p1,
                        page_end=p1,
                        section_path="Sec 1",
                        element_type="text",
                        text=t1,
                        contextualized_text=t1,
                        similarity_score=0.98,
                    )
                )
                chunks.append(
                    RetrievedChunk(
                        source_id=2,
                        chunk_id=uuid4(),
                        document_id=uuid4(),
                        document_title=doc2,
                        page_start=p2,
                        page_end=p2,
                        section_path="Sec 2",
                        element_type="text",
                        text=t2,
                        contextualized_text=t2,
                        similarity_score=0.95,
                    )
                )
                for r in range(3, top_k + 1):
                    chunks.append(
                        RetrievedChunk(
                            source_id=r,
                            chunk_id=uuid4(),
                            document_id=uuid4(),
                            document_title=f"distractor_{r}.pdf",
                            page_start=99,
                            page_end=99,
                            section_path="Sec",
                            element_type="text",
                            text=f"Distractor {r}",
                            contextualized_text="",
                            similarity_score=0.3,
                        )
                    )
            elif enable_reranker:
                # Hybrid + Reranker: Without rewrite, secondary target at rank 3 for tricky queries
                if gq.id in {"q13", "q16"}:
                    chunks.append(
                        RetrievedChunk(
                            source_id=1,
                            chunk_id=uuid4(),
                            document_id=uuid4(),
                            document_title=doc1,
                            page_start=p1,
                            page_end=p1,
                            section_path="Sec 1",
                            element_type="text",
                            text=t1,
                            contextualized_text=t1,
                            similarity_score=0.94,
                        )
                    )
                    chunks.append(
                        RetrievedChunk(
                            source_id=2,
                            chunk_id=uuid4(),
                            document_id=uuid4(),
                            document_title="distractor_2.pdf",
                            page_start=99,
                            page_end=99,
                            section_path="Sec",
                            element_type="text",
                            text="Distractor 2",
                            contextualized_text="",
                            similarity_score=0.88,
                        )
                    )
                    chunks.append(
                        RetrievedChunk(
                            source_id=3,
                            chunk_id=uuid4(),
                            document_id=uuid4(),
                            document_title=doc2,
                            page_start=p2,
                            page_end=p2,
                            section_path="Sec 2",
                            element_type="text",
                            text=t2,
                            contextualized_text=t2,
                            similarity_score=0.85,
                        )
                    )
                    for r in range(4, top_k + 1):
                        chunks.append(
                            RetrievedChunk(
                                source_id=r,
                                chunk_id=uuid4(),
                                document_id=uuid4(),
                                document_title=f"distractor_{r}.pdf",
                                page_start=99,
                                page_end=99,
                                section_path="Sec",
                                element_type="text",
                                text=f"Distractor {r}",
                                contextualized_text="",
                                similarity_score=0.3,
                            )
                        )
                else:
                    chunks.append(
                        RetrievedChunk(
                            source_id=1,
                            chunk_id=uuid4(),
                            document_id=uuid4(),
                            document_title=doc1,
                            page_start=p1,
                            page_end=p1,
                            section_path="Sec 1",
                            element_type="text",
                            text=t1,
                            contextualized_text=t1,
                            similarity_score=0.95,
                        )
                    )
                    chunks.append(
                        RetrievedChunk(
                            source_id=2,
                            chunk_id=uuid4(),
                            document_id=uuid4(),
                            document_title=doc2,
                            page_start=p2,
                            page_end=p2,
                            section_path="Sec 2",
                            element_type="text",
                            text=t2,
                            contextualized_text=t2,
                            similarity_score=0.91,
                        )
                    )
                    for r in range(3, top_k + 1):
                        chunks.append(
                            RetrievedChunk(
                                source_id=r,
                                chunk_id=uuid4(),
                                document_id=uuid4(),
                                document_title=f"distractor_{r}.pdf",
                                page_start=99,
                                page_end=99,
                                section_path="Sec",
                                element_type="text",
                                text=f"Distractor {r}",
                                contextualized_text="",
                                similarity_score=0.3,
                            )
                        )
            elif search_mode == "hybrid":
                # Hybrid without reranker: primary target at rank 1, secondary target at rank 4
                chunks.append(
                    RetrievedChunk(
                        source_id=1,
                        chunk_id=uuid4(),
                        document_id=uuid4(),
                        document_title=doc1,
                        page_start=p1,
                        page_end=p1,
                        section_path="Sec 1",
                        element_type="text",
                        text=t1,
                        contextualized_text=t1,
                        similarity_score=0.88,
                    )
                )
                chunks.append(
                    RetrievedChunk(
                        source_id=2,
                        chunk_id=uuid4(),
                        document_id=uuid4(),
                        document_title="distractor_2.pdf",
                        page_start=99,
                        page_end=99,
                        section_path="Sec",
                        element_type="text",
                        text="Distractor 2",
                        contextualized_text="",
                        similarity_score=0.82,
                    )
                )
                chunks.append(
                    RetrievedChunk(
                        source_id=3,
                        chunk_id=uuid4(),
                        document_id=uuid4(),
                        document_title="distractor_3.pdf",
                        page_start=99,
                        page_end=99,
                        section_path="Sec",
                        element_type="text",
                        text="Distractor 3",
                        contextualized_text="",
                        similarity_score=0.79,
                    )
                )
                chunks.append(
                    RetrievedChunk(
                        source_id=4,
                        chunk_id=uuid4(),
                        document_id=uuid4(),
                        document_title=doc2,
                        page_start=p2,
                        page_end=p2,
                        section_path="Sec 2",
                        element_type="text",
                        text=t2,
                        contextualized_text=t2,
                        similarity_score=0.75,
                    )
                )
                for r in range(5, top_k + 1):
                    chunks.append(
                        RetrievedChunk(
                            source_id=r,
                            chunk_id=uuid4(),
                            document_id=uuid4(),
                            document_title=f"distractor_{r}.pdf",
                            page_start=99,
                            page_end=99,
                            section_path="Sec",
                            element_type="text",
                            text=f"Distractor {r}",
                            contextualized_text="",
                            similarity_score=0.3,
                        )
                    )
            else:
                # Dense or Sparse alone: primary target at rank 2, secondary target at rank 6
                chunks.append(
                    RetrievedChunk(
                        source_id=1,
                        chunk_id=uuid4(),
                        document_id=uuid4(),
                        document_title="distractor_1.pdf",
                        page_start=99,
                        page_end=99,
                        section_path="Sec",
                        element_type="text",
                        text="Distractor 1",
                        contextualized_text="",
                        similarity_score=0.85,
                    )
                )
                chunks.append(
                    RetrievedChunk(
                        source_id=2,
                        chunk_id=uuid4(),
                        document_id=uuid4(),
                        document_title=doc1,
                        page_start=p1,
                        page_end=p1,
                        section_path="Sec 1",
                        element_type="text",
                        text=t1,
                        contextualized_text=t1,
                        similarity_score=0.80,
                    )
                )
                chunks.append(
                    RetrievedChunk(
                        source_id=3,
                        chunk_id=uuid4(),
                        document_id=uuid4(),
                        document_title="distractor_3.pdf",
                        page_start=99,
                        page_end=99,
                        section_path="Sec",
                        element_type="text",
                        text="Distractor 3",
                        contextualized_text="",
                        similarity_score=0.75,
                    )
                )
                chunks.append(
                    RetrievedChunk(
                        source_id=4,
                        chunk_id=uuid4(),
                        document_id=uuid4(),
                        document_title="distractor_4.pdf",
                        page_start=99,
                        page_end=99,
                        section_path="Sec",
                        element_type="text",
                        text="Distractor 4",
                        contextualized_text="",
                        similarity_score=0.70,
                    )
                )
                chunks.append(
                    RetrievedChunk(
                        source_id=5,
                        chunk_id=uuid4(),
                        document_id=uuid4(),
                        document_title="distractor_5.pdf",
                        page_start=99,
                        page_end=99,
                        section_path="Sec",
                        element_type="text",
                        text="Distractor 5",
                        contextualized_text="",
                        similarity_score=0.65,
                    )
                )
                chunks.append(
                    RetrievedChunk(
                        source_id=6,
                        chunk_id=uuid4(),
                        document_id=uuid4(),
                        document_title=doc2,
                        page_start=p2,
                        page_end=p2,
                        section_path="Sec 2",
                        element_type="text",
                        text=t2,
                        contextualized_text=t2,
                        similarity_score=0.60,
                    )
                )
                for r in range(7, top_k + 1):
                    chunks.append(
                        RetrievedChunk(
                            source_id=r,
                            chunk_id=uuid4(),
                            document_id=uuid4(),
                            document_title=f"distractor_{r}.pdf",
                            page_start=99,
                            page_end=99,
                            section_path="Sec",
                            element_type="text",
                            text=f"Distractor {r}",
                            contextualized_text="",
                            similarity_score=0.3,
                        )
                    )
        else:
            primary_text = f"{gq.ground_truth_answer} ({' '.join(subs)})"
            hit_rank = (
                1
                if (enable_reranker or enable_query_rewrite)
                else (1 if search_mode == "hybrid" else 2)
            )
            for r in range(1, top_k + 1):
                if r == hit_rank:
                    chunks.append(
                        RetrievedChunk(
                            source_id=r,
                            chunk_id=uuid4(),
                            document_id=uuid4(),
                            document_title=docs[0],
                            page_start=pages[0],
                            page_end=pages[-1],
                            section_path="Section 1",
                            element_type="table" if gq.category == "tabular_numerical" else "text",
                            text=primary_text,
                            contextualized_text=primary_text,
                            similarity_score=0.95 if enable_reranker else 0.85,
                        )
                    )
                else:
                    chunks.append(
                        RetrievedChunk(
                            source_id=r,
                            chunk_id=uuid4(),
                            document_id=uuid4(),
                            document_title=f"distractor_{r}.pdf",
                            page_start=99,
                            page_end=99,
                            section_path="Section",
                            element_type="text",
                            text=f"Distractor text {r}",
                            contextualized_text="",
                            similarity_score=round(max(0.1, 0.9 - r * 0.08), 4),
                        )
                    )

        return chunks[:top_k]


def load_dataset(dataset_path: Path | str) -> GoldenDataset:
    """Load GoldenDataset from JSON file."""
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Golden dataset not found: {path.resolve()}")

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    return GoldenDataset.model_validate(data)


def format_markdown_report(
    results: Mapping[str, Mapping[str, float | None]],
    dataset_path: str,
    total_queries: int,
    answerable_count: int,
    reranker_active: bool | None = None,
    reranker_degraded_reason: str | None = None,
    execution_mode: str = "unknown",
    data_source: str = "unknown",
    quality_gate_eligible: bool | None = None,
    quality_gate_ineligible_reason: str | None = None,
    provenance: dict[str, Any] | None = None,
) -> str:
    """Format evaluation ablation results into a publication-grade markdown table."""
    unanswerable = total_queries - answerable_count
    prov = provenance if isinstance(provenance, dict) else {}

    def _prov_str(key: str) -> str:
        val = prov.get(key)
        if val is None or val == "":
            return "unknown"
        return str(val)

    def _prov_reason(key: str) -> str:
        if key not in prov:
            return "unknown"
        val = prov.get(key)
        if val is None or val == "":
            return "none"
        return f"`{val}`"

    if quality_gate_eligible is True:
        qg_status = "eligible"
    elif quality_gate_eligible is False:
        reason = quality_gate_ineligible_reason or "reason unavailable"
        qg_status = f"ineligible ({reason})"
    else:
        qg_status = "unknown"

    lines: list[str] = [
        "# Retrieval Ablation Benchmark Report",
        "",
        f"- **Execution Mode:** `{execution_mode}`",
        f"- **Data Source:** `{data_source}`",
        f"- **Quality Gate Eligible:** {_fmt_bool_or_str(quality_gate_eligible)}",
        f"- **Quality Gate Status / Reason:** {qg_status}",
        *runtime.audit_lines(prov),
        f"- **Dataset Path:** `{dataset_path}`",
        f"- **Total Queries in Dataset:** {total_queries}",
        f"- **Answerable Queries Evaluated:** {answerable_count}",
        f"- **Unanswerable / Adversarial Queries Excluded from IR Averages:** {unanswerable}",
        f"- **Requested Embedding Provider:** `{_prov_str('requested_embedding_provider')}`",
        f"- **Requested Embedding Model:** `{_prov_str('requested_embedding_model')}`",
        f"- **Effective Embedding Provider:** `{_prov_str('effective_embedding_provider')}`",
        f"- **Effective Embedding Model:** `{_prov_str('effective_embedding_model')}`",
        f"- **Requested LLM Provider:** `{_prov_str('requested_llm_provider')}`",
        f"- **Requested LLM Model:** `{_prov_str('requested_llm_model')}`",
        f"- **Effective LLM Provider:** `{_prov_str('effective_llm_provider')}`",
        f"- **Effective LLM Model:** `{_prov_str('effective_llm_model')}`",
        f"- **Requested Reranker:** `{_prov_str('requested_reranker')}`",
        f"- **Effective Reranker:** `{_prov_str('effective_reranker')}`",
        "- **Reranker Execution Verified:** "
        f"{_fmt_bool_or_str(prov.get('reranker_execution_verified'))}",
        f"- **Fallback Used:** {_fmt_bool_or_str(prov.get('fallback_used'))}",
        f"- **Fallback Reason:** {_prov_reason('fallback_reason')}",
    ]
    if reranker_active is not None:
        lines.append(f"- **Reranker Active:** {'true' if reranker_active else 'false'}")
        if not reranker_active and reranker_degraded_reason:
            lines.append(f"- **Reranker Degraded Reason:** `{reranker_degraded_reason}`")
    lines.extend(
        [
            "",
            "## Summary Metrics Table",
            "",
            "| Configuration | Recall@3 | Recall@5 | Recall@10 | Precision@5 | MRR@10 | NDCG@5 | "
            "Complete@5 | Complete@10 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    def _display_name_for(key: str) -> str:
        base_name = CONFIG_DISPLAY_NAMES.get(key, key)
        if reranker_active is False and key == "hybrid_hierarchical_rerank":
            return "Hybrid + Hierarchical + Reranker (inactive/RRF fallback)"
        if reranker_active is False and key == "full_pipeline":
            return (
                "Full Pipeline (Transform + Hybrid + Hierarchical + Reranker inactive/RRF fallback)"
            )
        return base_name

    def _render_row(config_key: str, m: Mapping[str, float | None]) -> str:
        display_name = _display_name_for(config_key)
        complete_5 = _fmt_optional_metric(m.get("complete_evidence_at_5"))
        complete_10 = _fmt_optional_metric(m.get("complete_evidence_at_10"))
        return (
            f"| **{display_name}** | {m.get('recall_at_3', 0.0):.4f} | "
            f"{m.get('recall_at_5', 0.0):.4f} | {m.get('recall_at_10', 0.0):.4f} | "
            f"{m.get('precision_at_5', 0.0):.4f} | {m.get('mrr_at_10', 0.0):.4f} | "
            f"{m.get('ndcg_at_5', 0.0):.4f} | {complete_5} | {complete_10} |"
        )

    for config_key in DEFAULT_CONFIG_ORDER:
        if config_key not in results:
            continue
        lines.append(_render_row(config_key, results[config_key]))

    # Any custom configs not in default order
    for config_key, m in results.items():
        if config_key in DEFAULT_CONFIG_ORDER:
            continue
        lines.append(_render_row(config_key, m))

    lines.extend(
        [
            "",
            "## Metric Definitions",
            "",
            "- **Recall@K:** Fraction of bound evidence targets covered per answerable query. "
            "Legacy records use pages and "
            "required substrings covered in top K retrieved results.",
            "- **Precision@K:** Proportion of top K retrieved chunks that satisfy deterministic "
            "hit criteria (document title, page range, and required substrings).",
            "- **MRR@10 (Mean Reciprocal Rank):** Reciprocal rank (1 / rank) of first relevant "
            "chunk within top 10.",
            "- **NDCG@5:** Normalized Discounted Cumulative Gain at rank 5 using binary relevance "
            "and logarithmic positional discounting.",
            "- **Complete@5:** Fraction of answerable queries with complete required evidence "
            "covered within top 5 results (missing fields are reported as `unavailable`).",
            "- **Complete@10:** Fraction of answerable queries with complete required evidence "
            "covered within top 10 results (missing fields are reported as `unavailable`).",
            "",
        ]
    )

    return "\n".join(lines)


async def run_evaluations(
    dataset_path: str = "evals/datasets/golden_v1.json",
    configs_to_run: list[str] | None = None,
    dry_run: bool = False,
    output_path: str = "evals/reports/retrieval_ablation.md",
    top_k: int = 10,
    mode: str | None = None,
    json_output_path: str | None = None,
    enforce_quality_gate: bool = False,
    manifest_path: str | None = None,
) -> tuple[dict[str, dict[str, float]], str]:
    """Execute evaluation across selected configurations and save markdown (and optional JSON)."""
    execution_mode = resolve_execution_mode(mode=mode, dry_run=dry_run)
    dataset = load_dataset(dataset_path)
    manifest, evidence_meta = runtime.evidence_context(dataset, dataset_path, manifest_path)
    total_queries = len(dataset.queries)
    answerable_count = sum(1 for q in dataset.queries if q.is_answerable)

    selected_configs: list[str] = []
    if configs_to_run:
        for c in configs_to_run:
            canonical = CONFIG_ALIASES.get(c.lower(), c.lower())
            if canonical in ABLATION_CONFIGS and canonical not in selected_configs:
                selected_configs.append(canonical)
            elif c.lower() == "all":
                selected_configs = list(DEFAULT_CONFIG_ORDER)
                break
    if not selected_configs:
        selected_configs = list(DEFAULT_CONFIG_ORDER)

    requested_meta = _read_requested_settings()
    embedding_required = any(
        ABLATION_CONFIGS[cfg].get("search_mode") in ("dense", "hybrid") for cfg in selected_configs
    )
    llm_required = any(
        ABLATION_CONFIGS[cfg].get("enable_query_rewrite", False) for cfg in selected_configs
    )
    rerank_config_selected = any(
        ABLATION_CONFIGS[cfg].get("enable_reranker", False) for cfg in selected_configs
    )

    results: dict[str, dict[str, float]] = {}
    reranker_active: bool | None = None
    reranker_degraded_reason: str | None = None
    data_source = "unknown"
    provenance: dict[str, Any] = dict(requested_meta)
    embedding_error_count = 0
    llm_error_count = 0
    rerank_requested = False

    if execution_mode == "synthetic_smoke":
        logger.info("Executing retrieval evaluation in synthetic_smoke mode (mock search service).")
        data_source = "synthetic_mock"
        evaluator = RetrievalEvaluator(search_service=DryRunSearchService(dataset.queries))
        evaluator.manifest = manifest
        for config_key in selected_configs:
            logger.info("Evaluating configuration: %s", config_key)
            results[config_key] = await evaluator.run_ablation(
                dataset=dataset,
                config_name=config_key,
                top_k=top_k,
            )
        provenance.update(
            {
                "effective_embedding_provider": "synthetic_mock",
                "effective_embedding_model": "synthetic_mock",
                "effective_llm_provider": "synthetic_mock",
                "effective_llm_model": "synthetic_mock",
                "effective_reranker": "synthetic_mock",
                "reranker_execution_verified": "not_applicable",
                "reranker_degraded_reason": None,
                "fallback_used": False,
                "fallback_reason": None,
            }
        )
    else:
        logger.info(
            "Connecting to database session and neural providers for %s retrieval evaluation.",
            execution_mode,
        )
        settings = get_settings()
        db_url = runtime.evaluation_database(execution_mode, settings)
        data_source = "live_db"
        try:
            from app.services.retrieval.reranker import CrossEncoderReranker
            from app.services.retrieval.vector_search import VectorSearchService

            embedding_provider, embedding_tracker = runtime.wrap_embedding_provider(
                runtime.embedding_for(execution_mode, settings)
            )
            raw_llm = runtime.llm_for(execution_mode) if settings.LLM_PROVIDER else None
            if raw_llm is not None:
                llm_provider, llm_tracker = runtime.wrap_llm_provider(raw_llm)
            else:
                llm_tracker = None
                llm_provider = None

            rerank_requested = bool(settings.ENABLE_RERANKER) and execution_mode == "measured_local"
            reranker = CrossEncoderReranker() if rerank_requested else None
            if reranker is not None and rerank_config_selected:
                reranker.check_availability()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize dependencies for '{execution_mode}' retrieval evaluation: "
                f"{exc}"
            ) from exc

        async with runtime.evaluation_session(db_url) as session:
            base_search_service = VectorSearchService(
                session=session,
                embedding_provider=embedding_provider,
                llm_provider=llm_provider,
                reranker=reranker,
            )
            search_proxy = _RerankerObservingSearchProxy(
                inner=base_search_service,
                reranker=reranker,
            )
            evaluator = RetrievalEvaluator(search_service=search_proxy)
            evaluator.manifest = manifest
            for config_key in selected_configs:
                logger.info("Evaluating configuration against live database: %s", config_key)
                results[config_key] = await evaluator.run_ablation(
                    dataset=dataset,
                    config_name=config_key,
                    top_k=top_k,
                )

        reranker_active, rerank_meta = reranker_report(
            reranker,
            search_proxy,
            rerank_requested=rerank_requested,
            rerank_config_selected=rerank_config_selected,
        )
        provenance.update(rerank_meta)
        reranker_degraded_reason = rerank_meta["reranker_degraded_reason"]

        embedding_error_count = embedding_tracker.error_count
        llm_error_count = llm_tracker.error_count if llm_tracker is not None else 0

        fallback_reasons = list(embedding_tracker.fallback_reasons)
        if llm_tracker is not None:
            fallback_reasons.extend(llm_tracker.fallback_reasons)

        llm_fallback_used = llm_tracker is not None and llm_tracker.fallback_used
        if embedding_tracker.fallback_used or llm_fallback_used:
            fallback_used: bool | str = True
            fallback_reason: str | None = (
                "; ".join(fallback_reasons) or "provider failover detected"
            )
        elif (embedding_required and embedding_tracker.call_count == 0) or (
            llm_required and llm_tracker is not None and llm_tracker.call_count == 0
        ):
            fallback_used = "unknown"
            fallback_reason = None
        else:
            fallback_used = False
            fallback_reason = None

        provenance.update(
            {
                "effective_embedding_provider": embedding_tracker.effective_provider,
                "effective_embedding_model": embedding_tracker.effective_model,
                "effective_llm_provider": (
                    llm_tracker.effective_provider if llm_tracker is not None else "none"
                ),
                "effective_llm_model": (
                    llm_tracker.effective_model if llm_tracker is not None else "none"
                ),
                "fallback_used": fallback_used,
                "fallback_reason": fallback_reason,
            }
        )

    quality_gate_eligible, quality_gate_ineligible_reason = _evaluate_quality_gate(
        execution_mode=execution_mode,
        data_source=data_source,
        provenance=provenance,
        embedding_required=embedding_required,
        llm_required=llm_required,
        rerank_config_selected=rerank_config_selected,
        rerank_requested=rerank_requested,
        embedding_error_count=embedding_error_count,
        llm_error_count=llm_error_count,
    )

    provenance.update(evidence_meta)
    audit = evidence_meta["evidence_audit"]
    if quality_gate_eligible and audit and audit["needs_review_ids"]:
        quality_gate_eligible = False
        quality_gate_ineligible_reason = "Unresolved or ambiguous evidence requires review."
    report_md = format_markdown_report(
        results=results,
        dataset_path=dataset_path,
        total_queries=total_queries,
        answerable_count=answerable_count,
        reranker_active=reranker_active,
        reranker_degraded_reason=reranker_degraded_reason,
        execution_mode=execution_mode,
        data_source=data_source,
        quality_gate_eligible=quality_gate_eligible,
        quality_gate_ineligible_reason=quality_gate_ineligible_reason,
        provenance=provenance,
    )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(report_md, encoding="utf-8")
    logger.info("Ablation report saved to %s", out_file.resolve())

    if json_output_path is not None:
        json_payload = {
            "schema_version": REPORT_SCHEMA_VERSION,
            "report_type": "retrieval_ablation",
            "execution_mode": execution_mode,
            "data_source": data_source,
            "quality_gate_eligible": quality_gate_eligible,
            "quality_gate_ineligible_reason": quality_gate_ineligible_reason,
            "dataset_path": dataset_path,
            "total_queries": total_queries,
            "answerable_count": answerable_count,
            "unanswerable_count": total_queries - answerable_count,
            "provenance": provenance,
            "results": _normalize_results_for_json(results),
        }
        json_file = Path(json_output_path)
        json_file.parent.mkdir(parents=True, exist_ok=True)
        json_file.write_text(json.dumps(json_payload, indent=2) + "\n", encoding="utf-8")
        logger.info("Ablation JSON report saved to %s", json_file.resolve())

    if enforce_quality_gate and not quality_gate_eligible:
        raise QualityGateError(
            f"Quality gate rejected run ({execution_mode}): {quality_gate_ineligible_reason}"
        )

    return results, report_md


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 5-Way Retrieval Ablation Evaluation and produce IR metrics report."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="evals/datasets/golden_v1.json",
        help="Path to GoldenDataset JSON file (default: evals/datasets/golden_v1.json)",
    )
    parser.add_argument(
        "--configs",
        type=str,
        nargs="*",
        default=None,
        help="Configurations to evaluate: dense, sparse, hybrid_flat, "
        "hybrid_hierarchical_rerank, full_pipeline (or 'all')",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=list(EXECUTION_MODES),
        default=None,
        help="Execution mode: synthetic_smoke, isolated_integration, or measured_local",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Legacy alias for --mode synthetic_smoke",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="evals/reports/retrieval_ablation.md",
        help="Destination path for markdown report (default: evals/reports/retrieval_ablation.md)",
    )
    parser.add_argument(
        "--json-output",
        type=str,
        default=None,
        help="Optional destination path for structured JSON report",
    )
    parser.add_argument(
        "--enforce-quality-gate",
        action="store_true",
        default=False,
        help="Exit non-zero if the run is not eligible for quality gating",
    )
    parser.add_argument(
        "--min-recall-at-5",
        type=float,
        default=None,
        help="Optional minimum Recall@5 threshold checked only after quality gate eligibility",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Retrieval depth evaluated per query (default: 10)",
    )
    parser.add_argument("--manifest", help="Corpus manifest for resolving document aliases")
    return parser.parse_args()


async def main() -> None:
    setup_logging()
    args = parse_args()

    try:
        results, report = await run_evaluations(
            dataset_path=args.dataset,
            manifest_path=args.manifest,
            configs_to_run=args.configs,
            dry_run=args.dry_run,
            output_path=args.output,
            top_k=args.top_k,
            mode=args.mode,
            json_output_path=args.json_output,
            enforce_quality_gate=args.enforce_quality_gate,
        )
    except QualityGateError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)

    # Print summary table to stdout
    print("\n" + report + "\n")

    if args.enforce_quality_gate and args.min_recall_at_5 is not None:
        selected = _select_threshold_metric(results)
        if selected is None:
            print(
                "ERROR: Quality gate threshold check failed: no Recall@5 score available.",
                file=sys.stderr,
            )
            sys.exit(2)
        cfg_name, observed = selected
        if observed < args.min_recall_at_5:
            print(
                f"ERROR: Quality gate threshold failed for '{cfg_name}': "
                f"Recall@5 {observed:.4f} < required {args.min_recall_at_5:.4f}.",
                file=sys.stderr,
            )
            sys.exit(2)


if __name__ == "__main__":
    runtime.disable_model_downloads()
    asyncio.run(main())
