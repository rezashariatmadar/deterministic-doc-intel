"""Generation & Hallucination Benchmark CLI.

Evaluates end-to-end grounded RAG generation using a Hybrid LLM-as-a-Judge:
- Zero-cost deterministic metrics: Abstention Accuracy and Citation Precision.
- Single-pass LLM Judge: Faithfulness (1 - Hallucination rate), Answer Relevance,
  and Ground Truth Correctness.
- Offline deterministic fallback mode for CI and reproducible verification.

Supports explicit execution modes:
- synthetic_smoke: offline mock generation responses (alias: --dry-run)
- isolated_integration: live pipeline against isolated DB/services (non-gate)
- measured_local: live local-provider measurement eligible for quality gates

Computes macro averages across categories and overall metrics,
renders a summary table, writes markdown report, and optionally writes JSON.
"""

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.core.config import get_settings
from app.core.logging import setup_logging
from app.schemas.query import Citation, RAGResponse, RetrievedChunk
from evals import runtime
from evals.judge import JudgeResult, RAGJudge
from evals.runtime import EXECUTION_MODES, QualityGateError, resolve_execution_mode
from evals.schemas import GoldenDataset, GoldenQuery

logger = logging.getLogger("evals.generation_benchmark")

REPORT_SCHEMA_VERSION = "1.0"
REPORT_TYPE = "generation_benchmark"
JUDGE_FALLBACK_PREFIX = "Fallback to deterministic judge:"

CATEGORY_DISPLAY_NAMES: dict[str, str] = {
    "exact_keyword": "Exact Keyword",
    "single_hop_semantic": "Single-Hop Semantic",
    "multi_hop_comparative": "Multi-Hop Comparative",
    "tabular_numerical": "Tabular Numerical",
    "unanswerable_adversarial": "Unanswerable Adversarial",
}

DEFAULT_CATEGORIES: list[str] = [
    "exact_keyword",
    "single_hop_semantic",
    "multi_hop_comparative",
    "tabular_numerical",
    "unanswerable_adversarial",
]

REQUIRED_PROVENANCE_KEYS: tuple[str, ...] = (
    "requested_embedding_provider",
    "effective_embedding_provider",
    "requested_embedding_model",
    "effective_embedding_model",
    "requested_llm_provider",
    "effective_llm_provider",
    "requested_llm_model",
    "effective_llm_model",
    "requested_reranker",
    "effective_reranker",
    "requested_judge_mode",
    "effective_judge_mode",
)


def _default_judge_mode(execution_mode: str) -> str:
    """Return the default judge mode for the given execution mode."""
    if execution_mode == "measured_local":
        return "llm"
    return "deterministic"


def _extract_requested_provenance(settings: Any, requested_judge_mode: str) -> dict[str, Any]:
    """Read requested provider/model/reranker metadata defensively from settings."""
    emb_provider_raw = getattr(settings, "EMBEDDING_PROVIDER", None)
    emb_provider = (
        emb_provider_raw.strip().lower()
        if isinstance(emb_provider_raw, str) and emb_provider_raw.strip()
        else "unknown"
    )
    if emb_provider == "openai":
        emb_model_raw = getattr(settings, "OPENAI_EMBEDDING_MODEL", None)
    elif emb_provider == "gemini":
        emb_model_raw = getattr(settings, "GEMINI_EMBEDDING_MODEL", None)
    elif emb_provider == "local":
        emb_model_raw = getattr(settings, "EMBEDDING_MODEL", None)
    else:
        emb_model_raw = getattr(settings, "EMBEDDING_MODEL", None)
    emb_model = (
        emb_model_raw.strip()
        if isinstance(emb_model_raw, str) and emb_model_raw.strip()
        else "unknown"
    )

    llm_provider_raw = getattr(settings, "LLM_PROVIDER", None)
    llm_provider = (
        llm_provider_raw.strip().lower()
        if isinstance(llm_provider_raw, str) and llm_provider_raw.strip()
        else "unknown"
    )
    if llm_provider == "openai":
        llm_model_raw = getattr(settings, "OPENAI_LLM_MODEL", None)
    elif llm_provider == "gemini":
        llm_model_raw = getattr(settings, "GEMINI_LLM_MODEL", None)
    elif llm_provider == "local":
        llm_model_raw = getattr(settings, "LOCAL_LLM_MODEL", None)
    else:
        llm_model_raw = None
    llm_model = (
        llm_model_raw.strip()
        if isinstance(llm_model_raw, str) and llm_model_raw.strip()
        else "unknown"
    )

    enable_reranker = getattr(settings, "ENABLE_RERANKER", None)
    if enable_reranker is True:
        reranker_model_raw = getattr(settings, "RERANKER_MODEL", None)
        requested_reranker = (
            reranker_model_raw.strip()
            if isinstance(reranker_model_raw, str) and reranker_model_raw.strip()
            else "unknown"
        )
    elif enable_reranker is False:
        requested_reranker = "disabled"
    else:
        requested_reranker = "unknown"

    return {
        "requested_embedding_provider": emb_provider,
        "effective_embedding_provider": "unknown",
        "requested_embedding_model": emb_model,
        "effective_embedding_model": "unknown",
        "requested_llm_provider": llm_provider,
        "effective_llm_provider": "unknown",
        "requested_llm_model": llm_model,
        "effective_llm_model": "unknown",
        "requested_reranker": requested_reranker,
        "effective_reranker": "unknown",
        "reranker_execution_verified": "unknown",
        "reranker_degraded_reason": None,
        "requested_judge_mode": requested_judge_mode,
        "effective_judge_mode": "unknown",
        "fallback_used": "unknown",
        "fallback_reason": None,
    }


def _evaluate_reranker_execution(
    reranker: Any | None,
    total_returned_chunks: int,
    all_chunks_scored: bool,
) -> tuple[str, bool | str, str | None]:
    """Verify actual reranker execution without trusting stale is_active flags."""
    if reranker is None:
        return "disabled", "not_applicable", None

    raw_model_name = getattr(reranker, "model_name", None)
    model_name = (
        raw_model_name.strip()
        if isinstance(raw_model_name, str) and raw_model_name.strip()
        else "unknown"
    )
    raw_degraded = getattr(reranker, "degraded_reason", None)
    degraded_reason = raw_degraded if isinstance(raw_degraded, str) and raw_degraded else None
    model_loaded = getattr(reranker, "_model", None) is not None

    if degraded_reason is not None:
        return "degraded", False, degraded_reason
    if total_returned_chunks == 0:
        return "unknown", "unknown", None
    if model_loaded and all_chunks_scored:
        return model_name, True, None
    return "not_executed", False, None


def _evaluate_quality_gate(
    execution_mode: str,
    data_source: str,
    provenance: dict[str, Any],
) -> tuple[bool, str | None]:
    """Determine quality gate eligibility and explicit ineligibility reason."""
    if execution_mode == "synthetic_smoke":
        return (
            False,
            "Synthetic smoke mode uses reference-derived synthetic mock responses.",
        )
    if execution_mode == "isolated_integration":
        return (
            False,
            "Isolated integration mode validates wiring only, not measured local inference.",
        )
    if execution_mode != "measured_local":
        return (
            False,
            f"Unsupported or unknown execution mode: {execution_mode}.",
        )

    reasons: list[str] = []
    if data_source == "synthetic_mock":
        reasons.append("Synthetic mock data was used.")

    if provenance.get("fallback_used") is True:
        reason = provenance.get("fallback_reason") or "unspecified fallback"
        reasons.append(f"Fallback was used ({reason}).")
    elif provenance.get("fallback_used") is not False:
        reasons.append("Fallback status is unknown.")

    if (
        provenance.get("requested_embedding_provider") != "local"
        or provenance.get("effective_embedding_provider") != "local"
    ):
        reasons.append("Embedding provider must be 'local' (requested and effective).")

    if (
        provenance.get("requested_llm_provider") != "local"
        or provenance.get("effective_llm_provider") != "local"
    ):
        reasons.append("LLM provider must be 'local' (requested and effective).")

    if provenance.get("effective_judge_mode") != "llm":
        reasons.append(
            f"Effective judge mode must be 'llm', got '{provenance.get('effective_judge_mode')}'."
        )

    unknown_fields = [
        key for key in REQUIRED_PROVENANCE_KEYS if provenance.get(key) in (None, "", "unknown")
    ]
    if unknown_fields:
        reasons.append(f"Unknown required execution metadata: {', '.join(unknown_fields)}.")

    requested_reranker = provenance.get("requested_reranker")
    if (
        requested_reranker not in ("disabled", "unknown", None, "")
        and provenance.get("reranker_execution_verified") is not True
    ):
        reasons.append(
            "Reranking was requested but execution was not verified "
            f"(reranker_execution_verified={provenance.get('reranker_execution_verified')})."
        )

    if reasons:
        return False, "; ".join(reasons)
    return True, None


def load_dataset(dataset_path: str) -> GoldenDataset:
    """Load and validate the golden evaluation dataset JSON."""
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Golden dataset file not found at: {path.resolve()}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return GoldenDataset.model_validate(data)


def generate_dry_run_response(query: GoldenQuery) -> RAGResponse:
    """Simulate a realistic RAG pipeline response for synthetic smoke verification."""
    if not query.is_answerable:
        return RAGResponse(
            answer=(
                "The provided documents do not contain sufficient information "
                "to answer this question."
            ),
            is_answerable=False,
            citations=[],
            sources=[],
            confidence_score=0.0,
            latency_ms=25.0,
        )

    doc_title = query.expected_documents[0] if query.expected_documents else "Golden_Document.pdf"
    page = query.expected_pages[0] if query.expected_pages else 1
    chunk_id = uuid4()
    doc_id = uuid4()

    chunk = RetrievedChunk(
        source_id=1,
        chunk_id=chunk_id,
        document_id=doc_id,
        document_title=doc_title,
        page_start=page,
        page_end=page,
        section_path="Main Content",
        element_type="prose",
        text=query.ground_truth_answer,
        contextualized_text=f"[Doc: {doc_title}] {query.ground_truth_answer}",
        similarity_score=0.92,
    )
    citation = Citation(
        source_id=1,
        document_id=doc_id,
        document_title=doc_title,
        page_start=page,
        page_end=page,
        section_path="Main Content",
        supporting_quote=query.ground_truth_answer,
        quote=query.ground_truth_answer,
    )
    return RAGResponse(
        answer=f"{query.ground_truth_answer} [1]",
        is_answerable=True,
        citations=[citation],
        sources=[chunk],
        confidence_score=0.94,
        latency_ms=120.0,
    )


def compute_macro_averages(results: list[dict[str, Any]]) -> dict[str, float]:
    """Calculate mean metric scores across a collection of evaluation item records."""
    if not results:
        return {
            "faithfulness": 0.0,
            "answer_relevance": 0.0,
            "ground_truth_correctness": 0.0,
            "citation_precision": 0.0,
            "abstention_accuracy": 0.0,
        }

    n = len(results)
    return {
        "faithfulness": round(sum(r["judge"].faithfulness for r in results) / n, 4),
        "answer_relevance": round(sum(r["judge"].answer_relevance for r in results) / n, 4),
        "ground_truth_correctness": round(
            sum(r["judge"].ground_truth_correctness for r in results) / n, 4
        ),
        "citation_precision": round(sum(r["judge"].citation_precision for r in results) / n, 4),
        "abstention_accuracy": round(sum(r["judge"].abstention_accuracy for r in results) / n, 4),
    }


def format_markdown_report(
    summary_by_category: dict[str, dict[str, Any]],
    overall_summary: dict[str, float],
    dataset_path: str,
    judge_mode: str,
    total_queries: int,
    answerable_count: int,
    unanswerable_count: int,
    detailed_records: list[dict[str, Any]],
    execution_mode: str = "unknown",
    data_source: str = "unknown",
    quality_gate_eligible: bool | str = "unknown",
    quality_gate_ineligible_reason: str | None = None,
    provenance: dict[str, Any] | None = None,
) -> str:
    """Format evaluation metrics into a publication-ready markdown benchmark report."""
    prov = provenance if provenance is not None else {}

    def _prov_val(key: str) -> Any:
        if key not in prov or prov[key] is None:
            return "unknown"
        return prov[key]

    def _prov_opt(key: str) -> str:
        if key not in prov:
            return "unknown"
        val = prov[key]
        return str(val) if val else "none"

    if quality_gate_eligible is True:
        qg_eligible_str = "true"
        qg_status = "ELIGIBLE"
        qg_reason = "none"
    elif quality_gate_eligible is False:
        qg_eligible_str = "false"
        qg_status = "INELIGIBLE"
        qg_reason = quality_gate_ineligible_reason or "unknown"
    else:
        qg_eligible_str = "unknown"
        qg_status = "UNKNOWN"
        qg_reason = quality_gate_ineligible_reason or "unknown"

    lines: list[str] = [
        "# Generation & Hallucination Benchmark Report",
        "",
        f"- **Execution Mode:** `{execution_mode}`",
        f"- **Data Source:** `{data_source}`",
        f"- **Quality Gate Eligible:** `{qg_eligible_str}`",
        f"- **Quality Gate Status:** {qg_status}",
        f"- **Quality Gate Reason:** {qg_reason}",
        *runtime.audit_lines(prov),
        f"- **Dataset Path:** `{dataset_path}`",
        f"- **Judge Mode:** `{judge_mode}`",
        f"- **Requested Judge Mode:** `{_prov_val('requested_judge_mode')}`",
        f"- **Effective Judge Mode:** `{_prov_val('effective_judge_mode')}`",
        f"- **Requested Embedding Provider:** `{_prov_val('requested_embedding_provider')}`",
        f"- **Effective Embedding Provider:** `{_prov_val('effective_embedding_provider')}`",
        f"- **Requested Embedding Model:** `{_prov_val('requested_embedding_model')}`",
        f"- **Effective Embedding Model:** `{_prov_val('effective_embedding_model')}`",
        f"- **Requested LLM Provider:** `{_prov_val('requested_llm_provider')}`",
        f"- **Effective LLM Provider:** `{_prov_val('effective_llm_provider')}`",
        f"- **Requested LLM Model:** `{_prov_val('requested_llm_model')}`",
        f"- **Effective LLM Model:** `{_prov_val('effective_llm_model')}`",
        f"- **Requested Reranker:** `{_prov_val('requested_reranker')}`",
        f"- **Effective Reranker:** `{_prov_val('effective_reranker')}`",
        f"- **Reranker Execution Verified:** `{_prov_val('reranker_execution_verified')}`",
        f"- **Reranker Degraded Reason:** `{_prov_opt('reranker_degraded_reason')}`",
        f"- **Fallback Used:** `{_prov_val('fallback_used')}`",
        f"- **Fallback Reason:** `{_prov_opt('fallback_reason')}`",
        f"- **Total Queries Evaluated:** {total_queries}",
        f"- **Answerable Queries:** {answerable_count}",
        f"- **Unanswerable / Adversarial Queries:** {unanswerable_count}",
        "",
        "## Summary Metrics Table",
        "",
        "| Category Archetype | Queries | Faithfulness | Relevance | Correctness | "
        "Citation Precision | Abstention Accuracy |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for cat in DEFAULT_CATEGORIES:
        display = CATEGORY_DISPLAY_NAMES.get(cat, cat)
        if cat in summary_by_category:
            s = summary_by_category[cat]
            cnt = s["count"]
            m = s["metrics"]
            lines.append(
                f"| **{display}** | {cnt} | {m['faithfulness']:.4f} | "
                f"{m['answer_relevance']:.4f} | {m['ground_truth_correctness']:.4f} | "
                f"{m['citation_precision']:.4f} | {m['abstention_accuracy']:.4f} |"
            )

    lines.append(
        f"| **Overall Macro Average** | {total_queries} | {overall_summary['faithfulness']:.4f} | "
        f"{overall_summary['answer_relevance']:.4f} | "
        f"{overall_summary['ground_truth_correctness']:.4f} | "
        f"{overall_summary['citation_precision']:.4f} | "
        f"{overall_summary['abstention_accuracy']:.4f} |"
    )

    lines.extend(
        [
            "",
            "## Metric Definitions",
            "",
            "- **Faithfulness (1 - Hallucination):** Degree to which generated assertions "
            "are grounded in retrieved source context.",
            "- **Answer Relevance:** Degree to which the response directly answers the user prompt "
            "without drifting or extraneous content.",
            "- **Ground Truth Correctness:** Semantic and factual agreement between "
            "generated answer and curated reference ground truth.",
            "- **Citation Precision:** Ratio of successfully verified citations (`[N]`) to total "
            "attempted citations (`verified / (verified + unverified)`).",
            "- **Abstention Accuracy:** Accuracy of model abstention on unanswerable / "
            "adversarial queries (and answering on answerable queries).",
            "",
            "## Detailed Evaluation Results",
            "",
            "| Query ID | Category | Faithfulness | Relevance | Correctness | "
            "Citation Prec | Abstention Acc | Latency (ms) | Reasoning |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )

    for item in detailed_records:
        q: GoldenQuery = item["query"]
        r: RAGResponse = item["response"]
        j: JudgeResult = item["judge"]
        reasoning_snippet = j.reasoning.replace("\n", " ")[:80] if j.reasoning else "N/A"
        lines.append(
            f"| `{q.id}` | {q.category} | {j.faithfulness:.4f} | {j.answer_relevance:.4f} | "
            f"{j.ground_truth_correctness:.4f} | {j.citation_precision:.4f} | "
            f"{j.abstention_accuracy:.4f} | {r.latency_ms:.1f} | {reasoning_snippet} |"
        )

    lines.append("")
    return "\n".join(lines)


async def run_generation_benchmark(
    dataset_path: str = "evals/datasets/golden_v1.json",
    judge_mode: str | None = None,
    dry_run: bool = False,
    output_path: str = "evals/reports/generation_benchmark.md",
    top_k: int = 5,
    mode: str | None = None,
    json_output_path: str | None = None,
    enforce_quality_gate: bool = False,
    manifest_path: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Execute generation and hallucination evaluation pipeline and save report."""
    execution_mode = resolve_execution_mode(mode=mode, dry_run=dry_run)

    dataset = load_dataset(dataset_path)
    _, evidence_meta = runtime.evidence_context(dataset, dataset_path, manifest_path)
    total_queries = len(dataset.queries)
    answerable_count = sum(1 for q in dataset.queries if q.is_answerable)
    unanswerable_count = total_queries - answerable_count

    settings = get_settings()
    requested_judge_mode = (
        judge_mode if judge_mode is not None else _default_judge_mode(execution_mode)
    )
    if execution_mode != "measured_local" and requested_judge_mode != "deterministic":
        raise ValueError("Synthetic and isolated runs require a deterministic judge")
    provenance = _extract_requested_provenance(settings, requested_judge_mode)

    logger.info(
        "Initializing Generation Benchmark: %d queries, execution_mode=%s, requested_judge_mode=%s",
        total_queries,
        execution_mode,
        requested_judge_mode,
    )

    detailed_records: list[dict[str, Any]] = []
    judge_fallback_count = 0
    judge_fallback_reasons: list[str] = []

    if execution_mode == "synthetic_smoke":
        data_source = "synthetic_mock"
        provenance["effective_embedding_provider"] = "synthetic_mock"
        provenance["effective_embedding_model"] = "synthetic_mock"
        provenance["effective_llm_provider"] = "synthetic_mock"
        provenance["effective_llm_model"] = "synthetic_mock"
        provenance["effective_reranker"] = "synthetic_mock"
        provenance["reranker_execution_verified"] = "not_applicable"
        provenance["reranker_degraded_reason"] = None
        provenance["fallback_used"] = False
        provenance["fallback_reason"] = None

        judge = RAGJudge(llm_provider=None, default_mode=requested_judge_mode)
        logger.info("Executing benchmark in synthetic_smoke mode (mock generation responses).")
        for q in dataset.queries:
            resp = generate_dry_run_response(q)
            res = await judge.evaluate_response(q, resp, mode=requested_judge_mode)
            detailed_records.append({"query": q, "response": resp, "judge": res})

    else:
        db_url = runtime.evaluation_database(execution_mode, settings)
        data_source = "live_pipeline"
        logger.info(
            "Executing benchmark in %s mode against live database and retrieval pipeline.",
            execution_mode,
        )
        try:
            from app.services.retrieval.generator import GroundedGenerator
            from app.services.retrieval.reranker import CrossEncoderReranker
            from app.services.retrieval.vector_search import VectorSearchService
        except Exception as exc:
            raise RuntimeError(
                f"Failed to import required live pipeline dependencies in {execution_mode} "
                f"mode: {exc}"
            ) from exc

        try:
            raw_embedding = runtime.embedding_for(execution_mode, settings)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize embedding provider in {execution_mode} mode: {exc}"
            ) from exc
        if raw_embedding is None:
            raise RuntimeError(f"Embedding provider returned None in {execution_mode} mode.")

        try:
            raw_llm = runtime.llm_for(execution_mode)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize LLM provider in {execution_mode} mode: {exc}"
            ) from exc
        if raw_llm is None:
            raise RuntimeError(f"LLM provider returned None in {execution_mode} mode.")

        embedding_provider, embedding_tracker = runtime.wrap_embedding_provider(raw_embedding)
        llm_provider, llm_tracker = runtime.wrap_llm_provider(raw_llm)

        enable_reranker = bool(settings.ENABLE_RERANKER) and execution_mode == "measured_local"
        try:
            reranker = CrossEncoderReranker() if enable_reranker else None
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize reranker in {execution_mode} mode: {exc}"
            ) from exc

        judge = RAGJudge(llm_provider=llm_provider, default_mode=requested_judge_mode)
        total_returned_chunks = 0
        all_chunks_scored = True

        async with runtime.evaluation_session(db_url) as session:
            search_service = VectorSearchService(
                session=session,
                embedding_provider=embedding_provider,
                llm_provider=llm_provider,
                reranker=reranker,
            )
            generator = GroundedGenerator(llm_provider=llm_provider)

            for q in dataset.queries:
                logger.info("Evaluating query [%s]: %s", q.id, q.query[:60])
                chunks = await search_service.search(
                    query=q.query,
                    top_k=top_k,
                    search_mode="hybrid",
                    resolve_parents=True,
                    enable_reranker=enable_reranker,
                    enable_query_rewrite=True,
                )
                total_returned_chunks += len(chunks)
                if any(c.rerank_score is None for c in chunks):
                    all_chunks_scored = False
                resp = await generator.generate(query=q.query, chunks=chunks)
                res = await judge.evaluate_response(q, resp, mode=requested_judge_mode)
                if requested_judge_mode == "llm" and res.reasoning.startswith(
                    JUDGE_FALLBACK_PREFIX
                ):
                    judge_fallback_count += 1
                    if res.reasoning not in judge_fallback_reasons:
                        judge_fallback_reasons.append(res.reasoning)
                detailed_records.append({"query": q, "response": resp, "judge": res})

        provenance["effective_embedding_provider"] = embedding_tracker.effective_provider
        provenance["effective_embedding_model"] = embedding_tracker.effective_model
        provenance["effective_llm_provider"] = llm_tracker.effective_provider
        provenance["effective_llm_model"] = llm_tracker.effective_model

        eff_reranker, reranker_verified, reranker_degraded = _evaluate_reranker_execution(
            reranker=reranker,
            total_returned_chunks=total_returned_chunks,
            all_chunks_scored=all_chunks_scored,
        )
        provenance["effective_reranker"] = eff_reranker
        provenance["reranker_execution_verified"] = reranker_verified
        provenance["reranker_degraded_reason"] = reranker_degraded

        all_fallback_reasons = [
            *embedding_tracker.fallback_reasons,
            *llm_tracker.fallback_reasons,
            *judge_fallback_reasons,
        ]
        if (
            embedding_tracker.fallback_used
            or llm_tracker.fallback_used
            or judge_fallback_count > 0
            or embedding_tracker.error_count
            or llm_tracker.error_count
        ):
            provenance["fallback_used"] = True
            provenance["fallback_reason"] = "; ".join(all_fallback_reasons)
        elif total_queries == 0:
            provenance["fallback_used"] = "unknown"
            provenance["fallback_reason"] = None
        else:
            provenance["fallback_used"] = False
            provenance["fallback_reason"] = None

    # Resolve effective judge mode, explicitly recording silent fallback
    if total_queries == 0:
        effective_judge_mode = "unknown"
    elif requested_judge_mode == "llm" and judge_fallback_count > 0:
        if judge_fallback_count == total_queries:
            effective_judge_mode = "deterministic_fallback"
        else:
            effective_judge_mode = "mixed_fallback"
    else:
        effective_judge_mode = requested_judge_mode

    provenance["effective_judge_mode"] = effective_judge_mode

    quality_gate_eligible, quality_gate_ineligible_reason = _evaluate_quality_gate(
        execution_mode=execution_mode,
        data_source=data_source,
        provenance=provenance,
    )

    # Group metrics by category
    summary_by_category: dict[str, dict[str, Any]] = {}
    for cat in DEFAULT_CATEGORIES:
        cat_items = [item for item in detailed_records if item["query"].category == cat]
        if cat_items:
            summary_by_category[cat] = {
                "count": len(cat_items),
                "metrics": compute_macro_averages(cat_items),
            }

    overall_metrics = compute_macro_averages(detailed_records)

    provenance.update(evidence_meta)
    audit = evidence_meta["evidence_audit"]
    if quality_gate_eligible and audit and audit["needs_review_ids"]:
        quality_gate_eligible = False
        quality_gate_ineligible_reason = "Unresolved or ambiguous evidence requires review."
    report_md = format_markdown_report(
        summary_by_category=summary_by_category,
        overall_summary=overall_metrics,
        dataset_path=dataset_path,
        judge_mode=effective_judge_mode,
        total_queries=total_queries,
        answerable_count=answerable_count,
        unanswerable_count=unanswerable_count,
        detailed_records=detailed_records,
        execution_mode=execution_mode,
        data_source=data_source,
        quality_gate_eligible=quality_gate_eligible,
        quality_gate_ineligible_reason=quality_gate_ineligible_reason,
        provenance=provenance,
    )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(report_md, encoding="utf-8")
    logger.info("Generation benchmark report written to: %s", out_file.resolve())

    payload: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_type": REPORT_TYPE,
        "execution_mode": execution_mode,
        "data_source": data_source,
        "quality_gate_eligible": quality_gate_eligible,
        "quality_gate_ineligible_reason": quality_gate_ineligible_reason,
        "dataset_path": dataset_path,
        "total_queries": total_queries,
        "answerable_count": answerable_count,
        "unanswerable_count": unanswerable_count,
        "provenance": provenance,
        "summary_by_category": summary_by_category,
        "overall_summary": overall_metrics,
    }

    if json_output_path:
        json_file = Path(json_output_path)
        json_file.parent.mkdir(parents=True, exist_ok=True)
        json_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        logger.info("Generation benchmark JSON report written to: %s", json_file.resolve())

    if enforce_quality_gate and not quality_gate_eligible:
        raise QualityGateError(
            f"Quality gate rejected run ({execution_mode}): {quality_gate_ineligible_reason}"
        )
    return payload, report_md


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for run_generation_eval."""
    parser = argparse.ArgumentParser(
        description="Run Generation and Hallucination Evaluation Suite with Hybrid LLM-as-a-Judge."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="evals/datasets/golden_v1.json",
        help="Path to GoldenDataset JSON file (default: evals/datasets/golden_v1.json)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=list(EXECUTION_MODES),
        default=None,
        help="Execution mode: 'synthetic_smoke', 'isolated_integration', or 'measured_local'",
    )
    parser.add_argument(
        "--judge-mode",
        type=str,
        choices=["llm", "deterministic"],
        default=None,
        help="Judge mode: 'llm' or 'deterministic' "
        "(default: 'deterministic' for synthetic_smoke/isolated_integration; "
        "'llm' for measured_local)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Alias for --mode synthetic_smoke (offline mock generation responses)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="evals/reports/generation_benchmark.md",
        help="Destination path for markdown report "
        "(default: evals/reports/generation_benchmark.md)",
    )
    parser.add_argument(
        "--json-output",
        type=str,
        default=None,
        help="Optional destination path for JSON benchmark report",
    )
    parser.add_argument(
        "--enforce-quality-gate",
        action="store_true",
        help="Exit non-zero if the benchmark run is not quality_gate_eligible",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Retrieval depth evaluated per query (default: 5)",
    )
    parser.add_argument("--manifest", help="Corpus manifest for resolving document aliases")
    args = parser.parse_args()
    resolve_execution_mode(mode=args.mode, dry_run=args.dry_run)
    return args


async def main() -> None:
    """Entry point for generation benchmark CLI."""
    setup_logging()
    args = parse_args()

    try:
        _, report_md = await run_generation_benchmark(
            dataset_path=args.dataset,
            manifest_path=args.manifest,
            judge_mode=args.judge_mode,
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

    print("\n" + report_md + "\n")


if __name__ == "__main__":
    runtime.disable_model_downloads()
    asyncio.run(main())
