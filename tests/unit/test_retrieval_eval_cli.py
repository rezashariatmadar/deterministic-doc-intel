"""Unit tests for the retrieval ablation runner CLI."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.core.exceptions import ProviderError
from app.schemas.query import RetrievedChunk
from app.services.providers.cloud_provider import OpenAIEmbeddingProvider
from app.services.providers.fallback import FallbackEmbeddingProvider
from app.services.providers.local_provider import LocalHttpEmbeddingProvider
from app.services.providers.pacer import AsyncRatePacer, PacedEmbeddingProvider
from app.services.retrieval.reranker import CrossEncoderReranker
from evals.run_retrieval_eval import (
    EXECUTION_MODES,
    REPORT_SCHEMA_VERSION,
    QualityGateError,
    format_markdown_report,
    load_dataset,
    main,
    resolve_execution_mode,
    run_evaluations,
)


def test_load_dataset() -> None:
    dataset = load_dataset("evals/datasets/golden_v1.json")
    assert len(dataset.queries) == 28
    assert sum(1 for q in dataset.queries if q.is_answerable) == 24


def test_format_markdown_report() -> None:
    results = {
        "dense": {
            "recall_at_3": 0.5,
            "recall_at_5": 0.6,
            "recall_at_10": 0.7,
            "precision_at_5": 0.2,
            "mrr_at_10": 0.5,
            "ndcg_at_5": 0.55,
        },
        "full_pipeline": {
            "recall_at_3": 0.8,
            "recall_at_5": 0.9,
            "recall_at_10": 0.95,
            "precision_at_5": 0.4,
            "mrr_at_10": 0.85,
            "ndcg_at_5": 0.82,
        },
    }
    report = format_markdown_report(
        results=results,
        dataset_path="evals/datasets/golden_v1.json",
        total_queries=28,
        answerable_count=24,
    )
    assert "# Retrieval Ablation Benchmark Report" in report
    assert "Dense Only (Flat)" in report
    assert "Full Pipeline" in report
    assert "0.5000" in report
    assert "0.8500" in report


@pytest.mark.asyncio
async def test_run_evaluations_dry_run(tmp_path: Path) -> None:
    out_file = tmp_path / "report.md"
    results, _report = await run_evaluations(
        dataset_path="evals/datasets/golden_v1.json",
        configs_to_run=["dense", "hybrid_flat"],
        dry_run=True,
        output_path=str(out_file),
        top_k=5,
    )
    assert "dense" in results
    assert "hybrid_flat" in results
    assert out_file.exists()
    content = out_file.read_text(encoding="utf-8")
    assert "Dense Only (Flat)" in content
    assert "Hybrid RRF (Flat)" in content


@pytest.mark.asyncio
async def test_dry_run_ablation_metrics_differentiated(tmp_path: Path) -> None:
    """Verify DryRunSearchService produces differentiated metrics across configurations."""
    out_file = tmp_path / "report_diff.md"
    results, _report = await run_evaluations(
        dataset_path="evals/datasets/golden_v1.json",
        configs_to_run=["all"],
        dry_run=True,
        output_path=str(out_file),
        top_k=10,
    )
    # 1. Dense and Sparse have distinct strengths and weaknesses
    assert results["dense"]["recall_at_3"] != results["sparse"]["recall_at_3"]

    # 2. Hybrid RRF significantly outperforms single dense or sparse modes
    assert results["hybrid_flat"]["recall_at_3"] > results["dense"]["recall_at_3"]
    assert results["hybrid_flat"]["recall_at_3"] > results["sparse"]["recall_at_3"]

    # 3. Hybrid flat multi-hop ranking requires K=5 to capture secondary documents
    assert results["hybrid_flat"]["recall_at_3"] < results["hybrid_flat"]["recall_at_5"]

    # 4. Reranker promotes multi-hop targets into top 3, boosting Recall@3
    assert (
        results["hybrid_hierarchical_rerank"]["recall_at_3"] > results["hybrid_flat"]["recall_at_3"]
    )

    # 5. Full pipeline achieves highest NDCG@5
    assert (
        results["full_pipeline"]["ndcg_at_5"] >= results["hybrid_hierarchical_rerank"]["ndcg_at_5"]
    )


@pytest.mark.asyncio
async def test_curated_dataset_load_and_dry_run(tmp_path: Path) -> None:
    """Verify the 65-query golden_curated dataset loads and passes dry-run ablation."""
    dataset = load_dataset("evals/datasets/golden_curated.json")
    assert len(dataset.queries) == 65
    assert sum(1 for q in dataset.queries if q.is_answerable) == 57
    out_file = tmp_path / "curated_ablation.md"
    results, _report = await run_evaluations(
        dataset_path="evals/datasets/golden_curated.json",
        configs_to_run=["all"],
        dry_run=True,
        output_path=str(out_file),
        top_k=10,
    )
    assert "full_pipeline" in results
    assert "**Quality Gate Eligible:** false" in _report
    assert "**Answerable Queries Evaluated:** 57" in _report


def test_format_markdown_report_marks_inactive_reranker() -> None:
    results = {
        "hybrid_hierarchical_rerank": {
            "recall_at_3": 0.6,
            "recall_at_5": 0.7,
            "recall_at_10": 0.8,
            "precision_at_5": 0.3,
            "mrr_at_10": 0.6,
            "ndcg_at_5": 0.6,
        },
        "full_pipeline": {
            "recall_at_3": 0.65,
            "recall_at_5": 0.75,
            "recall_at_10": 0.85,
            "precision_at_5": 0.32,
            "mrr_at_10": 0.65,
            "ndcg_at_5": 0.64,
        },
    }
    report = format_markdown_report(
        results=results,
        dataset_path="evals/datasets/golden_v1.json",
        total_queries=28,
        answerable_count=24,
        reranker_active=False,
        reranker_degraded_reason="No module named 'sentence_transformers'",
    )
    assert "**Reranker Active:** false" in report
    assert "Hybrid + Hierarchical + Reranker (inactive/RRF fallback)" in report
    assert "Reranker inactive/RRF fallback" in report
    assert "No module named 'sentence_transformers'" in report


def _make_mini_dataset(tmp_path: Path) -> Path:
    ds_path = tmp_path / "mini_golden.json"
    ds_path.write_text(
        json.dumps(
            {
                "version": "1.0",
                "queries": [
                    {
                        "id": "q1",
                        "query": "What is the annual revenue?",
                        "category": "single_hop_semantic",
                        "expected_documents": ["doc1.pdf"],
                        "expected_pages": [1],
                        "required_substrings": ["$10M"],
                        "ground_truth_answer": "The annual revenue is $10M.",
                        "is_answerable": True,
                    },
                    {
                        "id": "q2",
                        "query": "What is the secret password?",
                        "category": "unanswerable_adversarial",
                        "expected_documents": [],
                        "expected_pages": [],
                        "required_substrings": [],
                        "ground_truth_answer": "Not found in documents.",
                        "is_answerable": False,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return ds_path


def _make_chunk(*, rerank_score: float | None = None) -> RetrievedChunk:
    return RetrievedChunk(
        source_id=1,
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_title="doc1.pdf",
        page_start=1,
        page_end=1,
        section_path="Sec 1",
        element_type="text",
        text="The annual revenue is $10M.",
        contextualized_text="The annual revenue is $10M.",
        similarity_score=0.92,
        rerank_score=rerank_score,
    )


def _fake_settings(
    *,
    embedding_provider: str = "local",
    llm_provider: str = "local",
    enable_reranker: bool = True,
) -> SimpleNamespace:
    return SimpleNamespace(
        DATABASE_URL="postgresql+asyncpg://localhost:5432/rag_db",
        EMBEDDING_DIMENSION=4,
        LOCAL_EMBEDDING_BASE_URL=None,
        LOCAL_LLM_BASE_URL="http://localhost:11434/v1",
        EMBEDDING_FALLBACK_PROVIDERS="",
        LLM_FALLBACK_PROVIDERS="",
        EMBEDDING_PROVIDER=embedding_provider,
        EMBEDDING_MODEL="BAAI/bge-m3",
        OPENAI_EMBEDDING_MODEL="text-embedding-3-small",
        GEMINI_EMBEDDING_MODEL="gemini-embedding-001",
        LLM_PROVIDER=llm_provider,
        LOCAL_LLM_MODEL="mistral",
        OPENAI_LLM_MODEL="gpt-4o-mini",
        GEMINI_LLM_MODEL="gemini-2.5-flash",
        ENABLE_RERANKER=enable_reranker,
        RERANKER_MODEL="cross-encoder/ms-marco-MiniLM-L-6-v2",
    )


class _DummySessionCtx:
    async def __aenter__(self) -> object:
        return object()

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


def _patch_live_stack(
    monkeypatch: pytest.MonkeyPatch,
    *,
    settings: SimpleNamespace,
    embedding_provider: object,
    reranker: CrossEncoderReranker | None,
    returned_chunks: list[RetrievedChunk],
) -> None:
    import app.services.providers.factory as provider_factory
    import app.services.retrieval.reranker as reranker_mod
    import app.services.retrieval.vector_search as vector_search_mod
    import evals.run_retrieval_eval as eval_cli

    monkeypatch.setattr(eval_cli, "get_settings", lambda: settings)
    monkeypatch.setenv("TEST_DATABASE_URL", "postgresql+asyncpg://127.0.0.1:55555/eval")
    monkeypatch.delenv("EVAL_DATABASE_URL", raising=False)
    monkeypatch.setattr("evals.runtime.evaluation_session", lambda _: _DummySessionCtx())
    monkeypatch.setattr(provider_factory, "get_embedding_provider", lambda: embedding_provider)
    monkeypatch.setattr(provider_factory, "get_llm_provider", lambda: None)

    class _FakeRerankerFactory:
        def __new__(cls) -> CrossEncoderReranker:
            assert reranker is not None
            return reranker

    monkeypatch.setattr(reranker_mod, "CrossEncoderReranker", _FakeRerankerFactory)

    class _FakeVectorSearchService:
        def __init__(
            self,
            session: object,
            embedding_provider: object,
            llm_provider: object = None,
            reranker: object = None,
        ) -> None:
            self.embedding_provider = embedding_provider
            self.reranker = reranker

        async def search(self, query: str, **kwargs: object) -> list[RetrievedChunk]:
            await self.embedding_provider.embed_query(query)  # type: ignore[attr-defined]
            return list(returned_chunks)

    monkeypatch.setattr(vector_search_mod, "VectorSearchService", _FakeVectorSearchService)


def test_resolve_execution_mode_and_conflicts() -> None:
    assert EXECUTION_MODES == ("synthetic_smoke", "isolated_integration", "measured_local")
    assert resolve_execution_mode(mode=None, dry_run=False) == "measured_local"
    assert resolve_execution_mode(mode=None, dry_run=True) == "synthetic_smoke"
    assert resolve_execution_mode(mode="synthetic_smoke", dry_run=True) == "synthetic_smoke"
    assert resolve_execution_mode(mode="isolated_integration", dry_run=False) == (
        "isolated_integration"
    )
    with pytest.raises(ValueError, match="conflicts"):
        resolve_execution_mode(mode="measured_local", dry_run=True)
    with pytest.raises(ValueError, match="conflicts"):
        resolve_execution_mode(mode="isolated_integration", dry_run=True)
    with pytest.raises(ValueError, match="Invalid execution mode"):
        resolve_execution_mode(mode="invalid_mode", dry_run=False)


@pytest.mark.asyncio
async def test_synthetic_smoke_metadata_and_json_schema(tmp_path: Path) -> None:
    out_md = tmp_path / "smoke.md"
    out_json = tmp_path / "smoke.json"
    _results, report = await run_evaluations(
        dataset_path="evals/datasets/golden_v1.json",
        configs_to_run=["dense", "full_pipeline"],
        dry_run=True,
        output_path=str(out_md),
        json_output_path=str(out_json),
        top_k=10,
    )

    assert "**Execution Mode:** `synthetic_smoke`" in report
    assert "**Data Source:** `synthetic_mock`" in report
    assert "**Quality Gate Eligible:** false" in report
    assert "reference-derived synthetic mock search" in report
    assert "**Reranker Execution Verified:** not_applicable" in report

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    expected_keys = {
        "schema_version",
        "report_type",
        "execution_mode",
        "data_source",
        "quality_gate_eligible",
        "quality_gate_ineligible_reason",
        "dataset_path",
        "total_queries",
        "answerable_count",
        "unanswerable_count",
        "provenance",
        "results",
    }
    assert set(payload.keys()) == expected_keys
    assert payload["schema_version"] == REPORT_SCHEMA_VERSION
    assert payload["report_type"] == "retrieval_ablation"
    assert payload["execution_mode"] == "synthetic_smoke"
    assert payload["data_source"] == "synthetic_mock"
    assert payload["quality_gate_eligible"] is False
    assert payload["total_queries"] == 28
    assert payload["answerable_count"] == 24
    assert payload["unanswerable_count"] == 4
    prov = payload["provenance"]
    assert prov["effective_embedding_provider"] == "synthetic_mock"
    assert prov["effective_embedding_model"] == "synthetic_mock"
    assert prov["effective_llm_provider"] == "synthetic_mock"
    assert prov["effective_llm_model"] == "synthetic_mock"
    assert prov["effective_reranker"] == "synthetic_mock"
    assert prov["reranker_execution_verified"] == "not_applicable"
    assert prov["fallback_used"] is False
    assert prov["fallback_reason"] is None
    for cfg in ("dense", "full_pipeline"):
        for key in ("complete_evidence_at_5", "complete_evidence_at_10"):
            assert key in payload["results"][cfg]
            assert payload["results"][cfg][key] == _results[cfg].get(key)


@pytest.mark.asyncio
async def test_enforce_quality_gate_rejects_synthetic_smoke_even_with_high_recall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_md = tmp_path / "gate_smoke.md"
    out_json = tmp_path / "gate_smoke.json"
    with pytest.raises(QualityGateError, match="synthetic_smoke"):
        await run_evaluations(
            dataset_path="evals/datasets/golden_curated.json",
            configs_to_run=["full_pipeline"],
            mode="synthetic_smoke",
            output_path=str(out_md),
            json_output_path=str(out_json),
            enforce_quality_gate=True,
        )
    assert out_md.exists()
    assert out_json.exists()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_retrieval_eval.py",
            "--dataset",
            "evals/datasets/golden_curated.json",
            "--configs",
            "full_pipeline",
            "--dry-run",
            "--min-recall-at-5",
            "0.10",
            "--enforce-quality-gate",
            "--output",
            str(out_md),
            "--json-output",
            str(out_json),
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        await main()
    assert exc_info.value.code == 2
    stderr = capsys.readouterr().err
    assert "synthetic_smoke" in stderr
    assert "threshold" not in stderr.lower()


@pytest.mark.asyncio
async def test_enforce_quality_gate_rejects_isolated_integration_even_with_high_recall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds_path = _make_mini_dataset(tmp_path)
    out_md = tmp_path / "isolated.md"
    out_json = tmp_path / "isolated.json"

    emb = LocalHttpEmbeddingProvider(model_name="BAAI/bge-m3", dimension=3)

    async def _fake_embed_query(_self: LocalHttpEmbeddingProvider, _q: str) -> list[float]:
        return [0.1, 0.2, 0.3]

    monkeypatch.setattr(LocalHttpEmbeddingProvider, "embed_query", _fake_embed_query)
    reranker = CrossEncoderReranker(model_instance=object())
    monkeypatch.setattr(reranker, "check_availability", lambda: True)

    _patch_live_stack(
        monkeypatch,
        settings=_fake_settings(llm_provider="none", enable_reranker=True),
        embedding_provider=emb,
        reranker=reranker,
        returned_chunks=[_make_chunk(rerank_score=0.95)],
    )

    with pytest.raises(QualityGateError, match="isolated_integration"):
        await run_evaluations(
            dataset_path=str(ds_path),
            configs_to_run=["hybrid_hierarchical_rerank"],
            mode="isolated_integration",
            output_path=str(out_md),
            json_output_path=str(out_json),
            enforce_quality_gate=True,
        )
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["execution_mode"] == "isolated_integration"
    assert payload["quality_gate_eligible"] is False
    assert payload["results"]["hybrid_hierarchical_rerank"]["recall_at_5"] == 1.0
    assert "isolated integration" in payload["quality_gate_ineligible_reason"].lower()


def test_format_markdown_report_optional_complete_evidence_and_column_index() -> None:
    results = {
        "dense": {
            "recall_at_3": 0.5,
            "recall_at_5": 0.6,
            "recall_at_10": 0.7,
            "precision_at_5": 0.2,
            "mrr_at_10": 0.5,
            "ndcg_at_5": 0.55,
            "complete_evidence_at_5": 0.45,
            "complete_evidence_at_10": 0.65,
        },
        "full_pipeline": {
            "recall_at_3": 0.8,
            "recall_at_5": 0.9,
            "recall_at_10": 0.95,
            "precision_at_5": 0.4,
            "mrr_at_10": 0.85,
            "ndcg_at_5": 0.82,
        },
    }
    report = format_markdown_report(
        results=results,
        dataset_path="evals/datasets/golden_v1.json",
        total_queries=28,
        answerable_count=24,
    )
    table_lines = [line for line in report.splitlines() if line.startswith("|")]
    header_cols = [c.strip() for c in table_lines[0].strip("|").split("|")]
    assert header_cols[2] == "Recall@5"
    assert header_cols[-2:] == ["Complete@5", "Complete@10"]

    dense_cols = [c.strip() for c in table_lines[2].strip("|").split("|")]
    assert dense_cols[2] == "0.6000"
    assert dense_cols[-2:] == ["0.4500", "0.6500"]

    full_cols = [c.strip() for c in table_lines[3].strip("|").split("|")]
    assert full_cols[2] == "0.9000"
    assert full_cols[-2:] == ["unavailable", "unavailable"]
    assert "unavailable" in report


def test_format_markdown_report_defaults_unknown_metadata() -> None:
    results = {
        "dense": {
            "recall_at_3": 0.5,
            "recall_at_5": 0.6,
            "recall_at_10": 0.7,
            "precision_at_5": 0.2,
            "mrr_at_10": 0.5,
            "ndcg_at_5": 0.55,
        }
    }
    report = format_markdown_report(
        results=results,
        dataset_path="evals/datasets/golden_v1.json",
        total_queries=28,
        answerable_count=24,
    )
    assert "**Execution Mode:** `unknown`" in report
    assert "**Data Source:** `unknown`" in report
    assert "**Quality Gate Eligible:** unknown" in report
    assert "**Quality Gate Status / Reason:** unknown" in report
    assert "**Requested Embedding Provider:** `unknown`" in report
    assert "**Effective Embedding Provider:** `unknown`" in report
    assert "**Requested LLM Provider:** `unknown`" in report
    assert "**Effective LLM Provider:** `unknown`" in report
    assert "**Reranker Execution Verified:** unknown" in report
    assert "**Fallback Used:** unknown" in report
    assert "**Fallback Reason:** unknown" in report


@pytest.mark.asyncio
async def test_stale_reranker_is_active_not_trusted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds_path = _make_mini_dataset(tmp_path)
    emb = LocalHttpEmbeddingProvider(model_name="BAAI/bge-m3", dimension=3)

    async def _fake_embed_query(_self: LocalHttpEmbeddingProvider, _q: str) -> list[float]:
        return [0.1, 0.2, 0.3]

    monkeypatch.setattr(LocalHttpEmbeddingProvider, "embed_query", _fake_embed_query)

    # Case 1: _model is None while CrossEncoderReranker.is_active is misleadingly True
    unloaded_reranker = CrossEncoderReranker(model_instance=None)
    assert unloaded_reranker.is_active is True
    monkeypatch.setattr(unloaded_reranker, "check_availability", lambda: True)

    out_json_1 = tmp_path / "stale_unloaded.json"
    _patch_live_stack(
        monkeypatch,
        settings=_fake_settings(llm_provider="none", enable_reranker=True),
        embedding_provider=emb,
        reranker=unloaded_reranker,
        returned_chunks=[_make_chunk(rerank_score=0.95)],
    )
    await run_evaluations(
        dataset_path=str(ds_path),
        configs_to_run=["hybrid_hierarchical_rerank"],
        mode="measured_local",
        output_path=str(tmp_path / "stale_unloaded.md"),
        json_output_path=str(out_json_1),
    )
    payload_1 = json.loads(out_json_1.read_text(encoding="utf-8"))
    assert payload_1["provenance"]["reranker_execution_verified"] is False
    assert payload_1["provenance"]["reranker_degraded_reason"] == "reranker model not loaded"
    assert payload_1["quality_gate_eligible"] is False

    # Case 2: _model is loaded and is_active is True, but returned chunks have rerank_score=None
    loaded_reranker = CrossEncoderReranker(model_instance=object())
    assert loaded_reranker.is_active is True
    monkeypatch.setattr(loaded_reranker, "check_availability", lambda: True)

    out_json_2 = tmp_path / "stale_unscored.json"
    _patch_live_stack(
        monkeypatch,
        settings=_fake_settings(llm_provider="none", enable_reranker=True),
        embedding_provider=emb,
        reranker=loaded_reranker,
        returned_chunks=[_make_chunk(rerank_score=None)],
    )
    await run_evaluations(
        dataset_path=str(ds_path),
        configs_to_run=["hybrid_hierarchical_rerank"],
        mode="measured_local",
        output_path=str(tmp_path / "stale_unscored.md"),
        json_output_path=str(out_json_2),
    )
    payload_2 = json.loads(out_json_2.read_text(encoding="utf-8"))
    assert payload_2["provenance"]["reranker_execution_verified"] is False
    assert "no rerank_score" in payload_2["provenance"]["reranker_degraded_reason"]
    assert payload_2["quality_gate_eligible"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["isolated_integration", "measured_local"])
async def test_live_mode_dependency_failure_raises_explicitly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:

    ds_path = _make_mini_dataset(tmp_path)

    monkeypatch.setenv("TEST_DATABASE_URL", "postgresql+asyncpg://127.0.0.1:55555/eval")
    monkeypatch.delenv("EVAL_DATABASE_URL", raising=False)

    def _boom(*args: object) -> None:
        raise RuntimeError("embedding backend unavailable")

    monkeypatch.setattr("evals.runtime.embedding_for", _boom)

    with pytest.raises(RuntimeError, match=f"Failed to initialize dependencies for '{mode}'"):
        await run_evaluations(
            dataset_path=str(ds_path),
            configs_to_run=["dense"],
            mode=mode,
            output_path=str(tmp_path / f"{mode}.md"),
        )


@pytest.mark.asyncio
async def test_provider_fallback_tracking_marks_ineligible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds_path = _make_mini_dataset(tmp_path)
    out_md = tmp_path / "fallback.md"
    out_json = tmp_path / "fallback.json"

    primary = LocalHttpEmbeddingProvider(model_name="BAAI/bge-m3", dimension=3)
    secondary = OpenAIEmbeddingProvider(
        api_key="test-key",
        model_name="text-embedding-3-small",
        dimension=3,
    )

    async def _fail_local(_self: LocalHttpEmbeddingProvider, _q: str) -> list[float]:
        raise ProviderError("local embedding server down", provider="local", status_code=503)

    async def _serve_openai(_self: OpenAIEmbeddingProvider, _q: str) -> list[float]:
        return [0.1, 0.2, 0.3]

    monkeypatch.setattr(LocalHttpEmbeddingProvider, "embed_query", _fail_local)
    monkeypatch.setattr(OpenAIEmbeddingProvider, "embed_query", _serve_openai)

    paced_fallback = PacedEmbeddingProvider(
        inner=FallbackEmbeddingProvider([primary, secondary]),
        pacer=AsyncRatePacer(rpm=0),
    )

    _patch_live_stack(
        monkeypatch,
        settings=_fake_settings(llm_provider="none", enable_reranker=False),
        embedding_provider=paced_fallback,
        reranker=None,
        returned_chunks=[_make_chunk()],
    )

    await run_evaluations(
        dataset_path=str(ds_path),
        configs_to_run=["dense"],
        mode="measured_local",
        output_path=str(out_md),
        json_output_path=str(out_json),
    )

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    prov = payload["provenance"]
    assert prov["requested_embedding_provider"] == "local"
    assert prov["effective_embedding_provider"] == "openai"
    assert prov["effective_embedding_model"] == "text-embedding-3-small"
    assert prov["fallback_used"] is True
    assert "local embedding server down" in prov["fallback_reason"]
    assert payload["quality_gate_eligible"] is False
    assert "fallback" in payload["quality_gate_ineligible_reason"].lower()


@pytest.mark.asyncio
async def test_measured_local_verified_run_and_min_recall_threshold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ds_path = _make_mini_dataset(tmp_path)
    out_md = tmp_path / "measured.md"
    out_json = tmp_path / "measured.json"

    emb = LocalHttpEmbeddingProvider(model_name="BAAI/bge-m3", dimension=3)

    async def _fake_embed_query(_self: LocalHttpEmbeddingProvider, _q: str) -> list[float]:
        return [0.1, 0.2, 0.3]

    monkeypatch.setattr(LocalHttpEmbeddingProvider, "embed_query", _fake_embed_query)
    reranker = CrossEncoderReranker(model_instance=object())
    monkeypatch.setattr(reranker, "check_availability", lambda: True)

    _patch_live_stack(
        monkeypatch,
        settings=_fake_settings(llm_provider="none", enable_reranker=True),
        embedding_provider=emb,
        reranker=reranker,
        returned_chunks=[_make_chunk(rerank_score=0.91)],
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_retrieval_eval.py",
            "--dataset",
            str(ds_path),
            "--configs",
            "hybrid_hierarchical_rerank",
            "--mode",
            "measured_local",
            "--min-recall-at-5",
            "0.85",
            "--enforce-quality-gate",
            "--output",
            str(out_md),
            "--json-output",
            str(out_json),
        ],
    )
    await main()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["quality_gate_eligible"] is True
    assert payload["provenance"]["reranker_execution_verified"] is True
    assert payload["provenance"]["fallback_used"] is False
    assert payload["provenance"]["effective_embedding_provider"] == "local"
    assert payload["provenance"]["effective_llm_provider"] == "none"

    # Now verify threshold failure after eligibility passes
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_retrieval_eval.py",
            "--dataset",
            str(ds_path),
            "--configs",
            "hybrid_hierarchical_rerank",
            "--mode",
            "measured_local",
            "--min-recall-at-5",
            "1.01",
            "--enforce-quality-gate",
            "--output",
            str(out_md),
            "--json-output",
            str(out_json),
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        await main()
    assert exc_info.value.code == 2
    assert "Recall@5" in capsys.readouterr().err


def test_missing_and_zero_completeness_are_distinct() -> None:
    from evals.run_retrieval_eval import _normalize_results_for_json

    saved = _normalize_results_for_json({"old": {}, "new": {"complete_evidence_at_5": 0.0}})
    assert saved["old"]["complete_evidence_at_5"] is None
    assert saved["new"]["complete_evidence_at_5"] == 0.0


@pytest.mark.asyncio
async def test_manifest_report_preserves_unknowns(tmp_path: Path) -> None:
    from evals import metrics

    ds_path = _make_mini_dataset(tmp_path)
    manifest = tmp_path / "provided.json"
    manifest.write_text(json.dumps({"documents": [{"filename": "unrelated.pdf"}]}))
    out = tmp_path / "audit.json"
    _, report = await run_evaluations(
        dataset_path=str(ds_path),
        manifest_path=str(manifest),
        configs_to_run=["dense"],
        dry_run=True,
        json_output_path=str(out),
        output_path=str(tmp_path / "audit.md"),
    )
    payload = json.loads(out.read_text())
    assert payload["total_queries"] == 2
    meta = payload["provenance"]
    assert meta["manifest"] == "provided.json"
    if hasattr(metrics, "audit_query_evidence"):
        assert meta["evidence_audit"]["needs_review_ids"] == ["q1"]
        assert meta["evidence_audit"]["unresolved_reference_count"] == 1
        assert "Cases requiring review:** q1" in report
        assert payload["results"]["dense"]["complete_evidence_at_5"] == 0.0
    else:
        assert meta["evidence_audit"] is None
        assert "Evidence audit:** unavailable" in report


@pytest.mark.asyncio
async def test_one_scored_query_cannot_mask_later_fallback() -> None:
    from evals.run_retrieval_eval import (
        _evaluate_reranker_execution,
        _RerankerObservingSearchProxy,
    )

    class Search:
        async def search(
            self, *, enable_reranker: bool, score: float | None
        ) -> list[RetrievedChunk]:
            return [_make_chunk(rerank_score=score)]

    model = CrossEncoderReranker(model_instance=object())
    proxy = _RerankerObservingSearchProxy(Search(), model)
    await proxy.search(enable_reranker=True, score=0.9)
    await proxy.search(enable_reranker=True, score=None)
    assert (
        _evaluate_reranker_execution(
            reranker=model, rerank_requested=True, rerank_config_selected=True, observer=proxy
        )
        is False
    )


@pytest.mark.asyncio
async def test_disabling_reranker_overrides_search_service_defaults() -> None:
    from evals.run_retrieval_eval import _RerankerObservingSearchProxy

    class Search:
        async def search(self, *, enable_reranker: bool) -> list[RetrievedChunk]:
            assert enable_reranker is False
            return []

    await _RerankerObservingSearchProxy(Search(), None).search(enable_reranker=True)


@pytest.mark.asyncio
async def test_real_transformer_raw_fallback_is_reported() -> None:
    from app.services.retrieval.query_transformer import QueryTransformer
    from evals.runtime import IntegrationLLM, wrap_llm_provider

    provider, tracker = wrap_llm_provider(IntegrationLLM())
    result = await QueryTransformer(provider).transform("Sales this year?")
    assert result.semantic_query == "Sales this year?"
    assert tracker.fallback_used and "raw-query" in tracker.fallback_reasons[0]
