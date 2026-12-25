"""Unit tests for the generation & hallucination benchmark runner CLI."""

import json
from collections.abc import AsyncGenerator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pytest

from app.core.exceptions import ProviderError
from app.schemas.query import RetrievedChunk
from app.services.providers.cloud_provider import OpenAILLMProvider
from app.services.providers.fallback import FallbackLLMProvider
from app.services.providers.local_provider import LocalHttpEmbeddingProvider, LocalHttpLLMProvider
from app.services.providers.pacer import AsyncRatePacer, PacedLLMProvider
from app.services.retrieval.reranker import CrossEncoderReranker
from evals.judge import JudgeResult
from evals.run_generation_eval import (
    REPORT_SCHEMA_VERSION,
    compute_macro_averages,
    format_markdown_report,
    generate_dry_run_response,
    load_dataset,
    main,
    parse_args,
    resolve_execution_mode,
    run_generation_benchmark,
)
from evals.schemas import GoldenDataset, GoldenQuery

EXPECTED_JSON_KEYS = {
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
    "summary_by_category",
    "overall_summary",
}


class _FakeLocalEmbeddingProvider(LocalHttpEmbeddingProvider):
    def __init__(self, model_name: str = "BAAI/bge-m3", dimension: int = 4) -> None:
        super().__init__(model_name=model_name, dimension=dimension)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * self.dimension for _ in texts]

    async def embed_query(self, query: str) -> list[float]:
        return [0.1] * self.dimension


class _FakeLocalLLMProvider(LocalHttpLLMProvider):
    def __init__(
        self,
        model_name: str = "mistral",
        judge_payload: str | None = None,
        fail_with: Exception | None = None,
    ) -> None:
        super().__init__(model_name=model_name)
        self.judge_payload = judge_payload or json.dumps(
            {
                "faithfulness": 0.9,
                "answer_relevance": 0.9,
                "ground_truth_correctness": 0.9,
                "reasoning": "Grounded in retrieved context.",
            }
        )
        self.fail_with = fail_with

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        if self.fail_with is not None:
            raise self.fail_with
        if system_prompt and "evaluation judge" in system_prompt.lower():
            return self.judge_payload
        return "Sample answer. [1]"

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> AsyncGenerator[str, None]:
        yield await self.generate(prompt, system_prompt, temperature)


class _FakeOpenAILLMProvider(OpenAILLMProvider):
    def __init__(self, model_name: str = "gpt-4o-mini") -> None:
        super().__init__(model_name=model_name, api_key="dummy")

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        if system_prompt and "evaluation judge" in system_prompt.lower():
            return json.dumps(
                {
                    "faithfulness": 0.85,
                    "answer_relevance": 0.85,
                    "ground_truth_correctness": 0.85,
                    "reasoning": "Evaluated via failover.",
                }
            )
        return "Failover answer. [1]"

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> AsyncGenerator[str, None]:
        yield await self.generate(prompt, system_prompt, temperature)


class _FakeSessionContext:
    async def __aenter__(self) -> object:
        return object()

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


def _write_tiny_dataset(tmp_path: Path, count: int = 2) -> Path:
    queries = [
        {
            "id": f"q{idx:02d}",
            "category": "exact_keyword",
            "query": f"What is metric {idx}?",
            "ground_truth_answer": f"Metric {idx} is 42.",
            "is_answerable": True,
            "expected_documents": ["Doc.pdf"],
            "expected_pages": [1],
        }
        for idx in range(1, count + 1)
    ]
    dataset_file = tmp_path / "tiny_golden.json"
    dataset_file.write_text(
        json.dumps({"version": "test", "description": "tiny", "queries": queries}),
        encoding="utf-8",
    )
    return dataset_file


def _local_settings(enable_reranker: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        DATABASE_URL="postgresql+asyncpg://localhost:5432/rag_db",
        EMBEDDING_DIMENSION=4,
        LOCAL_EMBEDDING_BASE_URL=None,
        LOCAL_LLM_BASE_URL="http://localhost:11434/v1",
        EMBEDDING_FALLBACK_PROVIDERS="",
        LLM_FALLBACK_PROVIDERS="",
        EMBEDDING_PROVIDER="local",
        EMBEDDING_MODEL="BAAI/bge-m3",
        OPENAI_EMBEDDING_MODEL="text-embedding-3-small",
        GEMINI_EMBEDDING_MODEL="gemini-embedding-001",
        LLM_PROVIDER="local",
        LOCAL_LLM_MODEL="mistral",
        OPENAI_LLM_MODEL="gpt-4o-mini",
        GEMINI_LLM_MODEL="gemini-2.5-flash",
        GEMINI_API_KEY="",
        OPENAI_API_KEY="",
        ENABLE_RERANKER=enable_reranker,
        RERANKER_MODEL="cross-encoder/ms-marco-MiniLM-L-6-v2",
        RERANKER_TIMEOUT_MS=500,
    )


def _make_chunk(rerank_score: float | None) -> RetrievedChunk:
    return RetrievedChunk(
        source_id=1,
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_title="Doc.pdf",
        page_start=1,
        page_end=1,
        section_path="Main",
        element_type="prose",
        text="Metric 1 is 42.",
        contextualized_text="Metric 1 is 42.",
        similarity_score=0.9,
        rerank_score=rerank_score,
    )


def _patch_live_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    *,
    settings: SimpleNamespace,
    embedding_provider: object,
    llm_provider: object,
    reranker_factory: object,
    chunks_to_return: list[RetrievedChunk],
) -> None:
    monkeypatch.setattr("evals.run_generation_eval.get_settings", lambda: settings)
    monkeypatch.setenv("TEST_DATABASE_URL", "postgresql+asyncpg://127.0.0.1:55555/eval")
    monkeypatch.delenv("EVAL_DATABASE_URL", raising=False)
    monkeypatch.setattr("evals.runtime.evaluation_session", lambda _: _FakeSessionContext())
    monkeypatch.setattr(
        "app.services.providers.factory.get_embedding_provider",
        lambda: embedding_provider,
    )
    monkeypatch.setattr(
        "app.services.providers.factory.get_llm_provider",
        lambda: llm_provider,
    )
    monkeypatch.setattr("app.services.retrieval.reranker.CrossEncoderReranker", reranker_factory)

    class _FakeSearchService:
        def __init__(self, **kwargs: object) -> None:
            self.embedding_provider = kwargs["embedding_provider"]
            self.llm_provider = kwargs["llm_provider"]

        async def search(self, **kwargs: object) -> list[RetrievedChunk]:
            await self.embedding_provider.embed_query(str(kwargs["query"]))  # type: ignore[union-attr]
            return list(chunks_to_return)

    monkeypatch.setattr(
        "app.services.retrieval.vector_search.VectorSearchService",
        _FakeSearchService,
    )


def test_load_dataset() -> None:
    dataset = load_dataset("evals/datasets/golden_v1.json")
    assert isinstance(dataset, GoldenDataset)
    assert len(dataset.queries) == 28
    assert sum(1 for q in dataset.queries if q.is_answerable) == 24
    assert sum(1 for q in dataset.queries if not q.is_answerable) == 4


def test_generate_dry_run_response() -> None:
    answerable_q = GoldenQuery(
        id="q01",
        category="exact_keyword",
        query="What were the liabilities?",
        ground_truth_answer="Liabilities were $5,985 million.",
        is_answerable=True,
    )
    resp_ans = generate_dry_run_response(answerable_q)
    assert resp_ans.is_answerable is True
    assert "5,985" in resp_ans.answer
    assert "[1]" in resp_ans.answer
    assert len(resp_ans.citations) == 1
    assert len(resp_ans.sources) == 1

    unanswerable_q = GoldenQuery(
        id="q25",
        category="unanswerable_adversarial",
        query="What is out-of-corpus data?",
        ground_truth_answer="The provided documents do not contain information.",
        is_answerable=False,
    )
    resp_unans = generate_dry_run_response(unanswerable_q)
    assert resp_unans.is_answerable is False
    assert "do not contain sufficient information" in resp_unans.answer
    assert len(resp_unans.citations) == 0


def test_compute_macro_averages() -> None:
    records = [
        {
            "judge": JudgeResult(
                faithfulness=1.0,
                answer_relevance=0.8,
                ground_truth_correctness=0.9,
                citation_precision=1.0,
                abstention_accuracy=1.0,
                reasoning="test",
            )
        },
        {
            "judge": JudgeResult(
                faithfulness=0.8,
                answer_relevance=1.0,
                ground_truth_correctness=0.7,
                citation_precision=0.5,
                abstention_accuracy=1.0,
                reasoning="test",
            )
        },
    ]
    avg = compute_macro_averages(records)
    assert avg["faithfulness"] == 0.9
    assert avg["answer_relevance"] == 0.9
    assert avg["ground_truth_correctness"] == 0.8
    assert avg["citation_precision"] == 0.75
    assert avg["abstention_accuracy"] == 1.0


def test_format_markdown_report() -> None:
    summary_by_cat = {
        "exact_keyword": {
            "count": 6,
            "metrics": {
                "faithfulness": 0.95,
                "answer_relevance": 0.92,
                "ground_truth_correctness": 0.90,
                "citation_precision": 1.0,
                "abstention_accuracy": 1.0,
            },
        }
    }
    overall = {
        "faithfulness": 0.95,
        "answer_relevance": 0.92,
        "ground_truth_correctness": 0.90,
        "citation_precision": 1.0,
        "abstention_accuracy": 1.0,
    }
    query = GoldenQuery(
        id="q01",
        category="exact_keyword",
        query="Sample question?",
        ground_truth_answer="Sample answer.",
        is_answerable=True,
    )
    response = generate_dry_run_response(query)
    judge = JudgeResult(
        faithfulness=0.95,
        answer_relevance=0.92,
        ground_truth_correctness=0.90,
        citation_precision=1.0,
        abstention_accuracy=1.0,
        reasoning="Good answer",
    )
    detailed = [{"query": query, "response": response, "judge": judge}]

    report = format_markdown_report(
        summary_by_category=summary_by_cat,
        overall_summary=overall,
        dataset_path="evals/datasets/golden_v1.json",
        judge_mode="deterministic",
        total_queries=28,
        answerable_count=24,
        unanswerable_count=4,
        detailed_records=detailed,
    )

    assert "# Generation & Hallucination Benchmark Report" in report
    assert "**Judge Mode:** `deterministic`" in report
    assert "Exact Keyword" in report
    assert "Overall Macro Average" in report
    assert "`q01`" in report
    # Direct callers without provenance metadata must leave fields as unknown.
    assert "**Execution Mode:** `unknown`" in report
    assert "**Data Source:** `unknown`" in report
    assert "**Quality Gate Eligible:** `unknown`" in report
    assert "**Requested Embedding Provider:** `unknown`" in report
    assert "**Effective Embedding Provider:** `unknown`" in report
    assert "**Requested LLM Provider:** `unknown`" in report
    assert "**Effective LLM Provider:** `unknown`" in report
    assert "**Reranker Execution Verified:** `unknown`" in report
    assert "**Fallback Used:** `unknown`" in report


def test_parse_args() -> None:
    test_args = [
        "run_generation_eval.py",
        "--dataset",
        "custom_dataset.json",
        "--judge-mode",
        "deterministic",
        "--dry-run",
        "--output",
        "custom_report.md",
        "--top-k",
        "8",
    ]
    with patch("sys.argv", test_args):
        args = parse_args()
        assert args.dataset == "custom_dataset.json"
        assert args.judge_mode == "deterministic"
        assert args.dry_run is True
        assert args.output == "custom_report.md"
        assert args.top_k == 8
        assert args.mode is None
        assert args.json_output is None
        assert args.enforce_quality_gate is False


def test_parse_args_modes_and_conflicts() -> None:
    with patch(
        "sys.argv",
        [
            "run_generation_eval.py",
            "--mode",
            "measured_local",
            "--json-output",
            "report.json",
            "--enforce-quality-gate",
        ],
    ):
        args = parse_args()
        assert args.mode == "measured_local"
        assert args.json_output == "report.json"
        assert args.enforce_quality_gate is True

    with (
        patch(
            "sys.argv",
            ["run_generation_eval.py", "--dry-run", "--mode", "measured_local"],
        ),
        pytest.raises(ValueError, match="conflicts"),
    ):
        parse_args()

    with (
        patch(
            "sys.argv",
            ["run_generation_eval.py", "--dry-run", "--mode", "isolated_integration"],
        ),
        pytest.raises(ValueError, match="conflicts"),
    ):
        parse_args()

    assert resolve_execution_mode(mode=None, dry_run=True) == "synthetic_smoke"
    assert resolve_execution_mode(mode="synthetic_smoke", dry_run=True) == "synthetic_smoke"
    assert resolve_execution_mode(mode=None, dry_run=False) == "measured_local"
    assert resolve_execution_mode(mode="isolated_integration", dry_run=False) == (
        "isolated_integration"
    )
    with pytest.raises(ValueError, match="Invalid execution mode"):
        resolve_execution_mode(mode="bogus_mode", dry_run=False)


@pytest.mark.asyncio
async def test_run_generation_benchmark_dry_run(tmp_path: Path) -> None:
    out_file = tmp_path / "gen_report.md"
    json_file = tmp_path / "gen_report.json"
    payload, report_md = await run_generation_benchmark(
        dataset_path="evals/datasets/golden_v1.json",
        judge_mode="deterministic",
        dry_run=True,
        output_path=str(out_file),
        top_k=5,
        json_output_path=str(json_file),
    )

    assert payload["total_queries"] == 28
    assert payload["answerable_count"] == 24
    assert payload["unanswerable_count"] == 4
    assert payload["execution_mode"] == "synthetic_smoke"
    assert payload["data_source"] == "synthetic_mock"
    assert payload["quality_gate_eligible"] is False
    assert "synthetic mock" in payload["quality_gate_ineligible_reason"].lower()
    prov = payload["provenance"]
    assert prov["effective_embedding_provider"] == "synthetic_mock"
    assert prov["effective_embedding_model"] == "synthetic_mock"
    assert prov["effective_llm_provider"] == "synthetic_mock"
    assert prov["effective_llm_model"] == "synthetic_mock"
    assert prov["effective_reranker"] == "synthetic_mock"
    assert prov["reranker_execution_verified"] == "not_applicable"
    assert prov["reranker_execution_verified"] is not True
    assert prov["fallback_used"] is False
    assert prov["fallback_reason"] is None

    # Check overall metrics
    overall = payload["overall_summary"]
    assert overall["faithfulness"] >= 0.8
    assert overall["answer_relevance"] >= 0.8
    assert overall["ground_truth_correctness"] >= 0.8
    assert overall["citation_precision"] >= 0.9
    assert overall["abstention_accuracy"] == 1.0

    # Check markdown output file
    assert out_file.exists()
    content = out_file.read_text(encoding="utf-8")
    assert "# Generation & Hallucination Benchmark Report" in content
    assert "Unanswerable Adversarial" in content
    assert "**Execution Mode:** `synthetic_smoke`" in content
    assert "**Data Source:** `synthetic_mock`" in content
    assert "**Quality Gate Eligible:** `false`" in content
    assert report_md == content

    # Check JSON output schema matches exact keys and values
    assert json_file.exists()
    parsed_json = json.loads(json_file.read_text(encoding="utf-8"))
    assert set(parsed_json.keys()) == EXPECTED_JSON_KEYS
    assert parsed_json["schema_version"] == REPORT_SCHEMA_VERSION
    assert parsed_json["report_type"] == "generation_benchmark"
    assert parsed_json["execution_mode"] == "synthetic_smoke"
    assert parsed_json["data_source"] == "synthetic_mock"
    assert parsed_json["quality_gate_eligible"] is False
    assert parsed_json["total_queries"] == 28


@pytest.mark.asyncio
async def test_dry_run_defaults_to_deterministic_even_with_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify dry-run does not invoke live LLM Judge when judge_mode is omitted."""
    monkeypatch.setattr(
        "evals.run_generation_eval.get_settings",
        lambda: SimpleNamespace(
            GEMINI_API_KEY="fake-key",
            OPENAI_API_KEY="",
            LLM_PROVIDER="gemini",
        ),
    )
    out_file = tmp_path / "curated_gen_report.md"
    payload, report = await run_generation_benchmark(
        dataset_path="evals/datasets/golden_curated.json",
        judge_mode=None,
        dry_run=True,
        output_path=str(out_file),
        top_k=5,
    )
    assert "**Judge Mode:** `deterministic`" in report
    assert payload["total_queries"] == 65
    assert payload["answerable_count"] == 57
    assert payload["unanswerable_count"] == 8
    assert payload["provenance"]["requested_llm_provider"] == "gemini"
    assert payload["provenance"]["requested_embedding_provider"] == "unknown"


@pytest.mark.asyncio
async def test_enforce_quality_gate_rejects_synthetic_smoke_and_isolated_integration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset = _write_tiny_dataset(tmp_path, count=1)
    out_md = tmp_path / "smoke.md"

    with (
        patch(
            "sys.argv",
            [
                "run_generation_eval.py",
                "--dataset",
                str(dataset),
                "--mode",
                "synthetic_smoke",
                "--output",
                str(out_md),
                "--enforce-quality-gate",
            ],
        ),
        pytest.raises(SystemExit) as exc_info,
    ):
        await main()
    assert exc_info.value.code == 2
    assert "synthetic_smoke" in capsys.readouterr().err

    settings = _local_settings(enable_reranker=True)
    reranker = CrossEncoderReranker(model_name=settings.RERANKER_MODEL, model_instance=object())
    _patch_live_pipeline(
        monkeypatch,
        settings=settings,
        embedding_provider=_FakeLocalEmbeddingProvider(),
        llm_provider=_FakeLocalLLMProvider(),
        reranker_factory=lambda: reranker,
        chunks_to_return=[_make_chunk(rerank_score=0.85)],
    )

    out_iso = tmp_path / "isolated.md"
    with (
        patch(
            "sys.argv",
            [
                "run_generation_eval.py",
                "--dataset",
                str(dataset),
                "--mode",
                "isolated_integration",
                "--output",
                str(out_iso),
                "--enforce-quality-gate",
            ],
        ),
        pytest.raises(SystemExit) as exc_iso,
    ):
        await main()
    assert exc_iso.value.code == 2
    assert "isolated_integration" in capsys.readouterr().err
    iso_report = out_iso.read_text(encoding="utf-8")
    assert "**Execution Mode:** `isolated_integration`" in iso_report
    assert "**Judge Mode:** `deterministic`" in iso_report
    assert "**Quality Gate Eligible:** `false`" in iso_report


@pytest.mark.asyncio
async def test_measured_local_verified_execution_is_eligible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _write_tiny_dataset(tmp_path, count=2)
    settings = _local_settings(enable_reranker=True)
    reranker = CrossEncoderReranker(model_name=settings.RERANKER_MODEL, model_instance=object())
    _patch_live_pipeline(
        monkeypatch,
        settings=settings,
        embedding_provider=_FakeLocalEmbeddingProvider(),
        llm_provider=_FakeLocalLLMProvider(),
        reranker_factory=lambda: reranker,
        chunks_to_return=[_make_chunk(rerank_score=0.88)],
    )

    payload, _report = await run_generation_benchmark(
        dataset_path=str(dataset),
        mode="measured_local",
        output_path=str(tmp_path / "measured.md"),
    )
    assert payload["execution_mode"] == "measured_local"
    assert payload["quality_gate_eligible"] is True
    assert payload["quality_gate_ineligible_reason"] is None
    prov = payload["provenance"]
    assert prov["effective_embedding_provider"] == "local"
    assert prov["effective_llm_provider"] == "local"
    assert prov["effective_judge_mode"] == "llm"
    assert prov["reranker_execution_verified"] is True
    assert prov["fallback_used"] is False


@pytest.mark.asyncio
async def test_silent_rag_judge_fallback_all_and_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _write_tiny_dataset(tmp_path, count=2)
    settings = _local_settings(enable_reranker=False)
    _patch_live_pipeline(
        monkeypatch,
        settings=settings,
        embedding_provider=_FakeLocalEmbeddingProvider(),
        llm_provider=_FakeLocalLLMProvider(judge_payload="not-valid-json"),
        reranker_factory=lambda: None,
        chunks_to_return=[_make_chunk(rerank_score=None)],
    )

    payload_all, report_all = await run_generation_benchmark(
        dataset_path=str(dataset),
        mode="measured_local",
        output_path=str(tmp_path / "all_fallback.md"),
    )
    assert payload_all["quality_gate_eligible"] is False
    assert payload_all["provenance"]["effective_judge_mode"] == "deterministic_fallback"
    assert payload_all["provenance"]["fallback_used"] is True
    assert "Fallback to deterministic judge:" in payload_all["provenance"]["fallback_reason"]
    assert "**Judge Mode:** `deterministic_fallback`" in report_all

    # Partial fallback: first item valid JSON, second item triggers judge fallback
    calls = {"judge": 0}

    class _PartialFallbackJudgeLLM(_FakeLocalLLMProvider):
        async def generate(
            self,
            prompt: str,
            system_prompt: str | None = None,
            temperature: float = 0.0,
        ) -> str:
            if system_prompt and "evaluation judge" in system_prompt.lower():
                calls["judge"] += 1
                if calls["judge"] == 1:
                    return self.judge_payload
                return "malformed json"
            return "Sample answer. [1]"

    _patch_live_pipeline(
        monkeypatch,
        settings=settings,
        embedding_provider=_FakeLocalEmbeddingProvider(),
        llm_provider=_PartialFallbackJudgeLLM(),
        reranker_factory=lambda: None,
        chunks_to_return=[_make_chunk(rerank_score=None)],
    )
    payload_partial, _ = await run_generation_benchmark(
        dataset_path=str(dataset),
        mode="measured_local",
        output_path=str(tmp_path / "partial_fallback.md"),
    )
    assert payload_partial["quality_gate_eligible"] is False
    assert payload_partial["provenance"]["effective_judge_mode"] == "mixed_fallback"
    assert payload_partial["provenance"]["fallback_used"] is True


@pytest.mark.asyncio
async def test_stale_reranker_is_active_not_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _write_tiny_dataset(tmp_path, count=1)
    settings = _local_settings(enable_reranker=True)

    # _model is None even though CrossEncoderReranker.is_active is True.
    stale_reranker = CrossEncoderReranker(model_name=settings.RERANKER_MODEL, model_instance=None)
    assert stale_reranker.is_active is True
    assert stale_reranker._model is None

    _patch_live_pipeline(
        monkeypatch,
        settings=settings,
        embedding_provider=_FakeLocalEmbeddingProvider(),
        llm_provider=_FakeLocalLLMProvider(),
        reranker_factory=lambda: stale_reranker,
        chunks_to_return=[_make_chunk(rerank_score=0.9)],
    )
    payload_unloaded, _ = await run_generation_benchmark(
        dataset_path=str(dataset),
        mode="measured_local",
        output_path=str(tmp_path / "stale_unloaded.md"),
    )
    assert payload_unloaded["provenance"]["reranker_execution_verified"] is False
    assert payload_unloaded["quality_gate_eligible"] is False

    # Model loaded, but returned chunks carry no rerank_score.
    loaded_reranker = CrossEncoderReranker(
        model_name=settings.RERANKER_MODEL, model_instance=object()
    )
    _patch_live_pipeline(
        monkeypatch,
        settings=settings,
        embedding_provider=_FakeLocalEmbeddingProvider(),
        llm_provider=_FakeLocalLLMProvider(),
        reranker_factory=lambda: loaded_reranker,
        chunks_to_return=[_make_chunk(rerank_score=None)],
    )
    payload_no_score, _ = await run_generation_benchmark(
        dataset_path=str(dataset),
        mode="measured_local",
        output_path=str(tmp_path / "stale_noscore.md"),
    )
    assert payload_no_score["provenance"]["reranker_execution_verified"] is False
    assert payload_no_score["quality_gate_eligible"] is False

    # Zero chunks returned -> unknown (never True).
    _patch_live_pipeline(
        monkeypatch,
        settings=settings,
        embedding_provider=_FakeLocalEmbeddingProvider(),
        llm_provider=_FakeLocalLLMProvider(),
        reranker_factory=lambda: loaded_reranker,
        chunks_to_return=[],
    )
    payload_empty, _ = await run_generation_benchmark(
        dataset_path=str(dataset),
        mode="measured_local",
        output_path=str(tmp_path / "stale_empty.md"),
    )
    assert payload_empty["provenance"]["reranker_execution_verified"] == "unknown"
    assert payload_empty["quality_gate_eligible"] is False


@pytest.mark.asyncio
async def test_live_mode_provider_failover_detected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _write_tiny_dataset(tmp_path, count=1)
    settings = _local_settings(enable_reranker=False)

    failing_local = _FakeLocalLLMProvider(
        fail_with=ProviderError("local down", provider="local", status_code=503)
    )
    paced_fallback = PacedLLMProvider(
        inner=FallbackLLMProvider([failing_local, _FakeOpenAILLMProvider()]),
        pacer=AsyncRatePacer(rpm=0),
    )
    _patch_live_pipeline(
        monkeypatch,
        settings=settings,
        embedding_provider=_FakeLocalEmbeddingProvider(),
        llm_provider=paced_fallback,
        reranker_factory=lambda: None,
        chunks_to_return=[_make_chunk(rerank_score=None)],
    )

    payload, _ = await run_generation_benchmark(
        dataset_path=str(dataset),
        mode="measured_local",
        output_path=str(tmp_path / "failover.md"),
    )
    prov = payload["provenance"]
    assert prov["requested_llm_provider"] == "local"
    assert prov["effective_llm_provider"] == "openai"
    assert prov["effective_llm_model"] == "gpt-4o-mini"
    assert prov["fallback_used"] is True
    assert "failover" in prov["fallback_reason"].lower()
    assert payload["quality_gate_eligible"] is False


@pytest.mark.asyncio
async def test_live_modes_raise_on_dependency_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _write_tiny_dataset(tmp_path, count=1)
    monkeypatch.setattr(
        "evals.run_generation_eval.get_settings",
        lambda: _local_settings(enable_reranker=False),
    )

    monkeypatch.setenv("TEST_DATABASE_URL", "postgresql+asyncpg://127.0.0.1:55555/eval")
    monkeypatch.delenv("EVAL_DATABASE_URL", raising=False)

    def _boom(*args: object) -> None:
        raise ConnectionError("provider unavailable")

    monkeypatch.setattr("evals.runtime.embedding_for", _boom)
    monkeypatch.setattr(
        "app.services.providers.factory.get_llm_provider",
        lambda: _FakeLocalLLMProvider(),
    )

    for exec_mode in ("isolated_integration", "measured_local"):
        with pytest.raises(RuntimeError, match="Failed to initialize embedding provider"):
            await run_generation_benchmark(
                dataset_path=str(dataset),
                mode=exec_mode,
                output_path=str(tmp_path / f"{exec_mode}.md"),
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["isolated_integration", "measured_local"])
@pytest.mark.parametrize("runner", ["retrieval", "generation"])
@pytest.mark.parametrize("problem", ["missing_db", "shared_db", "cloud", "remote_url", "fallback"])
async def test_refuse_unsafe_evaluation_before_provider_or_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, runner: str, problem: str
) -> None:
    from app.core.config import Settings
    from evals import run_generation_eval, run_retrieval_eval

    settings = Settings(_env_file=None, ENABLE_RERANKER=False)
    monkeypatch.delenv("EVAL_DATABASE_URL", raising=False)
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    if problem != "missing_db":
        monkeypatch.setenv("TEST_DATABASE_URL", "postgresql+asyncpg://localhost:55555/eval")
    if problem == "shared_db":
        monkeypatch.setenv("TEST_DATABASE_URL", settings.DATABASE_URL)
    elif problem == "cloud":
        settings.EMBEDDING_PROVIDER = "gemini"
    elif problem == "remote_url":
        settings.LOCAL_LLM_BASE_URL = "https://outside.invalid/v1"
    elif problem == "fallback":
        settings.LLM_FALLBACK_PROVIDERS = "gemini"
    monkeypatch.setattr(run_generation_eval, "get_settings", lambda: settings)
    monkeypatch.setattr(run_retrieval_eval, "get_settings", lambda: settings)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("Unsafe evaluation reached a provider or database")

    monkeypatch.setattr("app.services.providers.factory.get_embedding_provider", forbidden)
    monkeypatch.setattr("app.services.providers.factory.get_llm_provider", forbidden)
    monkeypatch.setattr("sqlalchemy.ext.asyncio.create_async_engine", forbidden)
    fn = run_generation_benchmark if runner == "generation" else run_retrieval_eval.run_evaluations
    with pytest.raises(RuntimeError, match="Refusing"):
        await fn(
            dataset_path=str(_write_tiny_dataset(tmp_path, 1)),
            mode=mode,
            output_path=str(tmp_path / "out.md"),
        )
    assert not (tmp_path / "out.md").exists()


@pytest.mark.asyncio
async def test_smoke_never_contacts_a_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden() -> None:
        pytest.fail("smoke contacted a provider")

    monkeypatch.setattr("app.services.providers.factory.get_llm_provider", forbidden)
    with pytest.raises(ValueError, match="deterministic"):
        await run_generation_benchmark(
            dry_run=True, judge_mode="llm", output_path=str(tmp_path / "out.md")
        )


@pytest.mark.asyncio
async def test_direct_generation_gate_rejects_after_writing_report(tmp_path: Path) -> None:
    from evals.runtime import QualityGateError

    report = tmp_path / "report.json"
    with pytest.raises(QualityGateError, match="synthetic_smoke"):
        await run_generation_benchmark(
            dataset_path=str(_write_tiny_dataset(tmp_path, 1)),
            mode="synthetic_smoke",
            enforce_quality_gate=True,
            output_path=str(tmp_path / "out.md"),
            json_output_path=str(report),
        )
    assert json.loads(report.read_text())["quality_gate_eligible"] is False
