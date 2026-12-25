"""Unit tests for Information Retrieval (IR) evaluation metrics."""

import json
import math
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from app.schemas.query import RetrievedChunk
from evals.metrics import (
    DocumentResolution,
    QueryEvidenceAudit,
    RetrievalEvaluator,
    audit_query_evidence,
    calculate_complete_evidence_at_k,
    calculate_mrr_at_k,
    calculate_ndcg_at_k,
    calculate_precision_at_k,
    calculate_recall_at_k,
    is_relevant_hit,
    resolve_document_identity,
)
from evals.schemas import (
    GoldenDataset,
    GoldenQuery,
    LineRangeLocation,
    PageLocation,
    RequiredEvidence,
    TableLocation,
)


def make_chunk(
    doc_title: str = "Apple_10-K-Q4-2023-As-Filed.pdf",
    page_start: int = 33,
    page_end: int = 33,
    text: str = "commercial paper liabilities of 5,985 million",
    source_id: int = 1,
    filename: str | None = None,
    element_type: str = "text",
    metadata: dict[str, Any] | None = None,
) -> RetrievedChunk:
    """Helper to create test RetrievedChunk."""
    return RetrievedChunk(
        source_id=source_id,
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_title=doc_title,
        filename=filename,
        page_start=page_start,
        page_end=page_end,
        section_path="Item 8",
        element_type=element_type,
        text=text,
        contextualized_text=text,
        similarity_score=0.9,
        metadata={} if metadata is None else metadata,
    )


@pytest.fixture
def base_query() -> GoldenQuery:
    return GoldenQuery(
        id="q01",
        category="exact_keyword",
        query="What was Apple's total commercial paper liabilities?",
        expected_documents=["Apple_10-K-Q4-2023-As-Filed.pdf", "Apple 10-K"],
        expected_pages=[33],
        required_substrings=["commercial paper", "5,985"],
        ground_truth_answer="$5,985 million",
        is_answerable=True,
    )


@pytest.fixture
def unanswerable_query() -> GoldenQuery:
    return GoldenQuery(
        id="q25",
        category="unanswerable_adversarial",
        query="What were Apple's quantum computing revenues in 2023?",
        expected_documents=[],
        expected_pages=[],
        required_substrings=[],
        ground_truth_answer="Not answered in corpus.",
        is_answerable=False,
    )


class TestHitCriterion:
    def test_relevant_hit_exact(self, base_query: GoldenQuery) -> None:
        chunk = make_chunk(
            doc_title="Apple_10-K-Q4-2023-As-Filed.pdf",
            page_start=33,
            page_end=33,
            text="Total commercial paper was 5,985.",
        )
        assert is_relevant_hit(chunk, base_query) is True

    def test_relevant_hit_case_folding_and_doc_alias(self, base_query: GoldenQuery) -> None:
        chunk = make_chunk(
            doc_title="apple 10-k",
            page_start=30,
            page_end=35,
            text="COMMERCIAL PAPER is listed as 5,985.",
        )
        assert is_relevant_hit(chunk, base_query) is True

    def test_irrelevant_wrong_document(self, base_query: GoldenQuery) -> None:
        chunk = make_chunk(
            doc_title="nvidia_10k_sample.pdf",
            page_start=33,
            page_end=33,
            text="commercial paper liabilities of 5,985 million",
        )
        assert is_relevant_hit(chunk, base_query) is False

    def test_irrelevant_page_disjoint(self, base_query: GoldenQuery) -> None:
        chunk = make_chunk(
            doc_title="Apple_10-K-Q4-2023-As-Filed.pdf",
            page_start=10,
            page_end=12,
            text="commercial paper liabilities of 5,985 million",
        )
        assert is_relevant_hit(chunk, base_query) is False

    def test_irrelevant_missing_substring(self, base_query: GoldenQuery) -> None:
        chunk = make_chunk(
            doc_title="Apple_10-K-Q4-2023-As-Filed.pdf",
            page_start=33,
            page_end=33,
            text="unrelated text about cash and marketable securities",
        )
        assert is_relevant_hit(chunk, base_query) is False

    def test_unanswerable_query_never_hits(self, unanswerable_query: GoldenQuery) -> None:
        chunk = make_chunk()
        assert is_relevant_hit(chunk, unanswerable_query) is False


class TestRecallAtK:
    def test_recall_perfect_hit(self, base_query: GoldenQuery) -> None:
        chunk = make_chunk()
        assert calculate_recall_at_k([chunk], base_query, k=3) == 1.0

    def test_recall_partial_pages_hit(self) -> None:
        query = GoldenQuery(
            id="multi_page",
            category="multi_hop_comparative",
            query="Compare pages 2 and 3",
            expected_documents=["doc.pdf"],
            expected_pages=[2, 3],
            required_substrings=["evidence"],
            ground_truth_answer="Answer",
            is_answerable=True,
        )
        c1 = make_chunk(doc_title="doc.pdf", page_start=2, page_end=2, text="evidence from page 2")
        c_irrelevant = make_chunk(doc_title="other.pdf", page_start=3, page_end=3, text="other")

        # Top 1 chunk covers page 2 (1 of 2 pages)
        recall = calculate_recall_at_k([c1, c_irrelevant], query, k=2)
        assert recall == 0.5

        # Adding chunk covering page 3 completes recall to 1.0
        c2 = make_chunk(doc_title="doc.pdf", page_start=3, page_end=3, text="evidence from page 3")
        assert calculate_recall_at_k([c1, c2], query, k=2) == 1.0

    def test_recall_partial_substrings_hit(self) -> None:
        query = GoldenQuery(
            id="multi_sub",
            category="exact_keyword",
            query="Query requiring two terms",
            expected_documents=["doc.pdf"],
            expected_pages=[1],
            required_substrings=["term_one", "term_two"],
            ground_truth_answer="Answer",
            is_answerable=True,
        )
        c1 = make_chunk(doc_title="doc.pdf", page_start=1, page_end=1, text="includes term_one")
        assert calculate_recall_at_k([c1], query, k=1) == 0.5

        c2 = make_chunk(doc_title="doc.pdf", page_start=1, page_end=1, text="includes term_two")
        assert calculate_recall_at_k([c1, c2], query, k=2) == 1.0

    def test_recall_zero_hits(self, base_query: GoldenQuery) -> None:
        c_bad = make_chunk(doc_title="other.pdf")
        assert calculate_recall_at_k([c_bad], base_query, k=5) == 0.0

    def test_recall_empty_retrieved(self, base_query: GoldenQuery) -> None:
        assert calculate_recall_at_k([], base_query, k=5) == 0.0

    def test_recall_unanswerable_query(self, unanswerable_query: GoldenQuery) -> None:
        c = make_chunk()
        assert calculate_recall_at_k([c], unanswerable_query, k=5) == 0.0

    def test_recall_k_zero_or_negative(self, base_query: GoldenQuery) -> None:
        c = make_chunk()
        assert calculate_recall_at_k([c], base_query, k=0) == 0.0
        assert calculate_recall_at_k([c], base_query, k=-1) == 0.0


class TestPrecisionAtK:
    def test_precision_perfect_hits(self, base_query: GoldenQuery) -> None:
        c1 = make_chunk(source_id=1)
        c2 = make_chunk(source_id=2)
        assert calculate_precision_at_k([c1, c2], base_query, k=2) == 1.0

    def test_precision_partial_hits(self, base_query: GoldenQuery) -> None:
        c1 = make_chunk(source_id=1)
        c2 = make_chunk(doc_title="irrelevant.pdf", source_id=2)
        # 1 relevant hit out of k=2 => 0.5
        assert calculate_precision_at_k([c1, c2], base_query, k=2) == 0.5
        # 1 relevant hit out of k=5 => 0.2
        assert calculate_precision_at_k([c1, c2], base_query, k=5) == 0.2

    def test_precision_zero_hits(self, base_query: GoldenQuery) -> None:
        c1 = make_chunk(doc_title="irrelevant.pdf")
        assert calculate_precision_at_k([c1], base_query, k=5) == 0.0

    def test_precision_empty_or_unanswerable(
        self, base_query: GoldenQuery, unanswerable_query: GoldenQuery
    ) -> None:
        assert calculate_precision_at_k([], base_query, k=5) == 0.0
        assert calculate_precision_at_k([make_chunk()], unanswerable_query, k=5) == 0.0
        assert calculate_precision_at_k([make_chunk()], base_query, k=0) == 0.0


class TestMRRAtK:
    def test_mrr_hit_at_rank_1(self, base_query: GoldenQuery) -> None:
        c1 = make_chunk()
        assert calculate_mrr_at_k([c1], base_query, k=10) == 1.0

    def test_mrr_hit_at_rank_2(self, base_query: GoldenQuery) -> None:
        c_bad = make_chunk(doc_title="irrelevant.pdf")
        c_good = make_chunk()
        assert calculate_mrr_at_k([c_bad, c_good], base_query, k=10) == 0.5

    def test_mrr_hit_at_rank_3(self, base_query: GoldenQuery) -> None:
        c_bad1 = make_chunk(doc_title="irrelevant.pdf")
        c_bad2 = make_chunk(doc_title="irrelevant2.pdf")
        c_good = make_chunk()
        assert calculate_mrr_at_k([c_bad1, c_bad2, c_good], base_query, k=10) == pytest.approx(
            1.0 / 3.0, 1e-4
        )

    def test_mrr_hit_outside_k(self, base_query: GoldenQuery) -> None:
        c_bad = [make_chunk(doc_title="irrelevant.pdf") for _ in range(5)]
        c_good = make_chunk()
        assert calculate_mrr_at_k([*c_bad, c_good], base_query, k=5) == 0.0

    def test_mrr_empty_and_unanswerable(
        self, base_query: GoldenQuery, unanswerable_query: GoldenQuery
    ) -> None:
        assert calculate_mrr_at_k([], base_query, k=10) == 0.0
        assert calculate_mrr_at_k([make_chunk()], unanswerable_query, k=10) == 0.0


class TestNDCGAtK:
    def test_ndcg_rank_1(self, base_query: GoldenQuery) -> None:
        c1 = make_chunk()
        assert calculate_ndcg_at_k([c1], base_query, k=5) == 1.0

    def test_ndcg_degraded_rank(self, base_query: GoldenQuery) -> None:
        c_bad = make_chunk(doc_title="irrelevant.pdf")
        c_good = make_chunk()
        # Rank 2 hit out of 1 relevant item total
        # DCG = 1 / log2(3) = 0.63092975
        # IDCG = 1 / log2(2) = 1.0
        expected = (1.0 / math.log2(3)) / (1.0 / math.log2(2))
        assert calculate_ndcg_at_k([c_bad, c_good], base_query, k=5) == pytest.approx(
            expected, 1e-4
        )

    def test_ndcg_multiple_hits(self, base_query: GoldenQuery) -> None:
        c_good1 = make_chunk(source_id=1)
        c_bad = make_chunk(doc_title="irrelevant.pdf", source_id=2)
        c_good2 = make_chunk(source_id=3)
        # 2 relevant items retrieved: at rank 1 and rank 3
        # DCG = 1/log2(2) + 1/log2(4) = 1.0 + 0.5 = 1.5
        # IDCG with ideal_k = 2 => 1/log2(2) + 1/log2(3) = 1 + 0.63092975 = 1.63092975
        dcg = 1.0 / math.log2(2) + 1.0 / math.log2(4)
        idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
        expected = dcg / idcg
        assert calculate_ndcg_at_k([c_good1, c_bad, c_good2], base_query, k=5) == pytest.approx(
            expected, 1e-4
        )

    def test_ndcg_zero_hits_and_empty(
        self, base_query: GoldenQuery, unanswerable_query: GoldenQuery
    ) -> None:
        assert calculate_ndcg_at_k([], base_query, k=5) == 0.0
        assert calculate_ndcg_at_k([make_chunk(doc_title="bad.pdf")], base_query, k=5) == 0.0
        assert calculate_ndcg_at_k([make_chunk()], unanswerable_query, k=5) == 0.0

    def test_ndcg_multi_hop_partial_retrieval_below_one(self) -> None:
        multi_hop_query = GoldenQuery(
            id="q13",
            category="multi_hop_comparative",
            query="Compare NVIDIA revenue with Apple net sales.",
            expected_documents=["nvidia_10k_sample.pdf", "Apple_10-K-Q4-2023-As-Filed.pdf"],
            expected_pages=[2, 31],
            required_substrings=["60,922", "383,285"],
            ground_truth_answer="Revenue was 60,922 vs 383,285.",
            is_answerable=True,
        )
        # Only 1 of 2 targets retrieved at rank 1, second chunk is irrelevant
        c_hit = make_chunk(
            doc_title="nvidia_10k_sample.pdf",
            page_start=2,
            page_end=2,
            text="NVIDIA revenue was 60,922 million.",
            source_id=1,
        )
        c_miss = make_chunk(doc_title="irrelevant.pdf", source_id=2)

        # In a 2-target query, retrieving only 1 target must not give NDCG=1.0!
        # Ideal DCG for 2 items is 1/log2(2) + 1/log2(3) = 1.6309.
        # DCG achieved is 1/log2(2) = 1.0.
        # NDCG should be 1.0 / 1.6309 = 0.6131.
        score = calculate_ndcg_at_k([c_hit, c_miss], multi_hop_query, k=5)
        assert score < 1.0
        assert score == pytest.approx(1.0 / (1.0 + (1.0 / math.log2(3))), 1e-4)


class TestRetrievalEvaluator:
    @pytest.mark.asyncio
    async def test_evaluator_ablation_mock(self, base_query: GoldenQuery) -> None:
        class MockSearchService:
            async def search(self, **kwargs: Any) -> list[RetrievedChunk]:
                return [make_chunk()]

        evaluator = RetrievalEvaluator(search_service=MockSearchService())
        results = await evaluator.run_ablation([base_query], config_name="dense")
        assert "recall_at_3" in results
        assert "recall_at_5" in results
        assert "recall_at_10" in results
        assert "precision_at_5" in results
        assert "mrr_at_10" in results
        assert "ndcg_at_5" in results
        assert results["recall_at_3"] == 1.0
        assert results["mrr_at_10"] == 1.0

    @pytest.mark.asyncio
    async def test_evaluator_ablation_complete_evidence_and_audit(self) -> None:
        manifest = {
            "documents": [
                {"filename": "a.pdf", "title": "Alpha Report", "aliases": ["alpha"]},
                {"filename": "b.pdf", "title": "Beta Report"},
            ]
        }
        q_resolved = GoldenQuery(
            id="q_res",
            category="multi_hop_comparative",
            query="Compare alpha and beta",
            expected_documents=["alpha", "b.pdf"],
            expected_pages=[2, 7],
            required_substrings=["47,525", "15,013"],
            required_evidence=[
                RequiredEvidence(
                    document="alpha",
                    location=PageLocation(page=2),
                    required_text=["47,525"],
                ),
                RequiredEvidence(
                    document="b.pdf",
                    location=PageLocation(page=7),
                    required_text=["15,013"],
                ),
            ],
            ground_truth_answer="47,525 vs 15,013",
            is_answerable=True,
        )
        q_unresolved = GoldenQuery(
            id="q_unres",
            category="exact_keyword",
            query="Unknown doc query",
            expected_documents=["Form 10-K"],
            expected_pages=[1],
            required_substrings=["foo"],
            required_evidence=[
                RequiredEvidence(
                    document="Form 10-K",
                    location=PageLocation(page=1),
                    required_text=["foo"],
                )
            ],
            ground_truth_answer="foo",
            is_answerable=True,
        )

        class MockSearchService:
            async def search(self, **kwargs: Any) -> list[RetrievedChunk]:
                return [
                    make_chunk(
                        doc_title="a.pdf",
                        filename="a.pdf",
                        page_start=2,
                        page_end=2,
                        text="value 47,525",
                        source_id=1,
                    ),
                    make_chunk(
                        doc_title="b.pdf",
                        filename="b.pdf",
                        page_start=7,
                        page_end=7,
                        text="value 15,013",
                        source_id=2,
                    ),
                ]

        evaluator = RetrievalEvaluator(search_service=MockSearchService(), manifest=manifest)
        results = await evaluator.run_ablation([q_resolved, q_unresolved], config_name="dense")

        expected_keys = {
            "recall_at_3",
            "recall_at_5",
            "recall_at_10",
            "precision_at_5",
            "mrr_at_10",
            "ndcg_at_5",
            "complete_evidence_at_5",
            "complete_evidence_at_10",
            "unresolved_document_count",
            "ambiguous_query_count",
        }
        assert expected_keys.issubset(results.keys())
        assert results["complete_evidence_at_5"] == 0.5
        assert results["complete_evidence_at_10"] == 0.5
        assert results["unresolved_document_count"] == 1.0
        assert results["ambiguous_query_count"] == 1.0
        assert len(evaluator.last_audit) == 2
        assert all(isinstance(a, QueryEvidenceAudit) for a in evaluator.last_audit)
        assert evaluator.last_audit[0].needs_review is False
        assert evaluator.last_audit[1].needs_review is True
        assert evaluator.last_audit[1].unresolved_count == 1

    @pytest.mark.asyncio
    async def test_evaluator_ablation_empty_answerable_returns_zeros(
        self, unanswerable_query: GoldenQuery
    ) -> None:
        class MockSearchService:
            async def search(self, **kwargs: Any) -> list[RetrievedChunk]:
                return []

        evaluator = RetrievalEvaluator(search_service=MockSearchService())
        results = await evaluator.run_ablation([unanswerable_query], config_name="dense")

        expected_keys = {
            "recall_at_3",
            "recall_at_5",
            "recall_at_10",
            "precision_at_5",
            "mrr_at_10",
            "ndcg_at_5",
            "complete_evidence_at_5",
            "complete_evidence_at_10",
            "unresolved_document_count",
            "ambiguous_query_count",
        }
        assert set(results.keys()) == expected_keys
        assert all(value == 0.0 for value in results.values())
        assert evaluator.last_audit == []


class TestEvidenceBinding:
    @staticmethod
    def _two_doc_query() -> GoldenQuery:
        return GoldenQuery(
            id="two_doc",
            category="multi_hop_comparative",
            query="Find 47,525 in a.pdf p2 and 15,013 in b.pdf p7.",
            expected_documents=["a.pdf", "b.pdf"],
            expected_pages=[2, 7],
            required_substrings=["47,525", "15,013"],
            required_evidence=[
                RequiredEvidence(
                    document="a.pdf",
                    location=PageLocation(page=2),
                    required_text=["47,525"],
                ),
                RequiredEvidence(
                    document="b.pdf",
                    location=PageLocation(page=7),
                    required_text=["15,013"],
                ),
            ],
            ground_truth_answer="47,525 and 15,013.",
            is_answerable=True,
        )

    def test_cross_document_binding_rejects_same_doc_both_values(self) -> None:
        query = self._two_doc_query()
        hit_a_p2 = make_chunk(
            doc_title="a.pdf", filename="a.pdf", page_start=2, page_end=2, text="Value 47,525."
        )
        hit_a_p7 = make_chunk(
            doc_title="a.pdf",
            filename="a.pdf",
            page_start=7,
            page_end=7,
            text="Value 15,013.",
            source_id=2,
        )
        assert calculate_recall_at_k([hit_a_p2, hit_a_p7], query, k=5) == 0.5
        assert calculate_complete_evidence_at_k([hit_a_p2, hit_a_p7], query, k=5) == 0.0

        hit_b_p7 = make_chunk(
            doc_title="b.pdf",
            filename="b.pdf",
            page_start=7,
            page_end=7,
            text="Value 15,013.",
            source_id=2,
        )
        assert calculate_recall_at_k([hit_a_p2, hit_b_p7], query, k=5) == 1.0
        assert calculate_complete_evidence_at_k([hit_a_p2, hit_b_p7], query, k=5) == 1.0

    def test_swapped_pages_score_zero(self) -> None:
        query = self._two_doc_query()
        hit_a_p7 = make_chunk(
            doc_title="a.pdf", filename="a.pdf", page_start=7, page_end=7, text="47,525"
        )
        hit_b_p2 = make_chunk(
            doc_title="b.pdf",
            filename="b.pdf",
            page_start=2,
            page_end=2,
            text="15,013",
            source_id=2,
        )
        assert calculate_recall_at_k([hit_a_p7, hit_b_p2], query, k=5) == 0.0
        assert calculate_complete_evidence_at_k([hit_a_p7, hit_b_p2], query, k=5) == 0.0

    def test_broad_multipage_parent_span_rejected_for_exact_page(self) -> None:
        query = GoldenQuery(
            id="exact_page",
            category="exact_keyword",
            query="Find 47,525 on page 2.",
            expected_documents=["a.pdf"],
            expected_pages=[2],
            required_substrings=["47,525"],
            required_evidence=[
                RequiredEvidence(
                    document="a.pdf",
                    location=PageLocation(page=2),
                    required_text=["47,525"],
                )
            ],
            ground_truth_answer="47,525",
            is_answerable=True,
        )
        broad = make_chunk(
            doc_title="a.pdf", filename="a.pdf", page_start=1, page_end=5, text="Value 47,525."
        )
        assert calculate_recall_at_k([broad], query, k=5) == 0.0
        assert calculate_complete_evidence_at_k([broad], query, k=5) == 0.0

    def test_duplicate_hits_count_unique_targets_once(self) -> None:
        query = self._two_doc_query()
        dup1 = make_chunk(
            doc_title="a.pdf",
            filename="a.pdf",
            page_start=2,
            page_end=2,
            text="47,525",
            source_id=1,
        )
        dup2 = make_chunk(
            doc_title="a.pdf",
            filename="a.pdf",
            page_start=2,
            page_end=2,
            text="47,525",
            source_id=2,
        )
        assert calculate_recall_at_k([dup1, dup2], query, k=5) == 0.5
        assert calculate_complete_evidence_at_k([dup1, dup2], query, k=5) == 0.0

    def test_single_passage_covering_two_targets_scores_full(self) -> None:
        query = GoldenQuery(
            id="single_passage_two_facts",
            category="exact_keyword",
            query="Find two facts on page 2.",
            expected_documents=["a.pdf"],
            expected_pages=[2],
            required_substrings=["47,525", "15,013"],
            required_evidence=[
                RequiredEvidence(
                    document="a.pdf",
                    location=PageLocation(page=2),
                    required_text=["47,525"],
                ),
                RequiredEvidence(
                    document="a.pdf",
                    location=PageLocation(page=2),
                    required_text=["15,013"],
                ),
            ],
            ground_truth_answer="47,525 and 15,013",
            is_answerable=True,
        )
        chunk = make_chunk(
            doc_title="a.pdf",
            filename="a.pdf",
            page_start=2,
            page_end=2,
            text="FY24 was 47,525 and FY23 was 15,013.",
        )
        assert calculate_recall_at_k([chunk], query, k=5) == 1.0
        assert calculate_complete_evidence_at_k([chunk], query, k=5) == 1.0

    def test_rank_cutoffs_at_k5_and_k10(self) -> None:
        query = self._two_doc_query()
        hit1 = make_chunk(
            doc_title="a.pdf",
            filename="a.pdf",
            page_start=2,
            page_end=2,
            text="47,525",
            source_id=1,
        )
        fillers = [
            make_chunk(
                doc_title="noise.pdf",
                filename="noise.pdf",
                page_start=1,
                page_end=1,
                text="noise",
                source_id=i + 2,
            )
            for i in range(4)
        ]
        hit2 = make_chunk(
            doc_title="b.pdf",
            filename="b.pdf",
            page_start=7,
            page_end=7,
            text="15,013",
            source_id=6,
        )
        retrieved = [hit1, *fillers, hit2]
        assert calculate_recall_at_k(retrieved, query, k=5) == 0.5
        assert calculate_complete_evidence_at_k(retrieved, query, k=5) == 0.0
        assert calculate_recall_at_k(retrieved, query, k=10) == 1.0
        assert calculate_complete_evidence_at_k(retrieved, query, k=10) == 1.0

    def test_three_required_documents_partial_and_full(self) -> None:
        query = GoldenQuery(
            id="three_doc",
            category="multi_hop_comparative",
            query="Compare three filings.",
            expected_documents=["a.pdf", "b.pdf", "c.pdf"],
            expected_pages=[1, 2, 3],
            required_substrings=["100", "200", "300"],
            required_evidence=[
                RequiredEvidence(
                    document="a.pdf", location=PageLocation(page=1), required_text=["100"]
                ),
                RequiredEvidence(
                    document="b.pdf", location=PageLocation(page=2), required_text=["200"]
                ),
                RequiredEvidence(
                    document="c.pdf", location=PageLocation(page=3), required_text=["300"]
                ),
            ],
            ground_truth_answer="100, 200, 300",
            is_answerable=True,
        )
        c1 = make_chunk(doc_title="a.pdf", filename="a.pdf", page_start=1, page_end=1, text="100")
        c2 = make_chunk(
            doc_title="b.pdf", filename="b.pdf", page_start=2, page_end=2, text="200", source_id=2
        )
        c3 = make_chunk(
            doc_title="c.pdf", filename="c.pdf", page_start=3, page_end=3, text="300", source_id=3
        )
        assert calculate_recall_at_k([c1, c2], query, k=5) == round(2 / 3, 4)
        assert calculate_complete_evidence_at_k([c1, c2], query, k=5) == 0.0
        assert calculate_recall_at_k([c1, c2, c3], query, k=5) == 1.0
        assert calculate_complete_evidence_at_k([c1, c2, c3], query, k=5) == 1.0

    def test_missing_evidence_and_unanswerable_return_zero(
        self, unanswerable_query: GoldenQuery
    ) -> None:
        query = self._two_doc_query()
        assert calculate_recall_at_k([], query, k=5) == 0.0
        assert calculate_complete_evidence_at_k([], query, k=5) == 0.0
        chunk = make_chunk(doc_title="a.pdf", filename="a.pdf", page_start=2, page_end=2)
        assert calculate_recall_at_k([chunk], unanswerable_query, k=5) == 0.0
        assert calculate_complete_evidence_at_k([chunk], unanswerable_query, k=5) == 0.0

    def test_conflicting_chunk_metadata_rejected(self) -> None:
        query = GoldenQuery(
            id="conflict_meta",
            category="exact_keyword",
            query="Find 47,525 in a.pdf.",
            expected_documents=["a.pdf"],
            expected_pages=[2],
            required_substrings=["47,525"],
            required_evidence=[
                RequiredEvidence(
                    document="a.pdf",
                    location=PageLocation(page=2),
                    required_text=["47,525"],
                )
            ],
            ground_truth_answer="47,525",
            is_answerable=True,
        )
        conflicting = make_chunk(
            doc_title="b.pdf",
            filename="a.pdf",
            page_start=2,
            page_end=2,
            text="Value 47,525.",
        )
        assert calculate_recall_at_k([conflicting], query, k=5) == 0.0
        assert calculate_complete_evidence_at_k([conflicting], query, k=5) == 0.0

        manifest = {
            "documents": [
                {"filename": "a.pdf", "title": "Doc A"},
                {"filename": "b.pdf", "title": "Doc B"},
            ]
        }
        assert calculate_recall_at_k([conflicting], query, k=5, manifest=manifest) == 0.0
        assert calculate_complete_evidence_at_k([conflicting], query, k=5, manifest=manifest) == 0.0

    def test_numeric_boundary_rejection_and_currency_prefix(self) -> None:
        query = GoldenQuery(
            id="num_boundary",
            category="exact_keyword",
            query="Find 47,525.",
            expected_documents=["a.pdf"],
            expected_pages=[2],
            required_substrings=["47,525"],
            required_evidence=[
                RequiredEvidence(
                    document="a.pdf",
                    location=PageLocation(page=2),
                    required_text=["47,525"],
                )
            ],
            ground_truth_answer="47,525",
            is_answerable=True,
        )
        c_prefix = make_chunk(
            doc_title="a.pdf", filename="a.pdf", page_start=2, page_end=2, text="Revenue 147,525."
        )
        c_decimal = make_chunk(
            doc_title="a.pdf", filename="a.pdf", page_start=2, page_end=2, text="Revenue 47,525.1."
        )
        c_dollar = make_chunk(
            doc_title="a.pdf", filename="a.pdf", page_start=2, page_end=2, text="Revenue $47,525."
        )
        assert calculate_recall_at_k([c_prefix], query, k=5) == 0.0
        assert calculate_recall_at_k([c_decimal], query, k=5) == 0.0
        assert calculate_recall_at_k([c_dollar], query, k=5) == 1.0
        assert calculate_complete_evidence_at_k([c_dollar], query, k=5) == 1.0


class TestTableEvidenceMatching:
    @staticmethod
    def _table_query() -> GoldenQuery:
        return GoldenQuery(
            id="tbl_q",
            category="tabular_numerical",
            query="What was Data Center revenue in FY 2024?",
            expected_documents=["nvidia_10k_sample.pdf"],
            expected_pages=[2],
            required_substrings=["47,525"],
            required_evidence=[
                RequiredEvidence(
                    document="nvidia_10k_sample.pdf",
                    location=TableLocation(
                        page=2,
                        header="FY 2024",
                        row="Data Center",
                        value="47,525",
                    ),
                )
            ],
            ground_truth_answer="$47,525 million",
            is_answerable=True,
        )

    def test_markdown_pipe_table_column_row_and_prose_checks(self) -> None:
        query = self._table_query()

        good_md = (
            "| Segment | FY 2024 | FY 2023 |\n"
            "| --- | --- | --- |\n"
            "| Data Center | $47,525 | $15,013 |\n"
            "| Gaming | $10,447 | $9,067 |"
        )
        swapped_col_md = (
            "| Segment | FY 2024 | FY 2023 |\n"
            "| --- | --- | --- |\n"
            "| Data Center | $15,013 | $47,525 |\n"
            "| Gaming | $10,447 | $9,067 |"
        )
        wrong_row_md = (
            "| Segment | FY 2024 | FY 2023 |\n"
            "| --- | --- | --- |\n"
            "| Data Center | $15,013 | $9,067 |\n"
            "| Gaming | $47,525 | $10,447 |"
        )
        prose = "Data Center FY 2024 revenue was 47,525 and FY 2023 was 15,013."

        for text, expected in [
            (good_md, 1.0),
            (swapped_col_md, 0.0),
            (wrong_row_md, 0.0),
            (prose, 0.0),
        ]:
            chunk = make_chunk(
                doc_title="nvidia_10k_sample.pdf",
                filename="nvidia_10k_sample.pdf",
                page_start=2,
                page_end=2,
                element_type="table",
                text=text,
            )
            assert calculate_recall_at_k([chunk], query, k=5) == expected
            assert calculate_complete_evidence_at_k([chunk], query, k=5) == expected

    def test_metadata_structured_table_dict_checks(self) -> None:
        query = self._table_query()

        good_chunk = make_chunk(
            doc_title="nvidia_10k_sample.pdf",
            filename="nvidia_10k_sample.pdf",
            page_start=2,
            page_end=2,
            element_type="table",
            text="Segment table",
            metadata={
                "table": {
                    "headers": ["Segment", "FY 2024", "FY 2023"],
                    "rows": [
                        ["Data Center", "$47,525", "$15,013"],
                        ["Gaming", "$10,447", "$9,067"],
                    ],
                }
            },
        )
        swapped_chunk = make_chunk(
            doc_title="nvidia_10k_sample.pdf",
            filename="nvidia_10k_sample.pdf",
            page_start=2,
            page_end=2,
            element_type="table",
            text="Segment table",
            metadata={
                "table": {
                    "headers": ["Segment", "FY 2024", "FY 2023"],
                    "rows": [
                        ["Data Center", "$15,013", "$47,525"],
                        ["Gaming", "$10,447", "$9,067"],
                    ],
                }
            },
        )
        wrong_row_chunk = make_chunk(
            doc_title="nvidia_10k_sample.pdf",
            filename="nvidia_10k_sample.pdf",
            page_start=2,
            page_end=2,
            element_type="table",
            text="Segment table",
            metadata={
                "table": {
                    "headers": ["Segment", "FY 2024", "FY 2023"],
                    "rows": [
                        {"Segment": "Data Center", "FY 2024": "15,013", "FY 2023": "9,067"},
                        {"Segment": "Gaming", "FY 2024": "47,525", "FY 2023": "10,447"},
                    ],
                }
            },
        )
        bad_boundary_chunk = make_chunk(
            doc_title="nvidia_10k_sample.pdf",
            filename="nvidia_10k_sample.pdf",
            page_start=2,
            page_end=2,
            element_type="table",
            text="Segment table",
            metadata={
                "tables": [
                    {
                        "headers": ["Segment", "FY 2024", "FY 2023"],
                        "rows": [["Data Center", "147,525", "15,013"]],
                    }
                ]
            },
        )
        decimal_boundary_chunk = make_chunk(
            doc_title="nvidia_10k_sample.pdf",
            filename="nvidia_10k_sample.pdf",
            page_start=2,
            page_end=2,
            element_type="table",
            text="Segment table",
            metadata={
                "table": {
                    "headers": ["Segment", "FY 2024", "FY 2023"],
                    "rows": [["Data Center", "47,525.1", "15,013"]],
                }
            },
        )

        assert calculate_recall_at_k([good_chunk], query, k=5) == 1.0
        assert calculate_complete_evidence_at_k([good_chunk], query, k=5) == 1.0
        assert calculate_recall_at_k([swapped_chunk], query, k=5) == 0.0
        assert calculate_recall_at_k([wrong_row_chunk], query, k=5) == 0.0
        assert calculate_recall_at_k([bad_boundary_chunk], query, k=5) == 0.0
        assert calculate_recall_at_k([decimal_boundary_chunk], query, k=5) == 0.0


class TestLineRangeEvidenceMatching:
    @pytest.mark.parametrize("element_type", ["text", "markdown"])
    @pytest.mark.parametrize(
        ("meta", "expected"),
        [
            ({"line_start": 10, "line_end": 12}, 1.0),
            ({"start_line": 11, "end_line": 11}, 1.0),
            ({}, 0.0),
            ({"line_start": 1, "line_end": 5}, 0.0),
            ({"line_start": 11, "line_end": 14}, 0.0),
            ({"line_start": 1, "line_end": 50}, 0.0),
        ],
        ids=["exact", "contained_child", "missing_meta", "disjoint", "partial", "broader_parent"],
    )
    def test_line_range_containment(
        self, element_type: str, meta: dict[str, Any], expected: float
    ) -> None:
        query = GoldenQuery(
            id="line_q",
            category="exact_keyword",
            query="Find SLA clause on lines 10-12.",
            expected_documents=["policy.md"],
            expected_pages=[1],
            required_substrings=["99.9%"],
            required_evidence=[
                RequiredEvidence(
                    document="policy.md",
                    location=LineRangeLocation(start_line=10, end_line=12),
                    required_text=["99.9%"],
                )
            ],
            ground_truth_answer="99.9% uptime SLA",
            is_answerable=True,
        )
        chunk = make_chunk(
            doc_title="policy.md",
            filename="policy.md",
            page_start=1,
            page_end=1,
            element_type=element_type,
            text="Uptime SLA is 99.9%.",
            metadata=meta,
        )
        assert calculate_recall_at_k([chunk], query, k=5) == expected
        assert calculate_complete_evidence_at_k([chunk], query, k=5) == expected


class TestManifestIdentityResolution:
    @staticmethod
    def _manifest() -> dict[str, Any]:
        return {
            "documents": [
                {
                    "filename": "alpha_2024.pdf",
                    "title": "Alpha Annual Report 2024",
                    "aliases": ["Alpha 2024", "shared-alias"],
                },
                {
                    "filename": "beta_2024.pdf",
                    "title": "Beta Annual Report 2024",
                    "aliases": ["shared-alias"],
                },
                {
                    "filename": "gamma_2024.pdf",
                    "title": "Duplicate Title",
                },
                {
                    "filename": "delta_2024.pdf",
                    "title": "Duplicate Title",
                },
            ]
        }

    def test_unambiguous_resolution_tiers(self) -> None:
        manifest = self._manifest()
        assert resolve_document_identity("alpha_2024.pdf", manifest) == DocumentResolution(
            raw_name="alpha_2024.pdf",
            canonical="alpha_2024.pdf",
            status="resolved",
            candidates=("alpha_2024.pdf",),
        )
        assert resolve_document_identity("Alpha Annual Report 2024", manifest).canonical == (
            "alpha_2024.pdf"
        )
        assert resolve_document_identity("Alpha 2024", manifest).canonical == "alpha_2024.pdf"
        assert resolve_document_identity("alpha_2024", manifest).canonical == "alpha_2024.pdf"

    def test_ambiguous_and_unresolved_identities(self) -> None:
        manifest = self._manifest()
        ambig_alias = resolve_document_identity("shared-alias", manifest)
        assert ambig_alias.status == "ambiguous"
        assert ambig_alias.canonical is None
        assert ambig_alias.candidates == ("alpha_2024.pdf", "beta_2024.pdf")

        ambig_title = resolve_document_identity("Duplicate Title", manifest)
        assert ambig_title.status == "ambiguous"
        assert ambig_title.canonical is None
        assert ambig_title.candidates == ("delta_2024.pdf", "gamma_2024.pdf")

        for unknown in ["Untitled", "Form 10-K", "alpha_2024.md"]:
            res = resolve_document_identity(unknown, manifest)
            assert res.status == "unresolved"
            assert res.canonical is None

    def test_unambiguous_alias_matches_end_to_end(self) -> None:
        manifest = self._manifest()
        query = GoldenQuery(
            id="alias_q",
            category="exact_keyword",
            query="Find revenue in Alpha 2024.",
            expected_documents=["Alpha 2024"],
            expected_pages=[2],
            required_substrings=["47,525"],
            required_evidence=[
                RequiredEvidence(
                    document="Alpha 2024",
                    location=PageLocation(page=2),
                    required_text=["47,525"],
                )
            ],
            ground_truth_answer="47,525",
            is_answerable=True,
        )
        chunk = make_chunk(
            doc_title="Alpha Annual Report 2024",
            page_start=2,
            page_end=2,
            text="Revenue was 47,525.",
        )
        assert calculate_recall_at_k([chunk], query, k=5, manifest=manifest) == 1.0
        assert calculate_complete_evidence_at_k([chunk], query, k=5, manifest=manifest) == 1.0

    def test_ambiguous_and_unresolved_targets_flagged_and_blocked(self) -> None:
        manifest = self._manifest()
        query = GoldenQuery(
            id="ambig_q",
            category="multi_hop_comparative",
            query="Check shared-alias and Untitled.",
            expected_documents=["shared-alias", "Untitled"],
            expected_pages=[1, 2],
            required_substrings=["foo", "bar"],
            required_evidence=[
                RequiredEvidence(
                    document="shared-alias",
                    location=PageLocation(page=1),
                    required_text=["foo"],
                ),
                RequiredEvidence(
                    document="Untitled",
                    location=PageLocation(page=2),
                    required_text=["bar"],
                ),
            ],
            ground_truth_answer="foo bar",
            is_answerable=True,
        )
        audit = audit_query_evidence(query, manifest=manifest)
        assert audit.needs_review is True
        assert audit.ambiguous_count == 1
        assert audit.unresolved_count == 1
        assert audit.ambiguous_documents == ("shared-alias",)
        assert audit.unresolved_documents == ("Untitled",)

        c1 = make_chunk(doc_title="alpha_2024.pdf", page_start=1, page_end=1, text="foo")
        c2 = make_chunk(doc_title="Untitled", page_start=2, page_end=2, text="bar", source_id=2)
        assert calculate_complete_evidence_at_k([c1, c2], query, k=5, manifest=manifest) == 0.0


class TestRealDatasetAuditAndBinding:
    @staticmethod
    def _load_curated_query(query_id: str) -> GoldenQuery:
        dataset_path = Path("evals/datasets/golden_curated.json")
        with open(dataset_path, encoding="utf-8") as f:
            dataset = GoldenDataset.model_validate(json.load(f))
        for query in dataset.queries:
            if query.id == query_id:
                return query
        raise AssertionError(f"Query {query_id} not found in {dataset_path}")

    def test_legacy_nv02_and_mh01_flagged_for_review_and_no_unearned_complete(self) -> None:
        manifest_path = Path("data/raw_corpus/manifest.json")
        nv_02 = self._load_curated_query("nv_02")
        mh_01 = self._load_curated_query("mh_01")

        nv_audit = audit_query_evidence(nv_02, manifest=manifest_path)
        mh_audit = audit_query_evidence(mh_01, manifest=manifest_path)
        assert nv_audit.needs_review is True
        assert mh_audit.needs_review is True

        nv_chunk = make_chunk(
            doc_title="nvidia_10k_sample.pdf",
            filename="nvidia_10k_sample.pdf",
            page_start=2,
            page_end=2,
            text="47,525 15,013 10,447 9,067",
        )
        assert (
            calculate_complete_evidence_at_k([nv_chunk], nv_02, k=5, manifest=manifest_path) == 0.0
        )

        mh_nv = make_chunk(
            doc_title="nvidia_10k_sample.pdf",
            filename="nvidia_10k_sample.pdf",
            page_start=3,
            page_end=3,
            text="60,922",
            source_id=1,
        )
        mh_ap = make_chunk(
            doc_title="Apple_10-K-Q4-2023-As-Filed.pdf",
            filename="Apple_10-K-Q4-2023-As-Filed.pdf",
            page_start=31,
            page_end=31,
            text="383,285",
            source_id=2,
        )
        assert (
            calculate_complete_evidence_at_k([mh_nv, mh_ap], mh_01, k=5, manifest=manifest_path)
            == 0.0
        )

    def test_explicit_targets_on_mh01_and_nv02_copies(self) -> None:
        manifest_path = Path("data/raw_corpus/manifest.json")
        mh_01 = self._load_curated_query("mh_01").model_copy(
            update={
                "required_evidence": [
                    RequiredEvidence(
                        document="nvidia_10k_sample.pdf",
                        location=PageLocation(page=3),
                        required_text=["60,922"],
                    ),
                    RequiredEvidence(
                        document="Apple_10-K-Q4-2023-As-Filed.pdf",
                        location=PageLocation(page=31),
                        required_text=["383,285"],
                    ),
                ]
            }
        )
        nv_only_1 = make_chunk(
            doc_title="nvidia_10k_sample.pdf",
            filename="nvidia_10k_sample.pdf",
            page_start=3,
            page_end=3,
            text="60,922",
            source_id=1,
        )
        nv_only_2 = make_chunk(
            doc_title="nvidia_10k_sample.pdf",
            filename="nvidia_10k_sample.pdf",
            page_start=31,
            page_end=31,
            text="383,285",
            source_id=2,
        )
        ap_hit = make_chunk(
            doc_title="Apple_10-K-Q4-2023-As-Filed.pdf",
            filename="Apple_10-K-Q4-2023-As-Filed.pdf",
            page_start=31,
            page_end=31,
            text="383,285",
            source_id=2,
        )
        assert (
            calculate_recall_at_k([nv_only_1, nv_only_2], mh_01, k=5, manifest=manifest_path) == 0.5
        )
        assert (
            calculate_complete_evidence_at_k(
                [nv_only_1, nv_only_2], mh_01, k=5, manifest=manifest_path
            )
            == 0.0
        )
        assert calculate_recall_at_k([nv_only_1, ap_hit], mh_01, k=5, manifest=manifest_path) == 1.0
        assert (
            calculate_complete_evidence_at_k(
                [nv_only_1, ap_hit], mh_01, k=5, manifest=manifest_path
            )
            == 1.0
        )

        nv_02 = self._load_curated_query("nv_02").model_copy(
            update={
                "required_evidence": [
                    RequiredEvidence(
                        document="nvidia_10k_sample.pdf",
                        location=TableLocation(
                            page=2, header="FY 2024", row="Data Center", value="47,525"
                        ),
                    ),
                    RequiredEvidence(
                        document="nvidia_10k_sample.pdf",
                        location=TableLocation(
                            page=2, header="FY 2023", row="Data Center", value="15,013"
                        ),
                    ),
                    RequiredEvidence(
                        document="nvidia_10k_sample.pdf",
                        location=TableLocation(
                            page=2, header="FY 2024", row="Gaming", value="10,447"
                        ),
                    ),
                    RequiredEvidence(
                        document="nvidia_10k_sample.pdf",
                        location=TableLocation(
                            page=2, header="FY 2023", row="Gaming", value="9,067"
                        ),
                    ),
                ]
            }
        )
        swapped = make_chunk(
            doc_title="nvidia_10k_sample.pdf",
            filename="nvidia_10k_sample.pdf",
            page_start=2,
            page_end=2,
            element_type="table",
            text=(
                "| Segment | FY 2024 | FY 2023 |\n"
                "| --- | --- | --- |\n"
                "| Data Center | $15,013 | $47,525 |\n"
                "| Gaming | $9,067 | $10,447 |"
            ),
        )
        exact = make_chunk(
            doc_title="nvidia_10k_sample.pdf",
            filename="nvidia_10k_sample.pdf",
            page_start=2,
            page_end=2,
            element_type="table",
            text=(
                "| Segment | FY 2024 | FY 2023 |\n"
                "| --- | --- | --- |\n"
                "| Data Center | $47,525 | $15,013 |\n"
                "| Gaming | $10,447 | $9,067 |"
            ),
        )
        assert calculate_recall_at_k([swapped], nv_02, k=5, manifest=manifest_path) == 0.0
        assert (
            calculate_complete_evidence_at_k([swapped], nv_02, k=5, manifest=manifest_path) == 0.0
        )
        assert calculate_recall_at_k([exact], nv_02, k=5, manifest=manifest_path) == 1.0
        assert calculate_complete_evidence_at_k([exact], nv_02, k=5, manifest=manifest_path) == 1.0


def test_duplicate_target_aliases_do_not_inflate_recall(base_query: GoldenQuery) -> None:
    manifest = {"documents": [{"filename": "a.pdf", "title": "Report A"}, {"filename": "b.pdf"}]}

    def target(name: str) -> RequiredEvidence:
        return RequiredEvidence(document=name, location=PageLocation(page=2), required_text=["47"])

    base_query.required_evidence = [target("a.pdf"), target("Report A"), target("b.pdf")]
    hit = make_chunk(doc_title="Report A", page_start=2, page_end=2, text="47")
    assert calculate_recall_at_k([hit, hit], base_query, 5, manifest=manifest) == 0.5


def test_legacy_alias_cannot_override_wrong_filename(base_query: GoldenQuery) -> None:
    manifest = {"documents": [{"filename": "a.pdf", "title": "Report A"}, {"filename": "b.pdf"}]}
    base_query.expected_documents = ["Report A"]
    base_query.required_substrings = ["5,985"]
    good = make_chunk(doc_title="a.pdf", filename="a.pdf")
    bad = make_chunk(doc_title="Report A", filename="b.pdf")
    assert calculate_complete_evidence_at_k([good], base_query, 5, manifest=manifest) == 1
    assert calculate_complete_evidence_at_k([bad], base_query, 5, manifest=manifest) == 0
    base_query.expected_documents = ["a.pdf"]
    bad.document_title = "a.pdf"
    assert calculate_complete_evidence_at_k([bad], base_query, 5) == 0


def test_legacy_parent_span_is_not_exact_evidence(base_query: GoldenQuery) -> None:
    base_query.expected_documents = ["Apple_10-K-Q4-2023-As-Filed.pdf"]
    base_query.required_substrings = ["5,985"]
    span = make_chunk(page_start=32, page_end=34)
    assert calculate_complete_evidence_at_k([span], base_query, 5) == 0


@pytest.mark.parametrize("value", [None, "418.7"])
def test_cell_text_cannot_come_from_neighbor_or_negative_value(
    base_query: GoldenQuery, value: str | None
) -> None:
    base_query.required_evidence = [
        RequiredEvidence(
            document="a.pdf",
            location=TableLocation(page=2, row="Sales", header="Q3", value=value),
            required_text=["418.7"],
        )
    ]
    for cells, expected in [("362.4 | 418.7", 1), ("418.7 | 362.4", 0), ("362.4 | -418.7", 0)]:
        hit = make_chunk(
            doc_title="a.pdf",
            filename="a.pdf",
            page_start=2,
            page_end=2,
            text=f"| Item | Q2 | Q3 |\n| --- | --- | --- |\n| Sales | {cells} |",
        )
        assert calculate_recall_at_k([hit], base_query, 5) == expected
        assert calculate_complete_evidence_at_k([hit], base_query, 10) == expected


def test_sign_and_duplicate_evidence_in_ranking(base_query: GoldenQuery) -> None:
    target = RequiredEvidence(
        document="a.pdf", location=PageLocation(page=2), required_text=["418.7"]
    )
    base_query.required_evidence = [target, target]
    hit = make_chunk(doc_title="a.pdf", filename="a.pdf", page_start=2, page_end=2, text="418.7")
    assert calculate_ndcg_at_k([hit], base_query, 5) == 1
    base_query.required_evidence.append(target.model_copy(update={"document": "b.pdf"}))
    assert (
        calculate_ndcg_at_k([hit, hit], base_query, 5)
        == calculate_ndcg_at_k([hit], base_query, 5)
        < 1
    )
    for bad in ["-418.7", "−418.7", "-$418.7", "($418.7)"]:
        hit.text = bad
        assert calculate_recall_at_k([hit], base_query, 5) == 0
