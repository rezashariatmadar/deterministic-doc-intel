"""Unit tests for Golden Evaluation Dataset schemas and validation."""

import json
import os
import re
import unicodedata
from pathlib import Path

import pymupdf
import pytest
from pydantic import ValidationError

from evals.schemas import (
    GoldenDataset,
    GoldenQuery,
    LineRangeLocation,
    PageLocation,
    RequiredEvidence,
    TableLocation,
)

DATASET_PATH = Path("evals/datasets/golden_v1.json")
ALL_DATASET_PATHS = [
    Path("evals/datasets/golden_v1.json"),
    Path("evals/datasets/golden_curated.json"),
    Path("evals/datasets/golden_v2.json"),
]
CORPUS_DIR = Path(os.environ.get("RAG_EVAL_CORPUS_DIR", "data/raw_corpus"))


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s).lower()).strip()


@pytest.mark.parametrize("dataset_path", ALL_DATASET_PATHS, ids=lambda p: p.name)
def test_golden_dataset_file_exists(dataset_path: Path) -> None:
    """Ensure every golden dataset file exists at expected path."""
    assert dataset_path.exists(), f"Golden dataset file not found at {dataset_path}"


@pytest.mark.parametrize("dataset_path", ALL_DATASET_PATHS, ids=lambda p: p.name)
def test_golden_dataset_schema_validation(dataset_path: Path) -> None:
    """Validate every golden dataset against Pydantic schema."""
    with open(dataset_path, encoding="utf-8") as f:
        data = json.load(f)

    dataset = GoldenDataset.model_validate(data)
    assert len(dataset.queries) >= 25, f"Expected >= 25 queries, got {len(dataset.queries)}"
    if dataset_path == DATASET_PATH:
        assert 25 <= len(dataset.queries) <= 30, (
            f"Expected 25-30 queries in golden_v1, got {len(dataset.queries)}"
        )

    query_ids = [q.id for q in dataset.queries]
    assert len(query_ids) == len(set(query_ids)), f"Duplicate query IDs in {dataset_path.name}"


@pytest.mark.parametrize("dataset_path", ALL_DATASET_PATHS, ids=lambda p: p.name)
def test_golden_dataset_category_distribution(dataset_path: Path) -> None:
    """Ensure all 5 required query categories are represented with sufficient coverage."""
    with open(dataset_path, encoding="utf-8") as f:
        data = json.load(f)

    dataset = GoldenDataset.model_validate(data)
    categories = {q.category for q in dataset.queries}
    expected_categories = {
        "exact_keyword",
        "single_hop_semantic",
        "multi_hop_comparative",
        "tabular_numerical",
        "unanswerable_adversarial",
    }
    diff = expected_categories - categories
    assert categories == expected_categories, f"Missing categories in {dataset_path.name}: {diff}"

    counts: dict[str, int] = {}
    for q in dataset.queries:
        counts[q.category] = counts.get(q.category, 0) + 1

    min_count = 4 if dataset_path == DATASET_PATH else 2
    for cat in expected_categories:
        cnt = counts.get(cat, 0)
        assert cnt >= min_count, (
            f"{dataset_path.name}: category {cat} has only {cnt} items (minimum {min_count})"
        )


@pytest.mark.parametrize("dataset_path", ALL_DATASET_PATHS, ids=lambda p: p.name)
def test_golden_dataset_coordinate_integrity(dataset_path: Path) -> None:
    """Verify ground-truth coordinates are valid and consistent."""
    with open(dataset_path, encoding="utf-8") as f:
        data = json.load(f)

    dataset = GoldenDataset.model_validate(data)
    for q in dataset.queries:
        assert len(q.query.strip()) > 5, f"Query '{q.id}' text is too short"
        assert len(q.ground_truth_answer.strip()) > 5, f"Ground truth answer '{q.id}' is too short"

        if q.is_answerable:
            assert len(q.expected_documents) >= 1, (
                f"Answerable query '{q.id}' must specify expected_documents"
            )
            assert len(q.expected_pages) >= 1, (
                f"Answerable query '{q.id}' must specify expected_pages"
            )
            assert all(p >= 1 for p in q.expected_pages), (
                f"Query '{q.id}' page numbers must be 1-based (>= 1)"
            )
            assert len(q.required_substrings) >= 1, (
                f"Answerable query '{q.id}' must specify required_substrings"
            )
            for sub in q.required_substrings:
                assert len(sub.strip()) >= 1, f"Query '{q.id}' substring '{sub}' is empty"
        else:
            assert q.category == "unanswerable_adversarial", (
                f"Unanswerable query '{q.id}' must be adversarial"
            )
            assert len(q.expected_pages) == 0, (
                f"Adversarial query '{q.id}' must have empty expected_pages"
            )
            assert len(q.required_substrings) == 0, (
                f"Adversarial query '{q.id}' must have empty required_substrings"
            )


@pytest.mark.parametrize("dataset_path", ALL_DATASET_PATHS, ids=lambda p: p.name)
def test_golden_dataset_substrings_exist_in_corpus(dataset_path: Path) -> None:
    """Verify answerable query pages are in range and substrings exist on expected pages."""
    with open(dataset_path, encoding="utf-8") as f:
        data = json.load(f)

    dataset = GoldenDataset.model_validate(data)
    page_cache: dict[Path, list[str]] = {}

    def get_pdf_pages(path: Path) -> list[str]:
        if path not in page_cache:
            with pymupdf.open(path) as doc:  # type: ignore[no-untyped-call]
                page_cache[path] = [_norm(page.get_text()) for page in doc]
        return page_cache[path]

    checked = 0
    for q in dataset.queries:
        if not q.is_answerable:
            continue

        expected_pdfs = [d for d in q.expected_documents if d.endswith(".pdf")]
        assert expected_pdfs, f"{dataset_path.name} query '{q.id}' lists no .pdf documents"

        candidate_paths = [CORPUS_DIR / d for d in expected_pdfs if (CORPUS_DIR / d).exists()]
        if len(candidate_paths) < len(expected_pdfs):
            # Full corpus not present on disk (e.g., fresh worktree / CI); skip incomplete entries.
            continue

        checked += 1
        doc_lengths = {p: len(get_pdf_pages(p)) for p in candidate_paths}

        # Fail loudly on out-of-range page numbers:
        # - single-doc queries: every expected page must be within [1, len(doc)].
        # - multi-doc queries: every expected page must be valid for at least one doc.
        for page_num in q.expected_pages:
            assert any(1 <= page_num <= doc_len for doc_len in doc_lengths.values()), (
                f"{dataset_path.name} query '{q.id}' page {page_num} is out of range for all "
                f"expected PDFs: { {p.name: n for p, n in doc_lengths.items()} }"
            )

        combined_text = " ".join(
            get_pdf_pages(p)[page_num - 1]
            for p in candidate_paths
            for page_num in q.expected_pages
            if 1 <= page_num <= doc_lengths[p]
        )
        for sub in q.required_substrings:
            assert _norm(sub) in combined_text, (
                f"{dataset_path.name} query '{q.id}' substring '{sub}' not found on "
                f"expected pages {q.expected_pages} of {[p.name for p in candidate_paths]}"
            )

    if checked == 0:
        pytest.skip(f"No complete corpus PDFs found in {CORPUS_DIR} for {dataset_path.name}")


def test_golden_dataset_numerical_substrings_in_ground_truth() -> None:
    """Assert that numerical/monetary required substrings appear in ground_truth_answer."""
    with open(DATASET_PATH, encoding="utf-8") as f:
        data = json.load(f)

    dataset = GoldenDataset.model_validate(data)

    # Regex matching monetary/formatted numbers like "5,985", "95,281", "44,301", "6.16", "27.3"
    num_pattern = re.compile(r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$|^\d+\.\d+$")

    matched_count = 0
    for q in dataset.queries:
        if not q.is_answerable:
            continue

        # Ensure ground truth answers do not have truncated dollar figures like ",985" or ",675"
        assert not re.search(r"(?:^|\s),\d{3}", q.ground_truth_answer), (
            f"Query '{q.id}' ground_truth_answer contains corrupted dollar token: "
            f"'{q.ground_truth_answer}'"
        )

        for sub in q.required_substrings:
            if num_pattern.match(sub.strip()):
                matched_count += 1
                assert sub in q.ground_truth_answer, (
                    f"Numerical substring '{sub}' from query '{q.id}' required_substrings "
                    f"not found in ground_truth_answer: '{q.ground_truth_answer}'"
                )

    # Sanity check that we actually checked a significant number of numerical substrings
    assert matched_count >= 15, (
        f"Expected at least 15 numerical substrings checked, got {matched_count}"
    )


@pytest.mark.parametrize("dataset_path", ALL_DATASET_PATHS, ids=lambda p: p.name)
def test_legacy_datasets_default_required_evidence_empty(dataset_path: Path) -> None:
    """Old golden datasets without required_evidence load with empty lists."""
    with open(dataset_path, encoding="utf-8") as f:
        data = json.load(f)

    dataset = GoldenDataset.model_validate(data)
    assert all(q.required_evidence == [] for q in dataset.queries)


class TestRequiredEvidenceSchema:
    def test_valid_page_location_dict_contract(self) -> None:
        payload = {
            "document": "a.pdf",
            "location": {"type": "page", "page": 2},
            "required_text": ["47,525"],
        }
        evidence = RequiredEvidence.model_validate(payload)
        assert evidence.document == "a.pdf"
        assert isinstance(evidence.location, PageLocation)
        assert evidence.location.type == "page"
        assert evidence.location.page == 2
        assert evidence.required_text == ["47,525"]

    def test_valid_line_range_location(self) -> None:
        evidence = RequiredEvidence.model_validate(
            {
                "document": " notes.md ",
                "location": {"type": "line_range", "start_line": 10, "end_line": 12},
                "required_text": [" key fact "],
            }
        )
        assert evidence.document == "notes.md"
        assert isinstance(evidence.location, LineRangeLocation)
        assert evidence.location.start_line == 10
        assert evidence.location.end_line == 12
        assert evidence.required_text == ["key fact"]

    def test_valid_table_location_with_value_and_empty_required_text(self) -> None:
        evidence = RequiredEvidence.model_validate(
            {
                "document": "nvidia_10k_sample.pdf",
                "location": {
                    "type": "table",
                    "page": 2,
                    "header": " FY 2024 ",
                    "row": " Data Center ",
                    "value": " 47,525 ",
                },
                "required_text": [],
            }
        )
        assert isinstance(evidence.location, TableLocation)
        assert evidence.location.page == 2
        assert evidence.location.header == "FY 2024"
        assert evidence.location.row == "Data Center"
        assert evidence.location.value == "47,525"
        assert evidence.required_text == []

    def test_valid_table_location_without_value_when_required_text_present(self) -> None:
        evidence = RequiredEvidence.model_validate(
            {
                "document": "nvidia_10k_sample.pdf",
                "location": {"type": "table", "header": "FY 2024", "row": "Data Center"},
                "required_text": ["47,525"],
            }
        )
        assert isinstance(evidence.location, TableLocation)
        assert evidence.location.value is None
        assert evidence.required_text == ["47,525"]

    def test_golden_query_accepts_required_evidence(self) -> None:
        query = GoldenQuery(
            id="q_explicit",
            category="multi_hop_comparative",
            query="Compare figures across documents.",
            expected_documents=["a.pdf", "b.pdf"],
            expected_pages=[2, 7],
            required_substrings=["47,525", "15,013"],
            required_evidence=[
                {
                    "document": "a.pdf",
                    "location": {"type": "page", "page": 2},
                    "required_text": ["47,525"],
                },
                {
                    "document": "b.pdf",
                    "location": {"type": "page", "page": 7},
                    "required_text": ["15,013"],
                },
            ],
            ground_truth_answer="47,525 vs 15,013.",
            is_answerable=True,
        )
        assert len(query.required_evidence) == 2
        assert isinstance(query.required_evidence[0].location, PageLocation)

    @pytest.mark.parametrize("bad_page", [0, -1, -10])
    def test_rejects_invalid_page_number(self, bad_page: int) -> None:
        with pytest.raises(ValidationError):
            RequiredEvidence.model_validate(
                {
                    "document": "a.pdf",
                    "location": {"type": "page", "page": bad_page},
                    "required_text": ["47,525"],
                }
            )

    def test_rejects_line_range_end_before_start(self) -> None:
        with pytest.raises(ValidationError):
            RequiredEvidence.model_validate(
                {
                    "document": "doc.md",
                    "location": {"type": "line_range", "start_line": 12, "end_line": 10},
                    "required_text": ["fact"],
                }
            )

    def test_rejects_line_range_non_positive(self) -> None:
        with pytest.raises(ValidationError):
            LineRangeLocation(start_line=0, end_line=5)

    def test_rejects_empty_table_location(self) -> None:
        with pytest.raises(ValidationError):
            TableLocation()

    def test_rejects_blank_table_fields(self) -> None:
        with pytest.raises(ValidationError):
            TableLocation(header="   ")
        with pytest.raises(ValidationError):
            TableLocation(row="")
        with pytest.raises(ValidationError):
            TableLocation(value=" \t ")

    def test_rejects_invalid_table_page(self) -> None:
        with pytest.raises(ValidationError):
            TableLocation(page=0, header="FY 2024")

    @pytest.mark.parametrize("bad_doc", ["", "   ", "\n\t"])
    def test_rejects_blank_document(self, bad_doc: str) -> None:
        with pytest.raises(ValidationError):
            RequiredEvidence.model_validate(
                {
                    "document": bad_doc,
                    "location": {"type": "page", "page": 1},
                    "required_text": ["x"],
                }
            )

    def test_rejects_blank_required_text_item(self) -> None:
        with pytest.raises(ValidationError):
            RequiredEvidence.model_validate(
                {
                    "document": "a.pdf",
                    "location": {"type": "page", "page": 1},
                    "required_text": ["valid", "   "],
                }
            )

    def test_rejects_empty_required_text_on_page_and_line_range(self) -> None:
        with pytest.raises(ValidationError):
            RequiredEvidence.model_validate(
                {
                    "document": "a.pdf",
                    "location": {"type": "page", "page": 2},
                    "required_text": [],
                }
            )
        with pytest.raises(ValidationError):
            RequiredEvidence.model_validate(
                {
                    "document": "a.md",
                    "location": {"type": "line_range", "start_line": 1, "end_line": 3},
                    "required_text": [],
                }
            )

    def test_rejects_empty_required_text_on_table_without_value(self) -> None:
        with pytest.raises(ValidationError):
            RequiredEvidence.model_validate(
                {
                    "document": "a.pdf",
                    "location": {"type": "table", "header": "FY 2024", "row": "Data Center"},
                    "required_text": [],
                }
            )
