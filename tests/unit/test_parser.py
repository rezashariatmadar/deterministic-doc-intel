"""Unit tests for layout-aware PDF and table parsing."""

from pathlib import Path

import pymupdf as fitz
import pytest

from app.core.exceptions import DocumentParsingError
from app.services.ingestion.parser import ParsedDocument, PDFLayoutParser


def test_parser_extracts_structural_elements() -> None:
    pdf_path = Path("data/raw_corpus/nvidia_10k_sample.pdf")
    parser = PDFLayoutParser()
    parsed: ParsedDocument = parser.parse(pdf_path)

    assert parsed.total_pages == 3
    assert len(parsed.elements) > 0
    assert "NVIDIA" in parsed.title

    # Check structural element types
    element_types = {el.element_type for el in parsed.elements}
    assert "heading" in element_types
    assert "table" in element_types
    assert "prose" in element_types

    # Verify table element properties
    tables = [el for el in parsed.elements if el.element_type == "table"]
    assert len(tables) >= 2, "Must extract at least two financial tables"

    # Verify table content contains key numbers
    segment_table = tables[0]
    assert "Data Center" in segment_table.text
    assert "47,525" in segment_table.text
    assert segment_table.page_number in [2, 45]

    # Verify heading hierarchy extraction
    headings = [el for el in parsed.elements if el.element_type == "heading"]
    assert any("Item 1" in h.text or "Item 7" in h.text for h in headings)


def test_parser_handles_empty_or_nonexistent_gracefully() -> None:
    parser = PDFLayoutParser()
    empty_doc = parser.parse_text_blocks([], title="Empty Document", total_pages=0)
    assert empty_doc.total_pages == 0
    assert len(empty_doc.elements) == 0


def test_parser_extracts_bbox_and_block_index(sample_pdf_path: Path) -> None:
    parser = PDFLayoutParser()
    doc = parser.parse(sample_pdf_path)
    assert len(doc.elements) > 0
    prose_elements = [el for el in doc.elements if el.element_type == "prose"]
    assert len(prose_elements) > 0
    first = prose_elements[0]
    assert "bbox" in first.metadata
    bbox = first.metadata["bbox"]
    assert all(k in bbox for k in ("x0", "y0", "x1", "y1"))
    assert bbox["x1"] > bbox["x0"]
    assert "block_index" in first.metadata
    assert isinstance(first.metadata["block_index"], int)


def test_parser_preserves_paragraph_cohesion_and_hyphenation() -> None:
    parser = PDFLayoutParser()
    block = (
        0,
        0,
        100,
        100,
        "This is an oper-\nating expense and capital investment\nfor data center computing.",
        0,
        0,
    )
    parsed = parser.parse_text_blocks([block])
    assert len(parsed.elements) == 1
    el = parsed.elements[0]
    assert el.element_type == "prose"
    assert "operating" in el.text
    assert "\n\n" not in el.text


def test_parser_rejects_password_protected_pdf(tmp_path: Path) -> None:
    # Create an encrypted PDF requiring a password
    pdf_path = tmp_path / "encrypted.pdf"
    encryption_flag = getattr(fitz, "PDF_ENCRYPT_AES_256", 4)
    doc = fitz.open()  # type: ignore[no-untyped-call]
    doc.new_page()
    doc.save(  # type: ignore[no-untyped-call]
        str(pdf_path),
        encryption=encryption_flag,
        user_pw="secret123",
        owner_pw="master123",
    )
    doc.close()  # type: ignore[no-untyped-call]

    parser = PDFLayoutParser()
    with pytest.raises(DocumentParsingError) as exc_info:
        parser.parse(pdf_path)
    err = str(exc_info.value).lower()
    assert "password-protected" in err or "encrypted" in err


def test_parser_rejects_numeric_accession_metadata_title(tmp_path: Path) -> None:
    pdf_path = tmp_path / "NETFLIX_2022_10K.pdf"
    doc = fitz.open()  # type: ignore[no-untyped-call]
    page = doc.new_page()
    page.insert_text((72, 72), "Netflix, Inc. Annual Report Summary")
    doc.set_metadata({"title": "0001065280-23-000035"})
    doc.save(str(pdf_path))  # type: ignore[no-untyped-call]
    doc.close()  # type: ignore[no-untyped-call]

    parsed = PDFLayoutParser().parse(pdf_path)
    assert parsed.title != "0001065280-23-000035"
    assert "Netflix" in parsed.title


def _build_drawn_table_pdf(pdf_path: Path) -> Path:
    """Create a real vector-bordered PDF table (no ASCII pipe borders)."""
    doc = fitz.open()  # type: ignore[no-untyped-call]
    page = doc.new_page(width=612, height=792)

    page.insert_text((50, 60), "Consolidated Segment Revenue", fontsize=16)

    # Table grid: 4 rows x 3 columns
    col_x = [50, 250, 380, 510]
    row_y = [100, 125, 150, 175, 200]
    for y in row_y:
        page.draw_line((col_x[0], y), (col_x[-1], y))
    for x in col_x:
        page.draw_line((x, row_y[0]), (x, row_y[-1]))

    rows = [
        ["Segment", "FY2023 ($M)", "FY2022 ($M)"],
        ["Cloud", "24,500", "18,200"],
        ["Hardware", "11,300", "10,900"],
        ["Total", "35,800", "29,100"],
    ]
    for r_idx, row in enumerate(rows):
        y_text = row_y[r_idx] + 17
        for c_idx, cell in enumerate(row):
            page.insert_text((col_x[c_idx] + 8, y_text), cell, fontsize=11)

    page.insert_text((50, 240), "All figures are reported in millions of dollars.", fontsize=10)
    doc.save(str(pdf_path))  # type: ignore[no-untyped-call]
    doc.close()  # type: ignore[no-untyped-call]
    return pdf_path


def test_parser_extracts_real_pdf_table_both_tiers(tmp_path: Path) -> None:
    """Verify real vector-grid PDF tables are extracted by both Tier 1 and Tier 2."""
    pdf_path = _build_drawn_table_pdf(tmp_path / "vector_table.pdf")

    for use_layout in (True, False):
        parser = PDFLayoutParser(use_layout=use_layout)
        parsed = parser.parse(pdf_path)

        tables = [el for el in parsed.elements if el.element_type == "table"]
        assert len(tables) >= 1, f"Expected table with use_layout={use_layout}"
        table_text = tables[0].text
        assert "Cloud" in table_text
        assert "24,500" in table_text
        assert "35,800" in table_text
        assert "bbox" in tables[0].metadata
        assert tables[0].metadata["bbox"]["x1"] > tables[0].metadata["bbox"]["x0"]


def test_parser_tier1_failure_falls_back_to_tier2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify per-page Tier 1 exceptions fall back cleanly to Tier 2."""
    pdf_path = _build_drawn_table_pdf(tmp_path / "fallback_table.pdf")
    parser = PDFLayoutParser(use_layout=True)

    def _boom(*args: object, **kwargs: object) -> list[object]:
        raise RuntimeError("Simulated Tier 1 failure")

    monkeypatch.setattr(parser, "_parse_page_with_layout", _boom)
    parsed = parser.parse(pdf_path)
    tables = [el for el in parsed.elements if el.element_type == "table"]
    assert len(tables) >= 1
    assert tables[0].metadata.get("extraction_tier") == "find_tables"
    assert "24,500" in tables[0].text


def test_parser_ocr_fallback_skips_gracefully_when_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify image-only pages do not crash when pytesseract is unavailable."""
    pdf_path = tmp_path / "scanned.pdf"
    doc = fitz.open()  # type: ignore[no-untyped-call]
    page = doc.new_page(width=400, height=400)
    # Insert a tiny 2x2 RGB pixmap image so page.get_images() is non-empty
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 2, 2), False)
    pix.clear_with(255)
    page.insert_image(fitz.Rect(10, 10, 200, 200), pixmap=pix)
    doc.save(str(pdf_path))  # type: ignore[no-untyped-call]
    doc.close()  # type: ignore[no-untyped-call]

    parser = PDFLayoutParser(enable_ocr_fallback=True)
    monkeypatch.setattr(PDFLayoutParser, "_is_ocr_available", staticmethod(lambda: False))
    parsed = parser.parse(pdf_path)
    assert parsed.total_pages == 1


@pytest.mark.parametrize(
    ("bad_meta", "body_text", "stem", "expected_substr", "forbidden"),
    [
        (
            "10-K 2023, 09.30.2023-2023-11-02-08-16",
            "FORM 10-K\nApple Inc.\nAnnual Report",
            "Apple_10-K-Q4-2023-As-Filed",
            "Apple Inc.",
            "09.30.2023",
        ),
        (
            "Form 10-K Annual Report",
            "FORM 10-K\nMicrosoft Corporation",
            "MSFT_2023_10K",
            "Microsoft",
            "Form 10-K Annual Report",
        ),
        (
            "Untitled",
            "Harmonized Tariff Schedule Summary",
            "HTS_2026",
            "Harmonized Tariff Schedule",
            "Untitled",
        ),
        (
            "g19_page2.ps",
            "Consumer Credit\nFederal Reserve Statistical Release",
            "g19",
            "Consumer Credit",
            ".ps",
        ),
        (
            "0001018724-23-000004",
            "FORM 10-K\nAMAZON.COM, INC.",
            "AMAZON_2022_10K",
            "AMAZON.COM, INC.",
            "0001018724",
        ),
    ],
)
def test_parser_rejects_bad_metadata_titles(
    tmp_path: Path,
    bad_meta: str,
    body_text: str,
    stem: str,
    expected_substr: str,
    forbidden: str,
) -> None:
    pdf_path = tmp_path / f"{stem}.pdf"
    doc = fitz.open()  # type: ignore[no-untyped-call]
    page = doc.new_page()
    page.insert_text((72, 72), body_text)
    doc.set_metadata({"title": bad_meta})
    doc.save(str(pdf_path))  # type: ignore[no-untyped-call]
    doc.close()  # type: ignore[no-untyped-call]

    parsed = PDFLayoutParser().parse(pdf_path)
    assert parsed.title != forbidden
    assert forbidden not in parsed.title
    assert expected_substr in parsed.title


@pytest.mark.parametrize(
    "good_meta",
    [
        "10-K - 02/27/2023 - Advanced Micro Devices, Inc.",
        "Adam: A Method for Stochastic Optimization",
    ],
)
def test_parser_preserves_good_metadata_titles(tmp_path: Path, good_meta: str) -> None:
    pdf_path = tmp_path / "good_meta.pdf"
    doc = fitz.open()  # type: ignore[no-untyped-call]
    page = doc.new_page()
    page.insert_text((72, 72), "Some body content.")
    doc.set_metadata({"title": good_meta})
    doc.save(str(pdf_path))  # type: ignore[no-untyped-call]
    doc.close()  # type: ignore[no-untyped-call]

    parsed = PDFLayoutParser().parse(pdf_path)
    assert parsed.title == good_meta


def test_parser_recovers_dropped_pymupdf4llm_page_boxes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recover text when pymupdf4llm emits an empty pos span for an overflowing bbox."""
    import app.services.ingestion.parser as parser_mod

    pdf_path = tmp_path / "overflow.pdf"
    doc = fitz.open()  # type: ignore[no-untyped-call]
    page = doc.new_page()
    page.insert_text((54, 120), "Data Center revenue rose 217% year-over-year to $47.5 billion.")
    doc.save(str(pdf_path))  # type: ignore[no-untyped-call]
    doc.close()  # type: ignore[no-untyped-call]

    class _FakeLLM:
        @staticmethod
        def to_markdown(*args: object, **kwargs: object) -> list[dict[str, object]]:
            return [
                {
                    "text": "",
                    "page_boxes": [
                        {
                            "index": 0,
                            "class": "list-item",
                            "bbox": (54, 100, 620, 135),
                            "pos": (0, 0),
                        }
                    ],
                }
            ]

    monkeypatch.setattr(parser_mod, "_pymupdf4llm", _FakeLLM())
    parsed = PDFLayoutParser(use_layout=True, enable_ocr_fallback=False).parse(pdf_path)
    joined = "\n".join(el.text for el in parsed.elements)
    assert "Data Center revenue rose 217%" in joined
    assert "$47.5 billion" in joined
