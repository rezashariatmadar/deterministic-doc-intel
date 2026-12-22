"""Layout-aware PDF document and table parser."""

import logging
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf as fitz  # PyMuPDF

from app.core.exceptions import DocumentParsingError
from app.services.ingestion.normalizer import clean_text, normalize_table_cell

logger = logging.getLogger(__name__)

# Optional Tier 1 layout engine (pymupdf4llm + pymupdf-layout)
try:
    import pymupdf4llm as _pymupdf4llm
except ImportError:  # pragma: no cover - optional dependency
    _pymupdf4llm = None

# Optional OCR fallback (pytesseract + Pillow + system tesseract binary)
try:
    import pytesseract as _pytesseract
    from PIL import Image as _PILImage
except ImportError:  # pragma: no cover - optional dependency
    _pytesseract = None
    _PILImage = None  # type: ignore[assignment]


_GENERIC_TITLES = frozenset(
    {
        "untitled",
        "untitled document",
        "form 10-k",
        "form 10-k annual report",
        "annual report",
        "document",
        "microsoft word",
        "slide 1",
        "print",
        "noname",
        "pdf document",
    }
)

_FILENAME_EXT_REGEX = re.compile(
    r"\.(?:ps|eps|pdf|doc|docx|txt|html|htm|rtf|tex|dvi)$",
    re.IGNORECASE,
)

_FILING_CODE_PREFIX_REGEX = re.compile(
    r"\b(?:FORM\s+)?(?:10-[KQ]|8-K|20-F|S-1|DEF\s+14A)\b",
    re.IGNORECASE,
)

_COMPANY_HINT_REGEX = re.compile(
    r"\b(?:Inc\.?|Incorporated|Corporation|Corp\.?|Company|Co\.?|LLC|L\.P\.?|PLC|Holdings|Group|Technologies)\b",
    re.IGNORECASE,
)


@dataclass
class StructuralElement:
    """Represents a discrete structural unit (heading, table, prose) extracted from a document."""

    element_type: str  # "heading" | "table" | "prose" | "list"
    text: str
    page_number: int
    heading_level: int = 0  # 1 for H1 (Item/Part), 2 for H2, 3 for H3
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedDocument:
    """Represents a fully parsed document preserving structural hierarchy."""

    title: str
    total_pages: int
    elements: list[StructuralElement] = field(default_factory=list)


class PDFLayoutParser:
    """Parses PDF documents into typed structural elements preserving tables and hierarchy.

    Uses a 2-tier local extraction architecture:
      - Primary tier: ``pymupdf4llm`` (backed by ``pymupdf-layout`` when installed) for
        layout-aware headings, tables, and reading order with bounding boxes preserved.
      - Deterministic fallback tier: ``page.find_tables()`` combined with block-level
        text parsing (``_process_page_blocks``) for ASCII tables and regex headings.
      - Optional OCR fallback: when a page appears scanned/image-only and ``pytesseract``
        plus the ``tesseract`` binary are available, OCRs the page image safely.
    """

    # Heading patterns typical in SEC 10-K and technical reports
    HEADING_H1_REGEX = re.compile(
        r"^(PART\s+[IVX]+|Item\s+\d+[A-Z]?\.\s+.*|FORM\s+10-K|UNITED\s+STATES\s+SECURITIES.*)$",
        re.IGNORECASE,
    )
    HEADING_H2_REGEX = re.compile(
        r"^(Revenue\s+by\s+Reportable\s+Segment|Consolidated\s+Statements\s+of\s+.*|Management's\s+Discussion.*)$",
        re.IGNORECASE,
    )

    # Patterns for repetitive headers and footers that should be stripped
    REPETITIVE_HEADER_FOOTER_REGEX = re.compile(
        r"^(Page\s+\d+|NVIDIA\s+CORPORATION\s+\|\s+\d{4}\s+ANNUAL\s+REPORT)$",
        re.IGNORECASE,
    )

    # Minimum extracted characters before considering a page with images potentially scanned
    OCR_TEXT_CHAR_THRESHOLD = 40

    def __init__(
        self,
        use_layout: bool = True,
        enable_ocr_fallback: bool = True,
    ) -> None:
        self.use_layout = use_layout
        self.enable_ocr_fallback = enable_ocr_fallback

    @staticmethod
    def _is_ocr_available() -> bool:
        """Return True if pytesseract, Pillow, and the tesseract binary are available."""
        return (
            _pytesseract is not None
            and _PILImage is not None
            and shutil.which("tesseract") is not None
        )

    @staticmethod
    def _is_bad_metadata_title(raw_title: str) -> bool:
        """Return True if a PDF metadata title is noisy, generic, or non-descriptive."""
        cleaned = raw_title.strip()
        if len(cleaned) <= 3:
            return True

        lowered = cleaned.lower()
        if lowered in _GENERIC_TITLES:
            return True

        # Reject file/PostScript export names like 'g19_page2.ps'
        if _FILENAME_EXT_REGEX.search(cleaned):
            return True

        # Reject pure numeric / accession ID / punctuation titles (e.g. '0001065280-23-000035')
        if re.fullmatch(r"[\d\s\-_.:/()]+", cleaned):
            return True

        # Reject filing-code + date/timestamp patterns with no real title/company name
        # e.g. '10-K 2023, 09.30.2023-2023-11-02-08-16'
        stripped = _FILING_CODE_PREFIX_REGEX.sub("", cleaned)
        letters_only = re.sub(r"[^A-Za-z]", "", stripped)
        return len(letters_only) <= 2

    @staticmethod
    def _humanize_stem(default_title: str) -> str:
        """Convert a filename stem into a readable fallback title."""
        cleaned = re.sub(r"_+", " ", default_title).strip()
        if not cleaned:
            return "Document"
        if cleaned.islower() or cleaned.isupper():
            return cleaned.title()
        return cleaned

    def parse(self, pdf_path: Path) -> ParsedDocument:
        """Parse a PDF file from disk into a ParsedDocument."""
        if not pdf_path.exists():
            raise DocumentParsingError(
                f"File not found: {pdf_path}",
                filename=pdf_path.name,
            )

        try:
            doc = fitz.open(str(pdf_path))
        except Exception as e:
            raise DocumentParsingError(
                f"Failed to open PDF document: {e}",
                filename=pdf_path.name,
            ) from e

        if doc.needs_pass:
            doc.close()
            raise DocumentParsingError(
                "PDF is password-protected or encrypted.",
                filename=pdf_path.name,
            )

        try:
            total_pages = len(doc)
            elements: list[StructuralElement] = []
            doc_title = self._extract_title(doc, pdf_path.stem)

            for page_idx in range(total_pages):
                page = doc[page_idx]
                page_num = page_idx + 1
                page_elements = self._parse_page(doc, page, page_idx, page_num)
                elements.extend(page_elements)

            return ParsedDocument(
                title=doc_title,
                total_pages=total_pages,
                elements=elements,
            )
        finally:
            doc.close()

    def _parse_page(
        self,
        doc: fitz.Document,
        page: fitz.Page,
        page_idx: int,
        page_num: int,
    ) -> list[StructuralElement]:
        """Parse a single page using OCR fallback (if scanned), Tier 1 layout, or Tier 2."""
        # Optional OCR fallback for scanned / image-only pages
        if self.enable_ocr_fallback and self._is_scanned_page(page):
            ocr_elements = self._parse_page_with_ocr(page, page_num)
            if ocr_elements:
                return ocr_elements

        # Tier 1: pymupdf4llm / pymupdf-layout
        if self.use_layout and _pymupdf4llm is not None:
            try:
                tier1_elements = self._parse_page_with_layout(doc, page_idx, page_num)
                if tier1_elements:
                    return tier1_elements
            except Exception as exc:
                logger.warning(
                    "Tier 1 layout parsing failed on page %d (%s); falling back to Tier 2.",
                    page_num,
                    exc,
                )

        # Tier 2: deterministic fallback (page.find_tables() + block parser)
        return self._parse_page_fallback(page, page_num)

    def _is_scanned_page(self, page: fitz.Page) -> bool:
        """Detect image-only or near-empty text pages that may require OCR."""
        try:
            text = (page.get_text("text") or "").strip()
            if len(text) >= self.OCR_TEXT_CHAR_THRESHOLD:
                return False
            return bool(page.get_images(full=False))
        except Exception:
            return False

    def _parse_page_with_ocr(
        self,
        page: fitz.Page,
        page_num: int,
    ) -> list[StructuralElement]:
        """Run optional pytesseract OCR on a scanned page."""
        if not self._is_ocr_available():
            logger.debug(
                "Skipping OCR on page %d: pytesseract/tesseract is not installed.",
                page_num,
            )
            return []

        try:
            pix = page.get_pixmap(dpi=200)
            mode = "RGBA" if pix.alpha else "RGB"
            img = _PILImage.frombytes(mode, (pix.width, pix.height), pix.samples)
            ocr_text = (_pytesseract.image_to_string(img) or "").strip()
            if not ocr_text:
                return []
            rect = page.rect
            synthetic_block = (
                float(rect.x0),
                float(rect.y0),
                float(rect.x1),
                float(rect.y1),
                ocr_text,
                0,
                0,
            )
            elements = self._process_page_blocks([synthetic_block], page_num)
            for el in elements:
                el.metadata["extraction_tier"] = "ocr"
            return elements
        except Exception as exc:
            logger.warning("OCR fallback failed on page %d: %s", page_num, exc)
            return []

    def _parse_page_with_layout(
        self,
        doc: fitz.Document,
        page_idx: int,
        page_num: int,
    ) -> list[StructuralElement]:
        """Primary tier: extract headings, tables, and prose via pymupdf4llm page_boxes."""
        assert _pymupdf4llm is not None
        chunks = _pymupdf4llm.to_markdown(
            doc,
            pages=[page_idx],
            page_chunks=True,
            use_ocr=False,
            show_progress=False,
        )
        if not chunks:
            return []

        chunk = chunks[0]
        full_text = chunk.get("text") or ""
        page_boxes = chunk.get("page_boxes") or []
        if not page_boxes:
            return []

        elements: list[StructuralElement] = []
        for idx, box in enumerate(page_boxes):
            box_class = str(box.get("class") or "text").lower()
            if box_class in ("page-header", "page-footer"):
                continue

            pos = box.get("pos")
            raw_segment = ""
            if pos and len(pos) == 2:
                start, end = int(pos[0]), int(pos[1])
                if end > start:
                    raw_segment = full_text[start:end].strip()
            if not raw_segment:
                raw_bbox = box.get("bbox")
                if raw_bbox and len(raw_bbox) == 4:
                    clip = fitz.Rect(
                        float(raw_bbox[0]),
                        float(raw_bbox[1]),
                        float(raw_bbox[2]),
                        float(raw_bbox[3]),
                    )
                    raw_segment = (doc[page_idx].get_text("text", clip=clip) or "").strip()
            if not raw_segment:
                continue

            if self.REPETITIVE_HEADER_FOOTER_REGEX.match(raw_segment):
                continue

            bbox_meta = self._extract_layout_box_metadata(box, idx)

            if box_class == "table":
                table_md = self._normalize_layout_table(raw_segment)
                if table_md:
                    table_meta: dict[str, Any] = {
                        "format": "markdown_table",
                        "extraction_tier": "pymupdf4llm",
                    }
                    table_meta.update(self._copy_metadata(bbox_meta))
                    elements.append(
                        StructuralElement(
                            element_type="table",
                            text=table_md,
                            page_number=page_num,
                            heading_level=0,
                            metadata=table_meta,
                        )
                    )
                continue

            if box_class in ("section-header", "title"):
                level, heading_text = self._parse_markdown_heading(raw_segment, box_class)
                if heading_text and not self.REPETITIVE_HEADER_FOOTER_REGEX.match(heading_text):
                    heading_meta = self._copy_metadata(bbox_meta)
                    heading_meta["extraction_tier"] = "pymupdf4llm"
                    elements.append(
                        StructuralElement(
                            element_type="heading",
                            text=heading_text,
                            page_number=page_num,
                            heading_level=level,
                            metadata=heading_meta,
                        )
                    )
                continue

            # Regular text or list-item: strip code fences from stray ASCII border lines,
            # check for embedded ASCII tables and SEC-style headings.
            stripped_segment = self._strip_backtick_fences(raw_segment)
            if self._is_table_block(stripped_segment):
                table_md = self._convert_ascii_table_to_markdown(stripped_segment)
                if table_md:
                    table_meta = {
                        "format": "markdown_table",
                        "extraction_tier": "pymupdf4llm",
                    }
                    table_meta.update(self._copy_metadata(bbox_meta))
                    elements.append(
                        StructuralElement(
                            element_type="table",
                            text=table_md,
                            page_number=page_num,
                            heading_level=0,
                            metadata=table_meta,
                        )
                    )
                continue

            # Drop orphaned ASCII horizontal border artifacts (e.g. "+---+---+")
            if re.fullmatch(r"[+\-=\s]+", stripped_segment):
                continue

            # Reuse line-level heading/prose classification for regex headings (Item 7, etc.)
            synthetic_block = (
                bbox_meta["bbox"]["x0"] if "bbox" in bbox_meta else 0.0,
                bbox_meta["bbox"]["y0"] if "bbox" in bbox_meta else 0.0,
                bbox_meta["bbox"]["x1"] if "bbox" in bbox_meta else 0.0,
                bbox_meta["bbox"]["y1"] if "bbox" in bbox_meta else 0.0,
                stripped_segment,
                bbox_meta.get("block_index", idx),
                0,
            )
            block_elements = self._process_page_blocks([synthetic_block], page_num)
            for el in block_elements:
                el.metadata["extraction_tier"] = "pymupdf4llm"
            elements.extend(block_elements)

        return elements

    def _parse_page_fallback(
        self,
        page: fitz.Page,
        page_num: int,
    ) -> list[StructuralElement]:
        """Deterministic fallback tier: page.find_tables() plus block-level parsing."""
        table_elements: list[StructuralElement] = []
        table_bboxes: list[tuple[float, float, float, float]] = []

        try:
            finder = page.find_tables()
            for t_idx, table in enumerate(getattr(finder, "tables", [])):
                if getattr(table, "row_count", 0) < 2 or getattr(table, "col_count", 0) < 2:
                    continue
                md = (table.to_markdown() or "").strip()
                if not md:
                    continue
                bbox_tuple = tuple(float(v) for v in table.bbox)
                table_bboxes.append(bbox_tuple)  # type: ignore[arg-type]
                table_elements.append(
                    StructuralElement(
                        element_type="table",
                        text=self._clean_markdown_table(md),
                        page_number=page_num,
                        heading_level=0,
                        metadata={
                            "format": "markdown_table",
                            "extraction_tier": "find_tables",
                            "bbox": {
                                "x0": round(bbox_tuple[0], 2),
                                "y0": round(bbox_tuple[1], 2),
                                "x1": round(bbox_tuple[2], 2),
                                "y1": round(bbox_tuple[3], 2),
                            },
                            "block_index": t_idx,
                        },
                    )
                )
        except Exception as exc:
            logger.debug("find_tables failed on page %d: %s", page_num, exc)

        blocks = page.get_text("blocks")
        if table_bboxes:
            blocks = [b for b in blocks if not self._block_overlaps_tables(b, table_bboxes)]

        text_elements = self._process_page_blocks(blocks, page_num)
        for el in text_elements:
            el.metadata.setdefault("extraction_tier", "blocks")

        combined = text_elements + table_elements
        combined.sort(key=lambda el: el.metadata.get("bbox", {}).get("y0", 0.0))
        return combined

    @staticmethod
    def _block_overlaps_tables(
        block: Any,
        table_bboxes: list[tuple[float, float, float, float]],
        overlap_ratio: float = 0.5,
    ) -> bool:
        """Return True if a text block substantially overlaps any extracted table bbox."""
        if len(block) < 4:
            return False
        bx0, by0, bx1, by1 = float(block[0]), float(block[1]), float(block[2]), float(block[3])
        block_area = max((bx1 - bx0) * (by1 - by0), 1.0)
        for tx0, ty0, tx1, ty1 in table_bboxes:
            ix0 = max(bx0, tx0)
            iy0 = max(by0, ty0)
            ix1 = min(bx1, tx1)
            iy1 = min(by1, ty1)
            if ix1 > ix0 and iy1 > iy0:
                inter_area = (ix1 - ix0) * (iy1 - iy0)
                if inter_area / block_area >= overlap_ratio:
                    return True
        return False

    @staticmethod
    def _extract_layout_box_metadata(box: dict[str, Any], fallback_index: int) -> dict[str, Any]:
        """Extract normalized bbox and block_index from a pymupdf4llm page_box dict."""
        meta: dict[str, Any] = {}
        bbox = box.get("bbox")
        if bbox and len(bbox) == 4:
            try:
                x0, y0, x1, y1 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
                meta["bbox"] = {
                    "x0": round(x0, 2),
                    "y0": round(y0, 2),
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                }
            except (ValueError, TypeError):
                pass
        raw_idx = box.get("index", fallback_index)
        try:
            meta["block_index"] = int(raw_idx)
        except (ValueError, TypeError):
            meta["block_index"] = fallback_index
        return meta

    @staticmethod
    def _strip_backtick_fences(text: str) -> str:
        """Remove surrounding triple-backtick code fences emitted by pymupdf4llm."""
        cleaned = text.strip()
        if cleaned.startswith("```") and cleaned.endswith("```"):
            lines = cleaned.splitlines()
            if len(lines) >= 2:
                return "\n".join(lines[1:-1]).strip()
        return cleaned

    @staticmethod
    def _parse_markdown_heading(raw_segment: str, box_class: str) -> tuple[int, str]:
        """Extract heading level (1-3) and clean heading text from a markdown heading."""
        first_line = " ".join(line.strip() for line in raw_segment.splitlines() if line.strip())
        match = re.match(r"^(#{1,6})\s*(.*)$", first_line)
        if match:
            level = min(len(match.group(1)), 3)
            text = match.group(2).strip()
        else:
            level = 1 if box_class == "title" else 2
            text = first_line
        # Unwrap markdown bold/italic markers commonly emitted on PDF headings
        text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
        text = re.sub(r"__(.+?)__", r"\1", text)
        return level, clean_text(text)

    def _normalize_layout_table(self, raw_table: str) -> str:
        """Convert a pymupdf4llm table segment into clean GitHub-Flavored Markdown."""
        # pymupdf4llm wraps ASCII-bordered tables inside backtick spans inside a 1-col table.
        # Unwrap those backtick lines and convert through our ASCII table converter if detected.
        unwrapped_lines: list[str] = []
        had_backtick_ascii = False
        for line in raw_table.splitlines():
            stripped = line.strip()
            if stripped.startswith("|") and "`" in stripped:
                inner = stripped.strip("|")
                for part in inner.split("<br>"):
                    cleaned_part = part.strip().strip("`").strip()
                    if cleaned_part:
                        unwrapped_lines.append(cleaned_part)
                        if cleaned_part.startswith(("+--", "+==")):
                            had_backtick_ascii = True
            else:
                unwrapped_lines.append(stripped)

        candidate = "\n".join(unwrapped_lines)
        if had_backtick_ascii and self._is_table_block(candidate):
            converted = self._convert_ascii_table_to_markdown(candidate)
            if converted:
                return converted

        return self._clean_markdown_table(raw_table)

    @staticmethod
    def _clean_markdown_table(md_table: str) -> str:
        """Normalize <br> tags and extra whitespace in a GFM table."""
        cleaned_lines: list[str] = []
        for line in md_table.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            normalized = stripped.replace("<br>", " ")
            normalized = re.sub(r"[ \t]{2,}", " ", normalized)
            cleaned_lines.append(normalized)
        return "\n".join(cleaned_lines)

    def parse_text_blocks(
        self,
        blocks: list[Any],
        title: str = "Document",
        total_pages: int = 1,
    ) -> ParsedDocument:
        """Helper method for parsing raw blocks (useful for unit testing / empty documents)."""
        elements = self._process_page_blocks(blocks, page_num=1) if blocks else []
        return ParsedDocument(
            title=title,
            total_pages=total_pages,
            elements=elements,
        )

    def _extract_title(self, doc: fitz.Document, default_title: str) -> str:
        """Determine document title from metadata or page 1 prominent text."""
        meta_title = doc.metadata.get("title") if doc.metadata else None
        if meta_title:
            cleaned_meta = str(meta_title).strip()
            if not self._is_bad_metadata_title(cleaned_meta):
                return cleaned_meta

        if len(doc) > 0:
            first_page_text = doc[0].get_text()
            has_form_10k = "FORM 10-K" in first_page_text.upper()
            lines = [line.strip() for line in first_page_text.splitlines() if line.strip()]

            # Look for explicit company name (especially for SEC 10-K filings)
            for line in lines:
                is_nvidia = "NVIDIA" in line.upper()
                is_corp = "CORPORATION" in line.upper() or "CORP" in line.upper()
                if is_nvidia and is_corp:
                    name = clean_text(line)
                    return f"{name} Form 10-K" if has_form_10k else name

            if has_form_10k:
                for line in lines[:40]:
                    if (
                        len(line) <= 100
                        and _COMPANY_HINT_REGEX.search(line)
                        and not self._is_bad_metadata_title(line)
                    ):
                        return f"{clean_text(line)} Form 10-K"
                return self._humanize_stem(default_title)

            # For non-10-K documents, avoid returning generic titles
            for line in lines[:10]:
                if (
                    4 <= len(line) <= 120
                    and not self._is_bad_metadata_title(line)
                    and not self.REPETITIVE_HEADER_FOOTER_REGEX.match(line)
                    and not line.lower().startswith(("provided proper attribution", "http"))
                ):
                    return clean_text(line)

        return self._humanize_stem(default_title)

    def _extract_block_metadata(self, block: Any) -> dict[str, Any]:
        """Extract bounding box and block index from PyMuPDF block tuple."""
        if len(block) >= 6:
            try:
                x0, y0, x1, y1 = (
                    float(block[0]),
                    float(block[1]),
                    float(block[2]),
                    float(block[3]),
                )
                block_no = int(block[5])
                return {
                    "bbox": {
                        "x0": round(x0, 2),
                        "y0": round(y0, 2),
                        "x1": round(x1, 2),
                        "y1": round(y1, 2),
                    },
                    "block_index": block_no,
                }
            except (ValueError, TypeError, IndexError):
                pass
        return {}

    def _copy_metadata(self, metadata: dict[str, Any]) -> dict[str, Any]:
        """Deep copy metadata dictionary with bbox."""
        if not metadata:
            return {}
        copied = dict(metadata)
        if "bbox" in copied and isinstance(copied["bbox"], dict):
            copied["bbox"] = dict(copied["bbox"])
        return copied

    def _create_prose_element(
        self,
        lines: list[str],
        page_num: int,
        block_metadata: dict[str, Any],
    ) -> StructuralElement | None:
        """Create a single cohesive prose element from lines, normalizing hyphenation."""
        if not lines:
            return None
        joined = "\n".join(lines)
        cleaned = clean_text(joined)
        sub_lines = cleaned.splitlines()
        is_list = any(sl.strip().startswith(("-", "*", "•", "1.", "2.")) for sl in sub_lines)
        if not is_list:
            cleaned = " ".join(sub_lines)
        if not cleaned:
            return None
        return StructuralElement(
            element_type="prose",
            text=cleaned,
            page_number=page_num,
            heading_level=0,
            metadata=self._copy_metadata(block_metadata),
        )

    def _process_page_blocks(
        self,
        blocks: list[Any],
        page_num: int,
    ) -> list[StructuralElement]:
        """Process text blocks of a page, classifying them into headings, tables, or prose."""
        page_elements: list[StructuralElement] = []

        for block in blocks:
            # block[4] contains the block text
            block_text = block[4].strip()
            if not block_text:
                continue

            # Strip repeating page footers/headers (e.g. "Page 45", "NVIDIA CORP | 2024 REPORT")
            if self.REPETITIVE_HEADER_FOOTER_REGEX.match(block_text):
                continue

            block_metadata = self._extract_block_metadata(block)

            # 1. Detect Tables: ASCII table markers (+--- or | col |)
            if self._is_table_block(block_text):
                table_md = self._convert_ascii_table_to_markdown(block_text)
                if table_md:
                    table_meta: dict[str, Any] = {"format": "markdown_table"}
                    if block_metadata:
                        table_meta.update(self._copy_metadata(block_metadata))
                    page_elements.append(
                        StructuralElement(
                            element_type="table",
                            text=table_md,
                            page_number=page_num,
                            heading_level=0,
                            metadata=table_meta,
                        )
                    )
                continue

            # 2. Process block lines: accumulate cohesive prose paragraphs and detect headings
            lines = [line.strip() for line in block_text.splitlines() if line.strip()]
            prose_lines: list[str] = []

            for line in lines:
                # Skip repeating header/footer line-level
                if self.REPETITIVE_HEADER_FOOTER_REGEX.match(line):
                    continue

                if self.HEADING_H1_REGEX.match(line):
                    prose_el = self._create_prose_element(prose_lines, page_num, block_metadata)
                    if prose_el:
                        page_elements.append(prose_el)
                    prose_lines.clear()
                    page_elements.append(
                        StructuralElement(
                            element_type="heading",
                            text=clean_text(line),
                            page_number=page_num,
                            heading_level=1,
                            metadata=self._copy_metadata(block_metadata),
                        )
                    )
                elif self.HEADING_H2_REGEX.match(line):
                    prose_el = self._create_prose_element(prose_lines, page_num, block_metadata)
                    if prose_el:
                        page_elements.append(prose_el)
                    prose_lines.clear()
                    page_elements.append(
                        StructuralElement(
                            element_type="heading",
                            text=clean_text(line),
                            page_number=page_num,
                            heading_level=2,
                            metadata=self._copy_metadata(block_metadata),
                        )
                    )
                else:
                    prose_lines.append(line)

            prose_el = self._create_prose_element(prose_lines, page_num, block_metadata)
            if prose_el:
                page_elements.append(prose_el)

        return page_elements

    def _is_table_block(self, text: str) -> bool:
        """Check if a text block contains a structured table (ASCII grid or pipe delimited)."""
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if len(lines) < 3:
            return False

        pipe_lines = sum(1 for line in lines if line.startswith("|") and line.endswith("|"))
        border_lines = sum(1 for line in lines if line.startswith("+--") or line.startswith("+=="))

        return pipe_lines >= 2 or (border_lines >= 2 and pipe_lines >= 1)

    def _convert_ascii_table_to_markdown(self, raw_table_text: str) -> str:
        """Convert an ASCII bordered table into clean GitHub-Flavored Markdown."""
        lines = [line.strip() for line in raw_table_text.splitlines() if line.strip()]
        data_rows: list[list[str]] = []

        for line in lines:
            # Skip horizontal separator rows (+---+---+)
            if line.startswith("+") and ("-" in line or "=" in line):
                continue

            if line.startswith("|") and line.endswith("|"):
                # Split columns by pipe and normalize cell content
                raw_cells = line[1:-1].split("|")
                cleaned_cells = [normalize_table_cell(c) for c in raw_cells]
                data_rows.append(cleaned_cells)

        if not data_rows:
            return ""

        # Format as Markdown table: header row + separator row + data rows
        header_row = "| " + " | ".join(data_rows[0]) + " |"
        col_count = len(data_rows[0])
        separator_row = "| " + " | ".join(["---"] * col_count) + " |"

        body_rows = ["| " + " | ".join(row) + " |" for row in data_rows[1:]]

        return "\n".join([header_row, separator_row, *body_rows])
