"""Information Retrieval (IR) metrics and ablation evaluation service."""

import json
import logging
import math
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeGuard

from evals.schemas import (
    EvidenceLocation,
    GoldenDataset,
    GoldenQuery,
    LineRangeLocation,
    PageLocation,
    RequiredEvidence,
    TableLocation,
)

logger = logging.getLogger(__name__)

_FILE_EXT_RE = re.compile(r"^[A-Za-z0-9]{1,10}$")
_MARKDOWN_SEP_CELL_RE = re.compile(r"^:?-{1,}:?$")


@dataclass(frozen=True)
class DocumentResolution:
    """Result of resolving a raw document reference against an optional corpus manifest."""

    raw_name: str
    canonical: str | None
    status: Literal["resolved", "ambiguous", "unresolved"]
    candidates: tuple[str, ...] = ()


@dataclass(frozen=True)
class QueryEvidenceAudit:
    """Audit summary describing document resolution and ambiguity status for a query."""

    query_id: str
    uses_explicit_targets: bool
    needs_review: bool
    reasons: tuple[str, ...]
    unresolved_documents: tuple[str, ...]
    ambiguous_documents: tuple[str, ...]
    resolved_documents: dict[str, str]
    unresolved_count: int
    ambiguous_count: int


CONFIG_ALIASES: dict[str, str] = {
    "dense": "dense",
    "dense_only": "dense",
    "dense_flat": "dense",
    "sparse": "sparse",
    "sparse_only": "sparse",
    "sparse_bm25": "sparse",
    "hybrid_flat": "hybrid_flat",
    "hybrid_rrf_flat": "hybrid_flat",
    "hybrid_hierarchical_rerank": "hybrid_hierarchical_rerank",
    "hybrid_hierarchical": "hybrid_hierarchical_rerank",
    "full_pipeline": "full_pipeline",
    "full": "full_pipeline",
}

ABLATION_CONFIGS: dict[str, dict[str, Any]] = {
    "dense": {
        "search_mode": "dense",
        "resolve_parents": False,
        "enable_reranker": False,
        "enable_query_rewrite": False,
    },
    "sparse": {
        "search_mode": "sparse",
        "resolve_parents": False,
        "enable_reranker": False,
        "enable_query_rewrite": False,
    },
    "hybrid_flat": {
        "search_mode": "hybrid",
        "resolve_parents": False,
        "enable_reranker": False,
        "enable_query_rewrite": False,
    },
    "hybrid_hierarchical_rerank": {
        "search_mode": "hybrid",
        "resolve_parents": True,
        "enable_reranker": True,
        "enable_query_rewrite": False,
    },
    "full_pipeline": {
        "search_mode": "hybrid",
        "resolve_parents": True,
        "enable_reranker": True,
        "enable_query_rewrite": True,
    },
}


def _norm_identity(value: str) -> str:
    """Normalize text for deterministic identity and substring comparison."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value).casefold()).strip()


def _basename(name: str) -> str:
    """Strip any POSIX or Windows directory prefix from a document name."""
    return name.replace("\\", "/").rsplit("/", 1)[-1].strip()


def _has_file_extension(base: str) -> bool:
    """Return True when a basename ends with a non-empty alphanumeric file extension."""
    dot = base.rfind(".")
    if dot <= 0 or dot >= len(base) - 1:
        return False
    suffix = base[dot + 1 :]
    return _FILE_EXT_RE.fullmatch(suffix) is not None


def _is_valid_pos_int(value: Any) -> TypeGuard[int]:
    """Return True strictly for non-bool positive integers."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _coerce_manifest(
    manifest: Mapping[str, Any] | Path | str | None,
) -> Mapping[str, Any] | None:
    """Load a manifest JSON file path into a mapping when needed."""
    if manifest is None:
        return None
    if isinstance(manifest, Mapping):
        return manifest
    loaded = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if not isinstance(loaded, Mapping):
        raise ValueError("Manifest JSON must be an object containing a 'documents' list.")
    return loaded


def _manifest_entries(manifest: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Return valid document entries from a loaded manifest mapping."""
    raw_docs = manifest.get("documents", [])
    if not isinstance(raw_docs, list):
        return []
    entries: list[Mapping[str, Any]] = []
    for item in raw_docs:
        if isinstance(item, Mapping):
            filename = item.get("filename")
            if isinstance(filename, str) and filename.strip():
                entries.append(item)
    return entries


def _resolution_from_matches(raw_name: str, matches: list[str]) -> DocumentResolution:
    """Build a resolved or ambiguous DocumentResolution from candidate canonical filenames."""
    unique = sorted(set(matches))
    if len(unique) == 1:
        return DocumentResolution(
            raw_name=raw_name,
            canonical=unique[0],
            status="resolved",
            candidates=(unique[0],),
        )
    return DocumentResolution(
        raw_name=raw_name,
        canonical=None,
        status="ambiguous",
        candidates=tuple(unique),
    )


def resolve_document_identity(
    name: str,
    manifest: Mapping[str, Any] | Path | str | None = None,
) -> DocumentResolution:
    """
    Resolve a document reference against an optional corpus manifest using strict priority tiers:
    1. Exact normalized filename (basename)
    2. Exact normalized title
    3. Exact normalized entry in optional aliases list
    4. Exact normalized filename stem (only when input basename has no file extension)
    """
    base = _basename(name)
    norm_base = _norm_identity(base)
    if not norm_base:
        return DocumentResolution(
            raw_name=name,
            canonical=None,
            status="unresolved",
            candidates=(),
        )

    loaded_manifest = _coerce_manifest(manifest)
    if loaded_manifest is None:
        return DocumentResolution(
            raw_name=name,
            canonical=norm_base,
            status="resolved",
            candidates=(base,),
        )

    entries = _manifest_entries(loaded_manifest)

    # Tier 1: exact normalized filename (basename)
    filename_matches = [
        str(entry["filename"])
        for entry in entries
        if _norm_identity(_basename(str(entry["filename"]))) == norm_base
    ]
    if filename_matches:
        return _resolution_from_matches(name, filename_matches)

    # Tier 2: exact normalized title
    title_matches = [
        str(entry["filename"])
        for entry in entries
        if isinstance(entry.get("title"), str) and _norm_identity(str(entry["title"])) == norm_base
    ]
    if title_matches:
        return _resolution_from_matches(name, title_matches)

    # Tier 3: exact normalized alias
    alias_matches: list[str] = []
    for entry in entries:
        aliases = entry.get("aliases")
        if isinstance(aliases, (list, tuple, set)) and any(
            isinstance(alias, str) and _norm_identity(alias) == norm_base for alias in aliases
        ):
            alias_matches.append(str(entry["filename"]))
    if alias_matches:
        return _resolution_from_matches(name, alias_matches)

    # Tier 4: exact normalized filename stem (only when input has no file extension)
    if "." not in base:
        stem_matches: list[str] = []
        for entry in entries:
            entry_base = _basename(str(entry["filename"]))
            stem = entry_base.rsplit(".", 1)[0] if "." in entry_base else entry_base
            if _norm_identity(stem) == norm_base:
                stem_matches.append(str(entry["filename"]))
        if stem_matches:
            return _resolution_from_matches(name, stem_matches)

    return DocumentResolution(
        raw_name=name,
        canonical=None,
        status="unresolved",
        candidates=(),
    )


def audit_query_evidence(
    query: GoldenQuery,
    manifest: Mapping[str, Any] | Path | str | None = None,
) -> QueryEvidenceAudit:
    """Audit document resolution and legacy ambiguity conditions for a GoldenQuery."""
    uses_explicit = bool(query.required_evidence)
    if not query.is_answerable:
        return QueryEvidenceAudit(
            query_id=query.id,
            uses_explicit_targets=uses_explicit,
            needs_review=False,
            reasons=(),
            unresolved_documents=(),
            ambiguous_documents=(),
            resolved_documents={},
            unresolved_count=0,
            ambiguous_count=0,
        )

    loaded_manifest = _coerce_manifest(manifest)
    raw_docs = (
        [target.document for target in query.required_evidence]
        if uses_explicit
        else list(query.expected_documents)
    )
    unique_docs: list[str] = []
    seen_docs: set[str] = set()
    for doc in raw_docs:
        if doc not in seen_docs:
            seen_docs.add(doc)
            unique_docs.append(doc)

    resolved_documents: dict[str, str] = {}
    unresolved_documents: list[str] = []
    ambiguous_documents: list[str] = []
    distinct_identities: set[str] = set()

    for doc in unique_docs:
        resolution = resolve_document_identity(doc, manifest=loaded_manifest)
        if resolution.status == "resolved" and resolution.canonical is not None:
            resolved_documents[doc] = resolution.canonical
            distinct_identities.add(resolution.canonical)
        elif resolution.status == "ambiguous":
            ambiguous_documents.append(doc)
            distinct_identities.add(_norm_identity(_basename(doc)))
        else:
            unresolved_documents.append(doc)
            distinct_identities.add(_norm_identity(_basename(doc)))

    reasons: list[str] = []
    if unresolved_documents:
        reasons.append(f"Unresolved document reference(s): {', '.join(unresolved_documents)}")
    if ambiguous_documents:
        reasons.append(f"Ambiguous document reference(s): {', '.join(ambiguous_documents)}")

    if not uses_explicit:
        if len(distinct_identities) > 1:
            reasons.append(
                "Legacy query references multiple documents without explicit "
                "required_evidence targets."
            )
        if len(query.expected_pages) > 1 and len(query.required_substrings) > 1:
            reasons.append(
                "Legacy query combines multiple expected_pages and required_substrings "
                "without explicit bindings."
            )
        if query.category == "tabular_numerical" and len(query.required_substrings) > 1:
            reasons.append(
                "Legacy tabular_numerical query has multiple required_substrings "
                "without explicit table bindings."
            )

    return QueryEvidenceAudit(
        query_id=query.id,
        uses_explicit_targets=uses_explicit,
        needs_review=bool(reasons),
        reasons=tuple(reasons),
        unresolved_documents=tuple(unresolved_documents),
        ambiguous_documents=tuple(ambiguous_documents),
        resolved_documents=resolved_documents,
        unresolved_count=len(unresolved_documents),
        ambiguous_count=len(ambiguous_documents),
    )


def _matches_document(candidate: str, expected: str) -> bool:
    """Check if candidate document name/title matches an expected document entry."""
    c = candidate.strip().lower()
    e = expected.strip().lower()
    if not c or not e:
        return False
    if c == e:
        return True
    c_base = c.rsplit("/", 1)[-1]
    e_base = e.rsplit("/", 1)[-1]
    if c_base == e_base:
        return True
    return c_base.removesuffix(".pdf") == e_base.removesuffix(".pdf")


def _get_chunk_doc_names(chunk: Any) -> list[str]:
    """Extract candidate document names and titles from a retrieved chunk object."""
    names: list[str] = []
    for attr in ("document_title", "filename", "doc_title", "document_name", "title"):
        val = getattr(chunk, attr, None)
        if isinstance(val, str) and val.strip():
            names.append(val.strip())

    meta = getattr(chunk, "metadata", None)
    if isinstance(meta, dict):
        for key in ("filename", "file_name", "document_title", "title", "doc_title"):
            val = meta.get(key)
            if isinstance(val, str) and val.strip():
                names.append(val.strip())

    doc_obj = getattr(chunk, "document", None)
    if doc_obj is not None:
        for attr in ("title", "filename"):
            val = getattr(doc_obj, attr, None)
            if isinstance(val, str) and val.strip():
                names.append(val.strip())

    return names


def _matches_expected_documents(
    chunk: Any, expected_documents: list[str], manifest: Mapping[str, Any] | None = None
) -> bool:
    """Check whether chunk matches any expected document."""
    if manifest is not None:
        return any(
            _chunk_matches_target_document(chunk, doc, manifest) for doc in expected_documents
        )
    if not expected_documents:
        return False
    chunk_names = _get_chunk_doc_names(chunk)
    # An explicit filename takes precedence over a potentially stale title.
    files = [name for name in expected_documents if _has_file_extension(_basename(name))]
    if files and any(
        _has_file_extension(_basename(name))
        and not any(_matches_document(name, exp) for exp in files)
        for name in chunk_names
    ):
        return False
    for name in chunk_names:
        for exp in expected_documents:
            if _matches_document(name, exp):
                return True
    return False


def _chunk_matches_target_document(
    chunk: Any,
    target_doc: str,
    manifest: Mapping[str, Any] | None = None,
) -> bool:
    """Check whether chunk unambiguously matches target_doc with no conflicting identity."""
    chunk_names = _get_chunk_doc_names(chunk)
    if not chunk_names:
        return False

    if manifest is not None:
        target_res = resolve_document_identity(target_doc, manifest=manifest)
        if target_res.status != "resolved" or target_res.canonical is None:
            return False

        matched_canonical = False
        for name in chunk_names:
            res = resolve_document_identity(name, manifest=manifest)
            if res.status != "resolved" and _has_file_extension(_basename(name)):
                return False
            if res.status == "resolved":
                if res.canonical == target_res.canonical:
                    matched_canonical = True
                else:
                    return False
        return matched_canonical

    target_base = _norm_identity(_basename(target_doc))
    if not target_base:
        return False

    matched = False
    for name in chunk_names:
        base = _basename(name)
        norm_base = _norm_identity(base)
        if not norm_base:
            continue
        if _has_file_extension(base) and norm_base != target_base:
            return False
        if norm_base == target_base:
            matched = True
    return matched


def _get_page_range(chunk: Any) -> tuple[int | None, int | None]:
    """Extract 1-based start and end page numbers from chunk."""
    p_start = getattr(chunk, "page_start", None)
    p_end = getattr(chunk, "page_end", None)
    if p_start is None:
        p_start = getattr(chunk, "page", None)
    if p_start is None:
        p_start = getattr(chunk, "page_number", None)
    if p_end is None:
        p_end = p_start
    return p_start, p_end


def _get_line_range(chunk: Any) -> tuple[int | None, int | None]:
    """Extract native 1-based inclusive line range from chunk attributes or metadata."""
    start = getattr(chunk, "line_start", None)
    end = getattr(chunk, "line_end", None)
    if start is None and end is None:
        start = getattr(chunk, "start_line", None)
        end = getattr(chunk, "end_line", None)
    if start is None and end is None:
        meta = getattr(chunk, "metadata", None)
        if isinstance(meta, Mapping):
            if "line_start" in meta or "line_end" in meta:
                start = meta.get("line_start")
                end = meta.get("line_end")
            elif "start_line" in meta or "end_line" in meta:
                start = meta.get("start_line")
                end = meta.get("end_line")
    return start, end


def _get_chunk_text(chunk: Any) -> str:
    """Extract raw or contextual text from chunk."""
    text = getattr(chunk, "text", None)
    if isinstance(text, str) and text.strip():
        return text
    raw = getattr(chunk, "raw_text", None)
    if isinstance(raw, str) and raw.strip():
        return raw
    return ""


def _split_markdown_row(line: str) -> list[str] | None:
    """Split a Markdown pipe table row into trimmed cells, or return None if not pipe-delimited."""
    stripped = line.strip()
    if "|" not in stripped:
        return None
    parts = re.split(r"(?<!\\)\|", stripped)
    if stripped.startswith("|") and parts:
        parts = parts[1:]
    if stripped.endswith("|") and parts:
        parts = parts[:-1]
    if not parts:
        return None
    return [part.replace(r"\|", "|").strip() for part in parts]


def _is_markdown_separator_row(line: str, expected_cols: int) -> bool:
    """Return True if line is a valid Markdown table separator matching expected_cols."""
    stripped = line.strip()
    if "|" not in stripped or "-" not in stripped:
        return False
    if not re.fullmatch(r"[\s|:\-]+", stripped):
        return False
    cells = _split_markdown_row(stripped)
    if cells is None or len(cells) != expected_cols:
        return False
    return all(_MARKDOWN_SEP_CELL_RE.fullmatch(cell) is not None for cell in cells)


def _parse_metadata_table(raw_table: Mapping[str, Any]) -> tuple[list[str], list[list[str]]] | None:
    """Parse a structured table dictionary from chunk metadata."""
    headers_raw = raw_table.get("headers")
    rows_raw = raw_table.get("rows")
    if (
        not isinstance(headers_raw, list)
        or not headers_raw
        or not isinstance(rows_raw, list)
        or not rows_raw
    ):
        return None

    headers = [str(header) for header in headers_raw]
    norm_headers = [_norm_identity(header) for header in headers]
    rows: list[list[str]] = []

    for row_item in rows_raw:
        if isinstance(row_item, (list, tuple)):
            rows.append([str(cell) for cell in row_item])
        elif isinstance(row_item, Mapping):
            norm_map = {_norm_identity(str(k)): str(v) for k, v in row_item.items()}
            rows.append([norm_map.get(nh, "") for nh in norm_headers])

    if not rows:
        return None
    return headers, rows


def _extract_structured_tables(chunk: Any) -> list[tuple[list[str], list[list[str]]]]:
    """Extract structured tables only from chunk metadata or Markdown pipe tables."""
    tables: list[tuple[list[str], list[list[str]]]] = []

    meta = getattr(chunk, "metadata", None)
    if isinstance(meta, Mapping):
        single = meta.get("table")
        if isinstance(single, Mapping):
            parsed = _parse_metadata_table(single)
            if parsed is not None:
                tables.append(parsed)
        multi = meta.get("tables")
        if isinstance(multi, list):
            for item in multi:
                if isinstance(item, Mapping):
                    parsed = _parse_metadata_table(item)
                    if parsed is not None:
                        tables.append(parsed)

    text = _get_chunk_text(chunk)
    if text:
        lines = text.splitlines()
        idx = 0
        while idx < len(lines) - 2:
            headers = _split_markdown_row(lines[idx])
            if headers is not None and _is_markdown_separator_row(lines[idx + 1], len(headers)):
                data_rows: list[list[str]] = []
                row_idx = idx + 2
                while row_idx < len(lines):
                    row_line = lines[row_idx]
                    if not row_line.strip():
                        break
                    if _is_markdown_separator_row(row_line, len(headers)):
                        break
                    row_cells = _split_markdown_row(row_line)
                    if row_cells is None:
                        break
                    data_rows.append(row_cells)
                    row_idx += 1
                if data_rows:
                    tables.append((headers, data_rows))
                    idx = row_idx
                    continue
            idx += 1

    return tables


def _table_value_matches(cell: str, expected: str) -> bool:
    """Match a table cell value against expected text with numeric boundary safety."""
    cell_norm = _norm_identity(cell)
    exp_norm = _norm_identity(expected)
    if not exp_norm:
        return False
    if cell_norm == exp_norm:
        return True
    return any(ch.isdigit() for ch in exp_norm) and _text_contains_snippet(cell_norm, exp_norm)


def _matches_table_location(chunk: Any, location: TableLocation, required_text: list[str]) -> bool:
    """Verify page, row, column header, and cell value constraints in the same table."""
    if location.page is not None:
        p_start, p_end = _get_page_range(chunk)
        if not (_is_valid_pos_int(p_start) and _is_valid_pos_int(p_end)):
            return False
        if not (p_start == location.page and p_end == location.page):
            return False

    tables = _extract_structured_tables(chunk)
    if not tables:
        return False

    target_header = _norm_identity(location.header) if location.header is not None else None
    target_row = _norm_identity(location.row) if location.row is not None else None

    for headers, data_rows in tables:
        norm_headers = [_norm_identity(header) for header in headers]
        col_indices: list[int] | None = None
        if target_header is not None:
            col_indices = [
                idx for idx, header in enumerate(norm_headers) if header == target_header
            ]
            if not col_indices:
                continue

        if target_row is not None:
            matching_rows = [
                row for row in data_rows if row and _norm_identity(row[0]) == target_row
            ]
            if not matching_rows:
                continue
        else:
            matching_rows = data_rows

        for row in matching_rows:
            indices = (
                col_indices
                if col_indices is not None
                else range(int(target_row is not None), len(row))
            )
            for idx in indices:
                if idx >= len(row):
                    continue
                cell = row[idx]
                if location.value is not None and not _table_value_matches(cell, location.value):
                    continue
                if all(
                    _norm_identity(text) in (target_header, target_row)
                    or _text_contains_snippet(cell, text)
                    for text in required_text
                ):
                    return True
    return False


def _matches_evidence_location(chunk: Any, location: EvidenceLocation) -> bool:
    """Verify page or line binding. Tables are matched with their cell content."""
    if isinstance(location, PageLocation):
        p_start, p_end = _get_page_range(chunk)
        if not (_is_valid_pos_int(p_start) and _is_valid_pos_int(p_end)):
            return False
        return p_start == location.page and p_end == location.page

    if isinstance(location, LineRangeLocation):
        c_start, c_end = _get_line_range(chunk)
        if not (_is_valid_pos_int(c_start) and _is_valid_pos_int(c_end)):
            return False
        if c_end < c_start:
            return False
        return location.start_line <= c_start and c_end <= location.end_line

    return False


def _text_contains_snippet(text: str, snippet: str) -> bool:
    """Check whether text contains snippet with numeric boundary protection."""
    t_norm = _norm_identity(text)
    s_norm = _norm_identity(snippet)
    if not s_norm:
        return False
    if any(ch.isdigit() for ch in s_norm):
        pattern = r"(?<!\d)(?<!\d[.,])" + re.escape(s_norm) + r"(?!\d)(?![.,]\d)"
        for match in re.finditer(pattern, t_norm):
            if re.match(r"[$€£¥]?\d", s_norm):
                before = t_norm[: match.start()]
                if re.search(r"[-−]\s*[$€£¥]?\s*$", before):
                    continue
                if re.search(r"\(\s*[$€£¥]?\s*$", before) and re.match(
                    r"\s*\)", t_norm[match.end() :]
                ):
                    continue
            return True
        return False
    return s_norm in t_norm


def _target_satisfied_by_chunk(
    chunk: Any,
    target: RequiredEvidence,
    manifest: Mapping[str, Any] | None = None,
) -> bool:
    """Return True iff the same chunk satisfies document, location, and content constraints."""
    if not _chunk_matches_target_document(chunk, target.document, manifest=manifest):
        return False
    if isinstance(target.location, TableLocation):
        return _matches_table_location(chunk, target.location, target.required_text)
    if not _matches_evidence_location(chunk, target.location):
        return False
    if target.required_text:
        text = _get_chunk_text(chunk)
        if not all(_text_contains_snippet(text, snippet) for snippet in target.required_text):
            return False
    return True


def is_relevant_hit(
    chunk: Any,
    query: GoldenQuery,
    *,
    manifest: Mapping[str, Any] | Path | str | None = None,
) -> bool:
    """
    Deterministic IR Hit Criterion:
    - For queries with explicit required_evidence: chunk satisfies at least one bound target
      (same document, native location, and all required_text snippets).
    - For legacy queries without required_evidence:
      1. Chunk's document matches query.expected_documents (case-insensitive filename / doc title).
      2. Chunk's page range (page_start <= p <= page_end) intersects with query.expected_pages.
      3. Any required substring in query.required_substrings is present in chunk.text (case-folded).
    """
    if not query.is_answerable:
        return False

    loaded_manifest = _coerce_manifest(manifest)
    if query.required_evidence:
        return any(
            _target_satisfied_by_chunk(chunk, target, manifest=loaded_manifest)
            for target in query.required_evidence
        )

    if not _matches_expected_documents(chunk, query.expected_documents, loaded_manifest):
        return False

    if query.expected_pages:
        p_start, p_end = _get_page_range(chunk)
        if p_start is None or p_end is None:
            return False
        if not any(p_start <= p <= p_end for p in query.expected_pages):
            return False

    if query.required_substrings:
        text = _get_chunk_text(chunk).casefold()
        if not any(sub.casefold() in text for sub in query.required_substrings):
            return False

    return True


def _unique_targets(
    query: GoldenQuery, manifest: Mapping[str, Any] | None
) -> list[RequiredEvidence]:
    # Aliases, duplicate annotations and repeated snippets must not change the weight
    # of a fact. Distinct facts at the same location remain independent.
    targets = {}
    for target in query.required_evidence:
        identity = resolve_document_identity(target.document, manifest)
        key = (
            identity.canonical or _norm_identity(target.document),
            target.location.model_dump_json(),
            frozenset(_norm_identity(text) for text in target.required_text),
        )
        targets[key] = target
    return list(targets.values())


def calculate_recall_at_k(
    retrieved: list[Any],
    query: GoldenQuery,
    k: int,
    *,
    manifest: Mapping[str, Any] | Path | str | None = None,
) -> float:
    """
    Fraction of expected evidence covered in top K.
    - 0.0 for unanswerable queries or empty retrieved lists.
    - For explicit required_evidence: fraction of unique bound targets satisfied in top K.
    - For legacy queries: ratio of covered expected pages / required substrings.
    """
    if k <= 0 or not retrieved or not query.is_answerable:
        return 0.0

    top_k = retrieved[:k]

    loaded_manifest = _coerce_manifest(manifest)
    if query.required_evidence:
        targets = _unique_targets(query, loaded_manifest)
        matched = sum(
            any(_target_satisfied_by_chunk(chunk, t, manifest=loaded_manifest) for chunk in top_k)
            for t in targets
        )
        return round(matched / len(targets), 4)

    covered_pages: set[int] = set()
    covered_substrings: set[str] = set()

    for chunk in top_k:
        if not _matches_expected_documents(chunk, query.expected_documents, loaded_manifest):
            continue

        p_start, p_end = _get_page_range(chunk)
        text = _get_chunk_text(chunk).casefold()

        # Check pages covered
        if query.expected_pages and p_start is not None and p_end is not None:
            for p in query.expected_pages:
                if p_start <= p <= p_end and (
                    not query.required_substrings
                    or any(sub.casefold() in text for sub in query.required_substrings)
                ):
                    covered_pages.add(p)

        # Check substrings covered
        if query.required_substrings:
            for sub in query.required_substrings:
                if sub.casefold() in text and (
                    not query.expected_pages
                    or (
                        p_start is not None
                        and p_end is not None
                        and any(p_start <= p <= p_end for p in query.expected_pages)
                    )
                ):
                    covered_substrings.add(sub)

    has_multi_pages = len(query.expected_pages) > 1
    has_multi_subs = len(query.required_substrings) > 1

    if has_multi_pages and has_multi_subs:
        page_ratio = len(covered_pages) / len(query.expected_pages)
        sub_ratio = len(covered_substrings) / len(query.required_substrings)
        return round((page_ratio + sub_ratio) / 2.0, 4)
    elif has_multi_pages:
        return round(len(covered_pages) / len(query.expected_pages), 4)
    elif has_multi_subs:
        return round(len(covered_substrings) / len(query.required_substrings), 4)
    else:
        # Single evidence query: 1.0 if any valid relevant hit retrieved
        return (
            1.0 if any(is_relevant_hit(c, query, manifest=loaded_manifest) for c in top_k) else 0.0
        )


def calculate_complete_evidence_at_k(
    retrieved: list[Any],
    query: GoldenQuery,
    k: int,
    *,
    manifest: Mapping[str, Any] | Path | str | None = None,
) -> float:
    """
    Binary CompleteEvidence@K:
    - Returns 1.0 iff query is answerable, unambiguous under audit_query_evidence,
      and every required evidence target is satisfied within top K.
    - Returns 0.0 otherwise.
    """
    if k <= 0 or not retrieved or not query.is_answerable:
        return 0.0

    loaded_manifest = _coerce_manifest(manifest)
    audit = audit_query_evidence(query, manifest=loaded_manifest)
    if audit.needs_review:
        return 0.0

    if query.required_evidence:
        top_k = retrieved[:k]
        all_covered = all(
            any(
                _target_satisfied_by_chunk(chunk, target, manifest=loaded_manifest)
                for chunk in top_k
            )
            for target in query.required_evidence
        )
        return 1.0 if all_covered else 0.0

    # Legacy page coverage can include a broad parent. Reserve complete evidence
    # for exact locations and never promote a partial ratio rounded to 1.0.
    if not query.expected_pages or not query.required_substrings:
        return 0.0
    expected_ranges = {(p, p) for p in query.expected_pages}
    exact = [
        chunk
        for chunk in retrieved[:k]
        if _get_page_range(chunk) in expected_ranges
        and _matches_expected_documents(chunk, query.expected_documents, loaded_manifest)
    ]
    if len(query.expected_pages) == 1:
        return float(
            all(
                any(_text_contains_snippet(_get_chunk_text(c), sub) for c in exact)
                for sub in query.required_substrings
            )
        )
    return float(
        all(
            any(
                _get_page_range(c) == (page, page)
                and _text_contains_snippet(_get_chunk_text(c), query.required_substrings[0])
                for c in exact
            )
            for page in query.expected_pages
        )
    )


def calculate_precision_at_k(
    retrieved: list[Any],
    query: GoldenQuery,
    k: int = 5,
    *,
    manifest: Mapping[str, Any] | Path | str | None = None,
) -> float:
    """
    Precision@K: Relevant chunks in top K divided by K.
    Safely returns 0.0 for k <= 0, empty list, or unanswerable queries.
    """
    if k <= 0 or not retrieved or not query.is_answerable:
        return 0.0

    loaded_manifest = _coerce_manifest(manifest)
    top_k = retrieved[:k]
    relevant_count = sum(1 for c in top_k if is_relevant_hit(c, query, manifest=loaded_manifest))
    return round(relevant_count / float(k), 4)


def calculate_mrr_at_k(
    retrieved: list[Any],
    query: GoldenQuery,
    k: int = 10,
    *,
    manifest: Mapping[str, Any] | Path | str | None = None,
) -> float:
    """
    Mean Reciprocal Rank (MRR@K): Reciprocal rank 1 / rank of first relevant hit within top K.
    Returns 0.0 if no relevant hit within top K or unanswerable.
    """
    if k <= 0 or not retrieved or not query.is_answerable:
        return 0.0

    loaded_manifest = _coerce_manifest(manifest)
    top_k = retrieved[:k]
    for rank, chunk in enumerate(top_k, start=1):
        if is_relevant_hit(chunk, query, manifest=loaded_manifest):
            return round(1.0 / float(rank), 4)

    return 0.0


def _get_expected_target_count(query: GoldenQuery) -> int:
    """
    Compute the number of distinct relevant targets expected in ideal ranking.
    For legacy multi-hop comparative queries, at least 2 distinct evidence targets
    (or count of distinct expected documents/pages) are required.
    For single-hop queries, 1 ideal chunk covers the required evidence.
    """
    if query.category == "multi_hop_comparative":
        distinct_docs: list[str] = []
        for doc in query.expected_documents:
            if not any(_matches_document(doc, d) for d in distinct_docs):
                distinct_docs.append(doc)
        if len(distinct_docs) > 1:
            return len(distinct_docs)
        if len(query.expected_pages) > 1:
            return len(query.expected_pages)
        return 2
    return 1


def calculate_ndcg_at_k(
    retrieved: list[Any],
    query: GoldenQuery,
    k: int = 5,
    *,
    manifest: Mapping[str, Any] | Path | str | None = None,
) -> float:
    """
    Normalized Discounted Cumulative Gain (NDCG@K) with binary relevance and log2(i + 1) discount.
    Returns 0.0 for empty retrieval, zero hits, or unanswerable queries.
    """
    if k <= 0 or not retrieved or not query.is_answerable:
        return 0.0

    loaded_manifest = _coerce_manifest(manifest)
    top_k = retrieved[:k]
    if query.required_evidence:
        remaining = _unique_targets(query, loaded_manifest)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(len(remaining), k)))
        gain = 0.0
        for rank, hit in enumerate(top_k, 1):
            uncovered = [
                t for t in remaining if not _target_satisfied_by_chunk(hit, t, loaded_manifest)
            ]
            if len(uncovered) < len(remaining):
                gain += 1 / math.log2(rank + 1)
            remaining = uncovered
        return round(gain / ideal, 4)

    relevance_scores = [
        1.0 if is_relevant_hit(c, query, manifest=loaded_manifest) else 0.0 for c in top_k
    ]

    dcg = sum(
        rel / math.log2(rank + 1) for rank, rel in enumerate(relevance_scores, start=1) if rel > 0.0
    )

    if dcg <= 0.0:
        return 0.0

    hits_in_retrieved = sum(
        1 for c in retrieved if is_relevant_hit(c, query, manifest=loaded_manifest)
    )
    expected_targets = _get_expected_target_count(query)
    total_relevant = max(hits_in_retrieved, expected_targets)
    ideal_k = min(total_relevant, k)
    if ideal_k <= 0:
        return 0.0

    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_k + 1))
    return round(dcg / idcg, 4)


class RetrievalEvaluator:
    """Executes multi-configuration retrieval ablation against a GoldenDataset."""

    def __init__(
        self,
        search_service: Any = None,
        manifest: Mapping[str, Any] | Path | str | None = None,
    ) -> None:
        self.search_service = search_service
        self.manifest = manifest
        self.last_audit: list[QueryEvidenceAudit] = []

    async def run_ablation(
        self,
        dataset: list[GoldenQuery] | GoldenDataset,
        config_name: str,
        top_k: int = 10,
    ) -> dict[str, float]:
        """
        Run retrieval ablation for a specific configuration across all answerable queries.
        Returns macro-averaged metrics:
        Recall@3, Recall@5, Recall@10, Precision@5, MRR@10, NDCG@5,
        CompleteEvidence@5, CompleteEvidence@10, unresolved_document_count, ambiguous_query_count.
        """
        canonical_config = CONFIG_ALIASES.get(config_name.lower(), config_name.lower())
        if canonical_config not in ABLATION_CONFIGS:
            raise ValueError(
                f"Unknown configuration '{config_name}'. Allowed: {list(ABLATION_CONFIGS.keys())}"
            )

        config_params = ABLATION_CONFIGS[canonical_config]
        queries = dataset.queries if isinstance(dataset, GoldenDataset) else list(dataset)

        answerable_queries = [q for q in queries if q.is_answerable]
        if not answerable_queries:
            logger.warning("No answerable queries in dataset for retrieval evaluation.")
            self.last_audit = []
            return {
                "recall_at_3": 0.0,
                "recall_at_5": 0.0,
                "recall_at_10": 0.0,
                "precision_at_5": 0.0,
                "mrr_at_10": 0.0,
                "ndcg_at_5": 0.0,
                "complete_evidence_at_5": 0.0,
                "complete_evidence_at_10": 0.0,
                "unresolved_document_count": 0.0,
                "ambiguous_query_count": 0.0,
            }

        loaded_manifest = _coerce_manifest(self.manifest)
        audits: list[QueryEvidenceAudit] = []
        recalls_3: list[float] = []
        recalls_5: list[float] = []
        recalls_10: list[float] = []
        precisions_5: list[float] = []
        mrrs_10: list[float] = []
        ndcgs_5: list[float] = []
        completes_5: list[float] = []
        completes_10: list[float] = []

        for q in answerable_queries:
            audits.append(audit_query_evidence(q, manifest=loaded_manifest))
            if self.search_service is not None:
                retrieved = await self.search_service.search(
                    query=q.query,
                    top_k=top_k,
                    **config_params,
                )
            else:
                retrieved = []

            recalls_3.append(calculate_recall_at_k(retrieved, q, k=3, manifest=loaded_manifest))
            recalls_5.append(calculate_recall_at_k(retrieved, q, k=5, manifest=loaded_manifest))
            recalls_10.append(calculate_recall_at_k(retrieved, q, k=10, manifest=loaded_manifest))
            precisions_5.append(
                calculate_precision_at_k(retrieved, q, k=5, manifest=loaded_manifest)
            )
            mrrs_10.append(calculate_mrr_at_k(retrieved, q, k=10, manifest=loaded_manifest))
            ndcgs_5.append(calculate_ndcg_at_k(retrieved, q, k=5, manifest=loaded_manifest))
            completes_5.append(
                calculate_complete_evidence_at_k(retrieved, q, k=5, manifest=loaded_manifest)
            )
            completes_10.append(
                calculate_complete_evidence_at_k(retrieved, q, k=10, manifest=loaded_manifest)
            )

        self.last_audit = audits
        n = len(answerable_queries)
        return {
            "recall_at_3": round(sum(recalls_3) / n, 4),
            "recall_at_5": round(sum(recalls_5) / n, 4),
            "recall_at_10": round(sum(recalls_10) / n, 4),
            "precision_at_5": round(sum(precisions_5) / n, 4),
            "mrr_at_10": round(sum(mrrs_10) / n, 4),
            "ndcg_at_5": round(sum(ndcgs_5) / n, 4),
            "complete_evidence_at_5": round(sum(completes_5) / n, 4),
            "complete_evidence_at_10": round(sum(completes_10) / n, 4),
            "unresolved_document_count": float(
                sum(audit.unresolved_count + audit.ambiguous_count for audit in audits)
            ),
            "ambiguous_query_count": float(sum(1 for audit in audits if audit.needs_review)),
        }
