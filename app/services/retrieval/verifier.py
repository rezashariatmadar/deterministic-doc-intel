"""Deterministic quote verification and multi-tier evidence repair ladder."""

import difflib
import re
import string
import unicodedata
from dataclasses import dataclass

from app.schemas.query import RetrievedChunk

# Punctuation and quotation mark characters to strip/normalize
_EXTRA_PUNCTUATION = {"—", "–", "−", "…", "“", "”", "‘", "’", "«", "»"}

# Quantitative and currency symbols to preserve during normalization
_QUANTITATIVE_SYMBOLS = {"$", "%", "€", "£", "¥"}

# Hyphenated word split across line breaks (e.g. "oper-\nating" -> "operating")
_HYPHEN_LINEBREAK_REGEX = re.compile(r"-\s*[\r\n]+\s*")

# Breadcrumb header prefix pattern injected into chunk context
_BREADCRUMB_PREFIX_REGEX = re.compile(
    r"^\[Document:[^\]]+(?:\s*\|\s*(?:Section|Page):[^\]]+)*\]\s*",
    re.IGNORECASE,
)


# Precompiled pattern for numeric tokens preserving signs, suffixes, and decimals
_NUMERIC_TOKEN_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])([+-]?\d+(?:[.,]\d+)*(?:[kKmMbBtT]|%)?)(?![A-Za-z0-9_])"
)


def normalize_numeric_text(text: str) -> str:
    """Normalize phrases like '$47.5 billion' -> '$47.5b', '$100 million' -> '$100m'."""
    t = re.sub(r"(\d+(?:\.\d+)?)\s*(?:billion|billions)\b", r"\1b", text, flags=re.I)
    t = re.sub(r"(\d+(?:\.\d+)?)\s*(?:million|millions)\b", r"\1m", t, flags=re.I)
    t = re.sub(r"(\d+(?:\.\d+)?)\s*(?:thousand|thousands)\b", r"\1k", t, flags=re.I)
    return t


_CURRENCY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("usd", re.compile(r"\$|\b(?:usd|dollar|dollars)\b", re.I)),
    ("eur", re.compile(r"€|\b(?:eur|euro|euros)\b", re.I)),
    ("gbp", re.compile(r"£|\b(?:gbp|pound|pounds)\b", re.I)),
    ("jpy", re.compile(r"¥|\b(?:jpy|yen)\b", re.I)),
    ("cny", re.compile(r"\b(?:cny|rmb|yuan)\b", re.I)),
    ("cad", re.compile(r"\bcad\b", re.I)),
    ("chf", re.compile(r"\b(?:chf|franc|francs)\b", re.I)),
)

_UNIT_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "with",
    }
)


def extract_currency_families(text: str) -> set[str]:
    """Extract normalized currency families (usd, eur, gbp, jpy, etc.) present in text."""
    return {family for family, pattern in _CURRENCY_PATTERNS if pattern.search(text)}


def is_currency_consistent(claim: str, reference_text: str) -> bool:
    """Reject claims asserting a currency family absent from the reference text."""
    claim_currencies = extract_currency_families(claim)
    if not claim_currencies:
        return True
    ref_currencies = extract_currency_families(reference_text)
    if not ref_currencies:
        return False
    return claim_currencies.issubset(ref_currencies)


def _has_ungrounded_named_entities(claim: str, reference_text: str) -> bool:
    """Return True if claim introduces capitalized entity/proper-noun tokens absent from reference.

    Preserves tolerance for minor lowercase word paraphrases in fuzzy matching while
    rejecting fabricated company names, regions, quarters, or other named entities.
    """
    claim_entities = [
        tok
        for tok in re.findall(r"\b[A-Z][A-Za-z0-9]{1,}\b", claim)
        if tok.lower() not in _UNIT_STOPWORDS
    ]
    if not claim_entities:
        return False
    ref_tokens = set(re.findall(r"\b[a-z0-9]{2,}\b", reference_text.lower()))
    for entity in claim_entities:
        low = entity.lower()
        if low in ref_tokens:
            continue
        if any(
            difflib.SequenceMatcher(None, low, rt).ratio() >= 0.85
            for rt in ref_tokens
            if len(rt) >= 3
        ):
            continue
        return True
    return False


def extract_numeric_tokens(text: str) -> set[str]:
    """
    Extract normalized numeric tokens
    (commas removed, decimals and financial/percentage suffixes preserved).
    """
    norm_text = normalize_numeric_text(text)
    raw_nums = _NUMERIC_TOKEN_PATTERN.findall(norm_text)
    tokens: set[str] = set()
    for n in raw_nums:
        clean_n = n.replace(",", "").lower()
        if any(c.isdigit() for c in clean_n):
            tokens.add(clean_n)
    return tokens


def is_numeric_subset(
    claim_nums: set[str],
    reference_nums: set[str],
    reference_text: str = "",
) -> bool:
    """
    Check if all numeric assertions in claim_nums are supported by reference_nums.
    Handles unit conversions ($47.5B <-> 47.5 when unit is grounded in reference),
    table scale headers (in millions), and strictly rejects sign inversions (+ vs -),
    hallucinated numbers, or conflicting units ($47.5B vs $47.5M).
    """
    if not claim_nums:
        return True

    ref_norm_text = reference_text.lower()
    for cn in claim_nums:
        if cn in reference_nums:
            continue

        # Check if claim has suffix [kmb] and ref has the base number
        m_sfx = re.match(r"^([+-]?\d+(?:\.\d+)?)([kmb])$", cn)
        if m_sfx:
            base, sfx = m_sfx.group(1), m_sfx.group(2)
            if base in reference_nums:
                conflicting = {f"{base}k", f"{base}m", f"{base}b"} - {cn}
                if not (conflicting & reference_nums):
                    scale_map = {"b": "billion", "m": "million", "k": "thousand"}
                    if (
                        scale_map[sfx] in ref_norm_text
                        or "in millions" in ref_norm_text
                        or not any(s in ref_norm_text for s in scale_map.values())
                    ):
                        continue

        # Check if claim has no suffix and ref has the base with suffix
        m_bare = re.match(r"^([+-]?\d+(?:\.\d+)?)$", cn)
        if m_bare:
            base = m_bare.group(1)
            if any(f"{base}{s}" in reference_nums for s in ("k", "m", "b")):
                continue

        return False
    return True


def normalize_with_mapping(text: str) -> tuple[str, list[int]]:
    """
    Normalize text for matching while building a character index map back to original text.

    Strips punctuation, normalizes unicode quotes/dashes, collapses whitespace, and folds case.
    Also removes hyphenated line breaks so words broken across lines merge cleanly.
    Returns:
        tuple[str, list[int]]: The normalized string and a list where each element
        is the character index in `text` corresponding to that character in the output.
    """
    if not text:
        return "", []

    # Identify hyphenated line break ranges to skip completely (e.g. "oper-\nating" -> "operating")
    skip_indices: set[int] = set()
    for m in _HYPHEN_LINEBREAK_REGEX.finditer(text):
        for i in range(m.start(), m.end()):
            skip_indices.add(i)

    chars: list[str] = []
    mapping: list[int] = []
    in_whitespace = False

    is_pure_ascii = text.isascii()

    for idx, char in enumerate(text):
        if idx in skip_indices:
            continue

        # Preserve '-' or '+' when immediately preceding a digit (e.g. "-32%", "+15%")
        is_attached_sign = False
        if char in ("-", "−", "+"):
            j = idx + 1
            while j < len(text) and text[j].isspace():
                j += 1
            if j < len(text) and text[j].isdigit():
                is_attached_sign = True

        norm_chars = char if is_pure_ascii else unicodedata.normalize("NFKC", char)

        for nc in norm_chars:
            if is_attached_sign and nc in ("-", "−", "+"):
                sign_char = "-" if nc in ("-", "−") else "+"
                chars.append(sign_char)
                mapping.append(idx)
                in_whitespace = False
                continue

            is_punct = nc not in _QUANTITATIVE_SYMBOLS and (
                nc in string.punctuation
                or (not is_pure_ascii and unicodedata.category(nc).startswith("P"))
                or nc in _EXTRA_PUNCTUATION
            )
            if is_punct or nc.isspace():
                if not in_whitespace and chars:
                    chars.append(" ")
                    mapping.append(idx)
                    in_whitespace = True
            else:
                folded = nc.lower() if is_pure_ascii else nc.casefold()
                for fc in folded:
                    if not is_pure_ascii and unicodedata.category(fc) == "Mn":
                        continue
                    chars.append(fc)
                    mapping.append(idx)
                in_whitespace = False

    # Strip trailing whitespace
    while chars and chars[-1] == " ":
        chars.pop()
        mapping.pop()

    return "".join(chars), mapping


def normalize_for_matching(text: str) -> str:
    """Strip punctuation, normalize unicode quotes/dashes, collapse whitespace, and fold case."""
    norm_text, _ = normalize_with_mapping(text)
    return norm_text


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Outcome of verifying a claim or quote against retrieved chunks."""

    is_verified: bool
    verified_quote: str | None = None
    rehomed_source_id: int | None = None
    match_tier: str | None = None


class QuoteVerifier:
    """
    Deterministic quote verifier and repair ladder for citations.

    Never trusts LLM quotes as ground truth. Verifies and repairs citations against
    retrieved chunks using a 5-tier deterministic repair ladder:
    - Tier 1: exact substring match in primary chunk.
    - Tier 2: normalized match in primary chunk mapped back to original text slice.
    - Tier 3: bounded fuzzy match using SequenceMatcher across sliding windows.
    - Tier 4: cross-chunk re-homing to other candidate chunks.
    - Tier 5: unverified (hallucination or ungrounded claim).
    """

    @staticmethod
    def _clean_boundary(best_slice: str, clean_quote: str) -> str:
        """Clean boundary punctuation if clean_quote did not have it."""
        if not best_slice:
            return best_slice
        if clean_quote and clean_quote[-1] not in ".!?,:;" and best_slice[-1] in ".!?,:;":
            best_slice = best_slice.rstrip(".!?,:; ")
        if not best_slice:
            return best_slice
        if clean_quote and clean_quote[0] not in "\"'([{" and best_slice[0] in "\"'([{":
            best_slice = best_slice.lstrip("\"'([{ ")
        return best_slice

    @staticmethod
    def _exact_match(clean_quote: str, text: str) -> bool:
        """Exact substring match with numeric boundary checks."""
        if not clean_quote or not text:
            return False
        pos = 0
        while True:
            pos = text.find(clean_quote, pos)
            if pos == -1:
                break
            end = pos + len(clean_quote)
            is_num_cont = False
            if end < len(text) and (
                text[end].isdigit()
                or (text[end] in (".", ",") and end + 1 < len(text) and text[end + 1].isdigit())
            ):
                is_num_cont = True
            if pos > 0 and text[pos - 1].isdigit():
                is_num_cont = True
            if not is_num_cont:
                return True
            pos += 1
        return False

    def _normalized_match(self, quote: str, text: str) -> str | None:
        """Attempt normalized matching and return original slice from text."""
        if not quote.strip() or not text.strip():
            return None

        clean_quote = quote.strip()

        # Fast path 0: if quote contains numeric tokens or currencies, verify candidate matches
        if not is_currency_consistent(clean_quote, text):
            return None
        quote_numbers = extract_numeric_tokens(clean_quote)
        if quote_numbers and not is_numeric_subset(
            quote_numbers, extract_numeric_tokens(text), text
        ):
            return None

        # Fast path 1: simple case-fold match for pure ASCII text only (avoids unicode drift)
        if clean_quote.isascii() and text.isascii():
            quote_lower = clean_quote.lower()
            text_lower = text.lower()
            pos = 0
            while True:
                pos = text_lower.find(quote_lower, pos)
                if pos == -1:
                    break
                end = pos + len(clean_quote)
                is_num_cont = False
                if end < len(text) and (
                    text[end].isdigit()
                    or (text[end] in (".", ",") and end + 1 < len(text) and text[end + 1].isdigit())
                ):
                    is_num_cont = True
                if pos > 0 and text[pos - 1].isdigit():
                    is_num_cont = True
                if not is_num_cont:
                    return text[pos:end]
                pos += 1

        # Path 2: full normalization with character position mapping
        norm_quote = normalize_for_matching(clean_quote)
        if not norm_quote:
            return None

        norm_text, char_map = normalize_with_mapping(text)
        if not norm_text or not char_map:
            return None

        norm_pos = 0
        while True:
            norm_pos = norm_text.find(norm_quote, norm_pos)
            if norm_pos == -1:
                break
            start_orig = char_map[norm_pos]
            end_orig = char_map[norm_pos + len(norm_quote) - 1] + 1
            is_num_cont = False
            if end_orig < len(text) and (
                text[end_orig].isdigit()
                or (
                    text[end_orig] in (".", ",")
                    and end_orig + 1 < len(text)
                    and text[end_orig + 1].isdigit()
                )
            ):
                is_num_cont = True
            if start_orig > 0 and text[start_orig - 1].isdigit():
                is_num_cont = True
            if not is_num_cont:
                return text[start_orig:end_orig]
            norm_pos += 1

        return None

    def _fuzzy_match(
        self,
        quote: str,
        text: str,
        threshold: float = 0.75,
        *,
        entity_reference_text: str | None = None,
    ) -> str | None:
        """Bounded fuzzy match using difflib.SequenceMatcher across sliding windows."""
        clean_quote = quote.strip()
        if len(clean_quote) < 15 or not text.strip():
            return None

        # Verify numbers, currencies, and named entities against candidate text
        if not is_currency_consistent(clean_quote, text):
            return None
        entity_ref = f"{text} {entity_reference_text}" if entity_reference_text else text
        if _has_ungrounded_named_entities(clean_quote, entity_ref):
            return None
        quote_numbers = extract_numeric_tokens(clean_quote)
        if quote_numbers and not is_numeric_subset(
            quote_numbers, extract_numeric_tokens(text), text
        ):
            return None

        quote_lower = clean_quote.lower()
        q_words = re.findall(r"\w+", quote_lower)
        if not q_words:
            return None
        q_set = set(q_words)
        q_len = len(q_words)

        chunk_words = set(re.findall(r"\w+", text.lower()))
        # A title may supply an issuer omitted from the body. If the name
        # also appears in the body, require it in the selected passage.
        title_only = " ".join(
            word
            for word in (entity_reference_text or "").split()
            if word.lower() not in chunk_words
        )

        def supports(candidate: str) -> bool:
            # Check all material constraints on one passage. Never borrow an
            # issuer, currency or period from a neighboring sentence.
            return (
                is_currency_consistent(clean_quote, candidate)
                and not _has_ungrounded_named_entities(clean_quote, f"{candidate} {title_only}")
                and is_numeric_subset(quote_numbers, extract_numeric_tokens(candidate), candidate)
            )

        # Fast pre-filter: if chunk has insufficient token overlap with quote, skip sentence search
        if len(q_set & chunk_words) / max(q_len, 1) < 0.35:
            return None

        sentence_matches = list(re.finditer(r"(?:[^\n.!?]|(?<=\d)\.(?=\d))+", text))
        if not sentence_matches:
            return None

        best_slice: str | None = None
        best_ratio = 0.0

        # Do not concatenate adjacent sentences to satisfy a single claim.
        candidates: list[tuple[int, str]] = []
        for match in sentence_matches:
            sentence = match.group().strip()
            overlap = len(q_set.intersection(re.findall(r"\w+", sentence.lower())))
            if overlap / q_len < 0.35 or not supports(sentence):
                continue
            candidates.append((overlap, sentence))
            ratio = difflib.SequenceMatcher(None, quote_lower, sentence.lower()).ratio()
            if ratio > best_ratio:
                best_ratio, best_slice = ratio, sentence

        if best_ratio >= threshold and best_slice:
            return self._clean_boundary(best_slice, clean_quote)

        if candidates:
            _, sentence = max(candidates, key=lambda pair: pair[0])
            words = list(re.finditer(r"\S+", sentence))
            max_width = min(len(words), max(q_len + 6, q_len * 2))
            for width in range(max(1, q_len - 3), max_width + 1):
                for i in range(len(words) - width + 1):
                    cand = sentence[words[i].start() : words[i + width - 1].end()]
                    ratio = difflib.SequenceMatcher(None, quote_lower, cand.lower()).ratio()
                    if ratio > best_ratio and supports(cand):
                        best_ratio, best_slice = ratio, cand

        effective_threshold = threshold if not quote_numbers else min(threshold, 0.65)
        if best_ratio >= effective_threshold and best_slice:
            return self._clean_boundary(best_slice, clean_quote)

        return None

    def _verify_table_claim(self, claim: str, table_text: str) -> str | None:
        """Verify natural language claim against structured markdown table cells."""
        if not is_currency_consistent(claim, table_text):
            return None
        claim_nums = extract_numeric_tokens(claim)
        table_nums = extract_numeric_tokens(table_text)
        if claim_nums and not is_numeric_subset(claim_nums, table_nums, table_text):
            return None

        lines = [
            line.strip()
            for line in table_text.splitlines()
            if line.strip()
            and not line.startswith("|-")
            and not line.startswith("| -")
            and not set(line.replace("|", "").strip()) <= {"-", " "}
        ]
        if len(lines) < 2:
            return None

        header_line = lines[0]
        header_nums = extract_numeric_tokens(header_line)
        # Numbers that belong to data cells, not table headers (e.g. 47,525 vs 2024)
        claim_data_nums = claim_nums - header_nums

        # Extract meaningful entity words from the claim (excluding common table/financial words)
        claim_words = set(re.findall(r"\b[a-z]{3,}\b", claim.lower()))
        stopwords = {
            "the",
            "and",
            "for",
            "with",
            "from",
            "was",
            "were",
            "are",
            "has",
            "have",
            "been",
            "had",
            "fiscal",
            "year",
            "revenue",
            "quarter",
            "month",
            "total",
            "percent",
            "growth",
            "margin",
            "reported",
            "recorded",
            "reached",
            "generated",
        }
        claim_entities = claim_words - stopwords

        headers = [c.strip() for c in header_line.strip("|").split("|")]
        periods = claim_nums & header_nums
        columns = [
            idx
            for idx, label in enumerate(headers)
            if periods and periods.intersection(extract_numeric_tokens(label))
        ]
        if periods and (len(periods) != 1 or len(columns) != 1 or not claim_data_nums):
            return None

        for row in lines[1:]:
            cells = [c.strip() for c in row.strip("|").split("|")]
            if len(cells) != len(headers):
                continue
            if periods:
                column = columns[0]
                value = cells[column]
                if not is_numeric_subset(claim_data_nums, extract_numeric_tokens(value), value):
                    continue
                if not is_currency_consistent(claim, f"{headers[column]} {value}"):
                    continue

            # First cell is typically the row label/entity (e.g. 'Data Center', 'Gaming')
            row_label = cells[0].lower()
            row_label_words = set(re.findall(r"\b[a-z]{3,}\b", row_label)) - stopwords
            row_nums = extract_numeric_tokens(row)

            # A shared word alone cannot distinguish similarly named rows.
            if claim_entities and row_label_words:
                entity_match = row_label_words.issubset(claim_entities)
            else:
                entity_match = True

            # If claim asserts specific data numbers, this row must contain those numbers
            if claim_data_nums:
                num_match = is_numeric_subset(claim_data_nums, row_nums, row)
            else:
                num_match = True

            if entity_match and num_match:
                return row

        return None

    def verify_citation(
        self,
        claim_or_quote: str,
        primary_chunk: RetrievedChunk,
        candidate_chunks: list[RetrievedChunk] | None = None,
    ) -> VerificationResult:
        """
        Verify claim or quote against primary chunk and candidate chunks
        using the deterministic evidence verification ladder.
        """
        if not claim_or_quote or not claim_or_quote.strip():
            return VerificationResult(
                is_verified=False,
                verified_quote=None,
                rehomed_source_id=None,
                match_tier=None,
            )

        clean_quote = claim_or_quote.strip()
        clean_quote = _BREADCRUMB_PREFIX_REGEX.sub("", clean_quote).strip()

        # Tier 1: exact substring match in primary chunk with boundary check
        if self._exact_match(clean_quote, primary_chunk.text):
            return VerificationResult(
                is_verified=True,
                verified_quote=clean_quote,
                rehomed_source_id=None,
                match_tier="exact",
            )

        # Tier 2: normalized match in primary chunk
        norm_res = self._normalized_match(clean_quote, primary_chunk.text)
        if norm_res is not None:
            return VerificationResult(
                is_verified=True,
                verified_quote=norm_res,
                rehomed_source_id=None,
                match_tier="normalized",
            )

        # Tier 3: bounded fuzzy match in primary chunk
        fuzzy_res = self._fuzzy_match(
            clean_quote,
            primary_chunk.text,
            entity_reference_text=primary_chunk.document_title,
        )
        if fuzzy_res is not None:
            return VerificationResult(
                is_verified=True,
                verified_quote=fuzzy_res,
                rehomed_source_id=None,
                match_tier="fuzzy",
            )

        # Contextualized text fallback (verifies breadcrumbs: year, section, document title)
        if (
            primary_chunk.contextualized_text
            and primary_chunk.contextualized_text != primary_chunk.text
        ):
            context_norm = self._normalized_match(clean_quote, primary_chunk.contextualized_text)
            if context_norm is not None:
                return VerificationResult(
                    is_verified=True,
                    verified_quote=context_norm,
                    rehomed_source_id=None,
                    match_tier="normalized",
                )
            context_fuzzy = self._fuzzy_match(clean_quote, primary_chunk.contextualized_text)
            if context_fuzzy is not None:
                return VerificationResult(
                    is_verified=True,
                    verified_quote=context_fuzzy,
                    rehomed_source_id=None,
                    match_tier="fuzzy",
                )

        # Structured table claim verification
        if primary_chunk.element_type == "table":
            table_row = self._verify_table_claim(clean_quote, primary_chunk.text)
            if table_row is not None:
                return VerificationResult(
                    is_verified=True,
                    verified_quote=table_row,
                    rehomed_source_id=None,
                    match_tier="table",
                )

        # Tier 4: cross-chunk re-homing across other candidate chunks
        if candidate_chunks:
            other_candidates = [
                c for c in candidate_chunks if c.source_id != primary_chunk.source_id
            ]

            # Check Tier 1 across candidates
            for cand in other_candidates:
                if self._exact_match(clean_quote, cand.text):
                    return VerificationResult(
                        is_verified=True,
                        verified_quote=clean_quote,
                        rehomed_source_id=cand.source_id,
                        match_tier="exact",
                    )

            # Check Tier 2 across candidates
            for cand in other_candidates:
                cand_norm_res = self._normalized_match(clean_quote, cand.text)
                if cand_norm_res is not None:
                    return VerificationResult(
                        is_verified=True,
                        verified_quote=cand_norm_res,
                        rehomed_source_id=cand.source_id,
                        match_tier="normalized",
                    )

            # Check Tier 3 across candidates
            for cand in other_candidates:
                cand_fuzzy_res = self._fuzzy_match(
                    clean_quote,
                    cand.text,
                    entity_reference_text=cand.document_title,
                )
                if cand_fuzzy_res is not None:
                    return VerificationResult(
                        is_verified=True,
                        verified_quote=cand_fuzzy_res,
                        rehomed_source_id=cand.source_id,
                        match_tier="fuzzy",
                    )

        # Tier 5: unverified
        return VerificationResult(
            is_verified=False,
            verified_quote=None,
            rehomed_source_id=None,
            match_tier=None,
        )

    # Alias as specified by interface
    verify_claim_or_quote = verify_citation
