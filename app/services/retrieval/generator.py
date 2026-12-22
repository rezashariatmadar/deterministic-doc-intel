"""Grounded generation engine with strict citation enforcement and hallucination detection."""

import re
import time
from collections.abc import AsyncGenerator

from app.schemas.query import Citation, IntentRoute, RAGResponse, RetrievedChunk
from app.services.providers.base import LLMProvider
from app.services.retrieval.verifier import QuoteVerifier

SAFE_ABSTENTION_MESSAGE = (
    "The provided documents do not contain sufficient information to answer this question."
)

_SENTENCE_SPLIT_RE = re.compile(r"[\r\n]+|(?<!Corp\.)(?<!Inc\.)(?<!Ltd\.)(?<=[.!?؟])\s+", re.I)
_INTRO = re.compile(
    r"(?:according to|as reported (?:in|by)|as (?:stated|noted|described) in|per|based on)",
    re.I,
)
_QUOTED_STATEMENT = re.compile(
    r"(?:the (?:filing|report|document) (?:states|says|reads)[:,]?\s+)?"
    r'(?:"([^"]+)"|“([^”]+)”|‘([^’]+)’)[.]?',
    re.I,
)
_CITATION_BRACKET_RE = re.compile(r"\[(\d+)\]")


def split_answer_sentences(text: str) -> list[str]:
    """Split an answer into non-empty sentences while preserving decimals and brackets."""
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]


def is_abstention_answer(text: str) -> bool:
    """Return True if text represents an empty response or explicit abstention."""
    stripped = text.strip()
    if not stripped:
        return True
    return "do not contain sufficient information" in stripped.lower()


def is_answer_fully_cited(answer: str, verified_source_ids: set[int]) -> bool:
    """Return True only when every sentence in answer cites a verified source ID."""
    if not answer.strip() or not verified_source_ids:
        return False
    if "[unverified:" in answer:
        return False
    sentences = split_answer_sentences(answer)
    if not sentences:
        return False
    for sentence in sentences:
        matches = list(_CITATION_BRACKET_RE.finditer(sentence))
        if not matches:
            return False
        # A citation covers the preceding claim, never arbitrary trailing prose.
        first, *rest = matches
        before = sentence[: first.start()].strip()
        if before and not _INTRO.fullmatch(before):
            tail = sentence[first.end() :]
            if _CITATION_BRACKET_RE.sub("", tail).strip(" \t,;.!?؟"):
                return False
        elif rest or not sentence[first.end() :].strip(" \t,;.!?؟"):
            return False
        if not all(int(m.group(1)) in verified_source_ids for m in matches):
            return False
    return True


def is_grounding_valid(response: RAGResponse) -> bool:
    """Shared grounding gate enforced across generation, streaming, cache, and runner."""
    if not response.is_answerable:
        return False
    if not response.answer or not response.answer.strip():
        return False
    if is_abstention_answer(response.answer):
        return False
    if "[unverified:" in response.answer:
        return False

    # Conversational replies remain available, but are never shared via the cache.
    if response.route == IntentRoute.CHITCHAT_OR_OUT_OF_DOMAIN:
        return False
    if not response.sources or not response.citations:
        return False

    ids = {c.source_id for c in response.citations}
    if not is_answer_fully_cited(response.answer, ids):
        return False
    # Re-run the same local checks on the serialized sources. A real quote and
    # matching bracket alone cannot establish that the cached text is supported.
    answer, recovered = GroundedGenerator().verify_and_extract_citations(
        response.answer, response.sources
    )

    def evidence(c: Citation) -> tuple[object, ...]:
        return (c.source_id, c.document_id, c.page_start, c.page_end, c.supporting_quote or c.quote)

    return answer == response.answer and (
        [evidence(c) for c in recovered] == [evidence(c) for c in response.citations]
    )


GROUNDED_SYSTEM_PROMPT = """You are an accurate, strictly factual financial analysis assistant.
Answer the user's question using ONLY the provided sources inside <sources> XML tags.

CRITICAL GUIDELINES:
1. Base every factual claim or statistic directly on the provided context.
2. Every factual statement MUST be followed by its bracketed citation, e.g. [1] or [1][2].
3. If the provided sources do not contain sufficient evidence to answer the question, state:
   "The provided documents do not contain sufficient information to answer this question."
4. Never extrapolate, assume, or hallucinate citations not present in <sources>.
"""


class GroundedGenerator:
    """Orchestrates XML prompt assembly, citation verification, and confidence scoring."""

    def __init__(
        self,
        llm_provider: LLMProvider | None = None,
        quote_verifier: QuoteVerifier | None = None,
    ) -> None:
        self.llm_provider = llm_provider
        self.quote_verifier = quote_verifier if quote_verifier is not None else QuoteVerifier()

    def build_context_xml(self, chunks: list[RetrievedChunk]) -> str:
        """Format retrieved chunks into structured XML with clear source IDs."""
        xml_parts: list[str] = ["<sources>"]
        for chunk in chunks:
            # Use raw chunk text to avoid duplicating metadata present in attributes
            body_text = chunk.text if chunk.text else chunk.contextualized_text
            part = (
                f'  <source id="{chunk.source_id}" '
                f'document="{chunk.document_title}" '
                f'section="{chunk.section_path}" '
                f'pages="{chunk.page_start}-{chunk.page_end}">\n'
                f"    {body_text}\n"
                f"  </source>"
            )
            xml_parts.append(part)
        xml_parts.append("</sources>")
        return "\n".join(xml_parts)

    def verify_and_extract_citations(
        self, raw_answer: str, chunks: list[RetrievedChunk]
    ) -> tuple[str, list[Citation]]:
        """
        Verify all bracketed citations [N] against retrieved chunks with QuoteVerifier.
        Valid citations extract the exact slice from chunk text as Citation.quote.
        Citations pointing to wrong chunks are automatically re-homed.
        Hallucinated citations or ungrounded claims are rewritten as [unverified: N].
        """
        matches = list(re.finditer(r"\[(\d+)\]", raw_answer))
        if not matches:
            return raw_answer, []

        chunk_map = {c.source_id: c for c in chunks}
        seen_source_ids: set[int] = set()
        citations: list[Citation] = []
        replacements: list[str] = []

        previous_claim = ""
        for i, m in enumerate(matches):
            orig_source_id = int(m.group(1))
            prev_end = matches[i - 1].end() if i > 0 else 0
            next_start = matches[i + 1].start() if i + 1 < len(matches) else len(raw_answer)

            preceding = raw_answer[prev_end : m.start()].strip(" \t\r\n,;:-")
            if not preceding and i:
                # Adjacent citations share the same complete claim.
                claim_text = previous_claim
            elif not preceding or _INTRO.fullmatch(preceding):
                following = raw_answer[m.end() : next_start].strip(" \t\r\n,;:-")
                claim_text = _SENTENCE_SPLIT_RE.split(following, maxsplit=1)[0]
            else:
                claim_text = _SENTENCE_SPLIT_RE.split(preceding)[-1].strip()

            # Only remove a neutral attribution wrapping the entire quotation.
            quoted = _QUOTED_STATEMENT.fullmatch(claim_text)
            if quoted:
                claim_text = next(part for part in quoted.groups() if part)
            previous_claim = claim_text

            if orig_source_id in chunk_map:
                primary_chunk = chunk_map[orig_source_id]
                res = self.quote_verifier.verify_citation(claim_text, primary_chunk, chunks)
            else:
                res = None

            if res is not None and res.is_verified:
                effective_id = (
                    res.rehomed_source_id
                    if (
                        res.rehomed_source_id is not None
                        and res.rehomed_source_id != orig_source_id
                    )
                    else orig_source_id
                )
                if effective_id in chunk_map:
                    chunk = chunk_map[effective_id]
                    if effective_id not in seen_source_ids:
                        seen_source_ids.add(effective_id)
                        citations.append(
                            Citation(
                                source_id=effective_id,
                                document_id=chunk.document_id,
                                document_title=chunk.document_title,
                                page_start=chunk.page_start,
                                page_end=chunk.page_end,
                                section_path=chunk.section_path,
                                supporting_quote=res.verified_quote,
                                quote=res.verified_quote,
                                bbox=chunk.bbox,
                                source_type=chunk.source_type,
                                match_tier=res.match_tier,
                                rehomed_from=(
                                    orig_source_id
                                    if (
                                        res.rehomed_source_id is not None
                                        and res.rehomed_source_id != orig_source_id
                                    )
                                    else None
                                ),
                                metadata=chunk.metadata,
                            )
                        )
                    replacements.append(f"[{effective_id}]")
                else:
                    replacements.append(f"[unverified: {orig_source_id}]")
            else:
                replacements.append(f"[unverified: {orig_source_id}]")

        parts: list[str] = []
        last_idx = 0
        for m, rep in zip(matches, replacements, strict=True):
            parts.append(raw_answer[last_idx : m.start()])
            parts.append(rep)
            last_idx = m.end()
        parts.append(raw_answer[last_idx:])
        verified_answer = "".join(parts)
        # Collapse duplicate adjacent brackets after rehoming
        verified_answer = re.sub(r"\[(\d+)\](?:\s*\[\1\])+", r"[\1]", verified_answer)
        return verified_answer, citations

    def calculate_confidence(
        self,
        chunks: list[RetrievedChunk],
        citations: list[Citation],
        has_unverified: bool,
        answer: str,
    ) -> float:
        """
        Calculate aggregate answer confidence (0.0 to 1.0).
        Penalizes answers missing citations or containing unverified citations.
        """
        if not chunks or not answer.strip():
            return 0.0

        if "do not contain sufficient information" in answer.lower():
            return 0.0

        # Base retrieval score: average similarity of top retrieved chunks
        avg_retrieval_similarity = sum(c.similarity_score for c in chunks) / len(chunks)

        score = avg_retrieval_similarity

        # Reward verified citation density or penalize missing citations
        score = min(1.0, score + 0.1) if citations else max(0.1, score - 0.25)

        # Heavily penalize hallucinated citations
        if has_unverified:
            score = max(0.0, score - 0.35)

        return round(min(1.0, max(0.0, score)), 4)

    async def generate(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> RAGResponse:
        """Generate grounded answer, verify citations, and assemble full RAGResponse."""
        start_time = time.perf_counter()

        if not chunks:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            return RAGResponse(
                answer=SAFE_ABSTENTION_MESSAGE,
                is_answerable=False,
                citations=[],
                sources=[],
                confidence_score=0.0,
                latency_ms=round(latency_ms, 2),
            )

        if self.llm_provider is None:
            raise RuntimeError("LLMProvider must be supplied to GroundedGenerator.generate")

        context_xml = self.build_context_xml(chunks)
        prompt = (
            f"Context:\n{context_xml}\n\n"
            f"User Question: {query}\n\n"
            f"Provide a concise, factual answer referencing source IDs in brackets (e.g. [1]):"
        )

        raw_answer = await self.llm_provider.generate(
            prompt=prompt,
            system_prompt=GROUNDED_SYSTEM_PROMPT,
            temperature=0.0,
        )

        return self.finalize_stream_response(raw_answer, chunks, start_time)

    def _build_abstention(
        self,
        chunks: list[RetrievedChunk],
        start_time: float,
    ) -> RAGResponse:
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        return RAGResponse(
            answer=SAFE_ABSTENTION_MESSAGE,
            is_answerable=False,
            citations=[],
            sources=chunks,
            confidence_score=0.0,
            latency_ms=round(latency_ms, 2),
        )

    def finalize_stream_response(
        self,
        raw_answer: str,
        chunks: list[RetrievedChunk],
        start_time: float,
    ) -> RAGResponse:
        """Verify every factual claim in raw model output and fail closed on any gap."""
        if not chunks or is_abstention_answer(raw_answer):
            return self._build_abstention(chunks, start_time)

        verified_answer, citations = self.verify_and_extract_citations(raw_answer, chunks)
        has_unverified = "[unverified:" in verified_answer
        verified_source_ids = {c.source_id for c in citations}

        # Enforce that every sentence carries a verified citation; never expose unsupported text.
        if has_unverified or not is_answer_fully_cited(verified_answer, verified_source_ids):
            return self._build_abstention(chunks, start_time)

        confidence = self.calculate_confidence(chunks, citations, False, verified_answer)
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        return RAGResponse(
            answer=verified_answer,
            is_answerable=True,
            citations=citations,
            sources=chunks,
            confidence_score=confidence,
            latency_ms=round(latency_ms, 2),
        )

    def generate_stream(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> AsyncGenerator[str, None]:
        """Stream generated tokens directly from the LLM provider."""
        if not chunks:

            async def _empty_stream() -> AsyncGenerator[str, None]:
                yield (
                    "The provided documents do not contain sufficient information "
                    "to answer this question."
                )

            return _empty_stream()

        if self.llm_provider is None:
            raise RuntimeError("LLMProvider must be supplied to GroundedGenerator.generate_stream")

        context_xml = self.build_context_xml(chunks)
        prompt = (
            f"Context:\n{context_xml}\n\n"
            f"User Question: {query}\n\n"
            f"Provide a concise, factual answer referencing source IDs in brackets (e.g. [1]):"
        )

        return self.llm_provider.generate_stream(
            prompt=prompt,
            system_prompt=GROUNDED_SYSTEM_PROMPT,
            temperature=0.0,
        )
