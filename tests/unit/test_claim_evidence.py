"""Independent grounding checks for single claims, cache replay and agent facts.
Uses the patch's deterministic LLM, memory, retrieval and Redis test doubles.
The runner, generator, quote verifier, fact grader and semantic cache are real.
"""

import json
from time import perf_counter

import pytest

from app.schemas.query import ExtractionStatus, QueryRequest, RAGResponse, RetrievedChunk
from app.services.agent.grader import FactExtractorAndVerifier
from app.services.cache.semantic_cache import SemanticCacheService
from app.services.query.runner import AnswerEvent
from app.services.retrieval.generator import GroundedGenerator
from tests.unit.test_grounding_integrity import _FakeMemory, _make_runner, _source_chunk
from tests.unit.test_semantic_cache import MockRedis

BASE = "Revenue was 47 billion dollars."
GOOD = "Revenue was 47 billion dollars [1]."
TRAILING = "Revenue was 47 billion dollars [1], and profit was 999 billion dollars."
QUOTED = (
    'The filing states "Revenue was 47 billion dollars" and profit was 999 billion dollars [1].'
)
TABLE = """| Segment | FY 2023 | FY 2024 |
|---|---|---|
| Data Center | 15000 | 47525 |
| Gaming | 8800 | 10447 |"""
TWO_YEARS = "Revenue was 47 billion dollars in 2024. Revenue was 32 billion dollars in 2023."
TWO_FIRMS = (
    "Beta reported revenue of 47 billion dollars. Acme reported revenue of 25 billion dollars."
)
WRONG_FIRM = "Acme reported revenue of 47 billion dollars [1]."
WRONG_YEAR = "Revenue was 47 billion dollars in 2023 [1]."
WRONG_COLUMN = "Data Center revenue was 47525 in fiscal year 2023 [1]."
WRONG_CURRENCY = "Revenue was 47 billion euros [1]."
TWO_CURRENCIES = BASE + " Profit was 7 billion euros."


def evidence(source: str) -> RetrievedChunk:
    chunk = _source_chunk()
    chunk.text = chunk.contextualized_text = source
    if source.startswith("|"):
        chunk.element_type = "table"
    return chunk


def finalize(source: str, answer: str) -> RAGResponse:
    return GroundedGenerator().finalize_stream_response(answer, [evidence(source)], perf_counter())


@pytest.mark.parametrize(
    ("source", "answer"),
    [
        pytest.param(BASE, GOOD, id="exact"),
        pytest.param(BASE, 'The filing states "Revenue was 47 billion dollars" [1].', id="quote"),
        pytest.param(TWO_FIRMS, "Acme reported revenue of 25 billion dollars [1].", id="firm"),
        pytest.param(TWO_YEARS, "Revenue was 47 billion dollars in 2024 [1].", id="year"),
        pytest.param(TWO_CURRENCIES, GOOD, id="currency"),
        pytest.param(TABLE, "Data Center revenue was 47525 in fiscal year 2024 [1].", id="column"),
        pytest.param(
            BASE + " Profit was 12 billion dollars.",
            GOOD + " Profit was 12 billion dollars [1].",
            id="reused-source",
        ),
        pytest.param(
            "NVIDIA Corp. reported revenue of 47 billion dollars.",
            "NVIDIA Corp. reported revenue of 47 billion dollars [1].",
            id="abbreviation",
        ),
    ],
)
def test_supported(source: str, answer: str) -> None:
    result = finalize(source, answer)
    assert result.is_answerable and result.citations and result.confidence_score > 0
    assert result.answer == answer


@pytest.mark.parametrize(
    ("source", "answer"),
    [
        pytest.param(BASE, TRAILING, id="uncited-trailing-clause"),
        pytest.param(BASE, QUOTED, id="valid-quote-false-assertion"),
        pytest.param(BASE, GOOD + " Revenue was 999 billion dollars [1].", id="reused-source"),
        pytest.param(TWO_FIRMS, WRONG_FIRM, id="wrong-firm"),
        pytest.param(TWO_YEARS, WRONG_YEAR, id="wrong-year"),
        pytest.param(TWO_CURRENCIES, WRONG_CURRENCY, id="wrong-currency"),
        pytest.param(
            BASE + " Net income was 47 million dollars.",
            "Revenue was 47 million dollars [1].",
            id="wrong-metric-scale",
        ),
        pytest.param(TABLE, WRONG_COLUMN, id="wrong-year-column"),
    ],
)
def test_reject(source: str, answer: str) -> None:
    result = finalize(source, answer)
    assert not result.is_answerable, (result.answer, [c.supporting_quote for c in result.citations])
    assert result.confidence_score == 0 and not result.citations
    assert result.answer == finalize(BASE, "").answer


@pytest.mark.asyncio
@pytest.mark.parametrize("draft", [TRAILING, QUOTED], ids=["trailing", "quoted"])
async def test_terminal_answer_memory_and_replay(draft: str) -> None:
    cache = SemanticCacheService(MockRedis())
    memory = _FakeMemory()
    runner = _make_runner(llm_text=draft, chunks=[evidence(BASE)], cache=cache, memory=memory)
    q = "What was revenue?"
    stream = await runner.stream_query(QueryRequest(query=q, session_id="A"), client_id="local")
    finals = [ev.response async for ev in stream.events if isinstance(ev, AnswerEvent)]
    assert len(finals) == 1
    second = await runner.run_query(QueryRequest(query=q, session_id="B"), client_id="local")
    assert (
        finals[0].is_answerable,
        second.cache_hit,
        second.response.is_answerable,
        memory.turns,
    ) == (False, False, False, [])
    for response in (finals[0], second.response):
        assert "999" not in response.answer
        assert not response.citations and response.confidence_score == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["store", "read"])
async def test_cache_rejects_false_text_with_real_quote(mode: str) -> None:
    db = MockRedis()
    cache = SemanticCacheService(db)
    vector = [1.0, 0.0]
    good = finalize(BASE, GOOD)
    false_answer = "Revenue was 999 billion dollars [1]."
    if mode == "store":
        assert not await cache.store(
            vector, "scope", good.model_copy(update={"answer": false_answer})
        )
    else:
        assert await cache.store(vector, "scope", good)
        assert (await cache.lookup(vector, "scope"))[0] is not None
        key = next(k for k in db.strings if k.startswith("semcache:resp:"))
        payload = json.loads(db.strings[key])
        payload["answer"] = false_answer
        await db.set(key, json.dumps(payload))
    assert (await cache.lookup(vector, "scope"))[0] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "answer"),
    [(TWO_FIRMS, WRONG_FIRM), (TWO_CURRENCIES, WRONG_CURRENCY), (TABLE, WRONG_COLUMN)],
    ids=["firm", "currency", "year-column"],
)
async def test_facts_need_matching_evidence(source: str, answer: str) -> None:
    facts = await FactExtractorAndVerifier().extract_and_verify(
        query="What was revenue?", answer=answer, chunks=[evidence(source)], is_answerable=True
    )
    assert all(f.status != ExtractionStatus.VERIFIED for f in facts), facts
