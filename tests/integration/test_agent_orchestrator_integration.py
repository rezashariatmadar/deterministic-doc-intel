"""Integration tests for AgentOrchestrator structured SQL execution."""

from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.schemas.query import IntentRoute
from app.services.agent.orchestrator import AgentOrchestrator, AgentState
from app.services.providers.base import EmbeddingProvider, LLMProvider


class _MockAgentLLM(LLMProvider):
    def __init__(self) -> None:
        super().__init__(model_name="mock-agent-llm")
        self.generate_mock = AsyncMock()

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        res = await self.generate_mock(prompt, system_prompt=system_prompt, temperature=temperature)
        return str(res)

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> AsyncGenerator[str, None]:
        yield "mock"


class _MockAgentEmbedding(EmbeddingProvider):
    def __init__(self) -> None:
        super().__init__(model_name="mock-embedding", dimension=1024)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 1024 for _ in texts]

    async def embed_query(self, query: str) -> list[float]:
        return [0.1] * 1024


@pytest.mark.asyncio
async def test_structured_sql_analytics_route_execution(db_session: AsyncSession) -> None:
    """Execute Text-to-SQL route against seeded financial_metrics in disposable PostgreSQL."""
    mock_llm = _MockAgentLLM()

    async def mock_generate(
        prompt: str, system_prompt: str | None = None, temperature: float = 0.0
    ) -> str:
        if "<source id=" not in prompt and (
            "financial_metrics" in prompt or "Text-to-SQL" in prompt
        ):
            return (
                "SELECT company, fiscal_year, metric_name, metric_value "
                "FROM financial_metrics WHERE company = 'Apple' AND fiscal_year = 2023"
            )
        return "Apple reported revenue of 383285.0 for fiscal year 2023 [1]."

    mock_llm.generate_mock.side_effect = mock_generate

    orchestrator = AgentOrchestrator(
        db=db_session,
        embedding_provider=_MockAgentEmbedding(),
        llm_provider=mock_llm,
    )
    sql_q = "What was Apple's total revenue in fiscal year 2023 in the database?"
    state = AgentState(
        query=sql_q,
        original_query=sql_q,
        route_override=IntentRoute.STRUCTURED_SQL_ANALYTICS,
    )
    response = await orchestrator.run(state)
    assert response.is_answerable is True
    assert response.route == IntentRoute.STRUCTURED_SQL_ANALYTICS
    assert response.sql_query_executed is not None
    assert "financial_metrics" in response.sql_query_executed
    steps = [t.step for t in response.execution_trace]
    assert "sql_node" in steps
    assert "generate_node" in steps
