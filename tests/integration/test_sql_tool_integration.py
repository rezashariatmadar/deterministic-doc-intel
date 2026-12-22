"""Integration tests for SafeSQLTool execution against disposable PostgreSQL."""

from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import SafeSQLError
from app.services.agent.sql_tool import SafeSQLTool
from app.services.providers.base import LLMProvider


class MockSQLLLM(LLMProvider):
    def __init__(self) -> None:
        super().__init__(model_name="mock-sql-llm")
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


class TestSafeSQLToolExecution:
    """Test suite for sandbox execution against PostgreSQL database."""

    @pytest.mark.asyncio
    async def test_execute_and_fetch_apple_nvidia_seed(self, db_session: AsyncSession) -> None:
        tool = SafeSQLTool()
        # Query Apple FY23 revenue
        sql = (
            "SELECT company, fiscal_year, metric_name, metric_value "
            "FROM financial_metrics "
            "WHERE company = 'Apple' AND fiscal_year = 2023 AND metric_name = 'revenue'"
        )
        cols, rows = await tool.execute_query(db_session, sql)
        assert cols == ["company", "fiscal_year", "metric_name", "metric_value"]
        assert len(rows) == 1
        assert rows[0][0] == "Apple"
        assert rows[0][1] == 2023
        assert rows[0][3] == 383285.0

        # Query NVIDIA FY24 net income
        sql_nvda = (
            "SELECT metric_value FROM financial_metrics "
            "WHERE company = 'NVIDIA' AND fiscal_year = 2024 AND metric_name = 'net_income'"
        )
        cols, rows = await tool.execute_query(db_session, sql_nvda)
        assert len(rows) == 1
        assert rows[0][0] == 29760.0
        assert tool.last_executed_sql == f"{sql_nvda} LIMIT 50"

    @pytest.mark.asyncio
    async def test_session_rollback_on_execution_error(self, db_session: AsyncSession) -> None:
        tool = SafeSQLTool()
        # Invalid column in financial_metrics
        bad_sql = "SELECT non_existent_column FROM financial_metrics"
        with pytest.raises(SafeSQLError):
            await tool.execute_query(db_session, bad_sql)

        # Ensure session is still usable because rollback was executed (Trap 3)
        valid_sql = "SELECT count(*) FROM financial_metrics"
        _, rows = await tool.execute_query(db_session, valid_sql)
        assert rows[0][0] > 0

    @pytest.mark.asyncio
    async def test_self_correction_retry(self, db_session: AsyncSession) -> None:
        mock_llm = MockSQLLLM()
        # LLM corrects invalid column 'rev' to 'metric_value'
        mock_llm.generate_mock.return_value = (
            "SELECT company, metric_value FROM financial_metrics "
            "WHERE metric_name = 'revenue' LIMIT 1"
        )
        tool = SafeSQLTool(llm_provider=mock_llm, max_correction_retries=1)

        bad_initial_sql = (
            "SELECT company, rev FROM financial_metrics WHERE metric_name = 'revenue' LIMIT 1"
        )
        cols, rows = await tool.execute_query(db_session, bad_initial_sql)
        assert "metric_value" in cols
        assert len(rows) == 1
        mock_llm.generate_mock.assert_awaited_once()
