"""Unit tests for SafeSQLTool and ExternalSearchTool."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.core.exceptions import SafeSQLError
from app.schemas.query import CitationSourceType
from app.services.agent.external_search import ExternalSearchTool
from app.services.agent.sql_tool import SafeSQLTool


class TestSafeSQLToolValidation:
    """Test suite for SQL sandbox validation and security checks."""

    @pytest.fixture
    def tool(self) -> SafeSQLTool:
        return SafeSQLTool(llm_provider=None)

    def test_valid_select_allowed(self, tool: SafeSQLTool) -> None:
        valid_query = (
            "SELECT company, metric_name, metric_value "
            "FROM financial_metrics WHERE fiscal_year = 2023"
        )
        cleaned = tool.validate_sql(valid_query)
        assert cleaned == f"{valid_query} LIMIT 50"

    def test_valid_select_with_trailing_semicolon_and_spaces(self, tool: SafeSQLTool) -> None:
        query = "SELECT company, metric_name FROM financial_metrics WHERE fiscal_year = 2023  ;  "
        cleaned = tool.validate_sql(query)
        expected = (
            "SELECT company, metric_name FROM financial_metrics WHERE fiscal_year = 2023 LIMIT 50"
        )
        assert cleaned == expected

    def test_valid_select_preserves_existing_limit(self, tool: SafeSQLTool) -> None:
        query = (
            "SELECT company, metric_name FROM financial_metrics WHERE fiscal_year = 2023 LIMIT 10"
        )
        cleaned = tool.validate_sql(query)
        assert cleaned == query

    def test_cte_query_allowed(self, tool: SafeSQLTool) -> None:
        cte_query = (
            "WITH apple_rev AS ("
            "SELECT company, metric_value FROM financial_metrics WHERE company = 'Apple'"
            ") SELECT company, metric_value FROM apple_rev LIMIT 5"
        )
        cleaned = tool.validate_sql(cte_query)
        assert cleaned == cte_query

    def test_cte_query_auto_limit(self, tool: SafeSQLTool) -> None:
        cte_query = (
            "WITH apple_metrics AS ("
            "SELECT * FROM financial_metrics WHERE company = 'Apple'"
            ") SELECT * FROM apple_metrics"
        )
        cleaned = tool.validate_sql(cte_query)
        assert cleaned == f"{cte_query} LIMIT 50"

    def test_cte_query_with_column_list(self, tool: SafeSQLTool) -> None:
        cte_query = (
            "WITH apple_metrics (company, metric_value) AS ("
            "SELECT company, metric_value FROM financial_metrics WHERE company = 'Apple'"
            ") SELECT company, metric_value FROM apple_metrics"
        )
        cleaned = tool.validate_sql(cte_query)
        assert cleaned == f"{cte_query} LIMIT 50"

    def test_public_schema_table_allowed(self, tool: SafeSQLTool) -> None:
        query = (
            "SELECT company, metric_value FROM public.financial_metrics WHERE fiscal_year = 2023"
        )
        cleaned = tool.validate_sql(query)
        assert cleaned == f"{query} LIMIT 50"

    def test_multiple_ctes_allowed(self, tool: SafeSQLTool) -> None:
        query = (
            "WITH cte1 AS ("
            "SELECT company, metric_value FROM financial_metrics WHERE company = 'Apple'"
            "), cte2 (company, metric_value) AS ("
            "SELECT company, metric_value FROM financial_metrics WHERE company = 'NVIDIA'"
            ") SELECT * FROM cte1 UNION ALL SELECT * FROM cte2"
        )
        cleaned = tool.validate_sql(query)
        assert cleaned == f"{query} LIMIT 50"

    @pytest.mark.parametrize(
        "valid_sql",
        [
            "SELECT EXTRACT(YEAR FROM created_at) FROM financial_metrics",
            "SELECT company FROM financial_metrics WHERE EXTRACT(MONTH FROM created_at) = 1",
            "SELECT TRIM(BOTH ' ' FROM company) FROM financial_metrics",
            "SELECT TRIM(LEADING 'A' FROM company) FROM financial_metrics",
            "SELECT TRIM(' ' FROM company) FROM financial_metrics",
            "SELECT SUBSTRING(company FROM 1 FOR 3) FROM financial_metrics",
            "SELECT company FROM financial_metrics WHERE metric_name = 'value FROM other_table'",
            "SELECT company FROM financial_metrics WHERE metric_name = 'a, b'",
            "SELECT * FROM (SELECT company FROM financial_metrics) sub",
            (
                "SELECT * FROM (SELECT company FROM financial_metrics) AS sub "
                "WHERE sub.company = 'Apple'"
            ),
            'SELECT * FROM "financial_metrics" WHERE fiscal_year = 2023',
            "SELECT * FROM financial_metrics WHERE company IS DISTINCT FROM 'Other'",
            (
                "SELECT a.company FROM financial_metrics a "
                "JOIN financial_metrics b ON a.company = b.company"
            ),
        ],
    )
    def test_valid_sql_functions_subqueries_and_literals(
        self, tool: SafeSQLTool, valid_sql: str
    ) -> None:
        cleaned = tool.validate_sql(valid_sql)
        assert cleaned == f"{valid_sql} LIMIT 50"

    @pytest.mark.parametrize(
        "malicious_sql",
        [
            "SELECT * FROM financial_metrics; DROP TABLE financial_metrics;",
            "SELECT * FROM financial_metrics WHERE fiscal_year = 2023; SELECT * FROM users;",
            "SELECT * FROM financial_metrics -- bypass checks",
            "SELECT * FROM financial_metrics /* comment block */ WHERE 1=1",
            "SELECT * FROM financial_metrics # mysql hash comment",
            "INSERT INTO financial_metrics (company) VALUES ('HackerCorp')",
            "DELETE FROM financial_metrics WHERE company = 'Apple'",
            "UPDATE financial_metrics SET metric_value = 0",
            "DROP TABLE financial_metrics",
            "TRUNCATE TABLE financial_metrics",
            "SELECT * FROM pg_catalog.pg_tables",
            "SELECT * FROM information_schema.tables",
            "SELECT * FROM documents",  # Not financial_metrics
            "SELECT * FROM document_chunks",  # Disallowed table (defense in depth)
            'SELECT * FROM "document_chunks"',  # Quoted disallowed table
            "SELECT * FROM financial_metrics, documents",  # Comma join attack
            # Exact #2 bypass repro
            "SELECT dc.raw_text FROM (SELECT 1 FROM financial_metrics) a, document_chunks dc",
            # Generic subquery + comma-join bypass
            "SELECT ot.secret FROM (SELECT 1 FROM financial_metrics) a, other_table ot",
            "SELECT * FROM financial_metrics a, financial_metrics b",  # Comma-join prohibited
            # Subquery comma-join attack
            "SELECT * FROM (SELECT * FROM secret_table) sub, financial_metrics",
            "SELECT * FROM financial_metrics JOIN documents ON 1=1",  # Explicit join attack
            # Explicit join to document_chunks
            "SELECT * FROM financial_metrics JOIN document_chunks dc ON 1=1",
            # Join subquery attack
            "SELECT * FROM financial_metrics JOIN (SELECT * FROM secret_table) s ON 1=1",
            "SELECT * FROM financial_metrics UNION SELECT * FROM documents",  # Union attack
            # Union non-disallowed table attack
            "SELECT * FROM financial_metrics UNION ALL SELECT * FROM other_table",
            "SELECT * FROM other_schema.financial_metrics",  # Non-public schema-qualified table
            # WHERE subquery attack
            "SELECT * FROM financial_metrics WHERE EXISTS (SELECT 1 FROM other_table)",
            # CTE body attack
            "WITH c1 AS (SELECT * FROM other_table) SELECT * FROM c1 JOIN financial_metrics ON 1=1",
            # Subquery inside EXTRACT
            "SELECT EXTRACT(YEAR FROM (SELECT created_at FROM other_table)) FROM financial_metrics",
            # Parenthesized FROM/JOIN bypasses
            "SELECT * FROM (financial_metrics JOIN other_table ON 1=1)",
            "SELECT * FROM (financial_metrics, other_table)",
            "SELECT * FROM ((financial_metrics JOIN other_table ON 1=1))",
            # PostgreSQL TABLE <target> syntax bypasses
            "SELECT * FROM financial_metrics UNION TABLE other_table",
            "SELECT * FROM financial_metrics UNION ALL TABLE other_table",
            "SELECT * FROM financial_metrics INTERSECT TABLE other_table",
            "SELECT * FROM financial_metrics EXCEPT TABLE other_table",
            "SELECT * FROM (TABLE other_table) sub",
            "WITH c1 AS (TABLE other_table) SELECT * FROM c1 JOIN financial_metrics ON 1=1",
            "SELECT * FROM financial_metrics WHERE company = 'Apple",  # Unbalanced quote
            "SELECT * FROM financial_metrics WHERE (fiscal_year = 2023",  # Unbalanced paren
            "SELECT * FROM financial_metrics) WHERE (fiscal_year = 2023",  # Mismatched paren
        ],
    )
    def test_rejects_unsafe_queries(self, tool: SafeSQLTool, malicious_sql: str) -> None:
        with pytest.raises(SafeSQLError):
            tool.validate_sql(malicious_sql)


class TestSafeSQLToolFormatting:
    """Offline unit tests for SQL result formatting."""

    def test_format_as_chunk(self) -> None:
        tool = SafeSQLTool()
        cols = ["company", "metric_name", "metric_value"]
        rows = [["Apple", "revenue", 383285.0]]
        chunk = tool.format_as_chunk(cols, rows, sql_query="SELECT ...", source_id=2)

        assert chunk.source_id == 2
        assert chunk.source_type == CitationSourceType.SQL_TABLE
        assert chunk.metadata["source_type"] == "sql_table"
        assert "Apple" in chunk.text
        assert "383285.0" in chunk.text


class TestExternalSearchTool:
    """Test suite for pluggable external web search tool and citation segregation."""

    @pytest.mark.asyncio
    async def test_gated_by_allow_external_fallback(self) -> None:
        tool = ExternalSearchTool()
        # Disabled: must not issue any HTTP call
        with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
            chunks = await tool.search("Apple latest products", allow_external_fallback=False)
            assert len(chunks) == 0
            mock_get.assert_not_awaited()

        # Enabled: mock Wikipedia Action API search response (no network access in unit tests)
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "query": {
                "search": [
                    {
                        "title": "Apple Inc.",
                        "snippet": (
                            '<span class="searchmatch">Apple</span> Inc. is an American '
                            "multinational technology company."
                        ),
                    }
                ]
            }
        }
        with patch("httpx.AsyncClient.get", new_callable=AsyncMock, return_value=mock_response):
            chunks_enabled = await tool.search("Apple Inc.", allow_external_fallback=True)
        assert len(chunks_enabled) > 0
        chunk = chunks_enabled[0]
        assert chunk.source_type == CitationSourceType.EXTERNAL_WEB
        assert chunk.metadata["source_type"] == "external_web"
        assert chunk.metadata["title"] == "Apple Inc."
        assert chunk.metadata["url"] == "https://en.wikipedia.org/wiki/Apple_Inc."
        assert "<span" not in chunk.text
