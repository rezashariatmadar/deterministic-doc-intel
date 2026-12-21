"""Safe Read-Only Text-to-SQL Sandbox with AST/regex security guards and self-correction."""

import asyncio
import logging
import re
import uuid
from dataclasses import dataclass
from typing import Any, ClassVar

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import SafeSQLError
from app.schemas.query import CitationSourceType, RetrievedChunk
from app.services.providers.base import LLMProvider

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _SQLToken:
    """Single lexical token produced by SafeSQLTool's SQL lexer."""

    kind: str  # "WORD", "IDENT", "STRING", "NUMBER", "PUNCT", "OP"
    value: str


class SafeSQLTool:
    """Validates, sanitizes, executes read-only SQL queries and converts results to chunks."""

    FORBIDDEN_KEYWORDS: ClassVar[re.Pattern[str]] = re.compile(
        r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|REPLACE|GRANT|REVOKE|"
        r"EXECUTE|EXEC|CALL|COPY|VACUUM|INTO|SET|BEGIN|COMMIT|ROLLBACK)\b",
        re.IGNORECASE,
    )
    SYSTEM_SCHEMAS: ClassVar[re.Pattern[str]] = re.compile(
        r"\b(?:information_schema|pg_catalog|pg_|sqlite_|current_setting|"
        r"current_user|session_user)\b",
        re.IGNORECASE,
    )
    DISALLOWED_TABLES: ClassVar[re.Pattern[str]] = re.compile(
        r"\b(?:documents|document_chunks|chunks|parent_chunks|query_logs|alembic_version)\b",
        re.IGNORECASE,
    )
    COMMENT_PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"(?:--|/\*|\*/|#)")
    ALLOWED_TABLE_NAMES: ClassVar[frozenset[str]] = frozenset(
        {"financial_metrics", "public.financial_metrics"}
    )
    _FROM_CLAUSE_FUNCTIONS: ClassVar[frozenset[str]] = frozenset(
        {"extract", "trim", "substring", "overlay"}
    )
    _JOIN_PREFIX_KEYWORDS: ClassVar[frozenset[str]] = frozenset(
        {"inner", "left", "right", "full", "cross", "natural", "outer"}
    )
    _CLAUSE_STOP_KEYWORDS: ClassVar[frozenset[str]] = frozenset(
        {
            "where",
            "group",
            "having",
            "order",
            "limit",
            "offset",
            "fetch",
            "union",
            "intersect",
            "except",
            "window",
            "on",
            "using",
            "join",
            "inner",
            "left",
            "right",
            "full",
            "cross",
            "natural",
            "outer",
            "for",
        }
    )

    def __init__(
        self,
        llm_provider: LLMProvider | None = None,
        timeout_ms: int = 3000,
        max_correction_retries: int = 1,
    ) -> None:
        self.llm_provider = llm_provider
        self.timeout_ms = timeout_ms
        self.max_correction_retries = max_correction_retries
        self.last_executed_sql: str | None = None

    def _tokenize_and_check_balanced(self, sql: str) -> list[_SQLToken]:
        """Lex SQL into tokens while verifying balanced quotes and parentheses."""
        tokens: list[_SQLToken] = []
        n = len(sql)
        i = 0
        paren_depth = 0

        while i < n:
            ch = sql[i]
            if ch.isspace():
                i += 1
                continue

            if ch == "'":
                start = i
                i += 1
                closed = False
                while i < n:
                    if sql[i] == "'":
                        if i + 1 < n and sql[i + 1] == "'":
                            i += 2
                            continue
                        i += 1
                        closed = True
                        break
                    i += 1
                if not closed:
                    raise SafeSQLError("Unbalanced single quotes in SQL query.", query=sql)
                tokens.append(_SQLToken("STRING", sql[start:i]))
                continue

            if ch == '"':
                i += 1
                chars: list[str] = []
                closed = False
                while i < n:
                    if sql[i] == '"':
                        if i + 1 < n and sql[i + 1] == '"':
                            chars.append('"')
                            i += 2
                            continue
                        i += 1
                        closed = True
                        break
                    chars.append(sql[i])
                    i += 1
                if not closed:
                    raise SafeSQLError("Unbalanced double quotes in SQL query.", query=sql)
                tokens.append(_SQLToken("IDENT", "".join(chars)))
                continue

            if ch == "(":
                paren_depth += 1
                tokens.append(_SQLToken("PUNCT", "("))
                i += 1
                continue

            if ch == ")":
                paren_depth -= 1
                if paren_depth < 0:
                    raise SafeSQLError("Mismatched parentheses in SQL query.", query=sql)
                tokens.append(_SQLToken("PUNCT", ")"))
                i += 1
                continue

            if ch in ",.;":
                tokens.append(_SQLToken("PUNCT", ch))
                i += 1
                continue

            if ch.isalpha() or ch == "_":
                start = i
                i += 1
                while i < n and (sql[i].isalnum() or sql[i] == "_"):
                    i += 1
                tokens.append(_SQLToken("WORD", sql[start:i]))
                continue

            if ch.isdigit():
                start = i
                i += 1
                while i < n and (sql[i].isdigit() or sql[i] == "."):
                    i += 1
                tokens.append(_SQLToken("NUMBER", sql[start:i]))
                continue

            tokens.append(_SQLToken("OP", ch))
            i += 1

        if paren_depth != 0:
            raise SafeSQLError("Unbalanced parentheses in SQL query.", query=sql)

        return tokens

    @staticmethod
    def _find_matching_paren(tokens: list[_SQLToken], open_idx: int, end: int, sql: str) -> int:
        depth = 0
        for idx in range(open_idx, end):
            tok = tokens[idx]
            if tok.kind == "PUNCT" and tok.value == "(":
                depth += 1
            elif tok.kind == "PUNCT" and tok.value == ")":
                depth -= 1
                if depth == 0:
                    return idx
        raise SafeSQLError("Unbalanced parentheses in SQL query.", query=sql)

    @staticmethod
    def _is_kw(token: _SQLToken, keyword: str) -> bool:
        return token.kind == "WORD" and token.value.lower() == keyword

    @staticmethod
    def _is_punct(token: _SQLToken, punct: str) -> bool:
        return token.kind == "PUNCT" and token.value == punct

    def _skip_optional_alias(self, tokens: list[_SQLToken], pos: int, end: int, sql: str) -> int:
        """Advance past an optional table alias `[AS] alias [(col1, col2)]`."""
        if pos >= end:
            return pos

        if self._is_kw(tokens[pos], "as"):
            pos += 1
            if pos >= end or tokens[pos].kind not in ("WORD", "IDENT"):
                return pos
            pos += 1
        elif tokens[pos].kind == "IDENT":
            pos += 1
        elif tokens[pos].kind == "WORD":
            if tokens[pos].value.lower() in self._CLAUSE_STOP_KEYWORDS:
                return pos
            pos += 1
        else:
            return pos

        # Optional column alias list: alias (col1, col2)
        if pos < end and self._is_punct(tokens[pos], "("):
            close_idx = self._find_matching_paren(tokens, pos, end, sql)
            pos = close_idx + 1
        return pos

    def _validate_table_ref(
        self,
        tokens: list[_SQLToken],
        pos: int,
        end: int,
        allowed_ctes: set[str],
        sql: str,
    ) -> int:
        """Validate a single FROM/JOIN table reference (identifier, subquery, or paren group)."""
        if pos >= end:
            raise SafeSQLError("Expected table reference after FROM/JOIN.", query=sql)

        if self._is_kw(tokens[pos], "lateral"):
            pos += 1
            if pos >= end:
                raise SafeSQLError("Expected table reference after LATERAL.", query=sql)

        if self._is_punct(tokens[pos], "("):
            close_idx = self._find_matching_paren(tokens, pos, end, sql)
            inner_start = pos + 1
            if inner_start < close_idx and (
                self._is_kw(tokens[inner_start], "select")
                or self._is_kw(tokens[inner_start], "with")
                or self._is_kw(tokens[inner_start], "table")
            ):
                self._validate_query_slice(tokens, inner_start, close_idx, set(allowed_ctes), sql)
            else:
                # Parenthesized join expression inside FROM/JOIN: validate full slice
                inner_pos = self._validate_from_clause(
                    tokens, inner_start, close_idx, allowed_ctes, sql
                )
                while inner_pos < close_idx:
                    inner_tok = tokens[inner_pos]
                    if self._is_punct(inner_tok, "("):
                        sub_close = self._find_matching_paren(tokens, inner_pos, close_idx, sql)
                        self._validate_paren_group(tokens, inner_pos, sub_close, allowed_ctes, sql)
                        inner_pos = sub_close + 1
                    elif self._is_kw(inner_tok, "join"):
                        inner_pos = self._validate_table_ref(
                            tokens, inner_pos + 1, close_idx, allowed_ctes, sql
                        )
                    elif self._is_punct(inner_tok, ","):
                        inner_pos = self._validate_table_ref(
                            tokens, inner_pos + 1, close_idx, allowed_ctes, sql
                        )
                        raise SafeSQLError(
                            "Comma-separated multi-table joins are prohibited in SQL sandbox.",
                            query=sql,
                        )
                    else:
                        inner_pos += 1
            return self._skip_optional_alias(tokens, close_idx + 1, end, sql)

        if tokens[pos].kind not in ("WORD", "IDENT"):
            raise SafeSQLError(
                f"Queries are restricted to 'financial_metrics', forbidden target: "
                f"'{tokens[pos].value}'",
                query=sql,
            )

        # Read possibly schema-qualified identifier: a.b or a.b.c
        parts = [tokens[pos].value]
        pos += 1
        while (
            pos + 1 < end
            and self._is_punct(tokens[pos], ".")
            and tokens[pos + 1].kind in ("WORD", "IDENT")
        ):
            parts.append(tokens[pos + 1].value)
            pos += 2

        full_name = ".".join(parts)
        normalized = full_name.lower()

        is_allowed = normalized in self.ALLOWED_TABLE_NAMES or (
            len(parts) == 1 and normalized in allowed_ctes
        )
        if not is_allowed:
            raise SafeSQLError(
                f"Queries are restricted to 'financial_metrics', forbidden target: '{full_name}'",
                query=sql,
            )

        return self._skip_optional_alias(tokens, pos, end, sql)

    def _validate_paren_group(
        self,
        tokens: list[_SQLToken],
        open_idx: int,
        close_idx: int,
        allowed_ctes: set[str],
        sql: str,
        ignore_direct_from: bool = False,
    ) -> None:
        """Validate contents inside parentheses (subquery, function call, or expression)."""
        inner_start = open_idx + 1
        if inner_start < close_idx and (
            self._is_kw(tokens[inner_start], "select")
            or self._is_kw(tokens[inner_start], "with")
            or self._is_kw(tokens[inner_start], "table")
        ):
            self._validate_query_slice(tokens, inner_start, close_idx, set(allowed_ctes), sql)
            return

        pos = inner_start
        while pos < close_idx:
            tok = tokens[pos]
            if self._is_punct(tok, "("):
                prev_word = (
                    tokens[pos - 1].value.lower()
                    if pos > inner_start and tokens[pos - 1].kind == "WORD"
                    else ""
                )
                sub_close = self._find_matching_paren(tokens, pos, close_idx, sql)
                self._validate_paren_group(
                    tokens,
                    pos,
                    sub_close,
                    allowed_ctes,
                    sql,
                    ignore_direct_from=prev_word in self._FROM_CLAUSE_FUNCTIONS,
                )
                pos = sub_close + 1
                continue

            if self._is_kw(tok, "from"):
                if ignore_direct_from:
                    pos += 1
                    continue
                prev_tok = tokens[pos - 1] if pos > inner_start else None
                if prev_tok is not None and self._is_kw(prev_tok, "distinct"):
                    pos += 1
                    continue
                pos = self._validate_from_clause(tokens, pos + 1, close_idx, allowed_ctes, sql)
                continue

            if self._is_kw(tok, "join"):
                pos = self._validate_table_ref(tokens, pos + 1, close_idx, allowed_ctes, sql)
                continue

            pos += 1

    def _validate_from_clause(
        self,
        tokens: list[_SQLToken],
        pos: int,
        end: int,
        allowed_ctes: set[str],
        sql: str,
    ) -> int:
        """Validate FROM target and reject comma-separated multi-table joins."""
        pos = self._validate_table_ref(tokens, pos, end, allowed_ctes, sql)
        while pos < end and self._is_punct(tokens[pos], ","):
            # Validate target after comma too so forbidden tables produce clear allowlist errors
            pos = self._validate_table_ref(tokens, pos + 1, end, allowed_ctes, sql)
            raise SafeSQLError(
                "Comma-separated multi-table joins are prohibited in SQL sandbox.",
                query=sql,
            )
        return pos

    def _validate_query_slice(
        self,
        tokens: list[_SQLToken],
        start: int,
        end: int,
        outer_ctes: set[str],
        sql: str,
    ) -> None:
        """Validate a SELECT/WITH query slice enforcing strict FROM/JOIN table allowlist."""
        local_ctes = set(outer_ctes)
        pos = start

        # Parse WITH [RECURSIVE] CTE definitions at this query level
        if pos < end and self._is_kw(tokens[pos], "with"):
            pos += 1
            is_recursive = False
            if pos < end and self._is_kw(tokens[pos], "recursive"):
                is_recursive = True
                pos += 1

            while pos < end:
                if tokens[pos].kind not in ("WORD", "IDENT"):
                    raise SafeSQLError("Invalid CTE alias in WITH clause.", query=sql)
                alias = tokens[pos].value.lower()
                pos += 1

                # Optional column list: cte_name (col1, col2)
                if pos < end and self._is_punct(tokens[pos], "("):
                    pos = self._find_matching_paren(tokens, pos, end, sql) + 1

                if pos >= end or not self._is_kw(tokens[pos], "as"):
                    raise SafeSQLError("Expected AS in WITH CTE definition.", query=sql)
                pos += 1

                # Optional PostgreSQL materialization hints
                if pos < end and self._is_kw(tokens[pos], "not"):
                    pos += 1
                if pos < end and self._is_kw(tokens[pos], "materialized"):
                    pos += 1

                if pos >= end or not self._is_punct(tokens[pos], "("):
                    raise SafeSQLError("Expected '(' starting CTE body.", query=sql)

                body_close = self._find_matching_paren(tokens, pos, end, sql)
                body_ctes = set(local_ctes)
                if is_recursive:
                    body_ctes.add(alias)
                self._validate_query_slice(tokens, pos + 1, body_close, body_ctes, sql)
                local_ctes.add(alias)
                pos = body_close + 1

                if pos < end and self._is_punct(tokens[pos], ","):
                    pos += 1
                    continue
                break

        # Validate remaining tokens in the query body
        body_start = pos
        expect_table_target = pos < end and self._is_kw(tokens[pos], "table")
        while pos < end:
            tok = tokens[pos]
            if expect_table_target and self._is_kw(tok, "table"):
                expect_table_target = False
                pos = self._validate_table_ref(tokens, pos + 1, end, local_ctes, sql)
                continue

            if (
                self._is_kw(tok, "union")
                or self._is_kw(tok, "intersect")
                or self._is_kw(tok, "except")
            ):
                expect_table_target = True
                pos += 1
                if pos < end and (
                    self._is_kw(tokens[pos], "all") or self._is_kw(tokens[pos], "distinct")
                ):
                    pos += 1
                continue

            if expect_table_target:
                expect_table_target = False

            if self._is_punct(tok, "("):
                prev_word = (
                    tokens[pos - 1].value.lower()
                    if pos > body_start and tokens[pos - 1].kind == "WORD"
                    else ""
                )
                close_idx = self._find_matching_paren(tokens, pos, end, sql)
                self._validate_paren_group(
                    tokens,
                    pos,
                    close_idx,
                    local_ctes,
                    sql,
                    ignore_direct_from=prev_word in self._FROM_CLAUSE_FUNCTIONS,
                )
                pos = close_idx + 1
                continue

            if self._is_kw(tok, "from"):
                prev_tok = tokens[pos - 1] if pos > body_start else None
                if prev_tok is not None and self._is_kw(prev_tok, "distinct"):
                    pos += 1
                    continue
                pos = self._validate_from_clause(tokens, pos + 1, end, local_ctes, sql)
                continue

            if self._is_kw(tok, "join"):
                pos = self._validate_table_ref(tokens, pos + 1, end, local_ctes, sql)
                continue

            pos += 1

    def _has_top_level_limit(self, tokens: list[_SQLToken]) -> bool:
        """Return True if the query has a top-level LIMIT <number> clause."""
        depth = 0
        for idx, tok in enumerate(tokens):
            if self._is_punct(tok, "("):
                depth += 1
            elif self._is_punct(tok, ")"):
                depth -= 1
            elif (
                depth == 0
                and self._is_kw(tok, "limit")
                and idx + 1 < len(tokens)
                and tokens[idx + 1].kind == "NUMBER"
            ):
                return True
        return False

    def validate_sql(self, sql_query: str) -> str:
        """Validate read-only query against security sandbox rules."""
        if not sql_query or not sql_query.strip():
            raise SafeSQLError("Empty SQL query.")

        cleaned = sql_query.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = re.sub(r"[\s;]+$", "", cleaned).strip()

        # Reject internal semicolons
        if ";" in cleaned:
            raise SafeSQLError(
                "Multiple statements or internal semicolons are prohibited.",
                query=cleaned,
            )

        # Reject SQL comments
        if self.COMMENT_PATTERN.search(cleaned):
            raise SafeSQLError(
                "SQL comments are strictly prohibited in sandbox queries.",
                query=cleaned,
            )

        # Structural lexer check: balanced quotes and parentheses
        tokens = self._tokenize_and_check_balanced(cleaned)
        if not tokens:
            raise SafeSQLError("Empty SQL query.")

        # Reject forbidden DDL / DML keywords
        match_forbidden = self.FORBIDDEN_KEYWORDS.search(cleaned)
        if match_forbidden:
            raise SafeSQLError(
                f"Forbidden SQL keyword detected: '{match_forbidden.group(0)}'",
                query=cleaned,
            )

        # Reject system catalog / schema references
        match_sys = self.SYSTEM_SCHEMAS.search(cleaned)
        if match_sys:
            raise SafeSQLError(
                f"Access to system catalogs/functions is prohibited: '{match_sys.group(0)}'",
                query=cleaned,
            )

        # Reject explicit access to other application tables (defense in depth)
        match_disallowed = self.DISALLOWED_TABLES.search(cleaned)
        if match_disallowed:
            raise SafeSQLError(
                f"Access to table '{match_disallowed.group(0)}' is prohibited in SQL sandbox.",
                query=cleaned,
            )

        # Must be a SELECT or WITH statement
        if not (self._is_kw(tokens[0], "select") or self._is_kw(tokens[0], "with")):
            raise SafeSQLError(
                "Query must be a read-only SELECT or WITH statement.",
                query=cleaned,
            )

        # Restrict table access exclusively to financial_metrics
        if "financial_metrics" not in cleaned.lower():
            raise SafeSQLError(
                "Queries are strictly restricted to the 'financial_metrics' table.",
                query=cleaned,
            )

        # Parse and validate all FROM / JOIN / comma-join / subquery / CTE targets
        self._validate_query_slice(tokens, 0, len(tokens), set(), cleaned)

        # Enforce maximum result limit
        if not self._has_top_level_limit(tokens):
            cleaned = f"{cleaned} LIMIT 50"

        return cleaned

    async def generate_sql(self, natural_query: str) -> str:
        """Convert natural language inquiry to a clean read-only SQL query."""
        if self.llm_provider is not None:
            prompt = (
                "You are an expert Text-to-SQL translator for a Postgres database.\n"
                "You have access to ONE table:\n\n"
                "Table: financial_metrics\n"
                "Columns:\n"
                "  - company (VARCHAR, e.g. 'Apple', 'NVIDIA')\n"
                "  - ticker (VARCHAR, e.g. 'AAPL', 'NVDA')\n"
                "  - fiscal_year (INTEGER, e.g. 2022, 2023, 2024)\n"
                "  - metric_name (VARCHAR, e.g. 'revenue', 'net_income', 'gross_margin', 'eps')\n"
                "  - metric_value (FLOAT)\n"
                "  - unit (VARCHAR, e.g. 'USD_MILLIONS', 'USD_PER_SHARE')\n"
                "  - period (VARCHAR, e.g. 'FY')\n\n"
                "Rules:\n"
                "1. Return ONLY the raw SQL query. No explanation, no backticks, no semicolons.\n"
                "2. Only use SELECT on table 'financial_metrics'.\n"
                "3. Use case-insensitive matching for company.\n\n"
                f"User Question: {natural_query}\n"
                "SQL Query:"
            )
            try:
                raw_sql = await self.llm_provider.generate(
                    prompt=prompt,
                    system_prompt="You generate strictly safe, read-only SQL queries.",
                    temperature=0.0,
                )
                return self.validate_sql(raw_sql)
            except SafeSQLError:
                raise
            except Exception as exc:
                logger.warning("LLM SQL generation failed, falling back to heuristic: %s", exc)

        # Deterministic heuristic fallback
        q_lower = natural_query.lower()
        company = (
            "Apple"
            if "apple" in q_lower or "aapl" in q_lower
            else ("NVIDIA" if "nvidia" in q_lower or "nvda" in q_lower else None)
        )
        years = re.findall(r"\b(2022|2023|2024)\b", natural_query)

        conditions = ["1=1"]
        if company:
            conditions.append(f"company = '{company}'")
        if years:
            year_list = ", ".join(years)
            conditions.append(f"fiscal_year IN ({year_list})")

        sql = (
            f"SELECT company, ticker, fiscal_year, metric_name, metric_value, unit "
            f"FROM financial_metrics WHERE {' AND '.join(conditions)} "
            f"ORDER BY fiscal_year, metric_name"
        )
        return self.validate_sql(sql)

    async def self_correct_sql(self, failed_sql: str, error_message: str) -> str:
        """Self-correct a failed SQL query using LLM error guidance (1 retry allowed)."""
        if self.llm_provider is None:
            raise SafeSQLError(f"SQL execution failed: {error_message}", query=failed_sql)

        prompt = (
            "The following SQL query failed execution against table 'financial_metrics':\n\n"
            f"Failed SQL: {failed_sql}\n"
            f"Database Error: {error_message}\n\n"
            "Correct the SQL query to resolve this error. Return ONLY the corrected SQL query.\n"
            "Corrected SQL:"
        )
        try:
            corrected_raw = await self.llm_provider.generate(
                prompt=prompt,
                system_prompt="You fix SQL queries for PostgreSQL. Return only raw query.",
                temperature=0.0,
            )
            return self.validate_sql(corrected_raw)
        except Exception as exc:
            logger.warning("SQL self-correction failed: %s", exc)
            raise SafeSQLError(
                f"SQL execution and self-correction failed: {error_message}", query=failed_sql
            ) from exc

    async def execute_query(
        self,
        session: AsyncSession,
        sql_query: str,
    ) -> tuple[list[str], list[list[Any]]]:
        """Execute validated SQL query in read-only sandbox with rollback protection."""
        valid_sql = self.validate_sql(sql_query)

        retries_remaining = self.max_correction_retries
        current_sql = valid_sql

        while True:
            try:
                # Enforce database-level read-only transaction mode
                try:
                    await session.execute(text("SET TRANSACTION READ ONLY"))
                except Exception as ro_exc:
                    logger.debug("Could not set transaction to read only: %s", ro_exc)

                result = await asyncio.wait_for(
                    session.execute(text(current_sql)),
                    timeout=self.timeout_ms / 1000.0,
                )
                columns = list(result.keys())
                rows = [list(r) for r in result.fetchall()]
                self.last_executed_sql = current_sql
                await session.rollback()
                return columns, rows
            except Exception as exc:
                # CRITICAL Trap 3: Always rollback to prevent poisoning the async session
                await session.rollback()
                logger.warning("SQL execution failed for '%s': %s", current_sql, exc)

                if retries_remaining > 0 and self.llm_provider is not None:
                    retries_remaining -= 1
                    logger.info("Attempting SQL self-correction retry...")
                    try:
                        current_sql = await self.self_correct_sql(current_sql, str(exc))
                        continue
                    except Exception as corr_exc:
                        raise SafeSQLError(
                            f"SQL self-correction failed: {corr_exc}", query=current_sql
                        ) from corr_exc

                raise SafeSQLError(f"SQL execution error: {exc}", query=current_sql) from exc

    def format_as_chunk(
        self,
        columns: list[str],
        rows: list[list[Any]],
        sql_query: str,
        source_id: int = 1,
    ) -> RetrievedChunk:
        """Format tabular SQL results into a synthetic RetrievedChunk for citations."""
        if not rows:
            table_text = "No matching records found in financial_metrics table."
        else:
            headers = " | ".join(columns)
            separators = " | ".join(["---"] * len(columns))
            row_strs = [" | ".join(str(cell) for cell in row) for row in rows]
            table_text = f"| {headers} |\n| {separators} |\n" + "\n".join(
                f"| {r} |" for r in row_strs
            )

        return RetrievedChunk(
            source_id=source_id,
            chunk_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            document_title="Database Table: financial_metrics",
            page_start=1,
            page_end=1,
            section_path="financial_metrics",
            element_type="table",
            text=table_text,
            contextualized_text=table_text,
            similarity_score=1.0,
            source_type=CitationSourceType.SQL_TABLE,
            metadata={
                "source_type": "sql_table",
                "sql_query": sql_query,
                "row_count": len(rows),
                "columns": columns,
            },
        )
