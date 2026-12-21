"""sync schema comments and add element_type index

Revision ID: 20261221_sync_schema
Revises: 20261108_financial_metrics
Create Date: 2026-12-21 12:45:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "20261221_sync_schema"
down_revision: str | Sequence[str] | None = "20261108_financial_metrics"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add element_type index on document_chunks and align column comments with ORM models."""
    op.create_index(
        op.f("ix_document_chunks_element_type"),
        "document_chunks",
        ["element_type"],
        unique=False,
    )

    # financial_metrics column comments (8 columns)
    op.alter_column(
        "financial_metrics",
        "company",
        existing_type=sa.String(length=100),
        existing_nullable=False,
        comment="Company name (e.g. Apple, NVIDIA)",
    )
    op.alter_column(
        "financial_metrics",
        "ticker",
        existing_type=sa.String(length=20),
        existing_nullable=False,
        comment="Stock ticker symbol (e.g. AAPL, NVDA)",
    )
    op.alter_column(
        "financial_metrics",
        "fiscal_year",
        existing_type=sa.Integer(),
        existing_nullable=False,
        comment="Fiscal year (e.g. 2022, 2023, 2024)",
    )
    op.alter_column(
        "financial_metrics",
        "metric_name",
        existing_type=sa.String(length=100),
        existing_nullable=False,
        comment="Metric name (e.g. revenue, net_income, gross_margin)",
    )
    op.alter_column(
        "financial_metrics",
        "metric_value",
        existing_type=sa.Float(),
        existing_nullable=False,
        comment="Numeric metric value in specified unit",
    )
    op.alter_column(
        "financial_metrics",
        "unit",
        existing_type=sa.String(length=50),
        existing_nullable=False,
        existing_server_default=sa.text("'USD_MILLIONS'"),
        comment="Unit of measurement (e.g. USD_MILLIONS, PERCENT, USD_PER_SHARE)",
    )
    op.alter_column(
        "financial_metrics",
        "period",
        existing_type=sa.String(length=20),
        existing_nullable=False,
        existing_server_default=sa.text("'FY'"),
        comment="Reporting period (e.g. FY, Q1, Q2, Q3, Q4)",
    )
    op.alter_column(
        "financial_metrics",
        "source_filing",
        existing_type=sa.String(length=255),
        existing_nullable=True,
        comment="Filing reference (e.g. Apple 10-K FY2023)",
    )

    # query_logs column comments (3 columns)
    op.alter_column(
        "query_logs",
        "request_id",
        existing_type=sa.String(length=64),
        existing_nullable=False,
        comment="Unique correlation request ID",
    )
    op.alter_column(
        "query_logs",
        "session_id",
        existing_type=sa.String(length=64),
        existing_nullable=True,
        comment="Optional user/client session ID",
    )
    op.alter_column(
        "query_logs",
        "search_mode",
        existing_type=sa.String(length=20),
        existing_nullable=False,
        comment="hybrid | dense | sparse",
    )


def downgrade() -> None:
    """Remove element_type index and revert column comments."""
    op.alter_column(
        "query_logs",
        "search_mode",
        existing_type=sa.String(length=20),
        existing_nullable=False,
        comment=None,
    )
    op.alter_column(
        "query_logs",
        "session_id",
        existing_type=sa.String(length=64),
        existing_nullable=True,
        comment=None,
    )
    op.alter_column(
        "query_logs",
        "request_id",
        existing_type=sa.String(length=64),
        existing_nullable=False,
        comment=None,
    )

    op.alter_column(
        "financial_metrics",
        "source_filing",
        existing_type=sa.String(length=255),
        existing_nullable=True,
        comment=None,
    )
    op.alter_column(
        "financial_metrics",
        "period",
        existing_type=sa.String(length=20),
        existing_nullable=False,
        existing_server_default=sa.text("'FY'"),
        comment=None,
    )
    op.alter_column(
        "financial_metrics",
        "unit",
        existing_type=sa.String(length=50),
        existing_nullable=False,
        existing_server_default=sa.text("'USD_MILLIONS'"),
        comment=None,
    )
    op.alter_column(
        "financial_metrics",
        "metric_value",
        existing_type=sa.Float(),
        existing_nullable=False,
        comment=None,
    )
    op.alter_column(
        "financial_metrics",
        "metric_name",
        existing_type=sa.String(length=100),
        existing_nullable=False,
        comment=None,
    )
    op.alter_column(
        "financial_metrics",
        "fiscal_year",
        existing_type=sa.Integer(),
        existing_nullable=False,
        comment=None,
    )
    op.alter_column(
        "financial_metrics",
        "ticker",
        existing_type=sa.String(length=20),
        existing_nullable=False,
        comment=None,
    )
    op.alter_column(
        "financial_metrics",
        "company",
        existing_type=sa.String(length=100),
        existing_nullable=False,
        comment=None,
    )

    op.drop_index(
        op.f("ix_document_chunks_element_type"),
        table_name="document_chunks",
    )
