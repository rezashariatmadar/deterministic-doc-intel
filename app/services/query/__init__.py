"""Deep query execution service unifying guardrails, caching, retrieval, and telemetry."""

from app.services.query.runner import (
    AnswerEvent,
    BackgroundScheduler,
    LogWriter,
    QueryResult,
    QueryRunner,
    QueryStream,
    QueryStreamEvent,
    SessionFactory,
    SourcesEvent,
    TokenEvent,
    compute_scope_hash,
)

__all__ = [
    "AnswerEvent",
    "BackgroundScheduler",
    "LogWriter",
    "QueryResult",
    "QueryRunner",
    "QueryStream",
    "QueryStreamEvent",
    "SessionFactory",
    "SourcesEvent",
    "TokenEvent",
    "compute_scope_hash",
]
