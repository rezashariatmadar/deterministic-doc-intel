import json
import logging

import pytest

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AppException,
    ConfigurationError,
    DocumentNotFoundError,
    DocumentParsingError,
    DuplicateDocumentError,
    EmptyRetrievalContextError,
    ProviderError,
)
from app.core.logging import (
    JSONFormatter,
    get_correlation_id,
    set_correlation_id,
    setup_logging,
)


def test_settings_load_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("LLM_PROVIDER", "local")
    monkeypatch.setenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    settings = Settings(
        DATABASE_URL="postgresql+asyncpg://postgres:postgres@localhost:5432/rag_db",
        REDIS_URL="redis://localhost:6379/0",
    )
    assert settings.EMBEDDING_PROVIDER == "local"
    assert settings.EMBEDDING_MODEL == "BAAI/bge-m3"
    assert settings.EMBEDDING_DIMENSION == 1024
    assert settings.LLM_PROVIDER == "local"
    assert settings.LOCAL_LLM_BASE_URL == "http://localhost:11434/v1"


def test_settings_custom_overrides():
    settings = Settings(
        DATABASE_URL="postgresql+asyncpg://user:pass@remote:5432/custom_db",
        REDIS_URL="redis://remote:6379/1",
        EMBEDDING_PROVIDER="openai",
        EMBEDDING_MODEL="text-embedding-3-small",
        EMBEDDING_DIMENSION=1536,
        LLM_PROVIDER="openai",
        OPENAI_API_KEY="sk-test-key",
        SIMILARITY_THRESHOLD=0.5,
    )
    assert settings.DATABASE_URL == "postgresql+asyncpg://user:pass@remote:5432/custom_db"
    assert settings.REDIS_URL == "redis://remote:6379/1"
    assert settings.EMBEDDING_PROVIDER == "openai"
    assert settings.EMBEDDING_MODEL == "text-embedding-3-small"
    assert settings.EMBEDDING_DIMENSION == 1536
    assert settings.LLM_PROVIDER == "openai"
    assert settings.OPENAI_API_KEY == "sk-test-key"
    assert settings.SIMILARITY_THRESHOLD == 0.5


def test_get_settings_cached():
    get_settings.cache_clear()
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2


def test_domain_exceptions_hierarchy():
    base_err = AppException("Generic error", status_code=500, error_code="GENERIC_ERROR")
    assert base_err.status_code == 500
    assert base_err.to_dict()["error"] == "GENERIC_ERROR"

    parse_err = DocumentParsingError("Corrupt PDF", filename="report.pdf", page_number=3)
    assert parse_err.status_code == 422
    assert parse_err.error_code == "DOCUMENT_PARSING_ERROR"
    assert parse_err.filename == "report.pdf"
    assert parse_err.page_number == 3
    assert parse_err.to_dict()["details"]["filename"] == "report.pdf"

    dup_err = DuplicateDocumentError(
        "Already indexed", file_hash="abc123hash", existing_document_id="doc-456"
    )
    assert dup_err.status_code == 409
    assert dup_err.error_code == "DUPLICATE_DOCUMENT"
    assert dup_err.file_hash == "abc123hash"
    assert dup_err.existing_document_id == "doc-456"

    prov_err = ProviderError("Ollama timeout", provider="local", status_code=504)
    assert prov_err.status_code == 504
    assert prov_err.error_code == "PROVIDER_ERROR"
    assert prov_err.provider == "local"

    empty_err = EmptyRetrievalContextError(
        "No matching context", query="what is net income?", similarity_threshold=0.35
    )
    assert empty_err.status_code == 404
    assert empty_err.error_code == "EMPTY_RETRIEVAL_CONTEXT"
    assert empty_err.query == "what is net income?"

    doc_not_found = DocumentNotFoundError("Document not found")
    assert doc_not_found.status_code == 404

    cfg_err = ConfigurationError("Missing key")
    assert cfg_err.status_code == 500


def test_logging_json_formatter_and_correlation_id():
    formatter = JSONFormatter()
    logger = logging.getLogger("test_logger")

    # Set correlation ID in context
    test_req_id = "req-test-uuid-1234"
    set_correlation_id(test_req_id)
    assert get_correlation_id() == test_req_id

    record = logger.makeRecord(
        name="test_logger",
        level=logging.INFO,
        fn="test_config.py",
        lno=42,
        msg="Testing structured log with %s",
        args=("context",),
        exc_info=None,
        extra={"custom_field": "custom_val"},
    )

    formatted = formatter.format(record)
    parsed = json.loads(formatted)

    assert parsed["level"] == "INFO"
    assert parsed["logger"] == "test_logger"
    assert parsed["message"] == "Testing structured log with context"
    assert parsed["correlation_id"] == test_req_id
    assert parsed["extra"]["custom_field"] == "custom_val"
    assert "timestamp" in parsed

    # Clean up correlation ID
    set_correlation_id(None)
    assert get_correlation_id() is None


def test_setup_logging():
    setup_logging(log_level="DEBUG", json_format=True)
    root = logging.getLogger()
    assert root.level == logging.DEBUG
    assert len(root.handlers) > 0
    assert isinstance(root.handlers[0].formatter, JSONFormatter)


def test_cors_configuration_validity():
    from starlette.middleware.cors import CORSMiddleware

    from app.main import app

    for middleware in app.user_middleware:
        if getattr(middleware, "cls", None) == CORSMiddleware:
            kwargs = getattr(middleware, "kwargs", {})
            origins = kwargs.get("allow_origins", [])
            assert isinstance(origins, list)
            assert not ("*" in origins and kwargs.get("allow_credentials") is True)


def test_phase2_settings_and_query_schemas(monkeypatch: pytest.MonkeyPatch):
    import uuid
    from datetime import datetime

    from app.schemas.document import ParentChunkCreate, ParentChunkRead
    from app.schemas.query import QueryRequest, RetrievedChunk

    monkeypatch.delenv("ENABLE_RERANKER", raising=False)
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        DATABASE_URL="postgresql+asyncpg://postgres:postgres@localhost:5432/rag_db",
        REDIS_URL="redis://localhost:6379/0",
    )
    assert settings.PARENT_CHUNK_SIZE == 1200
    assert settings.CHILD_CHUNK_SIZE == 200
    assert settings.CHILD_CHUNK_OVERLAP == 30
    assert settings.HYBRID_SEARCH_CANDIDATES == 30
    assert settings.RRF_K == 60
    assert settings.WEIGHT_DENSE == 0.65
    assert settings.WEIGHT_SPARSE == 0.35
    assert settings.ENABLE_RERANKER is True
    assert settings.RERANKER_MODEL == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert settings.RERANKER_TIMEOUT_MS == 500

    # QueryRequest phase 2 controls
    req = QueryRequest(
        query="What was revenue?",
        search_mode="hybrid",
        weight_dense=0.7,
        weight_sparse=0.3,
        enable_reranker=True,
        enable_query_rewrite=True,
        enable_hyde=True,
    )
    assert req.search_mode == "hybrid"
    assert req.weight_dense == 0.7
    assert req.enable_query_rewrite is True

    # RetrievedChunk with phase 2 rank/score metadata
    p_id = uuid.uuid4()
    c = RetrievedChunk(
        source_id=1,
        chunk_id=uuid.uuid4(),
        parent_chunk_id=p_id,
        document_id=uuid.uuid4(),
        document_title="Report",
        page_start=1,
        page_end=1,
        section_path="Intro",
        element_type="prose",
        text="Sample text",
        contextualized_text="[Doc] Sample text",
        similarity_score=0.92,
        dense_rank=1,
        sparse_rank=3,
        rrf_score=0.032,
        rerank_score=0.89,
    )
    assert c.parent_chunk_id == p_id
    assert c.dense_rank == 1
    assert c.rrf_score == 0.032
    assert c.rerank_score == 0.89

    # ParentChunkCreate and ParentChunkRead
    p_create = ParentChunkCreate(
        document_id=uuid.uuid4(),
        parent_index=0,
        raw_text="Parent text",
        contextualized_text="[Doc] Parent text",
        token_count=100,
        page_start=1,
        page_end=2,
        section_path="Overview",
    )
    assert p_create.parent_index == 0
    p_read = ParentChunkRead(
        id=p_id,
        document_id=p_create.document_id,
        parent_index=0,
        raw_text="Parent text",
        contextualized_text="[Doc] Parent text",
        token_count=100,
        page_start=1,
        page_end=2,
        section_path="Overview",
        created_at=datetime.now(),
    )
    assert p_read.id == p_id

    # Verify AliasChoices maps chunk_metadata attribute from ORM models
    from unittest.mock import MagicMock

    mock_orm = MagicMock()
    mock_orm.id = p_id
    mock_orm.document_id = p_create.document_id
    mock_orm.chunk_index = 0
    mock_orm.parent_chunk_id = p_id
    mock_orm.raw_text = "Child text"
    mock_orm.contextualized_text = "[Doc] Child text"
    mock_orm.token_count = 50
    mock_orm.page_start = 1
    mock_orm.page_end = 1
    mock_orm.section_path = "Overview"
    mock_orm.element_type = "prose"
    mock_orm.embedding_model = "test-model"
    mock_orm.chunk_metadata = {"bbox": {"x0": 1.0, "y0": 2.0}, "block_index": 4}
    mock_orm.created_at = datetime.now()

    from app.schemas.document import ChunkRead

    validated_chunk = ChunkRead.model_validate(mock_orm)
    assert validated_chunk.metadata == {"bbox": {"x0": 1.0, "y0": 2.0}, "block_index": 4}


def test_superseded_settings_removed() -> None:
    removed_settings = {
        "EMBEDDING_DEVICE",
        "CHUNK_SIZE",
        "CHUNK_OVERLAP",
        "RETRIEVAL_TOP_K",
        "RERANKER_TOP_K",
        "PROMPT_INJECTION_THRESHOLD",
    }
    remaining = set(Settings.model_fields)
    assert remaining.isdisjoint(removed_settings)


def test_dead_symbols_removed() -> None:
    import importlib

    import app.core.exceptions as exc_module
    import app.db.session as session_module

    assert not hasattr(exc_module, "AgentOrchestrationError")
    assert not hasattr(exc_module, "ExternalSearchError")
    assert not hasattr(session_module, "get_db_session")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("app.api.v1.dependencies")


def test_query_request_defaults_wired_to_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.schemas.query import QueryRequest

    get_settings.cache_clear()
    try:
        settings = get_settings()
        assert settings.MAX_CRAG_RETRIES == 2
        assert settings.ENABLE_EXTERNAL_FALLBACK is False

        req_default = QueryRequest(query="What is revenue?")
        assert req_default.max_crag_retries == settings.MAX_CRAG_RETRIES
        assert req_default.allow_external_fallback is settings.ENABLE_EXTERNAL_FALLBACK

        monkeypatch.setenv("MAX_CRAG_RETRIES", "4")
        monkeypatch.setenv("ENABLE_EXTERNAL_FALLBACK", "true")
        get_settings.cache_clear()

        req_from_env = QueryRequest(query="What is revenue?")
        assert req_from_env.max_crag_retries == 4
        assert req_from_env.allow_external_fallback is True

        req_explicit = QueryRequest(
            query="What is revenue?",
            max_crag_retries=1,
            allow_external_fallback=False,
        )
        assert req_explicit.max_crag_retries == 1
        assert req_explicit.allow_external_fallback is False
    finally:
        get_settings.cache_clear()


def test_trusted_proxies_setting_defaults_and_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    default_settings = Settings()
    assert default_settings.TRUSTED_PROXIES == []

    monkeypatch.setenv("TRUSTED_PROXIES", "")
    assert Settings().TRUSTED_PROXIES == []

    monkeypatch.setenv("TRUSTED_PROXIES", "127.0.0.1, 10.0.0.0/8")
    assert Settings().TRUSTED_PROXIES == ["127.0.0.1", "10.0.0.0/8"]

    monkeypatch.setenv("TRUSTED_PROXIES", '["172.16.0.1", "192.168.0.0/16"]')
    assert Settings().TRUSTED_PROXIES == ["172.16.0.1", "192.168.0.0/16"]
