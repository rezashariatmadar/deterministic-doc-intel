"""Regression tests proving unit and integration isolation guards fail closed."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.core.config import get_settings
from tests.isolation import (
    REDIS_OWNER_DB_INDEX,
    REDIS_OWNER_KEY,
    UNIT_FORBIDDEN_BACKEND_URL,
    UNIT_FORBIDDEN_BROKER_URL,
    UNIT_FORBIDDEN_DATABASE_URL,
    UNIT_FORBIDDEN_REDIS_URL,
    assert_upload_staging_is_temporary,
    clear_owned_redis_db,
    load_settings_targets,
    validate_disposable_integration_urls,
)


def test_load_settings_targets_uses_app_settings_loader(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment line\n"
        "\n"
        'DATABASE_URL="postgresql+asyncpg://u:p@localhost:5432/dev_db"\n'
        "REDIS_URL='redis://127.0.0.1:6390/0'\n",
        encoding="utf-8",
    )
    loaded = load_settings_targets(env_file=env_file, env_overlay={})
    assert loaded["DATABASE_URL"] == "postgresql+asyncpg://u:p@localhost:5432/dev_db"
    assert loaded["REDIS_URL"] == "redis://127.0.0.1:6390/0"


def test_validate_refuses_missing_urls() -> None:
    with pytest.raises(RuntimeError, match="TEST_DATABASE_URL"):
        validate_disposable_integration_urls(
            test_database_url=None,
            test_redis_url="redis://127.0.0.1:56379/0",
            configured_settings_sources=[],
        )
    with pytest.raises(RuntimeError, match="TEST_REDIS_URL"):
        validate_disposable_integration_urls(
            test_database_url="postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/rag_test",
            test_redis_url="",
            configured_settings_sources=[],
        )


@pytest.mark.parametrize(
    "bad_db_url",
    [
        "postgresql+asyncpg:///rag_test",
        "postgresql+asyncpg://postgres:postgres@127.0.0.1:55432",
        "postgresql+asyncpg://postgres:postgres@h1:5432,h2:5432/rag_test",
        "postgresql+asyncpg://postgres:postgres@/rag_test?host=/var/run/postgresql",
        "postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/rag_test?dbname=rag_db",
        "postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/rag_test?host=localhost",
        "postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/rag_test?port=5432",
        "postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/rag_test?service=prod",
        "postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/rag_test?options=-csearch_path=x",
        "sqlite+aiosqlite:///tmp/test.db",
    ],
)
def test_validate_refuses_ambiguous_or_overriding_postgres_urls(bad_db_url: str) -> None:
    with pytest.raises(RuntimeError):
        validate_disposable_integration_urls(
            test_database_url=bad_db_url,
            test_redis_url="redis://127.0.0.1:56379/0",
            configured_settings_sources=[],
        )


@pytest.mark.parametrize(
    "bad_redis_url",
    [
        "redis:///0",
        "redis://:6379/0",
        "redis://:secret@/0",
        "unix:///tmp/redis.sock",
        "redis://127.0.0.1:56379/0?host=127.0.0.1",
        "redis://127.0.0.1:56379/0?port=6379",
        "redis://127.0.0.1:56379/0?db=1",
        "redis://127.0.0.1:56379/0?unix_socket_path=/tmp/redis.sock",
        "redis://127.0.0.1:56379/notanint",
        f"redis://127.0.0.1:56379/{REDIS_OWNER_DB_INDEX}",
    ],
)
def test_validate_refuses_hostless_or_ambiguous_redis_urls(bad_redis_url: str) -> None:
    with pytest.raises(RuntimeError):
        validate_disposable_integration_urls(
            test_database_url="postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/rag_test",
            test_redis_url=bad_redis_url,
            configured_settings_sources=[],
        )


def test_validate_refuses_dotenv_and_loopback_alias_database(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DATABASE_URL=postgresql+asyncpg://u:p@localhost:5499/dev_db\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="configured or default database"):
        validate_disposable_integration_urls(
            test_database_url="postgresql+asyncpg://u:p@127.0.0.1:5499/dev_db",
            test_redis_url="redis://127.0.0.1:56379/0",
            env_file=env_file,
            preexisting_env={},
        )


def test_validate_refuses_preexisting_shell_database() -> None:
    shell_env = {"DATABASE_URL": "postgresql+asyncpg://u:p@db.internal:5432/prod_rag"}
    with pytest.raises(RuntimeError, match="configured or default database"):
        validate_disposable_integration_urls(
            test_database_url="postgresql+asyncpg://u:p@db.internal:5432/prod_rag",
            test_redis_url="redis://127.0.0.1:56379/0",
            env_file=None,
            preexisting_env=shell_env,
        )


@pytest.mark.parametrize(
    "configured_db_url",
    [
        "postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/other_db?database=rag_test",
        "postgresql://postgres:postgres@127.0.0.1:55432/other_db?dbname=rag_test",
        "postgresql+asyncpg://postgres:postgres@other-host:55432/rag_test?host=127.0.0.1",
        "postgresql+asyncpg://postgres:postgres@127.0.0.1:5432/rag_test?port=55432",
        "postgresql+asyncpg://postgres:postgres@other-host:5432/other_db?host=localhost&port=55432&database=rag_test",
    ],
)
@pytest.mark.parametrize("source_kind", ["dotenv", "shell"])
def test_validate_refuses_equivalent_configured_postgres_query_overrides(
    tmp_path: Path,
    configured_db_url: str,
    source_kind: str,
) -> None:
    env_file: Path | None = None
    preexisting_env: dict[str, str] = {}
    if source_kind == "dotenv":
        env_file = tmp_path / ".env"
        env_file.write_text(f"DATABASE_URL={configured_db_url}\n", encoding="utf-8")
    else:
        preexisting_env = {"DATABASE_URL": configured_db_url}

    with pytest.raises(RuntimeError, match="configured or default database"):
        validate_disposable_integration_urls(
            test_database_url="postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/rag_test",
            test_redis_url="redis://127.0.0.1:56379/0",
            env_file=env_file,
            preexisting_env=preexisting_env,
        )


@pytest.mark.parametrize(
    "ambiguous_db_url",
    [
        "postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/other_db?service=prod",
        "postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/other_db?hostaddr=127.0.0.1",
        "postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/other_db?options=-csearch_path=x",
        "postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/other_db?database=a&dbname=b",
        "postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/other_db?dbname=rag_test",
        "postgresql+asyncpg:///other_db",
        "not-a-valid-url://??",
    ],
)
@pytest.mark.parametrize("source_kind", ["dotenv", "shell"])
def test_validate_fails_closed_on_ambiguous_configured_postgres_url(
    tmp_path: Path,
    ambiguous_db_url: str,
    source_kind: str,
) -> None:
    env_file: Path | None = None
    preexisting_env: dict[str, str] = {}
    if source_kind == "dotenv":
        env_file = tmp_path / ".env"
        env_file.write_text(f"DATABASE_URL={ambiguous_db_url}\n", encoding="utf-8")
    else:
        preexisting_env = {"DATABASE_URL": ambiguous_db_url}

    with pytest.raises(RuntimeError):
        validate_disposable_integration_urls(
            test_database_url="postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/rag_test",
            test_redis_url="redis://127.0.0.1:56379/0",
            env_file=env_file,
            preexisting_env=preexisting_env,
        )


def test_validate_refuses_default_dev_database() -> None:
    with pytest.raises(RuntimeError, match="configured or default database"):
        validate_disposable_integration_urls(
            test_database_url="postgresql+asyncpg://postgres:postgres@localhost:5432/rag_db",
            test_redis_url="redis://127.0.0.1:56379/0",
            env_file=None,
            preexisting_env={},
        )


@pytest.mark.parametrize(
    "redis_url",
    [
        "redis://127.0.0.1:6390/0",
        "redis://localhost:6390/14",
    ],
)
def test_validate_refuses_shared_redis_host_port_even_different_db(redis_url: str) -> None:
    sources = [{"REDIS_URL": "redis://localhost:6390/0"}]
    with pytest.raises(RuntimeError, match="shared instance is forbidden"):
        validate_disposable_integration_urls(
            test_database_url="postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/rag_test",
            test_redis_url=redis_url,
            configured_settings_sources=sources,
        )


def test_validate_refuses_default_redis_and_invalid_celery_urls() -> None:
    with pytest.raises(RuntimeError, match="TEST_REDIS_URL"):
        validate_disposable_integration_urls(
            test_database_url="postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/rag_test",
            test_redis_url="redis://127.0.0.1:6379/14",
            env_file=None,
            preexisting_env={},
        )

    with pytest.raises(RuntimeError, match="TEST_CELERY_BROKER_URL"):
        validate_disposable_integration_urls(
            test_database_url="postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/rag_test",
            test_redis_url="redis://127.0.0.1:56379/0",
            test_broker_url="redis:///1",
            configured_settings_sources=[],
        )

    with pytest.raises(RuntimeError, match="TEST_CELERY_RESULT_BACKEND"):
        validate_disposable_integration_urls(
            test_database_url="postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/rag_test",
            test_redis_url="redis://127.0.0.1:56379/0",
            test_backend_url="redis://cache.internal:6388/9",
            configured_settings_sources=[{"CELERY_RESULT_BACKEND": "redis://cache.internal:6388/2"}],
        )


def test_validate_accepts_disposable_urls_and_derives_celery_urls() -> None:
    targets = validate_disposable_integration_urls(
        test_database_url="postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/rag_test",
        test_redis_url="redis://127.0.0.1:56379/0",
        test_redis_owner_token="owned-token-123",
        configured_settings_sources=[
            {
                "DATABASE_URL": "postgresql+asyncpg://postgres:postgres@localhost:5432/rag_db",
                "REDIS_URL": "redis://localhost:6379/0",
            }
        ],
    )
    assert targets.database_url == "postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/rag_test"
    assert targets.redis_url == "redis://127.0.0.1:56379/0"
    assert targets.celery_broker_url == "redis://127.0.0.1:56379/1"
    assert targets.celery_result_backend == "redis://127.0.0.1:56379/2"
    assert targets.redis_owner_token == "owned-token-123"


@pytest.mark.asyncio
async def test_clear_owned_redis_db_refuses_without_matching_token_before_flush() -> None:
    fake_data_client = MagicMock()
    fake_data_client.flushdb = AsyncMock()

    with pytest.raises(RuntimeError, match="TEST_REDIS_OWNER_TOKEN"):
        await clear_owned_redis_db(
            fake_data_client,
            redis_url="redis://127.0.0.1:56379/0",
            owner_token="",
        )
    fake_data_client.flushdb.assert_not_awaited()

    fake_owner_client = MagicMock()
    fake_owner_client.get = AsyncMock(return_value="different-owner")
    fake_owner_client.aclose = AsyncMock()

    with (
        patch("tests.isolation.Redis.from_url", return_value=fake_owner_client),
        pytest.raises(RuntimeError, match=REDIS_OWNER_KEY),
    ):
        await clear_owned_redis_db(
            fake_data_client,
            redis_url="redis://127.0.0.1:56379/0",
            owner_token="expected-owner",
        )
    fake_data_client.flushdb.assert_not_awaited()
    fake_owner_client.aclose.assert_awaited_once()


def test_unit_runtime_environment_is_offline_isolated() -> None:
    settings = get_settings()
    assert settings.APP_ENV == "test"
    assert settings.DATABASE_URL == UNIT_FORBIDDEN_DATABASE_URL
    assert settings.REDIS_URL == UNIT_FORBIDDEN_REDIS_URL
    assert settings.CELERY_BROKER_URL == UNIT_FORBIDDEN_BROKER_URL
    assert settings.CELERY_RESULT_BACKEND == UNIT_FORBIDDEN_BACKEND_URL
    assert settings.OPENAI_API_KEY == ""
    assert settings.GEMINI_API_KEY == ""
    assert settings.EMBEDDING_PROVIDER == "local"
    assert settings.LLM_PROVIDER == "local"


def test_upload_staging_dirs_redirected_to_temp_path(tmp_path: Path) -> None:
    assert_upload_staging_is_temporary(tmp_path)
