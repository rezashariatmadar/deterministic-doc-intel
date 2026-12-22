"""Shared test isolation guards for unit and integration suites.

Prevents tests from connecting to developer-configured databases, Redis
instances, model providers, or the live upload staging directory.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qsl, urlsplit, urlunsplit

from redis.asyncio import Redis
from redis.connection import parse_url as parse_redis_url
from sqlalchemy.engine.url import make_url
from sqlalchemy.exc import ArgumentError

if TYPE_CHECKING:
    from collections.abc import Mapping

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = REPO_ROOT / ".env"

UNIT_FORBIDDEN_DATABASE_URL = (
    "postgresql+asyncpg://test_disabled:test_disabled@127.0.0.1:1/rag_unit_forbidden"
)
UNIT_FORBIDDEN_REDIS_URL = "redis://127.0.0.1:1/0"
UNIT_FORBIDDEN_BROKER_URL = "redis://127.0.0.1:1/1"
UNIT_FORBIDDEN_BACKEND_URL = "redis://127.0.0.1:1/2"

OFFLINE_UNIT_ENV: dict[str, str] = {
    "APP_ENV": "test",
    "DATABASE_URL": UNIT_FORBIDDEN_DATABASE_URL,
    "REDIS_URL": UNIT_FORBIDDEN_REDIS_URL,
    "CELERY_BROKER_URL": UNIT_FORBIDDEN_BROKER_URL,
    "CELERY_RESULT_BACKEND": UNIT_FORBIDDEN_BACKEND_URL,
    "OPENAI_API_KEY": "",
    "GEMINI_API_KEY": "",
    "EMBEDDING_PROVIDER": "local",
    "LLM_PROVIDER": "local",
}

REDIS_OWNER_KEY = "rag:test:disposable_owner"
REDIS_OWNER_DB_INDEX = 15

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})
_WATCHED_ENV_KEYS = tuple(OFFLINE_UNIT_ENV.keys())
_FORBIDDEN_PG_QUERY_KEYS = frozenset(
    {
        "host",
        "hostaddr",
        "port",
        "dbname",
        "database",
        "service",
        "servicefile",
        "target_session_attrs",
        "options",
        "passfile",
    }
)
_AMBIGUOUS_CONFIGURED_PG_QUERY_KEYS = frozenset(
    {
        "hostaddr",
        "service",
        "servicefile",
        "target_session_attrs",
        "options",
        "passfile",
    }
)
_FORBIDDEN_REDIS_QUERY_KEYS = frozenset(
    {
        "host",
        "port",
        "db",
        "unix_socket_path",
        "path",
    }
)


@dataclass(frozen=True)
class IntegrationTargets:
    """Validated disposable service endpoints and ownership token for integration tests."""

    database_url: str
    redis_url: str
    celery_broker_url: str
    celery_result_backend: str
    redis_owner_token: str

    def as_env(self) -> dict[str, str]:
        return {
            "APP_ENV": "test",
            "DATABASE_URL": self.database_url,
            "REDIS_URL": self.redis_url,
            "CELERY_BROKER_URL": self.celery_broker_url,
            "CELERY_RESULT_BACKEND": self.celery_result_backend,
            "OPENAI_API_KEY": "",
            "GEMINI_API_KEY": "",
            "EMBEDDING_PROVIDER": "local",
            "LLM_PROVIDER": "local",
        }


def normalize_host(host: str | None) -> str:
    """Normalize hostnames so loopback aliases compare equal."""
    if not host:
        return ""
    lowered = host.lower().strip("[]")
    if lowered in _LOOPBACK_HOSTS:
        return "loopback"
    return lowered


def _parse_effective_postgres_target(url: str, *, strict: bool, label: str) -> tuple[str, int, str]:
    """Resolve effective PostgreSQL target via SQLAlchemy ``create_connect_args``.

    Always fails closed on unparseable or ambiguous destinations. When
    ``strict=True`` (test URLs), all target-overriding query parameters are
    rejected outright. When ``strict=False`` (configured developer URLs),
    ``host``/``port``/``database``/``dbname`` overrides are resolved through
    SQLAlchemy's dialect connection arguments while unresolvable overrides
    (such as ``service`` or ``hostaddr``) fail closed.
    """
    try:
        parsed = make_url(url)
    except (ArgumentError, ValueError) as exc:
        raise RuntimeError(f"{label} is not a valid SQLAlchemy URL: {exc}") from exc

    if parsed.drivername not in ("postgresql", "postgresql+asyncpg"):
        raise RuntimeError(
            f"{label} must use postgresql/postgresql+asyncpg driver, got {parsed.drivername!r}."
        )

    query_keys = {k.lower() for k in parsed.query}
    if strict:
        conflicting = sorted(query_keys & _FORBIDDEN_PG_QUERY_KEYS)
        if conflicting:
            raise RuntimeError(
                f"{label} contains forbidden target-overriding query parameters: {conflicting}."
            )
    else:
        ambiguous = sorted(query_keys & _AMBIGUOUS_CONFIGURED_PG_QUERY_KEYS)
        if ambiguous:
            raise RuntimeError(
                f"{label} contains ambiguous target-overriding query parameters: {ambiguous}."
            )

    try:
        dialect = parsed.get_dialect()()
        cargs, cparams = dialect.create_connect_args(parsed)
    except Exception as exc:
        raise RuntimeError(f"{label} could not resolve SQLAlchemy connect args: {exc}") from exc

    if cargs:
        raise RuntimeError(
            f"{label} resolved unexpected positional connect args, which is ambiguous."
        )

    raw_database = cparams.get("database")
    raw_dbname = cparams.get("dbname")
    if isinstance(raw_database, (list, tuple)) or isinstance(raw_dbname, (list, tuple)):
        raise RuntimeError(f"{label} specifies multiple database values, which is ambiguous.")
    if raw_database and raw_dbname and str(raw_database) != str(raw_dbname):
        raise RuntimeError(
            f"{label} specifies conflicting database ({raw_database!r}) and "
            f"dbname ({raw_dbname!r}) parameters."
        )

    raw_host = cparams.get("host")
    if not isinstance(raw_host, str) or not raw_host.strip():
        raise RuntimeError(f"{label} must specify an explicit hostname.")
    if raw_host.startswith("/") or "," in raw_host:
        raise RuntimeError(
            f"{label} must use a single TCP host (unix sockets and multi-host URLs forbidden)."
        )

    effective_db = raw_dbname if raw_dbname is not None else raw_database
    if not isinstance(effective_db, str) or not effective_db.strip():
        raise RuntimeError(f"{label} must specify an explicit database name.")

    raw_port = cparams.get("port")
    if isinstance(raw_port, (list, tuple)):
        raise RuntimeError(f"{label} specifies multiple port values, which is ambiguous.")
    try:
        effective_port = int(raw_port) if raw_port is not None and str(raw_port).strip() else 5432
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{label} specifies an invalid port: {raw_port!r}.") from exc

    return (normalize_host(raw_host), effective_port, effective_db.lstrip("/"))


def _parse_effective_redis_target(
    url: str,
    *,
    strict: bool,
    label: str,
) -> tuple[str, int, int]:
    """Parse Redis URL via ``redis.connection.parse_url`` and reject hostless/ambiguous URLs."""
    parts = urlsplit(url)
    if strict:
        if parts.scheme not in ("redis", "rediss"):
            raise RuntimeError(f"{label} must use a redis/rediss scheme, got {parts.scheme!r}.")
        if not parts.hostname or not parts.hostname.strip():
            raise RuntimeError(f"{label} must specify an explicit hostname (hostless URL refused).")
        if parts.path and parts.path != "/":
            db_part = parts.path.lstrip("/")
            if not db_part.isdigit():
                raise RuntimeError(
                    f"{label} must specify a numeric Redis DB index, got {parts.path!r}."
                )
        query_keys = {k.lower() for k, _ in parse_qsl(parts.query, keep_blank_values=True)}
        conflicting = sorted(query_keys & _FORBIDDEN_REDIS_QUERY_KEYS)
        if conflicting:
            raise RuntimeError(
                f"{label} contains forbidden target-overriding query parameters: {conflicting}."
            )

    try:
        effective = parse_redis_url(url)  # type: ignore[no-untyped-call]
    except Exception as exc:
        raise RuntimeError(f"{label} could not be parsed by redis-py: {exc}") from exc

    if strict and effective.get("path"):
        raise RuntimeError(f"{label} resolved to a unix socket path, which is forbidden.")

    effective_host = normalize_host(effective.get("host"))
    effective_port = int(effective.get("port") or 6379)
    effective_db = int(effective.get("db") or 0)

    if strict:
        raw_host = normalize_host(parts.hostname)
        raw_port = int(parts.port or 6379)
        if (effective_host, effective_port) != (raw_host, raw_port):
            raise RuntimeError(
                f"{label} effective Redis target {effective_host}:{effective_port} does not "
                f"match URL host:port {raw_host}:{raw_port}."
            )

    return (effective_host, effective_port, effective_db)


def redis_url_with_db(base_url: str, db_index: int) -> str:
    """Return a copy of a Redis URL pointing at the given DB index."""
    parts = urlsplit(base_url)
    return urlunsplit((parts.scheme, parts.netloc, f"/{db_index}", parts.query, parts.fragment))


def snapshot_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Capture pre-test values of connection and provider env vars."""
    source = env if env is not None else os.environ
    return {key: source[key] for key in _WATCHED_ENV_KEYS if key in source}


def load_settings_targets(
    *,
    env_file: Path | None = DEFAULT_ENV_FILE,
    env_overlay: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Parse connection targets using the application's own ``Settings`` loader."""
    from app.core.config import Settings

    saved = {k: os.environ[k] for k in _WATCHED_ENV_KEYS if k in os.environ}
    try:
        for k in _WATCHED_ENV_KEYS:
            os.environ.pop(k, None)
        if env_overlay:
            os.environ.update(env_overlay)
        kwargs: dict[str, Any] = {}
        if env_file is None or not env_file.is_file():
            kwargs["_env_file"] = None
        else:
            kwargs["_env_file"] = str(env_file)
        loaded = Settings(**kwargs)
    finally:
        for k in _WATCHED_ENV_KEYS:
            os.environ.pop(k, None)
        os.environ.update(saved)

    return {
        "DATABASE_URL": loaded.DATABASE_URL,
        "REDIS_URL": loaded.REDIS_URL,
        "CELERY_BROKER_URL": loaded.CELERY_BROKER_URL,
        "CELERY_RESULT_BACKEND": loaded.CELERY_RESULT_BACKEND,
    }


def _collect_forbidden_targets(
    configured_sources: list[Mapping[str, str]],
) -> tuple[set[tuple[str, int, str]], set[tuple[str, int]]]:
    forbidden_dbs: set[tuple[str, int, str]] = set()
    forbidden_redis: set[tuple[str, int]] = set()

    for source in configured_sources:
        db_url = source.get("DATABASE_URL", "").strip()
        if db_url and db_url != UNIT_FORBIDDEN_DATABASE_URL:
            forbidden_dbs.add(
                _parse_effective_postgres_target(db_url, strict=False, label="DATABASE_URL")
            )

        for redis_key in ("REDIS_URL", "CELERY_BROKER_URL", "CELERY_RESULT_BACKEND"):
            r_url = source.get(redis_key, "").strip()
            if r_url and r_url not in (
                UNIT_FORBIDDEN_REDIS_URL,
                UNIT_FORBIDDEN_BROKER_URL,
                UNIT_FORBIDDEN_BACKEND_URL,
            ):
                host, port, _ = _parse_effective_redis_target(
                    r_url, strict=False, label=redis_key
                )
                forbidden_redis.add((host, port))

    return forbidden_dbs, forbidden_redis


def validate_disposable_integration_urls(
    *,
    test_database_url: str | None,
    test_redis_url: str | None,
    test_broker_url: str | None = None,
    test_backend_url: str | None = None,
    test_redis_owner_token: str | None = None,
    env_file: Path | None = DEFAULT_ENV_FILE,
    preexisting_env: Mapping[str, str] | None = None,
    configured_settings_sources: list[Mapping[str, str]] | None = None,
) -> IntegrationTargets:
    """Validate explicit disposable URLs and refuse developer databases/Redis."""
    db_url = (test_database_url or "").strip()
    redis_url = (test_redis_url or "").strip()
    owner_token = (test_redis_owner_token or "").strip()

    if not db_url:
        raise RuntimeError(
            "Integration tests require TEST_DATABASE_URL pointing to a disposable "
            "PostgreSQL (pgvector) database. Example:\n"
            "  TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@127.0.0.1:55432/rag_test"
        )
    if not redis_url:
        raise RuntimeError(
            "Integration tests require TEST_REDIS_URL pointing to a disposable Redis instance. "
            "Example:\n"
            "  TEST_REDIS_URL=redis://127.0.0.1:56379/0"
        )

    db_target = _parse_effective_postgres_target(
        db_url, strict=True, label="TEST_DATABASE_URL"
    )
    redis_host, redis_port, redis_db = _parse_effective_redis_target(
        redis_url, strict=True, label="TEST_REDIS_URL"
    )
    if redis_db == REDIS_OWNER_DB_INDEX:
        raise RuntimeError(
            f"TEST_REDIS_URL must not use DB index {REDIS_OWNER_DB_INDEX}, which is reserved "
            "for the disposable instance ownership marker."
        )

    broker_url = (test_broker_url or "").strip() or redis_url_with_db(redis_url, 1)
    backend_url = (test_backend_url or "").strip() or redis_url_with_db(redis_url, 2)
    broker_host, broker_port, broker_db = _parse_effective_redis_target(
        broker_url, strict=True, label="TEST_CELERY_BROKER_URL"
    )
    backend_host, backend_port, backend_db = _parse_effective_redis_target(
        backend_url, strict=True, label="TEST_CELERY_RESULT_BACKEND"
    )
    for label, idx in (
        ("TEST_CELERY_BROKER_URL", broker_db),
        ("TEST_CELERY_RESULT_BACKEND", backend_db),
    ):
        if idx == REDIS_OWNER_DB_INDEX:
            raise RuntimeError(
                f"{label} must not use DB index {REDIS_OWNER_DB_INDEX}, which is reserved "
                "for the disposable instance ownership marker."
            )

    if configured_settings_sources is not None:
        sources = configured_settings_sources
    else:
        shell_vars = preexisting_env if preexisting_env is not None else {}
        sources = [
            load_settings_targets(env_file=None, env_overlay={}),
            load_settings_targets(env_file=env_file, env_overlay={}),
            load_settings_targets(env_file=env_file, env_overlay=shell_vars),
            shell_vars,
        ]

    forbidden_dbs, forbidden_redis = _collect_forbidden_targets(sources)

    if db_target in forbidden_dbs:
        raise RuntimeError(
            f"Refusing to run integration tests against configured or default database "
            f"{db_target[0]}:{db_target[1]}/{db_target[2]}. Point TEST_DATABASE_URL at a "
            "disposable test database instead."
        )

    for label, endpoint in (
        ("TEST_REDIS_URL", (redis_host, redis_port)),
        ("TEST_CELERY_BROKER_URL", (broker_host, broker_port)),
        ("TEST_CELERY_RESULT_BACKEND", (backend_host, backend_port)),
    ):
        if endpoint in forbidden_redis:
            raise RuntimeError(
                f"Refusing to run integration tests because {label} targets configured or "
                f"default Redis host:port {endpoint[0]}:{endpoint[1]} (any DB index on a shared "
                "instance is forbidden). Point it at a disposable Redis instance instead."
            )

    return IntegrationTargets(
        database_url=db_url,
        redis_url=redis_url,
        celery_broker_url=broker_url,
        celery_result_backend=backend_url,
        redis_owner_token=owner_token,
    )


async def verify_redis_ownership(redis_url: str, owner_token: str) -> None:
    """Confirm the target Redis instance carries the matching disposable ownership marker."""
    if not owner_token:
        raise RuntimeError(
            "Refusing to clear Redis DB without TEST_REDIS_OWNER_TOKEN matching "
            f"{REDIS_OWNER_KEY!r} in DB {REDIS_OWNER_DB_INDEX} of the disposable Redis instance."
        )
    owner_url = redis_url_with_db(redis_url, REDIS_OWNER_DB_INDEX)
    owner_client = Redis.from_url(owner_url, decode_responses=True)
    try:
        stored = await owner_client.get(REDIS_OWNER_KEY)
    finally:
        await owner_client.aclose()

    if stored != owner_token:
        raise RuntimeError(
            "Refusing to clear Redis DB: ownership marker "
            f"{REDIS_OWNER_KEY!r} in DB {REDIS_OWNER_DB_INDEX} is missing or does not match "
            "TEST_REDIS_OWNER_TOKEN."
        )


async def clear_owned_redis_db(
    data_client: Redis,
    *,
    redis_url: str,
    owner_token: str,
) -> None:
    """Flush a disposable Redis test DB only after confirming instance ownership."""
    await verify_redis_ownership(redis_url, owner_token)
    await data_client.flushdb()


def _loaded_module(name: str) -> Any | None:
    return sys.modules.get(name)


def _apply_env_mapping(values: Mapping[str, str]) -> None:
    os.environ.update(values)


def reset_runtime_clients(database_url: str | None = None) -> None:
    """Clear cached settings/singletons and rebind already-imported DB/Redis/Celery modules."""
    from app.core.config import get_settings

    get_settings.cache_clear()
    new_settings = get_settings()

    deps_mod = _loaded_module("app.api.dependencies")
    if deps_mod is not None:
        deps_mod._redis_client = None
        deps_mod._redis_loop = None
        if hasattr(deps_mod, "get_reranker"):
            deps_mod.get_reranker.cache_clear()

    health_mod = _loaded_module("app.api.v1.endpoints.health")
    if health_mod is not None:
        health_mod.settings = new_settings

    session_mod = _loaded_module("app.db.session")
    if session_mod is not None:
        from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
        from sqlalchemy.pool import NullPool

        session_mod.settings = new_settings
        target_db_url = database_url or new_settings.DATABASE_URL
        if session_mod.engine.url.render_as_string(hide_password=False) != target_db_url:
            new_engine = create_async_engine(
                target_db_url,
                poolclass=NullPool,
                echo=new_settings.DEBUG,
            )
            new_maker = async_sessionmaker(
                new_engine,
                class_=AsyncSession,
                expire_on_commit=False,
                autocommit=False,
                autoflush=False,
            )
            session_mod.engine = new_engine
            session_mod.async_session_maker = new_maker
            if deps_mod is not None:
                deps_mod.async_session_maker = new_maker

    celery_mod = _loaded_module("app.workers.celery_app")
    if celery_mod is not None:
        celery_mod.settings = new_settings
        celery_mod.celery_app.conf.update(
            broker_url=new_settings.CELERY_BROKER_URL,
            result_backend=new_settings.CELERY_RESULT_BACKEND,
        )


def apply_offline_unit_env() -> None:
    """Point process environment at unreachable services and clear API keys for unit tests."""
    _apply_env_mapping(OFFLINE_UNIT_ENV)
    reset_runtime_clients(database_url=UNIT_FORBIDDEN_DATABASE_URL)


def apply_integration_env(targets: IntegrationTargets) -> None:
    """Point process environment and loaded modules at validated disposable services."""
    _apply_env_mapping(targets.as_env())
    reset_runtime_clients(database_url=targets.database_url)


def assert_upload_staging_is_temporary(tmp_path: Path) -> None:
    """Assert both API and corpus script upload staging dirs resolve inside ``tmp_path``."""
    import app.api.v1.endpoints.documents as documents_endpoint
    import scripts.ingest_corpus as ingest_corpus_script

    live_uploads = Path("data/uploads").resolve()
    for staging_dir in (
        documents_endpoint.UPLOAD_STAGING_DIR,
        ingest_corpus_script.UPLOAD_STAGING_DIR,
    ):
        resolved = staging_dir.resolve()
        assert resolved != live_uploads
        assert tmp_path.resolve() in resolved.parents
