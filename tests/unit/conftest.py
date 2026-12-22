"""Offline isolation fixtures for unit tests.

Ensures unit tests never connect to PostgreSQL, Redis, cloud API keys, or
developer-configured providers even when a local ``.env`` file exists.
"""

from collections.abc import Generator

import pytest

from tests.isolation import (
    OFFLINE_UNIT_ENV,
    UNIT_FORBIDDEN_DATABASE_URL,
    apply_offline_unit_env,
    reset_runtime_clients,
)

# Apply immediately before unit test modules are imported.
apply_offline_unit_env()


@pytest.fixture(autouse=True)
def _enforce_offline_unit_env(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    """Keep every unit test isolated even if integration tests run in the same session."""
    for key, value in OFFLINE_UNIT_ENV.items():
        monkeypatch.setenv(key, value)
    reset_runtime_clients(database_url=UNIT_FORBIDDEN_DATABASE_URL)
    try:
        yield
    finally:
        reset_runtime_clients()
