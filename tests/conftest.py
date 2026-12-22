"""Root pytest configuration shared by unit and integration test suites."""

from pathlib import Path

import pytest

from tests.isolation import snapshot_env

# Capture caller environment before either suite overrides connection/provider variables.
ORIGINAL_ENV: dict[str, str] = snapshot_env()


@pytest.fixture
def sample_pdf_path() -> Path:
    """Return path to sample 10-K PDF for parsing and chunking tests."""
    return Path("data/raw_corpus/nvidia_10k_sample.pdf")


@pytest.fixture(autouse=True)
def isolate_upload_staging_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect upload staging directories to a temporary path for every test."""
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    import app.api.v1.endpoints.documents as documents_endpoint
    import scripts.ingest_corpus as ingest_corpus_script

    monkeypatch.setattr(documents_endpoint, "UPLOAD_STAGING_DIR", upload_dir)
    monkeypatch.setattr(ingest_corpus_script, "UPLOAD_STAGING_DIR", upload_dir)
    return upload_dir
