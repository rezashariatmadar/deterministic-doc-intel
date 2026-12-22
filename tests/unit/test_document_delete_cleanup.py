"""Unit tests for staging file cleanup on DELETE /api/v1/documents/{document_id}."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

import app.api.v1.endpoints.documents as documents_endpoint


@pytest.mark.asyncio
async def test_delete_document_removes_matching_staging_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deleting a document should remove {doc_id}.* files without touching other files."""
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(exist_ok=True)
    monkeypatch.setattr(documents_endpoint, "UPLOAD_STAGING_DIR", upload_dir)

    doc_id = uuid4()
    other_id = uuid4()
    target_pdf = upload_dir / f"{doc_id}.pdf"
    target_tmp = upload_dir / f"{doc_id}.tmp"
    unrelated = upload_dir / f"{other_id}.pdf"
    target_pdf.write_bytes(b"%PDF-1.4 target")
    target_tmp.write_bytes(b"temp")
    unrelated.write_bytes(b"%PDF-1.4 unrelated")

    mock_repo = MagicMock()
    mock_repo.delete = AsyncMock(return_value=True)
    mock_cache = MagicMock()
    mock_cache.invalidate_document = AsyncMock()

    with patch.object(documents_endpoint, "DocumentRepository", return_value=mock_repo):
        await documents_endpoint.delete_document(
            document_id=doc_id,
            db=AsyncMock(),
            semantic_cache=mock_cache,
        )

    assert not target_pdf.exists()
    assert not target_tmp.exists()
    assert unrelated.exists()
    mock_cache.invalidate_document.assert_awaited_once_with(doc_id)


@pytest.mark.asyncio
async def test_delete_document_succeeds_when_staging_files_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deleting a document must not fail if UPLOAD_STAGING_DIR or files do not exist."""
    missing_dir = tmp_path / "does_not_exist"
    monkeypatch.setattr(documents_endpoint, "UPLOAD_STAGING_DIR", missing_dir)

    doc_id = uuid4()
    mock_repo = MagicMock()
    mock_repo.delete = AsyncMock(return_value=True)

    with patch.object(documents_endpoint, "DocumentRepository", return_value=mock_repo):
        await documents_endpoint.delete_document(
            document_id=doc_id,
            db=AsyncMock(),
            semantic_cache=None,
        )

    mock_repo.delete.assert_awaited_once_with(doc_id)
