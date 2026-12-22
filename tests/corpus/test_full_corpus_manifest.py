"""Full 23-document corpus validation tests.

Run explicitly when the full local/provisioned corpus is present in
``data/raw_corpus/``: ``pytest tests/corpus -v``.
"""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.ingest_corpus import discover_documents, ingest_corpus, load_manifest, main


def test_full_corpus_manifest_files_and_hashes() -> None:
    manifest_path = Path("data/raw_corpus/manifest.json")
    assert manifest_path.exists(), "Manifest file must exist"

    with open(manifest_path, encoding="utf-8") as f:
        data = json.load(f)

    assert "documents" in data
    assert len(data["documents"]) >= 1

    for doc in data["documents"]:
        doc_file = Path("data/raw_corpus") / doc["filename"]
        assert doc_file.exists(), f"Corpus file {doc['filename']} must exist"
        assert len(doc["sha256"]) == 64, "SHA-256 hash must be 64 hexadecimal characters"
        assert "title" in doc
        assert "total_pages" in doc
        assert "challenging_elements" in doc
        assert len(doc["challenging_elements"]) >= 1


def test_full_corpus_discover_documents_success() -> None:
    manifest_data = load_manifest("data/raw_corpus/manifest.json")
    valid_docs, failed_docs = discover_documents(manifest_data, "data/raw_corpus")

    assert len(failed_docs) == 0, f"Failed docs: {failed_docs}"
    assert len(valid_docs) == len(manifest_data["documents"])
    for d in valid_docs:
        assert Path(d["file_path"]).exists()
        assert len(d["computed_sha256"]) == 64


@pytest.mark.asyncio
async def test_full_corpus_ingest_dry_run() -> None:
    summary = await ingest_corpus(
        manifest_path="data/raw_corpus/manifest.json",
        dry_run=True,
    )
    assert summary["dry_run"] is True
    assert summary["total_discovered"] >= 3
    assert summary["verified"] == summary["total_discovered"]
    assert summary["ingested"] == 0
    assert summary["skipped"] == 0
    assert summary["failed"] == 0


def test_full_corpus_cli_main_dry_run() -> None:
    with patch("sys.argv", ["ingest_corpus.py", "--dry-run"]):
        code = main()
        assert code == 0
