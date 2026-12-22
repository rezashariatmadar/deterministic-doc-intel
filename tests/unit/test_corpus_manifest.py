"""Offline unit tests for corpus curation manifest schema and tracked fixture."""

import hashlib
import json
from pathlib import Path


def test_corpus_manifest_validity() -> None:
    """Validate manifest schema for all entries and integrity of the tracked sample PDF."""
    manifest_path = Path("data/raw_corpus/manifest.json")
    assert manifest_path.exists(), "Manifest file must exist"

    with open(manifest_path, encoding="utf-8") as f:
        data = json.load(f)

    assert "documents" in data
    assert len(data["documents"]) >= 1

    for doc in data["documents"]:
        assert doc.get("filename"), "Manifest entry must specify filename"
        assert len(doc["sha256"]) == 64, "SHA-256 hash must be 64 hexadecimal characters"
        assert all(c in "0123456789abcdefABCDEF" for c in doc["sha256"])
        assert "title" in doc
        assert "total_pages" in doc
        assert "challenging_elements" in doc
        assert len(doc["challenging_elements"]) >= 1

    tracked_pdf_name = "nvidia_10k_sample.pdf"
    tracked_entry = next(
        (d for d in data["documents"] if d["filename"] == tracked_pdf_name),
        None,
    )
    assert tracked_entry is not None, f"Tracked fixture {tracked_pdf_name} must be in manifest"
    tracked_path = Path("data/raw_corpus") / tracked_pdf_name
    assert tracked_path.exists(), f"Tracked fixture {tracked_pdf_name} must exist on disk"
    actual_sha = hashlib.sha256(tracked_path.read_bytes()).hexdigest()
    assert actual_sha == tracked_entry["sha256"]
