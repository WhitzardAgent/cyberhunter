"""Tests for file readers and data discovery."""

from pathlib import Path

import pytest

from cyberhunter.utils.files import discover_files, count_files_by_extension
from cyberhunter.ingest.cyber_seed_loader import load_cyber_seed, _infer_category


FIXTURES = Path(__file__).parent / "fixtures"


def test_discover_files():
    files = list(discover_files(FIXTURES))
    assert len(files) >= 2  # At least the jsonl fixtures
    names = [f.name for f in files]
    assert "cyber_seed.jsonl" in names
    assert "nemotron_sample.jsonl" in names


def test_count_files_by_extension():
    counts = count_files_by_extension(FIXTURES)
    assert ".jsonl" in counts
    assert counts[".jsonl"] >= 2


def test_load_cyber_seed():
    docs = list(load_cyber_seed(FIXTURES / "cyber_seed.jsonl", max_docs=100, min_chars=50))
    assert len(docs) == 3
    assert all(d.text for d in docs)
    assert all(d.text_sha256 for d in docs)
    assert all(d.char_count > 0 for d in docs)


def test_infer_category():
    assert _infer_category({"category": "vulnerability"}) == "vulnerability"
    assert _infer_category({"category": "detection-engineering"}) == "detection_engineering"
    assert _infer_category({"category": "multiple"}) == "general_cybersecurity"
    assert _infer_category({"tags": ["malware", "emotet"]}) == "malware_analysis"
    assert _infer_category({}) == "general_cybersecurity"
