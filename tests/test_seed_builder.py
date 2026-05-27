"""Tests for seed builder."""

from pathlib import Path

import pytest

from cyberhunter.ingest.cyber_seed_loader import load_cyber_seed
from cyberhunter.utils.hashing import sha256_str


FIXTURES = Path(__file__).parent / "fixtures"


def test_seed_dedup():
    """Seeds should be deduplicated by text_sha256."""
    docs = list(load_cyber_seed(FIXTURES / "cyber_seed.jsonl", max_docs=100, min_chars=50))
    sha_set = set()
    for d in docs:
        assert d.text_sha256 not in sha_set
        sha_set.add(d.text_sha256)


def test_seed_category_inference():
    """Categories should be inferred from metadata."""
    docs = list(load_cyber_seed(FIXTURES / "cyber_seed.jsonl", max_docs=100, min_chars=50))
    categories = {d.category for d in docs}
    assert "vulnerability" in categories or "malware_analysis" in categories


def test_seed_text_normalization():
    """Text should be normalized (whitespace collapsed)."""
    docs = list(load_cyber_seed(FIXTURES / "cyber_seed.jsonl", max_docs=100, min_chars=50))
    for d in docs:
        assert "  " not in d.text
        assert not d.text.startswith(" ")
        assert not d.text.endswith(" ")
