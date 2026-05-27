"""Tests for deduplication."""

import pytest

from cyberhunter.dedup.exact import exact_dedup, multi_key_dedup
from cyberhunter.dedup.url_dedup import url_dedup


def test_exact_dedup():
    records = [
        {"text_sha256": "abc123", "doc_id": "1", "text": "doc1"},
        {"text_sha256": "abc123", "doc_id": "2", "text": "doc1_dup"},
        {"text_sha256": "def456", "doc_id": "3", "text": "doc2"},
    ]
    deduped, count = exact_dedup(records, key="text_sha256")
    assert len(deduped) == 2
    assert count == 1


def test_exact_dedup_by_doc_id():
    records = [
        {"doc_id": "1", "text": "doc1"},
        {"doc_id": "1", "text": "doc1_dup"},
        {"doc_id": "2", "text": "doc2"},
    ]
    deduped, count = exact_dedup(records, key="doc_id")
    assert len(deduped) == 2
    assert count == 1


def test_multi_key_dedup():
    records = [
        {"text_sha256": "abc", "doc_id": "1"},
        {"text_sha256": "abc", "doc_id": "2"},
        {"text_sha256": "def", "doc_id": "3"},
        {"text_sha256": "ghi", "doc_id": "3"},
    ]
    deduped, counts = multi_key_dedup(records, keys=["text_sha256", "doc_id"])
    assert len(deduped) == 2
    assert counts["text_sha256"] == 1
    assert counts["doc_id"] == 1


def test_url_dedup():
    records = [
        {"url": "https://example.com/page1"},
        {"url": "https://example.com/page1/"},  # trailing slash
        {"url": "https://example.com/page2"},
        {"url": None},  # no URL
    ]
    deduped, count = url_dedup(records)
    assert len(deduped) == 3  # 2 unique URLs + 1 no-URL
    assert count == 1
