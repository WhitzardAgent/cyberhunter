"""Tests for negative sampling."""

import json
from pathlib import Path

import pytest

from cyberhunter.filters.recall_filter import recall_check, set_hard_negative_phrases


FIXTURES = Path(__file__).parent / "fixtures"


def test_recall_detects_cyber():
    from cyberhunter.schemas import NormalizedDocument
    doc = NormalizedDocument(
        text="A critical CVE-2024-12345 vulnerability allows SQL injection attacks on web applications.",
        source_path="/test/security.parquet",
        source_dataset="test",
    )
    matched, reason = recall_check(doc)
    assert matched
    assert "url" in reason or "high_value" in reason or "keyword" in reason


def test_recall_rejects_non_cyber():
    from cyberhunter.schemas import NormalizedDocument
    doc = NormalizedDocument(
        text="How to bake a chocolate cake with delicious frosting and sprinkles.",
        source_path="/test/recipes.parquet",
        source_dataset="test",
    )
    matched, reason = recall_check(doc)
    assert not matched


def test_hard_negative_phrases():
    set_hard_negative_phrases(["social security", "food security"])
    from cyberhunter.schemas import NormalizedDocument
    doc = NormalizedDocument(
        text="Social security benefits are important for retirees and their families.",
        source_path="/test/gov.parquet",
        source_dataset="test",
    )
    matched, reason = recall_check(doc)
    assert not matched
    assert "hard_negative" in reason
