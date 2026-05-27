"""Tests for corpus building."""

import tempfile
from pathlib import Path

import pytest

from cyberhunter.corpus.build_corpus import build_corpus
from cyberhunter.config import ThresholdProfilesConfig, ThresholdProfile


def test_build_corpus_high_precision():
    records = [
        {"cyber_score": 0.95, "text": "doc1", "text_sha256": "a1", "doc_id": "1"},
        {"cyber_score": 0.92, "text": "doc2", "text_sha256": "a2", "doc_id": "2"},
        {"cyber_score": 0.80, "text": "doc3", "text_sha256": "a3", "doc_id": "3"},
        {"cyber_score": 0.60, "text": "doc4", "text_sha256": "a4", "doc_id": "4"},
        {"cyber_score": 0.30, "text": "doc5", "text_sha256": "a5", "doc_id": "5"},
    ]
    profiles = ThresholdProfilesConfig(
        high_precision=ThresholdProfile(cyber_score_min=0.90),
        balanced=ThresholdProfile(cyber_score_min=0.75),
        full_coverage=ThresholdProfile(cyber_score_min=0.50),
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        counts = build_corpus(records, profiles, Path(tmpdir))
        assert counts["high_precision"] == 2
        assert counts["balanced"] == 1
        assert counts["full_coverage"] == 1
        assert counts["rejected"] == 1


def test_build_corpus_all_accepted():
    records = [
        {"cyber_score": 0.95, "text": "doc1", "text_sha256": "a1", "doc_id": "1"},
    ]
    profiles = ThresholdProfilesConfig(
        high_precision=ThresholdProfile(cyber_score_min=0.90),
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        counts = build_corpus(records, profiles, Path(tmpdir))
        assert counts["high_precision"] == 1
