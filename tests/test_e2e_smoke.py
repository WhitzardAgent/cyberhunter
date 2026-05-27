"""End-to-end smoke test using tiny fixture files."""

import json
import tempfile
from pathlib import Path

import pytest

from cyberhunter.config import RootConfig
from cyberhunter.ingest.cyber_seed_loader import load_cyber_seed
from cyberhunter.ingest.shard_writer import write_parquet_shard
from cyberhunter.classifiers.train_relevance_mvp import train_mvp_classifier
from cyberhunter.classifiers.predict_relevance import load_model, predict_scores
from cyberhunter.classifiers.topic_rules import classify_topic
from cyberhunter.filters.recall_filter import recall_check
from cyberhunter.filters.quality_filter import quality_check
from cyberhunter.filters.pii_secret_filter import detect_secrets
from cyberhunter.dedup.exact import exact_dedup
from cyberhunter.corpus.build_corpus import build_corpus
from cyberhunter.config import ThresholdProfilesConfig, ThresholdProfile


FIXTURES = Path(__file__).parent / "fixtures"


def test_e2e_smoke():
    """Full pipeline smoke test with tiny data."""
    # Step 1: Load cyber seed
    seed_docs = list(load_cyber_seed(FIXTURES / "cyber_seed.jsonl", max_docs=100, min_chars=50))
    assert len(seed_docs) >= 1

    # Step 2: Create negative samples (need enough for train/test split)
    neg_texts = [
        "How to bake a chocolate cake with rich frosting and delicious sprinkles for birthday parties.",
        "Social security benefits provide important financial support for retirees across the nation.",
        "The stock market rose significantly today as investors showed confidence in tech earnings.",
        "Food security initiatives aim to ensure all communities have access to nutritious meals.",
        "How to grow tomatoes in your backyard garden with proper watering and sunlight exposure.",
        "Travel guide to Paris: visit the Eiffel Tower and enjoy French cuisine at local bistros.",
        "The recipe for homemade pasta involves flour, eggs, olive oil, and salt mixed together.",
        "Yoga and meditation practices for stress reduction and mental wellness in daily routine.",
        "Home improvement tips for renovating your kitchen with new countertops and appliances.",
        "Understanding cryptocurrency blockchain technology for decentralized finance applications.",
    ]

    # Step 3: Train classifier
    pos_texts = [d.text for d in seed_docs]
    # Need enough samples for stratified split
    all_texts = pos_texts + neg_texts
    all_labels = [1] * len(pos_texts) + [0] * len(neg_texts)
    # Ensure at least 5 samples per class for train_test_split
    if sum(all_labels) < 5 or (len(all_labels) - sum(all_labels)) < 5:
        pytest.skip("Not enough data for stratified split in E2E smoke test")

    with tempfile.TemporaryDirectory() as tmpdir:
        metrics = train_mvp_classifier(all_texts, all_labels, output_dir=tmpdir)
        assert metrics["f1"] > 0.0

        # Step 4: Load model and score
        model = load_model(tmpdir)
        test_texts = [
            "A critical CVE-2024-99999 vulnerability allows remote code execution.",
            "How to grow tomatoes in your backyard garden.",
        ]
        scores = predict_scores(model, test_texts)
        assert scores[0] > scores[1]  # Cyber should score higher

        # Step 5: Topic classification
        topic, conf = classify_topic("CVE-2024-0001 is a critical vulnerability")
        assert topic == "vulnerability"

        # Step 6: Secret detection
        secrets = detect_secrets("-----BEGIN RSA PRIVATE KEY-----\nabc123")
        assert "private_key" in secrets

        # Step 7: Quality check
        passed, flags = quality_check("A" * 1000)
        assert passed

        # Step 8: Dedup
        records = [
            {"text_sha256": "abc", "doc_id": "1"},
            {"text_sha256": "abc", "doc_id": "2"},
            {"text_sha256": "def", "doc_id": "3"},
        ]
        deduped, count = exact_dedup(records)
        assert len(deduped) == 2

        # Step 9: Build corpus
        scored_records = [
            {"cyber_score": float(scores[0]), "text": test_texts[0], "text_sha256": "s1", "doc_id": "d1"},
            {"cyber_score": float(scores[1]), "text": test_texts[1], "text_sha256": "s2", "doc_id": "d2"},
        ]
        profiles = ThresholdProfilesConfig(
            high_precision=ThresholdProfile(cyber_score_min=0.80),
            balanced=ThresholdProfile(cyber_score_min=0.50),
            full_coverage=ThresholdProfile(cyber_score_min=0.20),
        )
        counts = build_corpus(scored_records, profiles, Path(tmpdir) / "corpus")
        # At least the cyber text should be in a split
        total_accepted = sum(v for k, v in counts.items() if k != "rejected")
        assert total_accepted >= 1
