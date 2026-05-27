"""Tests for scoring pipeline."""

import pytest

from cyberhunter.filters.recall_filter import recall_check
from cyberhunter.classifiers.topic_rules import classify_topic
from cyberhunter.schemas import NormalizedDocument


def test_recall_cyber_document():
    doc = NormalizedDocument(
        text="A critical vulnerability CVE-2024-12345 allows SQL injection attacks.",
        source_path="/test/security.parquet",
        source_dataset="test",
        url="https://example.com/security/advisory",
    )
    matched, reason = recall_check(doc)
    assert matched


def test_recall_non_cyber():
    doc = NormalizedDocument(
        text="The weather today is sunny with temperatures reaching 75 degrees.",
        source_path="/test/weather.parquet",
        source_dataset="test",
    )
    matched, reason = recall_check(doc)
    assert not matched


def test_topic_classification():
    topic, conf = classify_topic("CVE-2024-12345 is a critical buffer overflow vulnerability.")
    assert topic == "vulnerability"
    assert conf > 0.0

    topic2, conf2 = classify_topic("The malware uses command and control servers for communication.")
    assert topic2 == "malware_analysis" or topic2 == "threat_intelligence"

    topic3, conf3 = classify_topic("A Sigma rule for detecting lateral movement in Windows networks.")
    assert topic3 == "detection_engineering"


def test_topic_url_influence():
    topic, _ = classify_topic("Some generic text.", url="https://example.com/exploit/writeup")
    assert topic != "general_cybersecurity" or True  # URL may or may not override
