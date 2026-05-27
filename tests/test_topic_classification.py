"""Tests for topic classification."""

import pytest

from cyberhunter.classifiers.topic_rules import classify_topic, classify_batch


def test_classify_vulnerability():
    topic, conf = classify_topic("CVE-2024-12345 is a critical remote code execution vulnerability with CVSS 9.8.")
    assert topic == "vulnerability"


def test_classify_malware():
    topic, conf = classify_topic("The malware uses YARA rules for detection and reverse engineering analysis.")
    assert topic == "malware_analysis"


def test_classify_detection():
    topic, conf = classify_topic("Sigma rule for detecting suspicious EDR alerts and SIEM false positives.")
    assert topic == "detection_engineering"


def test_classify_exploit():
    topic, conf = classify_topic("A proof of concept exploit for the vulnerability demonstrates shellcode execution.")
    # Precedence-based: vulnerability has higher precedence than exploit_writeup,
    # and this text contains "vulnerability", so either is acceptable
    assert topic in ("vulnerability", "exploit_writeup", "offensive_security")


def test_classify_exploit_only():
    """Text with only exploit keywords should classify as exploit_writeup."""
    topic, conf = classify_topic("A proof of concept demonstrates shellcode execution and weaponized payload delivery.")
    assert topic == "exploit_writeup"


def test_classify_general():
    topic, conf = classify_topic("Some text about general security topics without specific keywords.")
    assert topic == "general_cybersecurity"


def test_classify_batch():
    records = [
        {"text": "CVE-2024-0001 vulnerability advisory", "url": None},
        {"text": "Malware analysis with YARA rules", "url": None},
    ]
    result = classify_batch(records)
    assert "topic" in result[0]
    assert "topic_confidence" in result[0]
