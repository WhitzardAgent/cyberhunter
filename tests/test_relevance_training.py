"""Tests for relevance classifier training."""

import tempfile
from pathlib import Path

import pytest

from cyberhunter.classifiers.train_relevance_mvp import train_mvp_classifier
from cyberhunter.classifiers.predict_relevance import predict_scores
from cyberhunter.config import MvpClassifierConfig


@pytest.fixture
def toy_training_data():
    """Generate toy training data for testing."""
    cyber_texts = [
        "A critical vulnerability CVE-2024-12345 allows remote code execution via buffer overflow in the web server. The security advisory recommends immediate patching.",
        "Malware analysis of the Emotet trojan shows command and control communication over HTTPS. The ransomware uses process injection and persistence mechanisms.",
        "This Sigma rule detects suspicious lateral movement via network logons using machine accounts. SIEM correlation recommended.",
        "The incident response team contained the breach and began forensic analysis of the compromised servers. DFIR procedures were followed.",
        "Security advisory: patch your systems immediately to address the privilege escalation vulnerability. CVSS score is 9.8.",
        "YARA rule for detecting ransomware: rule ransomware_sig { strings: $a = \"encrypt\" condition: $a } This detects the malware payload.",
        "The threat actor used living-off-the-land techniques for persistence and lateral movement. MITRE ATT&CK T1059 identified.",
        "Digital forensics revealed the attacker gained access through a phishing campaign targeting employees. IOC extraction completed.",
        "The exploit chain involves a use-after-free vulnerability followed by sandbox escape and privilege escalation. Remote code execution achieved.",
        "Reverse engineering the malware sample reveals a custom packer and anti-debugging techniques. The backdoor communicates with C2 servers.",
        "Snort rule alert for SQL injection attempts on the web application firewall. Detection engineering team reviewed the signatures.",
        "Vulnerability assessment found multiple CVE entries including CVE-2024-5678 affecting the database server. Patch management required.",
        "The phishing attack used credential harvesting to gain initial access. Endpoint detection and response tools flagged the activity.",
        "EDR alert: suspicious process injection detected on workstation. The malware dropper executed shellcode in memory.",
        "Threat intelligence report on APT29 campaign targeting government entities. Indicators of compromise shared with partners.",
        "Nmap scan results show open ports on the target network. Penetration testing revealed unpatched services vulnerable to exploitation.",
        "Burp Suite scan identified XSS and CSRF vulnerabilities in the web application. Secure coding practices recommended.",
        "Kali Linux tools for penetration testing include Metasploit framework for exploit development and payload generation.",
        "The ransomware encrypted files using AES-256 and demanded Bitcoin payment. Incident response team activated the recovery plan.",
        "CVE-2024-9999 buffer overflow in the DNS server allows remote code execution. Security patch released by vendor advisory.",
    ]
    non_cyber_texts = [
        "How to bake a delicious chocolate cake with rich frosting and colorful sprinkles for birthday parties and celebrations.",
        "Social security benefits provide financial support for retirees and disabled individuals in the United States of America.",
        "The stock market saw significant gains today as technology companies reported strong quarterly earnings exceeding expectations.",
        "Cloud computing basics: learn about AWS, Azure, and GCP virtual machines and container orchestration with Docker.",
        "Job security remains a concern for many workers as companies undergo digital transformation initiatives and restructuring.",
        "Food security initiatives aim to ensure all communities have access to affordable nutritious meals and fresh produce.",
        "National security strategy involves diplomatic engagement and military preparedness across multiple international domains.",
        "A comprehensive guide to Python programming for data science and machine learning applications in business analytics.",
        "The physical safety of workers in construction sites requires proper equipment and training protocols for hazard prevention.",
        "Financial security planning includes retirement accounts, insurance, and diversified investment portfolios for long-term growth.",
        "How to grow tomatoes in your backyard garden with proper watering, sunlight exposure, and organic fertilizer techniques.",
        "The recipe for homemade pasta involves flour, eggs, olive oil, and salt mixed together and rolled thin.",
        "Travel guide to Paris: visit the Eiffel Tower, Louvre Museum, and enjoy French cuisine at local restaurants.",
        "Yoga and meditation practices for stress reduction and mental wellness in your daily routine and self-care regimen.",
        "The history of jazz music from New Orleans to modern contemporary artists and their influence on popular culture.",
        "Home improvement tips for renovating your kitchen with new countertops, cabinets, and energy-efficient stainless appliances.",
        "Understanding cryptocurrency blockchain technology for decentralized finance applications and digital asset management strategies.",
        "The best hiking trails in national parks offer scenic views, wildlife encounters, and outdoor recreation opportunities.",
        "Electric vehicle market growth accelerates as battery technology improves and charging infrastructure expands across regions.",
        "Local community theater presents Shakespeare in the Park with talented amateur actors and beautiful outdoor stage setting.",
    ]
    texts = cyber_texts + non_cyber_texts
    labels = [1] * len(cyber_texts) + [0] * len(non_cyber_texts)
    return texts, labels


def test_train_mvp_classifier(toy_training_data):
    texts, labels = toy_training_data
    with tempfile.TemporaryDirectory() as tmpdir:
        metrics = train_mvp_classifier(texts, labels, output_dir=tmpdir)
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1" in metrics
        assert metrics["f1"] > 0.0
        assert (Path(tmpdir) / "model.joblib").exists()
        assert (Path(tmpdir) / "metrics.json").exists()


def test_predict_scores(toy_training_data):
    texts, labels = toy_training_data
    with tempfile.TemporaryDirectory() as tmpdir:
        train_mvp_classifier(texts, labels, output_dir=tmpdir)
        from cyberhunter.classifiers.predict_relevance import load_model
        model = load_model(tmpdir)
        scores = predict_scores(model, [
            "CVE-2024-99999 is a critical remote code execution vulnerability in the server.",
            "How to grow tomatoes in your garden with proper watering and sunlight exposure.",
        ])
        assert len(scores) == 2
        assert scores[0] > scores[1]  # Cyber text should score higher
