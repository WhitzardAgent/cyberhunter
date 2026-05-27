"""Rule-based topic classification for cybersecurity documents."""

import logging
import re
from typing import Any

logger = logging.getLogger("cyberhunter")

TOPIC_KEYWORDS: dict[str, list[str]] = {
    "vulnerability": [
        "cve-", "cwe-", "cvss", "vulnerability", "security advisory",
        "remote code execution", "privilege escalation", "buffer overflow",
        "patch tuesday", "zero-day", "0day",
    ],
    "threat_intelligence": [
        "threat actor", "apt", "intrusion set", "campaign",
        "indicator of compromise", "ioc", "command and control", "c2",
        "mitre att&ck", "tactic", "technique", "ttp",
    ],
    "malware_analysis": [
        "malware", "ransomware", "trojan", "loader", "backdoor",
        "botnet", "yara rule", "unpacking", "reverse engineering",
        "obfuscation", "packing",
    ],
    "incident_response": [
        "incident response", "ir plan", "breach", "compromise",
        "containment", "eradication", "recovery",
    ],
    "digital_forensics": [
        "digital forensics", "dfir", "forensic", "evidence",
        "memory dump", "disk image", "chain of custody",
    ],
    "secure_coding": [
        "secure coding", "code review", "static analysis",
        "dependency", "supply chain", "software composition",
        "owasp top 10", "injection",
    ],
    "application_security": [
        "application security", "appsec", "web application",
        "sql injection", "xss", "csrf", "ssrf",
    ],
    "cloud_security": [
        "cloud security", "aws security", "azure security",
        "gcp security", "kubernetes security", "container security",
        "iam policy",
    ],
    "network_security": [
        "network security", "firewall", "ids", "ips",
        "dns security", "vpn", "zero trust", "network segmentation",
    ],
    "identity_access": [
        "identity", "access management", "iam", "oauth",
        "saml", "mfa", "authentication", "authorization",
        "privilege access",
    ],
    "detection_engineering": [
        "detection engineering", "sigma rule", "snort rule",
        "suricata", "edr", "siem", "detection rule",
        "alert tuning", "false positive reduction",
    ],
    "security_tools": [
        "security tool", "nmap", "wireshark", "burp suite",
        "metasploit", "nessus", "openvas", "security scanner",
    ],
    "exploit_writeup": [
        "exploit", "proof of concept", "poc", "payload",
        "shellcode", "exploitation", "weaponiz",
    ],
    "offensive_security": [
        "penetration test", "red team", "offensive security",
        "ethical hacking", "kali linux", "ctf", "capture the flag",
    ],
    "ctf_training": [
        "ctf", "capture the flag", "challenge", "writeup",
        "pwn", "reverse", "web challenge",
    ],
    "compliance_policy": [
        "compliance", "regulation", "gdpr", "hipaa",
        "pci dss", "iso 27001", "soc 2", "audit",
        "security policy", "governance",
    ],
    "cryptography_security": [
        "cryptography", "encryption", "cipher", "hash",
        "digital signature", "certificate", "pk", "tls",
        "key exchange", "cryptanalysis",
    ],
    "general_cybersecurity": [],
}

# Topic precedence: higher-precedence topics are checked first.
# Specific topics beat generic ones; if a high-precedence topic matches,
# it wins even if a lower-precedence topic has more keyword hits.
TOPIC_PRECEDENCE: list[str] = [
    "vulnerability",
    "malware_analysis",
    "exploit_writeup",
    "threat_intelligence",
    "digital_forensics",
    "incident_response",
    "detection_engineering",
    "ctf_training",
    "offensive_security",
    "application_security",
    "secure_coding",
    "cloud_security",
    "identity_access",
    "cryptography_security",
    "compliance_policy",
    "security_tools",
    "network_security",
    "general_cybersecurity",
]

# Compile regex patterns for CVE, CWE etc.
_CVE_RE = re.compile(r"CVE-\d{4}-\d{4,}", re.IGNORECASE)
_CWE_RE = re.compile(r"CWE-\d+", re.IGNORECASE)


def classify_topic(text: str, url: str | None = None) -> tuple[str, float]:
    """Classify a document into a topic category using precedence-based rules.

    Topics are checked in precedence order. If a high-precedence topic
    has at least one keyword match, it wins over a lower-precedence topic
    with more matches. This prevents generic topics like network_security
    from dominating.

    Returns (topic, confidence).
    """
    if not text:
        return "general_cybersecurity", 0.0

    lower = text[:5000].lower()
    url_lower = (url or "").lower()
    combined = f"{lower} {url_lower}"

    scores: dict[str, int] = {}
    for topic, keywords in TOPIC_KEYWORDS.items():
        if not keywords:
            continue
        score = sum(1 for kw in keywords if kw in combined)
        if score > 0:
            scores[topic] = score

    if not scores:
        return "general_cybersecurity", 0.3

    # Pick the highest-precedence topic that has at least one match
    best_topic = "general_cybersecurity"
    for topic in TOPIC_PRECEDENCE:
        if topic in scores:
            best_topic = topic
            break

    best_score = scores.get(best_topic, 0)
    total_score = sum(scores.values())
    confidence = min(best_score / max(total_score, 1), 1.0)

    return best_topic, round(confidence, 2)


def classify_batch(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add topic and topic_confidence to each record."""
    for rec in records:
        text = rec.get("text", "")
        url = rec.get("url")
        topic, confidence = classify_topic(text, url)
        rec["topic"] = topic
        rec["topic_confidence"] = confidence
    return records
