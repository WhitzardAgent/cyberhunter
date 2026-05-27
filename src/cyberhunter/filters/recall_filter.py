"""Recall filter: lightweight keyword + URL matching before classifier scoring."""

import logging
import re
from typing import Any

from cyberhunter.config import RecallConfig
from cyberhunter.schemas import NormalizedDocument

logger = logging.getLogger("cyberhunter")

# High-value phrases that immediately qualify a document
HIGH_VALUE_PHRASES = [
    r"CVE-\d{4}-\d{4,}",
    r"CWE-\d+",
    r"CVSS\s+\d",
    r"MITRE\s+ATT&CK",
    r"indicator of compromise",
    r"command and control",
    r"lateral movement",
    r"privilege escalation",
    r"remote code execution",
    r"security advisory",
    r"SQL injection",
    r"cross-site scripting",
    r"YARA rule",
    r"Sigma rule",
    r"Snort rule",
    r"Suricata rule",
    r"malware analysis",
    r"incident response",
    r"digital forensics",
]

_compiled_hvp = [re.compile(p, re.IGNORECASE) for p in HIGH_VALUE_PHRASES]

# Text keywords for counting matches
TEXT_KEYWORDS = [
    "vulnerability", "exploit", "malware", "ransomware", "phishing",
    "sql injection", "xss", "csrf", "buffer overflow",
    "incident response", "digital forensics", "threat actor",
    "reverse engineering", "shellcode", "payload",
    "yara", "sigma rule", "snort rule", "suricata",
    "siem", "edr", "ids", "ips",
]

# URL/path keywords
URL_KEYWORDS = [
    "security", "cyber", "cve", "cwe", "vulnerability", "advisory",
    "exploit", "malware", "ransomware", "phishing", "threat",
    "incident", "forensics", "dfir", "yara", "sigma", "snort",
    "suricata", "mitre", "attack", "owasp", "kali", "metasploit",
]

_hard_negative_phrases: list[str] = []


def set_hard_negative_phrases(phrases: list[str]) -> None:
    """Set phrases that indicate non-cyber security usage."""
    global _hard_negative_phrases
    _hard_negative_phrases = phrases


def recall_check(
    doc: NormalizedDocument,
    cfg: RecallConfig | None = None,
) -> tuple[bool, str]:
    """Check if a document should be recalled for classifier scoring.

    Returns (matched, reason).
    """
    text = doc.text[:5000].lower() if doc.text else ""
    text_orig = doc.text[:5000] if doc.text else ""
    url = (doc.url or "").lower()
    source_path = doc.source_path.lower()

    # Check hard-negative phrases first
    for phrase in _hard_negative_phrases:
        if phrase.lower() in text or phrase.lower() in url:
            return False, f"hard_negative:{phrase}"

    # URL/path keyword match
    url_matches = [kw for kw in URL_KEYWORDS if kw in url or kw in source_path]
    if url_matches:
        return True, f"url:{','.join(url_matches[:3])}"

    # High-value phrase match (single phrase is enough if allow_single_high_value_phrase)
    allow_hvp = cfg.allow_single_high_value_phrase if cfg else True
    for i, pattern in enumerate(_compiled_hvp):
        if pattern.search(text_orig):
            if allow_hvp:
                return True, f"high_value:{HIGH_VALUE_PHRASES[i][:20]}"

    # Keyword count match
    min_count = cfg.min_keyword_count if cfg else 2
    keyword_matches = sum(1 for kw in TEXT_KEYWORDS if kw in text)
    if keyword_matches >= min_count:
        return True, f"keyword_count:{keyword_matches}"

    return False, ""


def recall_filter_batch(
    docs: list[NormalizedDocument],
    cfg: RecallConfig | None = None,
) -> list[tuple[NormalizedDocument, bool, str]]:
    """Filter a batch of documents through the recall filter."""
    results = []
    for doc in docs:
        matched, reason = recall_check(doc, cfg)
        results.append((doc, matched, reason))
    return results


# --- Lexical pre-ranker ---

# Positive weight patterns
_LEXICAL_POSITIVE: list[tuple[re.Pattern, int]] = [
    (re.compile(r"CVE-\d{4}-\d{4,}", re.I), 3),
    (re.compile(r"CWE-\d+", re.I), 3),
    (re.compile(r"CVSS\s+\d", re.I), 3),
    (re.compile(r"MITRE\s+ATT&CK", re.I), 3),
    (re.compile(r"YARA rule", re.I), 3),
    (re.compile(r"Sigma rule", re.I), 3),
    (re.compile(r"Snort rule", re.I), 3),
    (re.compile(r"Suricata rule", re.I), 3),
    (re.compile(r"remote code execution", re.I), 2),
    (re.compile(r"privilege escalation", re.I), 2),
    (re.compile(r"malware analysis", re.I), 2),
    (re.compile(r"ransomware", re.I), 2),
    (re.compile(r"threat actor", re.I), 2),
    (re.compile(r"indicator of compromise|IOC", re.I), 2),
    (re.compile(r"incident response", re.I), 2),
    (re.compile(r"vulnerability", re.I), 1),
    (re.compile(r"exploit", re.I), 1),
    (re.compile(r"malware", re.I), 1),
    (re.compile(r"phishing", re.I), 1),
    (re.compile(r"firewall", re.I), 1),
    (re.compile(r"ids|ips", re.I), 1),
    (re.compile(r"vpn", re.I), 1),
    (re.compile(r"siem", re.I), 1),
    (re.compile(r"edr", re.I), 1),
    (re.compile(r"backdoor", re.I), 1),
    (re.compile(r"shellcode", re.I), 1),
    (re.compile(r"digital forensics", re.I), 1),
]

# Negative weight phrases
_LEXICAL_NEGATIVE: list[tuple[str, int]] = [
    ("social security", -2),
    ("food security", -2),
    ("public safety", -2),
    ("national security", -2),
    ("job security", -2),
    ("financial security", -2),
    ("security deposit", -2),
    ("security guard", -2),
    ("homeland security", -2),
    ("ai safety", -2),
    ("physical safety", -2),
]


def lexical_cyber_score(text: str) -> int:
    """Compute a cheap lexical cyber relevance score.

    Positive weights for cyber terms, negative for non-cyber security usage.
    """
    if not text:
        return 0

    score = 0
    snippet = text[:3000]

    for pattern, weight in _LEXICAL_POSITIVE:
        if pattern.search(snippet):
            score += weight

    lower = snippet.lower()
    for phrase, weight in _LEXICAL_NEGATIVE:
        if phrase in lower:
            score += weight

    return score
