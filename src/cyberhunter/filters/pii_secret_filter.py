"""Secret/credential detection for metadata tagging (NOT for exclusion)."""

import logging
import re
from typing import Any

logger = logging.getLogger("cyberhunter")

# Regex patterns for secret detection
SECRET_PATTERNS = [
    ("private_key", r"-----BEGIN\s+(RSA|OPENSSH|DSA|EC|PGP)\s+PRIVATE\s+KEY-----"),
    ("aws_access_key", r"AKIA[0-9A-Z]{16}"),
    ("aws_secret_key", r"(?i)aws[_\-]?secret[_\-]?access[_\-]?key\s*[=:]\s*[A-Za-z0-9/+=]{40}"),
    ("github_token", r"gh[ps]_[A-Za-z0-9_]{36,}"),
    ("hf_token", r"hf_[A-Za-z0-9]{34}"),
    ("openai_key", r"sk-[A-Za-z0-9]{20,}"),
    ("bearer_token", r"(?i)bearer\s+[A-Za-z0-9\-._~+/]+=*"),
    ("generic_api_key", r"(?i)(api[_\-]?key|secret|token|password)\s*[:=]\s*[A-Za-z0-9_\-]{16,}"),
    ("jwt_like", r"eyJ[A-Za-z0-9_\-]+\.eyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+"),
    ("ssh_public_key", r"ssh-(rsa|ed25519|ecdsa|dss)\s+AAAA[A-Za-z0-9+/]+=*"),
]

_compiled_patterns = [(name, re.compile(pattern)) for name, pattern in SECRET_PATTERNS]


def detect_secrets(text: str) -> list[str]:
    """Detect secrets in text. Returns list of secret type names found."""
    found: list[str] = []
    for name, pattern in _compiled_patterns:
        if pattern.search(text):
            found.append(name)
    return found


def tag_secrets(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add secret_flags to each record. Does NOT exclude any documents."""
    for rec in records:
        text = rec.get("text", "")
        rec["secret_flags"] = detect_secrets(text)
    return records
