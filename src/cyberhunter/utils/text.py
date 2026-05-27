"""Text processing utilities."""

import re
import unicodedata


def normalize_whitespace(text: str) -> str:
    """Normalize whitespace: strip, collapse runs, normalize line endings."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def alpha_ratio(text: str) -> float:
    """Ratio of alphabetic characters to total length."""
    if not text:
        return 0.0
    alpha_count = sum(1 for c in text if c.isalpha())
    return alpha_count / len(text)


def repeated_line_ratio(text: str) -> float:
    """Ratio of lines that are duplicates of a previous line."""
    lines = text.split("\n")
    if len(lines) <= 1:
        return 0.0
    seen: set[str] = set()
    dup_count = 0
    for line in lines:
        stripped = line.strip()
        if stripped and stripped in seen:
            dup_count += 1
        elif stripped:
            seen.add(stripped)
    non_empty = sum(1 for l in lines if l.strip())
    return dup_count / max(non_empty, 1)


def is_navigation_or_spam(text: str) -> bool:
    """Detect obvious navigation, cookie banner, login page, SEO spam."""
    lower = text[:2000].lower()
    spam_patterns = [
        "cookie policy", "accept cookies", "this site uses cookies",
        "sign in to continue", "log in to your account",
        "javascript is disabled", "enable javascript",
        "403 forbidden", "404 not found", "access denied",
    ]
    match_count = sum(1 for p in spam_patterns if p in lower)
    return match_count >= 2


def estimate_token_count(char_count: int) -> int:
    """Rough token estimate for English text."""
    return max(1, char_count // 4)


def is_english(text: str, min_ratio: float = 0.8) -> bool:
    """Simple English detection based on ASCII/Latin character ratio."""
    if not text:
        return False
    latin_count = sum(1 for c in text if unicodedata.category(c).startswith("L") and ord(c) < 0x2500)
    letter_count = sum(1 for c in text if c.isalpha())
    if letter_count == 0:
        return False
    return (latin_count / letter_count) >= min_ratio


def truncate_text(text: str, max_chars: int) -> str:
    """Truncate text to max_chars, trying to break at sentence boundary."""
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    last_period = truncated.rfind(".")
    last_newline = truncated.rfind("\n")
    break_point = max(last_period, last_newline)
    if break_point > max_chars * 0.8:
        return truncated[: break_point + 1]
    return truncated
