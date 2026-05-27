"""Language filter: detect English documents."""

import logging

from cyberhunter.utils.text import is_english

logger = logging.getLogger("cyberhunter")


def is_english_doc(text: str, min_ratio: float = 0.8) -> bool:
    """Check if a document is English."""
    return is_english(text, min_ratio=min_ratio)


def filter_non_english(records: list[dict]) -> list[dict]:
    """Filter out non-English documents from a batch."""
    english = []
    for rec in records:
        text = rec.get("text", "")
        if is_english_doc(text):
            english.append(rec)
    return english
