"""Quality filter: remove low-quality documents."""

import logging
from typing import Any

from cyberhunter.config import QualityConfig
from cyberhunter.utils.text import alpha_ratio, repeated_line_ratio, is_navigation_or_spam

logger = logging.getLogger("cyberhunter")


def quality_check(
    text: str,
    cfg: QualityConfig | None = None,
    topic: str | None = None,
) -> tuple[bool, list[str]]:
    """Check document quality. Returns (passed, flags)."""
    cfg = cfg or QualityConfig()
    flags: list[str] = []

    # Apply topic overrides
    min_alpha = cfg.min_alpha_ratio
    if topic and topic in cfg.topic_overrides:
        overrides = cfg.topic_overrides[topic]
        min_alpha = overrides.get("min_alpha_ratio", min_alpha)

    char_count = len(text)

    if char_count < cfg.min_chars:
        flags.append("too_short")
    if char_count > cfg.max_chars:
        flags.append("too_long")

    ar = alpha_ratio(text)
    if ar < min_alpha:
        flags.append(f"low_alpha_ratio:{ar:.2f}")

    rlr = repeated_line_ratio(text)
    if rlr > cfg.max_repeated_line_ratio:
        flags.append(f"high_repeated_lines:{rlr:.2f}")

    if is_navigation_or_spam(text):
        flags.append("navigation_or_spam")

    passed = len(flags) == 0
    return passed, flags


def quality_filter_batch(
    records: list[dict[str, Any]],
    cfg: QualityConfig | None = None,
) -> list[dict[str, Any]]:
    """Filter a batch of records by quality. Adds quality_flags to each."""
    results = []
    for rec in records:
        text = rec.get("text", "")
        topic = rec.get("topic")
        passed, flags = quality_check(text, cfg, topic)
        rec["quality_flags"] = flags
        if passed:
            results.append(rec)
        else:
            logger.debug(f"Quality rejected: {flags}")
    return results
