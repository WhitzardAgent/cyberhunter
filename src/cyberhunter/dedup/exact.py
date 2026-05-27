"""Exact deduplication by text_sha256, URL, and doc_id."""

import logging
from typing import Any

logger = logging.getLogger("cyberhunter")


def exact_dedup(
    records: list[dict[str, Any]],
    key: str = "text_sha256",
) -> tuple[list[dict[str, Any]], int]:
    """Remove exact duplicates based on a key field.

    Returns (deduplicated_records, duplicate_count).
    """
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    dup_count = 0

    for rec in records:
        val = rec.get(key)
        if val is None:
            deduped.append(rec)
            continue
        if val in seen:
            dup_count += 1
        else:
            seen.add(val)
            deduped.append(rec)

    logger.info(f"Exact dedup on '{key}': {dup_count} duplicates removed from {len(records)} records")
    return deduped, dup_count


def multi_key_dedup(
    records: list[dict[str, Any]],
    keys: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Dedup on multiple keys sequentially.

    Returns (deduplicated_records, {key: duplicate_count}).
    """
    keys = keys or ["text_sha256", "doc_id"]
    current = records
    dup_counts: dict[str, int] = {}

    for key in keys:
        current, count = exact_dedup(current, key=key)
        dup_counts[key] = count

    return current, dup_counts
