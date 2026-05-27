"""URL-based deduplication."""

import logging
from typing import Any
from urllib.parse import urlparse

logger = logging.getLogger("cyberhunter")


def url_dedup(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Remove duplicates based on normalized URL.

    Returns (deduplicated_records, duplicate_count).
    """
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    dup_count = 0

    for rec in records:
        url = rec.get("url")
        if not url:
            deduped.append(rec)
            continue

        normalized = _normalize_url(url)
        if normalized in seen:
            dup_count += 1
        else:
            seen.add(normalized)
            deduped.append(rec)

    logger.info(f"URL dedup: {dup_count} duplicates removed")
    return deduped, dup_count


def _normalize_url(url: str) -> str:
    """Normalize URL for dedup comparison."""
    try:
        parsed = urlparse(url)
        # Lowercase host, remove trailing slash, strip common tracking params
        normalized = f"{parsed.scheme}://{parsed.netloc.lower()}{parsed.path.rstrip('/')}"
        return normalized
    except Exception:
        return url.lower()
