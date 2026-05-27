"""Corpus mixture utilities."""

import logging
import random
from typing import Any

logger = logging.getLogger("cyberhunter")


def create_mixture(
    records: list[dict[str, Any]],
    weights: dict[str, float] | None = None,
    total_docs: int | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Create a weighted mixture from different topic categories.

    Args:
        records: list of records with 'topic' field
        weights: topic -> weight mapping (weights are normalized)
        total_docs: target total count, None = keep all
        seed: random seed
    """
    rng = random.Random(seed)

    if not weights:
        return records[:total_docs] if total_docs else records

    # Normalize weights
    total_weight = sum(weights.values())
    norm_weights = {k: v / total_weight for k, v in weights.items()}

    # Group by topic
    by_topic: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        topic = rec.get("topic", "general_cybersecurity")
        by_topic.setdefault(topic, []).append(rec)

    # Sample proportional to weights
    target = total_docs or len(records)
    result: list[dict[str, Any]] = []

    for topic, weight in norm_weights.items():
        n = int(target * weight)
        pool = by_topic.get(topic, [])
        sampled = rng.sample(pool, min(n, len(pool)))
        result.extend(sampled)

    logger.info(f"Created mixture of {len(result)} docs from {len(by_topic)} topics")
    return result
