"""Build final CPT-ready corpus splits from scored and filtered data.

6-way split logic:
1. technical_high_precision_cpt: cyber_score >= 0.93, cpt_worthy_score >= 0.75, technical topic
2. balanced_technical_cpt: cyber_score >= 0.85, cpt_worthy_score >= 0.60, technical/high-value topic
3. general_cyber_awareness: cyber_score high, cpt_worthy low/medium, awareness style
4. review_candidates: uncertain cpt_worthy, near boundary
5. hard_negatives: recall/lexical matched, low cyber_score or low cpt_worthy, FP patterns
6. rejected: non-cyber, low quality, spam/template, no training value
"""

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import yaml

from cyberhunter.classifiers.cpt_worthiness import TECHNICAL_TOPICS, AWARENESS_TOPICS
from cyberhunter.ingest.shard_writer import write_parquet_shard

logger = logging.getLogger("cyberhunter")


def _load_scored_records(scored_dir: Path, shard_prefix: str | None = None) -> list[dict]:
    """Load scored records from parquet shards, optionally filtering by prefix."""
    records = []
    for fpath in sorted(scored_dir.glob("*.parquet")):
        if shard_prefix and not fpath.name.startswith(shard_prefix):
            continue
        try:
            pf = pq.ParquetFile(str(fpath))
            for batch in pf.iter_batches(batch_size=8192):
                for i in range(batch.num_rows):
                    rec = {}
                    for col_name in batch.schema.names:
                        rec[col_name] = batch.column(col_name)[i].as_py()
                    records.append(rec)
        except Exception as e:
            logger.warning(f"Failed to read {fpath}: {e}")
    return records


def _estimate_tokens(char_count: int) -> int:
    return max(1, char_count // 4)


def _write_split(
    split_name: str,
    split_records: list[dict],
    output_dir: Path,
) -> dict[str, Any]:
    """Write a split to parquet + manifest files. Returns manifest dict."""
    if not split_records:
        return {"count": 0, "tokens_est": 0}

    split_dir = output_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    shard_path = split_dir / "data.parquet"
    write_parquet_shard(split_records, shard_path)

    tokens_est = sum(_estimate_tokens(r.get("char_count", 0)) for r in split_records)
    topic_dist = Counter(r.get("topic", "") for r in split_records)
    subset_dist = Counter(r.get("source_subset", "") for r in split_records)
    scores = [r.get("cyber_score", 0.0) for r in split_records]

    manifest = {
        "split": split_name,
        "count": len(split_records),
        "tokens_est": tokens_est,
        "score_min": round(min(scores), 3),
        "score_max": round(max(scores), 3),
        "score_median": round(float(np.median(scores)), 3),
        "topic_distribution": dict(topic_dist.most_common()),
        "source_subset_distribution": dict(subset_dist.most_common()),
    }

    # Add CPT-worthy stats if available
    cpt_scores = [r.get("cpt_worthy_score", 0.0) for r in split_records if r.get("cpt_worthy_score") is not None]
    if cpt_scores:
        manifest["cpt_worthy_score_min"] = round(min(cpt_scores), 3)
        manifest["cpt_worthy_score_max"] = round(max(cpt_scores), 3)
        manifest["cpt_worthy_score_median"] = round(float(np.median(cpt_scores)), 3)

    with open(split_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    with open(split_dir / "manifest.md", "w") as f:
        f.write(f"# {split_name}\n\n")
        f.write(f"- Documents: {len(split_records):,}\n")
        f.write(f"- Estimated tokens: {tokens_est:,}\n")
        f.write(f"- Score range: {min(scores):.3f} - {max(scores):.3f}\n")
        f.write(f"- Score median: {np.median(scores):.3f}\n")
        if cpt_scores:
            f.write(f"- CPT-worthy range: {min(cpt_scores):.3f} - {max(cpt_scores):.3f}\n")
            f.write(f"- CPT-worthy median: {np.median(cpt_scores):.3f}\n")
        f.write("\n## Topic Distribution\n\n")
        for topic, count in topic_dist.most_common():
            f.write(f"- {topic}: {count:,}\n")
        f.write("\n## Source Subset Distribution\n\n")
        for subset, count in subset_dist.most_common():
            f.write(f"- {subset}: {count:,}\n")

    logger.info(f"Split {split_name}: {len(split_records):,} docs, {tokens_est:,} tokens")
    return manifest


def build_corpus_splits(
    scored_dir: Path,
    thresholds_yaml: Path,
    output_dir: Path,
    dedup: bool = True,
    shard_prefix: str | None = None,
    cpt_worthy_threshold_high: float = 0.75,
    cpt_worthy_threshold_balanced: float = 0.60,
    cpt_worthy_threshold_review_low: float = 0.25,
    cpt_worthy_threshold_review_high: float = 0.60,
) -> dict[str, Any]:
    """Build 6-way corpus splits using cyber_score + CPT-worthy scoring.

    Splits:
    1. technical_high_precision_cpt: cyber_score >= 0.93, cpt_worthy >= 0.75, technical topic
    2. balanced_technical_cpt: cyber_score >= 0.85, cpt_worthy >= 0.60, technical/high-value topic
    3. general_cyber_awareness: cyber_score high, cpt_worthy low/medium, awareness style
    4. review_candidates: uncertain cpt_worthy, near boundary
    5. hard_negatives: recall/lexical matched, cyber_score low or cpt_worthy low, FP patterns
    6. rejected: non-cyber, low quality, spam/template
    """
    with open(thresholds_yaml) as f:
        config = yaml.safe_load(f)

    thresholds = config.get("thresholds", {})
    default = thresholds.get("default", {})

    def _get_score(val, fallback: float = 0.5) -> float:
        if isinstance(val, (int, float)):
            return float(val)
        if isinstance(val, dict):
            return float(val.get("cyber_score_min", fallback))
        return fallback

    high_prec_t = _get_score(default.get("high_precision_cpt", 0.93), 0.93)
    balanced_t = _get_score(default.get("balanced_cpt", 0.85), 0.85)
    broad_t = _get_score(default.get("broad_candidates", 0.70), 0.70)
    review = default.get("review_candidates", {})
    review_low = _get_score(review.get("low", 0.50), 0.50) if isinstance(review, dict) else 0.50

    output_dir.mkdir(parents=True, exist_ok=True)

    records = _load_scored_records(scored_dir, shard_prefix=shard_prefix)
    if not records:
        return {"error": "no scored records"}

    logger.info(f"Loaded {len(records)} scored records for corpus building")

    # Dedup by doc_id
    if dedup:
        seen = set()
        unique = []
        for r in records:
            rid = r.get("doc_id", "")
            if rid and rid not in seen:
                seen.add(rid)
                unique.append(r)
        records = unique
        logger.info(f"After dedup: {len(records)} records")

    # Check if CPT-worthy scores are available
    has_cpt = any(r.get("cpt_worthy_score") is not None and r.get("cpt_worthy_score", 0) > 0 for r in records[:100])
    if has_cpt:
        logger.info("CPT-worthy scores detected — using 6-way split logic")
    else:
        logger.info("No CPT-worthy scores — using cyber_score-only 5-way split (legacy)")

    # 6-way assignment
    splits: dict[str, list[dict]] = {
        "technical_high_precision_cpt": [],
        "balanced_technical_cpt": [],
        "general_cyber_awareness": [],
        "review_candidates": [],
        "hard_negatives": [],
        "rejected": [],
    }

    for r in records:
        cyber_score = r.get("cyber_score", 0.0) or 0.0
        cpt_score = r.get("cpt_worthy_score", 0.0) or 0.0
        cpt_label = r.get("cpt_worthy_label", "") or ""
        topic = r.get("topic", "") or ""
        recall_reason = r.get("recall_reason", "") or ""
        lexical_score = r.get("lexical_score", 0) or 0

        if has_cpt:
            _assign_6way(r, cyber_score, cpt_score, cpt_label, topic, recall_reason,
                         lexical_score, high_prec_t, balanced_t, broad_t, review_low,
                         cpt_worthy_threshold_high, cpt_worthy_threshold_balanced,
                         cpt_worthy_threshold_review_low, cpt_worthy_threshold_review_high,
                         splits)
        else:
            _assign_5way_legacy(r, cyber_score, topic, high_prec_t, balanced_t,
                                broad_t, review_low, splits)

    # Write all splits
    results = {}
    total_tokens = 0

    for split_name, split_records in splits.items():
        manifest = _write_split(split_name, split_records, output_dir)
        results[split_name] = manifest
        total_tokens += manifest.get("tokens_est", 0)

    results["total_docs"] = len(records)
    results["total_tokens_est"] = total_tokens
    results["has_cpt_worthy_scores"] = has_cpt

    return results


def _assign_6way(
    r: dict,
    cyber_score: float,
    cpt_score: float,
    cpt_label: str,
    topic: str,
    recall_reason: str,
    lexical_score: int,
    high_prec_t: float,
    balanced_t: float,
    broad_t: float,
    review_low: float,
    cpt_high: float,
    cpt_balanced: float,
    cpt_review_low: float,
    cpt_review_high: float,
    splits: dict[str, list[dict]],
) -> None:
    """Assign a record to one of 6 splits using cyber_score + CPT-worthy scoring."""
    is_technical_topic = topic in TECHNICAL_TOPICS
    is_awareness_topic = topic in AWARENESS_TOPICS

    # 1. technical_high_precision_cpt: top tier
    if cyber_score >= high_prec_t and cpt_score >= cpt_high and is_technical_topic:
        splits["technical_high_precision_cpt"].append(r)
        return

    # 2. balanced_technical_cpt: good cyber + good CPT-worthy + technical or high-value
    if cyber_score >= balanced_t and cpt_score >= cpt_balanced and (is_technical_topic or cyber_score >= high_prec_t):
        splits["balanced_technical_cpt"].append(r)
        return

    # 3. general_cyber_awareness: high cyber_score but low/medium CPT-worthy, awareness style
    if cyber_score >= broad_t and (cpt_score < cpt_balanced or is_awareness_topic) and cpt_label in ("low", "medium", "reject"):
        splits["general_cyber_awareness"].append(r)
        return

    # 4. review_candidates: uncertain CPT-worthy, near boundary
    if cyber_score >= broad_t and cpt_review_low <= cpt_score < cpt_review_high:
        splits["review_candidates"].append(r)
        return

    # 5. hard_negatives: recall/lexical matched but low cyber or low CPT-worthy
    if cyber_score >= review_low and (
        (cpt_score < cpt_review_low and cyber_score < balanced_t)
        or (cyber_score < broad_t and cpt_score < cpt_balanced)
    ):
        splits["hard_negatives"].append(r)
        return

    # Catch remaining: cyber_score >= broad_t but not yet assigned
    if cyber_score >= broad_t and cpt_score >= cpt_balanced and not is_technical_topic:
        # Non-technical topic but good CPT-worthy — still useful for balanced
        splits["balanced_technical_cpt"].append(r)
        return

    if cyber_score >= broad_t:
        # Still unassigned with decent cyber_score
        if cpt_score >= cpt_review_low:
            splits["review_candidates"].append(r)
        else:
            splits["hard_negatives"].append(r)
        return

    # 6. rejected: low cyber_score, non-cyber, no training value
    splits["rejected"].append(r)


def _assign_5way_legacy(
    r: dict,
    cyber_score: float,
    topic: str,
    high_prec_t: float,
    balanced_t: float,
    broad_t: float,
    review_low: float,
    splits: dict[str, list[dict]],
) -> None:
    """Legacy 5-way assignment when CPT-worthy scores are not available."""
    if cyber_score >= high_prec_t:
        splits["technical_high_precision_cpt"].append(r)
    elif cyber_score >= balanced_t:
        splits["balanced_technical_cpt"].append(r)
    elif cyber_score >= broad_t:
        splits["general_cyber_awareness"].append(r)
    elif cyber_score >= review_low:
        splits["review_candidates"].append(r)
    else:
        splits["rejected"].append(r)
