"""Build gold-label review set from v2 scored Nemotron outputs."""

import csv
import logging
import random
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from cyberhunter.ingest.shard_writer import write_parquet_shard

logger = logging.getLogger("cyberhunter")

GOLD_LABEL_COLUMNS = [
    "label_is_cyber",
    "label_cpt_worthy",
    "label_topic",
    "label_quality",
    "label_noise_type",
    "label_reason",
]

ALL_TOPICS = [
    "vulnerability", "malware_analysis", "exploit_writeup",
    "threat_intelligence", "detection_engineering", "incident_response",
    "digital_forensics", "secure_coding", "security_tools",
    "network_security", "general_cybersecurity",
]

NOISE_TYPES = [
    "social_security", "food_security", "financial_security",
    "physical_safety", "generic_policy", "privacy_policy",
    "marketing", "generic_software_docs", "navigation",
    "seo_spam", "casual_mention", "generic_security_news",
    "boilerplate", "duplicate", "low_technical_depth",
    "not_noise", "unknown",
]


def _load_scored_records(scored_dir: Path) -> list[dict]:
    """Load all scored records from parquet shards."""
    records = []
    for fpath in sorted(scored_dir.glob("*.parquet")):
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


def build_gold_review_set(
    scored_dir: Path,
    output_dir: Path,
    n_high: int = 1000,
    n_high_mid: int = 1000,
    n_mid: int = 800,
    n_low: int = 600,
    n_lexical: int = 500,
    n_topic: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Build gold-label review set from v2 scored data.

    Sampling:
    - n_high: score >= 0.93
    - n_high_mid: 0.85 <= score < 0.93
    - n_mid: 0.70 <= score < 0.85
    - n_low: 0.50 <= score < 0.70
    - n_lexical: high lexical but low classifier score (lexical >= 6, score < 0.50)
    - n_topic: topic-balanced across ALL_TOPICS

    Ensures both organic_cc and diverse_qa are represented in each bin.
    """
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = _load_scored_records(scored_dir)
    if not records:
        logger.warning("No scored records found")
        return {"total": 0}

    logger.info(f"Loaded {len(records)} scored records")

    # Score bins
    bin_high = [r for r in records if r.get("cyber_score", 0) >= 0.93]
    bin_high_mid = [r for r in records if 0.85 <= r.get("cyber_score", 0) < 0.93]
    bin_mid = [r for r in records if 0.70 <= r.get("cyber_score", 0) < 0.85]
    bin_low = [r for r in records if 0.50 <= r.get("cyber_score", 0) < 0.70]
    bin_lexical = [r for r in records if r.get("cyber_score", 0) < 0.50 and r.get("lexical_score", 0) >= 6]

    logger.info(
        f"Score bins: >=0.93={len(bin_high)}, 0.85-0.93={len(bin_high_mid)}, "
        f"0.70-0.85={len(bin_mid)}, 0.50-0.70={len(bin_low)}, "
        f"high_lex/low_score={len(bin_lexical)}"
    )

    sampled_ids: set[str] = set()
    sampled: list[dict] = []
    bin_counts: dict[str, dict[str, int]] = {}

    def _sample_stratified(records_bin: list[dict], n: int, bin_name: str) -> list[dict]:
        """Sample n records, stratified by source_subset."""
        by_subset: dict[str, list[dict]] = {}
        for r in records_bin:
            subset = r.get("source_subset", "unknown")
            by_subset.setdefault(subset, []).append(r)

        counts: dict[str, int] = {}
        taken: list[dict] = []

        # Proportional allocation
        total = len(records_bin)
        for subset, recs in by_subset.items():
            k = max(1, round(n * len(recs) / total))
            rng.shuffle(recs)
            added = 0
            for r in recs:
                rid = r.get("doc_id", "")
                if rid and rid not in sampled_ids:
                    sampled_ids.add(rid)
                    taken.append(r)
                    added += 1
                    if added >= k:
                        break
            counts[subset] = added

        # Fill remaining from any subset
        remaining = n - len(taken)
        if remaining > 0:
            all_remaining = [r for r in records_bin if r.get("doc_id", "") not in sampled_ids]
            rng.shuffle(all_remaining)
            for r in all_remaining:
                rid = r.get("doc_id", "")
                if rid and rid not in sampled_ids:
                    sampled_ids.add(rid)
                    taken.append(r)
                    remaining -= 1
                    counts[r.get("source_subset", "unknown")] = counts.get(r.get("source_subset", "unknown"), 0) + 1
                    if remaining <= 0:
                        break

        bin_counts[bin_name] = counts
        return taken

    # Sample each bin with source_subset stratification
    sampled.extend(_sample_stratified(bin_high, n_high, ">=0.93"))
    sampled.extend(_sample_stratified(bin_high_mid, n_high_mid, "0.85-0.93"))
    sampled.extend(_sample_stratified(bin_mid, n_mid, "0.70-0.85"))
    sampled.extend(_sample_stratified(bin_low, n_low, "0.50-0.70"))
    sampled.extend(_sample_stratified(bin_lexical, n_lexical, "high_lexical"))

    # Topic-balanced sampling
    topic_counts: dict[str, int] = {}
    per_topic = max(1, n_topic // len(ALL_TOPICS))
    for topic in ALL_TOPICS:
        topic_recs = [r for r in records if r.get("topic") == topic and r.get("doc_id", "") not in sampled_ids]
        rng.shuffle(topic_recs)
        added = 0
        for r in topic_recs:
            rid = r.get("doc_id", "")
            if rid and rid not in sampled_ids:
                sampled_ids.add(rid)
                sampled.append(r)
                added += 1
                if added >= per_topic:
                    break
        topic_counts[topic] = added

    logger.info(f"Sampled {len(sampled)} records for gold review")

    # Build output records
    output_records = []
    for r in sampled:
        text = r.get("text", "")
        rec = {
            "doc_id": r.get("doc_id", ""),
            "source_subset": r.get("source_subset", ""),
            "cyber_score": r.get("cyber_score", 0.0),
            "lexical_cyber_score": r.get("lexical_score", 0),
            "topic": r.get("topic", ""),
            "recall_reason": r.get("recall_reason", ""),
            "text_preview": text[:500] if text else "",
        }
        for col in GOLD_LABEL_COLUMNS:
            rec[col] = ""
        output_records.append(rec)

    # Write parquet (with text_full for LLM labeling)
    full_records = []
    for r in sampled:
        text = r.get("text", "")
        rec = {
            "doc_id": r.get("doc_id", ""),
            "source_subset": r.get("source_subset", ""),
            "cyber_score": r.get("cyber_score", 0.0),
            "lexical_cyber_score": r.get("lexical_score", 0),
            "topic": r.get("topic", ""),
            "recall_reason": r.get("recall_reason", ""),
            "source_path": r.get("source_path", ""),
            "url": r.get("url", ""),
            "text_preview": text[:500] if text else "",
            "text_full": text,
            "text_sha256": r.get("text_sha256", ""),
            "char_count": r.get("char_count", 0),
            "secret_flags": r.get("secret_flags", []),
        }
        for col in GOLD_LABEL_COLUMNS:
            rec[col] = ""
        full_records.append(rec)

    parquet_path = output_dir / "gold_review_round1.parquet"
    write_parquet_shard(full_records, parquet_path)

    # Write CSV for labeling (preview only, no text_full to keep CSV manageable)
    csv_path = output_dir / "gold_review_round1.csv"
    csv_columns = [
        "doc_id", "source_subset", "cyber_score", "lexical_cyber_score",
        "topic", "recall_reason", "text_preview",
    ] + GOLD_LABEL_COLUMNS

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_columns)
        writer.writeheader()
        for rec in output_records:
            row = {k: rec.get(k, "") for k in csv_columns}
            writer.writerow(row)

    # Summary
    subset_dist: dict[str, int] = {}
    for r in output_records:
        s = r.get("source_subset", "unknown")
        subset_dist[s] = subset_dist.get(s, 0) + 1

    return {
        "total": len(output_records),
        "by_bin": {k: sum(v.values()) for k, v in bin_counts.items()},
        "by_bin_subset": bin_counts,
        "by_topic": topic_counts,
        "by_subset": subset_dist,
        "parquet_path": str(parquet_path),
        "csv_path": str(csv_path),
    }
