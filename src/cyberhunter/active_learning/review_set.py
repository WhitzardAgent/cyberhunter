"""Build active learning review set from scored Nemotron candidates."""

import csv
import logging
import random
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from cyberhunter.ingest.shard_writer import write_parquet_shard

logger = logging.getLogger("cyberhunter")

LABEL_COLUMNS = [
    "label_is_cyber",
    "label_cpt_worthy",
    "label_topic",
    "label_quality",
    "label_false_positive_type",
    "label_reason",
]

ALL_TOPICS = [
    "vulnerability", "malware_analysis", "exploit_writeup",
    "threat_intelligence", "detection_engineering", "incident_response",
    "digital_forensics", "secure_coding", "security_tools",
    "network_security", "general_cybersecurity",
]

FP_HEURISTICS = [
    "social security", "food security", "financial security",
    "job security", "national security", "physical safety",
    "public safety", "ai safety", "security deposit",
    "security guard", "homeland security", "kubernetes",
    "docker container", "devops pipeline", "compliance policy",
    "privacy policy", "data governance",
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


def _is_fp_heuristic(text: str) -> bool:
    """Check if text matches false-positive heuristics."""
    lower = text[:2000].lower()
    return any(phrase in lower for phrase in FP_HEURISTICS)


def build_review_set(
    scored_dir: Path,
    output_dir: Path,
    per_bin: int = 2000,
    topic_per: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Build stratified review set from scored Nemotron candidates.

    Sampling strategy:
    - per_bin samples per cyber_score bin (>=0.50, 0.30-0.50, 0.10-0.30, <0.10+high_lexical)
    - per_bin obvious false-positive samples
    - topic_per topic-balanced samples
    """
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = _load_scored_records(scored_dir)
    if not records:
        logger.warning("No scored records found")
        return {"total": 0}

    logger.info(f"Loaded {len(records)} scored records")

    # Score bins
    bin_high = [r for r in records if r.get("cyber_score", 0) >= 0.50]
    bin_mid = [r for r in records if 0.30 <= r.get("cyber_score", 0) < 0.50]
    bin_low = [r for r in records if 0.10 <= r.get("cyber_score", 0) < 0.30]
    bin_lexical = [r for r in records if r.get("cyber_score", 0) < 0.10 and r.get("lexical_score", 0) >= 5]
    bin_fp = [r for r in records if _is_fp_heuristic(r.get("text", ""))]

    logger.info(
        f"Score bins: high={len(bin_high)}, mid={len(bin_mid)}, "
        f"low={len(bin_low)}, lexical={len(bin_lexical)}, fp={len(bin_fp)}"
    )

    sampled_ids = set()
    sampled = []

    def sample_bin(records_bin: list[dict], n: int) -> list[dict]:
        rng.shuffle(records_bin)
        taken = []
        for r in records_bin:
            rid = r.get("doc_id", "")
            if rid not in sampled_ids:
                sampled_ids.add(rid)
                taken.append(r)
                if len(taken) >= n:
                    break
        return taken

    # Sample each bin
    sampled.extend(sample_bin(bin_high, per_bin))
    sampled.extend(sample_bin(bin_mid, per_bin))
    sampled.extend(sample_bin(bin_low, per_bin))
    sampled.extend(sample_bin(bin_lexical, per_bin))
    sampled.extend(sample_bin(bin_fp, per_bin))

    # Topic-balanced sampling
    for topic in ALL_TOPICS:
        topic_recs = [r for r in records if r.get("topic") == topic and r.get("doc_id", "") not in sampled_ids]
        sampled.extend(sample_bin(topic_recs, topic_per))

    logger.info(f"Sampled {len(sampled)} records for review")

    # Build output records with label columns
    output_records = []
    for r in sampled:
        text = r.get("text", "")
        rec = {
            "doc_id": r.get("doc_id", ""),
            "cyber_score": r.get("cyber_score", 0.0),
            "lexical_cyber_score": r.get("lexical_score", 0),
            "topic": r.get("topic", ""),
            "recall_reason": r.get("recall_reason", ""),
            "source_path": r.get("source_path", ""),
            "url": r.get("url", ""),
            "text_preview": text[:500] if text else "",
            "text_full": text,
            "text_sha256": r.get("text_sha256", ""),
            "source_subset": r.get("source_subset", ""),
            "char_count": r.get("char_count", 0),
            "secret_flags": r.get("secret_flags", []),
        }
        for col in LABEL_COLUMNS:
            rec[col] = ""
        output_records.append(rec)

    # Write parquet
    parquet_path = output_dir / "nemotron_review_round1.parquet"
    write_parquet_shard(output_records, parquet_path)

    # Write CSV for manual labeling
    csv_path = output_dir / "nemotron_review_round1.csv"
    csv_columns = [
        "doc_id", "cyber_score", "lexical_cyber_score", "topic",
        "recall_reason", "source_path", "url", "text_preview",
    ] + LABEL_COLUMNS

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_columns)
        writer.writeheader()
        for rec in output_records:
            row = {k: rec.get(k, "") for k in csv_columns}
            writer.writerow(row)

    return {
        "total": len(output_records),
        "bin_high": min(per_bin, len(bin_high)),
        "bin_mid": min(per_bin, len(bin_mid)),
        "bin_low": min(per_bin, len(bin_low)),
        "bin_lexical": min(per_bin, len(bin_lexical)),
        "bin_fp": min(per_bin, len(bin_fp)),
        "parquet_path": str(parquet_path),
        "csv_path": str(csv_path),
    }
