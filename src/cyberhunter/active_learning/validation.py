"""Build Nemotron-native validation set from labeled review data."""

import logging
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from cyberhunter.ingest.shard_writer import write_parquet_shard

logger = logging.getLogger("cyberhunter")


def build_validation(
    labeled_parquet: Path,
    output_dir: Path,
    min_pos: int = 500,
    min_neg: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Split labeled data into locked validation and training sets.

    Validation set targets:
    - At least min_pos confirmed positives
    - At least min_neg confirmed negatives
    - Include borderline (uncertain) samples
    - Include high lexical false positives
    - Balance topics as much as possible
    - Mark split = "validation"

    Remaining labeled samples go to training.
    """
    import random
    rng = random.Random(seed)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load labeled data
    pf = pq.ParquetFile(str(labeled_parquet))
    table = pf.read()

    records = []
    for i in range(table.num_rows):
        rec = {}
        for col_name in table.schema.names:
            rec[col_name] = table.column(col_name)[i].as_py()
        records.append(rec)

    if not records:
        return {"validation": 0, "train": 0}

    # Filter to confirmed labels only
    confirmed = [r for r in records if r.get("label_is_cyber", "").strip()]
    if not confirmed:
        logger.warning("No confirmed labels found")
        return {"validation": 0, "train": 0, "confirmed": 0}

    positives = [r for r in confirmed if r["label_is_cyber"].strip().lower() == "yes"]
    negatives = [r for r in confirmed if r["label_is_cyber"].strip().lower() == "no"]
    uncertain = [r for r in confirmed if r["label_is_cyber"].strip().lower() == "uncertain"]

    logger.info(f"Confirmed: {len(confirmed)}, positives={len(positives)}, negatives={len(negatives)}, uncertain={len(uncertain)}")

    # Select validation samples
    val_records = []

    # Positive samples - balanced by topic
    pos_by_topic = {}
    for r in positives:
        topic = r.get("label_topic", "") or r.get("topic", "general_cybersecurity")
        pos_by_topic.setdefault(topic, []).append(r)

    target_pos_per_topic = max(1, min_pos // max(len(pos_by_topic), 1))
    for topic, recs in pos_by_topic.items():
        rng.shuffle(recs)
        val_records.extend(recs[:target_pos_per_topic])

    # Negative samples
    rng.shuffle(negatives)
    val_records.extend(negatives[:min_neg])

    # Borderline samples
    rng.shuffle(uncertain)
    val_records.extend(uncertain[:min(100, len(uncertain))])

    # High lexical false positives in negatives
    high_lex_fp = [r for r in negatives if int(r.get("lexical_cyber_score") or 0) >= 5]
    rng.shuffle(high_lex_fp)
    val_records.extend(high_lex_fp[:min(100, len(high_lex_fp))])

    # Dedup validation
    val_ids = set()
    deduped_val = []
    for r in val_records:
        rid = r.get("doc_id", "")
        if rid and rid not in val_ids:
            val_ids.add(rid)
            r["split"] = "validation"
            deduped_val.append(r)

    # Training = remaining confirmed
    train_records = []
    for r in confirmed:
        rid = r.get("doc_id", "")
        if rid not in val_ids:
            r["split"] = "train"
            train_records.append(r)

    # Write validation parquet
    val_path = output_dir / "nemotron_native_validation.parquet"
    write_parquet_shard(deduped_val, val_path)

    # Write training parquet
    train_path = output_dir / "nemotron_train_round1.parquet"
    write_parquet_shard(train_records, train_path)

    return {
        "validation": len(deduped_val),
        "train": len(train_records),
        "confirmed": len(confirmed),
        "positives": len(positives),
        "negatives": len(negatives),
        "uncertain": len(uncertain),
    }
