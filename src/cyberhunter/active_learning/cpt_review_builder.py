"""Build stratified review set for CPT-worthiness evaluation.

Samples documents across score/CPT bins for human review to validate
the CPT-worthiness scoring pipeline.
"""

import json
import logging
import random
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from cyberhunter.classifiers.cpt_worthiness import TECHNICAL_TOPICS, AWARENESS_TOPICS

logger = logging.getLogger("cyberhunter")


def _load_scored_records_streaming(scored_dir: Path, shard_prefix: str | None = None) -> list[dict]:
    """Load scored records from parquet shards with optional prefix filter."""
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


def _truncate_for_review(text: str, max_chars: int = 500) -> str:
    """Truncate text for human review display."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "..."


def build_cpt_review_set(
    scored_dir: Path,
    shard_prefix: str | None = None,
    n_per_bin: int = 20,
    seed: int = 42,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Build stratified CPT-worthy review set.

    Bins:
    - high_cyber_high_cpt: cyber>=0.93, cpt>=0.75 (likely good)
    - high_cyber_low_cpt: cyber>=0.93, cpt<0.25 (likely shallow)
    - medium_cyber_borderline_cpt: cyber 0.85-0.93, cpt 0.25-0.60
    - topic_balanced: technical vs awareness topics at medium cyber_score
    - awareness_false_positive: awareness topic but cyber>=0.85
    - hard_negatives: cyber 0.50-0.70, lexical matched but low cpt
    """
    rng = random.Random(seed)

    records = _load_scored_records_streaming(scored_dir, shard_prefix)
    if not records:
        return {"error": "no scored records found"}

    # Check for CPT-worthy scores
    has_cpt = any(r.get("cpt_worthy_score") is not None and r.get("cpt_worthy_score", 0) > 0 for r in records[:100])
    if not has_cpt:
        return {"error": "no CPT-worthy scores found in scored data. Run score-nemotron with --enable-cpt-worthy-filter first."}

    logger.info(f"Loaded {len(records)} records for CPT review set construction")

    # Bin definitions
    bins: dict[str, list[dict]] = {
        "high_cyber_high_cpt": [],
        "high_cyber_low_cpt": [],
        "medium_cyber_borderline_cpt": [],
        "topic_balanced_technical": [],
        "topic_balanced_awareness": [],
        "awareness_false_positive": [],
        "hard_negatives": [],
    }

    for r in records:
        cyber = r.get("cyber_score", 0.0) or 0.0
        cpt = r.get("cpt_worthy_score", 0.0) or 0.0
        topic = r.get("topic", "") or ""

        if cyber >= 0.93 and cpt >= 0.75:
            bins["high_cyber_high_cpt"].append(r)
        elif cyber >= 0.93 and cpt < 0.25:
            bins["high_cyber_low_cpt"].append(r)
        elif 0.85 <= cyber < 0.93 and 0.25 <= cpt < 0.60:
            bins["medium_cyber_borderline_cpt"].append(r)

        # Topic-balanced: medium cyber_score range
        if 0.70 <= cyber < 0.93:
            if topic in TECHNICAL_TOPICS:
                bins["topic_balanced_technical"].append(r)
            elif topic in AWARENESS_TOPICS:
                bins["topic_balanced_awareness"].append(r)

        # Awareness false positives
        if topic in AWARENESS_TOPICS and cyber >= 0.85:
            bins["awareness_false_positive"].append(r)

        # Hard negatives
        if 0.50 <= cyber < 0.70 and cpt < 0.25:
            bins["hard_negatives"].append(r)

    # Sample from each bin
    review_items: dict[str, list[dict]] = {}
    total = 0

    for bin_name, bin_records in bins.items():
        rng.shuffle(bin_records)
        sampled = bin_records[:n_per_bin]
        if not sampled:
            continue

        # Create review items with truncated text
        items = []
        for r in sampled:
            items.append({
                "doc_id": r.get("doc_id", ""),
                "cyber_score": round(r.get("cyber_score", 0.0) or 0.0, 4),
                "cpt_worthy_score": round(r.get("cpt_worthy_score", 0.0) or 0.0, 4),
                "cpt_worthy_label": r.get("cpt_worthy_label", "") or "",
                "topic": r.get("topic", "") or "",
                "source_subset": r.get("source_subset", "") or "",
                "text_preview": _truncate_for_review(r.get("text", ""), 500),
                "review_label": "",
            })
        review_items[bin_name] = items
        total += len(items)
        logger.info(f"Bin {bin_name}: {len(bin_records)} candidates, sampled {len(items)}")

    # Write output
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump({
                "bins": review_items,
                "total_samples": total,
                "n_per_bin": n_per_bin,
                "seed": seed,
            }, f, indent=2, ensure_ascii=False)
        logger.info(f"Review set written to {output_path}")

    return {
        "bins": review_items,
        "total_samples": total,
    }
