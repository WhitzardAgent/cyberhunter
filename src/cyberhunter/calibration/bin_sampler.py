"""Score-bin calibration sampling."""

import logging
import random
from pathlib import Path
from typing import Any

from cyberhunter.config import CalibrationConfig
from cyberhunter.ingest.shard_writer import write_parquet_shard

logger = logging.getLogger("cyberhunter")


def sample_bins(
    scored_records: list[dict[str, Any]],
    cfg: CalibrationConfig | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample documents from each score bin for calibration review."""
    cfg = cfg or CalibrationConfig()
    rng = random.Random(seed)
    bins = cfg.score_bins
    per_bin = cfg.per_bin

    # Assign records to bins
    bin_records: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(bins))}
    for rec in scored_records:
        score = rec.get("cyber_score", 0.0)
        for i, (lo, hi) in enumerate(bins):
            if lo <= score < hi or (i == len(bins) - 1 and score >= lo):
                bin_records[i].append(rec)
                break

    # Sample from each bin
    samples = []
    for i, (lo, hi) in enumerate(bins):
        records_in_bin = bin_records[i]
        n = min(per_bin, len(records_in_bin))
        sampled = rng.sample(records_in_bin, n) if n > 0 else []
        for rec in sampled:
            rec_copy = dict(rec)
            rec_copy["bin"] = f"[{lo:.2f},{hi:.2f})"
            rec_copy["text_preview"] = rec.get("text", "")[:300]
            samples.append(rec_copy)

    logger.info(f"Sampled {len(samples)} records across {len(bins)} bins")
    return samples


def write_calibration_csv(
    samples: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Write calibration samples as a review CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    import csv

    columns = [
        "bin", "cyber_score", "topic", "url", "domain",
        "text_preview", "label_is_cyber", "label_cpt_worthy",
        "label_topic", "reviewer_notes",
    ]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for sample in samples:
            row = {col: sample.get(col, "") for col in columns}
            writer.writerow(row)

    logger.info(f"Wrote {len(samples)} calibration samples to {out_path}")
