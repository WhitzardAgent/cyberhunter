"""Import labeled review set and validate."""

import csv
import logging
from pathlib import Path
from typing import Any

from cyberhunter.ingest.shard_writer import write_parquet_shard

logger = logging.getLogger("cyberhunter")

ALLOWED_IS_CYBER = {"yes", "no", "uncertain", ""}
ALLOWED_CPT_WORTHY = {"yes", "no", "uncertain", ""}
ALLOWED_FP_TYPES = {
    "social_security", "food_security", "financial_security", "physical_safety",
    "generic_policy", "privacy_policy", "marketing", "generic_software_docs",
    "navigation", "seo_spam", "casual_mention", "not_fp", "unknown", "",
}
ALLOWED_QUALITY = {"1", "2", "3", "4", "5", ""}


def import_labels(
    csv_path: Path,
    output_parquet: Path,
) -> dict[str, Any]:
    """Import labeled CSV, validate, dedup, write parquet."""
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        for row in reader:
            rows.append(row)

    if not rows:
        return {"imported": 0, "errors": 0}

    # Validate required columns
    required = {"doc_id", "cyber_score", "text_preview"}
    label_cols = {"label_is_cyber", "label_cpt_worthy", "label_topic",
                  "label_quality", "label_false_positive_type", "label_reason"}
    missing = (required | label_cols) - set(columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Validate and dedup
    seen_ids = set()
    valid_rows = []
    errors = 0

    for row in rows:
        doc_id = row.get("doc_id", "")
        if doc_id in seen_ids:
            continue
        seen_ids.add(doc_id)

        # Validate label values
        is_cyber = row.get("label_is_cyber", "").strip().lower()
        if is_cyber not in ALLOWED_IS_CYBER:
            errors += 1
            continue

        cpt_worthy = row.get("label_cpt_worthy", "").strip().lower()
        if cpt_worthy not in ALLOWED_CPT_WORTHY:
            errors += 1
            continue

        fp_type = row.get("label_false_positive_type", "").strip().lower()
        if fp_type not in ALLOWED_FP_TYPES:
            errors += 1
            continue

        quality = row.get("label_quality", "").strip()
        if quality not in ALLOWED_QUALITY:
            errors += 1
            continue

        valid_rows.append(row)

    # Write parquet
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    write_parquet_shard(valid_rows, output_parquet)

    # Stats
    labeled = sum(1 for r in valid_rows if r.get("label_is_cyber", "").strip())
    is_cyber_yes = sum(1 for r in valid_rows if r.get("label_is_cyber", "").strip().lower() == "yes")
    is_cyber_no = sum(1 for r in valid_rows if r.get("label_is_cyber", "").strip().lower() == "no")

    return {
        "imported": len(valid_rows),
        "labeled": labeled,
        "is_cyber_yes": is_cyber_yes,
        "is_cyber_no": is_cyber_no,
        "errors": errors,
        "output": str(output_parquet),
    }
