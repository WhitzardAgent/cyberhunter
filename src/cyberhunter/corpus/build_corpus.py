"""Build final corpus splits from scored and filtered data."""

import json
import logging
from pathlib import Path
from typing import Any

from cyberhunter.config import RootConfig, ThresholdProfilesConfig
from cyberhunter.ingest.shard_writer import write_parquet_shard

logger = logging.getLogger("cyberhunter")


def build_corpus(
    records: list[dict[str, Any]],
    profiles: ThresholdProfilesConfig,
    output_root: Path,
    shard_size: int = 100000,
) -> dict[str, int]:
    """Build corpus splits based on threshold profiles.

    Returns dict of {profile_name: doc_count}.
    """
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    # Sort records by cyber_score descending for deterministic assignment
    records_sorted = sorted(records, key=lambda r: r.get("cyber_score", 0.0), reverse=True)

    # Assign each record to its best-matching profile
    profile_records: dict[str, list[dict[str, Any]]] = {
        "high_precision": [],
        "balanced": [],
        "full_coverage": [],
        "rejected": [],
    }

    for rec in records_sorted:
        score = rec.get("cyber_score", 0.0)

        if score >= profiles.high_precision.cyber_score_min:
            rec["accepted_split"] = "high_precision"
            profile_records["high_precision"].append(rec)
        elif score >= profiles.balanced.cyber_score_min:
            rec["accepted_split"] = "balanced"
            profile_records["balanced"].append(rec)
        elif score >= profiles.full_coverage.cyber_score_min:
            rec["accepted_split"] = "full_coverage"
            profile_records["full_coverage"].append(rec)
        else:
            rec["accepted_split"] = "rejected"
            profile_records["rejected"].append(rec)

    # Write each profile
    for profile_name, recs in profile_records.items():
        if not recs:
            counts[profile_name] = 0
            continue

        profile_dir = output_root / profile_name
        profile_dir.mkdir(parents=True, exist_ok=True)

        # Write in shards
        for i in range(0, len(recs), shard_size):
            shard = recs[i : i + shard_size]
            shard_idx = i // shard_size
            shard_path = profile_dir / f"shard_{shard_idx:04d}.parquet"
            write_parquet_shard(shard, shard_path)

        counts[profile_name] = len(recs)

        # Write manifest
        manifest = {
            "profile": profile_name,
            "doc_count": len(recs),
            "threshold": str(getattr(profiles, profile_name, profiles.full_coverage).cyber_score_min),
            "shards": [f"shard_{j:04d}.parquet" for j in range((len(recs) + shard_size - 1) // shard_size)],
        }
        with open(profile_dir / "manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)

    logger.info(f"Corpus built: {counts}")
    return counts
