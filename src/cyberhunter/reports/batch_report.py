"""Batch extraction report generation."""

import json
import logging
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger("cyberhunter")


def write_batch_report(
    stats: dict[str, Any],
    out_path: Path,
) -> None:
    """Write the final batch extraction report as Markdown."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Batch Extraction Report\n"]
    lines.append(f"Generated: {datetime.now().isoformat()}\n")

    # Run info
    lines.append("## Run Information\n")
    lines.append(f"- Run name: {stats.get('run_name', 'N/A')}")
    lines.append(f"- Pipeline version: {stats.get('pipeline_version', 'cyberhunter_v1')}")
    lines.append(f"- Machine: 55 CPU, 500GB RAM")
    lines.append(f"- Commands run: {stats.get('commands', 'N/A')}")

    # Seed data
    lines.append("\n## Seed Data\n")
    lines.append(f"- Total seed docs loaded: {stats.get('total_seed_loaded', 0)}")
    lines.append(f"- Positive seed retained: {stats.get('positive_seed_retained', 0)}")
    lines.append(f"- Negative seed retained: {stats.get('negative_seed_retained', 0)}")

    # Classifier
    lines.append("\n## Classifier Metrics\n")
    clf = stats.get("classifier_metrics", {})
    for k in ("precision", "recall", "f1", "roc_auc", "pr_auc"):
        v = clf.get(k)
        if isinstance(v, (int, float)):
            lines.append(f"- {k}: {v:.4f}")
        else:
            lines.append(f"- {k}: {v}")

    # Scoring
    lines.append("\n## Scoring Statistics\n")
    lines.append(f"- Nemotron files scanned: {stats.get('nemotron_files_scanned', 0)}")
    lines.append(f"- Total docs scanned: {stats.get('total_docs_scanned', 0)}")
    lines.append(f"- Recall candidates: {stats.get('recall_candidates', 0)}")
    lines.append(f"- Scored docs: {stats.get('scored_docs', 0)}")
    lines.append(f"- Docs with detected secrets: {stats.get('docs_with_secrets', 0)}")

    # Corpus splits
    lines.append("\n## Corpus Splits\n")
    for profile in ("high_precision", "balanced", "full_coverage", "rejected"):
        count = stats.get(f"accepted_{profile}", 0)
        lines.append(f"- {profile}: {count}")

    # Token estimate
    lines.append(f"\n- Estimated accepted tokens: {stats.get('estimated_tokens', 0):,}")

    # Topic distribution
    topic_dist = stats.get("topic_distribution", {})
    if topic_dist:
        lines.append("\n## Topic Distribution\n")
        for topic, count in sorted(topic_dist.items(), key=lambda x: -x[1]):
            lines.append(f"- {topic}: {count}")

    # Top domains
    domains = stats.get("top_domains", {})
    if domains:
        lines.append("\n## Top Domains\n")
        for domain, count in list(sorted(domains.items(), key=lambda x: -x[1]))[:20]:
            lines.append(f"- {domain}: {count}")

    # Dedup
    lines.append("\n## Dedup Statistics\n")
    dedup_stats = stats.get("dedup_stats", {})
    for key, count in dedup_stats.items():
        lines.append(f"- {key}: {count} duplicates removed")

    # Quality filter
    lines.append(f"\n- Quality filter removed: {stats.get('quality_removed', 0)} docs")

    # Throughput
    lines.append("\n## Throughput\n")
    throughput = stats.get("throughput", {})
    for k, v in throughput.items():
        lines.append(f"- {k}: {v}")

    # Known limitations
    limitations = stats.get("limitations", [])
    if limitations:
        lines.append("\n## Known Limitations\n")
        for lim in limitations:
            lines.append(f"- {lim}")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Batch report written to {out_path}")
