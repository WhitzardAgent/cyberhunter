"""Generate CPT-worthiness evaluation report.

Analyzes scored data to produce a markdown report with:
- CPT-worthy score distribution across cyber_score bins
- Topic-level CPT-worthy precision breakdown
- Examples from each quality tier
- Token estimates by split
"""

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from cyberhunter.classifiers.cpt_worthiness import TECHNICAL_TOPICS, AWARENESS_TOPICS

logger = logging.getLogger("cyberhunter")


def _load_records(scored_dir: Path, shard_prefix: str | None = None, max_records: int = 0) -> list[dict]:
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
                    if max_records and len(records) >= max_records:
                        return records
        except Exception as e:
            logger.warning(f"Failed to read {fpath}: {e}")
    return records


def _pct(n: int, total: int) -> str:
    return f"{n/total*100:.1f}%" if total > 0 else "0%"


def generate_cpt_worthy_report(
    scored_dir: Path,
    output_path: Path,
    shard_prefix: str | None = None,
) -> dict[str, Any]:
    """Generate CPT-worthiness evaluation report."""
    records = _load_records(scored_dir, shard_prefix)
    if not records:
        return {"error": "no scored records found"}

    has_cpt = any(r.get("cpt_worthy_score") is not None and r.get("cpt_worthy_score", 0) > 0 for r in records[:100])
    if not has_cpt:
        return {"error": "no CPT-worthy scores found"}

    total = len(records)

    # Cyber score bins
    cyber_bins = [
        (0.93, ">=0.93"),
        (0.85, "0.85-0.93"),
        (0.70, "0.70-0.85"),
        (0.50, "0.50-0.70"),
        (0.0, "<0.50"),
    ]

    # CPT-worthy label distribution
    cpt_labels = Counter(r.get("cpt_worthy_label", "unknown") for r in records)

    # CPT-worthy by cyber_score bin
    bin_stats: dict[str, dict] = {}
    for threshold, label in cyber_bins:
        bin_records = [r for r in records if (r.get("cyber_score", 0) or 0) >= threshold]
        if label != ">=0.93":
            upper = cyber_bins[[b[1] for b in cyber_bins].index(label) - 1][0]
            bin_records = [r for r in bin_records if (r.get("cyber_score", 0) or 0) < upper]

        if not bin_records:
            bin_stats[label] = {"count": 0}
            continue

        cpt_scores = [r.get("cpt_worthy_score", 0) or 0 for r in bin_records]
        cpt_high = sum(1 for s in cpt_scores if s >= 0.75)
        cpt_med = sum(1 for s in cpt_scores if 0.50 <= s < 0.75)
        cpt_low = sum(1 for s in cpt_scores if 0.25 <= s < 0.50)
        cpt_reject = sum(1 for s in cpt_scores if s < 0.25)

        bin_stats[label] = {
            "count": len(bin_records),
            "cpt_high": cpt_high,
            "cpt_medium": cpt_med,
            "cpt_low": cpt_low,
            "cpt_reject": cpt_reject,
            "cpt_high_pct": round(cpt_high / len(bin_records) * 100, 1),
            "cpt_median": round(float(np.median(cpt_scores)), 3),
        }

    # Topic-level CPT-worthy breakdown
    topic_cpt: dict[str, dict] = {}
    for topic in TECHNICAL_TOPICS | AWARENESS_TOPICS:
        topic_records = [r for r in records if r.get("topic") == topic]
        if not topic_records:
            continue
        cpt_scores = [r.get("cpt_worthy_score", 0) or 0 for r in topic_records]
        cpt_high = sum(1 for s in cpt_scores if s >= 0.75)
        topic_cpt[topic] = {
            "count": len(topic_records),
            "cpt_high": cpt_high,
            "cpt_high_pct": round(cpt_high / len(topic_records) * 100, 1),
            "cpt_median": round(float(np.median(cpt_scores)), 3),
        }

    # Examples from each CPT-worthy tier
    examples: dict[str, list[dict]] = {"high": [], "medium": [], "low": [], "reject": []}
    for r in records:
        cpt_label = r.get("cpt_worthy_label", "") or ""
        if cpt_label in examples and len(examples[cpt_label]) < 3:
            examples[cpt_label].append({
                "doc_id": r.get("doc_id", "")[:40],
                "cyber_score": round(r.get("cyber_score", 0) or 0, 3),
                "cpt_worthy_score": round(r.get("cpt_worthy_score", 0) or 0, 3),
                "topic": r.get("topic", ""),
                "text_preview": (r.get("text", "") or "")[:200],
            })

    # Token estimates by split
    split_tokens: dict[str, int] = {}
    split_counts: dict[str, int] = {}
    for r in records:
        cyber = r.get("cyber_score", 0) or 0
        cpt = r.get("cpt_worthy_score", 0) or 0
        topic = r.get("topic", "") or ""
        chars = r.get("char_count", 0) or 0
        tokens = max(1, chars // 4)

        if cyber >= 0.93 and cpt >= 0.75 and topic in TECHNICAL_TOPICS:
            split = "technical_high_precision_cpt"
        elif cyber >= 0.85 and cpt >= 0.60 and (topic in TECHNICAL_TOPICS or cyber >= 0.93):
            split = "balanced_technical_cpt"
        elif cyber >= 0.70 and (cpt < 0.60 or topic in AWARENESS_TOPICS):
            split = "general_cyber_awareness"
        elif cyber >= 0.50:
            split = "review_candidates"
        else:
            split = "rejected"

        split_tokens[split] = split_tokens.get(split, 0) + tokens
        split_counts[split] = split_counts.get(split, 0) + 1

    # Write markdown report
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write("# CPT-Worthiness Evaluation Report\n\n")
        f.write(f"**Total scored records**: {total:,}\n\n")

        # Label distribution
        f.write("## CPT-Worthy Label Distribution\n\n")
        f.write("| Label | Count | Percentage |\n")
        f.write("|-------|-------|------------|\n")
        for label in ["high", "medium", "low", "reject"]:
            count = cpt_labels.get(label, 0)
            f.write(f"| {label} | {count:,} | {_pct(count, total)} |\n")
        f.write("\n")

        # By cyber_score bin
        f.write("## CPT-Worthy by Cyber Score Bin\n\n")
        f.write("| Cyber Score | Count | High (>=0.75) | Medium | Low | Reject | CPT Median |\n")
        f.write("|-------------|-------|---------------|--------|-----|--------|------------|\n")
        for _, label in cyber_bins:
            s = bin_stats.get(label, {})
            if s.get("count", 0) == 0:
                continue
            f.write(f"| {label} | {s['count']:,} | {s.get('cpt_high', 0):,} ({s.get('cpt_high_pct', 0)}%) "
                    f"| {s.get('cpt_medium', 0):,} | {s.get('cpt_low', 0):,} | {s.get('cpt_reject', 0):,} "
                    f"| {s.get('cpt_median', 0):.3f} |\n")
        f.write("\n")

        # Topic breakdown
        f.write("## Topic-Level CPT-Worthy Breakdown\n\n")
        f.write("| Topic | Count | CPT-High | CPT-High % | CPT Median |\n")
        f.write("|-------|-------|----------|------------|------------|\n")
        for topic in sorted(topic_cpt, key=lambda t: topic_cpt[t].get("cpt_high_pct", 0), reverse=True):
            s = topic_cpt[topic]
            f.write(f"| {topic} | {s['count']:,} | {s['cpt_high']:,} | {s['cpt_high_pct']}% | {s['cpt_median']:.3f} |\n")
        f.write("\n")

        # Token estimates
        f.write("## Token Estimates by Split\n\n")
        f.write("| Split | Docs | Tokens (est) | Tokens (M) |\n")
        f.write("|-------|------|-------------|------------|\n")
        for split in ["technical_high_precision_cpt", "balanced_technical_cpt",
                       "general_cyber_awareness", "review_candidates", "rejected"]:
            docs = split_counts.get(split, 0)
            toks = split_tokens.get(split, 0)
            f.write(f"| {split} | {docs:,} | {toks:,} | {toks/1e6:.1f}M |\n")
        f.write("\n")

        # Examples
        f.write("## Examples by CPT-Worthy Tier\n\n")
        for tier, items in examples.items():
            f.write(f"### {tier}\n\n")
            for item in items:
                f.write(f"- **{item['doc_id']}** (cyber={item['cyber_score']:.3f}, "
                        f"cpt={item['cpt_worthy_score']:.3f}, topic={item['topic']})\n")
                preview = item["text_preview"].replace("\n", " ").strip()
                f.write(f"  > {preview}...\n\n")
            if not items:
                f.write("_No examples_\n\n")

    logger.info(f"CPT-worthy report written to {output_path}")

    return {
        "total": total,
        "cpt_labels": dict(cpt_labels),
        "bin_stats": bin_stats,
        "topic_cpt": topic_cpt,
        "split_tokens": split_tokens,
        "split_counts": split_counts,
    }


def generate_production_extraction_report(
    final_dir: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Generate production candidate extraction report from final splits."""
    if not final_dir.exists():
        return {"error": f"final dir not found: {final_dir}"}

    splits_info: dict[str, dict] = {}
    total_docs = 0
    total_tokens = 0

    for split_dir in sorted(final_dir.iterdir()):
        if not split_dir.is_dir():
            continue
        manifest_path = split_dir / "manifest.json"
        if manifest_path.exists():
            with open(manifest_path) as f:
                manifest = json.load(f)
            splits_info[split_dir.name] = manifest
            total_docs += manifest.get("count", 0)
            total_tokens += manifest.get("tokens_est", 0)
        else:
            # Count from parquet
            count = 0
            for shard in split_dir.glob("*.parquet"):
                t = pq.read_table(str(shard))
                count += len(t)
            splits_info[split_dir.name] = {"count": count}

    # Write report
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write("# Production Candidate Extraction Report\n\n")
        f.write(f"**Total documents**: {total_docs:,}\n")
        f.write(f"**Total tokens (est)**: {total_tokens:,} ({total_tokens/1e9:.2f}B)\n\n")

        f.write("## Split Summary\n\n")
        f.write("| Split | Docs | Tokens (est) | Cyber Score Range | CPT-Worthy Range |\n")
        f.write("|-------|------|-------------|-------------------|------------------|\n")
        for name, info in splits_info.items():
            docs = info.get("count", 0)
            toks = info.get("tokens_est", 0)
            cyber_range = f"{info.get('score_min', 0):.3f}-{info.get('score_max', 0):.3f}" if info.get("score_min") else "-"
            cpt_range = f"{info.get('cpt_worthy_score_min', 0):.3f}-{info.get('cpt_worthy_score_max', 0):.3f}" if info.get("cpt_worthy_score_min") else "-"
            f.write(f"| {name} | {docs:,} | {toks:,} | {cyber_range} | {cpt_range} |\n")
        f.write("\n")

        # Topic distributions for each split
        for name, info in splits_info.items():
            topic_dist = info.get("topic_distribution", {})
            if not topic_dist or info.get("count", 0) == 0:
                continue
            f.write(f"### {name} — Topic Distribution\n\n")
            for topic, count in sorted(topic_dist.items(), key=lambda x: x[1], reverse=True)[:10]:
                pct = count / info["count"] * 100
                f.write(f"- {topic}: {count:,} ({pct:.1f}%)\n")
            f.write("\n")

        # CPT-ready summary
        cpt_docs = splits_info.get("technical_high_precision_cpt", {}).get("count", 0)
        cpt_tokens = splits_info.get("technical_high_precision_cpt", {}).get("tokens_est", 0)
        balanced_docs = splits_info.get("balanced_technical_cpt", {}).get("count", 0)
        balanced_tokens = splits_info.get("balanced_technical_cpt", {}).get("tokens_est", 0)

        f.write("## CPT-Ready Summary\n\n")
        f.write(f"- **technical_high_precision_cpt**: {cpt_docs:,} docs, {cpt_tokens:,} tokens ({cpt_tokens/1e6:.1f}M)\n")
        f.write(f"- **balanced_technical_cpt**: {balanced_docs:,} docs, {balanced_tokens:,} tokens ({balanced_tokens/1e6:.1f}M)\n")
        f.write(f"- **Combined CPT-usable**: {cpt_docs + balanced_docs:,} docs, {cpt_tokens + balanced_tokens:,} tokens ({(cpt_tokens + balanced_tokens)/1e6:.1f}M)\n")

    logger.info(f"Production extraction report written to {output_path}")

    return {
        "total_docs": total_docs,
        "total_tokens": total_tokens,
        "splits": splits_info,
    }
