"""Gold-label calibration report and threshold generation."""

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

logger = logging.getLogger("cyberhunter")


def _load_labeled_parquet(path: Path) -> list[dict]:
    """Load labeled parquet into list of dicts."""
    records = []
    pf = pq.ParquetFile(str(path))
    for batch in pf.iter_batches(batch_size=8192):
        for i in range(batch.num_rows):
            rec = {}
            for col_name in batch.schema.names:
                rec[col_name] = batch.column(col_name)[i].as_py()
            records.append(rec)
    return records


def generate_gold_calibration_report(
    labeled_parquet: Path,
    output_report: Path,
) -> dict[str, Any]:
    """Generate gold-label calibration report.

    Reports precision by score bin, source_subset, topic.
    Recommends thresholds for high_precision_cpt, balanced_cpt, broad_candidates, review_candidates.
    """
    records = _load_labeled_parquet(labeled_parquet)
    if not records:
        return {"error": "no labeled data"}

    # Filter to rows with labels
    labeled = [r for r in records if r.get("label_is_cyber", "").strip()]
    if len(labeled) < 10:
        return {"error": f"only {len(labeled)} labeled rows"}

    output_report.parent.mkdir(parents=True, exist_ok=True)

    # Build arrays (ensure float type for scores)
    scores = np.array([float(r.get("cyber_score", 0.0) or 0) for r in labeled], dtype=np.float64)
    is_cyber = np.array([1 if r.get("label_is_cyber", "").strip().lower() == "yes" else 0 for r in labeled])
    is_cpt = np.array([1 if r.get("label_cpt_worthy", "").strip().lower() == "yes" else 0 for r in labeled])
    subsets = [r.get("source_subset", "unknown") for r in labeled]
    topics = [r.get("label_topic", "") or r.get("topic", "") for r in labeled]
    qualities = [int(r.get("label_quality", "0") or "0") for r in labeled]
    noise_types = [r.get("label_noise_type", "") for r in labeled]

    total_pos = int(is_cyber.sum())
    total_neg = int((is_cyber == 0).sum())
    total_cpt = int(is_cpt.sum())

    # === Precision by score bin ===
    score_bins = [
        (">=0.93", 0.93, 1.01),
        ("0.85-0.93", 0.85, 0.93),
        ("0.70-0.85", 0.70, 0.85),
        ("0.50-0.70", 0.50, 0.70),
        ("<0.50", 0.0, 0.50),
    ]

    bin_results = []
    for name, lo, hi in score_bins:
        mask = (scores >= lo) & (scores < hi)
        n = int(mask.sum())
        if n == 0:
            bin_results.append({"bin": name, "n": 0, "cyber_prec": 0, "cpt_prec": 0})
            continue
        cyber_prec = float(is_cyber[mask].mean())
        cpt_prec = float(is_cpt[mask].mean())
        bin_results.append({
            "bin": name,
            "n": n,
            "cyber_prec": round(cyber_prec, 3),
            "cpt_prec": round(cpt_prec, 3),
            "cyber_count": int(is_cyber[mask].sum()),
            "cpt_count": int(is_cpt[mask].sum()),
        })

    # === Precision by source_subset ===
    subset_results = []
    for subset in sorted(set(subsets)):
        mask = np.array([s == subset for s in subsets])
        n = int(mask.sum())
        if n == 0:
            continue
        cyber_prec = float(is_cyber[mask].mean())
        cpt_prec = float(is_cpt[mask].mean())
        subset_results.append({
            "subset": subset,
            "n": n,
            "cyber_prec": round(cyber_prec, 3),
            "cpt_prec": round(cpt_prec, 3),
        })

    # === Precision by topic ===
    topic_results = []
    for topic in sorted(set(topics)):
        if not topic:
            continue
        mask = np.array([t == topic for t in topics])
        n = int(mask.sum())
        if n == 0:
            continue
        cyber_prec = float(is_cyber[mask].mean())
        cpt_prec = float(is_cpt[mask].mean())
        topic_results.append({
            "topic": topic,
            "n": n,
            "cyber_prec": round(cyber_prec, 3),
            "cpt_prec": round(cpt_prec, 3),
        })

    # === Quality distribution ===
    quality_dist = Counter(qualities)

    # === False positive analysis ===
    fp_mask = (is_cyber == 0) & (scores >= 0.70)
    fp_noise = Counter(noise_types[i] for i in range(len(labeled)) if fp_mask[i])
    fp_examples = [labeled[i] for i in range(len(labeled)) if fp_mask[i]][:10]

    # === False negative analysis ===
    fn_mask = (is_cyber == 1) & (scores < 0.50)
    fn_examples = [labeled[i] for i in range(len(labeled)) if fn_mask[i]][:10]

    # === Accepted high-quality examples ===
    hq_mask = (is_cyber == 1) & (is_cpt == 1) & (scores >= 0.93)
    hq_examples = [labeled[i] for i in range(len(labeled)) if hq_mask[i]][:10]

    # === Threshold calibration ===
    # Use score-bin precision to recommend practical thresholds.
    # Since CPT-worthy precision is low across all bins, we calibrate
    # based on cyber precision and report CPT-worthy precision at each level.

    def _find_threshold_for_precision(target: float, arr: np.ndarray) -> float:
        for t in np.arange(0.99, 0.0, -0.01):
            mask = scores >= t
            if mask.sum() >= 10:
                prec = float(arr[mask].mean())
                if prec >= target:
                    return round(float(t), 2)
        # If no threshold achieves target, return the one with highest precision
        best_t = 0.99
        best_prec = 0.0
        for t in np.arange(0.99, 0.0, -0.01):
            mask = scores >= t
            if mask.sum() >= 5:
                prec = float(arr[mask].mean())
                if prec > best_prec:
                    best_prec = prec
                    best_t = t
        return round(float(best_t), 2)

    high_prec_t = _find_threshold_for_precision(0.95, is_cyber)
    balanced_t = _find_threshold_for_precision(0.85, is_cyber)
    broad_t = _find_threshold_for_precision(0.70, is_cyber)

    high_prec_cpt_t = _find_threshold_for_precision(0.90, is_cpt)
    balanced_cpt_t = _find_threshold_for_precision(0.80, is_cpt)

    # Subset-specific thresholds
    subset_thresholds = {}
    for subset in sorted(set(subsets)):
        mask = np.array([s == subset for s in subsets])
        sub_scores = scores[mask]
        sub_cyber = is_cyber[mask]
        if mask.sum() < 20:
            continue

        def _sub_find(target: float, arr: np.ndarray = sub_cyber) -> float:
            for t in np.arange(0.99, 0.0, -0.01):
                m = sub_scores >= t
                if m.sum() >= 5:
                    prec = float(arr[m].mean())
                    if prec >= target:
                        return round(float(t), 2)
            best_t, best_p = 0.99, 0.0
            for t in np.arange(0.99, 0.0, -0.01):
                m = sub_scores >= t
                if m.sum() >= 5:
                    p = float(arr[m].mean())
                    if p > best_p:
                        best_p, best_t = p, t
            return round(float(best_t), 2)

        subset_thresholds[subset] = {
            "high_precision_cpt": _sub_find(0.95),
            "balanced_cpt": _sub_find(0.85),
        }

    # === Write report ===
    report_lines = [
        "# Gold-Label Calibration Report\n",
        f"**Date**: {__import__('datetime').date.today()}",
        f"**Labeled samples**: {len(labeled)}",
        f"**Cyber-positive**: {total_pos} ({total_pos/len(labeled)*100:.1f}%)",
        f"**Cyber-negative**: {total_neg} ({total_neg/len(labeled)*100:.1f}%)",
        f"**CPT-worthy**: {total_cpt} ({total_cpt/len(labeled)*100:.1f}%)\n",
        "## Precision by Score Bin\n",
        "| Bin | N | Cyber Prec | CPT-worthy Prec |",
        "|-----|---|-----------|----------------|",
    ]
    for b in bin_results:
        report_lines.append(
            f"| {b['bin']} | {b['n']} | {b.get('cyber_prec', 0):.1%} | {b.get('cpt_prec', 0):.1%} |"
        )

    report_lines.extend([
        "\n## Precision by Source Subset\n",
        "| Subset | N | Cyber Prec | CPT-worthy Prec |",
        "|--------|---|-----------|----------------|",
    ])
    for s in subset_results:
        report_lines.append(
            f"| {s['subset']} | {s['n']} | {s['cyber_prec']:.1%} | {s['cpt_prec']:.1%} |"
        )

    report_lines.extend([
        "\n## Precision by Topic\n",
        "| Topic | N | Cyber Prec | CPT-worthy Prec |",
        "|-------|---|-----------|----------------|",
    ])
    for t in topic_results:
        report_lines.append(
            f"| {t['topic']} | {t['n']} | {t['cyber_prec']:.1%} | {t['cpt_prec']:.1%} |"
        )

    report_lines.extend([
        "\n## Label Quality Distribution\n",
    ])
    for q in sorted(quality_dist.keys()):
        if q > 0:
            bar = "#" * quality_dist[q]
            report_lines.append(f"- Quality {q}: {quality_dist[q]} {bar}")

    report_lines.extend([
        "\n## False Positive Noise Types (score >= 0.70, not cyber)\n",
    ])
    for noise_type, count in fp_noise.most_common():
        report_lines.append(f"- {noise_type}: {count}")

    if fp_examples:
        report_lines.append("\n### High-Score False Positive Examples\n")
        for ex in fp_examples[:5]:
            preview = (ex.get("text_preview", "") or "")[:200]
            report_lines.append(f"- score={float(ex.get('cyber_score', 0) or 0):.3f}, noise={ex.get('label_noise_type', '')}: {preview}...")

    if fn_examples:
        report_lines.append("\n### False Negative Examples (cyber but score < 0.50)\n")
        for ex in fn_examples[:5]:
            preview = (ex.get("text_preview", "") or "")[:200]
            report_lines.append(f"- score={float(ex.get('cyber_score', 0) or 0):.3f}: {preview}...")

    if hq_examples:
        report_lines.append("\n### Accepted High-Quality Examples (cyber + CPT-worthy + score >= 0.93)\n")
        for ex in hq_examples[:5]:
            preview = (ex.get("text_preview", "") or "")[:200]
            report_lines.append(f"- topic={ex.get('label_topic', '')}: {preview}...")

    report_lines.extend([
        "\n## Recommended Thresholds\n",
        f"| Profile | Threshold (Cyber Prec) | Threshold (CPT-worthy) |",
        f"|---------|----------------------|----------------------|",
        f"| high_precision_cpt | {high_prec_t} (>=95% cyber) | {high_prec_cpt_t} (>=90% CPT) |",
        f"| balanced_cpt | {balanced_t} (>=85% cyber) | {balanced_cpt_t} (>=80% CPT) |",
        f"| broad_candidates | {broad_t} (>=70% cyber) | - |",
        f"| review_candidates | 0.50-{broad_t} | - |",
    ])

    if subset_thresholds:
        report_lines.append("\n### Subset-Specific Thresholds\n")
        report_lines.append("| Subset | high_precision_cpt | balanced_cpt |")
        report_lines.append("|--------|-------------------|-------------|")
        for subset, thresh in subset_thresholds.items():
            report_lines.append(f"| {subset} | {thresh['high_precision_cpt']} | {thresh['balanced_cpt']} |")

    report_text = "\n".join(report_lines)
    with open(output_report, "w") as f:
        f.write(report_text)

    logger.info(f"Gold calibration report written to {output_report}")

    return {
        "total_labeled": len(labeled),
        "cyber_pos": total_pos,
        "cpt_worthy": total_cpt,
        "by_bin": bin_results,
        "by_subset": subset_results,
        "by_topic": topic_results,
        "thresholds": {
            "high_precision_cpt": high_prec_cpt_t,
            "balanced_cpt": balanced_cpt_t,
            "broad_candidates": broad_t,
            "review_low": 0.50,
            "review_high": broad_t,
        },
        "subset_thresholds": subset_thresholds,
    }


def write_gold_thresholds(
    labeled_parquet: Path,
    output_yaml: Path,
) -> dict[str, Any]:
    """Generate and write calibrated threshold config from gold labels."""
    import yaml

    records = _load_labeled_parquet(labeled_parquet)
    labeled = [r for r in records if r.get("label_is_cyber", "").strip()]
    if len(labeled) < 20:
        return {"error": "insufficient labeled data for threshold calibration"}

    scores = np.array([float(r.get("cyber_score", 0.0) or 0) for r in labeled], dtype=np.float64)
    is_cyber = np.array([1 if r.get("label_is_cyber", "").strip().lower() == "yes" else 0 for r in labeled])
    is_cpt = np.array([1 if r.get("label_cpt_worthy", "").strip().lower() == "yes" else 0 for r in labeled])
    subsets = [r.get("source_subset", "unknown") for r in labeled]

    def _find_prec(target: float, arr: np.ndarray) -> float:
        for t in np.arange(0.99, 0.0, -0.01):
            mask = scores >= t
            if mask.sum() >= 10:
                prec = float(arr[mask].mean())
                if prec >= target:
                    return round(float(t), 2)
        return round(float(scores.max()), 2)

    # Global thresholds
    default = {
        "high_precision_cpt": _find_prec(0.90, is_cpt),
        "balanced_cpt": _find_prec(0.80, is_cpt),
        "broad_candidates": _find_prec(0.70, is_cyber),
        "review_candidates": {
            "low": 0.50,
            "high": _find_prec(0.70, is_cyber),
        },
    }

    # Subset-specific thresholds
    subset_thresh = {}
    for subset in sorted(set(subsets)):
        mask = np.array([s == subset for s in subsets])
        sub_scores = scores[mask]
        sub_cyber = is_cyber[mask]
        sub_cpt = is_cpt[mask]
        if mask.sum() < 20:
            continue

        def _sub_find(target: float, arr: np.ndarray) -> float:
            for t in np.arange(0.99, 0.0, -0.01):
                m = sub_scores >= t
                if m.sum() >= 5:
                    prec = float(arr[m].mean())
                    if prec >= target:
                        return round(float(t), 2)
            return round(float(sub_scores.max()), 2)

        subset_thresh[subset] = {
            "high_precision_cpt": _sub_find(0.90, sub_cpt),
            "balanced_cpt": _sub_find(0.80, sub_cpt),
        }

    config = {
        "thresholds": {
            "default": default,
            "source_subset": subset_thresh,
        },
    }

    output_yaml.parent.mkdir(parents=True, exist_ok=True)
    with open(output_yaml, "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    logger.info(f"Gold thresholds written to {output_yaml}")
    return config
