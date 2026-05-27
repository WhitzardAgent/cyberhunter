"""Aggregate worker profiles into pipeline-level statistics."""

from __future__ import annotations

from typing import Any

import numpy as np

from cyberhunter.profiling.worker_profile import WorkerProfile, PipelineProfile

STAGE_NAMES = [
    "file_read", "text_extract", "recall_filter", "lexical_score",
    "classifier_score", "topic_classification", "cpt_worthiness",
    "secret_scan", "quality_filter", "parquet_write",
]


def _percentile(arr: list[float], p: float) -> float:
    if not arr:
        return 0.0
    return float(np.percentile(arr, p))


def aggregate_worker_profiles(profile: PipelineProfile) -> dict[str, Any]:
    """Compute aggregate statistics from worker profiles.

    Returns:
        Dict with cumulative times, percentiles, imbalance metrics,
        slowest workers, slowest files, and source subset stats.
    """
    workers = profile.worker_profiles
    if not workers:
        return {"error": "no worker profiles"}

    # Cumulative worker time per stage
    cumulative: dict[str, float] = {}
    for stage in STAGE_NAMES:
        cumulative[stage] = sum(getattr(w, f"{stage}_time", 0.0) for w in workers)
    total_cumulative = sum(cumulative.values())

    # Percentage of cumulative
    cumulative_pct: dict[str, float] = {}
    for stage, t in cumulative.items():
        cumulative_pct[stage] = (t / total_cumulative * 100) if total_cumulative > 0 else 0.0

    # Worker total times
    worker_totals = [w.total_worker_time for w in workers]
    worker_dps = [w.docs_per_sec for w in workers]

    # Percentiles
    total_pctls = {
        "min": min(worker_totals),
        "median": float(np.median(worker_totals)),
        "p90": _percentile(worker_totals, 90),
        "p95": _percentile(worker_totals, 95),
        "max": max(worker_totals),
    }

    dps_pctls = {
        "min": min(worker_dps),
        "median": float(np.median(worker_dps)),
        "p90": _percentile(worker_dps, 90),
        "p95": _percentile(worker_dps, 95),
        "max": max(worker_dps),
    }

    # Slowest workers
    slowest = sorted(workers, key=lambda w: w.total_worker_time, reverse=True)[:5]

    # Slowest files
    all_file_profiles: list[dict] = []
    for w in workers:
        all_file_profiles.extend(w.file_profiles)
    slowest_files = sorted(all_file_profiles, key=lambda f: f.get("total_time", 0), reverse=True)[:20]

    # Worker imbalance
    median_time = float(np.median(worker_totals))
    imbalance_ratio = max(worker_totals) / median_time if median_time > 0 else 0.0

    # Candidate funnel
    funnel = {
        "scanned": profile.total_docs_scanned,
        "recalled": profile.total_docs_recalled,
        "sent_to_classifier": profile.total_docs_sent_to_classifier,
        "scored": profile.total_docs_scored,
        "scored_ge_050": sum(w.docs_scored_ge_050 for w in workers),
        "scored_ge_070": sum(w.docs_scored_ge_070 for w in workers),
        "scored_ge_085": sum(w.docs_scored_ge_085 for w in workers),
        "scored_ge_093": sum(w.docs_scored_ge_093 for w in workers),
    }
    for key in ["recalled", "sent_to_classifier", "scored", "scored_ge_050", "scored_ge_070", "scored_ge_085", "scored_ge_093"]:
        rate_key = f"{key}_rate"
        funnel[rate_key] = funnel[key] / funnel["scanned"] if funnel["scanned"] > 0 else 0.0

    funnel["score_ge_093_per_million"] = funnel["scored_ge_093"] / funnel["scanned"] * 1e6 if funnel["scanned"] > 0 else 0.0
    funnel["score_ge_085_per_million"] = funnel["scored_ge_085"] / funnel["scanned"] * 1e6 if funnel["scanned"] > 0 else 0.0

    # Critical path estimate
    critical_path = max(worker_totals) + (
        profile.setup_time + profile.file_discovery_time +
        profile.work_assignment_time + profile.worker_pool_startup_time +
        profile.manifest_merge_time + profile.report_generation_time
    )

    # Source subset analysis
    subset_stats = profile.source_subset_stats

    return {
        "cumulative_worker_time": cumulative,
        "cumulative_worker_pct": cumulative_pct,
        "total_cumulative_worker_time": total_cumulative,
        "wall_clock_time": profile.total_wall_clock_time,
        "worker_total_percentiles": total_pctls,
        "worker_dps_percentiles": dps_pctls,
        "slowest_workers": [{"worker_id": w.worker_id, "total_time": round(w.total_worker_time, 2), "docs_read": w.docs_read} for w in slowest],
        "slowest_files": slowest_files,
        "worker_imbalance_ratio": round(imbalance_ratio, 2),
        "critical_path_estimate": round(critical_path, 2),
        "candidate_funnel": funnel,
        "source_subset_stats": subset_stats,
        "num_workers": len(workers),
    }
