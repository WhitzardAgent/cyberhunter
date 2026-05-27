"""Write profiling reports in JSON and Markdown formats."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cyberhunter.profiling.aggregate import aggregate_worker_profiles, STAGE_NAMES
from cyberhunter.profiling.worker_profile import PipelineProfile


def write_profile_json(profile: PipelineProfile, output_path: Path) -> Path:
    """Write machine-readable profile JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    agg = aggregate_worker_profiles(profile)
    data = {
        "pipeline": profile.to_dict(),
        "aggregate": agg,
    }
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    return output_path


def write_profile_markdown(profile: PipelineProfile, output_path: Path, top_k_files: int = 20) -> Path:
    """Write human-readable profile Markdown report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    agg = aggregate_worker_profiles(profile)
    f = _write_md(profile, agg, output_path, top_k_files)
    return output_path


def _write_md(profile: PipelineProfile, agg: dict, output_path: Path, top_k_files: int) -> None:
    with open(output_path, "w") as f:
        f.write(f"# Pipeline Profile: {profile.run_name}\n\n")

        # Overview
        f.write("## Overview\n\n")
        f.write(f"| Metric | Value |\n|--------|-------|\n")
        f.write(f"| Wall-clock time | {profile.total_wall_clock_time:.1f}s |\n")
        f.write(f"| Total docs scanned | {profile.total_docs_scanned:,} |\n")
        f.write(f"| Docs/sec (wall) | {profile.docs_per_sec:.0f} |\n")
        f.write(f"| Workers | {len(profile.worker_profiles)} |\n")
        f.write(f"| Cumulative worker time | {agg['total_cumulative_worker_time']:.1f}s |\n")
        f.write(f"| Critical path estimate | {agg['critical_path_estimate']:.1f}s |\n")
        f.write(f"| Worker imbalance ratio | {agg['worker_imbalance_ratio']:.2f} |\n\n")

        # Wall-clock vs cumulative
        f.write("## Wall-clock vs Cumulative Worker Time\n\n")
        f.write("> **High cumulative worker time does not necessarily mean this stage is the wall-clock bottleneck.**\n\n")
        f.write("| Stage | Cumulative Worker Time | % Cumulative | Notes |\n")
        f.write("|-------|----------------------|-------------|-------|\n")
        for stage in STAGE_NAMES:
            t = agg["cumulative_worker_time"].get(stage, 0.0)
            pct = agg["cumulative_worker_pct"].get(stage, 0.0)
            wall_impact = "parallel across workers" if t > profile.total_wall_clock_time else "bounded by wall clock"
            f.write(f"| {stage} | {t:.1f}s | {pct:.1f}% | {wall_impact} |\n")
        f.write("\n")

        # Worker percentiles
        f.write("## Worker Time Distribution\n\n")
        pctls = agg["worker_total_percentiles"]
        f.write("| Metric | Min | Median | P90 | P95 | Max |\n")
        f.write("|--------|-----|--------|-----|-----|-----|\n")
        f.write(f"| Worker total time | {pctls['min']:.1f}s | {pctls['median']:.1f}s | {pctls['p90']:.1f}s | {pctls['p95']:.1f}s | {pctls['max']:.1f}s |\n")
        dps_pctls = agg["worker_dps_percentiles"]
        f.write(f"| Docs/sec | {dps_pctls['min']:.0f} | {dps_pctls['median']:.0f} | {dps_pctls['p90']:.0f} | {dps_pctls['p95']:.0f} | {dps_pctls['max']:.0f} |\n\n")

        # Candidate funnel
        funnel = agg["candidate_funnel"]
        f.write("## Candidate Funnel\n\n")
        f.write("| Stage | Count | Rate vs Scanned |\n")
        f.write("|-------|-------|-----------------|\n")
        for key in ["scanned", "recalled", "sent_to_classifier", "scored", "scored_ge_050", "scored_ge_070", "scored_ge_085", "scored_ge_093"]:
            rate = funnel.get(f"{key}_rate", 0.0)
            rate_str = f"{rate:.4f}" if rate > 0 else "-"
            f.write(f"| {key} | {funnel[key]:,} | {rate_str} |\n")
        f.write(f"\n| Metric | Value |\n|--------|-------|\n")
        f.write(f"| score >= 0.93 per million | {funnel.get('score_ge_093_per_million', 0):.0f} |\n")
        f.write(f"| score >= 0.85 per million | {funnel.get('score_ge_085_per_million', 0):.0f} |\n\n")

        # Source subset analysis
        subset_stats = agg.get("source_subset_stats", {})
        if subset_stats:
            f.write("## Source Subset Analysis\n\n")
            f.write("| Subset | Docs | Docs/sec | Recall Rate | >=0.85 | >=0.93 |\n")
            f.write("|--------|------|---------|-------------|--------|--------|\n")
            for subset, stats in subset_stats.items():
                docs = stats.get("docs_scanned", 0)
                dps = stats.get("docs_per_sec", 0)
                recall_rate = stats.get("recall_rate", 0)
                ge085 = stats.get("scored_ge_085", 0)
                ge093 = stats.get("scored_ge_093", 0)
                f.write(f"| {subset} | {docs:,} | {dps:.0f} | {recall_rate:.3f} | {ge085:,} | {ge093:,} |\n")
            f.write("\n")

        # Slowest files
        slow_files = agg.get("slowest_files", [])[:top_k_files]
        if slow_files:
            f.write(f"## Top {len(slow_files)} Slowest Files\n\n")
            f.write("| Source Path | Subset | Docs | Docs/sec | Total Time | Likely Reason |\n")
            f.write("|-------------|--------|------|---------|------------|---------------|\n")
            for fp in slow_files:
                path = fp.get("source_path", "")[:60]
                subset = fp.get("source_subset", "")
                docs = fp.get("docs_read", 0)
                dps = fp.get("docs_per_sec", 0)
                total_time = fp.get("total_time", 0)
                reason = _infer_slow_reason(fp)
                f.write(f"| {path} | {subset} | {docs:,} | {dps:.0f} | {total_time:.1f}s | {reason} |\n")
            f.write("\n")

        # Slowest workers
        slow_workers = agg.get("slowest_workers", [])
        if slow_workers:
            f.write("## Slowest Workers\n\n")
            for w in slow_workers:
                f.write(f"- Worker {w['worker_id']}: {w['total_time']:.1f}s, {w['docs_read']:,} docs\n")
            f.write("\n")

        # Main process overhead
        f.write("## Main Process Overhead\n\n")
        f.write(f"| Stage | Time |\n|-------|------|\n")
        f.write(f"| Setup | {profile.setup_time:.1f}s |\n")
        f.write(f"| File discovery | {profile.file_discovery_time:.1f}s |\n")
        f.write(f"| Work assignment | {profile.work_assignment_time:.1f}s |\n")
        f.write(f"| Worker pool startup | {profile.worker_pool_startup_time:.1f}s |\n")
        f.write(f"| Manifest merge | {profile.manifest_merge_time:.1f}s |\n")
        f.write(f"| Report generation | {profile.report_generation_time:.1f}s |\n\n")


def _infer_slow_reason(fp: dict) -> str:
    """Infer why a file was slow from its profile stats."""
    reasons = []
    total = fp.get("total_time", 0)
    if total <= 0:
        return "unknown"

    read_time = fp.get("file_read_time", 0)
    recall_time = fp.get("recall_filter_time", 0)
    classifier_time = fp.get("classifier_score_time", 0)
    docs = fp.get("docs_read", 0)

    if read_time / total > 0.5:
        reasons.append("slow I/O")
    if recall_time / total > 0.4:
        reasons.append("high recall rate")
    if classifier_time / total > 0.4:
        reasons.append("many classifier candidates")
    if docs > 0 and fp.get("docs_per_sec", 0) < 100:
        reasons.append("unusually long documents")

    return "; ".join(reasons) if reasons else "unknown"
