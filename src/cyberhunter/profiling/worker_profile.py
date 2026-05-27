"""WorkerProfile and PipelineProfile data structures for profiling."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class WorkerProfile:
    """Profile data for a single worker process."""

    worker_id: int = 0
    assigned_files: list[str] = field(default_factory=list)
    assigned_row_groups: list[int] = field(default_factory=list)

    # Document counts
    docs_read: int = 0
    docs_recalled: int = 0
    docs_sent_to_classifier: int = 0
    docs_scored: int = 0
    docs_written: int = 0
    docs_scored_ge_050: int = 0
    docs_scored_ge_070: int = 0
    docs_scored_ge_085: int = 0
    docs_scored_ge_093: int = 0
    docs_rejected: int = 0
    docs_skipped: int = 0

    # Stage timings (seconds)
    file_read_time: float = 0.0
    text_extract_time: float = 0.0
    recall_filter_time: float = 0.0
    lexical_score_time: float = 0.0
    classifier_score_time: float = 0.0
    topic_classification_time: float = 0.0
    cpt_worthiness_time: float = 0.0
    secret_scan_time: float = 0.0
    quality_filter_time: float = 0.0
    parquet_write_time: float = 0.0
    total_worker_time: float = 0.0

    # Output
    output_shards: int = 0
    skipped_files: int = 0
    errors: list[str] = field(default_factory=list)

    # Per-file stats
    file_profiles: list[dict[str, Any]] = field(default_factory=list)

    @property
    def docs_per_sec(self) -> float:
        return self.docs_read / self.total_worker_time if self.total_worker_time > 0 else 0.0

    @property
    def cumulative_stage_time(self) -> float:
        return (
            self.file_read_time + self.text_extract_time + self.recall_filter_time +
            self.lexical_score_time + self.classifier_score_time +
            self.topic_classification_time + self.cpt_worthiness_time +
            self.secret_scan_time + self.quality_filter_time + self.parquet_write_time
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "assigned_files": self.assigned_files,
            "docs_read": self.docs_read,
            "docs_recalled": self.docs_recalled,
            "docs_sent_to_classifier": self.docs_sent_to_classifier,
            "docs_scored": self.docs_scored,
            "docs_written": self.docs_written,
            "docs_scored_ge_050": self.docs_scored_ge_050,
            "docs_scored_ge_070": self.docs_scored_ge_070,
            "docs_scored_ge_085": self.docs_scored_ge_085,
            "docs_scored_ge_093": self.docs_scored_ge_093,
            "docs_rejected": self.docs_rejected,
            "docs_skipped": self.docs_skipped,
            "file_read_time": round(self.file_read_time, 4),
            "text_extract_time": round(self.text_extract_time, 4),
            "recall_filter_time": round(self.recall_filter_time, 4),
            "lexical_score_time": round(self.lexical_score_time, 4),
            "classifier_score_time": round(self.classifier_score_time, 4),
            "topic_classification_time": round(self.topic_classification_time, 4),
            "cpt_worthiness_time": round(self.cpt_worthiness_time, 4),
            "secret_scan_time": round(self.secret_scan_time, 4),
            "quality_filter_time": round(self.quality_filter_time, 4),
            "parquet_write_time": round(self.parquet_write_time, 4),
            "total_worker_time": round(self.total_worker_time, 4),
            "output_shards": self.output_shards,
            "skipped_files": self.skipped_files,
            "errors": self.errors,
            "docs_per_sec": round(self.docs_per_sec, 1),
            "file_profiles": self.file_profiles,
        }


@dataclass
class PipelineProfile:
    """Profile data for an entire pipeline run."""

    run_name: str = ""
    config_path: str = ""
    model_version: str = ""
    start_time: float = 0.0
    end_time: float = 0.0

    # Main process timings
    total_wall_clock_time: float = 0.0
    setup_time: float = 0.0
    file_discovery_time: float = 0.0
    work_assignment_time: float = 0.0
    worker_pool_startup_time: float = 0.0
    manifest_merge_time: float = 0.0
    report_generation_time: float = 0.0

    # Aggregate counts
    total_docs_scanned: int = 0
    total_docs_recalled: int = 0
    total_docs_sent_to_classifier: int = 0
    total_docs_scored: int = 0
    total_docs_written: int = 0
    total_output_shards: int = 0

    # Worker profiles
    worker_profiles: list[WorkerProfile] = field(default_factory=list)

    # Source subset stats
    source_subset_stats: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def docs_per_sec(self) -> float:
        return self.total_docs_scanned / self.total_wall_clock_time if self.total_wall_clock_time > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_name": self.run_name,
            "config_path": self.config_path,
            "model_version": self.model_version,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "total_wall_clock_time": round(self.total_wall_clock_time, 4),
            "setup_time": round(self.setup_time, 4),
            "file_discovery_time": round(self.file_discovery_time, 4),
            "work_assignment_time": round(self.work_assignment_time, 4),
            "worker_pool_startup_time": round(self.worker_pool_startup_time, 4),
            "manifest_merge_time": round(self.manifest_merge_time, 4),
            "report_generation_time": round(self.report_generation_time, 4),
            "total_docs_scanned": self.total_docs_scanned,
            "total_docs_recalled": self.total_docs_recalled,
            "total_docs_sent_to_classifier": self.total_docs_sent_to_classifier,
            "total_docs_scored": self.total_docs_scored,
            "total_docs_written": self.total_docs_written,
            "total_output_shards": self.total_output_shards,
            "docs_per_sec": round(self.docs_per_sec, 1),
            "worker_profiles": [w.to_dict() for w in self.worker_profiles],
            "source_subset_stats": self.source_subset_stats,
        }
