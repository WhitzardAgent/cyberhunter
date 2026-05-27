"""Configuration models for cyberhunter."""

from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field


class PathsConfig(BaseModel):
    cyber_cpt_data_root: Path
    nemotron_v1_root: Path
    output_root: Path


class RuntimeConfig(BaseModel):
    num_workers: int = 40
    max_workers_hard_limit: int = 44
    reserve_cpus: int = 8
    batch_size: int = 4096
    candidate_batch_size: int = 8192
    worker_chunk_size: int = 2048
    small_batch_size: int = 1024
    shard_size_docs: int = 100000
    max_chars_per_doc: int = 3000
    parquet_compression: str = "zstd"
    max_memory_gb: int = 420
    dry_run: bool = False
    resume: bool = True
    scoring_backend: str = "default"
    seed: int = 42
    log_level: str = "INFO"


class PipelineConfig(BaseModel):
    version: str = "cyberhunter_v1"
    language: str = "en"
    max_docs: Optional[int] = None


class RecallConfig(BaseModel):
    enabled: bool = True
    min_keyword_count: int = 2
    allow_single_high_value_phrase: bool = True
    min_lexical_score_for_classifier: int = 3
    url_patterns: list[str] = Field(default_factory=list)
    text_keywords: list[str] = Field(default_factory=list)
    allow_domain_file: Optional[str] = None
    block_domain_file: Optional[str] = None


class ThresholdProfile(BaseModel):
    cyber_score_min: float = 0.90


class ThresholdProfilesConfig(BaseModel):
    high_precision: ThresholdProfile = Field(default_factory=lambda: ThresholdProfile(cyber_score_min=0.90))
    balanced: ThresholdProfile = Field(default_factory=lambda: ThresholdProfile(cyber_score_min=0.75))
    full_coverage: ThresholdProfile = Field(default_factory=lambda: ThresholdProfile(cyber_score_min=0.50))


class QualityConfig(BaseModel):
    min_chars: int = 800
    max_chars: int = 80000
    min_alpha_ratio: float = 0.35
    max_repeated_line_ratio: float = 0.30
    topic_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)


class MinhashConfig(BaseModel):
    enabled: bool = False
    threshold: float = 0.85
    shingle_size: int = 5
    num_perm: int = 128


class DedupConfig(BaseModel):
    exact: bool = True
    url_canonicalization: bool = False
    minhash: MinhashConfig = Field(default_factory=MinhashConfig)


class CalibrationConfig(BaseModel):
    per_bin: int = 300
    score_bins: list[list[float]] = Field(
        default_factory=lambda: [
            [0.00, 0.05], [0.05, 0.10], [0.10, 0.20], [0.20, 0.40],
            [0.40, 0.60], [0.60, 0.75], [0.75, 0.85], [0.85, 0.93],
            [0.93, 0.97], [0.97, 1.00],
        ]
    )


class SamplingConfig(BaseModel):
    max_positive_docs: int = 50000
    max_negative_random_docs: int = 200000
    max_negative_hard_docs: int = 100000
    train_valid_split: float = 0.1
    seed: int = 42


class TfidfConfig(BaseModel):
    analyzer: str = "word"
    ngram_range: list[int] = Field(default_factory=lambda: [1, 2])
    max_features: int = 300000
    min_df: int = 2
    max_df: float = 0.95


class LogregConfig(BaseModel):
    class_weight: str = "balanced"
    max_iter: int = 2000
    n_jobs: int = -1


class MvpClassifierConfig(BaseModel):
    backend: str = "tfidf_logreg"
    max_chars_per_doc: int = 6000
    class_weight: str = "balanced"
    word_tfidf: TfidfConfig = Field(default_factory=TfidfConfig)
    char_tfidf: TfidfConfig = Field(default_factory=lambda: TfidfConfig(analyzer="char_wb", ngram_range=[3, 5], max_df=1.0))
    logreg: LogregConfig = Field(default_factory=LogregConfig)


class ClassifierConfig(BaseModel):
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    mvp_classifier: MvpClassifierConfig = Field(default_factory=MvpClassifierConfig)
    metrics: list[str] = Field(default_factory=lambda: ["precision", "recall", "f1", "roc_auc", "pr_auc"])


class RootConfig(BaseModel):
    paths: PathsConfig
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    recall: RecallConfig = Field(default_factory=RecallConfig)
    threshold_profiles: ThresholdProfilesConfig = Field(default_factory=ThresholdProfilesConfig)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    dedup: DedupConfig = Field(default_factory=DedupConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_root_config(path: str | Path) -> RootConfig:
    data = load_config(path)
    return RootConfig.model_validate(data)
