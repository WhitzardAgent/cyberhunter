"""Tests for config loading."""

from pathlib import Path

import pytest

from cyberhunter.config import load_root_config, RootConfig, ThresholdProfile


def test_load_paths_config():
    cfg = load_root_config(Path("configs/paths.yaml"))
    assert str(cfg.paths.cyber_cpt_data_root).startswith("/inspire/")
    assert str(cfg.paths.nemotron_v1_root).startswith("/inspire/")


def test_load_pipeline_mvp():
    cfg = load_root_config(Path("configs/pipeline_mvp.yaml"))
    assert cfg.pipeline.version
    assert cfg.runtime.num_workers > 0
    assert cfg.threshold_profiles.high_precision.cyber_score_min >= 0.0


def test_load_pipeline_industrial():
    cfg = load_root_config(Path("configs/pipeline_industrial.yaml"))
    assert cfg.dedup.minhash.enabled is True


def test_default_config():
    cfg = RootConfig(
        paths={
            "cyber_cpt_data_root": "/tmp/cyber",
            "nemotron_v1_root": "/tmp/nemotron",
            "output_root": "/tmp/output",
        }
    )
    assert cfg.runtime.num_workers == 40
    assert cfg.quality.min_chars == 800
    assert cfg.calibration.per_bin == 300


def test_threshold_profiles():
    cfg = RootConfig(
        paths={
            "cyber_cpt_data_root": "/tmp",
            "nemotron_v1_root": "/tmp",
            "output_root": "/tmp",
        }
    )
    assert cfg.threshold_profiles.high_precision.cyber_score_min == 0.90
    assert cfg.threshold_profiles.balanced.cyber_score_min == 0.75
    assert cfg.threshold_profiles.full_coverage.cyber_score_min == 0.50
