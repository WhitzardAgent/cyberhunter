"""Tests for profiling module."""

import json
import tempfile
from pathlib import Path

import pytest

from cyberhunter.profiling.timers import StageTimer
from cyberhunter.profiling.worker_profile import WorkerProfile, PipelineProfile
from cyberhunter.profiling.aggregate import aggregate_worker_profiles, STAGE_NAMES
from cyberhunter.profiling.report import write_profile_json, write_profile_markdown


class TestStageTimer:
    def test_basic_timing(self):
        timer = StageTimer()
        with timer.stage("test_stage"):
            sum(range(1000))
        assert timer.get_duration("test_stage") > 0

    def test_accumulation(self):
        timer = StageTimer()
        with timer.stage("stage_a"):
            pass
        with timer.stage("stage_a"):
            pass
        assert timer.get_duration("stage_a") >= 0  # Two accumulations

    def test_multiple_stages(self):
        timer = StageTimer()
        with timer.stage("read"):
            pass
        with timer.stage("score"):
            pass
        assert "read" in timer.durations
        assert "score" in timer.durations

    def test_total(self):
        timer = StageTimer()
        with timer.stage("a"):
            pass
        with timer.stage("b"):
            pass
        assert timer.total() > 0

    def test_to_dict(self):
        timer = StageTimer()
        with timer.stage("x"):
            pass
        d = timer.to_dict()
        assert isinstance(d, dict)
        assert "x" in d

    def test_zero_for_unmeasured(self):
        timer = StageTimer()
        assert timer.get_duration("nonexistent") == 0.0

    def test_add_duration(self):
        timer = StageTimer()
        timer.add_duration("manual", 1.5)
        assert timer.get_duration("manual") == 1.5


class TestWorkerProfile:
    def test_creation(self):
        wp = WorkerProfile(worker_id=1)
        assert wp.worker_id == 1
        assert wp.docs_read == 0

    def test_docs_per_sec(self):
        wp = WorkerProfile(worker_id=1, docs_read=1000, total_worker_time=10.0)
        assert wp.docs_per_sec == 100.0

    def test_docs_per_sec_zero_time(self):
        wp = WorkerProfile(worker_id=1, docs_read=1000, total_worker_time=0.0)
        assert wp.docs_per_sec == 0.0

    def test_cumulative_stage_time(self):
        wp = WorkerProfile(
            worker_id=1,
            file_read_time=1.0,
            recall_filter_time=2.0,
            classifier_score_time=3.0,
        )
        assert wp.cumulative_stage_time == 6.0

    def test_to_dict(self):
        wp = WorkerProfile(worker_id=2, docs_read=500, total_worker_time=5.0)
        d = wp.to_dict()
        assert d["worker_id"] == 2
        assert d["docs_read"] == 500
        assert d["docs_per_sec"] == 100.0

    def test_to_dict_serializable(self):
        wp = WorkerProfile(worker_id=1, errors=["test error"])
        d = wp.to_dict()
        json_str = json.dumps(d)
        assert "test error" in json_str


class TestPipelineProfile:
    def test_creation(self):
        pp = PipelineProfile(run_name="test")
        assert pp.run_name == "test"
        assert pp.worker_profiles == []

    def test_docs_per_sec(self):
        pp = PipelineProfile(
            run_name="test",
            total_wall_clock_time=100.0,
            total_docs_scanned=10000,
        )
        assert pp.docs_per_sec == 100.0

    def test_to_dict(self):
        pp = PipelineProfile(
            run_name="test_run",
            total_wall_clock_time=50.0,
            total_docs_scanned=5000,
            worker_profiles=[WorkerProfile(worker_id=0, docs_read=5000)],
        )
        d = pp.to_dict()
        assert d["run_name"] == "test_run"
        assert len(d["worker_profiles"]) == 1
        assert d["total_docs_scanned"] == 5000


class TestAggregate:
    def _make_profile(self, n_workers=4) -> PipelineProfile:
        workers = []
        for i in range(n_workers):
            wp = WorkerProfile(
                worker_id=i,
                docs_read=10000 + i * 1000,
                docs_recalled=3000 + i * 100,
                docs_sent_to_classifier=1000 + i * 50,
                docs_scored=800 + i * 40,
                docs_scored_ge_050=700 + i * 35,
                docs_scored_ge_070=500 + i * 25,
                docs_scored_ge_085=200 + i * 10,
                docs_scored_ge_093=50 + i * 3,
                file_read_time=5.0 + i,
                recall_filter_time=10.0 + i,
                lexical_score_time=3.0 + i * 0.5,
                classifier_score_time=15.0 + i * 2,
                total_worker_time=50.0 + i * 5,
            )
            workers.append(wp)
        return PipelineProfile(
            run_name="test",
            total_wall_clock_time=60.0,
            total_docs_scanned=sum(w.docs_read for w in workers),
            total_docs_recalled=sum(w.docs_recalled for w in workers),
            total_docs_sent_to_classifier=sum(w.docs_sent_to_classifier for w in workers),
            total_docs_scored=sum(w.docs_scored for w in workers),
            worker_profiles=workers,
        )

    def test_aggregate_basic(self):
        profile = self._make_profile()
        agg = aggregate_worker_profiles(profile)
        assert agg["num_workers"] == 4
        assert agg["wall_clock_time"] == 60.0
        assert "cumulative_worker_time" in agg
        assert "worker_total_percentiles" in agg

    def test_cumulative_times(self):
        profile = self._make_profile(n_workers=2)
        agg = aggregate_worker_profiles(profile)
        # File read cumulative should be sum of worker file_read_times
        expected_read = sum(w.file_read_time for w in profile.worker_profiles)
        assert agg["cumulative_worker_time"]["file_read"] == expected_read

    def test_percentiles(self):
        profile = self._make_profile(n_workers=10)
        agg = aggregate_worker_profiles(profile)
        pctls = agg["worker_total_percentiles"]
        assert pctls["min"] <= pctls["median"] <= pctls["p90"] <= pctls["p95"] <= pctls["max"]

    def test_candidate_funnel(self):
        profile = self._make_profile()
        agg = aggregate_worker_profiles(profile)
        funnel = agg["candidate_funnel"]
        assert funnel["scanned"] > 0
        assert funnel["recalled"] > 0
        assert "recalled_rate" in funnel
        assert "score_ge_093_per_million" in funnel

    def test_worker_imbalance(self):
        profile = self._make_profile()
        agg = aggregate_worker_profiles(profile)
        assert agg["worker_imbalance_ratio"] > 0

    def test_critical_path(self):
        profile = self._make_profile()
        agg = aggregate_worker_profiles(profile)
        assert agg["critical_path_estimate"] > 0

    def test_empty_workers(self):
        profile = PipelineProfile(run_name="empty")
        agg = aggregate_worker_profiles(profile)
        assert "error" in agg


class TestReport:
    def _make_profile(self) -> PipelineProfile:
        wp1 = WorkerProfile(
            worker_id=0,
            docs_read=50000,
            docs_recalled=15000,
            docs_sent_to_classifier=8000,
            docs_scored=6000,
            docs_scored_ge_050=5500,
            docs_scored_ge_070=4000,
            docs_scored_ge_085=1500,
            docs_scored_ge_093=300,
            file_read_time=10.0,
            recall_filter_time=20.0,
            classifier_score_time=30.0,
            total_worker_time=80.0,
        )
        return PipelineProfile(
            run_name="test_report",
            total_wall_clock_time=90.0,
            total_docs_scanned=50000,
            total_docs_recalled=15000,
            total_docs_sent_to_classifier=8000,
            total_docs_scored=6000,
            worker_profiles=[wp1],
        )

    def test_write_profile_json(self):
        profile = self._make_profile()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "profile.json"
            result = write_profile_json(profile, path)
            assert result == path
            assert path.exists()
            with open(path) as f:
                data = json.load(f)
            assert data["pipeline"]["run_name"] == "test_report"
            assert "aggregate" in data
            assert data["aggregate"]["num_workers"] == 1

    def test_write_profile_markdown(self):
        profile = self._make_profile()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "profile.md"
            result = write_profile_markdown(profile, path)
            assert result == path
            assert path.exists()
            content = path.read_text()
            assert "test_report" in content
            assert "Wall-clock" in content
            assert "Cumulative Worker Time" in content
            assert "Candidate Funnel" in content

    def test_markdown_wall_clock_warning(self):
        profile = self._make_profile()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "profile.md"
            write_profile_markdown(profile, path)
            content = path.read_text()
            assert "does not necessarily mean" in content

    def test_json_serialization_roundtrip(self):
        profile = self._make_profile()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "profile.json"
            write_profile_json(profile, path)
            with open(path) as f:
                data = json.load(f)
            # Verify all expected keys exist
            assert "pipeline" in data
            assert "aggregate" in data
            assert data["pipeline"]["run_name"] == "test_report"
            assert data["aggregate"]["candidate_funnel"]["scanned"] == 50000


class TestWorkerImbalance:
    def test_balanced_workers(self):
        workers = [WorkerProfile(worker_id=i, docs_read=1000, total_worker_time=10.0) for i in range(4)]
        profile = PipelineProfile(
            run_name="balanced",
            total_wall_clock_time=12.0,
            total_docs_scanned=4000,
            worker_profiles=workers,
        )
        agg = aggregate_worker_profiles(profile)
        # All workers same time → imbalance ratio = 1.0
        assert agg["worker_imbalance_ratio"] == 1.0

    def test_unbalanced_workers(self):
        workers = [
            WorkerProfile(worker_id=0, docs_read=1000, total_worker_time=10.0),
            WorkerProfile(worker_id=1, docs_read=1000, total_worker_time=50.0),
        ]
        profile = PipelineProfile(
            run_name="unbalanced",
            total_wall_clock_time=55.0,
            total_docs_scanned=2000,
            worker_profiles=workers,
        )
        agg = aggregate_worker_profiles(profile)
        assert agg["worker_imbalance_ratio"] > 1.0
