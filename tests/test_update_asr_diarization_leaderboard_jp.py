"""Tests for benchmark/update_asr_diarization_leaderboard_jp.py."""

import json
import os

import pytest

import update_asr_diarization_leaderboard_jp as leaderboard
from diarization_scoring import METRICS, PROTOCOL


def _conversation(dataset, errors, reference):
    counts = {m: {"errors": errors, "reference": reference} for m in METRICS}
    return {"dataset": dataset, "counts": counts, "audio_duration_s": 10, "processing_time_s": 1}


def _result(*conversations, available=None, scoring=PROTOCOL):
    datasets = [c["dataset"] for c in conversations]
    return {"model_dir": "models/m", "scoring": scoring, "conversations": conversations,
            "cohort": {ds: {"evaluated": datasets.count(ds),
                            "available": available or datasets.count(ds)} for ds in datasets}}


@pytest.fixture
def load(tmp_path, monkeypatch):
    """Load results that were written one after the other."""
    monkeypatch.setattr(leaderboard, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(leaderboard, "BENCHMARK_DIR", tmp_path / "benchmark")

    def write_and_load(*results):
        for i, result in enumerate(results):
            path = tmp_path / f"results_diarization_{9 - i}.json"
            path.write_text(json.dumps(result))
            os.utime(path, (1, i))
        return leaderboard.load()

    return write_and_load


ONE = _result(_conversation("callhome-jpn", 1, 10))
BOTH = _result(_conversation("callhome-jpn", 5, 10), _conversation("sakura", 1, 10))


@pytest.mark.parametrize("results, der", [((BOTH, ONE), 0.1), ((ONE, BOTH), 0.5)])
def test_newest_result_counts(load, results, der):
    """Results for one dataset and for both of them, from the same model."""
    assert load(*results)["m"]["datasets"]["CALLHOME-JPN"]["der"] == der


def test_conversations_are_pooled_also_for_several_datasets(load):
    long, short = _conversation("sakura", 0, 3.5), _conversation("sakura", 0.5, 0.5)
    rows = load(_result(long, short, _conversation("callhome-jpn", 1, 1)))
    assert {rows["m"]["datasets"]["SAKURA"][m] for m in ("der", "cer", "cpcer")} == {0.125}


@pytest.mark.parametrize("unusable", [
    _result(_conversation("callhome-jpn", 9, 10), available=2),
    _result(_conversation("callhome-jpn", 9, 10), scoring={**PROTOCOL, "collar_s": 0}),
    {"model_dir": "models/m", "dataset": "callhome-jpn", "aggregate": {"der": 0.9}},
])
def test_partial_and_incompatible_results_are_skipped(load, capsys, unusable):
    assert load(ONE, unusable)["m"]["datasets"]["CALLHOME-JPN"]["der"] == 0.1
    assert "Skipping results_diarization_8.json" in capsys.readouterr().err
    assert "| m |" in leaderboard.render(load(ONE))
