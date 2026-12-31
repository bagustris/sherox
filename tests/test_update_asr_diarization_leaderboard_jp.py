"""Tests for benchmark/update_asr_diarization_leaderboard_jp.py."""

import json
import os

import pytest

import update_asr_diarization_leaderboard_jp as leaderboard


@pytest.mark.parametrize("newest, der", [("one", 0.1), ("both", 0.5)])
def test_newest_result_counts(tmp_path, monkeypatch, newest, der):
    """Results for one dataset and for both of them, from the same model."""
    monkeypatch.setattr(leaderboard, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(leaderboard, "BENCHMARK_DIR", tmp_path / "benchmark")
    conversation = {"dataset": "callhome-jpn", "der": 0.5, "cer": 0.5, "cpcer": 0.5,
                    "audio_duration_s": 10, "processing_time_s": 1}
    results = {
        "one": {"dataset": "callhome-jpn", "aggregate": {"der": 0.1, "cer": 0.1, "cpcer": 0.1}},
        "both": {"dataset": "mixed", "conversations": [conversation]},
    }
    for name, result in results.items():
        path = tmp_path / f"results_diarization_{name}.json"
        path.write_text(json.dumps({"model_dir": "models/m", **result}))
        os.utime(path, (1, 2 if name == newest else 1))
    assert leaderboard.load()["m"]["datasets"]["CALLHOME-JPN"]["der"] == der
