"""Tests for benchmark/benchmark_diarization.py."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

import benchmark_diarization as bd

CHA = "*A:\tはい \x150_1000\x15\n*B:\tいいえ \x151000_2000\x15\n*A:\tそう \x152000_3000\x15\n"


@pytest.fixture
def samples(monkeypatch):
    record = {"audio": {"array": np.zeros(48000), "sampling_rate": 16000},
              "timestamps_start": [0, 1, 2], "timestamps_end": [1, 2, 3],
              "speakers": ["A", "B", "A"]}
    monkeypatch.setitem(sys.modules, "datasets",
                        SimpleNamespace(load_dataset=lambda *_, **__: [record]))
    return bd.load_hf_samples("x", None, ["1"], {"1": bd.parse_cha(CHA)}, None)


def _diarizer(*segments):
    result = [SimpleNamespace(start=s, end=e, speaker=k) for s, e, k in segments]
    return SimpleNamespace(
        process=lambda _: SimpleNamespace(sort_by_start_time=lambda: result))


def test_perfect_transcript_has_no_errors(samples, monkeypatch):
    """The reference is in the order of time, like the hypothesis, not speaker by speaker."""
    texts = iter(["はい", "いいえ", "そう"])
    monkeypatch.setattr(bd, "transcribe_offline", lambda *_: next(texts))
    _, agg = bd.run_benchmark(_diarizer((0, 1, 0), (1, 2, 1), (2, 3, 0)), None, samples)
    assert [agg[k] for k in ("cer", "ker", "cpcer", "cpker", "der")] == [0, 0, 0, 0, 0]


def test_failed_conversation_counts_for_every_rate(samples, monkeypatch):
    monkeypatch.setattr(bd, "transcribe_offline", lambda *_: "")
    _, agg = bd.run_benchmark(_diarizer(), None, samples)
    assert [agg[k] for k in ("cer", "ker", "cpcer", "cpker")] == [1, 1, 1, 1]


def test_collar_inside_a_segment_of_another_speaker():
    """The end of A at 2 s lies inside B, and errors near it do not count."""
    reference = [{"start_s": 0, "end_s": 2, "speaker": "A"},
                 {"start_s": 1.5, "end_s": 6, "speaker": "B"}]
    assert bd.compute_der(reference, [(0, 1.5, 0), (1.5, 1.9, 1), (2.1, 6, 1)]) == 0
