"""Tests for benchmark/benchmark_diarization.py."""

import json
import sys
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

import benchmark_diarization as bd
from diarization_scoring import PROTOCOL, der_counts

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
    hypothesis = [(0, 2, 0), (1.5, 1.9, 1), (2.1, 6, 1)]
    assert der_counts(reference, hypothesis)["errors"] == pytest.approx(0)


def test_reference_is_in_order_of_time():
    """A line without a timestamp stays behind the line before it."""
    cha = "*A:\tに \x152000_3000\x15\n*A:\tさん\n*B:\tいち \x150_1000\x15\n*A:\tよん \x154000_5000\x15\n"
    reference = bd.reference_text(bd.parse_cha(cha))
    assert reference == {"ref_text": "いち に さん よん",
                         "ref_text_by_spk": {"B": ["いち"], "A": ["に", "さん", "よん"]}}


def test_error_is_recorded(samples):
    def process(_):
        raise RuntimeError("no memory")

    results, _ = bd.run_benchmark(SimpleNamespace(process=process), None, samples)
    assert results[0]["error"] == "no memory"


def test_rescore_gives_the_scores_of_the_run(samples, monkeypatch, tmp_path):
    monkeypatch.setattr(bd, "transcribe_offline", lambda *_: "はい")
    samples[0]["dataset"] = "sakura"
    results, agg = bd.run_benchmark(_diarizer((0, 1, 0), (1, 3, 1)), None, samples)
    old = [{k: v for k, v in r.items() if k not in ("counts", "error")} | {"der": 9} for r in results]
    source, target, archive = tmp_path / "old.json", tmp_path / "new.json", tmp_path / "s.zip"
    source.write_text(json.dumps({"model_dir": "models/m", "aggregate": {}, "conversations": old}))
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("1.cha", CHA)
        zf.writestr("2.cha", CHA)
    monkeypatch.setattr(sys, "argv", ["benchmark_diarization.py", "--rescore", str(source),
                                      "--output", str(target), "--sakura-zip", str(archive)])
    bd.main()
    new = json.loads(target.read_text(encoding="utf-8"))
    assert new["aggregate"] == agg
    assert new["conversations"][0]["der"] == results[0]["der"]
    assert new["scoring"] == PROTOCOL
    assert new["cohort"] == {"sakura": {"evaluated": 1, "available": 2}}
