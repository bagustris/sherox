"""Tests for benchmark/benchmark_tts.py, without models."""
import json
import re
import sys
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import benchmark_tts as bench
from metrics import normalize_text


def test_wordings():
    assert bench.wordings("Pay {$5|five dollars} at {9am|9 am}.") == (
        ["Pay $5 at 9am.", "Pay $5 at 9 am.", "Pay five dollars at 9am.",
         "Pay five dollars at 9 am."],
        [["$5", "five dollars"], ["9am", "9 am"]])
    assert bench.wordings("Hello.") == (["Hello."], [])


@pytest.mark.parametrize("heard, errors, found", [
    ("Pay five dollars at 9 AM", 0, 2),
    ("pay$5 at 9am.", 0, 2),
    ("Pay at 9am", 1, 1),
    ("Pay $50 at 19am", 2, 0),
    ("", 4, 0),
])
def test_score_uses_the_closest_wording(heard, errors, found):
    best, terms_heard, terms = bench.score("Pay {$5|five dollars} at {9am|9 am}.", heard)
    assert (best.edit_distance, terms_heard, terms) == (errors, found, 2)


@pytest.mark.parametrize("text, accepted", [
    prompt for prompts in bench.PROMPTS.values() for prompt in prompts])
def test_accepted_wordings_belong_to_the_prompt(text, accepted):
    """The words around the terms are those of the text."""
    frame = re.sub(r"\{.*?\}", "*", accepted or text)
    pattern = ".*".join(map(re.escape, frame.split("*")))
    assert re.fullmatch(pattern, text)
    assert normalize_text(text)


def test_main(tmp_path, capsys):
    """One voice says everything, the other nothing."""
    def submit(self, function, voice, texts, threads, save_dir):
        clips = [([0.0] * 100, 100, 0.5) if voice == "eng" else ([], 0, 0.1) for _ in texts]
        future = Future()
        future.set_result({"load_time_s": 1.0, "peak_memory_mb": 99.0, "clips": clips})
        spoken.extend(texts if voice == "eng" else [])
        return future

    spoken = []
    output = tmp_path / "out.json"
    argv = ["benchmark_tts.py", "--voices", "eng", "kor", "--output", str(output)]
    with patch.object(sys, "argv", argv), patch.object(bench, "_recogniser"), \
         patch.object(bench.ProcessPoolExecutor, "submit", submit), \
         patch.object(bench, "_hear", lambda _, samples, rate: spoken.pop(0) if samples else ""):
        bench.main()
    printed = capsys.readouterr().out
    assert "| `eng` | 0.0% | 65/65 | 0.500 | 1.0 s | 99 MB |" in printed
    assert "| `kor` | 100.0% | 0/65 | inf |" in printed
    assert "| plain | 0.0% | 100.0% |" in printed
    assert len(json.loads(output.read_text())["eng"]["prompts"]) == 35


def test_silence_is_not_recognised():
    assert bench._hear(SimpleNamespace(), [], 0) == ""
