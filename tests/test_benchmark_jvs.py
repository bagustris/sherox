"""Tests for benchmark/benchmark_jvs.py."""

import numpy as np
import pytest
import soundfile as sf

from benchmark_jvs import load_jvs_samples


@pytest.fixture
def corpus(tmp_path):
    """Two speakers in the layout of the real corpus."""
    for speaker in ("jvs001", "jvs002"):
        for subset in ("parallel100", "falset10"):
            folder = tmp_path / speaker / subset
            (folder / "wav24kHz16bit").mkdir(parents=True)
            sf.write(folder / "wav24kHz16bit" / "A_001.wav", np.zeros(1600), 16000)
            (folder / "transcripts_utf8.txt").write_text("A_001:はい\n", encoding="utf-8")
    (tmp_path / "gender_f0range.txt").write_text(
        "speaker Male_or_Female minf0[Hz] maxf0[Hz]\njvs001 M 70 330\njvs002 F 150 550\n")
    return tmp_path


def test_gender_comes_from_the_corpus(corpus):
    assert [(s["speaker"], s["gender"]) for s in load_jvs_samples(corpus)] == [
        ("jvs001", "male"), ("jvs002", "female")]


@pytest.mark.parametrize("gender, speaker", [("male", "jvs001"), ("female", "jvs002")])
def test_gender_filter(corpus, gender, speaker):
    assert [s["speaker"] for s in load_jvs_samples(corpus, gender=gender)] == [speaker]


def test_gender_filter_needs_the_table(corpus):
    (corpus / "gender_f0range.txt").unlink()
    assert {s["gender"] for s in load_jvs_samples(corpus)} == {"unknown"}
    with pytest.raises(SystemExit):
        load_jvs_samples(corpus, gender="male")


def test_falsetto_subset(corpus):
    assert len(load_jvs_samples(corpus, subsets=["falsetto10"])) == 2
