"""Tests for the data handling of benchmark/benchmark_align.py."""
import sys
from pathlib import Path

import benchmark_align
import pytest
from benchmark_align import Utterance, load_wildphonemes, make_mismatches, match_morae
from sherox.alignment.base import UnitAlignment

TEXTGRID = '''    item [1]:
        class = "IntervalTier"
        name = "words"
        intervals: size = 3
        intervals [1]:
            xmin = 0
            xmax = 0.3
            text = ""
        intervals [2]:
            xmin = 0.3
            xmax = 0.8
            text = "ミズ"
        intervals [3]:
            xmin = 0.8
            xmax = 1.0
            text = "オ"
    item [2]:
        class = "IntervalTier"
        name = "phones"
        intervals [1]:
            xmin = 0.3
            xmax = 0.4
            text = "m"
'''


@pytest.fixture
def wildphonemes(tmp_path):
    rows = ["lang,clip_id,speaker,audio_path,transcript_path,included,textgrid_path"]
    for lang, number, included in (("ja", 10, 1), ("ja", 20, 1), ("ja", 30, 0), ("en", 40, 1)):
        clip = f"common_voice_{lang}_{number}"
        (tmp_path / f"{clip}.txt").write_text("水 を\n" if lang == "ja" else "The water.\n",
                                              encoding="utf-8")
        (tmp_path / f"{clip}.TextGrid").write_text(TEXTGRID, encoding="utf-8")
        rows.append(f"{lang},{clip},{lang}_spk{number},{clip}.wav,{clip}.txt,{included},"
                    f"{clip}.TextGrid")
    (tmp_path / "metadata.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return tmp_path


class TestWildPhonemes:
    def test_clips_of_the_language_that_have_labels(self, wildphonemes):
        pytest.importorskip("fugashi")
        corpus = load_wildphonemes(wildphonemes, "ja")
        assert [u.wav.name for u in corpus] == ["common_voice_ja_10.wav", "common_voice_ja_20.wav"]
        assert corpus[0].words == [("ミズ", 0.3, 0.8), ("オ", 0.8, 1.0)]
        assert corpus[0].transcript == ["水", "を"]
        assert {u.split for u in corpus} <= {"dev", "test"}

    def test_min_clip(self, wildphonemes):
        pytest.importorskip("fugashi")
        assert len(load_wildphonemes(wildphonemes, "ja", min_clip=20)) == 1

    def test_other_languages_are_split_at_spaces(self, wildphonemes):
        assert load_wildphonemes(wildphonemes, "en")[0].transcript == ["The", "water."]

    def test_language_without_clips(self, wildphonemes):
        with pytest.raises(SystemExit, match="'ko'"):
            load_wildphonemes(wildphonemes, "ko")

    def test_mismatches_are_made_from_the_sentence(self):
        words = [("ミズ", 0.3, 0.8), ("オ", 0.8, 1.0)]
        utt = Utterance(Path("a.wav"), words, [], "s", "dev", ["水を", "飲む"])
        assert make_mismatches(utt, ["水を", "飲む", "犬"])["match"] == ["水を", "飲む"]


def _mora(text, start, end):
    return UnitAlignment(text, None, start, end, None if start is None else 1.0,
                         "unaligned" if start is None else "aligned")


class TestMatchMorae:
    def test_edges_between_and_inside_our_words(self):
        """きょうしつに is one word of sherox, and キョーシツ + ニ in the reference."""
        ours = [[_mora("きょ", 0.15, 0.2), _mora("う", 0.3, 0.32), _mora("し", 0.4, 0.42),
                 _mora("つ", 0.5, 0.55), _mora("に", 0.65, 0.7)]]
        rows = match_morae([("キョーシツ", 0.1, 0.6), ("ニ", 0.6, 0.8)], ours)
        assert [(side, round(error, 3), inside) for side, error, inside in rows] == [
            ("start", 0.05, False), ("end", -0.05, True), ("start", 0.05, True),
            ("end", -0.1, False)]

    def test_particles_and_punctuation(self):
        ours = [[_mora("わ", 0.1, 0.2), _mora("は", 0.3, 0.4), _mora("、", None, None)],
                [_mora("を", 0.5, 0.6)]]
        rows = match_morae([("ワ", 0.1, 0.2), ("ワ", 0.3, 0.4), ("オ", 0.5, 0.6)], ours)
        assert [side for side, _, _ in rows] == ["start", "end"] * 3
        assert all(error == 0 for _, error, _ in rows)

    def test_other_reading_and_unaligned_morae_are_left_out(self):
        """An edge counts only where both sides have the same sound."""
        words = [("アス", 0.0, 0.4), ("ニ", 0.4, 0.6)]
        ours = [[_mora("あ", 0.0, 0.1), _mora("し", 0.1, 0.2), _mora("た", 0.2, 0.4)],
                [_mora("に", None, None)]]
        assert match_morae(words, ours) == [("start", 0.0, False)]


@pytest.mark.parametrize("options", [["--timit", "x"], ["--wildphonemes", "x"]])
def test_morae_need_japanese_from_wildphonemes(monkeypatch, capsys, options):
    monkeypatch.setattr(sys, "argv", ["benchmark_align.py", "morae", *options])
    with pytest.raises(SystemExit) as exc:
        benchmark_align.main()
    assert exc.value.code == 2
    assert "--language ja" in capsys.readouterr().err
