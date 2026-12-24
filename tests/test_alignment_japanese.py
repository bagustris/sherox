"""Tests for Japanese forced alignment (no model; the dictionary is optional)."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import sherox.align as align_module
from sherox import ConfigError
from sherox.alignment import ctc, japanese

from .test_align import FakeBackend, _write_wav
from .test_alignment_ctc import _fake_ort, _make_model_dir

HIRAGANA_VOCAB = {"[PAD]": 0, "|": 1, "わ": 2, "た": 3, "し": 4, "は": 5, "ー": 6, "あ": 7}


def _tok(surface, pos, kana=None):
    return SimpleNamespace(surface=surface, feature=SimpleNamespace(pos1=pos, kana=kana))


@pytest.fixture
def real_dictionary():
    pytest.importorskip("fugashi")
    pytest.importorskip("unidic_lite")


class TestWithoutDictionary:
    """Everything here must work with only sherox[align] installed."""

    @pytest.fixture(autouse=True)
    def no_fugashi(self):
        with patch.dict("sys.modules", {"fugashi": None}):
            yield

    def test_kana_words_need_no_dictionary(self):
        assert japanese.readings(["ラーメン、", "は", "ＯＫ"]) == ["らーめん、", "は", "OK"]

    def test_kanji_and_segmentation_have_install_hint(self):
        for call in (lambda: japanese.readings(["学校"]), lambda: japanese.segment("はい")):
            with pytest.raises(ConfigError, match=r"sherox\[align-ja\]"):
                call()

    @pytest.mark.parametrize("n, kana", [
        (0, "ぜろ"), (10, "じゅう"), (300, "さんびゃく"), (608, "ろっぴゃくはち"),
        (3800, "さんぜんはっぴゃく"), (10000, "いちまん"), (20015, "にまんじゅうご"),
    ])
    def test_number_reading(self, n, kana):
        assert japanese.number_reading(n) == kana


class TestSegmentAndReadingsWithFakeTagger:
    def test_glues_particles_and_punctuation(self):
        toks = [_tok("「", "補助記号"), _tok("本", "名詞"), _tok("」", "補助記号"),
                _tok("を", "助詞"), _tok("お", "接頭辞"), _tok("読み", "動詞"),
                _tok("です", "助動詞"), _tok("。", "補助記号")]
        with patch.object(japanese, "_require_tagger", return_value=lambda _t: toks):
            assert japanese.segment("「本」をお読みです。") == ["「本」を", "お読みです。"]

    def test_readings_follow_the_word_boundaries(self):
        toks = [_tok("私", "代名詞", "ワタクシ"), _tok("は", "助詞", "ハ"),
                _tok("本", "名詞", "ホン")]
        with patch.object(japanese, "_require_tagger", return_value=lambda _t: toks):
            assert japanese.readings(["私は", "本"]) == ["わたしは", "ほん"]


class TestRealDictionary:
    @pytest.mark.parametrize("text, words", [
        ("私は学校へ行きました。", ["私は", "学校へ", "行きました。"]),
        ("「はい」と言った。", ["「はい」と", "言った。"]),
        ("3,300円です", ["3,300", "円です"]),
        ("元気？　はい", ["元気？", "はい"]),
    ])
    def test_segment(self, real_dictionary, text, words):
        assert japanese.segment(text) == words

    @pytest.mark.parametrize("word, kana", [
        ("今日は", "きょうは"), ("お母さんは", "おかあさんは"), ("兄さん", "にいさん"),
        ("3人", "さんにん"), ("3,300円", "さんぜんさんびゃくえん"), ("学校へ", "がっこうへ"),
    ])
    def test_readings(self, real_dictionary, word, kana):
        assert japanese.readings([word]) == [kana]

    def test_one_reading_per_word(self, real_dictionary):
        words = ["私は", "", "YouTubeを", "%", "見ます。"]
        out = japanese.readings(words)
        assert len(out) == len(words)
        assert (out[0], out[1], out[4]) == ("わたしは", "", "みます。")


class TestBackend:
    # わ た し | は
    PATH = [0, 2, 3, 4, 1, 5, 0, 0, 0, 0]

    def _be(self, tmp_path, vocab=HIRAGANA_VOCAB):
        d = _make_model_dir(tmp_path, vocab)
        with patch.object(ctc, "_require_onnxruntime", return_value=_fake_ort(self.PATH)):
            return ctc.CtcOnnxBackend(model_dir=str(d), language="ja")

    def test_words_are_aligned_by_reading_and_reported_as_written(self, tmp_path):
        be = self._be(tmp_path)
        with patch.object(japanese, "readings", return_value=["わたし", "は"]):
            out = be.align(np.zeros(1600, np.float32), 16000, ["私", "は"], "ja")
        assert [(w.word, w.status, w.start) for w in out] == [
            ("私", "aligned", 0.01), ("は", "aligned", 0.05)]

    def test_readings_only_for_japanese_and_hiragana_models(self, tmp_path):
        be = self._be(tmp_path)
        with patch.object(japanese, "readings") as readings:
            be.align(np.zeros(1600, np.float32), 16000, ["は"], "en")
            be.hiragana_only = False
            be.align(np.zeros(1600, np.float32), 16000, ["は"], "ja")
        readings.assert_not_called()

    def test_kanji_vocabulary_is_not_hiragana_only(self, tmp_path):
        assert self._be(tmp_path, {**HIRAGANA_VOCAB, "私": 8}).hiragana_only is False

    def test_default_model_follows_the_language(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SHEROX_CACHE_DIR", str(tmp_path))
        urls = []

        def fake_download(url, dest, to_stderr=False):
            urls.append(url)
            dest.write_text(json.dumps(HIRAGANA_VOCAB))

        with patch.object(ctc, "_download_file", fake_download), \
                patch.object(ctc, "_require_onnxruntime", return_value=_fake_ort([0])):
            be = ctc.CtcOnnxBackend(language="Japanese")
        assert be.model_dir == tmp_path / "wav2vec2-japanese-hiragana-onnx"
        assert be.model_name == "wav2vec2-japanese-hiragana"
        assert urls and all("japanese-hiragana" in u for u in urls)
        with pytest.raises(ConfigError, match="not supported"):
            be.align(np.zeros(1600, np.float32), 16000, ["hi"], "en")


class TestCli:
    def _words(self, tmp_path, *extra):
        wav, txt = tmp_path / "a.wav", tmp_path / "t.txt"
        _write_wav(wav)
        txt.write_text("私は 行きます\n", encoding="utf-8")
        argv = ["sherox.align", "--wav", str(wav), "--transcript", str(txt),
                "--output", str(tmp_path / "o.json"), *extra]
        with patch("sys.argv", argv), \
                patch.object(align_module, "get_backend", lambda n, **kw: FakeBackend(**kw)), \
                patch.object(japanese, "segment", return_value=["SEG"]):
            align_module.main()
        return FakeBackend.seen[2]

    def test_japanese_is_segmented(self, tmp_path):
        assert self._words(tmp_path, "--language", "ja") == ["SEG"]

    def test_pretokenized_keeps_whitespace_words(self, tmp_path):
        assert self._words(tmp_path, "--language", "ja", "--pretokenized") == ["私は", "行きます"]

    def test_other_languages_are_not_segmented(self, tmp_path):
        assert self._words(tmp_path) == ["私は", "行きます"]
