"""Tests for alignment quality diagnostics (no real model required)."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import sherox.align as align_module
from benchmark_align import (
    Utterance,
    best_threshold,
    common_voice_split,
    detection_metrics,
    load_common_voice,
    load_corpus,
    make_mismatches,
)
from sherox import AlignmentError, ConfigError
from sherox.alignment import ctc, japanese, quality
from sherox.alignment.quality import align_tokens

from .test_align import FakeBackend, _write_wav
from .test_alignment_ctc import _emissions, _fake_ort, _make_model_dir
from .test_alignment_japanese import real_dictionary  # noqa: F401 (fixture)

ENGLISH_VOCAB = {"<pad>": 0, "|": 1, "'": 2,
                 **{c: i for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ", 3)}}
KANA_VOCAB = {"[PAD]": 0, **{c: i for i, c in enumerate(
    "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめも"
    "やゆよらりるれろわをんっゃゅょがぎぐげござじずぜぞだづでどばびぶべぼー", 1)}}


def _path(heard: str, vocab: dict) -> list[int]:
    """Frames that spell ``heard``: 20 ms per character, 20 ms of blank after it.

    A space is a word delimiter if there is one, ``_`` is 0.2 s of silence.
    """
    path = [0]
    for ch in heard:
        path += [0] * 10 if ch == "_" else [vocab.get("|" if ch == " " else ch, 0), 0]
    return path


def _speaking(tmp_path, heard: str, vocab=ENGLISH_VOCAB, language="en"):
    """A backend whose model hears ``heard``, and audio of the right length."""
    path = _path(heard, vocab)
    ort = _fake_ort([0])
    ort.InferenceSession.return_value._logits = _emissions(
        path, max(vocab.values()) + 1, p=0.9999)[None]          # as confident as real models
    tmp_path.mkdir(exist_ok=True)
    with patch.object(ctc, "_require_onnxruntime", return_value=ort):
        be = ctc.CtcOnnxBackend(model_dir=str(_make_model_dir(tmp_path, vocab)), language=language)
    return be, np.zeros(len(path) * 320 + 80, np.float32)


def _logits(be) -> np.ndarray:
    """The (writable) frames that the fake model returns."""
    return be._session._logits[0]


def _diagnose(tmp_path, heard, transcript, vocab=ENGLISH_VOCAB, language="en"):
    be, audio = _speaking(tmp_path, heard, vocab, language)
    words = transcript.split()
    out = be.align_detailed(audio, 16000, words, language, diagnostics=True)
    assert [w.word for w in out.words] == words
    assert [w.word for w in out.diagnostics.words] == words
    assert out.words == be.align(audio, 16000, words, language)     # nothing else changes
    return out.diagnostics


def _issues(d):
    return {w.word: w.issues for w in d.words if w.issues}


class TestAlignTokens:
    @staticmethod
    def _align(expected: str, heard: str):
        words = expected.split()
        pairs = align_tokens([{c} for w in words for c in w],
                             [k == 0 for w in words for k in range(len(w))],
                             [{c} for c in heard])
        flat = "".join(words)
        return ["".join(x) for x in zip(*(
            (flat[i] if i is not None else "-", heard[j] if j is not None else "-")
            for i, j, _ in pairs))]

    def test_missing_word_is_not_spread_over_its_neighbours(self):
        assert self._align("SAID THAT THE", "SAIDTHE") == ["SAIDTHATTHE", "SAID----THE"]

    def test_added_word_is_not_put_inside_another(self):
        assert self._align("SAID THE", "SAIDTHATTHE") == ["SAID----THE", "SAIDTHATTHE"]

    def test_substitution_and_empty_sides(self):
        assert self._align("CAT", "COT") == ["CAT", "COT"]
        assert self._align("AB", "") == ["AB", "--"]
        assert self._align("", "AB") == ["--", "AB"]
        assert align_tokens([], [], []) == []

    def test_variants_match(self):
        assert align_tokens([{"う", "お"}], [True], [{"お"}]) == [(0, 0, True)]


class TestDiagnose:
    def test_matching_transcript_is_ok(self, tmp_path):
        d = _diagnose(tmp_path, "THE QUICK BROWN FOX", "The quick, brown fox!")
        assert (d.verdict, _issues(d), d.extra_speech) == ("ok", {}, [])
        out = d.to_dict()
        assert (out["version"], out["coverage"], out["match_rate"]) == (1, 1.0, 1.0)
        assert out["unsupported"] == {}                 # punctuation is not an issue
        assert out["words"][1] == {
            "index": 1, "word": "quick,", "expected": "QUICK", "heard": "QUICK",
            "coverage": 1.0, "unsupported": [], "match_rate": 1.0, "log_ratio": 0.0, "issues": []}
        json.dumps(out)

    def test_word_that_was_not_said(self, tmp_path):
        d = _diagnose(tmp_path, "THE_BROWN FOX", "the quick brown fox")
        assert d.verdict == "mismatch"
        assert _issues(d)["quick"][0] == "omission"
        assert _issues(d)["the"] == _issues(d)["brown"] == ["near_mismatch"]
        assert d.words[1].heard == "" and d.words[1].match_rate == 0

    def test_word_missing_from_the_transcript(self, tmp_path):
        d = _diagnose(tmp_path, "THE QUICK BROWN FOX", "the brown fox")
        assert d.verdict == "mismatch"
        (extra,) = d.extra_speech
        assert (extra.after_index, extra.heard) == (0, "QUICK")
        assert 0.1 < extra.start < extra.end < 0.6
        assert _issues(d) == {"the": ["near_mismatch"], "brown": ["near_mismatch"]}

    def test_extra_speech_at_both_ends(self, tmp_path):
        d = _diagnose(tmp_path, "WELL THE FOX RUNS", "the fox")
        assert [(e.after_index, e.heard) for e in d.extra_speech] == [(-1, "WELL"), (1, "RUNS")]

    def test_replaced_word(self, tmp_path):
        d = _diagnose(tmp_path, "THE CUMBERSOME FOX", "the quick fox")
        assert _issues(d)["quick"][0] == "substitution"
        assert d.words[1].heard == "CUMBERSOME" and d.extra_speech == []

    def test_repeated_word_said_once(self, tmp_path):
        d = _diagnose(tmp_path, "NEVER SAY_NEVER", "never never say never")
        issues = [w.issues for w in d.words]
        assert sum("omission" in i for i in issues) == 1 and d.extra_speech == []

    @pytest.mark.parametrize("heard", ["", "_____"])
    def test_silence(self, tmp_path, heard):
        d = _diagnose(tmp_path, heard + "__", "the fox")
        assert d.verdict == "mismatch" and d.heard == ""
        assert "only 0% of the transcript was heard" in d.summary()

    def test_noise(self, tmp_path):
        be, audio = _speaking(tmp_path, "THE QUICK FOX________")
        frames = _logits(be)
        frames[:] = np.random.default_rng(0).normal(size=frames.shape)
        words = ["the", "quick", "fox"]
        out = be.align_detailed(audio, 16000, words, "en", diagnostics=True)
        assert out.diagnostics.verdict == "mismatch" and [w.word for w in out.words] == words

    @pytest.mark.parametrize("sample", [np.nan, np.inf])
    def test_audio_that_is_not_finite(self, tmp_path, sample):
        be, audio = _speaking(tmp_path, "THE CAT")
        audio[5] = sample
        for words in (["the", "cat"], ["!!"]):
            with pytest.raises(AlignmentError, match="NaN"):
                be.align_detailed(audio, 16000, words, "en", diagnostics=True)

    def test_exactly_half_was_heard(self, tmp_path):
        # 2/3 + 2/3 + 0/2: rates rounded for the output must not add up to more than half.
        d = _diagnose(tmp_path, "AB_DE_XYXY", "abc def gh")
        assert d.match_rate == 0.5 and d.verdict == "mismatch"

    def test_single_misheard_letters_are_tolerated(self, tmp_path):
        d = _diagnose(tmp_path, "THE QUIK BROWN FOXS", "the quick brown fox")
        assert d.verdict == "ok" and d.extra_speech == []

    def test_unsupported_characters_are_not_hidden(self, tmp_path):
        d = _diagnose(tmp_path, "CAF AT SEVEN", "café at 7 — seven")
        assert d.verdict == "incomplete"
        cafe, _, seven, dash, _ = d.words
        assert (cafe.coverage, cafe.unsupported) == (0.75, ["é"])
        assert (seven.coverage, seven.match_rate, seven.heard) == (0.0, None, None)
        assert cafe.issues == seven.issues == ["unsupported_characters"]
        assert dash.coverage is None and dash.issues == []      # nothing to say
        assert d.to_dict()["unsupported"] == {"é": 1, "7": 1}
        assert d.to_dict()["coverage"] == round(10 / 12, 4)

    @pytest.mark.parametrize("heard, transcript, index", [
        ("AT FIVE OCLOCK", "at 5 oclock", 1), ("FIVE CATS", "5 cats", 0), ("SEVEN", "7", 0),
        ("ROOM FIVE", "room 5", 1), ("SECTION FIVE B", "section 5b", 1),
    ])
    def test_speech_at_an_unsupported_word_is_not_extra(
            self, tmp_path, heard, transcript, index):
        d = _diagnose(tmp_path, heard, transcript)
        assert d.verdict == "incomplete" and d.extra_speech == []
        assert d.words[index].heard.startswith(("FIVE", "SEVEN"))
        json.dumps(d.to_dict())

    @pytest.mark.parametrize("heard, transcript, after", [
        ("I SAW A CAFE AND THEN WE ALL WENT HOME", "I saw a café", 3),
        ("AT FIVE AND THEN WE ALL WENT HOME", "at 5", 0),
    ])
    def test_a_word_does_not_explain_a_whole_sentence(self, tmp_path, heard, transcript, after):
        d = _diagnose(tmp_path, heard, transcript)
        assert d.verdict == "mismatch"
        (extra,) = d.extra_speech
        assert extra.after_index == after and extra.heard.endswith("THENWEALLWENTHOME")

    def test_a_replaced_word_does_not_explain_a_whole_sentence(self, tmp_path):
        d = _diagnose(tmp_path, "WE SAW THE FOX AND THEN ALL OF US WENT HOME", "we saw the jug home")
        jug = d.words[3]
        assert "substitution" in jug.issues and len(jug.heard) <= 3 + quality.MAX_REPLACEMENT
        assert [e.heard for e in d.extra_speech] == ["THEFOXAND"]

    def test_extra_speech_inside_a_word(self, tmp_path):
        d = _diagnose(tmp_path, "COME IN THE OLD BIG HOUSE TO PARIS", "come into paris")
        assert d.verdict == "mismatch"
        assert [(e.after_index, e.heard) for e in d.extra_speech] == [(1, "THEOLDBIGHOUSE")]
        assert d.words[1].heard == "INTO"

    def test_stray_letter_inside_a_word_is_tolerated(self, tmp_path):
        d = _diagnose(tmp_path, "THE QUIXCK FOX", "the quick fox")
        assert d.verdict == "ok" and d.words[1].heard == "QUIXCK"

    def test_delimiter_frames_are_not_evidence(self, tmp_path):
        be, audio = _speaking(tmp_path, "THEA ACAT")
        for frame in (7, 11):                       # the stray As, barely above blank
            _logits(be)[frame] = np.log(1e-6)
            _logits(be)[frame, ENGLISH_VOCAB["A"]] = np.log(0.55)
            _logits(be)[frame, 0] = np.log(0.45)
        d = be.align_detailed(audio, 16000, ["the", "cat"], "en", diagnostics=True).diagnostics
        assert d.heard == "THEAACAT" and d.verdict == "ok" and d.log_ratio > -1

    def test_a_space_as_delimiter_is_not_heard(self, tmp_path):
        vocab = {" " if c == "|" else c: i for c, i in ENGLISH_VOCAB.items()}
        be, audio = _speaking(tmp_path, "THE_A_QUICK FOX", vocab)
        _logits(be)[7, vocab[" "]] = _logits(be)[7].max() + 5
        d = be.align_detailed(
            audio, 16000, ["the", "quick", "fox"], "en", diagnostics=True).diagnostics
        assert d.heard == "THEAQUICKFOX" and d.verdict == "ok"

    def test_one_misheard_letter_of_a_short_transcript(self, tmp_path):
        d = _diagnose(tmp_path, "O", "oh")
        assert d.match_rate == 0.5 and d.verdict == "ok"
        # But silence is not "oh", either.
        assert _diagnose(tmp_path / "silence", "__", "oh").verdict == "mismatch"

    @pytest.mark.parametrize("transcript", [
        "♪ play music ♪", "play → music ©", "❤️ play music 🎵"])
    def test_decoration_is_not_speech(self, tmp_path, transcript):
        d = _diagnose(tmp_path, "PLAY MUSIC", transcript)
        assert d.verdict == "ok" and d.to_dict()["unsupported"] == {}

    @pytest.mark.parametrize("symbol", ["%", "$", "€", "+", "°"])
    def test_symbols_that_are_read_aloud_are_unsupported(self, tmp_path, symbol):
        assert _diagnose(tmp_path, "PLAY", f"play {symbol}").verdict == "incomplete"

    def test_long_hole_inside_a_word(self, tmp_path):
        d = _diagnose(tmp_path, "THE QU____ICK FOX", "the quick fox")
        # Only a hint about the boundaries: the words do match.
        assert _issues(d) == {"quick": ["long_gap"]} and d.verdict == "ok"


class TestJapanese:
    def _run(self, tmp_path, heard, words):
        return _diagnose(tmp_path, heard, words, KANA_VOCAB, "ja")

    @pytest.mark.parametrize("heard, written", [
        ("わたしわ", "わたしは"), ("とおきょおえ", "とーきょーへ"), ("せんせえ", "せんせい"),
        ("つずき", "つづき"), ("みずお", "みずを"), ("らーめん", "ラーメン"),
    ])
    def test_spelling_variants_are_not_errors(self, tmp_path, heard, written):
        d = self._run(tmp_path, heard, written)
        assert d.verdict == "ok" and d.to_dict()["match_rate"] == 1.0

    def test_a_different_word_is_an_error(self, tmp_path):
        d = self._run(tmp_path, "わたしはりんごがすき", "わたしは ばななが すき")
        assert d.verdict == "mismatch" and "ばななが" in d.summary()

    def test_partly_latin_word_is_reported(self, tmp_path):
        with patch.object(japanese, "readings", side_effect=lambda words, **_: words):
            d = self._run(tmp_path, "をみる", "YouTubeを みる")
        assert _issues(d) == {"YouTubeを": ["unsupported_characters"]}
        assert d.words[0].coverage == 0.125

    @pytest.mark.parametrize("heard, words, spoken", [
        ("じょーじだぶりゅーぶっしゅ", "ジョージ・ W・ ブッシュ", "だぶりゅー"), ("えっくすせん", "X線", "えっくすせん"),
    ])
    def test_long_letter_names_are_not_extra(self, tmp_path, heard, words, spoken):
        with patch.object(japanese, "readings", side_effect=lambda ws, **_: [
                {"ジョージ・": "じょーじ", "ブッシュ": "ぶっしゅ", "X線": "Xせん"}.get(w, w) for w in ws]):
            d = self._run(tmp_path, heard, words)
        assert d.verdict == "incomplete" and d.extra_speech == []
        assert spoken in [w.heard for w in d.words]

    @pytest.mark.parametrize("heard, words", [
        ("さくじつあいました", "昨日 会いました"), ("さくじつ", "昨日"), ("さくじつ", "「昨日」、"),
        ("こんにちわはれ", "今日は 晴れ"),
    ])
    def test_another_dictionary_reading_is_not_an_error(
            self, tmp_path, real_dictionary, heard, words):
        d = self._run(tmp_path, heard, words)
        assert (d.verdict, d.extra_speech, d.match_rate) == ("ok", [], 1.0)
        assert d.words[0].issues[0] == "other_reading"
        assert d.to_dict()["issue_counts"]["other_reading"] == 1
        assert all("near_mismatch" not in w.issues for w in d.words)

    @pytest.mark.parametrize("heard", ["らいねんあいました", "さくばんあいました", "あいました"])
    def test_a_word_that_is_not_another_reading_is_an_error(
            self, tmp_path, real_dictionary, heard):
        d = self._run(tmp_path, heard, "昨日 会いました")
        assert d.verdict == "mismatch" and "other_reading" not in d.words[0].issues

    def test_partly_latin_words_need_no_dictionary(self, tmp_path):
        with patch.dict("sys.modules", {"fugashi": None}):
            d = self._run(tmp_path, "ばななみる", "TVでした みる")
        assert "substitution" in d.words[0].issues

    def test_sound_variants(self):
        def same(a, b):
            va, vb = japanese.sound_variants(list(a)), japanese.sound_variants(list(b))
            return all(set(x) & set(y) for x, y in zip(zip(*va), zip(*vb), strict=True))
        assert same("とおり", "とーり") and same("ねぇ", "ねえ") and same("ねぇ", "ねー")
        assert same("がっこうへ", "がっこおえ")
        assert not same("はな", "わな") and not same("おじさん", "おにさん")


class TestCli:
    @pytest.fixture
    def run(self, tmp_path, capsys):
        def run(heard, transcript, *extra):
            be, audio = _speaking(tmp_path / "model", heard)
            wav, txt, out = tmp_path / "a.wav", tmp_path / "t.txt", tmp_path / "o.json"
            _write_wav(wav, seconds=audio.size / 16000)
            txt.write_text(transcript)
            argv = ["sherox.align", "--wav", str(wav), "--transcript", str(txt),
                    "--output", str(out), *extra]
            code = 0
            with patch("sys.argv", argv), patch.object(
                    align_module, "get_backend", lambda *_a, **_k: be):
                try:
                    align_module.main()
                except SystemExit as e:
                    code = e.code
            data = json.loads(out.read_text()) if out.exists() else None
            return code, data, " ".join(capsys.readouterr().err.split())
        return run

    def test_off_by_default(self, run):
        code, data, err = run("THE CAT", "the dog")
        assert code == 0 and "diagnostics" not in data and "units" not in data
        assert "[warn]" not in err

    def test_warn(self, run):
        code, data, err = run("THE CAT", "the dog", "--quality-check")
        assert code == 0 and data["diagnostics"]["verdict"] == "mismatch"
        assert "[warn] Quality check: mismatch: " in err
        assert "1 heard differently (dog)" in err

    def test_warn_is_silent_when_ok(self, run):
        code, data, err = run("THE CAT", "the cat", "--quality-check", "warn")
        assert code == 0 and data["diagnostics"]["verdict"] == "ok" and "[warn]" not in err

    def test_fail_writes_nothing(self, run):
        code, data, err = run("THE CAT", "the dog", "--quality-check", "fail")
        assert code == 1 and data is None
        assert "[error] Quality check failed (mismatch)" in err and "--quality-check warn" in err

    def test_fail_passes_when_ok(self, run):
        code, data, _ = run("THE CAT", "the cat", "--quality-check", "fail")
        assert code == 0 and data["diagnostics"]["verdict"] == "ok"

    def test_backend_without_quality_check(self, run):
        with patch.object(align_module, "backend_class", return_value=FakeBackend):
            code, data, err = run("THE CAT", "the cat", "--quality-check")
        assert code == 1 and data is None and "has no quality check" in err


def test_backend_that_only_aligns_rejects_the_check():
    be = FakeBackend()
    audio = np.zeros(1600, np.float32)
    assert be.align_detailed(audio, 16000, ["hi"], "en").words[0].word == "hi"
    with pytest.raises(ConfigError, match="quality check"):
        be.align_detailed(audio, 16000, ["hi"], "en", diagnostics=True)
    with pytest.raises(ConfigError, match="token units"):
        be.align_detailed(audio, 16000, ["hi"], "en", units="token")


class TestBenchmark:
    def test_mismatches_change_one_word(self):
        utt = Utterance(Path("u.wav"), [(w, 0, 1) for w in "a b c d".split()], [], "s", "dev")
        out = make_mismatches(utt, ["a", "x"])
        assert out == make_mismatches(utt, ["a", "x"])          # reproducible
        assert out["match"] == ["a", "b", "c", "d"]
        assert [len(out[k]) for k in ("removed", "added", "replaced")] == [3, 5, 4]
        assert out["added"].count("x") == out["replaced"].count("x") == 1
        utt.words = [("a", 0, 1)]
        assert set(make_mismatches(utt, ["a", "x"])) == {"match", "added", "replaced"}

    def test_common_voice_with_textgrids(self, tmp_path):
        def grid(*rows):
            tier = "".join(f'        intervals [1]:\n            xmin = {s} \n'
                           f'            xmax = {e} \n            text = "{w}" \n'
                           for w, s, e in rows)
            return ('    item [1]:\n        name = "words" \n        xmin = 0 \n'
                    f'        xmax = 9 \n{tier}'
                    '    item [2]:\n        name = "phones" \n        intervals [1]:\n'
                    '            xmin = 0 \n            xmax = 9 \n            text = "k" \n')

        (tmp_path / "textgrids").mkdir()
        rows = ["client_id\tpath\tsentence"]
        for speaker, clip, first in [("a", 1, "old"), ("a", 7, "satu"), ("a", 8, "<unk>"),
                                     ("a", 9, "dua"), ("a", 10, "tiga"), ("b", 11, "empat")]:
            rows.append(f'{speaker}\tcv_{clip}.mp3\t"x')
            (tmp_path / "textgrids" / f"cv_{clip}.TextGrid").write_text(
                grid(("", 0, 0.5), (first, 0.5, 1.25), ("ini", 1.25, 2)))
        rows.append("b\tcv_12.mp3\tno TextGrid")
        (tmp_path / "test.tsv").write_text("\n".join(rows) + "\n")

        corpus = load_common_voice(tmp_path, min_clip=5, per_speaker=2)
        assert [(u.speaker, u.wav.name) for u in corpus] == [
            ("a", "cv_7.mp3"), ("a", "cv_9.mp3"), ("b", "cv_11.mp3")]
        assert corpus[0].words == [("satu", 0.5, 1.25), ("ini", 1.25, 2.0)]
        assert corpus[0].phones == []

        # Leaving out a speaker must not move the others between dev and test.
        everyone = {u.speaker: u.split for u in load_common_voice(tmp_path)}
        assert set(everyone) == {"a", "b"}
        assert [(u.speaker, u.split) for u in load_common_voice(tmp_path, min_clip=11)] == [
            ("b", everyone["b"])]

    def test_common_voice_halves(self):
        halves = [common_voice_split(f"speaker {i}") for i in range(1000)]
        assert set(halves) == {"dev", "test"} and 450 < halves.count("dev") < 550

    def test_timit_halves_are_every_other_speaker(self, tmp_path):
        # The thresholds in quality.py were tuned on this dev half.
        for speaker in ("dr1", "dr2", "dr3", "dr4"):
            (tmp_path / speaker).mkdir()
            for suffix, text in ((".wav", ""), (".wrd", "0 16000 a\n"), (".phn", "0 16000 ah\n")):
                (tmp_path / speaker / f"si1{suffix}").write_text(text)
        corpus = load_corpus(tmp_path)
        assert [(u.speaker, u.split) for u in corpus] == [
            ("dr1", "dev"), ("dr2", "test"), ("dr3", "dev"), ("dr4", "test")]
        assert corpus[0].words == [("a", 0.0, 1.0)] and corpus[0].phones == [({"AH"}, 0.0, 1.0)]

    def test_metrics(self):
        truth = np.array([True, True, True, False, False])
        m = detection_metrics(truth, np.array([True, True, False, True, False]))
        assert m["precision"] == m["recall"] == pytest.approx(2 / 3)
        assert m["false-positive rate"] == 0.5
        assert best_threshold(truth, np.array([0.1, 0.2, 0.3, 0.8, 0.9])) == 0.3
