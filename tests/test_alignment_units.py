"""Tests for sub-word units: tokens, morae and phones."""
import json
import re
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import sherox.align as align_module
from benchmark_align import fold_phones
from sherox import AlignmentError, ConfigError
from sherox.align import load_audio
from sherox.alignment import get_backend, japanese, sphinx

from .test_align import DATA, _write_wav
from .test_alignment_japanese import real_dictionary  # noqa: F401 (fixture)
from .test_alignment_quality import KANA_VOCAB, _speaking


def _units(tmp_path, heard, words, unit, **kw):
    be, audio = _speaking(tmp_path, heard, **kw)
    language = kw.get("language", "en")
    out = be.align_detailed(audio, 16000, words, language, units=unit)
    assert out.words == be.align(audio, 16000, words, language)
    assert [w.index for w in out.units.words] == list(range(len(words)))
    for word, detail in zip(out.words, out.units.words):
        times = [(u.start, u.end) for u in detail.units if u.status == "aligned"]
        for u in detail.units:
            assert (u.start is None) == (u.end is None) == (u.score is None) == (
                u.status == "unaligned")
        assert times == sorted(times)
        if times and detail.coverage == 1:
            assert (times[0][0], times[-1][1]) == (word.start, word.end)
    return out.units


class TestTokens:
    def test_letters_keep_their_place_in_the_word(self, tmp_path):
        tier = _units(tmp_path, "HELLO CAF", ["“Hello,", "café"], "token")
        assert (tier.type, tier.notation, tier.timing) == ("token", "grapheme", "emission")
        hello, cafe = tier.words
        assert [(u.unit, u.offset) for u in hello.units] == list(zip("HELLO", range(1, 6)))
        assert hello.spoken == "HELLO" and hello.source == "spelling" and not hello.ambiguous
        # Repeated letters are separate units with their own time.
        assert hello.units[2].end <= hello.units[3].start
        # The unknown letter is listed, without a time.
        assert (cafe.units[3].unit, cafe.units[3].offset, cafe.units[3].status) == (
            "é", 3, "unaligned")
        assert cafe.coverage == 0.75

    def test_words_without_units(self, tmp_path):
        tier = _units(tmp_path, "A", ["A", "—", "7"], "token")
        assert (tier.words[1].units, tier.words[1].source) == ([], None)
        assert [u.unit for u in tier.words[2].units] == ["7"]
        out = tier.to_dict()
        assert (out["version"], out["num_units"], out["num_unaligned"]) == (1, 2, 1)
        assert out["words"][1]["coverage"] == 0.0

    def test_offsets_when_normalisation_changes_the_length(self, tmp_path):
        # "e" + combining accent (as in file names on macOS), both ways to write it
        for name, cafe in (("nfd", "cafe\u0301"), ("nfc", "caf\u00e9")):
            tier = _units(tmp_path / name, "CAF", [cafe], "token")
            assert tier.words[0].source == "spelling"
            assert [(u.unit, u.offset) for u in tier.words[0].units] == [
                ("C", 0), ("A", 1), ("F", 2), ("é", 3)]
        # NFKC makes a space and an accent of ´
        with patch.dict("sys.modules", {"fugashi": None, "unidic_lite": None}):
            tier = _units(tmp_path / "face", "はい", ["はい(´・ω・｀)"], "mora", vocab=KANA_VOCAB,
                          language="ja")
        assert (tier.words[0].source, tier.lexicon) == ("spelling", None)
        assert [u.offset for u in tier.words[0].units][:2] == [0, 1]
        word = "ﬁﬂ"                                 # two ligatures, four letters
        tier = _units(tmp_path, "FIFL", [word], "token")
        assert [(u.unit, u.offset) for u in tier.words[0].units] == [
            ("F", 0), ("I", 0), ("F", 1), ("L", 1)]


class TestMorae:
    def _morae(self, tmp_path, heard, words, unit="mora", **readings):
        with patch.object(japanese, "readings",
                          side_effect=lambda ws, **_: [readings.get(w, w) for w in ws]), \
                patch.object(japanese, "has_other_readings", side_effect=lambda w: w == "今日"), \
                patch.object(japanese, "dictionary_name", return_value="unidic"):
            return _units(tmp_path, heard, words, unit, vocab=KANA_VOCAB, language="ja")

    @pytest.mark.parametrize("word, morae", [
        ("きょう", ["きょ", "う"]), ("がっこう", ["が", "っ", "こ", "う"]),
        ("しんぶん", ["し", "ん", "ぶ", "ん"]), ("らーめん", ["ら", "ー", "め", "ん"]),
        ("です", ["で", "す"]),                     # す is a mora even if devoiced
    ])
    def test_split(self, tmp_path, word, morae):
        tier = self._morae(tmp_path, word, [word])
        assert (tier.type, tier.notation) == ("mora", "kana")
        assert [u.unit for u in tier.words[0].units] == morae
        assert tier.words[0].coverage == 1

    def test_contracted_sound_spans_both_kana(self, tmp_path):
        tokens = self._morae(tmp_path / "t", "きょう", ["きょう"], "token").words[0].units
        mora = self._morae(tmp_path / "m", "きょう", ["きょう"]).words[0].units[0]
        assert [t.unit for t in tokens] == ["き", "ょ", "う"]
        assert (mora.start, mora.end) == (tokens[0].start, tokens[1].end)

    @pytest.mark.parametrize("kana, morae", [
        ("ねぇ", ["ね", "ぇ"]), ("ふぁん", ["ふぁ", "ん"]), ("てぃー", ["てぃ", "ー"]),
        ("ウィ", ["ウィ"]), ("きゃぁ", ["きゃ", "ぁ"]), ("んっ", ["ん", "っ"]),
        ("ゃ", ["ゃ"]), ("ーゃ", ["ー", "ゃ"]), ("ABを", ["AB", "を"]), ("", []),
        # A small vowel joins only the kana that it makes a new sound with.
        ("でしょぅ", ["で", "しょ", "ぅ"]), ("やばぃ", ["や", "ば", "ぃ"]), ("わるぃ", ["わ", "る", "ぃ"]),
        ("なぁぃ", ["な", "ぁ", "ぃ"]), ("だょ", ["だ", "ょ"]), ("ありがとぅ", ["あ", "り", "が", "とぅ"]),
        ("クヮルテット", ["クヮ", "ル", "テ", "ッ", "ト"]), ("ヴュー", ["ヴュ", "ー"]),
        ("ツューヌィ", ["ツュ", "ー", "ヌィ"]), ("つょぃ", ["つ", "ょ", "ぃ"]),
    ])
    def test_mora_starts(self, kana, morae):
        out = []
        for ch, start in zip(kana, japanese.mora_starts(list(kana))):
            out = [*out, ch] if start else [*out[:-1], out[-1] + ch]
        assert out == morae

    def test_dictionary_readings_are_marked(self, tmp_path):
        tier = self._morae(tmp_path, "きょうはみる", ["今日", "は", "みる。"], 今日="きょう")
        today, wa, miru = tier.words
        assert (today.spoken, today.source, today.ambiguous) == ("きょう", "dictionary", True)
        assert [u.offset for u in today.units] == [None, None]
        assert (wa.source, wa.ambiguous, wa.units[0].offset) == ("spelling", False, 0)
        assert miru.spoken == "みる"
        assert tier.lexicon == tier.to_dict()["lexicon"] == "unidic"

    def test_no_lexicon_for_words_in_kana(self, tmp_path):
        assert self._morae(tmp_path, "みる", ["みる"]).to_dict()["lexicon"] is None

    def test_iteration_marks_have_a_time(self, tmp_path):
        vocab = {**KANA_VOCAB, "|": 100}
        tier = _units(tmp_path, "いすず こころ", ["いすゞ", "こゝろ"], "mora", vocab=vocab, language="ja")
        for word, spoken in zip(tier.words, ("いすず", "こころ")):
            assert (word.spoken, word.source, word.coverage) == (spoken, "spelling", 1)
            assert [u.offset for u in word.units] == [0, 1, 2]

    def test_katakana_is_its_own_spelling(self, tmp_path):
        tier = self._morae(tmp_path, "らーめん", ["ラーメン"], ラーメン="らーめん")
        assert tier.words[0].source == "spelling"
        assert [u.offset for u in tier.words[0].units] == [0, 1, 2, 3]

    def test_unknown_reading_and_partly_known_mora_get_no_time(self, tmp_path):
        # The vocabulary has neither Latin letters nor ぃ.
        tier = self._morae(tmp_path, "をて", ["YouTubeを", "てぃ"])
        youtube, tea = (w.units for w in tier.words)
        assert [(u.unit, u.status) for u in youtube] == [
            ("YouTube", "unaligned"), ("を", "aligned")]
        assert [(u.unit, u.status, u.start) for u in tea] == [("てぃ", "unaligned", None)]

    def test_only_for_japanese(self, tmp_path):
        with pytest.raises(ConfigError, match="Mora units"):
            _units(tmp_path / "a", "A", ["A"], "mora")
        with pytest.raises(ConfigError, match="Mora units"):
            _units(tmp_path / "b", "あ", ["あ"], "mora", vocab=KANA_VOCAB)      # --language en


class TestAmbiguousReadings:
    @pytest.mark.parametrize("word, ambiguous", [
        ("何", True), ("明日", True), ("日本", True), ("3時", True),
        ("7時", True), ("七時", True), ("10分", True), ("十分", True),
        ("東京", False), ("学校へ", False), ("カメラ", False), ("ありがとう。", False), ("お茶", False),
    ])
    def test_real_dictionary(self, word, ambiguous):
        pytest.importorskip("fugashi")
        pytest.importorskip("unidic_lite")
        assert japanese.has_other_readings(word) is ambiguous

    @pytest.mark.parametrize("word, readings", [
        ("昨日", {"きのう", "さくじつ"}), ("「明日」、", {"あす", "あした", "みょうにち"}),
        ("学校へ", {"がっこうへ"}), ("カメラ", set()), ("3時", set()),
    ])
    def test_dictionary_readings(self, real_dictionary, word, readings):
        found = japanese.dictionary_readings(word)
        assert found >= readings if readings else not found

    def test_dictionary_name(self, real_dictionary):
        assert re.fullmatch(r"unidic-lite [\d.]+ \(UniDic [\d.]+\)", japanese.dictionary_name())


# ── PocketSphinx ─────────────────────────────────────────────────────────────

class _Word(list):
    """A word in a PocketSphinx alignment: phones with their frames."""

    def __init__(self, name, *phones):
        super().__init__(SimpleNamespace(name=p, start=s, duration=d) for p, s, d in phones)
        self.name = name


DICTIONARY = {"the": "DH AH", "the(2)": "DH IY", "cat": "K AE T", "well": "W EH L",
              "known": "N OW N", "don't": "D OW N T", "<sil>": "SIL",
              "in": "IH N", "in.": "IH N", "in.(2)": "IH N CH", "a.m.": "EY EH M", "'tis": "T IH Z",
              "u.s": "Y UW Z", "u.s.": "Y UW EH S", "vs": "V IY EH S", "vs.": "V ER S AH Z"}


class TestPocketSphinxBackend:
    @pytest.fixture
    def decoder(self):
        module = MagicMock()
        decoder = module.Decoder.return_value
        decoder.lookup_word.side_effect = DICTIONARY.get
        with patch.object(sphinx, "_require_pocketsphinx", return_value=module), \
                patch.object(sphinx, "version", return_value="5.1.1"):
            yield decoder

    def _align(self, decoder, words, alignment, units="phone"):
        decoder.get_alignment.return_value = alignment
        be = get_backend("pocketsphinx", language="en", model_dir=None, device="cpu", num_threads=4)
        assert be.model_name == "pocketsphinx-5.1.1-en-us"
        return be.align_detailed(np.zeros(16000, np.float32), 16000, words, "en", units=units)

    def test_words_and_phones(self, decoder):
        out = self._align(decoder, ["The", "cat!"], [
            _Word("<sil>", ("SIL", 0, 10)), _Word("the(2)", ("DH", 10, 3), ("IY", 13, 7)),
            _Word("[NOISE]", ("+NSN+", 20, 5)),
            _Word("cat", ("K", 25, 5), ("AE", 30, 10), ("T", 40, 70))])
        decoder.set_align_text.assert_called_once_with("the cat")
        assert [(w.word, w.start, w.end, w.score) for w in out.words] == [
            ("The", 0.1, 0.2, None), ("cat!", 0.25, 1.0, None)]     # never past the end
        tier = out.units
        assert (tier.type, tier.notation, tier.timing) == ("phone", "arpabet", "segment")
        assert tier.lexicon == "cmudict-en-us"
        the, cat = tier.words
        assert [(u.unit, u.start, u.end) for u in the.units] == [
            ("DH", 0.1, 0.13), ("IY", 0.13, 0.2)]
        assert (the.spoken, the.source, the.ambiguous) == ("DH IY", "dictionary", True)
        assert cat.spoken == "K AE T" and not cat.ambiguous

    def test_unknown_words_and_compounds(self, decoder):
        out = self._align(decoder, ["Well-known", "zzyzx", "“don’t”", "—", "<sil>", "the(2)"], [
            _Word("well", ("W", 0, 5), ("EH", 5, 5), ("L", 10, 5)),
            _Word("known", ("N", 15, 5), ("OW", 20, 5), ("N", 25, 5)),
            _Word("don't", ("D", 30, 5), ("OW", 35, 5), ("N", 40, 5), ("T", 45, 5))])
        decoder.set_align_text.assert_called_once_with("well known don't")
        assert [w.status for w in out.words] == [
            "aligned", "unaligned", "aligned", *["unaligned"] * 3]
        assert (out.words[0].start, out.words[0].end) == (0, 0.3)
        assert out.words[1].start is None
        assert (out.units.words[1].units, out.units.words[1].coverage) == ([], 0.0)

    @pytest.mark.parametrize("word, entries", [
        ("a.m.", ["a.m."]), ("“a.m.,”", ["a.m."]),
        ("in.", ["in"]),                        # the end of a sentence, not an inch
        ("U.S.", ["u.s."]), ("(U.S.),", ["u.s."]), ("vs.", ["vs."]), ("vs", ["vs."]),
        ("‘well-known’", ["well", "known"]), ("'cat'", ["cat"]), ("'tis", ["'tis"]),
        ("well-zzyzx", []), ("...", []), ("'", []), ("-", []),
    ])
    def test_dictionary_entries(self, decoder, word, entries):
        assert get_backend("pocketsphinx")._entries(word) == entries

    def test_nothing_known_needs_no_decoding(self, decoder):
        out = self._align(decoder, ["zzyzx"], [])
        assert out.words[0].status == "unaligned"
        decoder.set_align_text.assert_not_called()

    def test_failures_are_alignment_errors(self, decoder):
        with pytest.raises(AlignmentError, match="transcript matches"):
            self._align(decoder, ["the", "cat"], [_Word("the", ("DH", 0, 1), ("AH", 1, 1))])
        decoder.hyp.return_value = None
        with pytest.raises(AlignmentError, match="transcript matches"):
            self._align(decoder, ["the"], [_Word("the", ("DH", 0, 1), ("AH", 1, 1))])
        decoder.set_align_text.side_effect = RuntimeError("no")
        with pytest.raises(AlignmentError, match="transcript matches"):
            self._align(decoder, ["the"], [])

    @pytest.mark.parametrize("option, message", [
        ({"language": "ja"}, "only supports English"), ({"model_dir": "m"}, "--model-dir"),
        ({"device": "cuda"}, "CPU"),
    ])
    def test_unsupported_options(self, decoder, option, message):
        with pytest.raises(ConfigError, match=message):
            get_backend("pocketsphinx", **option)

    def test_missing_package_has_install_hint(self):
        with patch.dict(sys.modules, {"pocketsphinx": None}), \
                pytest.raises(ConfigError, match=r"sherox\[align-phone\]"):
            get_backend("pocketsphinx")

    def test_no_diagnostics_or_other_units(self, decoder):
        with pytest.raises(ConfigError, match="mora units"):
            self._align(decoder, ["the"], [], units="mora")

    def test_real_model(self):
        pytest.importorskip("pocketsphinx")
        audio = load_audio(str(DATA / "en_sample.wav"))
        words = (DATA / "en_sample.txt").read_text().split()
        be = get_backend("pocketsphinx", language="en")
        out = be.align_detailed(audio, 16000, words, "en", units="phone")
        assert [w.word for w in out.words if w.status != "aligned"] == ["5"]
        aligned = [(w, u.units) for w, u in zip(out.words, out.units.words) if w.word != "5"]
        starts = [w.start for w, _ in aligned]
        assert starts == sorted(starts)
        for word, units in aligned:             # phones tile the word
            assert all(a.end == b.start for a, b in zip(units, units[1:]))
            assert (units[0].start, units[-1].end) == (word.start, word.end)
        assert be.align(audio, 16000, words, "en") == out.words         # no state is left behind
        with pytest.raises(AlignmentError):
            be.align(np.zeros(16000, np.float32), 16000, words, "en")


# ── CLI ──────────────────────────────────────────────────────────────────────

class TestCli:
    @pytest.fixture
    def files(self, tmp_path):
        wav, txt = tmp_path / "a.wav", tmp_path / "t.txt"
        _write_wav(wav)
        txt.write_text("the cat")
        return ["sherox.align", "--wav", str(wav), "--transcript", str(txt)]

    def test_units_are_added_to_the_json(self, tmp_path, files, capsys):
        be, _ = _speaking(tmp_path / "model", "THE CAT")
        with patch("sys.argv", [*files, "--units", "token"]), \
                patch.object(align_module, "get_backend", return_value=be):
            align_module.main()
        data = json.loads(capsys.readouterr().out)
        assert data["schema_version"] == 1 and "diagnostics" not in data
        assert data["units"]["type"] == "token"
        assert [w["index"] for w in data["units"]["words"]] == [0, 1]
        assert set(data["units"]["words"][0]["units"][0]) == {
            "unit", "offset", "start", "end", "score", "status"}

    @pytest.mark.parametrize("extra, message", [
        (["--units", "phone"], "available: token, mora"),
        (["--units", "mora"], "only available for Japanese"),
        (["--units", "token", "--backend", "pocketsphinx"], "available: phone"),
    ])
    def test_impossible_units_fail_before_a_model_is_loaded(self, files, capsys, extra, message):
        with patch("sys.argv", [*files, *extra]), \
                patch.object(align_module, "get_backend") as get, pytest.raises(SystemExit) as e:
            align_module.main()
        assert e.value.code == 1
        get.assert_not_called()
        assert message in " ".join(capsys.readouterr().err.split())


def test_benchmark_folds_timit_phones():
    rows = [("h#", 0, 1), ("dcl", 1, 2), ("d", 2, 3), ("ix", 3, 4), ("tcl", 4, 5),
            ("ch", 5, 6), ("kcl", 6, 7), ("dx", 7, 8), ("q", 8, 9)]
    assert fold_phones(rows) == [
        ({"D"}, 1, 3), ({"IH", "AH"}, 3, 4), ({"CH"}, 4, 6), ({"K"}, 6, 7), ({"T", "D"}, 7, 8)]
