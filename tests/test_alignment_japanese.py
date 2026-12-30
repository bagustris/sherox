"""Tests for Japanese forced alignment (no model; the dictionary is optional)."""
import json
import unicodedata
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
    return SimpleNamespace(surface=surface,
                           feature=SimpleNamespace(pos1=pos, pos2=None, kana=kana))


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

    @pytest.mark.parametrize("written, kana", [
        ("いすゞ", "いすず"), ("こゝろ", "こころ"), ("づゝ", "づつ"), ("つゞく", "つづく"), ("ミスヾ", "みすず"),
        ("ヱビス", "えびす"), ("ウヰスキー", "ういすきー"),
        ("ゝ", "ゝ"), ("人ゝ", "人ゝ"),                        # nothing to repeat
    ])
    def test_old_kana(self, written, kana):
        assert japanese.to_hiragana(written) == kana

    def test_kanji_and_segmentation_have_install_hint(self):
        for call in (lambda: japanese.readings(["学校"]), lambda: japanese.segment("はい")):
            with pytest.raises(ConfigError, match=r"sherox\[align-ja\]"):
                call()

    @pytest.mark.parametrize("n, kana", [
        (0, "ぜろ"), (10, "じゅう"), (300, "さんびゃく"), (608, "ろっぴゃくはち"),
        (3800, "さんぜんはっぴゃく"), (10000, "いちまん"), (20015, "にまんじゅうご"),
        (3 * 10**9, "さんじゅうおく"), (10**12, "いっちょう"), (10**13, "じゅっちょう"),
        (9 * 10**12 + 1, "きゅうちょういち"),
    ])
    def test_number_reading(self, n, kana):
        assert japanese.number_reading(n) == kana

    @pytest.mark.parametrize("number, kana", [
        ("3.14", "さんてんいちよん"), ("12.75", "じゅうにてんななご"), ("0.5", "れいてんご"),
        ("1.2.3", "いちてんにてんさん"), ("1,500.2", "せんごひゃくてんに"),
        ("3,000,000,000", "さんじゅうおく"),
        ("300000000", "さん" + "ぜろ" * 8), ("0120", "ぜろいちにぜろ"),    # codes
    ])
    def test_written_number_reading(self, number, kana):
        assert japanese._written_number_reading(number) == kana

    @pytest.mark.parametrize("number, before, after, kana", [
        ("15", "月", "日", "じゅうごにち"), ("31", "月", "日", "さんじゅういちにち"),
        ("20", "", "日", "はつか"), ("14", "", "日間", "じゅうよっかかん"),
        ("15", "", "日間", "じゅうごにちかん"), ("19", "", "日", "じゅうくにち"),
        ("1", "月", "日", "ついたち"), ("1", "", "日", "いちにち"), ("03", "月", "日", "みっか"),
        ("1.5", "", "日", "いちてんごにち"), ("3,000", "", "日", "さんぜんにち"),
        ("4", "", "月", "しがつ"), ("12", "", "月", "じゅうにがつ"),
    ])
    def test_date_reading(self, number, before, after, kana):
        assert "".join(japanese._date_reading(number, before, after)) == kana

    def test_other_counters_are_not_dates(self):
        assert japanese._date_reading("3", "", "人") is None

    @pytest.mark.parametrize("number, n", [
        ("4", 4), ("04", 4), ("四", 4), ("十", 10), ("十四", 14), ("二十", 20), ("五十九", 59),
        ("〇", 0), ("100", None), ("1.5", None), ("二〇二四", None), ("百四", None), ("何", None),
    ])
    def test_small_number(self, number, n):
        assert japanese._small_number(number) == n

    # 0 to 10, 14 and 20 with each counter whose sound changes
    @pytest.mark.parametrize("counter, kana", [
        ("時", "れいじ いちじ にじ さんじ よじ ごじ ろくじ しちじ はちじ くじ じゅうじ "
              "じゅうよじ にじゅうじ"),
        ("人", "ぜろにん ひとり ふたり さんにん よにん ごにん ろくにん しちにん はちにん "
              "きゅうにん じゅうにん じゅうよにん にじゅうにん"),
        ("年", "ぜろねん いちねん にねん さんねん よねん ごねん ろくねん ななねん はちねん "
              "きゅうねん じゅうねん じゅうよねん にじゅうねん"),
        ("分", "ぜろふん いっぷん にふん さんぷん よんぷん ごふん ろっぷん ななふん はっぷん "
              "きゅうふん じゅっぷん じゅうよんぷん にじゅっぷん"),
        ("本", "ぜろほん いっぽん にほん さんぼん よんほん ごほん ろっぽん ななほん はっぽん "
              "きゅうほん じゅっぽん じゅうよんほん にじゅっぽん"),
        ("杯", "ぜろはい いっぱい にはい さんばい よんはい ごはい ろっぱい ななはい はっぱい "
              "きゅうはい じゅっぱい じゅうよんはい にじゅっぱい"),
        ("匹", "ぜろひき いっぴき にひき さんびき よんひき ごひき ろっぴき ななひき はっぴき "
              "きゅうひき じゅっぴき じゅうよんひき にじゅっぴき"),
        ("個", "ぜろこ いっこ にこ さんこ よんこ ごこ ろっこ ななこ はっこ きゅうこ じゅっこ "
              "じゅうよんこ にじゅっこ"),
        ("階", "ぜろかい いっかい にかい さんがい よんかい ごかい ろっかい ななかい はっかい "
              "きゅうかい じゅっかい じゅうよんかい にじゅっかい"),
        ("歳", "ぜろさい いっさい にさい さんさい よんさい ごさい ろくさい ななさい はっさい "
              "きゅうさい じゅっさい じゅうよんさい はたち"),
    ])
    def test_counter_reading(self, counter, kana):
        numbers = [*range(11), 14, 20]
        assert ["".join(japanese._counter_reading(str(n), "", counter))
                for n in numbers] == kana.split()

    def test_things_are_counted_up_to_nine(self):
        assert ["".join(japanese._counter_reading(str(n), "", "つ")) for n in range(1, 10)] == [
            "ひとつ", "ふたつ", "みっつ", "よっつ", "いつつ", "むっつ", "ななつ", "やっつ", "ここのつ"]
        assert japanese._counter_reading("10", "じゅう", "つ") is None

    @pytest.mark.parametrize("text, joined", [
        ("私は学\n校へ", "私は学校へ"), ("学\n　 校", "学校"), ("「はい」\nと", "「はい」と"),
        ("はい\n\nいいえ", "はい\n\nいいえ"),              # paragraphs stay apart
        ("・りんご\n・みかん", "・りんご\n・みかん"),        # and list items
        ("one\ntwo", "one\ntwo"), ("１０\n２０", "１０\n２０"),
    ])
    def test_join_lines(self, text, joined):
        assert japanese.join_lines(text) == joined

    def test_check_dictionary(self):
        japanese.check_dictionary(["ラーメン", "ＯＫ", "%"])
        for word in ("学校", "５人", "𠮟る"):
            with pytest.raises(ConfigError, match="fugashi"):
                japanese.check_dictionary(["は", word])

    def test_katakana_can_be_kept(self):
        assert japanese.readings(["ラーメン", "ﾊﾞｽ"], keep_katakana=True) == ["ラーメン", "バス"]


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
        # Leading punctuation goes with the next word.
        ("・りんごを食べる", ["・りんごを", "食べる"]), ("……そうですね", ["……そうですね"]),
        # Straight quotes open and close by turns, also across spaces.
        ('彼は"はい"と言った', ["彼は", '"はい"と', "言った"]),
        ('"はい そう"と', ['"はい', 'そう"と']), ('はい,"いいえ"。', ["はい,", '"いいえ"。']),
        # Particles follow every closing bracket and %, but not 、 or !
        ("“はい”と言った", ["“はい”と", "言った"]), ("《本》を", ["《本》を"]),
        ("〔本〕を", ["〔本〕を"]), ("50%の人が", ["50%の", "人が"]),
        ("５０％の人が", ["５０％の", "人が"]), ("はい!と", ["はい!", "と"]),
        # Wide digits are numbers too.
        ("体温は３６．５度です", ["体温は", "３６．５", "度です"]),
        ("でした．次", ["でした．", "次"]),
        ("𠮷野家で𠮟る", ["𠮷野", "家で", "𠮟る"]),
    ])
    def test_segment(self, real_dictionary, text, words):
        assert japanese.segment(text) == words

    @pytest.mark.parametrize("text, words", [
        ("データを送る", ["データを", "送る"]), ("学校が", ["学校が"]),
    ])
    def test_segment_decomposed_text(self, real_dictionary, text, words):
        decomposed = unicodedata.normalize("NFD", text)
        assert decomposed != text
        assert japanese.segment(decomposed) == words
        assert japanese.readings([decomposed]) == japanese.readings([text])

    @pytest.mark.parametrize("word, kana", [
        ("今日は", "きょうは"), ("お母さんは", "おかあさんは"), ("兄さん", "にいさん"),
        ("3人", "さんにん"), ("3,300円", "さんぜんさんびゃくえん"), ("学校へ", "がっこうへ"),
        # Family words: only the ones that change before さん.
        ("叔父さん", "おじさん"), ("叔母さん", "おばさん"), ("親父さん", "おやじさん"),
        ("神父さん", "しんぷさん"), ("父母様", "ふぼさま"), ("お祖父さん", "おじいさん"),
        ("お祖母ちゃん", "おばあちゃん"), ("お義父さん", "おとうさん"), ("義父さん", "ぎふさん"),
        ("今日母さんが", "きょうかあさんが"),
        # Dates
        ("12月15日", "じゅうにがつじゅうごにち"), ("4月1日", "しがつついたち"),
        ("四月", "しがつ"), ("20日", "はつか"), ("2日目", "ふつかめ"), ("3ヶ月", "さんかげつ"),
        ("四日", "よっか"), ("七日", "なのか"), ("四月一日", "しがつついたち"),
        ("十二月二十四日", "じゅうにがつにじゅうよっか"), ("17日", "じゅうしちにち"),
        ("一昨日", "おととい"), ("数日", "すうじつ"),
        # Counters
        ("4時", "よじ"), ("9時", "くじ"), ("7時", "しちじ"), ("四時半", "よじはん"), ("09時05分", "くじごふん"),
        ("4人", "よにん"), ("1人", "ひとり"), ("二人", "ふたり"), ("4人前", "よにんまえ"),
        ("1つ", "ひとつ"), ("四つ", "よっつ"), ("八つ", "やっつ"), ("六つの", "むっつの"),
        ("10分", "じゅっぷん"), ("十分後", "じゅっぷんご"), ("1本", "いっぽん"), ("三本", "さんぼん"),
        ("二本", "にほん"), ("６個", "ろっこ"), ("三階", "さんがい"), ("二十四時間", "にじゅうよじかん"),
        ("2024年度", "にせんにじゅうよねんど"), ("二十歳", "はたち"), ("20歳代", "にじゅっさいだい"),
        # … after large numbers, of which only the last part changes
        ("百四人", "ひゃくよにん"), ("二千四年", "にせんよねん"), ("1万本", "いちまんぼん"),
        ("100個", "ひゃっこ"), ("何本", "なんぼん"), ("何十分", "なんじゅっぷん"),
        # … and what is not a counter, or does not change
        ("十分に", "じゅうぶんに"), ("3分の1", "さんぶんのいち"), ("10分で", "じゅっぷんで"),
        ("90分の映画", "きゅうじゅっぷんのえいが"), ("１０分の３", "じゅうぶんのさん"), ("2.4時間", "にてんよんじかん"),
        ("2.4人", "にてんよんにん"), ("四回", "よんかい"), ("日本", "にっぽん"), ("一人前", "いちにんまえ"),
        # Numbers
        ("3.14です", "さんてんいちよんです"), ("３．１４", "さんてんいちよん"),
        ("3,000,000,000円", "さんじゅうおくえん"),
        # Letters and symbols
        ("５０％です", "ごじゅうぱーせんとです"), ("50%", "ごじゅうぱーせんと"),
        ("２５℃", "にじゅうごど"), ("Ⅲと", "さんと"), ("ＮＨＫの", "えぬえいちけーの"),
        ("NHKの", "えぬえいちけーの"),
        # Variant kanji
        ("𠮟る", "しかる"), ("𠮷野", "よしの"), ("髙橋", "たかはし"),
    ])
    def test_readings(self, real_dictionary, word, kana):
        assert japanese.readings([word]) == [kana]

    @pytest.mark.parametrize("word, kana", [
        ("鈴木すゞさん", "すずきすずさん"), ("ミスヾ書房", "みすずしょぼう"),
    ])
    def test_repetition_marks_next_to_kanji(self, real_dictionary, word, kana):
        assert japanese.readings([word]) == [kana]

    def test_date_and_unit_in_separate_words(self, real_dictionary):
        assert japanese.readings(["3", "日間"]) == ["みっ", "かかん"]
        assert japanese.readings(["第2", "日曜"]) == ["だいに", "にちよう"]
        assert japanese.readings(["4", "時に", "十四", "日間", "三", "本"]) == [
            "よ", "じに", "じゅうよっ", "かかん", "さん", "ぼん"]

    def test_text_after_a_second_decimal_number(self, real_dictionary):
        assert japanese.readings(["3.14は", "2.5です。", "4人で"]) == [
            "さんてんいちよんは", "にてんごです。", "よにんで"]

    def test_keep_katakana_still_reads_kanji(self, real_dictionary):
        assert japanese.readings(["学校で", "ラーメンを"], keep_katakana=True) == [
            "がっこうで", "ラーメンを"]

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
            be.kana_only = False
            be.align(np.zeros(1600, np.float32), 16000, ["は"], "ja")
        readings.assert_not_called()

    def test_kanji_vocabulary_is_not_kana_only(self, tmp_path):
        assert self._be(tmp_path, {**HIRAGANA_VOCAB, "私": 8}).kana_only is False

    def test_katakana_is_kept_only_if_the_model_emits_it(self, tmp_path):
        be = self._be(tmp_path)
        assert be._spoken_forms(["アー"], "ja") == ["あー"]
        (tmp_path / "both").mkdir()
        both = self._be(tmp_path / "both", {**HIRAGANA_VOCAB, "ア": 8})
        assert both._spoken_forms(["アー"], "ja") == ["アー"]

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
    def _words(self, tmp_path, *extra, text="わたしは いきます\n"):
        wav, txt = tmp_path / "a.wav", tmp_path / "t.txt"
        _write_wav(wav)
        txt.write_text(text, encoding="utf-8")
        argv = ["sherox.align", "--wav", str(wav), "--transcript", str(txt),
                "--output", str(tmp_path / "o.json"), *extra]
        with patch("sys.argv", argv), \
                patch.object(align_module, "get_backend", lambda n, **kw: FakeBackend(**kw)), \
                patch.object(japanese, "segment", return_value=["SEG"]) as self.segment:
            align_module.main()
        return FakeBackend.seen[2]

    def test_japanese_is_segmented(self, tmp_path):
        assert self._words(tmp_path, "--language", "ja") == ["SEG"]

    def test_pretokenized_keeps_whitespace_words(self, tmp_path):
        assert self._words(tmp_path, "--language", "ja", "--pretokenized") == [
            "わたしは", "いきます"]

    def test_other_languages_are_not_segmented(self, tmp_path):
        assert self._words(tmp_path) == ["わたしは", "いきます"]

    def test_transcript_is_unwrapped_and_composed(self, tmp_path):
        text = "\ufeff" + unicodedata.normalize("NFD", "私は学\n校が\n\n好き")
        self._words(tmp_path, "--language", "ja", text=text)
        self.segment.assert_called_once_with("私は学校が 好き")

    def test_byte_order_mark_is_dropped(self, tmp_path):
        assert self._words(tmp_path, text="\ufeffHello world") == ["Hello", "world"]

    def test_pretokenized_line_breaks_separate_words(self, tmp_path):
        assert self._words(tmp_path, "--language", "ja", "--pretokenized",
                           text="わたしは\nいきます") == ["わたしは", "いきます"]

    def test_missing_dictionary_is_reported_before_loading_a_model(self, tmp_path, capsys):
        wav, txt = tmp_path / "a.wav", tmp_path / "t.txt"
        _write_wav(wav)
        txt.write_text("学校へ 行きました", encoding="utf-8")
        argv = ["sherox.align", "--wav", str(wav), "--transcript", str(txt),
                "--language", "ja", "--pretokenized"]
        with patch("sys.argv", argv), patch.dict("sys.modules", {"fugashi": None}), \
                patch.object(align_module, "get_backend") as get_backend, \
                pytest.raises(SystemExit) as e:
            align_module.main()
        assert e.value.code == 1
        get_backend.assert_not_called()
        err = " ".join(capsys.readouterr().err.split())       # rich wraps long lines
        assert "pip install 'sherox[align-ja]'" in err
