import argparse
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch, mock_open

import numpy as np
import pytest
import soundfile

import sherox.tts as tts_module
from sherox import AudioError, ConfigError, SherpaError
from sherox.config import TtsConfig

from .test_utils import _make_archive


def _stage(folder: Path, lang: str) -> Path:
    """Create (empty) the files that the voice *lang* needs in *folder*."""
    meta = tts_module._TTS_MODELS[lang]
    folder.mkdir(parents=True, exist_ok=True)
    names = meta["files"].values() if "files" in meta else [
        meta[key] for key in ("model", "voices", "tokens", "lexicon") if key in meta]
    for name in names:
        (folder / name).write_text("h 1\nə 2\nl 3\n" if name == "tokens.txt" else "")
    return folder


def _default_dir(project: Path, lang: str) -> Path:
    meta = tts_module._TTS_MODELS[lang]
    return project / "models" / meta.get("folder", "") / meta["extracted"]


def _stage_english(folder: Path) -> Path:
    """Create the dictionary and number rules of the English voices in *folder*."""
    (folder / "english-tn").mkdir(parents=True, exist_ok=True)
    (folder / "english-tn" / "english_tn.fst").touch()
    (folder / "lexicon-en-us.txt").write_text("hello || h ə l\nworld || h ə l\n")
    return folder


def _stage_letters(folder: Path, lang: str, letters: str) -> None:
    """Let the voice *lang* in *folder*, "zho" or a Supertonic one, know only *letters*."""
    meta = tts_module._TTS_MODELS[lang]
    if "lexicon" in meta:
        lines = "".join(f"{letter} h ə1 #0\n" for letter in letters)
        (folder / meta["lexicon"]).write_text(lines, encoding="utf-8")
    else:
        table = np.full(0x10000, -1, dtype="<i4")
        table[[ord(letter) for letter in letters]] = range(len(letters))
        table.tofile(folder / meta["files"]["unicode_indexer"])


@pytest.fixture
def sherpa():
    """A sherpa-onnx whose voices make 0.5 s of sound for every text, at 44.1 kHz."""
    mock = MagicMock()
    mock.GenerationConfig.side_effect = SimpleNamespace

    def read_lexicon(lexicon="", **paths):
        """The dictionary can be a temporary file."""
        mock.lexicon = Path(lexicon).read_text()

    mock.OfflineTtsVitsModelConfig.side_effect = read_lexicon
    mock.OfflineTtsKittenModelConfig.side_effect = read_lexicon
    mock.OfflineTts.return_value.generate.side_effect = lambda *args, **kwargs: _audio()
    with patch.dict("sys.modules", {"sherpa_onnx": mock}):
        yield mock


def _audio(samples=None, sample_rate=44100):
    if samples is None:
        samples = [0.5] * (sample_rate // 2)
    return SimpleNamespace(samples=samples, sample_rate=sample_rate)


@pytest.fixture
def no_network():
    """Fail the test on any attempt to download."""
    with patch("urllib.request.urlopen", side_effect=AssertionError("network")) as urlopen, \
         patch.object(tts_module, "_download_file", side_effect=AssertionError("network")) as get:
        yield
    urlopen.assert_not_called()
    get.assert_not_called()


# ---------------------------------------------------------------------------
# parse_args
# ---------------------------------------------------------------------------

class TestParseArgs:
    def test_text_mode(self):
        with patch("sys.argv", ["sherox.tts", "--text", "Hello"]):
            args = tts_module.parse_args()
        assert args.text == "Hello"
        assert args.file is None

    def test_file_mode(self):
        with patch("sys.argv", ["sherox.tts", "--file", "input.txt"]):
            args = tts_module.parse_args()
        assert args.file == "input.txt"
        assert args.text is None

    def test_no_text_source_allowed(self):
        with patch("sys.argv", ["sherox.tts"]):
            args = tts_module.parse_args()
        assert args.text is None
        assert args.file is None

    def test_text_and_file_mutually_exclusive(self):
        with patch("sys.argv", ["sherox.tts", "--text", "hi", "--file", "f.txt"]):
            with pytest.raises(SystemExit):
                tts_module.parse_args()

    def test_defaults(self):
        with patch("sys.argv", ["sherox.tts"]):
            args = tts_module.parse_args()
        assert args.lang == "eng"
        assert args.model_dir is None
        assert args.speaker_id == 0
        assert args.speed == 1.0
        assert args.output == "output.wav"
        assert args.play is False
        assert args.no_save is False
        assert args.threads == 4

    def test_custom_lang(self):
        with patch("sys.argv", ["sherox.tts", "--lang", "jpn"]):
            args = tts_module.parse_args()
        assert args.lang == "jpn"

    def test_custom_lang_alias(self):
        with patch("sys.argv", ["sherox.tts", "--lang", "jp"]):
            args = tts_module.parse_args()
        assert args.lang == "jp"

    def test_custom_lang_kitten(self):
        with patch("sys.argv", ["sherox.tts", "--lang", "eng-kitten"]):
            args = tts_module.parse_args()
        assert args.lang == "eng-kitten"

    def test_custom_speed(self):
        with patch("sys.argv", ["sherox.tts", "--speed", "0.8"]):
            args = tts_module.parse_args()
        assert args.speed == 0.8

    def test_play_flag(self):
        with patch("sys.argv", ["sherox.tts", "--play"]):
            args = tts_module.parse_args()
        assert args.play is True

    def test_no_save_flag(self):
        with patch("sys.argv", ["sherox.tts", "--play", "--no-save"]):
            args = tts_module.parse_args()
        assert args.no_save is True

    def test_custom_output(self):
        with patch("sys.argv", ["sherox.tts", "--output", "out.wav"]):
            args = tts_module.parse_args()
        assert args.output == "out.wav"

    def test_output_none(self):
        with patch("sys.argv", ["sherox.tts", "--play", "--output", "none"]):
            args = tts_module.parse_args()
        assert args.output == "none"

    def test_custom_threads(self):
        with patch("sys.argv", ["sherox.tts", "--threads", "8"]):
            args = tts_module.parse_args()
        assert args.threads == 8

    def test_custom_model_dir(self):
        with patch("sys.argv", ["sherox.tts", "--model-dir", "models/custom"]):
            args = tts_module.parse_args()
        assert args.model_dir == "models/custom"


# ---------------------------------------------------------------------------
# _validate_runtime_args
# ---------------------------------------------------------------------------

class TestValidateRuntimeArgs:
    def _args(self, **kwargs):
        defaults = dict(
            speaker_id=0,
            speed=1.0,
            threads=4,
            play=False,
            no_save=False,
            output="output.wav",
        )
        defaults.update(kwargs)
        return argparse.Namespace(**defaults)

    def test_valid_passes(self):
        tts_module._validate_runtime_args(self._args())

    def test_negative_speaker_id_exits(self):
        with pytest.raises(ConfigError):
            tts_module._validate_runtime_args(self._args(speaker_id=-1))

    def test_zero_speed_exits(self):
        with pytest.raises(ConfigError):
            tts_module._validate_runtime_args(self._args(speed=0.0))

    def test_negative_speed_exits(self):
        with pytest.raises(ConfigError):
            tts_module._validate_runtime_args(self._args(speed=-0.5))

    def test_zero_threads_exits(self):
        with pytest.raises(ConfigError):
            tts_module._validate_runtime_args(self._args(threads=0))

    def test_no_save_without_play_exits(self):
        with pytest.raises(ConfigError):
            tts_module._validate_runtime_args(self._args(no_save=True))

    def test_output_none_without_play_exits(self):
        with pytest.raises(ConfigError):
            tts_module._validate_runtime_args(self._args(output="none"))

    def test_no_save_with_play_passes(self):
        tts_module._validate_runtime_args(self._args(play=True, no_save=True))

    def test_output_dash_with_play_passes(self):
        tts_module._validate_runtime_args(self._args(play=True, output="-"))

    @pytest.mark.parametrize("output", ["hello", "hello.txt", "v1.0/hello"])
    def test_output_without_an_audio_extension_exits(self, output):
        with pytest.raises(ConfigError, match="extension"):
            tts_module._validate_runtime_args(self._args(output=output))


# ---------------------------------------------------------------------------
# _download_file
# ---------------------------------------------------------------------------

class TestDownloadFile:
    def test_success(self, tmp_path):
        dest = tmp_path / "model.tar.bz2"
        mock_response = MagicMock()
        mock_response.headers = {"Content-Length": "0"}
        mock_response.__enter__ = MagicMock(return_value=mock_response)
        mock_response.__exit__ = MagicMock(return_value=False)
        mock_response.read.side_effect = [b""]

        with patch("sherox.utils.urllib.request.urlopen", return_value=mock_response) as mock_urlopen:
            tts_module._download_file("http://example.com/model.tar.bz2", dest)

        mock_urlopen.assert_called_once()

    def test_failure_exits(self, tmp_path):
        dest = tmp_path / "model.tar.bz2"
        with patch("sherox.utils.urllib.request.urlopen", side_effect=Exception("net error")):
            with pytest.raises(SherpaError):
                tts_module._download_file("http://example.com/model.tar.bz2", dest)

    def test_progress_with_positive_total(self, tmp_path):
        dest = tmp_path / "model.tar.bz2"
        mock_response = MagicMock()
        mock_response.headers = {"Content-Length": "1024"}
        mock_response.__enter__ = MagicMock(return_value=mock_response)
        mock_response.__exit__ = MagicMock(return_value=False)
        mock_response.read.side_effect = [b"x" * 1024, b""]

        with patch("sherox.utils.urllib.request.urlopen", return_value=mock_response):
            tts_module._download_file("http://example.com/model.tar.bz2", dest)

        assert dest.exists()

    def test_progress_skipped_when_total_zero(self, tmp_path):
        dest = tmp_path / "model.tar.bz2"
        mock_response = MagicMock()
        mock_response.headers = {"Content-Length": "0"}
        mock_response.__enter__ = MagicMock(return_value=mock_response)
        mock_response.__exit__ = MagicMock(return_value=False)
        mock_response.read.side_effect = [b""]

        with patch("sherox.utils.urllib.request.urlopen", return_value=mock_response):
            tts_module._download_file("http://example.com/model.tar.bz2", dest)


# ---------------------------------------------------------------------------
# _ensure_model
# ---------------------------------------------------------------------------

class TestEnsureModel:
    def test_language_alias_is_normalized(self, tmp_path):
        meta = tts_module._TTS_MODELS["ind"]
        target = tmp_path / "models" / meta["extracted"]
        target.mkdir(parents=True)
        result = tts_module._ensure_model("id", None, tmp_path)
        assert result == target

    def test_returns_existing_target_dir(self, tmp_path):
        meta = tts_module._TTS_MODELS["ind"]
        target = tmp_path / "models" / meta["extracted"]
        target.mkdir(parents=True)
        result = tts_module._ensure_model("ind", None, tmp_path)
        assert result == target

    def test_returns_custom_dir_when_given(self, tmp_path):
        custom = tmp_path / "my_model"
        custom.mkdir()
        result = tts_module._ensure_model("ind", custom, tmp_path)
        assert result == custom

    def test_exits_on_unsupported_lang(self, tmp_path):
        with pytest.raises(ConfigError):
            tts_module._ensure_model("xyz", None, tmp_path)

    def test_exits_when_custom_dir_not_found(self, tmp_path):
        with pytest.raises(ConfigError):
            tts_module._ensure_model("ind", tmp_path / "no_such_dir", tmp_path)

    def test_downloads_and_extracts_when_missing(self, tmp_path):
        meta = tts_module._TTS_MODELS["ind"]

        def fake_download(url, dest):
            _make_archive(dest, f"{meta['extracted']}/model.onnx")

        with patch.object(tts_module, "_download_file", side_effect=fake_download):
            result = tts_module._ensure_model("ind", None, tmp_path)
        assert result == tmp_path / "models" / meta["extracted"]
        assert (result / "model.onnx").is_file()
        assert list((tmp_path / "models").iterdir()) == [result]

    def test_exits_when_extracted_dir_missing_after_extraction(self, tmp_path):
        def fake_download(url, dest):
            _make_archive(dest, "other/model.onnx")

        with patch.object(tts_module, "_download_file", side_effect=fake_download), \
             pytest.raises(SherpaError):
            tts_module._ensure_model("ind", None, tmp_path)

    def test_exits_when_extraction_raises(self, tmp_path):
        def fake_download(url, dest):
            dest.write_bytes(b"corrupt archive")

        with patch.object(tts_module, "_download_file", side_effect=fake_download), \
             pytest.raises(SherpaError):
            tts_module._ensure_model("ind", None, tmp_path)

    def test_exits_for_non_sherpa_onnx_backend_with_auto_resolution(self, tmp_path):
        # Japanese uses piper_plus backend, which doesn't support auto-resolution
        with pytest.raises(ConfigError):
            tts_module._ensure_model("jpn", None, tmp_path)


# ---------------------------------------------------------------------------
# build_tts
# ---------------------------------------------------------------------------

class TestBuildTts:
    def test_builds_successfully(self, tmp_path):
        meta = tts_module._TTS_MODELS["zho"]
        model_dir = _stage(tmp_path / meta["extracted"], "zho")

        mock_sherpa = MagicMock()
        mock_config = MagicMock()
        mock_config.validate.return_value = True
        mock_sherpa.OfflineTtsConfig.return_value = mock_config
        mock_tts = MagicMock()
        mock_sherpa.OfflineTts.return_value = mock_tts

        cfg = TtsConfig(language="zho", model_dir=str(model_dir))
        with patch.dict("sys.modules", {"sherpa_onnx": mock_sherpa}):
            result = tts_module.build_tts(cfg, tmp_path)
        assert result.backend == "sherpa_onnx"
        assert result.model is mock_tts

    def test_builds_piper_plus_successfully(self, tmp_path):
        mock_piper = SimpleNamespace(
            get_voices=MagicMock(return_value={"ja_JP-tsukuyomi-chan-medium": {}}),
            ensure_voice_exists=MagicMock(),
            find_voice=MagicMock(
                return_value=(tmp_path / "tsukuyomi.onnx", tmp_path / "config.json")
            ),
            PiperVoice=SimpleNamespace(load=MagicMock()),
        )
        mock_engine = MagicMock()
        mock_piper.PiperVoice.load.return_value = mock_engine
        cfg = TtsConfig(language="jpn")
        with patch.object(tts_module, "_require_piper_plus", return_value=mock_piper):
            result = tts_module.build_tts(cfg, tmp_path)
        assert result.backend == "piper_plus"
        assert "あ" in result.letters
        assert result.model is mock_engine
        assert result.language_id == 0
        mock_piper.ensure_voice_exists.assert_called_once()
        mock_piper.PiperVoice.load.assert_called_once()

    def test_exits_on_unsupported_lang(self, tmp_path):
        cfg = TtsConfig(language="xyz")
        mock_sherpa = MagicMock()
        with patch.dict("sys.modules", {"sherpa_onnx": mock_sherpa}), \
             pytest.raises(ConfigError):
            tts_module.build_tts(cfg, tmp_path)

    def test_exits_on_invalid_config(self, tmp_path):
        meta = tts_module._TTS_MODELS["zho"]
        model_dir = _stage(tmp_path / meta["extracted"], "zho")

        mock_sherpa = MagicMock()
        mock_config = MagicMock()
        mock_config.validate.return_value = False
        mock_sherpa.OfflineTtsConfig.return_value = mock_config

        cfg = TtsConfig(language="zho", model_dir=str(model_dir))
        with patch.dict("sys.modules", {"sherpa_onnx": mock_sherpa}), \
             pytest.raises(ConfigError):
            tts_module.build_tts(cfg, tmp_path)

    @pytest.mark.parametrize("lang, config", [
        ("eng", "OfflineTtsVitsModelConfig"),
        ("eng-kitten", "OfflineTtsKittenModelConfig"),
    ])
    def test_english_voices_get_dictionary_and_number_rules(self, tmp_path, sherpa, lang, config):
        _stage(_default_dir(tmp_path, lang), lang)      # from an earlier version

        def fake_download(url, dest):
            if dest.suffix == ".txt":
                dest.write_text("hello || h")
            else:
                _make_archive(dest, "english-tn/english_tn.fst")

        with patch.object(tts_module, "_download_file", side_effect=fake_download) as download:
            tts_module.build_tts(TtsConfig(language=lang), tmp_path)
            tts_module.build_tts(TtsConfig(language=lang), tmp_path)
        assert download.call_count == 2         # the two files, once each
        assert getattr(sherpa, config).call_count == 2
        rules = sherpa.OfflineTtsConfig.call_args.kwargs["rule_fsts"]
        assert "\nhello || h\n" in sherpa.lexicon
        assert Path(rules).is_file()

    def test_piper_plus_exits_when_model_dir_given(self, tmp_path):
        model_dir = tmp_path / "custom"
        model_dir.mkdir()
        cfg = TtsConfig(language="jpn", model_dir=str(model_dir))
        with pytest.raises(ConfigError):
            tts_module.build_tts(cfg, tmp_path)

    def test_require_piper_plus_returns_cached_runtime(self):
        import sherox.tts as tts_module
        mock_piper = SimpleNamespace(
            get_voices=MagicMock(),
            ensure_voice_exists=MagicMock(),
            find_voice=MagicMock(),
            PiperVoice=MagicMock(),
        )
        original = tts_module.piper_runtime
        try:
            tts_module.piper_runtime = mock_piper
            result = tts_module._require_piper_plus()
            assert result is mock_piper
        finally:
            tts_module.piper_runtime = original

    def test_require_piper_plus_imports_when_not_cached(self):
        import sherox.tts as tts_module
        original = tts_module.piper_runtime
        try:
            tts_module.piper_runtime = None
            with patch.dict("sys.modules", {
                "piper": MagicMock(),
                "piper.download": MagicMock(),
                "piper.voice": MagicMock(),
            }):
                result = tts_module._require_piper_plus()
            assert result is not None
            assert hasattr(result, "ensure_voice_exists")
        finally:
            tts_module.piper_runtime = original


# ---------------------------------------------------------------------------
# synthesise
# ---------------------------------------------------------------------------

class TestSynthesise:
    def test_returns_samples_and_rate(self):
        mock_audio = MagicMock()
        mock_audio.samples = [0.1, 0.2, 0.3]
        mock_audio.sample_rate = 22050
        mock_tts = MagicMock()
        mock_tts.generate.return_value = mock_audio
        cfg = TtsConfig(speaker_id=0, speed=1.0)
        samples, sr = tts_module.synthesise(mock_tts, "Hello", cfg)
        assert sr == 22050
        assert samples.dtype == np.float32
        mock_tts.generate.assert_called_once_with(text="Hello", sid=0, speed=1.0)


# ---------------------------------------------------------------------------
# synthesise_to_file
# ---------------------------------------------------------------------------

class TestSynthesiseToFile:
    def test_writes_sherpa_output(self):
        mock_audio = MagicMock()
        mock_audio.samples = [0.1, 0.2]
        mock_audio.sample_rate = 22050
        mock_tts = MagicMock()
        mock_tts.generate.return_value = mock_audio
        mock_sf = MagicMock()
        cfg = TtsConfig(output="out.wav")
        with patch.object(tts_module, "_require_soundfile", return_value=mock_sf):
            result = tts_module.synthesise_to_file(mock_tts, "Hello", cfg)
        assert result[1] == 22050
        mock_sf.write.assert_called_once()

    def test_sherpa_no_save_skips_write(self):
        mock_audio = MagicMock()
        mock_audio.samples = [0.1, 0.2]
        mock_audio.sample_rate = 22050
        mock_tts = MagicMock()
        mock_tts.generate.return_value = mock_audio
        mock_sf = MagicMock()
        cfg = TtsConfig(output="out.wav", play=True, no_save=True)
        with patch.object(tts_module, "_require_soundfile", return_value=mock_sf):
            samples, sample_rate = tts_module.synthesise_to_file(mock_tts, "Hello", cfg)
        assert sample_rate == 22050
        assert samples.dtype == np.float32
        mock_sf.write.assert_not_called()

    @pytest.mark.parametrize("piper", [True, False])
    def test_creates_the_folder_of_the_output(self, tmp_path, piper):
        out = tmp_path / "new" / "out.wav"
        if piper:
            tts = self._piper(b"\x00\x40")
        else:
            tts = MagicMock()
            tts.generate.return_value = SimpleNamespace(samples=[0.1, 0.2], sample_rate=22050)
        tts_module.synthesise_to_file(tts, "はい" if piper else "Hello", TtsConfig(output=str(out)))
        assert out.is_file()

    @staticmethod
    def _piper(*blocks: bytes):
        """A Piper Plus voice that writes these blocks, one for each sentence."""
        def synthesize(text, wav_file, **kwargs):
            wav_file.setframerate(22050)
            wav_file.setsampwidth(2)
            wav_file.setnchannels(1)
            for block in blocks:
                wav_file.writeframes(block)

        model = MagicMock()
        model.synthesize.side_effect = synthesize
        return SimpleNamespace(backend="piper_plus", model=model, language_id=0)

    @pytest.mark.parametrize("options", [{}, {"play": True}, {"play": True, "no_save": True}])
    def test_piper_plus_output(self, tmp_path, options):
        out = tmp_path / "out.wav"
        tts = self._piper(b"\x00\x40", b"\x00\xc0\x00\x00")
        cfg = TtsConfig(language="jpn", output=str(out), speed=2.0, **options)
        samples, sample_rate = tts_module.synthesise_to_file(tts, "こんにちは。はい。", cfg)
        assert (samples.tolist(), samples.dtype, sample_rate) == ([0.5, -0.5, 0.0], np.float32, 22050)
        assert tts.model.synthesize.call_args.kwargs == {
            "speaker_id": 0, "length_scale": 0.5, "language_id": 0}
        assert out.exists() is not cfg.no_save
        if out.exists():
            assert soundfile.read(out)[0].tolist() == [0.5, -0.5, 0.0]

    @pytest.mark.parametrize("blocks", [
        [], [b""], [b"\0" * 8], [b"\x00\x40", b""], [b"\x00\x40", b"\0" * 8],
    ])
    def test_piper_plus_without_speech_is_an_error(self, tmp_path, blocks):
        out = tmp_path / "out.wav"
        cfg = TtsConfig(language="jpn", output=str(out))
        with pytest.raises(AudioError, match="No audio was made"):
            tts_module.synthesise_to_file(self._piper(*blocks), "はい。いいえ。", cfg)
        assert not out.exists()

    @pytest.mark.parametrize("text", ["გამა。", "はい。გამა。いいえ。"])
    def test_piper_plus_with_unknown_letters(self, tmp_path, text):
        out = tmp_path / "out.wav"
        tts = self._piper(b"\x00\x40")
        tts.letters = tts_module._JAPANESE_LETTERS
        with pytest.raises(AudioError, match="'გამა。'.*knows no letter"):
            tts_module.synthesise_to_file(tts, text, TtsConfig(language="jpn", output=str(out)))
        tts.model.synthesize.assert_not_called()
        assert not out.exists()

    @pytest.mark.parametrize("text", ["はい。", "ｶﾒﾗ", "２０２６。", "NHK", "α", "人々", "𠮷野家"])
    def test_piper_plus_letters(self, text):
        assert not tts_module._JAPANESE_LETTERS.isdisjoint(text)

    @pytest.mark.parametrize("lang, hint", [
        ("eng", "--lang eng-supertonic"), ("eng-kitten", "--lang eng-supertonic"),
        ("zho", "voice probably knows no word of this text.$"),
    ])
    def test_no_samples_is_an_error_and_writes_no_file(self, tmp_path, lang, hint):
        model = MagicMock()
        model.generate.return_value = SimpleNamespace(samples=[], sample_rate=0)
        tts = SimpleNamespace(backend="sherpa_onnx", model=model)
        out = tmp_path / "out.wav"
        with pytest.raises(AudioError, match=hint):
            tts_module.synthesise_to_file(tts, "sherox", TtsConfig(language=lang, output=str(out)))
        assert not out.exists()

    def test_english_words_are_separated_from_quotes_and_dashes(self):
        """The dictionary lookup drops “it’s” and man—my."""
        model = MagicMock()
        model.generate.return_value = SimpleNamespace(samples=[0.1], sample_rate=22050)
        cfg = TtsConfig(language="en", no_save=True)
        tts_module.synthesise_to_file(
            SimpleNamespace(backend="sherpa_onnx", model=model), "A man—my uncle: “it’s (fine)”", cfg)
        assert model.generate.call_args.kwargs["text"].split() == [
            "A", "man,", "my", "uncle:", "it's", "fine"]

    def test_exits_for_unsupported_backend(self):
        tts = SimpleNamespace(backend="unsupported_backend")
        cfg = TtsConfig(output="out.wav")
        with pytest.raises(ConfigError):
            tts_module.synthesise_to_file(tts, "Hello", cfg)

    def test_raises_assertion_error_for_unsupported_backend_when_error_mocked(self):
        tts = SimpleNamespace(backend="unsupported_backend")
        cfg = TtsConfig(output="out.wav")
        # Mock _error to not exit, so the code continues to the unreachable line
        with patch.object(tts_module, "_error"):
            with pytest.raises(AssertionError, match="unreachable"):
                tts_module.synthesise_to_file(tts, "Hello", cfg)


# ---------------------------------------------------------------------------
# _play
# ---------------------------------------------------------------------------

class TestPlay:
    def test_plays_audio(self):
        mock_sd = MagicMock()
        samples = np.zeros(1000, dtype=np.float32)
        with patch.dict("sys.modules", {"sounddevice": mock_sd}):
            tts_module._play(samples, 22050)
        mock_sd.play.assert_called_once_with(samples, samplerate=22050)
        mock_sd.wait.assert_called_once()

    def test_exits_when_sounddevice_missing(self):
        samples = np.zeros(1000, dtype=np.float32)
        with patch.dict("sys.modules", {"sounddevice": None}):
            with pytest.raises(ConfigError):
                tts_module._play(samples, 22050)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

class TestMain:
    def _mock_tts(self):
        mock_tts = MagicMock()
        mock_audio = MagicMock()
        mock_audio.samples = [0.1] * 100
        mock_audio.sample_rate = 22050
        mock_tts.generate.return_value = mock_audio
        return mock_tts

    def test_main_with_text(self, tmp_path):
        out = str(tmp_path / "out.wav")
        mock_sf = MagicMock()
        with patch("sys.argv", ["sherox.tts", "--text", "Hello", "--output", out]), \
             patch.object(tts_module, "build_tts", return_value=self._mock_tts()), \
             patch.object(tts_module, "_require_soundfile", return_value=mock_sf):
            tts_module.main()
        mock_sf.write.assert_called_once()

    def test_main_with_file(self, tmp_path):
        txt = tmp_path / "input.txt"
        txt.write_text("Hello world")
        out = str(tmp_path / "out.wav")
        mock_sf = MagicMock()
        with patch("sys.argv", ["sherox.tts", "--file", str(txt), "--output", out]), \
             patch.object(tts_module, "build_tts", return_value=self._mock_tts()), \
             patch.object(tts_module, "_require_soundfile", return_value=mock_sf):
            tts_module.main()
        mock_sf.write.assert_called_once()

    def test_main_exits_if_file_not_found(self, tmp_path):
        with patch("sys.argv", ["sherox.tts", "--file", str(tmp_path / "missing.txt")]), \
             pytest.raises(SystemExit):
            tts_module.main()

    def test_main_with_stdin(self, tmp_path):
        out = str(tmp_path / "out.wav")
        mock_sf = MagicMock()
        with patch("sys.argv", ["sherox.tts", "--output", out]), \
             patch("sys.stdin.isatty", return_value=False), \
             patch("sys.stdin.read", return_value="Hello stdin"), \
             patch.object(tts_module, "build_tts", return_value=self._mock_tts()), \
             patch.object(tts_module, "_require_soundfile", return_value=mock_sf):
            tts_module.main()
        mock_sf.write.assert_called_once()

    def test_main_stdin_tty_shows_prompt(self, tmp_path, capsys):
        out = str(tmp_path / "out.wav")
        mock_sf = MagicMock()
        with patch("sys.argv", ["sherox.tts", "--output", out]), \
             patch("sys.stdin.isatty", return_value=True), \
             patch("sys.stdin.read", return_value="Hello"), \
             patch.object(tts_module, "build_tts", return_value=self._mock_tts()), \
             patch.object(tts_module, "_require_soundfile", return_value=mock_sf):
            tts_module.main()

    @pytest.mark.parametrize("text", ["", "  \n", "...", "😀"])
    def test_text_without_words_is_an_error_before_a_voice_is_loaded(self, text, capsys):
        with patch("sys.argv", ["sherox.tts", "--text", text]), \
             patch("sys.stdin.read", side_effect=AssertionError("must not wait for stdin")), \
             patch.object(tts_module, "build_tts") as build, \
             pytest.raises(SystemExit) as exit_info:
            tts_module.main()
        assert exit_info.value.code == 1
        assert capsys.readouterr().err.count("[error]") == 1
        build.assert_not_called()

    @pytest.mark.parametrize("before", [None, b"old"])
    def test_failure_leaves_the_output_file_as_it_was(self, tmp_path, sherpa, capsys, before):
        out, model = tmp_path / "out.wav", MagicMock()
        if before is not None:
            out.write_bytes(before)
        model.generate.side_effect = [_audio(), _audio([])]
        tts = SimpleNamespace(backend="supertonic", model=model, lang_code="en")
        with patch("sys.argv", ["sherox.tts", "--lang", "eng-supertonic", "--text", "One. Two.",
                                "--output", str(out)]), \
             patch.object(tts_module, "build_tts", return_value=tts), \
             pytest.raises(SystemExit) as exit_info:
            tts_module.main()
        assert exit_info.value.code == 1
        assert "'Two.'" in capsys.readouterr().err
        assert (out.read_bytes() if out.exists() else None) == before

    def test_main_exits_on_empty_text(self, tmp_path):
        with patch("sys.argv", ["sherox.tts"]), \
             patch("sys.stdin.isatty", return_value=False), \
             patch("sys.stdin.read", return_value="   "), \
             pytest.raises(SystemExit):
            tts_module.main()

    def test_main_with_play(self, tmp_path):
        out = str(tmp_path / "out.wav")
        mock_sf = MagicMock()
        with patch("sys.argv", ["sherox.tts", "--text", "Hi", "--output", out, "--play"]), \
             patch.object(tts_module, "build_tts", return_value=self._mock_tts()), \
             patch.object(tts_module, "_play") as mock_play, \
             patch.object(tts_module, "_require_soundfile", return_value=mock_sf):
            tts_module.main()
        mock_play.assert_called_once()

    def test_main_with_play_no_save(self):
        mock_sf = MagicMock()
        with patch("sys.argv", ["sherox.tts", "--text", "Hi", "--play", "--no-save"]), \
             patch.object(tts_module, "build_tts", return_value=self._mock_tts()), \
             patch.object(tts_module, "_play") as mock_play, \
             patch.object(tts_module, "_require_soundfile", return_value=mock_sf):
            tts_module.main()
        mock_play.assert_called_once()
        mock_sf.write.assert_not_called()

    def test_main_with_output_none_sets_no_save(self):
        mock_sf = MagicMock()
        with patch("sys.argv", ["sherox.tts", "--text", "Hi", "--play", "--output", "none"]), \
             patch.object(tts_module, "build_tts", return_value=self._mock_tts()) as mock_build, \
             patch.object(tts_module, "_play"), \
             patch.object(tts_module, "_require_soundfile", return_value=mock_sf):
            tts_module.main()
        cfg = mock_build.call_args[0][0]
        assert cfg.no_save is True
        mock_sf.write.assert_not_called()

    def test_main_with_output_dash_sets_no_save(self):
        mock_sf = MagicMock()
        with patch("sys.argv", ["sherox.tts", "--text", "Hi", "--play", "--output", "-"]), \
             patch.object(tts_module, "build_tts", return_value=self._mock_tts()) as mock_build, \
             patch.object(tts_module, "_play"), \
             patch.object(tts_module, "_require_soundfile", return_value=mock_sf):
            tts_module.main()
        cfg = mock_build.call_args[0][0]
        assert cfg.no_save is True
        mock_sf.write.assert_not_called()

    def test_main_no_save_without_play_exits(self):
        with patch("sys.argv", ["sherox.tts", "--text", "Hi", "--no-save"]), \
             pytest.raises(SystemExit):
            tts_module.main()

    def test_main_exits_when_playback_requested_but_no_samples(self, tmp_path):
        out = str(tmp_path / "out.wav")
        mock_sf = MagicMock()
        # Mock synthesise_to_file to return None (no samples)
        with patch("sys.argv", ["sherox.tts", "--text", "Hi", "--output", out, "--play"]), \
             patch.object(tts_module, "build_tts", return_value=self._mock_tts()), \
             patch.object(tts_module, "synthesise_to_file", return_value=None), \
             patch.object(tts_module, "_require_soundfile", return_value=mock_sf), \
             pytest.raises(SystemExit):
            tts_module.main()

    def test_main_with_custom_model_dir(self, tmp_path):
        model_dir = tmp_path / "custom_model"
        model_dir.mkdir()
        out = str(tmp_path / "out.wav")
        mock_sf = MagicMock()
        with patch("sys.argv", [
            "sherox.tts", "--text", "Hello",
            "--model-dir", str(model_dir),
            "--output", out,
        ]), \
        patch.object(tts_module, "build_tts", return_value=self._mock_tts()), \
        patch.object(tts_module, "_require_soundfile", return_value=mock_sf):
            tts_module.main()
        mock_sf.write.assert_called_once()

    def test_main_normalizes_language_alias(self, tmp_path):
        out = str(tmp_path / "out.wav")
        mock_sf = MagicMock()
        with patch("sys.argv", ["sherox.tts", "--text", "Hi", "--lang", "jp", "--output", out]), \
             patch.object(tts_module, "build_tts", return_value=self._mock_tts()) as mock_build, \
             patch.object(tts_module, "_require_soundfile", return_value=mock_sf):
            tts_module.main()

        cfg = mock_build.call_args[0][0]
        assert cfg.language == "jpn"


# ---------------------------------------------------------------------------
# _require_soundfile — success path
# ---------------------------------------------------------------------------

class TestRequireSoundfileTts:
    def test_imports_when_sentinel_is_none(self):
        import types
        fake_sf = MagicMock()
        fake_sf.write = MagicMock()
        initial = types.SimpleNamespace(write=None)
        with patch.object(tts_module, "sf", initial):
            with patch.dict("sys.modules", {"soundfile": fake_sf}):
                result = tts_module._require_soundfile()
        assert result is fake_sf

    def test_returns_early_when_already_loaded(self):
        fake_sf = MagicMock()
        fake_sf.write = MagicMock()
        with patch.object(tts_module, "sf", fake_sf):
            result = tts_module._require_soundfile()
        assert result is fake_sf


# ---------------------------------------------------------------------------
# Chinese TTS (zho)
# ---------------------------------------------------------------------------

class TestChineseTts:
    """Tests for the Chinese (zho) TTS language entry."""

    def test_zho_in_models_registry(self):
        assert "zho" in tts_module._TTS_MODELS

    def test_zho_model_metadata_has_no_data_dir(self):
        """Chinese model uses lexicon, not espeak data_dir."""
        meta = tts_module._TTS_MODELS["zho"]
        assert meta.get("data_dir") == "" or "data_dir" not in meta

    def test_zho_model_metadata_has_lexicon(self):
        meta = tts_module._TTS_MODELS["zho"]
        assert meta.get("lexicon"), "zho model should have a non-empty lexicon entry"

    def test_zh_alias_normalises_to_zho(self):
        alias = tts_module._LANGUAGE_ALIASES.get("zh")
        assert alias == "zho"

    def test_zh_cn_alias_normalises_to_zho(self):
        assert tts_module._LANGUAGE_ALIASES.get("zh-cn") == "zho"

    def test_zh_tw_alias_normalises_to_zho(self):
        assert tts_module._LANGUAGE_ALIASES.get("zh-tw") == "zho"

    def test_cmn_alias_normalises_to_zho(self):
        assert tts_module._LANGUAGE_ALIASES.get("cmn") == "zho"

    def test_build_tts_zho_passes_lexicon_not_data_dir(self, tmp_path):
        """build_tts must pass lexicon= and data_dir='' for the zho model."""
        meta = tts_module._TTS_MODELS["zho"]
        model_dir = tmp_path / meta["extracted"]
        model_dir.mkdir(parents=True)
        (model_dir / meta["model"]).touch()
        (model_dir / meta["tokens"]).touch()
        (model_dir / meta["lexicon"]).touch()

        mock_sherpa = MagicMock()
        mock_config = MagicMock()
        mock_config.validate.return_value = True
        mock_sherpa.OfflineTtsConfig.return_value = mock_config
        mock_sherpa.OfflineTts.return_value = MagicMock()

        cfg = TtsConfig(language="zho", model_dir=str(model_dir))
        with patch.dict("sys.modules", {"sherpa_onnx": mock_sherpa}):
            tts_module.build_tts(cfg, tmp_path)

        vits_call = mock_sherpa.OfflineTtsVitsModelConfig.call_args
        assert vits_call is not None
        kwargs = vits_call.kwargs if vits_call.kwargs else dict(zip(
            ["model", "lexicon", "data_dir", "tokens"], vits_call.args
        ))
        assert kwargs.get("data_dir", "") == "", (
            "data_dir should be '' for zho (lexicon-based model)"
        )
        assert kwargs.get("lexicon", "") != "", "lexicon should be non-empty for zho"

    def test_build_tts_zho_via_zh_alias(self, tmp_path):
        """Passing --lang zh should resolve to the zho model directory."""
        meta = tts_module._TTS_MODELS["zho"]
        model_dir = tmp_path / meta["extracted"]
        model_dir.mkdir(parents=True)
        (model_dir / meta["model"]).touch()
        (model_dir / meta["tokens"]).touch()
        (model_dir / meta["lexicon"]).touch()

        mock_sherpa = MagicMock()
        mock_config = MagicMock()
        mock_config.validate.return_value = True
        mock_sherpa.OfflineTtsConfig.return_value = mock_config
        mock_sherpa.OfflineTts.return_value = MagicMock()

        cfg = TtsConfig(language="zh", model_dir=str(model_dir))
        with patch.dict("sys.modules", {"sherpa_onnx": mock_sherpa}):
            result = tts_module.build_tts(cfg, tmp_path)
        assert result.backend == "sherpa_onnx"


# ---------------------------------------------------------------------------
# Supertonic-3 TTS
# ---------------------------------------------------------------------------

class TestSupertonicTts:
    """Tests for the Supertonic-3 multi-language TTS model."""

    SUPERTONIC_LANGS = [
        "kor", "ara", "bul", "ces", "dan", "ell", "est", "fin",
        "hin", "hrv", "hun", "ita", "lit", "lav", "nld", "pol",
        "por", "ron", "rus", "slk", "slv", "swe", "tur", "ukr", "vie",
    ]

    def test_supertonic_base_metadata(self):
        meta = tts_module._SUPERTONIC_BASE
        assert meta["backend"] == "supertonic"
        assert meta["sample_rate"] == 44100
        assert "duration_predictor" in meta["files"]
        assert "text_encoder" in meta["files"]
        assert "vocoder" in meta["files"]

    def test_all_supertonic_languages_in_registry(self):
        for code in self.SUPERTONIC_LANGS:
            assert code in tts_module._TTS_MODELS, f"{code} missing from _TTS_MODELS"
            meta = tts_module._TTS_MODELS[code]
            assert meta["backend"] == "supertonic", f"{code} should use supertonic backend"

    def test_supertonic_languages_have_lang_code(self):
        for code in self.SUPERTONIC_LANGS:
            meta = tts_module._TTS_MODELS[code]
            assert "lang_code" in meta, f"{code} missing lang_code"
            assert len(meta["lang_code"]) == 2, f"{code} lang_code should be 2-letter"

    def test_supertonic_languages_share_url(self):
        urls = {tts_module._TTS_MODELS[c]["url"] for c in self.SUPERTONIC_LANGS}
        assert len(urls) == 1, "All supertonic languages should share the same URL"

    def test_supertonic_aliases_resolve(self):
        alias_map = {
            "ko": "kor", "ar": "ara", "bg": "bul", "cs": "ces",
            "da": "dan", "el": "ell", "et": "est", "fi": "fin",
            "hi": "hin", "hr": "hrv", "hu": "hun", "it": "ita",
            "lt": "lit", "lv": "lav", "nl": "nld", "dut": "nld",
            "pl": "pol", "pt": "por", "ro": "ron", "rum": "ron",
            "ru": "rus", "sk": "slk", "sl": "slv", "sv": "swe",
            "tr": "tur", "uk": "ukr", "vi": "vie",
        }
        for alias, expected in alias_map.items():
            assert tts_module._LANGUAGE_ALIASES.get(alias) == expected, (
                f"Alias '{alias}' should resolve to '{expected}'"
            )

    def test_existing_languages_not_overridden(self):
        """Languages with dedicated models should NOT use supertonic."""
        for code in ["eng", "deu", "fra", "spa", "ind", "zho", "jpn"]:
            assert code in tts_module._TTS_MODELS
            meta = tts_module._TTS_MODELS[code]
            assert meta["backend"] != "supertonic", (
                f"{code} should keep its dedicated model, not supertonic"
            )

    def test_indonesian_supertonic_available(self):
        """Indonesian Supertonic-3 (ind-supertonic) should be available."""
        meta = tts_module._TTS_MODELS["ind-supertonic"]
        assert meta["backend"] == "supertonic"
        assert meta["lang_code"] == "id"

    def test_japanese_supertonic_available(self):
        """Japanese Supertonic-3 (jpn-supertonic) should be available."""
        meta = tts_module._TTS_MODELS["jpn-supertonic"]
        assert meta["backend"] == "supertonic"
        assert meta["lang_code"] == "ja"

    def test_japanese_supertonic_alias_resolves(self):
        assert tts_module._normalize_language("jpn-supertonic") == "jpn-supertonic"

    def test_japanese_supertonic_shares_supertonic_url(self):
        meta = tts_module._TTS_MODELS["jpn-supertonic"]
        assert meta["url"] == tts_module._SUPERTONIC_BASE["url"]

    def test_parse_args_supertonic_lang(self):
        with patch("sys.argv", ["sherox.tts", "--lang", "kor"]):
            args = tts_module.parse_args()
        assert args.lang == "kor"

    def test_parse_args_supertonic_lang_alias(self):
        with patch("sys.argv", ["sherox.tts", "--lang", "ko"]):
            args = tts_module.parse_args()
        assert args.lang == "ko"

    def test_build_tts_supertonic(self, tmp_path):
        meta = tts_module._TTS_MODELS["rus"]
        model_dir = tmp_path / "models" / "supertonic" / meta["extracted"]
        model_dir.mkdir(parents=True)
        for f in meta["files"].values():
            (model_dir / f).touch()

        mock_sherpa = MagicMock()
        mock_config = MagicMock()
        mock_config.validate.return_value = True
        mock_sherpa.OfflineTtsConfig.return_value = mock_config
        mock_sherpa.OfflineTts.return_value = MagicMock()

        cfg = TtsConfig(language="rus")
        with patch.dict("sys.modules", {"sherpa_onnx": mock_sherpa}):
            result = tts_module.build_tts(cfg, tmp_path)
        assert result.backend == "supertonic"
        assert result.lang_code == "ru"

    def test_synthesise_to_file_supertonic(self):
        """Regression guard: the real supertonic-3 model outputs 44100 Hz, not
        the 24000 Hz sherox used to assume — sample_rate must come from the
        generation result (audio.sample_rate), never a static/hardcoded value,
        or the written WAV plays back at the wrong speed/pitch."""
        mock_sf = MagicMock()
        mock_tts_instance = MagicMock()
        mock_audio = MagicMock()
        mock_audio.samples = [0.1, 0.2, 0.3]
        mock_audio.sample_rate = 44100
        mock_tts_instance.generate.return_value = mock_audio

        tts = SimpleNamespace(
            backend="supertonic",
            model=mock_tts_instance,
            lang_code="ko",
        )
        cfg = TtsConfig(output="out.wav", language="kor")
        with patch.object(tts_module, "_require_soundfile", return_value=mock_sf):
            samples, sr = tts_module.synthesise_to_file(tts, "안녕하세요", cfg)
        assert sr == 44100
        assert samples.dtype == np.float32
        mock_sf.write.assert_called_once_with("out.wav", samples, samplerate=44100)

    def test_synthesise_to_file_supertonic_passes_lang(self):
        mock_sf = MagicMock()
        mock_tts_instance = MagicMock()
        mock_audio = MagicMock()
        mock_audio.samples = [0.1, 0.2]
        mock_audio.sample_rate = 44100
        mock_tts_instance.generate.return_value = mock_audio

        tts = SimpleNamespace(
            backend="supertonic",
            model=mock_tts_instance,
            lang_code="ja",
        )
        cfg = TtsConfig(output="out.wav", language="jpn")
        with patch.object(tts_module, "_require_soundfile", return_value=mock_sf):
            tts_module.synthesise_to_file(tts, "こんにちは", cfg)

        call_args = mock_tts_instance.generate.call_args
        gen_config = call_args[0][1]
        assert gen_config.extra == {"lang": "ja"}

    def test_kitten_model_is_loaded_once(self, tmp_path):
        """Every call built its own OfflineTts, so tts_server's cache had no effect."""
        model_dir = _stage(_default_dir(tmp_path, "eng-kitten"), "eng-kitten")
        _stage_english(tmp_path / "models")
        sherpa = MagicMock()
        generate = sherpa.OfflineTts.return_value.generate
        generate.return_value = MagicMock(samples=[0.5, -0.5], sample_rate=24000)
        cfg = TtsConfig(language="eng-kitten", speaker_id=3, speed=1.5, no_save=True)
        with patch.dict("sys.modules", {"sherpa_onnx": sherpa}):
            tts = tts_module.build_tts(cfg, tmp_path)
            for text in ("Hello", "world"):
                samples, sample_rate = tts_module.synthesise_to_file(tts, text, cfg)
        sherpa.OfflineTts.assert_called_once()
        paths = dict(sherpa.OfflineTtsKittenModelConfig.call_args.kwargs)
        assert Path(paths.pop("lexicon")).name == "lexicon.txt"
        assert paths == {
            "model": str(model_dir / "model.int8.onnx"), "voices": str(model_dir / "voices.bin"),
            "tokens": str(model_dir / "tokens.txt")}
        assert [c.kwargs for c in generate.call_args_list] == [
            {"text": "Hello", "sid": 3, "speed": 1.5}, {"text": "world", "sid": 3, "speed": 1.5}]
        assert (samples.tolist(), sample_rate) == ([0.5, -0.5], 24000)

    def test_split_sentences(self):
        assert tts_module._split_sentences("こんにちは。今日はいい天気ですね。") == [
            "こんにちは。", "今日はいい天気ですね。",
        ]
        assert tts_module._split_sentences("Hello world. How are you?") == [
            "Hello world.", "How are you?",
        ]
        # No sentence-ending punctuation: treated as one sentence, unsplit.
        assert tts_module._split_sentences("hello world") == ["hello world"]
        # Trailing punctuation with nothing after shouldn't produce an empty segment.
        assert tts_module._split_sentences("Only one sentence!") == ["Only one sentence!"]

    @pytest.mark.parametrize("text, sentences", [
        ("Pi is 3.14 today.", ["Pi is 3.14 today."]),
        ("Go to example.com now.", ["Go to example.com now."]),
        ("Version 2.0 costs $4.99. Buy it!", ["Version 2.0 costs $4.99.", "Buy it!"]),
        ("Wait... really?! Yes.\nNo.", ["Wait...", "really?!", "Yes.", "No."]),
        ("え！？本当。。。そう", ["え！？", "本当。。。", "そう"]),
        # A part without words would become a noise, or nothing.
        ("Hello. ... Bye. 😀", ["Hello. ...", "Bye. 😀"]),
        ("... Hello. Bye.", ["... Hello.", "Bye."]),
        # Japanese often has narrow ? and !, without a space after them.
        ("元気?今日は3.5度です!寒い", ["元気?", "今日は3.5度です!", "寒い"]),
    ])
    def test_split_only_at_the_end_of_sentences(self, text, sentences):
        """Numbers, addresses and ... were synthesised in pieces, with pauses."""
        assert tts_module._split_sentences(text) == sentences

    def test_trim_silence_removes_only_leading_and_trailing(self):
        silence = np.zeros(20, dtype=np.float32)
        voiced = np.ones(50, dtype=np.float32)
        clip = np.concatenate([silence, voiced, silence])
        trimmed = tts_module._trim_silence(clip, sample_rate=1000)
        np.testing.assert_array_equal(trimmed, voiced)

    def test_trim_silence_all_silent_returns_unchanged(self):
        clip = np.zeros(100, dtype=np.float32)
        trimmed = tts_module._trim_silence(clip, sample_rate=1000)
        np.testing.assert_array_equal(trimmed, clip)

    def test_synthesise_to_file_supertonic_multi_sentence_trims_and_pauses(self):
        """Regression guard for the reported "no pause despite a period"
        complaint: supertonic-3's own inter-sentence pausing is too weak to
        be reliably audible, and each generate() call pads its own clip with
        ~400-550ms of leading/trailing silence — enough to swamp any pause
        inserted between naively-concatenated clips. Each sentence must be
        generated separately, trimmed to its voiced content, then joined with
        exactly one fixed-length pause (tuned by ear against real audio)."""
        mock_sf = MagicMock()
        mock_tts_instance = MagicMock()
        sr = 1000  # small rate keeps the test arrays tiny and exact

        def make_clip(voiced_len):
            silence = np.zeros(20, dtype=np.float32)
            voiced = np.ones(voiced_len, dtype=np.float32)
            return np.concatenate([silence, voiced, silence])

        clip1 = make_clip(50)
        clip2 = make_clip(80)
        seen_sentences = []

        def fake_generate(sentence, gen_config):
            seen_sentences.append(sentence)
            audio = MagicMock()
            audio.samples = (clip1 if len(seen_sentences) == 1 else clip2).tolist()
            audio.sample_rate = sr
            return audio

        mock_tts_instance.generate.side_effect = fake_generate

        tts = SimpleNamespace(backend="supertonic", model=mock_tts_instance, lang_code="ja")
        cfg = TtsConfig(output="out.wav", language="jpn")
        with patch.object(tts_module, "_require_soundfile", return_value=mock_sf):
            samples, sr_out = tts_module.synthesise_to_file(
                tts, "こんにちは。今日はいい天気ですね。", cfg,
            )

        assert seen_sentences == ["こんにちは。", "今日はいい天気ですね。"]
        pause_len = int(sr * tts_module._SUPERTONIC_SENTENCE_PAUSE_MS / 1000)
        assert len(samples) == 50 + pause_len + 80
        # the pause itself must be silent
        pause_region = samples[50:50 + pause_len]
        assert np.all(pause_region == 0)
        assert sr_out == sr

    def test_synthesise_to_file_supertonic_single_sentence_unaffected(self):
        """Text with no sentence-ending punctuation must take the single-call
        path unchanged (no splitting, no inter-clip pause to insert)."""
        mock_sf = MagicMock()
        mock_tts_instance = MagicMock()
        mock_audio = MagicMock()
        mock_audio.samples = np.concatenate([
            np.zeros(20, dtype=np.float32), np.ones(50, dtype=np.float32), np.zeros(20, dtype=np.float32),
        ]).tolist()
        mock_audio.sample_rate = 1000
        mock_tts_instance.generate.return_value = mock_audio

        tts = SimpleNamespace(backend="supertonic", model=mock_tts_instance, lang_code="ja")
        cfg = TtsConfig(output="out.wav", language="jpn")
        with patch.object(tts_module, "_require_soundfile", return_value=mock_sf):
            samples, sr = tts_module.synthesise_to_file(tts, "hello world", cfg)

        assert mock_tts_instance.generate.call_count == 1
        assert len(samples) == 50  # edges trimmed, no pause inserted


# ---------------------------------------------------------------------------
# Voices without sound, and their replacements
# ---------------------------------------------------------------------------

_REPLACED = {
    "deu": ("de", ["deu", "de", "ger", "de-de", "de_DE", "DEU"]),
    "fra": ("fr", ["fra", "fr", "fre", "fr-fr", "fr_FR"]),
    "spa": ("es", ["spa", "es", "es-es", "es_ES"]),
    "ind": ("id", ["ind", "id", "id-id", "id_ID"]),
}
_REQUESTS = [(request, f"{lang}-supertonic", code)
             for lang, (code, requests) in _REPLACED.items()
             for request in [*requests, f"{lang}-supertonic"]]


class TestResolveVoice:
    @pytest.mark.parametrize("request_, voice, _", _REQUESTS)
    def test_replaces_voices_without_sound(self, request_, voice, _):
        told = []
        assert tts_module.resolve_voice(request_, warn=told.append) == voice
        if request_ == voice:
            assert told == []
        else:
            [message] = told
            for fact in (voice, "another speaker", "22050 Hz", "44100 Hz", "120 MB"):
                assert fact in message

    @pytest.mark.parametrize("lang", sorted(_REPLACED))
    @pytest.mark.parametrize("options", [{"strict": True}, {"model_dir": "my/piper"}])
    def test_strict_and_model_dir_do_not_replace(self, lang, options):
        with pytest.raises(ConfigError, match=f"--lang {lang}-supertonic"):
            tts_module.resolve_voice(lang, **options)

    @pytest.mark.parametrize("request_, voice", [
        ("en", "eng"), ("ja", "jpn"), ("zh", "zho"), ("eng-kitten", "eng-kitten"), ("ko", "kor"),
    ])
    @pytest.mark.parametrize("strict", [False, True])
    def test_other_voices_are_unchanged(self, request_, voice, strict):
        assert tts_module.resolve_voice(request_, strict=strict, warn=pytest.fail) == voice

    @pytest.mark.parametrize("lang", ["xyz", "", "de-supertonic", "zho-supertonic"])
    def test_unknown_language(self, lang):
        with pytest.raises(ConfigError, match="Unsupported language"):
            tts_module.resolve_voice(lang)

    @pytest.mark.parametrize("request_, voice, code", _REQUESTS)
    def test_python(self, tmp_path, sherpa, no_network, request_, voice, code):
        _stage(_default_dir(tmp_path, voice), voice)
        cfg = TtsConfig(language=request_, speaker_id=7, speed=1.5, num_threads=3, no_save=True)
        tts = tts_module.build_tts(cfg, tmp_path)
        _, sample_rate = tts_module.synthesise_to_file(tts, "Halo.", cfg)
        assert sherpa.OfflineTtsModelConfig.call_args.kwargs["num_threads"] == 3
        [call] = sherpa.OfflineTts.return_value.generate.call_args_list
        text, generation = call.args
        assert (text, generation.sid, generation.speed, generation.extra) == (
            "Halo.", 7, 1.5, {"lang": code})
        assert sample_rate == 44100

    def test_command_line(self, tmp_path, sherpa, no_network, capsys):
        out = tmp_path / "ind.wav"
        _stage(tmp_path / "supertonic", "ind-supertonic")
        with patch.object(tts_module, "_ensure_model", return_value=tmp_path / "supertonic"), \
             patch("sys.argv", ["sherox.tts", "--lang", "id_ID", "--text", "Selamat pagi",
                                "--output", str(out)]):
            tts_module.main()
        assert soundfile.info(out).samplerate == 44100
        assert "Language: ind-supertonic" in capsys.readouterr().out

    def test_command_line_strict(self, sherpa, no_network, capsys):
        with patch("sys.argv", ["sherox.tts", "--lang", "de", "--strict-lang", "--text", "Hallo"]), \
             pytest.raises(SystemExit) as exit_info:
            tts_module.main()
        assert exit_info.value.code == 1
        assert "deu-supertonic instead" in " ".join(capsys.readouterr().err.split())
        sherpa.OfflineTts.assert_not_called()


# ---------------------------------------------------------------------------
# Local model files
# ---------------------------------------------------------------------------

_VOICES = {     # voice -> the class that gets the paths
    "eng": "OfflineTtsVitsModelConfig",
    "eng-kitten": "OfflineTtsKittenModelConfig",
    "zho": "OfflineTtsVitsModelConfig",
    "rus": "OfflineTtsSupertonicModelConfig",
}


@pytest.mark.usefixtures("no_network")
class TestLocalModels:
    """Files that are there must be used without any download, also not of other files."""

    @staticmethod
    def _paths(sherpa, lang) -> dict[str, Path]:
        paths = dict(getattr(sherpa, _VOICES[lang]).call_args.kwargs)
        rules = sherpa.OfflineTtsConfig.call_args.kwargs["rule_fsts"]
        if lang.startswith("eng"):
            assert "\nhello || h ə l\n" in sherpa.lexicon         # what _stage_english() wrote
            assert not Path(paths.pop("lexicon")).exists()
        return {key: Path(p) for key, p in {**paths, "rules": rules}.items() if p}

    @pytest.mark.parametrize("no_download", [False, True])
    @pytest.mark.parametrize("lang", _VOICES)
    def test_custom_directory_needs_nothing_else(self, tmp_path, sherpa, lang, no_download):
        custom, project = _stage(tmp_path / "custom", lang), tmp_path / "project"
        if lang.startswith("eng"):
            _stage_english(custom)
        cfg = TtsConfig(language=lang, model_dir=str(custom), no_download=no_download)
        tts_module.build_tts(cfg, project)
        paths = self._paths(sherpa, lang)
        assert all(path.is_file() and path.is_relative_to(custom) for path in paths.values())
        assert not project.exists()

    @pytest.mark.parametrize("lang", _VOICES)
    def test_staged_installation(self, tmp_path, sherpa, lang):
        folder = _stage(_default_dir(tmp_path, lang), lang)
        models = _stage_english(tmp_path / "models")
        tts_module.build_tts(TtsConfig(language=lang, no_download=True), tmp_path)
        paths = self._paths(sherpa, lang)
        assert all(path.is_file() for path in paths.values())
        if lang.startswith("eng"):
            assert paths.pop("rules") == models / "english-tn" / "english_tn.fst"
        assert all(path.parent == folder for path in paths.values())

    @pytest.mark.parametrize("lang", ["eng", "eng-kitten"])
    def test_custom_directory_with_staged_english_files(self, tmp_path, sherpa, lang):
        custom = _stage(tmp_path / "custom", lang)
        models = _stage_english(tmp_path / "project" / "models")
        cfg = TtsConfig(language=lang, model_dir=str(custom))
        tts_module.build_tts(cfg, tmp_path / "project")
        paths = self._paths(sherpa, lang)
        assert paths.pop("rules").is_relative_to(models)
        assert all(path.parent == custom for path in paths.values())

    @pytest.mark.parametrize("no_download", [False, True])
    @pytest.mark.parametrize("lang", _VOICES)
    def test_incomplete_custom_directory(self, tmp_path, sherpa, lang, no_download):
        custom, project = _stage(tmp_path / "custom", lang), tmp_path / "project"
        victims = sorted(custom.iterdir())[:2]
        for victim in victims:
            victim.unlink()
        cfg = TtsConfig(language=lang, model_dir=str(custom), no_download=no_download)
        with pytest.raises(ConfigError) as error:
            tts_module.build_tts(cfg, project)
        assert all(victim.name in str(error.value) for victim in victims)
        assert not project.exists()

    @pytest.mark.parametrize("lang", _VOICES)
    def test_missing_custom_directory(self, tmp_path, sherpa, lang):
        cfg = TtsConfig(language=lang, model_dir=str(tmp_path / "nowhere"))
        with pytest.raises(ConfigError, match="Model directory not found"):
            tts_module.build_tts(cfg, tmp_path / "project")
        assert not (tmp_path / "project").exists()

    @pytest.mark.parametrize("lang", ["deu", "deu-supertonic", "rus"])
    def test_piper_directory_is_not_taken_for_supertonic(self, tmp_path, sherpa, lang):
        piper = _stage(tmp_path / "piper", "deu")
        with pytest.raises(ConfigError):
            tts_module.build_tts(TtsConfig(language=lang, model_dir=str(piper)), tmp_path / "project")
        sherpa.OfflineTts.assert_not_called()
        assert not (tmp_path / "project").exists()

    @pytest.mark.parametrize("lang", _VOICES)
    def test_no_download_names_the_missing_directory(self, tmp_path, sherpa, lang):
        with pytest.raises(ConfigError, match="downloads are off") as error:
            tts_module.build_tts(TtsConfig(language=lang, no_download=True), tmp_path)
        assert str(_default_dir(tmp_path, lang)) in str(error.value)
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize("lang", ["eng", "eng-kitten"])
    def test_no_download_names_the_missing_english_files(self, tmp_path, sherpa, lang):
        custom = _stage(tmp_path / "custom", lang)
        cfg = TtsConfig(language=lang, model_dir=str(custom), no_download=True)
        with pytest.raises(ConfigError, match="downloads are off") as error:
            tts_module.build_tts(cfg, tmp_path / "project")
        for name in ("lexicon-en-us.txt", "english_tn.fst"):
            assert name in str(error.value)
        assert not (tmp_path / "project").exists()

    def test_no_download_uses_the_shared_cache(self, tmp_path, sherpa, monkeypatch):
        monkeypatch.setenv("SHEROX_CACHE_DIR", str(tmp_path / "cache"))
        meta = tts_module._TTS_MODELS["zho"]
        _stage(tmp_path / "cache" / f"tts_zho__{meta['extracted']}", "zho")
        tts_module.build_tts(TtsConfig(language="zho", no_download=True), tmp_path / "project")
        assert self._paths(sherpa, "zho")["model"].is_file()

    @pytest.mark.parametrize("staged", [False, True])
    def test_no_download_piper_plus(self, tmp_path, staged):
        """piper-plus downloads by itself, but not in find_voice()."""
        folder = tmp_path / "models" / "piper-plus"
        names = tts_module._TTS_MODELS["jpn"]["files"]
        if staged:
            folder.mkdir(parents=True)
            for name in names:
                (folder / name).touch()
        piper = MagicMock()
        piper.find_voice.return_value = [folder / name for name in names]
        cfg = TtsConfig(language="jpn", no_download=True)
        with patch.object(tts_module, "_require_piper_plus", return_value=piper):
            if staged:
                assert tts_module.build_tts(cfg, tmp_path).backend == "piper_plus"
            else:
                with pytest.raises(ConfigError, match="config.json"):
                    tts_module.build_tts(cfg, tmp_path)
                assert not folder.exists()
        piper.ensure_voice_exists.assert_not_called()

    def test_incomplete_default_directory_says_what_to_do(self, tmp_path, sherpa):
        folder = _stage(_default_dir(tmp_path, "rus"), "rus")
        (folder / "voice.bin").unlink()
        with pytest.raises(ConfigError, match="lacks voice.bin. Delete the directory"):
            tts_module.build_tts(TtsConfig(language="rus"), tmp_path)

    def test_command_line_options(self, tmp_path):
        with patch("sys.argv", [
            "sherox.tts", "--text", "Hi", "--lang", "eng", "--model-dir", "voice",
            "--no-download", "--lexicon", "words.txt", "--strict-lang",
        ]), patch.object(tts_module, "build_tts", side_effect=ConfigError) as build, \
             pytest.raises(SystemExit):
            tts_module.main()
        cfg = build.call_args.args[0]
        assert (cfg.model_dir, cfg.no_download, cfg.lexicon, cfg.strict_language) == (
            "voice", True, "words.txt", True)


# ---------------------------------------------------------------------------
# What a voice returns
# ---------------------------------------------------------------------------

_SENTENCES = "One. Two."


class TestCheckAudio:
    """An unusable result for one sentence must not become a file with a gap or a pause."""

    BAD = [
        # what the voice makes of each sentence; the error
        ([_audio([], 44100)], AudioError),
        ([_audio([], 0)], AudioError),
        ([_audio([]), _audio([])], AudioError),
        ([_audio([0.0] * 100)], AudioError),
        ([_audio(), _audio([0.0] * 100)], AudioError),
        ([_audio(), _audio([])], AudioError),
        ([_audio([]), _audio()], AudioError),
        ([_audio([1e-5] * 100)], AudioError),
        ([_audio(), _audio([-1e-5] * 100)], AudioError),
        ([_audio([0.0, 1e-40])], AudioError),
        ([_audio([0.5, float("nan")])], SherpaError),
        ([_audio(), _audio([float("inf")])], SherpaError),
        ([_audio([0.5], 0)], SherpaError),
        ([_audio([0.5], -1)], SherpaError),
        ([_audio([0.5], float("nan"))], SherpaError),
        ([_audio([0.5], None)], SherpaError),
        ([_audio(), _audio(sample_rate=22050)], SherpaError),
        ([_audio([[0.5] * 100])], SherpaError),
        ([_audio([[0.5, 0.5]] * 100)], SherpaError),
    ]

    @pytest.mark.parametrize("results, error", BAD)
    def test_supertonic(self, tmp_path, sherpa, results, error):
        out = tmp_path / "out.wav"
        model = MagicMock()
        model.generate.side_effect = results
        tts = SimpleNamespace(backend="supertonic", model=model, lang_code="en")
        text = " ".join(_SENTENCES.split()[:len(results)])
        with pytest.raises(SherpaError) as raised:
            tts_module.synthesise_to_file(tts, text, TtsConfig(output=str(out)))
        assert raised.type is error         # an AudioError is a SherpaError, too
        assert not out.exists()

    @pytest.mark.parametrize("results, error", [bad for bad in BAD if len(bad[0]) == 1])
    @pytest.mark.parametrize("lang", ["eng", "eng-kitten", "zho"])
    def test_other_voices(self, tmp_path, lang, results, error):
        out = tmp_path / "out.wav"
        model = MagicMock()
        model.generate.side_effect = results
        tts = SimpleNamespace(backend=tts_module._TTS_MODELS[lang]["backend"], model=model)
        with pytest.raises(SherpaError) as raised:
            tts_module.synthesise_to_file(tts, "One.", TtsConfig(language=lang, output=str(out)))
        assert raised.type is error
        assert not out.exists()

    def test_quiet_speech_is_audio(self, sherpa):
        """Some zho speakers say a short word with a peak of about 0.01."""
        tts = SimpleNamespace(backend="sherpa_onnx", model=MagicMock())
        tts.model.generate.return_value = _audio([0.004, -0.004])
        samples, _ = tts_module.synthesise_to_file(
            tts, "是", TtsConfig(language="zho", no_save=True))
        assert len(samples) == 2

    @pytest.mark.parametrize("backend", ["sherpa_onnx", "kitten", "supertonic", "piper_plus"])
    @pytest.mark.parametrize("text", ["", " \n", "...", "。", "😀"])
    def test_text_without_words(self, tmp_path, backend, text):
        out, model = tmp_path / "out.wav", MagicMock()
        with pytest.raises(AudioError, match="nothing to speak"):
            tts_module.synthesise_to_file(
                SimpleNamespace(backend=backend, model=model), text, TtsConfig(output=str(out)))
        assert model.mock_calls == []
        assert not out.exists()

    def test_error_names_the_sentence(self, sherpa):
        model = MagicMock()
        model.generate.side_effect = [_audio(), _audio([])]
        tts = SimpleNamespace(backend="supertonic", model=model, lang_code="en")
        with pytest.raises(AudioError, match="'Two.'"):
            tts_module.synthesise_to_file(tts, _SENTENCES, TtsConfig(no_save=True))


class TestUnknownLetters:
    """The voices make a noise of letters they do not know, sometimes a loud one."""

    @staticmethod
    def _synthesise(folder, lang, letters, text) -> Path:
        _stage_letters(_stage(folder, lang), lang, letters)
        out = folder / "out.wav"
        cfg = TtsConfig(language=lang, model_dir=str(folder), output=str(out))
        tts_module.synthesise_to_file(tts_module.build_tts(cfg, folder), text, cfg)
        return out

    @pytest.mark.parametrize("lang, letters, text", [
        ("zho", "你好", "你好。"),
        ("zho", "你好", "Hello 你!"),
        ("zho", "ok", "OK"),                        # and looks up lower case
        ("hin", "सेब1", "१. सेब।"),                  # digits that the voice lacks
        ("zho", "不", "\uf967"),                     # sherpa-onnx composes the text
        ("eng-supertonic", "Helo5\u0301", "Hello."),
        ("eng-supertonic", "Helo5\u0301", "Hello გამა. 5"),
        ("eng-supertonic", "Helo5\u0301", "\u00e9"),  # and decomposes it for these voices
        ("eng-supertonic", "Helo5\u0301", "５"),
        ("kor", "\u1112\u1161\u11ab", "한."),
    ])
    def test_known(self, tmp_path, sherpa, lang, letters, text):
        assert self._synthesise(tmp_path, lang, letters, text).exists()

    @pytest.mark.parametrize("lang, letters, text, named", [
        ("zho", "你好", "Hello world.", "Hello world."),
        ("zho", "你好", "2026", "2026"),
        ("eng-supertonic", "Helo.\u05c1", "გამა.", "გამა."),
        ("eng-supertonic", "Helo.\u05c1", "Hello. გამა.", "გამა."),
        ("eng-supertonic", "Helo.\u05c1", "\ufb2a", "\ufb2a"),        # knows only its dot
        ("eng-supertonic", "Helo.\u05c1", "𝐇𝐞𝐥𝐥𝐨", "𝐇𝐞𝐥𝐥𝐨"),    # dropped, not decomposed
    ])
    def test_unknown(self, tmp_path, sherpa, lang, letters, text, named):
        with pytest.raises(AudioError, match=f"'{named}'.*knows no"):
            self._synthesise(tmp_path, lang, letters, text)
        sherpa.OfflineTts.return_value.generate.assert_not_called()
        assert not (tmp_path / "out.wav").exists()


# ---------------------------------------------------------------------------
# English dictionary
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lang", ["eng", "eng-kitten"])
class TestEnglishDictionary:
    def _build(self, tmp_path, lang, **options):
        _stage(_default_dir(tmp_path, lang), lang)
        _stage_english(tmp_path / "models")
        return tts_module.build_tts(TtsConfig(language=lang, no_download=True, **options), tmp_path)

    def test_unknown_words_are_named(self, tmp_path, sherpa, lang):
        tts = self._build(tmp_path, lang)
        assert tts_module.missing_words(tts, "Hello Sherox world, sherox!") == ["Sherox", "sherox"]
        assert tts_module.missing_words(tts, "Hello world 5.") == []

    @pytest.mark.parametrize("text", ["Sherox.", "Sherox, sherox!"])
    def test_punctuation_does_not_hide_that_no_word_is_known(self, tmp_path, sherpa, lang, text):
        """The voice makes a short noise of the full stop."""
        tts, out = self._build(tmp_path, lang), tmp_path / "out.wav"
        with pytest.raises(AudioError, match="probably knows no word"):
            tts_module.synthesise_to_file(tts, text, TtsConfig(language=lang, output=str(out)))
        assert not out.exists()

    def test_own_words(self, tmp_path, sherpa, lang):
        words = tmp_path / "words.txt"
        words.write_text("# names\nSherox || h ə\nhello || l\n")
        tts = self._build(tmp_path, lang, lexicon=str(words))
        # The last entry of a word counts.
        assert sherpa.lexicon.endswith(
            "\nhello || h ə l\nworld || h ə l\n\nSherox || h ə\nhello || l\n")
        assert tts_module.missing_words(tts, "Hello sherox") == []
        merged = Path(getattr(sherpa, _VOICES[lang]).call_args.kwargs["lexicon"])
        assert not merged.exists()

    @pytest.mark.parametrize("content, message", [
        ("Sherox || h Q", "line 1: the voice has no phone 'Q'"),
        ("Sherox || h\nother h", "line 2: expected 'word || phones'"),
        ("Sherox ||", "line 1: expected"),
        ("# nothing", "is empty"),
        (None, "not found"),
    ])
    def test_unusable_own_words(self, tmp_path, sherpa, capsys, lang, content, message):
        words = tmp_path / "words.txt"
        if content is not None:
            words.write_text(content)
        with pytest.raises(ConfigError, match=message):
            self._build(tmp_path, lang, lexicon=str(words))
        assert capsys.readouterr().err.count("[error]") == 1
        sherpa.OfflineTts.assert_not_called()

    def test_command_line_warns(self, tmp_path, sherpa, capsys, lang):
        tts = self._build(tmp_path, lang)
        with patch.object(tts_module, "build_tts", return_value=tts), \
             patch("sys.argv", ["sherox.tts", "--lang", lang, "--text", "Hello Sherox",
                                "--output", str(tmp_path / "out.wav")]):
            tts_module.main()
        message = " ".join(capsys.readouterr().err.split())
        assert "leave out" in message and "Sherox" in message


def test_own_words_need_an_english_dictionary(tmp_path, sherpa, no_network):
    words = tmp_path / "words.txt"
    words.write_text("Sherox || h")
    for lang in ("eng-supertonic", "zho", "jpn"):
        with pytest.raises(ConfigError, match="--lexicon"):
            tts_module.build_tts(TtsConfig(language=lang, lexicon=str(words)), tmp_path)
