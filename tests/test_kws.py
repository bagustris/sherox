"""Tests for sherox.kws — keyword spotting module."""
from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch, mock_open

import numpy as np
import pytest
import soundfile as sf

import sherox.kws as kws_module
from sherox import AudioError, ConfigError, SherpaError
from sherox.config import KwsConfig

from .test_utils import _make_archive


# ---------------------------------------------------------------------------
# parse_args
# ---------------------------------------------------------------------------

class TestParseArgs:
    def test_mic_mode(self):
        with patch("sys.argv", ["sherox.kws", "--mic", "--keywords", "hey sherpa"]):
            args = kws_module.parse_args()
        assert args.mic is True
        assert args.wav is None

    def test_wav_mode(self):
        with patch("sys.argv", ["sherox.kws", "--wav", "audio.wav", "--keywords", "hey"]):
            args = kws_module.parse_args()
        assert args.wav == "audio.wav"
        assert args.mic is False

    def test_mic_and_wav_mutually_exclusive(self):
        with patch("sys.argv", [
            "sherox.kws", "--mic", "--wav", "a.wav", "--keywords", "hey"
        ]):
            with pytest.raises(SystemExit):
                kws_module.parse_args()

    def test_requires_mic_or_wav(self):
        with patch("sys.argv", ["sherox.kws", "--keywords", "hey"]):
            with pytest.raises(SystemExit):
                kws_module.parse_args()

    def test_keywords_argument(self):
        with patch("sys.argv", ["sherox.kws", "--mic", "--keywords", "hey sherpa, ok google"]):
            args = kws_module.parse_args()
        assert args.keywords == "hey sherpa, ok google"

    def test_keywords_file_argument(self):
        with patch("sys.argv", ["sherox.kws", "--mic", "--keywords-file", "kws.txt"]):
            args = kws_module.parse_args()
        assert args.keywords_file == "kws.txt"

    def test_keywords_and_keywords_file_mutually_exclusive(self):
        with patch("sys.argv", [
            "sherox.kws", "--mic", "--keywords", "hey", "--keywords-file", "kws.txt"
        ]):
            with pytest.raises(SystemExit):
                kws_module.parse_args()

    def test_requires_keywords_or_keywords_file(self):
        with patch("sys.argv", ["sherox.kws", "--mic"]):
            with pytest.raises(SystemExit):
                kws_module.parse_args()

    def test_default_sample_rate(self):
        with patch("sys.argv", ["sherox.kws", "--mic", "--keywords", "hey"]):
            args = kws_module.parse_args()
        assert args.sample_rate == 16000

    def test_default_threads(self):
        with patch("sys.argv", ["sherox.kws", "--mic", "--keywords", "hey"]):
            args = kws_module.parse_args()
        assert args.threads == 4

    def test_default_chunk_size(self):
        with patch("sys.argv", ["sherox.kws", "--mic", "--keywords", "hey"]):
            args = kws_module.parse_args()
        assert args.chunk_size == 0.1

    def test_default_max_active_paths(self):
        with patch("sys.argv", ["sherox.kws", "--mic", "--keywords", "hey"]):
            args = kws_module.parse_args()
        assert args.max_active_paths == 4

    def test_default_num_trailing_blanks(self):
        with patch("sys.argv", ["sherox.kws", "--mic", "--keywords", "hey"]):
            args = kws_module.parse_args()
        assert args.num_trailing_blanks == 1

    def test_custom_num_trailing_blanks(self):
        with patch("sys.argv", [
            "sherox.kws", "--mic", "--keywords", "hey", "--num-trailing-blanks", "3"
        ]):
            args = kws_module.parse_args()
        assert args.num_trailing_blanks == 3

    def test_default_keywords_score(self):
        with patch("sys.argv", ["sherox.kws", "--mic", "--keywords", "hey"]):
            args = kws_module.parse_args()
        assert args.keywords_score == 1.0

    def test_default_keywords_threshold(self):
        with patch("sys.argv", ["sherox.kws", "--mic", "--keywords", "hey"]):
            args = kws_module.parse_args()
        assert args.keywords_threshold == 0.25

    def test_custom_keywords_score(self):
        with patch("sys.argv", [
            "sherox.kws", "--mic", "--keywords", "hey", "--keywords-score", "2.5"
        ]):
            args = kws_module.parse_args()
        assert args.keywords_score == 2.5

    def test_custom_keywords_threshold(self):
        with patch("sys.argv", [
            "sherox.kws", "--mic", "--keywords", "hey", "--keywords-threshold", "0.6"
        ]):
            args = kws_module.parse_args()
        assert args.keywords_threshold == 0.6

    def test_custom_capture_rate(self):
        with patch("sys.argv", [
            "sherox.kws", "--mic", "--keywords", "hey", "--capture-rate", "48000"
        ]):
            args = kws_module.parse_args()
        assert args.capture_rate == 48000

    def test_custom_model_dir(self):
        with patch("sys.argv", [
            "sherox.kws", "--mic", "--keywords", "hey", "--model-dir", "models/custom"
        ]):
            args = kws_module.parse_args()
        assert args.model_dir == "models/custom"

    def test_default_no_mic_level_is_false(self):
        with patch("sys.argv", ["sherox.kws", "--mic", "--keywords", "hey"]):
            args = kws_module.parse_args()
        assert args.no_mic_level is False

    def test_no_mic_level_flag(self):
        with patch("sys.argv", ["sherox.kws", "--mic", "--keywords", "hey", "--no-mic-level"]):
            args = kws_module.parse_args()
        assert args.no_mic_level is True

    def test_default_verbose_is_false(self):
        with patch("sys.argv", ["sherox.kws", "--mic", "--keywords", "hey"]):
            args = kws_module.parse_args()
        assert args.verbose is False

    def test_verbose_flag(self):
        with patch("sys.argv", ["sherox.kws", "--mic", "--keywords", "hey", "--verbose"]):
            args = kws_module.parse_args()
        assert args.verbose is True


# ---------------------------------------------------------------------------
# _validate_model
# ---------------------------------------------------------------------------

class TestValidateModel:
    def test_returns_existing_dir(self, tmp_path):
        model_dir = tmp_path / "models" / kws_module._MODEL_NAME
        model_dir.mkdir(parents=True)
        result = kws_module._validate_model("", tmp_path)
        assert result == model_dir

    def test_returns_custom_dir_when_given(self, tmp_path):
        custom = tmp_path / "my_kws_model"
        custom.mkdir()
        result = kws_module._validate_model(str(custom), tmp_path)
        assert result == custom

    def test_exits_when_custom_dir_not_found(self, tmp_path):
        with pytest.raises(SherpaError):
            kws_module._validate_model(str(tmp_path / "no_such_dir"), tmp_path)

    def test_downloads_and_extracts_when_missing(self, tmp_path):
        target_dir = tmp_path / "models" / kws_module._MODEL_NAME

        def fake_download(url, dest):
            pass

        import tarfile, io  # noqa: PLC0415
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:bz2") as tar:
            info = tarfile.TarInfo(name=kws_module._MODEL_NAME)
            info.type = tarfile.DIRTYPE
            tar.addfile(info)
        buf.seek(0)

        with patch.object(kws_module, "download_file", side_effect=fake_download), \
             patch("tarfile.open", return_value=tarfile.open(fileobj=buf, mode="r:bz2")):
            target_dir.mkdir(parents=True)
            result = kws_module._validate_model("", tmp_path)
        assert result == target_dir

    def test_first_run_has_no_models_directory(self, tmp_path):
        """The download failed, because models/ was only created after it."""
        archive = _make_archive(
            tmp_path / "model.tar.bz2", f"{kws_module._MODEL_NAME}/tokens.txt")

        def fake_download(url, dest):
            dest.write_bytes(archive.read_bytes())

        with patch.object(kws_module, "download_file", side_effect=fake_download):
            result = kws_module._validate_model("", tmp_path / "new")
        assert (result / "tokens.txt").is_file()


# ---------------------------------------------------------------------------
# _resolve_keywords
# ---------------------------------------------------------------------------

class TestResolveKeywords:
    def test_creates_temp_file_from_keywords_str(self, tmp_path):
        cfg = KwsConfig(keywords_str="hey sherpa, ok google")
        path = kws_module._resolve_keywords(cfg, tmp_path)
        try:
            content = Path(path).read_text().upper()
            assert "HEY SHERPA" in content
            assert "OK GOOGLE" in content
        finally:
            Path(path).unlink(missing_ok=True)

    def test_returns_keywords_file_path(self, tmp_path):
        kw_file = tmp_path / "kws.txt"
        kw_file.write_text("hey sherpa\n")
        cfg = KwsConfig(keywords_file=str(kw_file))
        path = kws_module._resolve_keywords(cfg, tmp_path)
        assert path == str(kw_file)

    def test_exits_when_keywords_file_not_found(self, tmp_path):
        cfg = KwsConfig(keywords_file=str(tmp_path / "no_file.txt"))
        with pytest.raises(SherpaError):
            kws_module._resolve_keywords(cfg, tmp_path)

    def test_exits_when_no_keywords_given(self, tmp_path):
        cfg = KwsConfig()  # both keywords_str and keywords_file empty
        with pytest.raises(SherpaError):
            kws_module._resolve_keywords(cfg, tmp_path)

    def test_keywords_str_takes_priority_over_file(self, tmp_path):
        kw_file = tmp_path / "kws.txt"
        kw_file.write_text("from file\n")
        cfg = KwsConfig(keywords_str="from string", keywords_file=str(kw_file))
        path = kws_module._resolve_keywords(cfg, tmp_path)
        try:
            content = Path(path).read_text().upper()
            assert "FROM STRING" in content
        finally:
            Path(path).unlink(missing_ok=True)

    def _resolved(self, model_dir, **cfg):
        """Content of the resolved file, for a model with a BPE vocabulary."""
        (model_dir / "bpe.model").touch()
        spm = MagicMock()
        spm.SentencePieceProcessor.return_value.encode.side_effect = (
            lambda text, out_type: ["▁" + word for word in text.split()])
        with patch.dict("sys.modules", {"sentencepiece": spm}):
            path = Path(kws_module._resolve_keywords(KwsConfig(**cfg), model_dir))
        content = path.read_text(encoding="utf-8")
        path.unlink()
        return content

    def test_plain_keywords_file_is_encoded(self, tmp_path):
        """sherpa-onnx ended the process when it got the words themselves."""
        kw_file = tmp_path / "kws.txt"
        kw_file.write_text("\ufefflight up\n\n▁HE Y :2.0\nhi there :1.5 #0.3 @HI\n", encoding="utf-8")
        assert self._resolved(tmp_path, keywords_file=str(kw_file)) == (
            "▁LIGHT ▁UP\n▁HE Y :2.0\n▁HI ▁THERE :1.5 #0.3 @HI\n")
        assert kw_file.exists()

    def test_keywords_and_file_are_encoded_alike(self, tmp_path):
        assert self._resolved(tmp_path, keywords_str="light up :1.5, hey") == (
            "▁LIGHT ▁UP :1.5\n▁HEY\n")

    def test_missing_sentencepiece_has_an_install_hint(self, tmp_path):
        (tmp_path / "bpe.model").touch()
        with patch.dict("sys.modules", {"sentencepiece": None}):
            with pytest.raises(SherpaError, match=r"sherox\[kws\]"):
                kws_module._resolve_keywords(KwsConfig(keywords_str="hey"), tmp_path)

    def test_tokenised_file_needs_no_sentencepiece(self, tmp_path):
        (tmp_path / "bpe.model").touch()
        kw_file = tmp_path / "kws.txt"
        kw_file.write_text("▁HE Y ▁S I RI\n", encoding="utf-8")
        with patch.dict("sys.modules", {"sentencepiece": None}):
            assert kws_module._resolve_keywords(
                KwsConfig(keywords_file=str(kw_file)), tmp_path) == str(kw_file)

    @pytest.mark.parametrize("content, message", [(b"\n \n", "empty"), (b"\xff\xfe", "Cannot read")])
    def test_unusable_keywords_file(self, tmp_path, content, message):
        (tmp_path / "kws.txt").write_bytes(content)
        with pytest.raises(SherpaError, match=message):
            kws_module._resolve_keywords(
                KwsConfig(keywords_file=str(tmp_path / "kws.txt")), tmp_path)

    def test_empty_keywords_str_exits(self, tmp_path):
        cfg = KwsConfig(keywords_str="  ,  , ")  # only whitespace/commas
        with pytest.raises(SherpaError):
            kws_module._resolve_keywords(cfg, tmp_path)


# ---------------------------------------------------------------------------
# KwsConfig
# ---------------------------------------------------------------------------

class TestKwsConfig:
    def test_defaults(self):
        cfg = KwsConfig()
        assert cfg.sample_rate == 16000
        assert cfg.chunk_size == 0.1
        assert cfg.num_threads == 4
        assert cfg.max_active_paths == 4
        assert cfg.capture_rate == 16000
        assert cfg.keywords_str == ""
        assert cfg.keywords_file == ""
        assert cfg.model_dir == ""
        assert cfg.wav == ""
        assert cfg.keywords_score == 1.0
        assert cfg.keywords_threshold == 0.25
        assert cfg.num_trailing_blanks == 1
        assert cfg.verbose is False

    def test_custom_values(self):
        cfg = KwsConfig(
            keywords_str="hey sherpa",
            sample_rate=8000,
            num_threads=2,
            keywords_score=2.0,
            keywords_threshold=0.4,
        )
        assert cfg.keywords_str == "hey sherpa"
        assert cfg.sample_rate == 8000
        assert cfg.num_threads == 2
        assert cfg.keywords_score == 2.0
        assert cfg.keywords_threshold == 0.4


# ---------------------------------------------------------------------------
# _build_spotter
# ---------------------------------------------------------------------------

class TestBuildSpotter:
    def test_passes_keyword_score_and_threshold(self, tmp_path):
        for name in ["tokens.txt", "encoder.onnx", "decoder.onnx", "joiner.onnx"]:
            (tmp_path / name).touch()
        sherpa = MagicMock()
        cfg = KwsConfig(keywords_score=2.0, keywords_threshold=0.4)

        with patch.object(kws_module, "_require_sherpa_onnx", return_value=sherpa):
            kws_module._build_spotter(tmp_path, "keywords.txt", cfg)

        sherpa.KeywordSpotter.assert_called_once()
        kwargs = sherpa.KeywordSpotter.call_args.kwargs
        assert kwargs["keywords_score"] == 2.0
        assert kwargs["keywords_threshold"] == 0.4


# ---------------------------------------------------------------------------
# main dispatch
# ---------------------------------------------------------------------------

class TestMain:
    def _mock_spotter(self):
        spotter = MagicMock()
        stream = MagicMock()
        spotter.create_stream.return_value = stream
        spotter.is_ready.return_value = False
        result = MagicMock()
        result.keyword = ""
        spotter.get_result.return_value = result
        return spotter

    def test_main_calls_run_mic(self, tmp_path):
        model_dir = tmp_path / kws_module._MODEL_NAME
        model_dir.mkdir()
        kw_file = tmp_path / "kws.txt"
        kw_file.write_text("hey sherpa\n")

        with patch("sys.argv", [
            "sherox.kws", "--mic", "--keywords-file", str(kw_file),
            "--model-dir", str(model_dir),
        ]), \
        patch.object(kws_module, "_build_spotter", return_value=self._mock_spotter()), \
        patch.object(kws_module, "run_mic") as mock_run:
            kws_module.main()
        mock_run.assert_called_once()

    def test_main_calls_run_wav(self, tmp_path):
        model_dir = tmp_path / kws_module._MODEL_NAME
        model_dir.mkdir()
        wav = tmp_path / "audio.wav"
        wav.touch()
        kw_file = tmp_path / "kws.txt"
        kw_file.write_text("hey sherpa\n")

        with patch("sys.argv", [
            "sherox.kws", "--wav", str(wav),
            "--keywords-file", str(kw_file),
            "--model-dir", str(model_dir),
        ]), \
        patch.object(kws_module, "_build_spotter", return_value=self._mock_spotter()), \
        patch.object(kws_module, "run_wav") as mock_run:
            kws_module.main()
        mock_run.assert_called_once()

    @pytest.mark.parametrize("chunk", ["0", "-1", "0.00001"])
    def test_chunk_size_without_a_sample_exits(self, tmp_path, capsys, chunk):
        """The loop over the file never ended."""
        with patch("sys.argv", [
            "sherox.kws", "--wav", "a.wav", "--keywords", "hey", "--chunk-size", chunk,
            "--model-dir", str(tmp_path),
        ]), \
        patch.object(kws_module, "_build_spotter", return_value=self._mock_spotter()), \
        patch.object(kws_module, "run_wav"), pytest.raises(SystemExit):
            kws_module.main()
        assert "--chunk-size" in capsys.readouterr().err

    def test_main_cleans_up_temp_keywords_file(self, tmp_path):
        """Temp file created from --keywords string must be deleted after main()."""
        model_dir = tmp_path / kws_module._MODEL_NAME
        model_dir.mkdir()

        created_paths: list[str] = []

        original_resolve = kws_module._resolve_keywords

        def recording_resolve(cfg, model_dir):
            path = original_resolve(cfg, model_dir)
            created_paths.append(path)
            return path

        with patch("sys.argv", [
            "sherox.kws", "--mic", "--keywords", "hey sherpa",
            "--model-dir", str(model_dir),
        ]), \
        patch.object(kws_module, "_resolve_keywords", side_effect=recording_resolve), \
        patch.object(kws_module, "_build_spotter", return_value=self._mock_spotter()), \
        patch.object(kws_module, "run_mic"):
            kws_module.main()

        for p in created_paths:
            assert not Path(p).exists(), f"Temp file was not cleaned up: {p}"


    def test_main_keeps_the_users_keywords_file(self, tmp_path, monkeypatch):
        """However its path is written: only a temporary file may be deleted."""
        monkeypatch.chdir(tmp_path)
        Path("model").mkdir()
        Path("kws.txt").write_text("hey sherpa\n")
        with patch("sys.argv", ["sherox.kws", "--mic", "--keywords-file", ".//kws.txt",
                                "--model-dir", "model"]), \
                patch.object(kws_module, "_build_spotter"), \
                patch.object(kws_module, "run_mic"):
            kws_module.main()
        assert Path("kws.txt").exists()


def test_run_mic_uses_the_shared_resampler(capsys):
    """Taking every third sample turned sounds above 8 kHz into noise."""
    hiss = np.sin(np.arange(4800) * 2 * np.pi * 12000 / 48000).astype(np.float32)

    def mic(capture_rate, chunk_size):
        yield from [hiss] * 10
        raise KeyboardInterrupt

    spotter = MagicMock()
    spotter.is_ready.return_value = False
    spotter.keyword_spotter.get_result.return_value = MagicMock(keyword="LIGHT UP")
    with patch.object(kws_module, "mic_stream", mic):
        kws_module.run_mic(spotter, KwsConfig(capture_rate=48000))
    fed = [c.args for c in spotter.create_stream.return_value.accept_waveform.call_args_list]
    assert {rate for rate, _ in fed} == {16000}
    samples = np.concatenate([chunk for _, chunk in fed])
    assert len(samples) > 15000
    assert np.abs(samples[1000:]).max() < 0.01
    assert "keyword: LIGHT UP" in capsys.readouterr().out


def test_run_wav_feeds_silence_after_the_last_word(tmp_path, capsys):
    """A keyword at the very end of a file was not reported."""
    sf.write(tmp_path / "a.wav", np.full(24000, 0.5, np.float32), 16000)
    spotter = MagicMock()
    stream = spotter.create_stream.return_value
    spotter.is_ready.return_value = False
    spotter.keyword_spotter.get_result.side_effect = lambda s: MagicMock(
        keyword="LIGHT UP" if stream.input_finished.called else "")
    kws_module.run_wav(spotter, KwsConfig(wav=str(tmp_path / "a.wav")))
    samples = np.concatenate([c.args[1] for c in stream.accept_waveform.call_args_list])
    assert len(samples) >= 24000 + 0.5 * 16000 and not samples[24000:].any()
    stream.input_finished.assert_called_once()
    assert "[00:00:01] keyword: LIGHT UP" in capsys.readouterr().out      # not after the end


def test_run_wav_resamples_the_first_channel(tmp_path, capsys):
    voice = np.sin(np.arange(44100) * 0.05)
    sf.write(tmp_path / "a.wav", np.column_stack([voice, np.zeros_like(voice)]), 44100)
    spotter = MagicMock()
    spotter.is_ready.return_value = False
    spotter.keyword_spotter.get_result.return_value = MagicMock(keyword="")
    kws_module.run_wav(spotter, KwsConfig(wav=str(tmp_path / "a.wav")))
    fed = [c.args for c in spotter.create_stream.return_value.accept_waveform.call_args_list]
    assert {rate for rate, _ in fed} == {16000}
    samples = np.concatenate([chunk for _, chunk in fed])
    assert np.abs(samples[16000:]).max() < 0.01                   # one second, then silence
    assert np.abs(samples).max() > 0.9
    assert "2 channels" in capsys.readouterr().out


def test_run_wav_reports_an_unreadable_file(tmp_path, capsys):
    (tmp_path / "a.wav").write_text("not audio")
    with pytest.raises(AudioError):
        kws_module.run_wav(MagicMock(), KwsConfig(wav=str(tmp_path / "a.wav")))
    assert "Cannot read audio file" in capsys.readouterr().err
