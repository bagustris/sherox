import argparse
import io
import tempfile
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf

import sherox.asr as main_module
from sherox import AudioError, ConfigError, SherpaError

from .test_utils import _make_archive


# ---------------------------------------------------------------------------
# parse_args
# ---------------------------------------------------------------------------

class TestParseArgs:
    def test_mic_mode(self):
        with patch("sys.argv", ["sherox.asr", "--mic"]):
            args = main_module.parse_args()
        assert args.mic is True
        assert args.wav is None

    def test_wav_mode(self):
        with patch("sys.argv", ["sherox.asr", "--wav", "audio.wav"]):
            args = main_module.parse_args()
        assert args.wav == ["audio.wav"]
        assert args.mic is False

    def test_wav_multiple_files(self):
        with patch("sys.argv", ["sherox.asr", "--wav", "a.wav", "b.wav"]):
            args = main_module.parse_args()
        assert args.wav == ["a.wav", "b.wav"]

    def test_mic_and_wav_are_mutually_exclusive(self):
        with patch("sys.argv", ["sherox.asr", "--mic", "--wav", "audio.wav"]):
            with pytest.raises(SystemExit):
                main_module.parse_args()

    def test_pipe_mode(self):
        with patch("sys.argv", ["sherox.asr", "--pipe"]):
            args = main_module.parse_args()
        assert args.pipe is True
        assert args.mic is False
        assert args.wav is None

    def test_pipe_and_mic_are_mutually_exclusive(self):
        with patch("sys.argv", ["sherox.asr", "--pipe", "--mic"]):
            with pytest.raises(SystemExit):
                main_module.parse_args()

    def test_pipe_and_wav_are_mutually_exclusive(self):
        with patch("sys.argv", ["sherox.asr", "--pipe", "--wav", "audio.wav"]):
            with pytest.raises(SystemExit):
                main_module.parse_args()

    def test_requires_mic_or_wav(self):
        with patch("sys.argv", ["sherox.asr"]):
            with pytest.raises(SystemExit):
                main_module.parse_args()

    def test_default_sample_rate(self):
        with patch("sys.argv", ["sherox.asr", "--mic"]):
            args = main_module.parse_args()
        assert args.sample_rate == 16000

    def test_default_chunk_size(self):
        with patch("sys.argv", ["sherox.asr", "--mic"]):
            args = main_module.parse_args()
        assert args.chunk_size == 0.16

    def test_default_threads(self):
        with patch("sys.argv", ["sherox.asr", "--mic"]):
            args = main_module.parse_args()
        assert args.threads == 4

    def test_default_model_type_is_empty(self):
        with patch("sys.argv", ["sherox.asr", "--mic"]):
            args = main_module.parse_args()
        assert args.model_type == ""

    def test_default_offline_is_false(self):
        with patch("sys.argv", ["sherox.asr", "--mic"]):
            args = main_module.parse_args()
        assert args.offline is False

    def test_default_language(self):
        with patch("sys.argv", ["sherox.asr", "--mic"]):
            args = main_module.parse_args()
        assert args.language == "en"

    def test_default_no_mic_level_is_false(self):
        with patch("sys.argv", ["sherox.asr", "--mic"]):
            args = main_module.parse_args()
        assert args.no_mic_level is False

    def test_custom_model_type(self):
        with patch("sys.argv", ["sherox.asr", "--mic", "--model-type", "whisper"]):
            args = main_module.parse_args()
        assert args.model_type == "whisper"

    def test_offline_flag(self):
        with patch("sys.argv", ["sherox.asr", "--mic", "--offline"]):
            args = main_module.parse_args()
        assert args.offline is True

    def test_custom_language(self):
        with patch("sys.argv", ["sherox.asr", "--mic", "--language", "zh"]):
            args = main_module.parse_args()
        assert args.language == "zh"

    def test_lang_alias(self):
        with patch("sys.argv", ["sherox.asr", "--mic", "--lang", "jp"]):
            args = main_module.parse_args()
        assert args.language == "jp"

    def test_custom_threads(self):
        with patch("sys.argv", ["sherox.asr", "--mic", "--threads", "8"]):
            args = main_module.parse_args()
        assert args.threads == 8

    def test_custom_sample_rate(self):
        with patch("sys.argv", ["sherox.asr", "--mic", "--sample-rate", "48000"]):
            args = main_module.parse_args()
        assert args.sample_rate == 48000

    def test_no_mic_level_flag(self):
        with patch("sys.argv", ["sherox.asr", "--mic", "--no-mic-level"]):
            args = main_module.parse_args()
        assert args.no_mic_level is True

    def test_final_only_flag(self):
        with patch("sys.argv", ["sherox.asr", "--mic", "--final-only"]):
            args = main_module.parse_args()
        assert args.final_only is True

    def test_final_only_default_false(self):
        with patch("sys.argv", ["sherox.asr", "--mic"]):
            args = main_module.parse_args()
        assert args.final_only is False

    def test_custom_model_dir(self):
        with patch("sys.argv", ["sherox.asr", "--mic", "--model-dir", "models/custom"]):
            args = main_module.parse_args()
        assert args.model_dir == "models/custom"

    def test_default_model_dir_is_none(self):
        with patch("sys.argv", ["sherox.asr", "--mic"]):
            args = main_module.parse_args()
        assert args.model_dir is None

    def test_default_vad_model_is_silero(self):
        with patch("sys.argv", ["sherox.asr", "--mic"]):
            args = main_module.parse_args()
        assert args.vad_type == "silero"

    def test_vad_model_ten_vad(self):
        with patch("sys.argv", ["sherox.asr", "--mic", "--vad-model", "ten-vad"]):
            args = main_module.parse_args()
        assert args.vad_type == "ten-vad"

    def test_vad_model_invalid_choice_exits(self):
        with patch("sys.argv", ["sherox.asr", "--mic", "--vad-model", "invalid"]):
            with pytest.raises(SystemExit):
                main_module.parse_args()

    def test_default_ten_vad_model_is_int8(self):
        with patch("sys.argv", ["sherox.asr", "--mic"]):
            args = main_module.parse_args()
        assert args.ten_vad_model == "ten-vad.int8.onnx"

    def test_ten_vad_model_full_onnx(self):
        with patch("sys.argv", ["sherox.asr", "--mic", "--ten-vad-model", "ten-vad.onnx"]):
            args = main_module.parse_args()
        assert args.ten_vad_model == "ten-vad.onnx"

    def test_default_device_is_cpu(self):
        with patch("sys.argv", ["sherox.asr", "--mic"]):
            args = main_module.parse_args()
        assert args.device == "cpu"

    def test_device_cuda(self):
        with patch("sys.argv", ["sherox.asr", "--mic", "--device", "cuda"]):
            args = main_module.parse_args()
        assert args.device == "cuda"

    def test_default_denoise_is_false(self):
        with patch("sys.argv", ["sherox.asr", "--mic"]):
            args = main_module.parse_args()
        assert args.denoise is False

    def test_denoise_flag(self):
        with patch("sys.argv", ["sherox.asr", "--wav", "audio.wav", "--denoise"]):
            args = main_module.parse_args()
        assert args.denoise is True

    def test_default_word_timestamps_is_false(self):
        with patch("sys.argv", ["sherox.asr", "--mic"]):
            args = main_module.parse_args()
        assert args.word_timestamps is False

    def test_word_timestamps_flag(self):
        with patch("sys.argv", ["sherox.asr", "--mic", "--word-timestamps"]):
            args = main_module.parse_args()
        assert args.word_timestamps is True

    def test_default_punctuation_is_false(self):
        with patch("sys.argv", ["sherox.asr", "--mic"]):
            args = main_module.parse_args()
        assert args.punctuation is False

    def test_punctuation_flag(self):
        with patch("sys.argv", ["sherox.asr", "--mic", "--punctuation"]):
            args = main_module.parse_args()
        assert args.punctuation is True

    def test_default_output_is_empty(self):
        with patch("sys.argv", ["sherox.asr", "--mic"]):
            args = main_module.parse_args()
        assert args.output == ""

    def test_output_format_choices(self):
        for fmt in ("srt", "vtt", "txt"):
            with patch("sys.argv", ["sherox.asr", "--mic", "--output-format", fmt]):
                args = main_module.parse_args()
            assert args.output_format == fmt

    def test_output_format_invalid_exits(self):
        with patch("sys.argv", ["sherox.asr", "--mic", "--output-format", "pdf"]):
            with pytest.raises(SystemExit):
                main_module.parse_args()

    def test_default_translate_is_false(self):
        with patch("sys.argv", ["sherox.asr", "--mic"]):
            args = main_module.parse_args()
        assert args.translate is False

    def test_translate_flag(self):
        with patch("sys.argv", ["sherox.asr", "--mic", "--translate"]):
            args = main_module.parse_args()
        assert args.translate is True

    def test_default_no_color_is_false(self):
        with patch("sys.argv", ["sherox.asr", "--mic"]):
            args = main_module.parse_args()
        assert args.no_color is False

    def test_no_color_flag(self):
        with patch("sys.argv", ["sherox.asr", "--mic", "--no-color"]):
            args = main_module.parse_args()
        assert args.no_color is True

    def test_default_json_output_is_false(self):
        with patch("sys.argv", ["sherox.asr", "--mic"]):
            args = main_module.parse_args()
        assert args.json_output is False

    def test_json_flag(self):
        with patch("sys.argv", ["sherox.asr", "--mic", "--json"]):
            args = main_module.parse_args()
        assert args.json_output is True

# ---------------------------------------------------------------------------
# _validate_vad
# ---------------------------------------------------------------------------

class TestValidateVad:
    def test_returns_empty_when_not_offline_silero(self):
        result = main_module._validate_vad("silero", "ten-vad.int8.onnx", False, Path("/proj"))
        assert result == ""

    def test_returns_empty_when_not_offline_ten_vad(self):
        result = main_module._validate_vad("ten-vad", "ten-vad.int8.onnx", False, Path("/proj"))
        assert result == ""

    def test_downloads_silero_when_offline_and_no_file(self, tmp_path):
        with patch.object(main_module, "_download_file") as mock_dl:
            result = main_module._validate_vad("silero", "ten-vad.int8.onnx", True, tmp_path)

        expected_path = str(tmp_path / "models" / "silero_vad.onnx")
        assert result == expected_path
        mock_dl.assert_called_once()

    def test_does_not_download_silero_when_already_exists(self, tmp_path):
        vad_path = tmp_path / "models" / "silero_vad.onnx"
        vad_path.parent.mkdir()
        vad_path.touch()

        with patch.object(main_module, "_download_file") as mock_dl:
            result = main_module._validate_vad("silero", "ten-vad.int8.onnx", True, tmp_path)

        mock_dl.assert_not_called()
        assert result == str(vad_path)

    def test_downloads_ten_vad_int8_when_offline_and_no_file(self, tmp_path):
        with patch.object(main_module, "_download_file") as mock_dl:
            result = main_module._validate_vad("ten-vad", "ten-vad.int8.onnx", True, tmp_path)

        expected_path = str(tmp_path / "models" / "ten-vad.int8.onnx")
        assert result == expected_path
        mock_dl.assert_called_once()

    def test_downloads_ten_vad_onnx_variant_when_specified(self, tmp_path):
        with patch.object(main_module, "_download_file") as mock_dl:
            result = main_module._validate_vad("ten-vad", "ten-vad.onnx", True, tmp_path)

        expected_path = str(tmp_path / "models" / "ten-vad.onnx")
        assert result == expected_path
        mock_dl.assert_called_once()
        url_used = mock_dl.call_args[0][0]
        assert "ten-vad.onnx" in url_used
        assert "int8" not in url_used

    def test_does_not_download_ten_vad_when_already_exists(self, tmp_path):
        vad_path = tmp_path / "models" / "ten-vad.int8.onnx"
        vad_path.parent.mkdir()
        vad_path.touch()

        with patch.object(main_module, "_download_file") as mock_dl:
            main_module._validate_vad("ten-vad", "ten-vad.int8.onnx", True, tmp_path)

        mock_dl.assert_not_called()

    def test_ten_vad_url_differs_between_variants(self):
        int8_url = main_module._TEN_VAD_MODEL_URLS["ten-vad.int8.onnx"]
        full_url = main_module._TEN_VAD_MODEL_URLS["ten-vad.onnx"]
        assert int8_url != full_url
        assert "int8" in int8_url
        assert "int8" not in full_url

    def test_unknown_vad_type_exits(self, tmp_path):
        with pytest.raises(ConfigError):
            main_module._validate_vad("unknown-vad", "ten-vad.int8.onnx", True, tmp_path)

    def test_unknown_ten_vad_model_exits(self, tmp_path):
        with pytest.raises(ConfigError):
            main_module._validate_vad("ten-vad", "unknown-model.onnx", True, tmp_path)


# ---------------------------------------------------------------------------
# _validate_wav
# ---------------------------------------------------------------------------

def _write_wav(path, seconds=0.5, rate=16000, channels=1):
    sf.write(path, np.zeros((int(rate * seconds), channels)), rate)
    return str(path)


class TestValidateWav:
    def test_missing_file(self, tmp_path, capsys):
        with pytest.raises(AudioError):
            main_module._validate_wav(str(tmp_path / "missing.wav"), 16000)
        assert "Audio file not found" in capsys.readouterr().err

    def test_unreadable_file(self, tmp_path, capsys):
        wav = tmp_path / "audio.wav"
        wav.write_text("not audio")
        with pytest.raises(AudioError):
            main_module._validate_wav(str(wav), 16000)
        assert "Cannot read audio file" in capsys.readouterr().err

    def test_other_rate_and_channels_are_only_noted(self, tmp_path, capsys):
        wav = _write_wav(tmp_path / "audio.wav", rate=44100, channels=2)
        main_module._validate_wav(wav, 16000)
        out = capsys.readouterr().out
        assert "2 channels" in out
        assert "resampling" in out

    def test_silent_for_mono_16khz_audio(self, tmp_path, capsys):
        main_module._validate_wav(_write_wav(tmp_path / "audio.wav"), 16000)
        assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------
# _validate_model
# ---------------------------------------------------------------------------

class TestValidateModel:
    def test_does_nothing_when_dir_exists(self, tmp_path):
        with patch.object(main_module, "_download_model") as mock_dl:
            main_module._validate_model(str(tmp_path), "")
        mock_dl.assert_not_called()

    def test_downloads_when_dir_missing(self, tmp_path):
        missing = tmp_path / "no_such_dir"

        def _fake_download(model_dir, model_type):
            Path(model_dir).mkdir(parents=True)

        with patch.object(main_module, "_download_model", side_effect=_fake_download) as mock_dl:
            main_module._validate_model(str(missing), "zipformer2")
        mock_dl.assert_called_once_with(str(missing), "zipformer2")


# ---------------------------------------------------------------------------
# ensure_model — public alias of _validate_model, for external embedders
# (e.g. ai-pronunciation-trainer's sherox_wrapper.py) that shouldn't have to
# reach into a private function to get sherox's model auto-download/caching.
# ---------------------------------------------------------------------------

class TestEnsureModelPublicApi:
    def test_delegates_to_validate_model(self, tmp_path):
        with patch.object(main_module, "_validate_model") as mock_validate:
            main_module.ensure_model(str(tmp_path), "nemo_transducer")
        mock_validate.assert_called_once_with(str(tmp_path), "nemo_transducer")

    def test_actually_resolves_a_model(self, tmp_path):
        """Not mocked — proves ensure_model really does trigger the same
        download/cache path _validate_model does, not just a same-named stub."""
        missing = tmp_path / "no_such_dir"

        def _fake_download(model_dir, model_type):
            Path(model_dir).mkdir(parents=True)

        with patch.object(main_module, "_download_model", side_effect=_fake_download) as mock_dl:
            main_module.ensure_model(str(missing), "zipformer2")
        mock_dl.assert_called_once_with(str(missing), "zipformer2")
        assert missing.is_dir()


# ---------------------------------------------------------------------------
# _validate_runtime_args
# ---------------------------------------------------------------------------

class TestValidateRuntimeArgs:
    def _base_args(self, **overrides):
        defaults = dict(
            sample_rate=16000,
            capture_rate=16000,
            chunk_size=0.16,
            threads=4,
            vad_min_silence_duration=0.5,
            vad_threshold=0.1,
            vad_min_speech_duration=0.25,
            vad_max_speech_duration=20.0,
            speaker_tag=False,
            diarization=False,
            num_speakers=-1,
            denoise=False,
            wav=None,
            pipe=False,
            output="",
            output_dir="",
            translate=False,
            offline=False,
            model_type="",
        )
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    def test_speaker_tag_requires_diarization(self):
        args = self._base_args(speaker_tag=True, diarization=False)
        with pytest.raises(ConfigError):
            main_module._validate_runtime_args(args)

    def test_num_speakers_zero_is_rejected(self):
        args = self._base_args(diarization=True, num_speakers=0)
        with pytest.raises(ConfigError):
            main_module._validate_runtime_args(args)

    def test_denoise_requires_wav(self):
        args = self._base_args(denoise=True, wav=None)
        with pytest.raises(ConfigError):
            main_module._validate_runtime_args(args)

    def test_denoise_blocked_with_pipe(self):
        args = self._base_args(denoise=True, pipe=True)
        with pytest.raises(ConfigError):
            main_module._validate_runtime_args(args)

    def test_output_with_multiple_wav_exits(self):
        args = self._base_args(wav=["a.wav", "b.wav"], output="/out.srt")
        with pytest.raises(ConfigError):
            main_module._validate_runtime_args(args)

    def test_output_with_single_wav_ok(self):
        args = self._base_args(wav=["a.wav"], output="/out.srt")
        main_module._validate_runtime_args(args)  # must not raise

    def test_output_dir_without_wav_is_ok_for_mic_mode(self):
        args = self._base_args(wav=None, pipe=False, output_dir="/some/dir")
        main_module._validate_runtime_args(args)  # must not raise — mic mode supports --output-dir

    def test_output_dir_with_pipe_exits(self):
        args = self._base_args(pipe=True, output_dir="/some/dir")
        with pytest.raises(ConfigError):
            main_module._validate_runtime_args(args)

    def test_translate_requires_offline(self):
        args = self._base_args(translate=True, offline=False, model_type="whisper")
        with pytest.raises(ConfigError):
            main_module._validate_runtime_args(args)

    def test_translate_requires_whisper_model_type(self):
        args = self._base_args(translate=True, offline=True, model_type="")
        with pytest.raises(ConfigError):
            main_module._validate_runtime_args(args)

    def test_translate_with_sense_voice_exits(self):
        args = self._base_args(translate=True, offline=True, model_type="sense_voice")
        with pytest.raises(ConfigError):
            main_module._validate_runtime_args(args)

    def test_translate_with_offline_whisper_ok(self):
        args = self._base_args(translate=True, offline=True, model_type="whisper")
        main_module._validate_runtime_args(args)  # must not raise

    def test_translate_false_does_not_validate(self):
        # When translate=False the model_type check must not be enforced.
        args = self._base_args(translate=False, offline=False, model_type="")
        main_module._validate_runtime_args(args)  # must not raise


# ---------------------------------------------------------------------------
# _download_model  (URL-selection logic)
# ---------------------------------------------------------------------------

def _run_download_model(tmp_path, model_dir_name: str, model_type: str):
    """Helper: run _download_model with mocked I/O, return the URL passed to _download_file."""
    model_dir = tmp_path / model_dir_name
    extracted_name = _extracted_name_for(model_dir_name, model_type)

    captured_url = {}

    def fake_download(url, dest):
        captured_url["url"] = url

    def fake_extractall(path, **kwargs):
        # The archive "extracts" into the staging dir the code passes in.
        (Path(path) / extracted_name).mkdir(parents=True)

    with patch.object(main_module, "_download_file", side_effect=fake_download), \
         patch("tarfile.open") as mock_tar:
        tar = MagicMock()
        tar.extractall.side_effect = fake_extractall
        mock_tar.return_value.__enter__ = MagicMock(return_value=tar)
        mock_tar.return_value.__exit__ = MagicMock(return_value=False)
        main_module._download_model(str(model_dir), model_type)

    return captured_url["url"]


def _extracted_name_for(model_dir_name: str, model_type: str) -> str:
    if model_type == "ja" or model_dir_name == main_module._REAZON_JA_TARGET:
        return main_module._REAZON_JA_EXTRACTED
    if model_type in ("ja-en", "ja-en-mls-5k") or model_dir_name in (
        main_module._REAZON_JA_EN_TARGET,
        main_module._REAZON_JA_EN_MLS_TARGET,
    ):
        return main_module._REAZON_JA_EN_EXTRACTED
    if model_type == "parakeet-ctc-ja" or model_dir_name == main_module._PARAKEET_CTC_JA_INT8_TARGET:
        return main_module._PARAKEET_CTC_JA_INT8_EXTRACTED
    if model_type == "haas-ja" or model_dir_name == main_module._HAAS_JA_TARGET:
        return main_module._HAAS_JA_EXTRACTED
    if model_type == "cohere_transcribe" or model_dir_name == main_module._COHERE_TRANSCRIBE_TARGET:
        return main_module._COHERE_TRANSCRIBE_EXTRACTED
    if model_dir_name == main_module._WHISPER_LARGE_V3_TARGET:
        return main_module._WHISPER_LARGE_V3_EXTRACTED
    if model_dir_name == main_module._WHISPER_TURBO_TARGET:
        return main_module._WHISPER_TURBO_EXTRACTED
    if model_dir_name == main_module._WHISPER_DISTIL_LARGE_V35_TARGET:
        return main_module._WHISPER_DISTIL_LARGE_V35_EXTRACTED
    if model_type == "multilingual_streaming" or model_dir_name == main_module._MULTILINGUAL_STREAMING_TARGET:
        return main_module._MULTILINGUAL_STREAMING_EXTRACTED
    if model_dir_name == main_module._NEMO_CTC_EN_SMALL_TARGET:
        return main_module._NEMO_CTC_EN_SMALL_EXTRACTED
    if model_type == "nemo_ctc" or model_dir_name == main_module._NEMO_CTC_EN_MEDIUM_TARGET:
        return main_module._NEMO_CTC_EN_MEDIUM_EXTRACTED
    if model_type == "nemo_transducer" or model_dir_name in (
        main_module._PARAKEET_FP16_TARGET,
        main_module._PARAKEET_INT8_TARGET,
    ):
        if "int8" in model_dir_name:
            return main_module._PARAKEET_INT8_EXTRACTED
        return main_module._PARAKEET_FP16_EXTRACTED
    return main_module._MODEL_EXTRACTED


class TestDownloadModel:
    def test_uses_parakeet_fp16_url_for_nemo_transducer(self, tmp_path):
        url = _run_download_model(tmp_path, main_module._PARAKEET_FP16_TARGET, "nemo_transducer")
        assert "parakeet" in url
        assert "int8" not in url

    def test_uses_parakeet_int8_url_for_int8_dir(self, tmp_path):
        url = _run_download_model(tmp_path, main_module._PARAKEET_INT8_TARGET, "nemo_transducer")
        assert "int8" in url

    def test_uses_zipformer_url_for_default_model_type(self, tmp_path):
        url = _run_download_model(tmp_path, main_module._MODEL_TARGET, "")
        assert "zipformer" in url

    def test_archive_deleted_after_extraction(self, tmp_path):
        model_dir = tmp_path / main_module._MODEL_TARGET
        archive = tmp_path / main_module._MODEL_ARCHIVE
        tar = MagicMock()
        tar.extractall.side_effect = lambda path, **kw: (
            Path(path) / main_module._MODEL_EXTRACTED).mkdir()

        with patch.object(main_module, "_download_file"), \
             patch("tarfile.open") as mock_tar:
            mock_tar.return_value.__enter__ = MagicMock(return_value=tar)
            mock_tar.return_value.__exit__ = MagicMock(return_value=False)
            main_module._download_model(str(model_dir), "")

        # archive was never created (download mocked), so missing_ok=True handled it
        assert not archive.exists()

    def test_exits_when_extracted_dir_not_found(self, tmp_path, capsys):
        model_dir = tmp_path / main_module._MODEL_TARGET

        with patch.object(main_module, "_download_file"), \
             patch("tarfile.open") as mock_tar, \
             pytest.raises(SherpaError):
            mock_tar.return_value.__enter__ = MagicMock(return_value=MagicMock())
            mock_tar.return_value.__exit__ = MagicMock(return_value=False)
            main_module._download_model(str(model_dir), "")

    def test_uses_reazon_ja_url_for_ja_model_type(self, tmp_path):
        url = _run_download_model(tmp_path, main_module._REAZON_JA_TARGET, "ja")
        assert "reazonspeech" in url
        assert "ja-en" not in url

    def test_uses_reazon_ja_url_for_ja_dir_name(self, tmp_path):
        url = _run_download_model(tmp_path, main_module._REAZON_JA_TARGET, "")
        assert "reazonspeech" in url
        assert "ja-en" not in url

    def test_uses_reazon_ja_en_url_for_ja_en_model_type(self, tmp_path):
        url = _run_download_model(tmp_path, main_module._REAZON_JA_EN_TARGET, "ja-en")
        assert "reazonspeech" in url
        assert "ja-en" in url

    def test_uses_reazon_ja_en_url_for_ja_en_mls_5k_model_type(self, tmp_path):
        url = _run_download_model(tmp_path, main_module._REAZON_JA_EN_MLS_TARGET, "ja-en-mls-5k")
        assert "reazonspeech" in url
        assert "ja-en" in url

    def test_uses_cohere_transcribe_url_for_cohere_transcribe_model_type(self, tmp_path):
        url = _run_download_model(tmp_path, main_module._COHERE_TRANSCRIBE_TARGET, "cohere_transcribe")
        assert "cohere" in url

    def test_uses_cohere_transcribe_url_for_cohere_transcribe_dir_name(self, tmp_path):
        url = _run_download_model(tmp_path, main_module._COHERE_TRANSCRIBE_TARGET, "")
        assert "cohere" in url

    def test_uses_whisper_large_v3_url_for_whisper_large_v3_dir_name(self, tmp_path):
        url = _run_download_model(tmp_path, main_module._WHISPER_LARGE_V3_TARGET, "")
        assert "whisper-large-v3" in url

    def test_uses_whisper_turbo_url_for_whisper_turbo_dir_name(self, tmp_path):
        url = _run_download_model(tmp_path, main_module._WHISPER_TURBO_TARGET, "whisper")
        assert "whisper-turbo" in url

    def test_uses_whisper_distil_url_for_whisper_distil_dir_name(self, tmp_path):
        url = _run_download_model(tmp_path, main_module._WHISPER_DISTIL_LARGE_V35_TARGET, "whisper")
        assert "whisper-distil-large-v3.5" in url

    def test_uses_multilingual_streaming_url_for_multilingual_streaming_model_type(self, tmp_path):
        url = _run_download_model(tmp_path, main_module._MULTILINGUAL_STREAMING_TARGET, "multilingual_streaming")
        assert "multilingual" in url or "ar_en_id" in url

    def test_uses_multilingual_streaming_url_for_multilingual_streaming_dir_name(self, tmp_path):
        url = _run_download_model(tmp_path, main_module._MULTILINGUAL_STREAMING_TARGET, "")
        assert "ar_en_id" in url

    def test_reazon_ja_and_ja_en_use_different_urls(self, tmp_path):
        ja_url = _run_download_model(tmp_path, main_module._REAZON_JA_TARGET, "ja")
        ja_en_url = _run_download_model(tmp_path, main_module._REAZON_JA_EN_TARGET, "ja-en")
        assert ja_url != ja_en_url

    def test_uses_parakeet_ctc_ja_url_for_parakeet_ctc_ja_model_type(self, tmp_path):
        url = _run_download_model(tmp_path, main_module._PARAKEET_CTC_JA_INT8_TARGET, "parakeet-ctc-ja")
        assert "parakeet" in url
        assert "ja" in url
        assert "int8" in url

    def test_uses_parakeet_ctc_ja_url_for_parakeet_ctc_ja_dir_name(self, tmp_path):
        url = _run_download_model(tmp_path, main_module._PARAKEET_CTC_JA_INT8_TARGET, "")
        assert "parakeet" in url
        assert "ja" in url

    def test_uses_haas_ja_url_for_haas_ja_model_type(self, tmp_path):
        url = _run_download_model(tmp_path, main_module._HAAS_JA_TARGET, "haas-ja")
        assert url == main_module._HAAS_JA_URL
        assert "haas-ja" in url and "int8" in url

    def test_haas_ja_custom_dir_uses_haas_ja_url(self, tmp_path):
        url = _run_download_model(tmp_path, "my-ja", "haas-ja")
        assert url == main_module._HAAS_JA_URL

    def test_unrelated_haas_dir_name_is_not_offline_only(self):
        name = "haas-streaming-zipformer".lower()
        assert not any(p in name for p in main_module._OFFLINE_ONLY_NAME_PATTERNS)
        assert any(p in "sherpa-onnx-nemo-haas-ja-v1.0-int8" for p in main_module._OFFLINE_ONLY_NAME_PATTERNS)

    def test_skips_download_when_model_dir_already_exists(self, tmp_path):
        model_dir = tmp_path / main_module._HAAS_JA_TARGET
        model_dir.mkdir()
        with patch.object(main_module, "_download_file") as dl:
            main_module._download_model(str(model_dir), "haas-ja")
        dl.assert_not_called()

    def test_interrupted_extraction_leaves_no_model_dir(self, tmp_path):
        import io
        import tarfile as _tarfile

        target = main_module._HAAS_JA_TARGET
        extracted = main_module._HAAS_JA_EXTRACTED

        def fake_download(url, dest):
            with _tarfile.open(dest, "w:bz2") as tf:
                info = _tarfile.TarInfo(f"{extracted}/tokens.txt")
                info.size = 1
                tf.addfile(info, io.BytesIO(b"x"))

        real_extractall = _tarfile.TarFile.extractall

        def partial_then_fail(self, path=".", *args, **kwargs):
            real_extractall(self, path, *args, **kwargs)  # files land in staging
            raise OSError("disk full")

        from sherox import SherpaError
        with patch.object(main_module, "_download_file", side_effect=fake_download), \
             patch.object(_tarfile.TarFile, "extractall", partial_then_fail):
            with pytest.raises(SherpaError):
                main_module._download_model(str(tmp_path / target), "haas-ja")

        assert not (tmp_path / target).exists()
        assert not (tmp_path / f".{main_module._HAAS_JA_ARCHIVE}.extract").exists()

    def test_extraction_is_staged_not_written_to_model_dir(self, tmp_path):
        # The final dir must not exist while extraction is running, even when the
        # extracted name equals the target name (e.g. Haas-ja, Whisper).
        import io
        import tarfile as _tarfile

        target = main_module._HAAS_JA_TARGET
        extracted = main_module._HAAS_JA_EXTRACTED
        seen = {}

        def fake_download(url, dest):
            with _tarfile.open(dest, "w:bz2") as tf:
                info = _tarfile.TarInfo(f"{extracted}/tokens.txt")
                info.size = 1
                tf.addfile(info, io.BytesIO(b"x"))

        real_extractall = _tarfile.TarFile.extractall

        def spy(self, path=".", *args, **kwargs):
            real_extractall(self, path, *args, **kwargs)
            seen["model_dir_exists"] = (tmp_path / target).exists()
            seen["path"] = Path(path)

        with patch.object(main_module, "_download_file", side_effect=fake_download), \
             patch.object(_tarfile.TarFile, "extractall", spy):
            main_module._download_model(str(tmp_path / target), "haas-ja")

        assert seen["model_dir_exists"] is False
        assert seen["path"] != tmp_path
        assert (tmp_path / target / "tokens.txt").is_file()

    def test_concurrent_downloads_fetch_and_extract_once(self, tmp_path):
        import io
        import tarfile as _tarfile
        import threading
        import time

        target = main_module._HAAS_JA_TARGET
        extracted = main_module._HAAS_JA_EXTRACTED
        calls = []

        def fake_download(url, dest):
            calls.append(url)
            time.sleep(0.2)  # widen the race window
            with _tarfile.open(dest, "w:bz2") as tf:
                info = _tarfile.TarInfo(f"{extracted}/tokens.txt")
                data = b"x"
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))

        errors = []
        barrier = threading.Barrier(3)

        def worker():
            try:
                barrier.wait()
                main_module._download_model(str(tmp_path / target), "haas-ja")
            except BaseException as exc:  # noqa: BLE001 - surface in main thread
                errors.append(exc)

        with patch.object(main_module, "_download_file", side_effect=fake_download):
            threads = [threading.Thread(target=worker) for _ in range(3)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        assert errors == []
        assert len(calls) == 1
        assert (tmp_path / target / "tokens.txt").is_file()

    def test_uses_haas_ja_url_for_haas_ja_dir_name(self, tmp_path):
        url = _run_download_model(tmp_path, main_module._HAAS_JA_TARGET, "")
        assert url == main_module._HAAS_JA_URL

    def test_uses_nemo_ctc_en_medium_url_for_medium_dir_name(self, tmp_path):
        url = _run_download_model(tmp_path, main_module._NEMO_CTC_EN_MEDIUM_TARGET, "nemo_ctc")
        assert "nemo-ctc-en-conformer-medium" in url

    def test_uses_nemo_ctc_en_small_url_for_small_dir_name(self, tmp_path):
        url = _run_download_model(tmp_path, main_module._NEMO_CTC_EN_SMALL_TARGET, "nemo_ctc")
        assert "nemo-ctc-en-conformer-small" in url

    def test_nemo_ctc_en_medium_and_small_use_different_urls(self, tmp_path):
        medium_url = _run_download_model(tmp_path, main_module._NEMO_CTC_EN_MEDIUM_TARGET, "nemo_ctc")
        small_url = _run_download_model(tmp_path, main_module._NEMO_CTC_EN_SMALL_TARGET, "nemo_ctc")
        assert medium_url != small_url

    def test_uses_nemo_ctc_en_medium_url_for_custom_dir_name_with_nemo_ctc_type(self, tmp_path):
        # A non-canonical --model-dir combined with --model-type nemo_ctc must still
        # resolve to the English CTC model, not the unrelated default fallback.
        url = _run_download_model(tmp_path, "my-custom-ctc-model", "nemo_ctc")
        assert "nemo-ctc-en-conformer-medium" in url

    def test_nemo_ctc_type_does_not_shadow_small_target_dir_name(self, tmp_path):
        url = _run_download_model(tmp_path, main_module._NEMO_CTC_EN_SMALL_TARGET, "nemo_ctc")
        assert "nemo-ctc-en-conformer-small" in url


# ---------------------------------------------------------------------------
# _validate_runtime_args — numeric checks
# ---------------------------------------------------------------------------

class TestValidateRuntimeArgsNumeric:
    def _base_args(self, **overrides):
        import argparse
        args = argparse.Namespace(
            sample_rate=16000,
            capture_rate=16000,
            chunk_size=0.16,
            threads=4,
            speaker_tag=False,
            diarization=False,
            num_speakers=-1,
        )
        for k, v in overrides.items():
            setattr(args, k, v)
        return args

    def test_zero_sample_rate_exits(self):
        with pytest.raises(ConfigError):
            main_module._validate_runtime_args(self._base_args(sample_rate=0))

    def test_negative_sample_rate_exits(self):
        with pytest.raises(ConfigError):
            main_module._validate_runtime_args(self._base_args(sample_rate=-1))

    def test_zero_capture_rate_exits(self):
        with pytest.raises(ConfigError):
            main_module._validate_runtime_args(self._base_args(capture_rate=0))

    def test_zero_chunk_size_exits(self):
        with pytest.raises(ConfigError):
            main_module._validate_runtime_args(self._base_args(chunk_size=0))

    def test_zero_threads_exits(self):
        with pytest.raises(ConfigError):
            main_module._validate_runtime_args(self._base_args(threads=0))


# ---------------------------------------------------------------------------
# _download_file
# ---------------------------------------------------------------------------

class TestDownloadFile:
    def test_calls_urlopen_with_correct_url(self, tmp_path):
        dest = tmp_path / "file.tar.bz2"
        mock_response = MagicMock()
        mock_response.headers = {"Content-Length": "0"}
        mock_response.__enter__ = MagicMock(return_value=mock_response)
        mock_response.__exit__ = MagicMock(return_value=False)
        mock_response.read.side_effect = [b""]

        with patch("sherox.utils.urllib.request.urlopen", return_value=mock_response) as mock_urlopen:
            main_module._download_file("http://example.com/file.tar.bz2", dest)

        mock_urlopen.assert_called_once()
        args = mock_urlopen.call_args[0]
        assert isinstance(args[0], urllib.request.Request)
        assert args[0].full_url == "http://example.com/file.tar.bz2"

    def test_exits_when_download_fails(self, tmp_path):
        dest = tmp_path / "file.tar.bz2"
        with patch("sherox.utils.urllib.request.urlopen", side_effect=Exception("network error")):
            with pytest.raises(SherpaError):
                main_module._download_file("http://example.com/file.tar.bz2", dest)

    def test_progress_writes_percentage(self, tmp_path, capsys):
        dest = tmp_path / "file.tar.bz2"
        mock_response = MagicMock()
        mock_response.headers = {"Content-Length": "10240"}
        mock_response.__enter__ = MagicMock(return_value=mock_response)
        mock_response.__exit__ = MagicMock(return_value=False)
        # Simulate downloading 5120 bytes (50%)
        mock_response.read.side_effect = [b"x" * 5120, b"x" * 5120, b""]

        with patch("sherox.utils.urllib.request.urlopen", return_value=mock_response):
            main_module._download_file("http://example.com/file.tar.bz2", dest)

        out = capsys.readouterr().out
        assert "50" in out

    def test_progress_skips_when_total_zero(self, tmp_path, capsys):
        dest = tmp_path / "file.tar.bz2"
        mock_response = MagicMock()
        mock_response.headers = {"Content-Length": "0"}
        mock_response.__enter__ = MagicMock(return_value=mock_response)
        mock_response.__exit__ = MagicMock(return_value=False)
        mock_response.read.side_effect = [b""]

        with patch("sherox.utils.urllib.request.urlopen", return_value=mock_response):
            main_module._download_file("http://example.com/file.tar.bz2", dest)

        # Drain info messages printed by _download_file itself
        capsys.readouterr()
        # No percentage should be printed since total is 0
        assert capsys.readouterr().out == ""

    def test_json_mode_keeps_stdout_clean(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(main_module, "_json_mode", True)
        source = tmp_path / "source"
        source.write_bytes(b"x")
        main_module._download_file(source.as_uri(), tmp_path / "file")
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "100%" in captured.err


# ---------------------------------------------------------------------------
# _validate_diarization_models
# ---------------------------------------------------------------------------

class TestValidateDiarizationModels:
    def test_returns_existing_custom_paths(self, tmp_path):
        seg = tmp_path / "seg.onnx"
        emb = tmp_path / "emb.onnx"
        seg.touch()
        emb.touch()
        result_seg, result_emb = main_module._validate_diarization_models(
            str(seg), str(emb), tmp_path
        )
        assert result_seg == str(seg)
        assert result_emb == str(emb)

    def test_exits_when_custom_seg_missing(self, tmp_path):
        with pytest.raises(ConfigError):
            main_module._validate_diarization_models(
                str(tmp_path / "missing.onnx"), "", tmp_path
            )

    def test_exits_when_custom_emb_missing(self, tmp_path):
        seg = tmp_path / "seg.onnx"
        seg.touch()
        with pytest.raises(ConfigError):
            main_module._validate_diarization_models(
                str(seg), str(tmp_path / "missing_emb.onnx"), tmp_path
            )

    def test_downloads_seg_when_missing(self, tmp_path):
        emb = tmp_path / "models" / main_module._DIAR_EMB_FILE
        emb.parent.mkdir(parents=True)
        emb.touch()

        def fake_download(url, dest):
            _make_archive(dest, f"{main_module._DIAR_SEG_EXTRACTED}/{main_module._DIAR_SEG_MODEL_FILE}")

        with patch.object(main_module, "_download_file", side_effect=fake_download):
            result_seg, _ = main_module._validate_diarization_models("", str(emb), tmp_path)
        assert Path(result_seg).read_text() == "new"
        assert [p.name for p in emb.parent.iterdir() if p.name.endswith(".bz2")] == []

    def test_downloads_emb_when_missing(self, tmp_path):
        # Create the seg path to skip seg download
        seg_dir = tmp_path / "models" / main_module._DIAR_SEG_EXTRACTED
        seg_dir.mkdir(parents=True)
        seg_file = seg_dir / main_module._DIAR_SEG_MODEL_FILE
        seg_file.touch()

        def fake_download(url, dest):
            # simulate emb download - create the file
            (tmp_path / "models" / main_module._DIAR_EMB_FILE).touch()

        with patch.object(main_module, "_download_file", side_effect=fake_download):
            result_seg, result_emb = main_module._validate_diarization_models(
                "", "", tmp_path
            )
        assert main_module._DIAR_EMB_FILE in result_emb


# ---------------------------------------------------------------------------
# _validate_mic
# ---------------------------------------------------------------------------

class TestValidateMic:
    def test_passes_with_input_devices(self):
        mock_sd = MagicMock()
        mock_sd.query_devices.return_value = [
            {"max_input_channels": 2, "name": "Microphone"}
        ]
        with patch.dict("sys.modules", {"sounddevice": mock_sd}):
            main_module._validate_mic()  # should not raise

    def test_exits_when_no_input_devices(self):
        mock_sd = MagicMock()
        mock_sd.query_devices.return_value = [
            {"max_input_channels": 0, "name": "Speaker"}
        ]
        with patch.dict("sys.modules", {"sounddevice": mock_sd}):
            with pytest.raises(ConfigError):
                main_module._validate_mic()

    def test_exits_on_exception(self):
        with patch.dict("sys.modules", {"sounddevice": None}):
            with pytest.raises(ConfigError):
                main_module._validate_mic()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

class TestMain:
    def _common_patches(self, tmp_path, offline=False, wav=None, model_type="",
                        diarization=False, capture_rate=16000, model_dir=None):
        """Return a dict of patches for testing main()."""
        import argparse
        # Wrap single WAV path in a list to match nargs='+' behaviour.
        wav_list = [wav] if isinstance(wav, str) else wav
        args = argparse.Namespace(
            mic=wav_list is None,
            wav=wav_list,
            pipe=False,
            model_dir=model_dir,
            model_type=model_type,
            offline=offline,
            language="en",
            sample_rate=16000,
            capture_rate=capture_rate,
            chunk_size=0.16,
            threads=4,
            no_mic_level=False,
            vad_type="silero",
            ten_vad_model="ten-vad.int8.onnx",
            vad_min_silence_duration=0.5,
            vad_threshold=0.1,
            vad_min_speech_duration=0.25,
            vad_max_speech_duration=20.0,
            diarization=diarization,
            diarization_seg_model="",
            diarization_emb_model="",
            num_speakers=-1,
            speaker_tag=False,
            device="cpu",
            denoise=False,
            word_timestamps=False,
            punctuation=False,
            punct_model="",
            output="",
            output_dir="",
            output_format="txt",
            final_only=False,
            translate=False,
            no_color=False,
            json_output=False,
            debug_latency=False,
            channel="mix",
            no_save_transcript=False,
        )
        return args

    def test_online_mic_mode(self):
        args = self._common_patches(None, model_dir="models/zipformer-en-2023")
        mock_rec = MagicMock()

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model"), \
             patch.object(main_module, "_validate_vad", return_value=""), \
             patch.object(main_module, "_validate_mic"), \
             patch("sherox.asr.build_recognizer", return_value=mock_rec), \
             patch("sherox.asr.mic_stream", return_value=iter([])), \
             patch("sherox.asr.run_streaming"):
            main_module.main()

    def test_pipe_mode_calls_run_streaming(self):
        args = self._common_patches(None, model_dir="models/zipformer-en-2023")
        args.mic = False
        args.pipe = True
        mock_rec = MagicMock()

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model"), \
             patch.object(main_module, "_validate_vad", return_value=""), \
             patch("sherox.asr.build_recognizer", return_value=mock_rec), \
             patch("sherox.asr.pipe_stream", return_value=iter([])) as mock_pipe, \
             patch("sherox.asr.run_streaming") as mock_run:
            main_module.main()

        mock_pipe.assert_called_once()
        mock_run.assert_called_once()

    def test_online_wav_mode(self, tmp_path):
        wav = tmp_path / "audio.wav"
        wav.touch()
        args = self._common_patches(
            tmp_path, wav=str(wav), model_dir="models/zipformer-en-2023"
        )
        mock_rec = MagicMock()

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model"), \
             patch.object(main_module, "_validate_vad", return_value=""), \
             patch.object(main_module, "_validate_wav"), \
             patch("sherox.asr.build_recognizer", return_value=mock_rec), \
             patch("sherox.asr.read_wav", return_value=iter([])), \
             patch("sherox.asr.run_streaming"):
            main_module.main()

    def test_online_wav_final_only_skips_progress(self, tmp_path):
        wav = tmp_path / "audio.wav"
        wav.touch()
        args = self._common_patches(
            tmp_path, wav=str(wav), model_dir="models/zipformer-en-2023"
        )
        args.final_only = True
        mock_rec = MagicMock()

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model"), \
             patch.object(main_module, "_validate_vad", return_value=""), \
             patch.object(main_module, "_validate_wav"), \
             patch("sherox.asr.build_recognizer", return_value=mock_rec), \
             patch("sherox.asr.read_wav", return_value=iter([])), \
             patch("rich.progress.Progress") as mock_progress, \
             patch("sherox.asr.run_streaming") as mock_run:
            main_module.main()

        mock_progress.assert_not_called()
        assert mock_run.call_args.kwargs["final_only"] is True

    def test_offline_mic_mode(self):
        args = self._common_patches(None, offline=True)
        mock_rec = MagicMock()
        mock_vad = MagicMock()

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model"), \
             patch.object(main_module, "_validate_vad", return_value="models/silero_vad.onnx"), \
             patch.object(main_module, "_validate_mic"), \
             patch("sherox.asr.build_offline_recognizer", return_value=mock_rec), \
             patch("sherox.asr.build_vad", return_value=mock_vad), \
             patch("sherox.asr.mic_stream", return_value=iter([])), \
             patch("sherox.asr.run_offline_vad_streaming"):
            main_module.main()

    def test_offline_wav_mode(self, tmp_path):
        wav = tmp_path / "audio.wav"
        wav.touch()
        args = self._common_patches(tmp_path, offline=True, wav=str(wav))
        mock_rec = MagicMock()
        mock_vad = MagicMock()

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model"), \
             patch.object(main_module, "_validate_vad", return_value="models/silero_vad.onnx"), \
             patch.object(main_module, "_validate_wav"), \
             patch("sherox.asr.build_offline_recognizer", return_value=mock_rec), \
             patch("sherox.asr.build_vad", return_value=mock_vad), \
             patch("sherox.asr.read_wav", return_value=iter([])), \
             patch("sherox.asr.run_offline_vad_streaming"):
            main_module.main()

    def test_ja_model_type_sets_reazon_dir(self):
        args = self._common_patches(None, model_type="ja")
        mock_rec = MagicMock()

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model") as mock_vm, \
             patch.object(main_module, "_validate_vad", return_value=""), \
             patch.object(main_module, "_validate_mic"), \
             patch("sherox.asr.build_offline_recognizer", return_value=mock_rec), \
             patch("sherox.asr.build_vad", return_value=MagicMock()), \
             patch("sherox.asr.mic_stream", return_value=iter([])), \
             patch("sherox.asr.run_offline_vad_streaming"):
            main_module.main()

        # _validate_model should have been called with a reazon path
        called_dir = mock_vm.call_args[0][0]
        assert main_module._REAZON_JA_TARGET in called_dir

    def test_ja_en_model_type_sets_reazon_en_dir(self):
        args = self._common_patches(None, model_type="ja-en")
        mock_rec = MagicMock()

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model") as mock_vm, \
             patch.object(main_module, "_validate_vad", return_value=""), \
             patch.object(main_module, "_validate_mic"), \
             patch("sherox.asr.build_offline_recognizer", return_value=mock_rec), \
             patch("sherox.asr.build_vad", return_value=MagicMock()), \
             patch("sherox.asr.mic_stream", return_value=iter([])), \
             patch("sherox.asr.run_offline_vad_streaming"):
            main_module.main()

        called_dir = mock_vm.call_args[0][0]
        assert main_module._REAZON_JA_EN_TARGET in called_dir

    def test_cohere_transcribe_model_type_sets_cohere_dir(self):
        args = self._common_patches(None, model_type="cohere_transcribe")
        mock_rec = MagicMock()

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model") as mock_vm, \
             patch.object(main_module, "_validate_vad", return_value=""), \
             patch.object(main_module, "_validate_mic"), \
             patch("sherox.asr.build_offline_recognizer", return_value=mock_rec), \
             patch("sherox.asr.build_vad", return_value=MagicMock()), \
             patch("sherox.asr.mic_stream", return_value=iter([])), \
             patch("sherox.asr.run_offline_vad_streaming"):
            main_module.main()

        called_dir = mock_vm.call_args[0][0]
        assert main_module._COHERE_TRANSCRIBE_TARGET in called_dir

    def test_multilingual_streaming_model_type_sets_multilingual_dir(self):
        args = self._common_patches(None, model_type="multilingual_streaming")
        mock_rec = MagicMock()

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model") as mock_vm, \
             patch.object(main_module, "_validate_vad", return_value=""), \
             patch.object(main_module, "_validate_mic"), \
             patch("sherox.asr.build_recognizer", return_value=mock_rec), \
             patch("sherox.asr.mic_stream", return_value=iter([])), \
             patch("sherox.asr.run_streaming"):
            main_module.main()

        called_dir = mock_vm.call_args[0][0]
        assert main_module._MULTILINGUAL_STREAMING_TARGET in called_dir

    def test_ja_en_mls_5k_model_type(self):
        args = self._common_patches(None, model_type="ja-en-mls-5k")
        mock_rec = MagicMock()

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model") as mock_vm, \
             patch.object(main_module, "_validate_vad", return_value=""), \
             patch.object(main_module, "_validate_mic"), \
             patch("sherox.asr.build_offline_recognizer", return_value=mock_rec), \
             patch("sherox.asr.build_vad", return_value=MagicMock()), \
             patch("sherox.asr.mic_stream", return_value=iter([])), \
             patch("sherox.asr.run_offline_vad_streaming"):
            main_module.main()

        called_dir = mock_vm.call_args[0][0]
        assert main_module._REAZON_JA_EN_MLS_TARGET in called_dir

    def test_offline_with_diarization(self):
        args = self._common_patches(None, offline=True, diarization=True)
        mock_rec = MagicMock()
        mock_vad = MagicMock()
        mock_diarizer = MagicMock()

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model"), \
             patch.object(main_module, "_validate_vad", return_value="models/silero_vad.onnx"), \
             patch.object(main_module, "_validate_mic"), \
             patch.object(main_module, "_validate_diarization_models",
                          return_value=("seg.onnx", "emb.onnx")), \
             patch("sherox.asr.build_offline_recognizer", return_value=mock_rec), \
             patch("sherox.asr.build_vad", return_value=mock_vad), \
             patch("sherox.asr.build_diarization", return_value=mock_diarizer), \
             patch("sherox.asr.mic_stream", return_value=iter([])), \
             patch("sherox.asr.run_offline_vad_streaming") as mock_run:
            main_module.main()

        # run_offline_vad_streaming should have been called with the diarizer
        kwargs = mock_run.call_args[1]
        assert kwargs.get("diarization") is mock_diarizer

    def test_custom_model_dir_used(self, tmp_path):
        custom_dir = str(tmp_path)
        args = self._common_patches(None, model_dir=custom_dir)
        mock_rec = MagicMock()

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model") as mock_vm, \
             patch.object(main_module, "_validate_vad", return_value=""), \
             patch.object(main_module, "_validate_mic"), \
             patch("sherox.asr.build_recognizer", return_value=mock_rec), \
             patch("sherox.asr.mic_stream", return_value=iter([])), \
             patch("sherox.asr.run_streaming"):
            main_module.main()

        called_dir = mock_vm.call_args[0][0]
        assert called_dir == custom_dir

    def test_haas_ja_model_type_enables_offline_and_keeps_alias(self):
        args = self._common_patches(None, model_type="haas-ja")
        args.language = "ja"
        mock_rec = MagicMock()

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model") as mock_vm, \
             patch.object(main_module, "_validate_vad", return_value="models/silero_vad.onnx"), \
             patch.object(main_module, "_validate_mic"), \
             patch("sherox.asr.build_offline_recognizer", return_value=mock_rec) as mock_build, \
             patch("sherox.asr.build_vad", return_value=MagicMock()), \
             patch("sherox.asr.mic_stream", return_value=iter([])), \
             patch("sherox.asr.run_offline_vad_streaming"):
            main_module.main()

        called_dir, called_type = mock_vm.call_args[0]
        assert Path(called_dir).name == main_module._HAAS_JA_TARGET
        assert called_type == "haas-ja"
        cfg = mock_build.call_args[0][0]
        # Alias stays intact through validation/cache; the engine maps it.
        assert cfg.model_type == "haas-ja"
        assert cfg.offline is True

    def test_japanese_language_uses_japanese_default_model(self):
        args = self._common_patches(None)
        args.language = "jp"
        mock_rec = MagicMock()

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model") as mock_vm, \
             patch.object(main_module, "_validate_vad", return_value="models/silero_vad.onnx"), \
             patch.object(main_module, "_validate_mic"), \
             patch("sherox.asr.build_offline_recognizer", return_value=mock_rec) as mock_build, \
             patch("sherox.asr.build_vad", return_value=MagicMock()), \
             patch("sherox.asr.mic_stream", return_value=iter([])), \
             patch("sherox.asr.run_offline_vad_streaming"):
            main_module.main()

        called_dir, called_type = mock_vm.call_args[0]
        assert Path(called_dir).name == main_module._PARAKEET_CTC_JA_INT8_TARGET
        assert called_type == "parakeet-ctc-ja"
        cfg = mock_build.call_args[0][0]
        assert cfg.language == "ja"
        assert cfg.offline is True

    def test_german_language_uses_streaming_zipformer_online(self):
        args = self._common_patches(None)
        args.language = "de"
        mock_rec = MagicMock()

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model") as mock_vm, \
             patch.object(main_module, "_validate_vad", return_value=""), \
             patch.object(main_module, "_validate_mic"), \
             patch("sherox.asr.build_recognizer", return_value=mock_rec), \
             patch("sherox.asr.mic_stream", return_value=iter([])), \
             patch("sherox.asr.run_streaming"):
            main_module.main()

        called_dir, called_type = mock_vm.call_args[0]
        assert Path(called_dir).name == main_module._GERMAN_STREAMING_TARGET
        assert called_type == ""

    def test_german_language_offline_uses_nemo_ctc(self):
        args = self._common_patches(None, offline=True)
        args.language = "de"
        mock_rec = MagicMock()

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model") as mock_vm, \
             patch.object(main_module, "_validate_vad", return_value="models/silero_vad.onnx"), \
             patch.object(main_module, "_validate_mic"), \
             patch("sherox.asr.build_offline_recognizer", return_value=mock_rec), \
             patch("sherox.asr.build_vad", return_value=MagicMock()), \
             patch("sherox.asr.mic_stream", return_value=iter([])), \
             patch("sherox.asr.run_offline_vad_streaming"):
            main_module.main()

        called_dir, called_type = mock_vm.call_args[0]
        assert Path(called_dir).name == main_module._GERMAN_NEMO_TARGET
        assert called_type == "nemo_ctc"

    def test_german_lang_aliases_resolve_to_de(self):
        for alias in ("deu", "ger", "deutsch", "german", "de-DE", "de_DE", "de-AT", "de-CH"):
            assert main_module._normalize_language(alias) == "de", (
                f"alias {alias!r} did not resolve to 'de'"
            )

    def test_english_language_uses_parakeet_int8_default_model(self):
        args = self._common_patches(None)
        mock_rec = MagicMock()

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model") as mock_vm, \
             patch.object(main_module, "_validate_vad", return_value="models/silero_vad.onnx"), \
             patch.object(main_module, "_validate_mic"), \
             patch("sherox.asr.build_offline_recognizer", return_value=mock_rec) as mock_build, \
             patch("sherox.asr.build_vad", return_value=MagicMock()), \
             patch("sherox.asr.mic_stream", return_value=iter([])), \
             patch("sherox.asr.run_offline_vad_streaming"):
            main_module.main()

        called_dir, called_type = mock_vm.call_args[0]
        assert Path(called_dir).name == main_module._PARAKEET_INT8_TARGET
        assert called_type == ""
        cfg = mock_build.call_args[0][0]
        assert cfg.language == "en"
        assert cfg.offline is True

    def test_nemo_transducer_uses_parakeet_int8_default_model(self):
        args = self._common_patches(None, model_type="nemo_transducer")
        mock_rec = MagicMock()

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model") as mock_vm, \
             patch.object(main_module, "_validate_vad", return_value="models/silero_vad.onnx"), \
             patch.object(main_module, "_validate_mic"), \
             patch("sherox.asr.build_offline_recognizer", return_value=mock_rec), \
             patch("sherox.asr.build_vad", return_value=MagicMock()), \
             patch("sherox.asr.mic_stream", return_value=iter([])), \
             patch("sherox.asr.run_offline_vad_streaming"):
            main_module.main()

        called_dir, called_type = mock_vm.call_args[0]
        assert Path(called_dir).name == main_module._PARAKEET_INT8_TARGET
        assert called_type == "nemo_transducer"

    def test_nemo_ctc_model_type_uses_english_ctc_default_model(self):
        args = self._common_patches(None, model_type="nemo_ctc", offline=True)
        mock_rec = MagicMock()

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model") as mock_vm, \
             patch.object(main_module, "_validate_vad", return_value="models/silero_vad.onnx"), \
             patch.object(main_module, "_validate_mic"), \
             patch("sherox.asr.build_offline_recognizer", return_value=mock_rec), \
             patch("sherox.asr.build_vad", return_value=MagicMock()), \
             patch("sherox.asr.mic_stream", return_value=iter([])), \
             patch("sherox.asr.run_offline_vad_streaming"):
            main_module.main()

        called_dir, called_type = mock_vm.call_args[0]
        assert Path(called_dir).name == main_module._NEMO_CTC_EN_MEDIUM_TARGET
        assert called_type == "nemo_ctc"

    def test_nemo_ctc_model_type_with_german_lang_uses_german_target(self):
        args = self._common_patches(None, model_type="nemo_ctc", offline=True)
        args.language = "de"
        mock_rec = MagicMock()

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model") as mock_vm, \
             patch.object(main_module, "_validate_vad", return_value="models/silero_vad.onnx"), \
             patch.object(main_module, "_validate_mic"), \
             patch("sherox.asr.build_offline_recognizer", return_value=mock_rec), \
             patch("sherox.asr.build_vad", return_value=MagicMock()), \
             patch("sherox.asr.mic_stream", return_value=iter([])), \
             patch("sherox.asr.run_offline_vad_streaming"):
            main_module.main()

        called_dir, called_type = mock_vm.call_args[0]
        assert Path(called_dir).name == main_module._GERMAN_NEMO_TARGET
        assert called_type == "nemo_ctc"

    def test_online_with_diarization(self):
        args = self._common_patches(
            None, diarization=True, model_dir="models/zipformer-en-2023"
        )
        mock_rec = MagicMock()
        mock_diarizer = MagicMock()

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model"), \
             patch.object(main_module, "_validate_vad", return_value=""), \
             patch.object(main_module, "_validate_mic"), \
             patch.object(main_module, "_validate_diarization_models",
                          return_value=("seg.onnx", "emb.onnx")), \
             patch("sherox.asr.build_recognizer", return_value=mock_rec), \
             patch("sherox.asr.build_diarization", return_value=mock_diarizer), \
             patch("sherox.asr.mic_stream", return_value=iter([])), \
             patch("sherox.asr.run_streaming") as mock_run:
            main_module.main()

        kwargs = mock_run.call_args[1]
        assert kwargs.get("diarization") is mock_diarizer


# ---------------------------------------------------------------------------
# Mic-mode transcript auto-save
# ---------------------------------------------------------------------------

class TestMicTranscriptPath:
    def test_explicit_output_wins(self):
        args = argparse.Namespace(output="/custom/path.srt", output_dir="", output_format="txt")
        assert main_module._mic_transcript_path(args, "some-model") == "/custom/path.srt"

    def test_output_dir_gets_auto_named_file(self, tmp_path):
        args = argparse.Namespace(output="", output_dir=str(tmp_path), output_format="vtt")
        result = main_module._mic_transcript_path(args, "parakeet-tdt-0.6b-v2-int8")
        result_path = Path(result)
        assert result_path.parent == tmp_path
        assert result_path.name.startswith("sherox_asr_parakeet-tdt-0.6b-v2-int8_")
        assert result_path.suffix == ".vtt"


    def test_falls_back_to_system_temp_dir(self):
        args = argparse.Namespace(output="", output_dir="", output_format="txt")
        result = main_module._mic_transcript_path(args, "my-model")
        result_path = Path(result)
        assert result_path.parent == Path(tempfile.gettempdir())
        assert result_path.name.startswith("sherox_asr_my-model_")
        assert result_path.suffix == ".txt"

    def test_stem_has_timestamp_granular_to_the_second(self):
        stem1 = main_module._mic_transcript_stem("model")
        # Format: sherox_asr_<model>_YYYYMMDD_HHMMSS
        assert stem1.count("_") >= 3
        assert stem1.startswith("sherox_asr_model_")


class TestMicTranscriptSave:
    def _args(self, **overrides):
        args = TestMain()._common_patches(None, offline=True)
        for k, v in overrides.items():
            setattr(args, k, v)
        return args

    def test_saves_to_temp_dir_by_default(self, tmp_path):
        args = self._args()
        mock_rec = MagicMock()
        mock_vad = MagicMock()

        def fake_run(*a, subtitles=None, **kw):
            if subtitles is not None:
                subtitles.append((0.0, 1.0, "hello world"))

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model"), \
             patch.object(main_module, "_validate_vad", return_value=""), \
             patch.object(main_module, "_validate_mic"), \
             patch("sherox.asr.build_offline_recognizer", return_value=mock_rec), \
             patch("sherox.asr.build_vad", return_value=mock_vad), \
             patch("sherox.asr.mic_stream", return_value=iter([])), \
             patch("sherox.asr.run_offline_vad_streaming", side_effect=fake_run), \
             patch("sherox.asr.tempfile.gettempdir", return_value=str(tmp_path)):
            main_module.main()

        saved = list(tmp_path.glob("sherox_asr_*.txt"))
        assert len(saved) == 1
        assert saved[0].read_text().strip() == "hello world"

    def test_no_save_transcript_skips_write_when_no_explicit_output(self, tmp_path):
        args = self._args(no_save_transcript=True)
        mock_rec = MagicMock()
        mock_vad = MagicMock()

        def fake_run(*a, subtitles=None, **kw):
            if subtitles is not None:
                subtitles.append((0.0, 1.0, "should not be saved"))

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model"), \
             patch.object(main_module, "_validate_vad", return_value=""), \
             patch.object(main_module, "_validate_mic"), \
             patch("sherox.asr.build_offline_recognizer", return_value=mock_rec), \
             patch("sherox.asr.build_vad", return_value=mock_vad), \
             patch("sherox.asr.mic_stream", return_value=iter([])), \
             patch("sherox.asr.run_offline_vad_streaming", side_effect=fake_run), \
             patch("sherox.asr.tempfile.gettempdir", return_value=str(tmp_path)):
            main_module.main()

        assert list(tmp_path.glob("sherox_asr_*.txt")) == []

    def test_explicit_output_overrides_no_save_transcript(self, tmp_path):
        out_file = tmp_path / "explicit.txt"
        args = self._args(no_save_transcript=True, output=str(out_file))
        mock_rec = MagicMock()
        mock_vad = MagicMock()

        def fake_run(*a, subtitles=None, **kw):
            if subtitles is not None:
                subtitles.append((0.0, 1.0, "explicit save"))

        with patch.object(main_module, "parse_args", return_value=args), \
             patch.object(main_module, "_validate_runtime_args"), \
             patch.object(main_module, "_validate_model"), \
             patch.object(main_module, "_validate_vad", return_value=""), \
             patch.object(main_module, "_validate_mic"), \
             patch("sherox.asr.build_offline_recognizer", return_value=mock_rec), \
             patch("sherox.asr.build_vad", return_value=mock_vad), \
             patch("sherox.asr.mic_stream", return_value=iter([])), \
             patch("sherox.asr.run_offline_vad_streaming", side_effect=fake_run):
            main_module.main()

        assert out_file.read_text().strip() == "explicit save"


# ---------------------------------------------------------------------------
# _download_model — extraction failure
# ---------------------------------------------------------------------------

class TestDownloadModelExtractionFailure:
    def test_exits_when_tarfile_raises_on_open(self, tmp_path):
        model_dir = tmp_path / main_module._MODEL_TARGET

        with patch.object(main_module, "_download_file"), \
             patch("tarfile.open", side_effect=Exception("corrupt tar")), \
             pytest.raises(SherpaError):
            main_module._download_model(str(model_dir), "")


# ---------------------------------------------------------------------------
# _validate_diarization_models — extraction failure and seg file missing
# ---------------------------------------------------------------------------

class TestValidateDiarizationModelsErrors:
    def test_exits_when_seg_extraction_raises(self, tmp_path):
        emb = tmp_path / "models" / main_module._DIAR_EMB_FILE
        emb.parent.mkdir(parents=True)
        emb.touch()

        with patch.object(main_module, "_download_file"), \
             patch("tarfile.open", side_effect=Exception("corrupt")), \
             pytest.raises(SherpaError):
            main_module._validate_diarization_models("", str(emb), tmp_path)

    def test_exits_when_seg_file_missing_after_extraction(self, tmp_path):
        emb = tmp_path / "models" / main_module._DIAR_EMB_FILE
        emb.parent.mkdir(parents=True)
        emb.touch()

        def fake_download(url, dest):
            _make_archive(dest, f"{main_module._DIAR_SEG_EXTRACTED}/README.md")

        with patch.object(main_module, "_download_file", side_effect=fake_download), \
             pytest.raises(ConfigError):
            main_module._validate_diarization_models("", str(emb), tmp_path)


# ---------------------------------------------------------------------------
# Default model and pipeline
# ---------------------------------------------------------------------------

class TestResolveDefaultModel:
    @pytest.mark.parametrize("language, model_type, offline, target", [
        ("en", "", False, "_PARAKEET_INT8_TARGET"),
        ("en", "sense_voice", True, "_SENSE_VOICE_TARGET"),
        ("ja", "sense_voice", False, "_SENSE_VOICE_TARGET"),
        ("fr", "cohere_transcribe", True, "_COHERE_TRANSCRIBE_TARGET"),
        ("en", "zipformer2", False, "_MODEL_TARGET"),
        ("en", "transducer", False, "_MODEL_TARGET"),
        ("ja", "nemo_ctc", True, "_PARAKEET_CTC_JA_INT8_TARGET"),
        ("ja", "ja-en", False, "_REAZON_JA_EN_TARGET"),
    ])
    def test_type_gets_its_own_model(self, language, model_type, offline, target):
        _, name = main_module._resolve_default_model(language, model_type, offline)
        assert name == getattr(main_module, target)

    @pytest.mark.parametrize("language, model_type, offline", [
        ("en", "whisper", True),
        ("en", "moonshine", True),
        ("en", "paraformer", True),
        ("en", "zipformer2", True),
        ("ja", "zipformer2", False),
        ("ja", "nemo_transducer", True),
        ("fr", "nemo_ctc", True),
        ("ja", "whisper-turbo", False),
    ])
    def test_no_default_model_for_the_type(self, language, model_type, offline):
        """These used to download and load an English model of another type."""
        with pytest.raises(ConfigError, match=f"no default '{model_type}' model"):
            main_module._resolve_default_model(language, model_type, offline)

    @pytest.mark.parametrize("offline", [False, True])
    def test_unsupported_language_lists_the_supported_ones(self, offline):
        with pytest.raises(ConfigError, match="'fr'.*ar, de, en, id, ja, ru, th, vi, zh"):
            main_module._resolve_default_model("fr", "", offline)

    def test_every_supported_language_has_a_model(self):
        for language in ("ar", "de", "en", "id", "ja", "ru", "th", "vi", "zh"):
            assert main_module._resolve_default_model(language, "", False)[1]


class TestNormalizeLanguage:
    @pytest.mark.parametrize("value, code", [
        ("en-US", "en"), ("en_GB", "en"), (" EN ", "en"), ("English", "en"),
        ("zh-CN", "zh"), ("zh-Hant-TW", "zh"), ("ja-JP", "ja"), ("Japanese", "ja"), ("yue", "yue"),
    ])
    def test_region_and_name(self, value, code):
        assert main_module._normalize_language(value) == code


class TestResolveLanguageModel:
    @pytest.mark.parametrize("language", ["id", "zh", "ar", "ru", "th", "vi"])
    @pytest.mark.parametrize("offline", [False, True])
    def test_streaming_only_languages_are_online(self, language, offline):
        assert main_module.resolve_language_model(language, offline) == (
            "", main_module._MULTILINGUAL_STREAMING_TARGET, False
        )

    @pytest.mark.parametrize("language, offline, expected", [
        ("en", False, ("", "_PARAKEET_INT8_TARGET", True)),
        ("ja", False, ("nemo_ctc", "_PARAKEET_CTC_JA_INT8_TARGET", True)),
        ("de", False, ("", "_GERMAN_STREAMING_TARGET", False)),
        ("de", True, ("nemo_ctc", "_GERMAN_NEMO_TARGET", True)),
    ])
    def test_offline_languages(self, language, offline, expected):
        model_type, target, needs_offline = expected
        assert main_module.resolve_language_model(language, offline) == (
            model_type, getattr(main_module, target), needs_offline
        )


def test_download_model_refuses_a_type_without_download(tmp_path, capsys):
    """It used to put the English zipformer into the missing directory."""
    with patch.object(main_module, "_download_file") as download, pytest.raises(ConfigError):
        main_module._download_model(str(tmp_path / "my-whisper"), "whisper")
    download.assert_not_called()
    assert "Model directory not found" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Whole runs with stubbed models
# ---------------------------------------------------------------------------

class _Run:
    """Runs main() with stubbed models; the loops "hear" *segments* and record their input."""

    def __init__(self, segments=((0.0, 1.0, "hello"),)):
        self.segments = segments
        self.calls = []

    def _loop(self, name):
        def loop(*args, **kwargs):
            audio = kwargs["audio_gen"] if "audio_gen" in kwargs else args[1]
            samples = sum(len(chunk) for chunk in audio)
            self.calls.append(SimpleNamespace(loop=name, samples=samples, **kwargs))
            kwargs["subtitles"].extend(self.segments)
        return loop

    def __call__(self, *argv, pcm=b""):
        self.vad = MagicMock()
        stdin = SimpleNamespace(buffer=io.BytesIO(pcm))
        with patch("sys.argv", ["sherox.asr", *argv]), \
             patch("sys.stdin", stdin), \
             patch.object(main_module, "_validate_model") as self.validate_model, \
             patch.object(main_module, "_validate_vad", return_value=""), \
             patch.object(main_module, "_validate_mic"), \
             patch.object(main_module, "build_recognizer"), \
             patch.object(main_module, "build_offline_recognizer"), \
             patch.object(main_module, "warmup_offline_recognizer"), \
             patch.object(main_module, "build_vad") as self.build_vad, \
             patch.object(main_module, "mic_stream", self._mic), \
             patch.object(main_module, "run_streaming", self._loop("online")), \
             patch.object(main_module, "run_offline_vad_streaming", self._loop("offline")):
            main_module._main_impl()

    @staticmethod
    def _mic(capture_rate, chunk_size):
        yield np.zeros(capture_rate, dtype=np.float32)


ONLINE = ["--model-dir", "models/zipformer-en-2023"]
OFFLINE = ["--model-dir", "models/x-whisper-tiny"]


class TestOutputFile:
    @pytest.mark.parametrize("model", [ONLINE, OFFLINE], ids=["online", "offline"])
    @pytest.mark.parametrize("source", ["--pipe", "--mic", "--wav"])
    def test_written_for_every_source_and_pipeline(self, model, source, tmp_path):
        out = tmp_path / "new" / "out.txt"
        source = [source]
        if source == ["--wav"]:
            source.append(_write_wav(tmp_path / "a.wav"))
        _Run()(*source, *model, "--output", str(out), pcm=bytes(32000))
        assert out.read_text() == "hello\n"

    @pytest.mark.parametrize("source", ["--pipe", "--mic", "--wav"])
    def test_notice_when_there_is_no_speech(self, source, tmp_path, capsys):
        out = tmp_path / "out.txt"
        out.write_text("earlier transcript")
        source = [source]
        if source == ["--wav"]:
            source.append(_write_wav(tmp_path / "a.wav"))
        _Run(segments=())(*source, *OFFLINE, "--output", str(out))
        assert "No speech found" in capsys.readouterr().out
        assert out.read_text() == "earlier transcript"

    def test_unwritable_output_is_reported(self, tmp_path, capsys):
        (tmp_path / "file").touch()
        with pytest.raises(ConfigError):
            _Run()("--pipe", *OFFLINE, "--output", str(tmp_path / "file" / "out.txt"))
        assert "Could not write output" in capsys.readouterr().err


class TestCaptureRate:
    @pytest.mark.parametrize("source", ["--pipe", "--mic"])
    @pytest.mark.parametrize("model", [ONLINE, OFFLINE], ids=["online", "offline"])
    def test_input_is_resampled_to_the_model_rate(self, source, model):
        """The VAD ends the process at any rate but 16 kHz."""
        run = _Run()
        run(source, *model, "--capture-rate", "48000", "--no-save-transcript", pcm=bytes(48000 * 2))
        [call] = run.calls
        assert call.sample_rate == 16000
        assert call.samples == (16000 if source == "--mic" else 17920)      # --pipe pads the last chunk
        if model is OFFLINE:
            assert [c.args[0].sample_rate for c in run.build_vad.call_args_list] == [16000]

    def test_other_model_rate_is_an_error_for_the_vad(self, capsys):
        argv = ["--pipe", *OFFLINE, "--sample-rate", "8000"]
        with pytest.raises(ConfigError):
            _Run()(*argv)
        assert "needs a sample rate of 16000 Hz, got 8000" in capsys.readouterr().err


class TestPipelineSwitch:
    def test_offline_only_model(self, capsys):
        run = _Run()
        run("--pipe", *OFFLINE)
        assert run.calls[0].loop == "offline"
        assert "offline-only" in capsys.readouterr().out

    def test_streaming_only_model(self, capsys):
        run = _Run()
        run("--pipe", "--language", "id", "--offline")
        assert run.calls[0].loop == "online"
        assert "streaming-only" in capsys.readouterr().out
        model_dir, model_type = run.validate_model.call_args.args
        assert Path(model_dir).name == main_module._MULTILINGUAL_STREAMING_TARGET
        assert model_type == "multilingual_streaming"

    def test_type_without_default_model_downloads_nothing(self, capsys):
        run = _Run()
        with pytest.raises(ConfigError):
            run("--pipe", "--offline", "--model-type", "whisper")
        run.validate_model.assert_not_called()
        assert "Pass --model-dir" in capsys.readouterr().err


class TestBatchOutputNames:
    def test_same_name_in_different_folders(self, tmp_path):
        wavs = []
        for folder in ("a/spk1", "a/spk2", "b"):
            (tmp_path / folder).mkdir(parents=True)
            wavs.append(_write_wav(tmp_path / folder / ("s.wav" if folder != "b" else "t.wav")))
        out = tmp_path / "out"
        _Run()("--wav", *wavs, *OFFLINE, "--output-dir", str(out))
        assert sorted(p.name for p in out.iterdir()) == ["spk1_s.txt", "spk2_s.txt", "t.txt"]

    def test_only_as_many_folders_as_needed(self):
        assert main_module._output_stems(["/c/1/x/s.wav", "/c/2/x/s.wav", "/c/2/y/s.wav"]) == [
            "1_x_s", "2_x_s", "y_s",
        ]
        assert main_module._output_stems(["s.wav", "s.b.wav"]) == ["s", "s.b"]

    @pytest.mark.parametrize("names", [["s.wav", "s.wav"], ["s.wav", "s.flac"], ["/s.wav", "/s.flac"]])
    def test_inputs_that_cannot_be_told_apart(self, names, capsys):
        with pytest.raises(ConfigError):
            main_module._output_stems(names)
        assert "same output file" in capsys.readouterr().err
