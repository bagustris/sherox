"""Tests for sherox.wake — wake-word detection module."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf

import sherox.wake as wake_module
from sherox import AudioError, SherpaError
from sherox.config import WakeConfig


# ---------------------------------------------------------------------------
# parse_args
# ---------------------------------------------------------------------------

class TestParseArgs:
    def test_mic_mode(self):
        with patch("sys.argv", ["sherox.wake", "--mic", "--model", "m.onnx"]):
            args = wake_module.parse_args()
        assert args.mic is True
        assert args.wav is None

    def test_wav_mode(self):
        with patch("sys.argv", ["sherox.wake", "--wav", "audio.wav", "--model", "m.onnx"]):
            args = wake_module.parse_args()
        assert args.wav == "audio.wav"
        assert args.mic is False

    def test_mic_and_wav_mutually_exclusive(self):
        with patch("sys.argv", [
            "sherox.wake", "--mic", "--wav", "a.wav", "--model", "m.onnx"
        ]):
            with pytest.raises(SystemExit):
                wake_module.parse_args()

    def test_requires_mic_or_wav(self):
        with patch("sys.argv", ["sherox.wake", "--model", "m.onnx"]):
            with pytest.raises(SystemExit):
                wake_module.parse_args()

    def test_model_argument(self):
        with patch("sys.argv", ["sherox.wake", "--mic", "--model", "m.onnx"]):
            args = wake_module.parse_args()
        assert args.model == ["m.onnx"]

    def test_model_can_be_repeated(self):
        with patch("sys.argv", [
            "sherox.wake", "--mic", "--model", "a.onnx", "--model", "b.onnx"
        ]):
            args = wake_module.parse_args()
        assert args.model == ["a.onnx", "b.onnx"]

    def test_default_threshold(self):
        with patch("sys.argv", ["sherox.wake", "--mic", "--model", "m.onnx"]):
            args = wake_module.parse_args()
        assert args.threshold == 0.5

    def test_custom_threshold(self):
        with patch("sys.argv", [
            "sherox.wake", "--mic", "--model", "m.onnx", "--threshold", "0.7"
        ]):
            args = wake_module.parse_args()
        assert args.threshold == 0.7

    def test_default_debounce(self):
        with patch("sys.argv", ["sherox.wake", "--mic", "--model", "m.onnx"]):
            args = wake_module.parse_args()
        assert args.debounce == 2.0

    def test_default_chunk_size(self):
        with patch("sys.argv", ["sherox.wake", "--mic", "--model", "m.onnx"]):
            args = wake_module.parse_args()
        assert args.chunk_size == 2.0

    def test_requires_model(self):
        with patch("sys.argv", ["sherox.wake", "--mic"]):
            with pytest.raises(SystemExit):
                wake_module.parse_args()


# ---------------------------------------------------------------------------
# _validate_model_paths
# ---------------------------------------------------------------------------

class TestValidateModelPaths:
    def test_empty_paths_raises(self, tmp_path):
        with pytest.raises(SherpaError):
            wake_module._validate_model_paths([], tmp_path)

    def test_resolves_existing_file(self, tmp_path):
        m = tmp_path / "m.onnx"
        m.write_bytes(b"")
        result = wake_module._validate_model_paths([str(m)], tmp_path)
        assert result == [str(m)]

    def test_resolves_relative_to_models_dir(self, tmp_path):
        m = tmp_path / "models" / "m.onnx"
        m.parent.mkdir()
        m.write_bytes(b"")
        result = wake_module._validate_model_paths(["m.onnx"], tmp_path)
        assert result == [str(m)]

    def test_resolves_bare_name_relative_to_models_dir(self, tmp_path):
        m = tmp_path / "models" / "m.onnx"
        m.parent.mkdir()
        m.write_bytes(b"")
        result = wake_module._validate_model_paths(["m"], tmp_path)
        assert result == [str(m)]

    def test_existing_non_onnx_file_raises(self, tmp_path):
        m = tmp_path / "not_a_model.txt"
        m.write_bytes(b"")
        with pytest.raises(SherpaError):
            wake_module._validate_model_paths([str(m)], tmp_path)

    def test_missing_model_raises(self, tmp_path):
        with pytest.raises(SherpaError):
            wake_module._validate_model_paths([str(tmp_path / "no.onnx")], tmp_path)

    def test_multiple_paths(self, tmp_path):
        a = tmp_path / "a.onnx"
        b = tmp_path / "b.onnx"
        a.write_bytes(b"")
        b.write_bytes(b"")
        result = wake_module._validate_model_paths([str(a), str(b)], tmp_path)
        assert result == [str(a), str(b)]


# ---------------------------------------------------------------------------
# _validate_runtime_args
# ---------------------------------------------------------------------------

class TestValidateRuntimeArgs:
    def _args(self, **kwargs):
        values = {
            "threshold": 0.5,
            "debounce": 2.0,
            "chunk_size": 2.0,
            "wav": None,
        }
        values.update(kwargs)
        return SimpleNamespace(**values)

    def test_valid_args(self):
        wake_module._validate_runtime_args(self._args())

    def test_threshold_below_0_raises(self):
        with pytest.raises(SherpaError):
            wake_module._validate_runtime_args(self._args(threshold=-0.1))

    def test_threshold_above_1_raises(self):
        with pytest.raises(SherpaError):
            wake_module._validate_runtime_args(self._args(threshold=1.1))

    def test_negative_debounce_raises(self):
        with pytest.raises(SherpaError):
            wake_module._validate_runtime_args(self._args(debounce=-0.1))

    def test_nonpositive_chunk_size_raises(self):
        with pytest.raises(SherpaError):
            wake_module._validate_runtime_args(self._args(chunk_size=0.0))

    def test_missing_wav_raises(self, tmp_path):
        with pytest.raises(SherpaError):
            wake_module._validate_runtime_args(self._args(wav=str(tmp_path / "missing.wav")))


# ---------------------------------------------------------------------------
# WakeConfig
# ---------------------------------------------------------------------------

class TestWakeConfig:
    def test_defaults(self):
        cfg = WakeConfig()
        assert cfg.model_paths == []
        assert cfg.threshold == 0.5
        assert cfg.debounce == 2.0
        assert cfg.chunk_size == 2.0
        assert cfg.wav == ""

    def test_custom_values(self):
        cfg = WakeConfig(
            model_paths=["a.onnx", "b.onnx"],
            threshold=0.7,
            debounce=1.0,
        )
        assert cfg.model_paths == ["a.onnx", "b.onnx"]
        assert cfg.threshold == 0.7
        assert cfg.debounce == 1.0


# ---------------------------------------------------------------------------
# model loading and WAV scanning
# ---------------------------------------------------------------------------

class TestLoadModel:
    def test_load_model_wraps_dependency_error(self):
        WakeWordModel = MagicMock(side_effect=ValueError("bad model"))
        with patch.object(wake_module, "_require_livekit_wakeword", return_value=WakeWordModel):
            with pytest.raises(SherpaError):
                wake_module._load_model(["bad.onnx"])


class TestRunWav:
    def _scored(self, path, data, rate=16000):
        """Run *data* through run_wav and return the chunks the model got."""
        sf.write(path, data, rate)
        model = MagicMock()
        model.predict.return_value = {"hey": 0.1}
        wake_module.run_wav(model, WakeConfig(model_paths=["m.onnx"], wav=str(path), chunk_size=2.0))
        return [c.args[0] for c in model.predict.call_args_list]

    def test_short_wav_is_padded_and_scored(self, tmp_path):
        chunks = self._scored(tmp_path / "a.wav", np.ones(100, np.float32))
        assert [(c.dtype, len(c)) for c in chunks] == [(np.int16, 32000)]

    def test_all_channels_are_heard_at_any_rate(self, tmp_path, capsys):
        """Only the first channel was used, with linear interpolation."""
        voice = np.sin(np.arange(44100) * 0.05)
        [chunk] = self._scored(
            tmp_path / "a.wav", np.column_stack([np.zeros_like(voice), voice]), 44100)
        assert np.abs(chunk[:16000]).max() > 0.4 * 32767
        assert not chunk[16100:].any()
        assert "2 channels" in capsys.readouterr().out

    @pytest.mark.parametrize("content, message", [
        (b"not audio", "Cannot read audio file"), (None, "Audio file is empty")])
    def test_unusable_file_is_an_error(self, tmp_path, capsys, content, message):
        path = tmp_path / "a.wav"
        if content is None:
            sf.write(path, np.zeros(0, np.float32), 16000)
        else:
            path.write_bytes(content)
        model = MagicMock()
        with pytest.raises(AudioError, match=message):
            wake_module.run_wav(model, WakeConfig(model_paths=["m.onnx"], wav=str(path)))
        model.predict.assert_not_called()
        assert capsys.readouterr().err.count(message) == 1


# ---------------------------------------------------------------------------
# main dispatch
# ---------------------------------------------------------------------------

class TestMain:
    def _mock_model(self, scores: dict[str, float] | None = None):
        m = MagicMock()
        m.predict.return_value = scores or {"hey_livekit": 0.1}
        return m

    def test_main_dispatches_to_run_mic(self, tmp_path):
        m_file = tmp_path / "m.onnx"
        m_file.write_bytes(b"")
        with patch("sys.argv", [
            "sherox.wake", "--mic", "--model", str(m_file)
        ]), \
        patch.object(wake_module, "_load_model", return_value=self._mock_model()), \
        patch.object(wake_module, "run_mic") as mock_mic:
            wake_module.main()
        mock_mic.assert_called_once()

    def test_main_dispatches_to_run_wav(self, tmp_path):
        m_file = tmp_path / "m.onnx"
        m_file.write_bytes(b"")
        wav = tmp_path / "a.wav"
        wav.write_bytes(b"")
        with patch("sys.argv", [
            "sherox.wake", "--wav", str(wav), "--model", str(m_file)
        ]), \
        patch.object(wake_module, "_load_model", return_value=self._mock_model()), \
        patch.object(wake_module, "run_wav") as mock_wav:
            wake_module.main()
        mock_wav.assert_called_once()
