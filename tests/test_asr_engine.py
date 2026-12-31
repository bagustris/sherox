import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import sherox.asr_engine as asr_engine
from sherox import ConfigError
from sherox.config import Config


# ---------------------------------------------------------------------------
# _find
# ---------------------------------------------------------------------------

class TestFind:
    def test_finds_matching_file(self, tmp_path):
        f = tmp_path / "encoder.onnx"
        f.touch()
        assert asr_engine._find(tmp_path, "encoder*.onnx") == str(f)

    def test_raises_file_not_found_when_no_match(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="encoder"):
            asr_engine._find(tmp_path, "encoder*.onnx")

    def test_returns_first_match_when_multiple(self, tmp_path):
        (tmp_path / "encoder1.onnx").touch()
        (tmp_path / "encoder2.onnx").touch()
        result = asr_engine._find(tmp_path, "encoder*.onnx")
        assert "encoder1.onnx" in result

    def test_error_message_includes_pattern(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="joiner\\*.onnx"):
            asr_engine._find(tmp_path, "joiner*.onnx")


# ---------------------------------------------------------------------------
# build_vad
# ---------------------------------------------------------------------------

class TestBuildVad:
    def test_raises_when_vad_model_is_empty(self):
        cfg = Config(vad_model="", vad_type="silero")
        with pytest.raises(ValueError, match="cfg.vad_model"):
            asr_engine.build_vad(cfg)

    def test_builds_silero_vad_when_model_provided(self, tmp_path):
        vad_path = tmp_path / "silero_vad.onnx"
        vad_path.touch()
        cfg = Config(vad_model=str(vad_path), vad_type="silero", sample_rate=16000,
                     num_threads=2, vad_threshold=0.5, vad_min_silence_duration=0.5,
                     vad_min_speech_duration=0.25)

        mock_vad = MagicMock()
        with patch("sherox.asr_engine.sherpa_onnx.VadModelConfig"), \
             patch("sherox.asr_engine.sherpa_onnx.SileroVadModelConfig"), \
             patch("sherox.asr_engine.sherpa_onnx.VoiceActivityDetector", return_value=mock_vad):
            result = asr_engine.build_vad(cfg)

        assert result is mock_vad

    def test_builds_ten_vad_when_vad_type_is_ten_vad(self, tmp_path):
        vad_path = tmp_path / "ten-vad.int8.onnx"
        vad_path.touch()
        cfg = Config(vad_model=str(vad_path), vad_type="ten-vad", sample_rate=16000,
                     num_threads=2, vad_threshold=0.5, vad_min_silence_duration=0.5,
                     vad_min_speech_duration=0.25)

        mock_vad = MagicMock()
        with patch("sherox.asr_engine.sherpa_onnx.VadModelConfig"), \
             patch("sherox.asr_engine.sherpa_onnx.TenVadModelConfig") as mock_ten, \
             patch("sherox.asr_engine.sherpa_onnx.VoiceActivityDetector", return_value=mock_vad):
            result = asr_engine.build_vad(cfg)

        mock_ten.assert_called_once()
        assert result is mock_vad

    def test_silero_vad_uses_silero_config(self, tmp_path):
        vad_path = tmp_path / "silero_vad.onnx"
        vad_path.touch()
        cfg = Config(vad_model=str(vad_path), vad_type="silero", sample_rate=16000,
                     num_threads=2, vad_threshold=0.5)

        with patch("sherox.asr_engine.sherpa_onnx.VadModelConfig"), \
             patch("sherox.asr_engine.sherpa_onnx.SileroVadModelConfig") as mock_silero, \
             patch("sherox.asr_engine.sherpa_onnx.TenVadModelConfig") as mock_ten, \
             patch("sherox.asr_engine.sherpa_onnx.VoiceActivityDetector"):
            asr_engine.build_vad(cfg)

        mock_silero.assert_called_once()
        mock_ten.assert_not_called()

    def test_ten_vad_does_not_use_silero_config(self, tmp_path):
        vad_path = tmp_path / "ten-vad.int8.onnx"
        vad_path.touch()
        cfg = Config(vad_model=str(vad_path), vad_type="ten-vad", sample_rate=16000,
                     num_threads=2, vad_threshold=0.5)

        with patch("sherox.asr_engine.sherpa_onnx.VadModelConfig"), \
             patch("sherox.asr_engine.sherpa_onnx.SileroVadModelConfig") as mock_silero, \
             patch("sherox.asr_engine.sherpa_onnx.TenVadModelConfig") as mock_ten, \
             patch("sherox.asr_engine.sherpa_onnx.VoiceActivityDetector"):
            asr_engine.build_vad(cfg)

        mock_ten.assert_called_once()
        mock_silero.assert_not_called()

    def test_vad_error_message_includes_vad_model_hint(self):
        cfg = Config(vad_model="", vad_type="silero")
        with pytest.raises(ValueError, match="cfg.vad_model"):
            asr_engine.build_vad(cfg)

    def test_raises_for_unknown_vad_type(self, tmp_path):
        vad_path = tmp_path / "vad.onnx"
        vad_path.touch()
        cfg = Config(vad_model=str(vad_path), vad_type="unknown-vad")
        with pytest.raises(ValueError, match="Unknown vad_type"):
            asr_engine.build_vad(cfg)

    def test_vad_config_receives_correct_sample_rate(self, tmp_path):
        vad_path = tmp_path / "vad.onnx"
        vad_path.touch()
        cfg = Config(vad_model=str(vad_path), vad_type="silero", sample_rate=16000,
                     num_threads=4, vad_threshold=0.6)

        captured = {}

        def capture_vad_config(silero_vad, sample_rate, num_threads):
            captured["sample_rate"] = sample_rate
            return MagicMock()

        with patch("sherox.asr_engine.sherpa_onnx.SileroVadModelConfig"), \
             patch("sherox.asr_engine.sherpa_onnx.VadModelConfig",
                   side_effect=capture_vad_config), \
             patch("sherox.asr_engine.sherpa_onnx.VoiceActivityDetector"):
            asr_engine.build_vad(cfg)

        assert captured["sample_rate"] == 16000

    def test_other_sample_rate_is_an_error(self):
        """The VAD itself ends the process: "Expected sample rate 16000. Given: 48000"."""
        with pytest.raises(ConfigError, match="needs a sample rate of 16000 Hz, got 48000"):
            asr_engine.build_vad(Config(vad_model="vad.onnx", sample_rate=48000))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _touch_files(directory: Path, *names: str) -> None:
    for name in names:
        (directory / name).touch()


# ---------------------------------------------------------------------------
# build_recognizer  (online / streaming)
# ---------------------------------------------------------------------------

class TestBuildRecognizer:
    def test_default_routes_to_transducer(self, tmp_path):
        _touch_files(tmp_path, "tokens.txt", "encoder.onnx", "decoder.onnx", "joiner.onnx")
        cfg = Config(model_dir=str(tmp_path), model_type="")

        mock_rec = MagicMock()
        with patch("sherox.asr_engine.sherpa_onnx.OnlineRecognizer") as mock_cls:
            mock_cls.from_transducer.return_value = mock_rec
            result = asr_engine.build_recognizer(cfg)

        mock_cls.from_transducer.assert_called_once()
        assert result is mock_rec

    def test_transducer_passes_model_type(self, tmp_path):
        _touch_files(tmp_path, "tokens.txt", "encoder.onnx", "decoder.onnx", "joiner.onnx")
        cfg = Config(model_dir=str(tmp_path), model_type="zipformer2")

        with patch("sherox.asr_engine.sherpa_onnx.OnlineRecognizer") as mock_cls:
            mock_cls.from_transducer.return_value = MagicMock()
            asr_engine.build_recognizer(cfg)

        _, kwargs = mock_cls.from_transducer.call_args
        assert kwargs["model_type"] == "zipformer2"

    def test_paraformer_route(self, tmp_path):
        _touch_files(tmp_path, "tokens.txt", "encoder.onnx", "decoder.onnx")
        cfg = Config(model_dir=str(tmp_path), model_type="paraformer")

        with patch("sherox.asr_engine.sherpa_onnx.OnlineRecognizer") as mock_cls:
            mock_cls.from_paraformer.return_value = MagicMock()
            asr_engine.build_recognizer(cfg)

        mock_cls.from_paraformer.assert_called_once()

    def test_wenet_ctc_route(self, tmp_path):
        _touch_files(tmp_path, "tokens.txt", "model.onnx")
        cfg = Config(model_dir=str(tmp_path), model_type="wenet_ctc")

        with patch("sherox.asr_engine.sherpa_onnx.OnlineRecognizer") as mock_cls:
            mock_cls.from_wenet_ctc.return_value = MagicMock()
            asr_engine.build_recognizer(cfg)

        mock_cls.from_wenet_ctc.assert_called_once()

    def test_zipformer2_ctc_route(self, tmp_path):
        _touch_files(tmp_path, "tokens.txt", "model.onnx")
        cfg = Config(model_dir=str(tmp_path), model_type="zipformer2_ctc")

        with patch("sherox.asr_engine.sherpa_onnx.OnlineRecognizer") as mock_cls:
            mock_cls.from_zipformer2_ctc.return_value = MagicMock()
            asr_engine.build_recognizer(cfg)

        mock_cls.from_zipformer2_ctc.assert_called_once()

    def test_ctc_route(self, tmp_path):
        _touch_files(tmp_path, "tokens.txt", "model.onnx")
        cfg = Config(model_dir=str(tmp_path), model_type="ctc")

        with patch("sherox.asr_engine.sherpa_onnx.OnlineRecognizer") as mock_cls:
            mock_cls.from_ctc.return_value = MagicMock()
            asr_engine.build_recognizer(cfg)

        mock_cls.from_ctc.assert_called_once()

    def test_model_type_is_lowercased(self, tmp_path):
        _touch_files(tmp_path, "tokens.txt", "model.onnx")
        cfg = Config(model_dir=str(tmp_path), model_type="CTC")

        with patch("sherox.asr_engine.sherpa_onnx.OnlineRecognizer") as mock_cls:
            mock_cls.from_ctc.return_value = MagicMock()
            asr_engine.build_recognizer(cfg)

        mock_cls.from_ctc.assert_called_once()


# ---------------------------------------------------------------------------
# build_offline_recognizer
# ---------------------------------------------------------------------------

class TestBuildOfflineRecognizer:
    def test_default_routes_to_transducer(self, tmp_path):
        _touch_files(tmp_path, "tokens.txt", "encoder.onnx", "decoder.onnx", "joiner.onnx")
        cfg = Config(model_dir=str(tmp_path), model_type="")

        with patch("sherox.asr_engine.sherpa_onnx.OfflineRecognizer") as mock_cls:
            mock_cls.from_transducer.return_value = MagicMock()
            asr_engine.build_offline_recognizer(cfg)

        mock_cls.from_transducer.assert_called_once()

    def test_haas_ja_maps_to_nemo_transducer_with_archive_layout(self, tmp_path):
        # File names as shipped in sherpa-onnx-nemo-haas-ja-v1.0-int8.tar.bz2
        _touch_files(
            tmp_path, "tokens.txt", "bpe.vocab", "encoder.int8.onnx",
            "decoder.int8.onnx", "joiner.int8.onnx",
        )
        cfg = Config(model_dir=str(tmp_path), model_type="haas-ja")

        with patch("sherox.asr_engine.sherpa_onnx.OfflineRecognizer") as mock_cls:
            mock_cls.from_transducer.return_value = MagicMock()
            asr_engine.build_offline_recognizer(cfg)

        _, kwargs = mock_cls.from_transducer.call_args
        assert kwargs["model_type"] == "nemo_transducer"
        assert kwargs["encoder"].endswith("encoder.int8.onnx")
        assert kwargs["decoder"].endswith("decoder.int8.onnx")
        assert kwargs["joiner"].endswith("joiner.int8.onnx")
        assert kwargs["tokens"].endswith("tokens.txt")
        assert cfg.model_type == "haas-ja"

    def test_whisper_route(self, tmp_path):
        _touch_files(tmp_path, "tokens.txt", "encoder.onnx", "decoder.onnx")
        cfg = Config(model_dir=str(tmp_path), model_type="whisper", language="en")

        with patch("sherox.asr_engine.sherpa_onnx.OfflineRecognizer") as mock_cls:
            mock_cls.from_whisper.return_value = MagicMock()
            asr_engine.build_offline_recognizer(cfg)

        mock_cls.from_whisper.assert_called_once()

    def test_whisper_passes_language(self, tmp_path):
        _touch_files(tmp_path, "tokens.txt", "encoder.onnx", "decoder.onnx")
        cfg = Config(model_dir=str(tmp_path), model_type="whisper", language="zh")

        with patch("sherox.asr_engine.sherpa_onnx.OfflineRecognizer") as mock_cls:
            mock_cls.from_whisper.return_value = MagicMock()
            asr_engine.build_offline_recognizer(cfg)

        _, kwargs = mock_cls.from_whisper.call_args
        assert kwargs["language"] == "zh"

    def test_paraformer_route(self, tmp_path):
        _touch_files(tmp_path, "tokens.txt", "model.onnx")
        cfg = Config(model_dir=str(tmp_path), model_type="paraformer")

        with patch("sherox.asr_engine.sherpa_onnx.OfflineRecognizer") as mock_cls:
            mock_cls.from_paraformer.return_value = MagicMock()
            asr_engine.build_offline_recognizer(cfg)

        mock_cls.from_paraformer.assert_called_once()

    def test_ctc_route(self, tmp_path):
        _touch_files(tmp_path, "tokens.txt", "model.onnx")
        cfg = Config(model_dir=str(tmp_path), model_type="ctc")

        with patch("sherox.asr_engine.sherpa_onnx.OfflineRecognizer") as mock_cls:
            mock_cls.from_wenet_ctc.return_value = MagicMock()
            asr_engine.build_offline_recognizer(cfg)

        mock_cls.from_wenet_ctc.assert_called_once()

    def test_nemo_ctc_route(self, tmp_path):
        _touch_files(tmp_path, "tokens.txt", "model.onnx")
        cfg = Config(model_dir=str(tmp_path), model_type="nemo_ctc")

        with patch("sherox.asr_engine.sherpa_onnx.OfflineRecognizer") as mock_cls:
            mock_cls.from_nemo_ctc.return_value = MagicMock()
            asr_engine.build_offline_recognizer(cfg)

        mock_cls.from_nemo_ctc.assert_called_once()

    def test_sense_voice_route(self, tmp_path):
        _touch_files(tmp_path, "tokens.txt", "model.onnx")
        cfg = Config(model_dir=str(tmp_path), model_type="sense_voice")

        with patch("sherox.asr_engine.sherpa_onnx.OfflineRecognizer") as mock_cls:
            mock_cls.from_sense_voice.return_value = MagicMock()
            asr_engine.build_offline_recognizer(cfg)

        mock_cls.from_sense_voice.assert_called_once()

    def test_moonshine_route(self, tmp_path):
        _touch_files(tmp_path, "tokens.txt", "preprocess.onnx", "encode.onnx",
                     "uncached_decoder.onnx", "cached_decoder.onnx")
        cfg = Config(model_dir=str(tmp_path), model_type="moonshine")

        with patch("sherox.asr_engine.sherpa_onnx.OfflineRecognizer") as mock_cls:
            mock_cls.from_moonshine.return_value = MagicMock()
            asr_engine.build_offline_recognizer(cfg)

        mock_cls.from_moonshine.assert_called_once()

    def test_fire_red_asr_route(self, tmp_path):
        _touch_files(tmp_path, "tokens.txt", "encoder.onnx", "decoder.onnx")
        cfg = Config(model_dir=str(tmp_path), model_type="fire_red_asr")

        with patch("sherox.asr_engine.sherpa_onnx.OfflineRecognizer") as mock_cls:
            mock_cls.from_fire_red_asr.return_value = MagicMock()
            asr_engine.build_offline_recognizer(cfg)

        mock_cls.from_fire_red_asr.assert_called_once()

    def test_model_type_is_lowercased(self, tmp_path):
        _touch_files(tmp_path, "tokens.txt", "encoder.onnx", "decoder.onnx")
        cfg = Config(model_dir=str(tmp_path), model_type="WHISPER", language="en")

        with patch("sherox.asr_engine.sherpa_onnx.OfflineRecognizer") as mock_cls:
            mock_cls.from_whisper.return_value = MagicMock()
            asr_engine.build_offline_recognizer(cfg)

        mock_cls.from_whisper.assert_called_once()

    def test_cohere_transcribe_route(self, tmp_path):
        _touch_files(tmp_path, "tokens.txt", "encoder.onnx", "decoder.onnx")
        cfg = Config(model_dir=str(tmp_path), model_type="cohere_transcribe")

        with patch("sherox.asr_engine.sherpa_onnx.OfflineRecognizer") as mock_cls:
            mock_cls.from_cohere_transcribe.return_value = MagicMock()
            asr_engine.build_offline_recognizer(cfg)

        mock_cls.from_cohere_transcribe.assert_called_once()


# ---------------------------------------------------------------------------
# _require_sherpa_onnx — success path (re-import)
# ---------------------------------------------------------------------------

class TestRequireSherpaOnnx:
    def test_reimports_when_global_is_none(self):
        import sherox.asr_engine as engine_module

        fake_sherpa = MagicMock()
        original = engine_module.sherpa_onnx
        try:
            engine_module.sherpa_onnx = None
            with patch.dict("sys.modules", {"sherpa_onnx": fake_sherpa}):
                result = engine_module._require_sherpa_onnx()
            assert result is fake_sherpa
        finally:
            engine_module.sherpa_onnx = original

    def test_reimports_when_global_is_missing_proxy(self):
        import sherox.asr_engine as engine_module

        fake_sherpa = MagicMock()
        original = engine_module.sherpa_onnx
        try:
            engine_module.sherpa_onnx = engine_module._MissingSherpaOnnxProxy()
            with patch.dict("sys.modules", {"sherpa_onnx": fake_sherpa}):
                result = engine_module._require_sherpa_onnx()
            assert result is fake_sherpa
        finally:
            engine_module.sherpa_onnx = original

    def test_returns_existing_when_already_loaded(self):
        import sherox.asr_engine as engine_module

        existing = MagicMock()
        original = engine_module.sherpa_onnx
        try:
            engine_module.sherpa_onnx = existing
            result = engine_module._require_sherpa_onnx()
            assert result is existing
        finally:
            engine_module.sherpa_onnx = original

    def test_raises_runtime_error_when_import_fails(self):
        import sherox.asr_engine as engine_module

        original = engine_module.sherpa_onnx
        try:
            engine_module.sherpa_onnx = None
            # Mock the import to raise ImportError
            with patch("builtins.__import__", side_effect=ImportError("No module named 'sherpa_onnx'")):
                with pytest.raises(RuntimeError, match="sherpa-onnx"):
                    engine_module._require_sherpa_onnx()
        finally:
            engine_module.sherpa_onnx = original


# ---------------------------------------------------------------------------
# _MissingSherpaSymbol and _MissingSherpaOnnxProxy
# ---------------------------------------------------------------------------

class TestMissingSherpaProxy:
    def test_missing_symbol_raises_runtime_error_on_call(self):
        import sherox.asr_engine as engine_module
        symbol = engine_module._MissingSherpaSymbol()
        with pytest.raises(RuntimeError, match="sherpa-onnx"):
            symbol()

    def test_missing_symbol_returns_self_for_non_dunder_attrs(self):
        import sherox.asr_engine as engine_module
        symbol = engine_module._MissingSherpaSymbol()
        result = symbol.some_attr
        assert result is symbol

    def test_missing_symbol_raises_attribute_error_for_dunder(self):
        import sherox.asr_engine as engine_module
        symbol = engine_module._MissingSherpaSymbol()
        with pytest.raises(AttributeError, match="__some_dunder__"):
            symbol.__some_dunder__

    def test_missing_proxy_raises_runtime_error_on_unknown_attr(self):
        import sherox.asr_engine as engine_module
        proxy = engine_module._MissingSherpaOnnxProxy()
        with pytest.raises(RuntimeError, match="sherpa-onnx"):
            proxy.unknown_attr


# ---------------------------------------------------------------------------
# build_diarization
# ---------------------------------------------------------------------------

class TestBuildDiarization:
    def test_raises_when_seg_model_missing(self):
        cfg = Config(diarization_seg_model="", diarization_emb_model="some.onnx")
        with pytest.raises(ValueError, match="diarization_seg_model"):
            asr_engine.build_diarization(cfg)

    def test_raises_when_emb_model_missing(self):
        cfg = Config(diarization_seg_model="some.onnx", diarization_emb_model="")
        with pytest.raises(ValueError, match="diarization_seg_model"):
            asr_engine.build_diarization(cfg)

    def test_builds_diarization_with_valid_config(self):
        cfg = Config(
            diarization_seg_model="seg.onnx",
            diarization_emb_model="emb.onnx",
            num_threads=2,
            diarization_num_speakers=-1,
            diarization_cluster_threshold=0.5,
        )
        mock_diarizer = MagicMock()
        mock_sherpa = MagicMock()
        mock_config = MagicMock()
        mock_config.validate.return_value = True
        mock_sherpa.OfflineSpeakerDiarizationConfig.return_value = mock_config
        mock_sherpa.OfflineSpeakerDiarization.return_value = mock_diarizer

        with patch.object(asr_engine, "sherpa_onnx", mock_sherpa):
            result = asr_engine.build_diarization(cfg)

        assert result is mock_diarizer

    def test_raises_runtime_error_when_config_invalid(self):
        cfg = Config(
            diarization_seg_model="seg.onnx",
            diarization_emb_model="emb.onnx",
            num_threads=2,
        )
        mock_sherpa = MagicMock()
        mock_config = MagicMock()
        mock_config.validate.return_value = False
        mock_sherpa.OfflineSpeakerDiarizationConfig.return_value = mock_config

        with patch.object(asr_engine, "sherpa_onnx", mock_sherpa), \
             pytest.raises(RuntimeError, match="invalid"):
            asr_engine.build_diarization(cfg)


# ---------------------------------------------------------------------------
# transcribe_buffer
# ---------------------------------------------------------------------------

class TestBuildPunctuation:
    def test_passes_the_model_file_of_the_directory(self, tmp_path):
        (tmp_path / "tokens.json").touch()
        model = tmp_path / "model.int8.onnx"
        model.touch()
        with patch.object(asr_engine, "_require_sherpa_onnx") as sherpa:
            asr_engine.build_punctuation(Config(punct_model=str(tmp_path)))
        config = sherpa.return_value.OfflinePunctuationModelConfig
        config.assert_called_once_with(ct_transformer=str(model))


class TestTranscribeBuffer:
    @pytest.mark.parametrize("seconds, texts", [(5, [" part 1"]), (70, [" part 1", "", " part 3"])])
    def test_whisper_gets_long_audio_in_pieces(self, seconds, texts):
        """Whisper ignores what comes after 30 s, so the rest of the text was lost."""
        pieces = []

        def decode(stream):
            piece = stream.accept_waveform.call_args.args[1]
            pieces.append(len(piece) / 16000)
            stream.result = MagicMock(
                text=texts[len(pieces) - 1], tokens=["x"], timestamps=[0.5], durations=[0.1])

        recognizer = MagicMock()
        recognizer.create_stream.side_effect = MagicMock
        recognizer.decode_stream.side_effect = decode
        with patch.object(asr_engine, "build_offline_recognizer", return_value=recognizer):
            out = asr_engine.transcribe_buffer(
                Config(offline=True), np.ones(seconds * 16000, np.float32), 16000)
        assert sum(pieces) == seconds and max(pieces) < 30
        assert out.text == (" part 1" if len(texts) == 1 else "part 1 part 3")
        assert out.tokens == ["x"] * len(texts)
        starts = [sum(pieces[:i]) for i in range(len(pieces))]
        assert out.timestamps == pytest.approx([start + 0.5 for start in starts])
        assert out.durations == [0.1] * len(texts)
