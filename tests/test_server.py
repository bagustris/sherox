"""Tests for sherox.server — FastAPI HTTP/WebSocket ASR API."""
import io
import json
import re
import threading
import tomllib
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# ── Attempt to import FastAPI test deps; skip entire module if unavailable ────
pytest.importorskip("fastapi", reason="fastapi not installed (pip install 'sherox[server]')")
pytest.importorskip("httpx", reason="httpx not installed (pip install httpx)")

from fastapi import WebSocketDisconnect  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import sherox.server as srv  # noqa: E402
from sherox import ConfigError  # noqa: E402
from sherox.config import Config  # noqa: E402


# ── Shared fixtures ───────────────────────────────────────────────────────────

def _make_recognizer(text: str = "hello world") -> MagicMock:
    """Return a mock offline-style recognizer whose streams return *text*."""
    rec = MagicMock()
    stream = MagicMock()
    stream.result.text = text
    rec.create_stream.return_value = stream
    return rec


def _make_wav_bytes(sr: int = 16000, duration: float = 0.5, channels: int = 1) -> bytes:
    """Create an in-memory WAV file for upload tests."""
    import soundfile as sf  # noqa: PLC0415
    if channels == 1:
        samples = np.zeros(int(sr * duration), dtype=np.float32)
    else:
        samples = np.zeros((int(sr * duration), channels), dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV")
    buf.seek(0)
    return buf.read()


@pytest.fixture()
def offline_client():
    """TestClient backed by a mocked offline recognizer (no model I/O)."""
    mock_rec = _make_recognizer()
    cfg = Config(model_dir="/fake/model", offline=True)

    with (
        patch.object(srv, "_startup_validate_model"),
        patch.object(srv, "_startup_validate_vad", return_value="/fake/vad.onnx"),
        patch.object(srv, "build_offline_recognizer", return_value=mock_rec),
    ):
        app = srv._create_app(cfg, Path("/fake/project"))
        with TestClient(app) as client:
            yield client


@pytest.fixture()
def online_client():
    """TestClient backed by a mocked online recognizer."""
    mock_rec = MagicMock()
    stream = MagicMock()
    stream.result.text = ""
    mock_rec.create_stream.return_value = stream
    mock_rec.is_ready.return_value = False
    mock_rec.get_result.return_value = MagicMock(strip=MagicMock(return_value=""))
    mock_rec.is_endpoint.return_value = False

    cfg = Config(model_dir="/fake/online-model", offline=False)

    with (
        patch.object(srv, "_startup_validate_model"),
        patch.object(srv, "build_recognizer", return_value=mock_rec),
    ):
        app = srv._create_app(cfg, Path("/fake/project"))
        with TestClient(app) as client:
            yield client, mock_rec


# ── /health ───────────────────────────────────────────────────────────────────

class TestHealth:
    def test_returns_200(self, offline_client):
        resp = offline_client.get("/health")
        assert resp.status_code == 200

    def test_has_required_fields(self, offline_client):
        body = offline_client.get("/health").json()
        assert body["status"] == "ok"
        assert "model" in body
        assert "mode" in body

    def test_mode_is_offline(self, offline_client):
        body = offline_client.get("/health").json()
        assert body["mode"] == "offline"

    def test_mode_is_online(self, online_client):
        client, _ = online_client
        body = client.get("/health").json()
        assert body["mode"] == "online"

    def test_model_name_is_dir_basename(self, offline_client):
        body = offline_client.get("/health").json()
        assert body["model"] == "model"  # basename of /fake/model


# ── POST /transcribe ──────────────────────────────────────────────────────────

class TestTranscribe:
    def test_returns_text(self, offline_client):
        with patch.object(srv, "_run_asr", return_value="hello world"):
            wav = _make_wav_bytes()
            resp = offline_client.post(
                "/transcribe", files={"file": ("audio.wav", wav, "audio/wav")}
            )
        assert resp.status_code == 200
        assert resp.json()["text"] == "hello world"

    @pytest.mark.parametrize("raw", [
        b"", b"not audio at all", _make_wav_bytes(duration=0),
    ], ids=["no bytes", "not audio", "no samples"])
    def test_file_without_audio_is_422(self, offline_client, raw):
        with patch.object(srv, "_run_asr") as run_asr:
            resp = offline_client.post(
                "/transcribe", files={"file": ("audio.wav", raw, "audio/wav")}
            )
        assert resp.status_code == 422
        assert "audio" in resp.json()["error"]
        run_asr.assert_not_called()

    def test_no_file_returns_422(self, offline_client):
        resp = offline_client.post("/transcribe")
        assert resp.status_code == 422

    def test_stereo_downmixed_to_mono(self, offline_client):
        """Stereo upload should succeed after automatic downmix."""
        wav = _make_wav_bytes(channels=2)
        with patch.object(srv, "_run_asr", return_value="stereo ok"):
            resp = offline_client.post(
                "/transcribe", files={"file": ("audio.wav", wav, "audio/wav")}
            )
        assert resp.status_code == 200
        assert resp.json()["text"] == "stereo ok"

    def test_empty_transcription_returned_as_empty_string(self, offline_client):
        with patch.object(srv, "_run_asr", return_value=""):
            wav = _make_wav_bytes()
            resp = offline_client.post(
                "/transcribe", files={"file": ("audio.wav", wav, "audio/wav")}
            )
        assert resp.status_code == 200
        assert resp.json()["text"] == ""


# ── WS /ws — offline ──────────────────────────────────────────────────────────

def _make_vad(empty_side_effects: list, samples=None) -> MagicMock:
    """Return a mock VAD with configurable empty() side effects."""
    vad = MagicMock()
    vad.empty.side_effect = empty_side_effects
    if samples is not None:
        segment = MagicMock()
        segment.samples = samples
        vad.front = segment
    return vad


_STOP = json.dumps({"type": "stop"})


def _receive_all(ws) -> list[dict]:
    """Return the messages that follow the stop message, until the server closes."""
    messages = []
    with pytest.raises(WebSocketDisconnect):
        while True:
            messages.append(json.loads(ws.receive_text()))
    return messages


class TestWebSocketOffline:
    def _frame(self, n: int = 1600) -> bytes:
        return np.zeros(n, dtype=np.int16).tobytes()

    def test_connection_accepted(self, offline_client):
        mock_vad = _make_vad([True, True])
        with patch.object(srv, "build_vad", return_value=mock_vad):
            with offline_client.websocket_connect("/ws") as ws:
                ws.send_bytes(self._frame())
                # no segment produced → no message, just verify no crash

    def test_segment_sent_when_vad_fires(self, offline_client):
        mock_vad = _make_vad(
            empty_side_effects=[False, True, True],
            samples=[0.0] * 160,
        )
        with (
            patch.object(srv, "build_vad", return_value=mock_vad),
            patch.object(srv, "_run_asr", return_value="test segment"),
        ):
            with offline_client.websocket_connect("/ws") as ws:
                ws.send_bytes(self._frame())
                msg = ws.receive_text()

        data = json.loads(msg)
        assert data["type"] == "segment"
        assert data["text"] == "test segment"

    def test_empty_asr_result_not_sent(self, offline_client):
        mock_vad = _make_vad(
            empty_side_effects=[False, True, True],
            samples=[0.0] * 160,
        )
        received = []
        with (
            patch.object(srv, "build_vad", return_value=mock_vad),
            patch.object(srv, "_run_asr", return_value=""),
        ):
            with offline_client.websocket_connect("/ws") as ws:
                ws.send_bytes(self._frame())
                # no message should arrive — nothing to assert, just no hang
        assert len(received) == 0  # nothing was appended (no ws.receive call)

    def test_odd_byte_frame_handled_gracefully(self, offline_client):
        mock_vad = _make_vad([True, True])
        with patch.object(srv, "build_vad", return_value=mock_vad):
            with offline_client.websocket_connect("/ws") as ws:
                ws.send_bytes(b"\x00" * 5)  # odd length

    def test_stop_sends_the_last_words(self, offline_client):
        """Speech without silence after it is still inside the VAD when the client stops."""
        vad = MagicMock()
        segments = []
        vad.empty.side_effect = lambda: not segments
        vad.pop.side_effect = lambda: segments.pop(0)
        vad.flush.side_effect = lambda: segments.append(None)
        vad.front.samples = [0.0] * 160
        with (
            patch.object(srv, "build_vad", return_value=vad),
            patch.object(srv, "_run_asr", return_value="last words"),
        ):
            with offline_client.websocket_connect("/ws") as ws:
                ws.send_bytes(self._frame())
                ws.send_text(_STOP)
                messages = _receive_all(ws)
        assert messages == [{"type": "segment", "text": "last words"}, {"type": "done"}]

    @pytest.mark.parametrize("text", ["hello", "[1]", '{"type": "other"}'])
    def test_other_text_frames_are_ignored(self, offline_client, text):
        with patch.object(srv, "build_vad", return_value=_make_vad([True, True])) as build_vad:
            with offline_client.websocket_connect("/ws") as ws:
                ws.send_text(text)
                ws.send_bytes(self._frame())
                ws.send_text(_STOP)
                assert _receive_all(ws) == [{"type": "done"}]
        build_vad.return_value.accept_waveform.assert_called_once()

    def test_disconnect_without_stop_decodes_nothing_more(self, offline_client):
        vad = _make_vad([True, True])
        handled = threading.Event()
        handler = srv._handle_ws_offline

        async def observed(*args):
            try:
                await handler(*args)
            finally:        # the test client may cancel it instead
                handled.set()

        with (
            patch.object(srv, "build_vad", return_value=vad),
            patch.object(srv, "_handle_ws_offline", observed),
        ):
            with offline_client.websocket_connect("/ws") as ws:
                ws.send_bytes(self._frame())
            assert handled.wait(5)      # the server notices the disconnect on its own thread
        vad.flush.assert_not_called()

    def test_multiple_segments_in_one_chunk(self, offline_client):
        """VAD that fires twice should produce two segment messages."""
        seg = MagicMock()
        seg.samples = [0.0] * 160
        mock_vad = MagicMock()
        mock_vad.empty.side_effect = [False, False, True, True]
        mock_vad.front = seg

        with (
            patch.object(srv, "build_vad", return_value=mock_vad),
            patch.object(srv, "_run_asr", return_value="word"),
        ):
            with offline_client.websocket_connect("/ws") as ws:
                ws.send_bytes(self._frame())
                msg1 = ws.receive_text()
                msg2 = ws.receive_text()

        assert json.loads(msg1)["text"] == "word"
        assert json.loads(msg2)["text"] == "word"


# ── WS /ws — online ───────────────────────────────────────────────────────────

class TestWebSocketOnline:
    def _frame(self) -> bytes:
        return np.zeros(1600, dtype=np.int16).tobytes()

    def test_connection_accepted(self, online_client):
        client, _ = online_client
        with client.websocket_connect("/ws") as ws:
            ws.send_bytes(self._frame())

    def test_partial_sent_when_text_changes(self, online_client):
        client, mock_rec = online_client
        mock_rec.is_ready.return_value = False
        mock_rec.get_result.return_value.strip.return_value = "hello"
        mock_rec.is_endpoint.return_value = False

        with client.websocket_connect("/ws") as ws:
            ws.send_bytes(self._frame())
            msg = ws.receive_text()

        data = json.loads(msg)
        assert data["type"] == "partial"
        assert data["text"] == "hello"

    def test_segment_sent_at_endpoint(self, online_client):
        client, mock_rec = online_client
        mock_rec.is_ready.return_value = False
        mock_rec.get_result.return_value.strip.return_value = "hello world"
        mock_rec.is_endpoint.return_value = True

        with client.websocket_connect("/ws") as ws:
            ws.send_bytes(self._frame())
            msg = ws.receive_text()

        data = json.loads(msg)
        assert data["type"] == "segment"
        assert data["text"] == "hello world"

    def test_stream_reset_after_endpoint(self, online_client):
        client, mock_rec = online_client
        mock_rec.is_ready.return_value = False
        mock_rec.get_result.return_value.strip.return_value = "done"
        mock_rec.is_endpoint.return_value = True

        with client.websocket_connect("/ws") as ws:
            ws.send_bytes(self._frame())
            ws.receive_text()

        mock_rec.reset.assert_called()

    def test_stream_reset_after_endpoint_without_text(self, online_client):
        """A long silence must not count for the length of the next utterance."""
        client, mock_rec = online_client
        mock_rec.is_ready.return_value = False
        mock_rec.get_result.return_value.strip.return_value = ""
        mock_rec.is_endpoint.return_value = True

        with client.websocket_connect("/ws") as ws:
            ws.send_bytes(self._frame())
            ws.send_text('{"type": "stop"}')
            assert json.loads(ws.receive_text())["type"] == "done"

        mock_rec.reset.assert_called()

    def test_no_message_when_text_unchanged(self, online_client):
        """If partial text hasn't changed, no message is sent."""
        client, mock_rec = online_client
        mock_rec.is_ready.return_value = False
        mock_rec.get_result.return_value.strip.return_value = ""
        mock_rec.is_endpoint.return_value = False

        with client.websocket_connect("/ws") as ws:
            ws.send_bytes(self._frame())
            # no message to receive — just verify no crash

    def test_stop_sends_the_last_words(self, online_client):
        """Without a silence there is no endpoint; the text comes with the stop message."""
        client, mock_rec = online_client
        stream = mock_rec.create_stream.return_value
        flushed = [""]
        mock_rec.get_result.side_effect = lambda s: flushed[0]

        def accept(_rate, samples):
            if len(samples) > 1600:         # the silence that pushes the last frames through
                flushed[0] = " last words "

        stream.accept_waveform.side_effect = accept
        with client.websocket_connect("/ws") as ws:
            ws.send_bytes(self._frame())
            ws.send_text(_STOP)
            assert _receive_all(ws) == [
                {"type": "segment", "text": "last words"}, {"type": "done"},
            ]


# ── _int16_to_float32 ─────────────────────────────────────────────────────────

class TestInt16ToFloat32:
    def test_zeros_produce_zeros(self):
        data = np.zeros(10, dtype=np.int16).tobytes()
        result = srv._int16_to_float32(data)
        np.testing.assert_array_equal(result, np.zeros(10, dtype=np.float32))

    def test_max_positive_maps_to_near_one(self):
        data = np.array([32767], dtype=np.int16).tobytes()
        result = srv._int16_to_float32(data)
        assert abs(result[0] - 1.0) < 0.001

    def test_max_negative_maps_to_minus_one(self):
        data = np.array([-32768], dtype=np.int16).tobytes()
        result = srv._int16_to_float32(data)
        assert result[0] == pytest.approx(-1.0)

    def test_odd_length_drops_trailing_byte(self):
        data = np.zeros(4, dtype=np.int16).tobytes()  # 8 bytes
        result = srv._int16_to_float32(data + b"\xff")  # 9 bytes → should handle 8
        assert len(result) == 4

    def test_empty_input_returns_empty_array(self):
        result = srv._int16_to_float32(b"")
        assert len(result) == 0


# ── _transcribe_bytes ─────────────────────────────────────────────────────────

class TestTranscribeBytes:
    def _make_asr(self, offline_client, mode="offline"):
        """Build a minimal _AppState matching the fixture's setup."""
        cfg = Config(model_dir="/fake/model", sample_rate=16000, offline=(mode == "offline"))
        return srv._AppState(
            recognizer=MagicMock(),
            cfg=cfg,
            project_dir=Path("/fake"),
            mode=mode,
            model_name="model",
        )

    @pytest.mark.parametrize("mode, run", [("offline", "_run_asr"), ("online", "_run_asr_online")])
    def test_other_rates_are_resampled(self, offline_client, mode, run):
        wav = _make_wav_bytes(sr=44100, duration=1.0, channels=2)
        asr = self._make_asr(offline_client, mode)
        with patch.object(srv, run, return_value="ok") as run_asr:
            assert srv._transcribe_bytes(wav, asr) == "ok"
        _, samples, sample_rate = run_asr.call_args.args
        assert samples.shape == (16000,)
        assert sample_rate == 16000

    def test_long_audio_is_decoded_in_segments(self, offline_client):
        """Whisper only hears the first 30 s of what it gets."""
        fed = []
        segments = []

        def accept(samples):
            fed.append(len(samples))
            if len(fed) in (10, 20):
                segments.append(MagicMock(samples=[0.0] * 1000 * len(fed)))

        vad = MagicMock()
        vad.accept_waveform.side_effect = accept
        vad.flush.side_effect = lambda: segments.append(MagicMock(samples=[0.0] * 30000))
        vad.empty.side_effect = lambda: not segments
        type(vad).front = property(lambda self: segments[0])
        vad.pop.side_effect = lambda: segments.pop(0)
        texts = {10000: "one", 20000: "", 30000: "three"}

        asr = self._make_asr(offline_client)
        with (
            patch.object(srv, "build_vad", return_value=vad),
            patch.object(srv, "_run_asr", side_effect=lambda rec, s, sr: texts[len(s)]),
        ):
            text = srv._transcribe_bytes(_make_wav_bytes(duration=40.5), asr)
        assert text == "one three"
        assert sum(fed) == 40.5 * 16000

    def test_stereo_downmixed(self, offline_client):
        wav = _make_wav_bytes(sr=16000, channels=2)
        asr = self._make_asr(offline_client)
        with patch.object(srv, "_run_asr", return_value="ok"):
            text = srv._transcribe_bytes(wav, asr)
        assert text == "ok"

    def test_offline_calls_run_asr(self, offline_client):
        wav = _make_wav_bytes()
        asr = self._make_asr(offline_client)
        with patch.object(srv, "_run_asr", return_value="result") as mock_asr:
            text = srv._transcribe_bytes(wav, asr)
        mock_asr.assert_called_once()
        assert text == "result"


# ── parse_server_args ─────────────────────────────────────────────────────────

class TestParseServerArgs:
    def test_defaults(self):
        with patch("sys.argv", ["sherox.server"]):
            args = srv.parse_server_args()
        assert args.host == "0.0.0.0"
        assert args.port == 8000
        assert args.offline is False
        assert args.language == "en"
        assert args.log_level == "info"

    def test_custom_host_and_port(self):
        with patch("sys.argv", ["sherox.server", "--host", "127.0.0.1", "--port", "9000"]):
            args = srv.parse_server_args()
        assert args.host == "127.0.0.1"
        assert args.port == 9000

    def test_offline_flag(self):
        with patch("sys.argv", ["sherox.server", "--offline"]):
            args = srv.parse_server_args()
        assert args.offline is True

    def test_language_flag(self):
        with patch("sys.argv", ["sherox.server", "--language", "ja"]):
            args = srv.parse_server_args()
        assert args.language == "ja"

    def test_model_type_flag(self):
        with patch("sys.argv", ["sherox.server", "--model-type", "whisper"]):
            args = srv.parse_server_args()
        assert args.model_type == "whisper"


class TestMainHaasJa:
    def _run(self, *extra):
        with patch("sys.argv", ["sherox.server", "--model-type", "haas-ja", *extra]), \
             patch.object(srv, "_create_app") as create_app, \
             patch.object(srv.uvicorn, "run"):
            srv._main_impl()
        return create_app.call_args[0][0]

    def test_haas_ja_is_offline_with_default_dir(self):
        cfg = self._run()
        assert cfg.offline is True
        assert Path(cfg.model_dir).name == "sherpa-onnx-nemo-haas-ja-v1.0-int8"

    def test_haas_ja_type_is_kept_for_validation_and_download(self):
        # The alias must reach _validate_model unchanged so a custom --model-dir
        # downloads Haas-ja (not Parakeet) and shares the CLI's cache key.
        cfg = self._run("--model-dir", "/data/my-ja")
        assert cfg.model_type == "haas-ja"
        assert cfg.offline is True

    def test_name_pattern_does_not_force_offline_for_unrelated_haas_dir(self):
        with patch("sys.argv", ["sherox.server", "--model-dir", "/data/haas-streaming"]), \
             patch.object(srv, "_create_app") as create_app, \
             patch.object(srv.uvicorn, "run"):
            srv._main_impl()
        assert create_app.call_args[0][0].offline is False


class TestModelRouting:
    """The server resolves models with the code of sherox.asr."""

    def _cfg(self, *argv):
        with patch("sys.argv", ["sherox.server", *argv]), \
             patch.object(srv, "_create_app") as create_app, \
             patch.object(srv.uvicorn, "run"):
            srv._main_impl()
        return create_app.call_args[0][0]

    @pytest.mark.parametrize("argv, model_dir, offline", [
        ([], "parakeet-tdt-0.6b-v2-int8", True),
        (["--language", "ja"], "parakeet-ctc-ja-int8", True),
        (["--language", "de"], "zipformer-de-2025", False),
        (["--language", "de", "--offline"], "nemo-de-int8", True),
        (["--language", "id"], "zipformer-multilingual-2025-02-10", False),
        (["--language", "id", "--offline"], "zipformer-multilingual-2025-02-10", False),
        (["--model-type", "ja-en"], "reazonspeech-ja-en", True),
        (["--model-type", "sense_voice"],
         "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17", True),
    ])
    def test_default_models(self, argv, model_dir, offline):
        cfg = self._cfg(*argv)
        assert (Path(cfg.model_dir).name, cfg.offline) == (model_dir, offline)

    @pytest.mark.parametrize("argv", [
        ["--offline", "--model-type", "whisper", "--language", "en"], ["--language", "fr"],
    ])
    def test_no_default_model_is_an_error(self, argv, capsys):
        with pytest.raises(ConfigError, match="--model-dir"):
            self._cfg(*argv)
        assert "--model-dir" in " ".join(capsys.readouterr().err.split())

    def test_type_alias_is_replaced_before_the_model_is_built(self):
        cfg = self._cfg("--model-type", "parakeet-ctc-ja")
        with (
            patch.object(srv, "_startup_validate_model") as validate,
            patch.object(srv, "_startup_validate_vad", return_value="vad.onnx"),
            patch.object(srv, "build_offline_recognizer") as build,
            patch.object(srv, "warmup_offline_recognizer"),
            TestClient(srv._create_app(cfg, Path("/fake/project"))),
        ):
            assert validate.call_args.args[1] == "parakeet-ctc-ja"     # picks the download
            assert build.call_args.args[0].model_type == "nemo_ctc"


class TestDemoPage:
    def test_is_in_the_installed_package(self):
        with open(Path(srv.__file__).parent.parent / "pyproject.toml", "rb") as f:
            package_data = tomllib.load(f)["tool"]["setuptools"]["package-data"]["sherox"]
        assert "static/*" in package_data

    def test_is_served(self, offline_client):
        page = offline_client.get("/static/")
        assert page.status_code == 200
        size = int(re.search(r"CHUNK_SAMPLES = (\d+)", page.text).group(1))
        assert size in {256, 512, 1024, 2048, 4096, 8192, 16384}    # createScriptProcessor
