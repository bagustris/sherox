"""sherox.server — HTTP/WebSocket ASR API server.

Usage:
    # Offline (VAD-segmented), Cohere Transcribe multilingual:
    sherox.server --offline --model-type cohere_transcribe --language ja

    # Default English Parakeet int8:
    sherox.server --host 0.0.0.0 --port 8000

    # Custom host/port with Whisper:
    sherox.server --offline --model-type whisper --model-dir models/sherpa-onnx-whisper-turbo \\
                  --host 0.0.0.0 --port 8000

API endpoints:
    GET  /health       → {"status":"ok","model":"...","mode":"offline|online"}
    POST /transcribe   → multipart audio upload → {"text":"..."}
    WS   /ws           → binary int16 PCM chunks in, JSON text frames out
                         {"type":"segment","text":"..."}  (finalized utterance)
                         {"type":"partial","text":"..."}  (live hypothesis, online only)
                         send {"type":"stop"} to get the text of the last words;
                         {"type":"done"} follows and the connection closes
    GET  /static/      → browser demo page (mic streaming + file upload)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Iterator

import numpy as np

try:
    from fastapi import FastAPI, File, Form, Request, UploadFile, WebSocket, WebSocketDisconnect
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse
    from fastapi.routing import APIRouter
    from fastapi.staticfiles import StaticFiles
    import uvicorn
except ImportError as _e:  # pragma: no cover
    raise ImportError(
        "Server dependencies not installed. "
        "Run: pip install 'sherox[server]'"
    ) from _e

from . import AudioError, ConfigError
from .asr import _engine_model_type, _select_model, _uses_offline
from .asr import _validate_model as _asr_validate_model
from .asr import _validate_vad as _asr_validate_vad
from .asr_engine import (
    WHISPER_MAX_S,
    build_offline_recognizer,
    build_recognizer,
    build_vad,
    check_vad_rate,
    warmup_offline_recognizer,
)
from .audio import load_audio, parse_channel
from .config import Config
from .streaming import _flush_tail, _run_asr, _run_asr_online
from .utils import print_errors
from .utils import run_cli as _run_cli

logger = logging.getLogger(__name__)


# ── App state ─────────────────────────────────────────────────────────────────

@dataclass
class _AppState:
    recognizer: Any
    cfg: Config
    project_dir: Path
    mode: str                            # "offline" | "online"
    model_name: str
    online_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    online_thread_lock: threading.Lock = field(default_factory=threading.Lock)


# ── Validation wrappers ───────────────────────────────────────────────────────

def _startup_validate_model(model_dir: str, model_type: str) -> None:
    """Validate / download model; re-raise sys.exit as RuntimeError."""
    try:
        _asr_validate_model(model_dir, model_type)
    except SystemExit as exc:
        raise RuntimeError(f"Model not found or download failed: {exc}") from exc


def _startup_validate_vad(
    vad_type: str, ten_vad_model: str, offline: bool, project_dir: Path
) -> str:
    """Validate / download VAD model; re-raise sys.exit as RuntimeError."""
    try:
        return _asr_validate_vad(vad_type, ten_vad_model, offline, project_dir)
    except SystemExit as exc:
        raise RuntimeError(f"VAD validation failed: {exc}") from exc


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg: Config = app.state.cfg
    project_dir: Path = app.state.project_dir
    loop = asyncio.get_event_loop()

    await loop.run_in_executor(None, _startup_validate_model, cfg.model_dir, cfg.model_type)
    cfg.model_type = _engine_model_type(cfg.model_type)

    if cfg.offline:
        cfg.vad_model = await loop.run_in_executor(
            None, _startup_validate_vad,
            cfg.vad_type, cfg.ten_vad_model, True, project_dir,
        )
        recognizer = await loop.run_in_executor(None, build_offline_recognizer, cfg)
        await loop.run_in_executor(None, warmup_offline_recognizer, recognizer, cfg.sample_rate)
        mode = "offline"
    else:
        recognizer = await loop.run_in_executor(None, build_recognizer, cfg)
        mode = "online"

    model_name = Path(cfg.model_dir).name
    app.state.asr = _AppState(
        recognizer=recognizer,
        cfg=cfg,
        project_dir=project_dir,
        mode=mode,
        model_name=model_name,
    )
    logger.info("Model '%s' ready (%s mode).", model_name, mode)
    yield
    app.state.asr = None


# ── Router ────────────────────────────────────────────────────────────────────

router = APIRouter()


# ── App factory ───────────────────────────────────────────────────────────────

def _create_app(cfg: Config, project_dir: Path) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(title="sherox ASR server", version="0.1.0", lifespan=lifespan)
    app.state.cfg = cfg
    app.state.project_dir = project_dir

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Sherox-Channel"],
    )
    app.include_router(router)

    static_dir = Path(__file__).parent / "static"
    if static_dir.is_dir():
        app.mount(
            "/static",
            StaticFiles(directory=str(static_dir), html=True),
            name="static",
        )

    return app


# ── Routes ────────────────────────────────────────────────────────────────────

@router.get("/health")
async def health(request: Request):
    """Return server status and loaded model information."""
    asr: _AppState = request.app.state.asr
    return {"status": "ok", "model": asr.model_name, "mode": asr.mode}


@router.post("/transcribe")
async def transcribe(
    request: Request, file: UploadFile = File(...), channel: str = Form("mix")
):
    """Transcribe an uploaded audio file (WAV, FLAC, OGG, MP3…) of any sample rate.

    The optional form field `channel` tells what to use of several channels: "mix"
    averages them, a number selects one (0 is the first), and "strict" accepts only mono.
    Returns ``{"text": "<transcription>"}`` on success, with the selection in the
    X-Sherox-Channel header, and status 422 with ``{"error": "..."}`` for a file that is
    empty, not audio, or without that channel.
    """
    asr: _AppState = request.app.state.asr
    raw = await file.read()
    loop = asyncio.get_event_loop()
    try:
        selected = parse_channel(channel)
        text = await loop.run_in_executor(None, lambda: _transcribe_bytes(raw, asr, selected))
    except (AudioError, ConfigError) as exc:
        return JSONResponse(status_code=422, content={"error": str(exc)})
    return JSONResponse({"text": text}, headers={"X-Sherox-Channel": str(selected)})


@router.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    """Real-time ASR over WebSocket.

    **Audio input (client → server):** binary frames of raw int16 PCM,
    mono, at the server's configured sample rate (default 16 kHz).
    Recommended chunk size: 160–2560 samples (10–160 ms).
    The text frame ``{"type": "stop"}`` ends the audio.

    **Text output (server → client):** JSON text frames:

    - ``{"type": "segment", "text": "..."}``  — finalized utterance
    - ``{"type": "partial", "text": "..."}``  — live hypothesis (online mode only)
    - ``{"type": "done"}``  — answer to ``stop`` after the last segment; the
      server then closes the connection
    """
    await ws.accept()
    asr: _AppState = ws.app.state.asr
    if asr.mode == "offline":
        await _handle_ws_offline(ws, asr)
    else:
        await _handle_ws_online(ws, asr)


# ── Inference helpers ─────────────────────────────────────────────────────────

def _int16_to_float32(data: bytes) -> np.ndarray:
    """Convert raw int16 PCM bytes to float32 in [-1.0, 1.0]."""
    if len(data) % 2 != 0:
        data = data[:-1]  # drop stray trailing byte
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


def _transcribe_bytes(raw: bytes, asr: _AppState, channel: int | str = "mix") -> str:
    """Decode uploaded audio bytes and run ASR. Runs in a thread-pool executor."""
    sample_rate = asr.cfg.sample_rate
    samples = load_audio(raw, sample_rate, channel=channel)
    if asr.mode == "online":
        with asr.online_thread_lock:
            return _run_asr_online(asr.recognizer, samples, sample_rate)
    if len(samples) <= WHISPER_MAX_S * sample_rate:
        return _run_asr(asr.recognizer, samples, sample_rate)
    vad = build_vad(asr.cfg)
    texts = []
    chunk = int(asr.cfg.chunk_size * sample_rate)
    for start in range(0, len(samples), chunk):
        vad.accept_waveform(samples[start : start + chunk])
        texts += [_run_asr(asr.recognizer, s, sample_rate) for s in _pop_segments(vad)]
    vad.flush()
    texts += [_run_asr(asr.recognizer, s, sample_rate) for s in _pop_segments(vad)]
    return " ".join(text for text in texts if text)


def _pop_segments(vad: Any) -> Iterator[np.ndarray]:
    """Take the finished speech segments out of *vad*."""
    while not vad.empty():
        samples = np.array(vad.front.samples, dtype=np.float32)
        vad.pop()
        yield samples


# ── WebSocket handlers ────────────────────────────────────────────────────────

async def _receive_audio(ws: WebSocket) -> AsyncIterator[np.ndarray]:
    """Yield the client's audio until its stop message; WebSocketDisconnect if it leaves."""
    while True:
        message = await ws.receive()
        if message["type"] == "websocket.disconnect":
            raise WebSocketDisconnect(message.get("code", 1000))
        if message.get("bytes") is not None:
            yield _int16_to_float32(message["bytes"])
        elif _is_stop(message.get("text")):
            return


def _is_stop(text: str | None) -> bool:
    try:
        message = json.loads(text or "")
    except ValueError:
        return False
    return isinstance(message, dict) and message.get("type") == "stop"


async def _send(ws: WebSocket, **message: str) -> None:
    try:
        await ws.send_text(json.dumps(message))
    except Exception:
        pass  # client already disconnected; the next receive() says so


async def _finish(ws: WebSocket) -> None:
    """Tell the client that all text was sent, and close."""
    await _send(ws, type="done")
    try:
        await ws.close()
    except Exception:
        pass  # client already disconnected


async def _handle_ws_offline(ws: WebSocket, asr: _AppState) -> None:
    """Per-connection handler for offline (VAD-segmented) mode.

    Each connection owns its own VAD instance (VAD is stateful).
    The shared recognizer is thread-safe for offline inference because
    _run_asr() creates a fresh stream per call.
    """
    loop = asyncio.get_event_loop()
    vad = await loop.run_in_executor(None, build_vad, asr.cfg)

    async def _drain_vad() -> None:
        for samples in _pop_segments(vad):
            text = await loop.run_in_executor(
                None, _run_asr, asr.recognizer, samples, asr.cfg.sample_rate
            )
            if text:
                await _send(ws, type="segment", text=text)

    try:
        async for chunk in _receive_audio(ws):
            vad.accept_waveform(chunk)
            await _drain_vad()
    except WebSocketDisconnect:
        return
    vad.flush()
    await _drain_vad()
    await _finish(ws)


async def _handle_ws_online(ws: WebSocket, asr: _AppState) -> None:
    """Per-connection handler for online (streaming) mode.

    Each connection owns its own stream object. The shared recognizer is
    guarded by asr.online_lock so concurrent connections don't race on
    decode_stream. Partial hypotheses are streamed as they change;
    endpoint detection triggers a final segment message.
    """
    loop = asyncio.get_event_loop()
    stream = asr.recognizer.create_stream()
    last_partial = ""

    try:
        async for chunk in _receive_audio(ws):
            # Hold the lock only for the decode + endpoint check + reset
            # sequence, which must be atomic w.r.t. the shared recognizer.
            # Network sends happen outside the lock so a slow client cannot
            # stall decoding for other connections.
            async with asr.online_lock:
                stream.accept_waveform(asr.cfg.sample_rate, chunk)
                while asr.recognizer.is_ready(stream):
                    await loop.run_in_executor(None, asr.recognizer.decode_stream, stream)
                text = asr.recognizer.get_result(stream).strip()
                is_ep = asr.recognizer.is_endpoint(stream)
                if is_ep:       # after silence, too: it counts for the length of the next one
                    asr.recognizer.reset(stream)

            if is_ep and text:
                await _send(ws, type="segment", text=text)
                last_partial = ""
            elif text and text != last_partial:
                await _send(ws, type="partial", text=text)
                last_partial = text
    except WebSocketDisconnect:
        return
    async with asr.online_lock:
        text = await loop.run_in_executor(
            None, _flush_tail, asr.recognizer, stream, asr.cfg.sample_rate
        )
    if text:
        await _send(ws, type="segment", text=text)
    await _finish(ws)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_server_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="sherox ASR HTTP/WebSocket server",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Model args — mirrors sherox.asr
    parser.add_argument("--model-dir", default=None, metavar="PATH",
                        help="Path to model directory (auto-selected if omitted)")
    parser.add_argument("--model-type", default="", metavar="TYPE",
                        help="Model architecture hint (blank = auto-detect)")
    parser.add_argument("--offline", action="store_true",
                        help="Use VAD-segmented offline pipeline "
                             "(required for Whisper, NeMo, Cohere, etc.)")
    parser.add_argument("--sample-rate", type=int, default=16000, metavar="HZ",
                        help="Sample rate of the PCM sent to /ws "
                             "(uploaded files are resampled to it)")
    parser.add_argument("--threads", type=int, default=4,
                        help="CPU thread count for ONNX runtime")
    parser.add_argument("--language", default="en", metavar="LANG",
                        help="Language code for Whisper/SenseVoice/Cohere (e.g. en, zh, ja)")
    parser.add_argument("--vad-model", dest="vad_type", default="silero",
                        choices=["silero", "ten-vad"],
                        help="VAD type for offline segmentation")
    parser.add_argument("--ten-vad-model", default="ten-vad.int8.onnx",
                        choices=["ten-vad.onnx", "ten-vad.int8.onnx"],
                        help="Ten-VAD model variant")
    # Server args
    parser.add_argument("--host", default="0.0.0.0",
                        help="Host address to listen on")
    parser.add_argument("--port", type=int, default=8000,
                        help="Port to listen on")
    parser.add_argument("--log-level", default="info",
                        choices=["debug", "info", "warning", "error"],
                        help="Uvicorn log level")
    return parser.parse_args()


def main() -> None:
    _run_cli(_main_impl)


def _main_impl() -> None:
    args = parse_server_args()
    project_dir = Path(__file__).resolve().parent.parent
    model_dir = _select_model(args, project_dir)
    offline = _uses_offline(args.model_type, model_dir.name, args.offline)
    if args.offline and not offline:
        logger.warning("Model '%s' is streaming-only; ignoring --offline.", model_dir.name)
    if offline:
        with print_errors():
            check_vad_rate(args.sample_rate)

    cfg = Config(
        model_dir=str(model_dir),
        sample_rate=args.sample_rate,
        num_threads=args.threads,
        model_type=args.model_type,
        offline=offline,
        vad_type=args.vad_type,
        ten_vad_model=args.ten_vad_model,
        language=args.language,
    )

    app = _create_app(cfg, project_dir)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":  # pragma: no cover
    main()
