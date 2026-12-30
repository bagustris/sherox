"""sherox.asr_server — HTTP ASR API server.

Usage:
    # Default host/port:
    sherox.asr_server

    # Custom host/port, more ONNX threads:
    sherox.asr_server --host 0.0.0.0 --port 8200 --threads 2

API endpoints:
    GET  /health       -> {"status": "ok", "languages_loaded": [...]}
    POST /transcribe   -> multipart form: file=<audio file>, lang="en" (optional),
                             channel="mix" (optional; or "strict", or a number from 0)
                          -> JSON {"text": "...", "lang": "en"}; the X-Sherox-Channel
                             header has the channel selection that was used

ASR recognizers are built lazily per language on first request and cached for
the lifetime of the process (mirrors sherox.tts_server's _TtsCache pattern), so
repeat calls skip the model-load cost that a fresh CLI/subprocess invocation
would otherwise pay every time. Each language gets sherox.asr's default model
(resolve_language_model, the offline one where there are both), auto-downloaded
on first use; languages with the same model share its recognizer.

For real-time microphone streaming use sherox.server instead — that sibling
server exposes a WebSocket endpoint and a browser demo page on top of a single
eagerly-loaded model; this one trades those for multi-language lazy loading.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import threading
from pathlib import Path
from typing import Callable

import numpy as np

try:
    from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.routing import APIRouter
    import uvicorn
except ImportError as _e:  # pragma: no cover
    raise ImportError(
        "Server dependencies not installed. "
        "Run: pip install 'sherox[server]'"
    ) from _e

from . import AudioError, ConfigError
from .asr import _normalize_language, ensure_model, resolve_language_model
from .asr_engine import build_offline_recognizer, build_recognizer, warmup_offline_recognizer
from .audio import load_audio, parse_channel
from .config import Config
from .streaming import _run_asr, _run_asr_online
from .utils import run_cli as _run_cli

logger = logging.getLogger(__name__)


# ── App state ─────────────────────────────────────────────────────────────────

class _AsrCache:
    """ASR recognizer cache, one per model, built lazily on first request.

    A single lock serializes *builds* (first use of a language) so concurrent
    requests for a not-yet-loaded language don't race into downloading/
    building the same model twice; already-cached languages are read without
    contention.
    """

    def __init__(self, project_dir: Path, num_threads: int, sample_rate: int) -> None:
        self.project_dir = project_dir
        self.num_threads = num_threads
        self.sample_rate = sample_rate
        self._models: dict[str, Callable[[np.ndarray], str]] = {}     # by model directory
        self._languages: dict[str, str] = {}                          # language → model directory
        self._lock = threading.Lock()

    def get(self, lang: str) -> Callable[[np.ndarray], str]:
        """Return the function that transcribes samples in *lang*.

        Raises ConfigError for a language without a default model.
        """
        lang = _normalize_language(lang)
        if lang not in self._languages:
            with self._lock:
                model_type, model_dir_name, offline = resolve_language_model(lang, offline=True)
                if model_dir_name not in self._models:
                    self._models[model_dir_name] = self._build(
                        lang, model_type, model_dir_name, offline
                    )
                self._languages[lang] = model_dir_name
        return self._models[self._languages[lang]]

    def _build(
        self, lang: str, model_type: str, model_dir_name: str, offline: bool
    ) -> Callable[[np.ndarray], str]:
        model_dir = self.project_dir / "models" / model_dir_name
        ensure_model(str(model_dir), model_type)
        cfg = Config(
            model_dir=str(model_dir), sample_rate=self.sample_rate,
            num_threads=self.num_threads, model_type=model_type,
            offline=offline, language=lang,
        )
        if offline:
            recognizer = build_offline_recognizer(cfg)
            warmup_offline_recognizer(recognizer, cfg.sample_rate)
            return lambda samples: _run_asr(recognizer, samples, cfg.sample_rate)

        recognizer = build_recognizer(cfg)
        lock = threading.Lock()

        def transcribe_online(samples: np.ndarray) -> str:
            with lock:
                return _run_asr_online(recognizer, samples, cfg.sample_rate)

        return transcribe_online

    def loaded_languages(self) -> list[str]:
        return sorted(self._languages)


# ── App factory ───────────────────────────────────────────────────────────────

def _create_app(project_dir: Path, num_threads: int, sample_rate: int = 16000) -> FastAPI:
    app = FastAPI(title="sherox ASR server", version="0.1.0")
    app.state.asr_cache = _AsrCache(project_dir, num_threads, sample_rate)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Sherox-Channel"],
    )
    app.include_router(router)
    return app


# ── Routes ────────────────────────────────────────────────────────────────────

router = APIRouter()


@router.get("/health")
async def health(request: Request):
    """Return server status and which languages have been loaded so far."""
    cache: _AsrCache = request.app.state.asr_cache
    return {"status": "ok", "languages_loaded": cache.loaded_languages()}


@router.post("/transcribe")
async def transcribe(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    lang: str = Form("en"),
    channel: str = Form("mix"),
):
    """Transcribe an uploaded audio file (WAV, FLAC, OGG, MP3…).

    Form fields: `file` (audio, any sample rate), `lang` (optional, default "en"),
    and `channel` (optional): "mix" averages the channels, a number selects one
    (0 is the first), and "strict" accepts only mono.
    Returns ``{"text": "<transcription>", "lang": "<language>"}`` on success, and
    status 422 for an unsupported language, a channel that the file does not have, or a
    file that is empty or not audio.
    """
    cache: _AsrCache = request.app.state.asr_cache
    raw = await file.read()

    loop = asyncio.get_event_loop()
    try:
        response.headers["X-Sherox-Channel"] = str(parse_channel(channel))
        samples = await loop.run_in_executor(
            None, load_audio, raw, cache.sample_rate, None, channel)
        transcribe_samples = await loop.run_in_executor(None, cache.get, lang)
        text = await loop.run_in_executor(None, transcribe_samples, samples)
    except (AudioError, ConfigError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {"text": text, "lang": _normalize_language(lang)}


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_server_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="sherox ASR HTTP server",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--threads", type=int, default=1,
                        help="CPU thread count for ONNX runtime, per loaded language")
    parser.add_argument("--host", default="0.0.0.0",
                        help="Host address to listen on")
    parser.add_argument("--port", type=int, default=8200,
                        help="Port to listen on")
    parser.add_argument("--sample-rate", type=int, default=16000, metavar="HZ",
                        help="Sample rate that uploaded audio is resampled to")
    parser.add_argument("--log-level", default="info",
                        choices=["debug", "info", "warning", "error"],
                        help="Uvicorn log level")
    return parser.parse_args()


def main() -> None:
    _run_cli(_main_impl)


def _main_impl() -> None:
    args = parse_server_args()
    project_dir = Path(__file__).resolve().parent.parent
    app = _create_app(project_dir, args.threads, args.sample_rate)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":  # pragma: no cover
    main()
