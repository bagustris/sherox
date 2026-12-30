"""sherox.tts_server — HTTP TTS API server.

Usage:
    # Default host/port:
    sherox.tts_server

    # Custom host/port, more ONNX threads:
    sherox.tts_server --host 0.0.0.0 --port 8100 --threads 2

API endpoints:
    GET  /health       -> {"status": "ok", "languages_loaded": [...]}
    POST /synthesize    -> JSON {"text": "...", "lang": "eng", "speed": 1.0, "speaker_id": 0}
                          -> WAV audio (audio/wav)

TTS backends are built lazily per language on first request and cached for
the lifetime of the process (mirrors sherox.tts's own CLI caching and
proscor.tts's _get_tts pattern), so repeat calls skip the model-load cost
that a fresh CLI/subprocess invocation would otherwise pay every time.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import logging
import threading
from pathlib import Path
from typing import Any

import soundfile

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import Response
    from fastapi.routing import APIRouter
    from pydantic import BaseModel, Field, ValidationError
    import uvicorn
except ImportError as _e:  # pragma: no cover
    raise ImportError(
        "Server dependencies not installed. "
        "Run: pip install 'sherox[server]'"
    ) from _e

from . import AudioError, ConfigError
from .config import TtsConfig
from .tts import _normalize_language, build_tts, check_language, synthesise_to_file
from .utils import run_cli as _run_cli

logger = logging.getLogger(__name__)


class SynthesisRequest(BaseModel):
    text: str = Field(min_length=1)
    lang: str = "eng"
    speed: float = Field(1.0, gt=0, allow_inf_nan=False)
    speaker_id: int = Field(0, ge=0)


# ── App state ─────────────────────────────────────────────────────────────────

class _TtsCache:
    """Per-language TTS backend cache, built lazily on first request.

    A single lock serializes *builds* (first use of a language) so concurrent
    requests for a not-yet-loaded language don't race into downloading/
    building the same model twice; already-cached languages are read without
    contention.
    """

    def __init__(self, project_dir: Path, num_threads: int) -> None:
        self.project_dir = project_dir
        self.num_threads = num_threads
        self._models: dict[str, Any] = {}
        self._lock = threading.Lock()

    def get(self, lang: str):
        lang = _normalize_language(lang)
        if lang not in self._models:
            with self._lock:
                if lang not in self._models:
                    cfg = TtsConfig(
                        model_dir="", language=lang, num_threads=self.num_threads,
                    )
                    self._models[lang] = build_tts(cfg, self.project_dir)
        return self._models[lang]

    def loaded_languages(self) -> list[str]:
        return sorted(self._models.keys())


# ── App factory ───────────────────────────────────────────────────────────────

def _create_app(project_dir: Path, num_threads: int) -> FastAPI:
    app = FastAPI(title="sherox TTS server", version="0.1.0")
    app.state.tts_cache = _TtsCache(project_dir, num_threads)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


# ── Routes ────────────────────────────────────────────────────────────────────

router = APIRouter()


@router.get("/health")
async def health(request: Request):
    """Return server status and which languages have been loaded so far."""
    cache: _TtsCache = request.app.state.tts_cache
    return {"status": "ok", "languages_loaded": cache.loaded_languages()}


@router.post("/synthesize")
async def synthesize(request: Request):
    """Synthesize `text` and return WAV audio.

    Body: {"text": str, "lang": str = "eng", "speed": float = 1.0, "speaker_id": int = 0}
    Status 422 for anything else, for an unsupported language, and for a text of
    which the voice can speak nothing.
    """
    # Not a FastAPI body parameter: that rejects JSON sent without its Content-Type.
    try:
        body = SynthesisRequest.model_validate_json(await request.body())
    except ValidationError as exc:
        detail = exc.errors(include_url=False, include_context=False, include_input=False)
        raise HTTPException(status_code=422, detail=detail) from exc
    try:
        check_language(body.lang)
    except ConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    cache: _TtsCache = request.app.state.tts_cache
    loop = asyncio.get_event_loop()

    try:
        tts = await loop.run_in_executor(None, cache.get, body.lang)
        cfg = TtsConfig(
            model_dir="", language=body.lang, speaker_id=body.speaker_id, speed=body.speed,
            output="", play=False, no_save=True, num_threads=cache.num_threads,
        )
        samples, sample_rate = await loop.run_in_executor(
            None, synthesise_to_file, tts, body.text, cfg,
        )
    except HTTPException:
        raise
    except AudioError as exc:       # the voice can speak nothing of the text
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    buf = io.BytesIO()
    soundfile.write(buf, samples, samplerate=sample_rate, format="WAV")
    return Response(content=buf.getvalue(), media_type="audio/wav")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_server_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="sherox TTS HTTP server",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--threads", type=int, default=1,
                        help="CPU thread count for ONNX runtime, per loaded language")
    parser.add_argument("--host", default="0.0.0.0",
                        help="Host address to listen on")
    parser.add_argument("--port", type=int, default=8100,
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
    app = _create_app(project_dir, args.threads)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":  # pragma: no cover
    main()
