"""sherox.predict_server — HTTP API for classification/regression with an ONNX bundle.

Usage:
    sherox.predict_server --model-dir ./bundle

    # A bundle from Hugging Face, pinned to a commit:
    sherox.predict_server --hf-repo user/model --revision <commit>

API endpoints:
    GET  /health         -> {"status": "ok", "task": "...", "inputs": ["features", "audio"], ...}
    POST /predict        -> JSON {"columns": ["f1", "f2"], "rows": [[0.1, 0.2]]}
    POST /predict/audio  -> multipart form: file=<audio file>

Both POST endpoints return the JSON document of sherox.predict, see
PREDICT_MODEL.md.  Unlike sherox.asr_server, the server runs one bundle, which
is loaded and validated at startup: clients cannot choose a model.  Without a
supported feature extractor (or the ``predict-audio`` extra), it still serves
/predict and /predict/audio answers 501 with the reason.
"""
from __future__ import annotations

import argparse
from typing import Optional

try:
    from fastapi import FastAPI, File, HTTPException, Request, UploadFile
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.routing import APIRouter
    from pydantic import BaseModel, StrictFloat
    import uvicorn
except ImportError as _e:  # pragma: no cover
    raise ImportError(
        "Server dependencies not installed. "
        "Run: pip install 'sherox[server]'"
    ) from _e

from . import ConfigError, SherpaError
from .audio_features import AudioFeatureExtractor
from .bundle import OnnxBundle
from .config import PredictConfig
from .hub import HubSource
from .predict import (
    _error,
    _info,
    _warn,
    add_bundle_args,
    build_document,
    check_bundle_args,
    open_bundle,
)
from .utils import run_cli as _run_cli


class FeatureRequest(BaseModel):
    """Named feature vectors; ``null`` is a missing value."""

    columns: list[str]
    rows: list[list[Optional[StrictFloat]]]


# ── App factory ───────────────────────────────────────────────────────────────

def _create_app(bundle: OnnxBundle, source: Optional[HubSource] = None) -> FastAPI:
    app = FastAPI(title="sherox prediction server", version="0.1.0")
    app.state.bundle = bundle
    app.state.source = source
    app.state.extractor = None
    app.state.audio_error = ""
    try:
        app.state.extractor = AudioFeatureExtractor(bundle.spec)
    except ConfigError as exc:
        app.state.audio_error = str(exc)
        _warn(f"/predict/audio is disabled. {exc}")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


# ── Routes ────────────────────────────────────────────────────────────────────

# Plain functions: FastAPI runs them in threads, so inference does not block.
router = APIRouter()


@router.get("/health")
def health(request: Request):
    """Return server status and what the loaded bundle predicts."""
    state = request.app.state
    spec = state.bundle.spec
    return {
        "status": "ok",
        "task": spec.task,
        "target": spec.target,
        "model_type": spec.model_type,
        "model_sha256": spec.model_sha256,
        "classes": list(spec.class_labels),
        "inputs": ["features", "audio"] if state.extractor else ["features"],
    }


@router.post("/predict")
def predict(request: Request, body: FeatureRequest):
    """Predict from feature vectors; ``columns`` names the values of each row."""
    state = request.app.state
    try:
        result = state.bundle.predict(body.rows, body.columns)
    except SherpaError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return build_document(state.bundle, result, [{}] * len(body.rows), source=state.source)


@router.post("/predict/audio")
def predict_audio(request: Request, file: UploadFile = File(...)):
    """Predict from one uploaded mono audio file at the training sampling rate."""
    state = request.app.state
    if state.extractor is None:
        raise HTTPException(status_code=501, detail=state.audio_error)
    name = file.filename or "upload"
    try:
        row = state.extractor.extract(file.file, name=name)
        result = state.bundle.predict(row, state.extractor.columns)
    except SherpaError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return build_document(
        state.bundle, result, [{"file": name}], state.extractor, state.source
    )


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_server_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="sherox HTTP server for ONNX bundles",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_bundle_args(parser)
    parser.add_argument("--host", default="0.0.0.0",
                        help="Host address to listen on")
    parser.add_argument("--port", type=int, default=8300,
                        help="Port to listen on")
    parser.add_argument("--log-level", default="info",
                        choices=["debug", "info", "warning", "error"],
                        help="Uvicorn log level")
    args = parser.parse_args(argv)
    check_bundle_args(parser, args)
    return args


def main() -> None:
    _run_cli(_main_impl)


def _main_impl() -> None:
    args = parse_server_args()
    cfg = PredictConfig(
        model_dir=args.model_dir,
        hf_repo=args.hf_repo,
        revision=args.revision,
        device=args.device,
        num_threads=args.threads,
    )
    try:
        bundle, source = open_bundle(cfg)
    except SherpaError as exc:
        _error(str(exc))
        raise
    _info(f"Serving '{bundle.spec.target}' ({bundle.spec.task}) on {args.host}:{args.port}")
    uvicorn.run(_create_app(bundle, source), host=args.host, port=args.port,
                log_level=args.log_level)


if __name__ == "__main__":  # pragma: no cover
    main()
