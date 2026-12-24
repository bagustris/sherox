"""Word-level forced alignment — entry point.

Aligns an existing transcript to a recording and writes word start/end
timestamps (seconds) as JSON.  No ASR is run.

Usage:
    sherox.align --wav audio.wav --transcript transcript.txt \\
                 --language en --output alignment.json

    # Print JSON to stdout instead of a file:
    sherox.align --wav audio.wav --transcript transcript.txt

    # Japanese: words are segmented and read with fugashi (pip install 'sherox[align-ja]'):
    sherox.align --wav audio.wav --transcript t.txt --language ja

    # Use your own CTC ONNX model (any language) instead of the default:
    sherox.align --wav audio.wav --transcript t.txt --language fr \\
                 --model-dir models/my-ctc-model

Requires the optional ``align`` extra (``pip install 'sherox[align]'``).
The JSON schema is documented in ALIGN_MODEL.md.  Logs go to stderr so that
stdout carries only JSON when ``--output`` is omitted.
"""
import argparse
import json
import os
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Optional

import numpy as np
from rich.console import Console
from rich.text import Text

from . import AlignmentError, AudioError, ConfigError, SherpaError
from .alignment import AlignmentResult, available_backends, get_backend, split_words
from .alignment import japanese
from .audio import read_wav
from .utils import run_cli as _run_cli

_SAMPLE_RATE = 16000
# No markup: messages contain transcript words and "sherox[align]".
_err_console = Console(stderr=True, highlight=False, markup=False)


def _log(label: str, color: str, msg: str) -> None:
    _err_console.print(Text.assemble((f"[{label}]", f"bold {color}"), f" {msg}"))


def _info(msg: str) -> None:
    _log("info", "green", msg)


def _warn(msg: str) -> None:
    _log("warn", "yellow", msg)


def _error(msg: str, exc_type: type[SherpaError] = ConfigError) -> None:
    """Raise ``exc_type``; ``_main_impl`` reports it once and sets the exit code."""
    raise exc_type(msg)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Word-level forced alignment of a transcript to audio",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--wav", required=True, metavar="PATH", help="Audio file (mono)")
    parser.add_argument(
        "--transcript", required=True, metavar="PATH",
        help="UTF-8 text file with the transcript of the audio",
    )
    parser.add_argument(
        "--language", default="en", metavar="CODE",
        help="Transcript language code (default models: en, ja)",
    )
    parser.add_argument(
        "--pretokenized", action="store_true",
        help="Japanese only: words in the transcript are already separated by "
             "whitespace, do not segment it",
    )
    parser.add_argument(
        "--output", default="", metavar="PATH",
        help="Write JSON here (default: print to stdout)",
    )
    parser.add_argument(
        "--backend", default="ctc", choices=available_backends(),
        help="Alignment backend",
    )
    parser.add_argument(
        "--model-dir", default="", metavar="DIR",
        help="Backend model directory (default: auto-downloaded model)",
    )
    parser.add_argument(
        "--device", default="cpu", choices=["cpu", "cuda"],
        help="Inference device",
    )
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for inference")
    return parser.parse_args(argv)


def load_audio(path: str) -> np.ndarray:
    """Load ``path`` as mono float32 at 16 kHz."""
    if not Path(path).is_file():
        _error(f"Audio file not found: {path}", AudioError)
    try:
        chunks = list(read_wav(path, target_sr=_SAMPLE_RATE, chunk_size=10.0))
    except Exception as exc:  # noqa: BLE001 - soundfile/format/mono errors
        _error(f"Could not read audio '{path}': {exc}", AudioError)
    if not chunks:
        _error(f"Audio file is empty: {path}", AudioError)
    return np.concatenate(chunks).astype(np.float32)


def load_transcript(path: str, unwrap_japanese: bool = False) -> str:
    """Read a transcript, with whitespace normalised to single spaces.

    ``unwrap_japanese`` prepares it for :func:`japanese.segment`: line breaks
    inside Japanese text are dropped instead of becoming word boundaries.
    """
    p = Path(path)
    if not p.is_file():
        _error(f"Transcript file not found: {path}")
    try:
        text = p.read_text(encoding="utf-8-sig")      # drops a byte order mark
    except (OSError, UnicodeDecodeError) as exc:
        _error(f"Could not read transcript '{path}': {exc}")
    if unwrap_japanese:
        text = japanese.join_lines(unicodedata.normalize("NFC", text))
    text = " ".join(text.split())
    if not text:
        _error(f"Transcript is empty: {path}")
    return text


def run_alignment(args: argparse.Namespace) -> AlignmentResult:
    """Validate inputs, run the backend and package the result."""
    if args.threads <= 0:
        _error(f"--threads must be > 0, got {args.threads}")
    is_japanese = japanese.is_japanese(args.language)
    segment = is_japanese and not args.pretokenized
    transcript = load_transcript(args.transcript, unwrap_japanese=segment)
    audio = load_audio(args.wav)
    words = japanese.segment(transcript) if segment else split_words(transcript)
    if is_japanese and not args.model_dir:
        japanese.check_dictionary(words)      # before the default model is downloaded

    backend = get_backend(
        args.backend,
        model_dir=args.model_dir or None,
        device=args.device,
        num_threads=args.threads,
        language=args.language,
    )
    _info(f"Aligning {len(words)} words ({audio.size / _SAMPLE_RATE:.1f}s) "
          f"with backend '{backend.name}' on {args.device}…")
    aligned = backend.align(audio, _SAMPLE_RATE, words, args.language)
    if len(aligned) != len(words):  # backend contract violation
        raise AlignmentError(
            f"Backend returned {len(aligned)} words for {len(words)} input words"
        )
    return AlignmentResult(
        language=args.language,
        backend=backend.name,
        model=backend.model_name,
        audio_path=str(args.wav),
        duration=audio.size / _SAMPLE_RATE,
        sample_rate=_SAMPLE_RATE,
        transcript=transcript,
        words=aligned,
    )


def _write_output(out: Path, text: str) -> Path:
    """Write ``text`` to ``out`` atomically.

    Writes to a temp file in the same directory and renames it into place, so a
    failure never truncates an existing alignment or leaves partial JSON.
    Filesystem errors surface as a ``ConfigError`` naming the path.
    """
    tmp_name = None
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=out.parent, prefix=f".{out.name}.",
            suffix=".tmp", delete=False,
        ) as f:
            tmp_name = f.name
            f.write(text)
        os.replace(tmp_name, out)
    except OSError as exc:
        if tmp_name:
            Path(tmp_name).unlink(missing_ok=True)
        raise ConfigError(f"Could not write output '{out}': {exc}") from exc
    return out


def _main_impl() -> None:
    args = parse_args()
    try:
        result = run_alignment(args)
        payload = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
        if args.output:
            out = _write_output(Path(args.output), payload + "\n")
            _info(f"Wrote {out}")
        else:
            sys.stdout.write(payload + "\n")
    except SherpaError as exc:
        _log("error", "red", str(exc))
        raise
    if result.num_unaligned:
        missed = [w.word for w in result.words if w.status != "aligned"]
        _warn(
            f"{result.num_unaligned} of {len(result.words)} words could not be "
            f"aligned (no vocabulary characters): {', '.join(missed[:10])}"
            + (" …" if len(missed) > 10 else "")
            + ". They are kept in the output with status 'unaligned'."
        )


def main() -> None:
    _run_cli(_main_impl)


if __name__ == "__main__":
    main()
