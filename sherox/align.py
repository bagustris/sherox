"""Word-level forced alignment — entry point.

Aligns an existing transcript to a recording and writes word start/end
timestamps (seconds) as JSON.  No ASR is run.

Usage:
    sherox.align --wav audio.wav --transcript transcript.txt \\
                 --language en --output alignment.json

    # Print JSON to stdout instead of a file:
    sherox.align --wav audio.wav --transcript transcript.txt

    # Indonesian (the model is downloaded on first use):
    sherox.align --wav audio.wav --transcript t.txt --language id

    # Japanese: words are segmented and read with fugashi (pip install 'sherox[align-ja]'):
    sherox.align --wav audio.wav --transcript t.txt --language ja

    # Use your own CTC ONNX model (any language) instead of the default:
    sherox.align --wav audio.wav --transcript t.txt --language fr \\
                 --model-dir models/my-ctc-model

    # Check whether the transcript matches the audio ("fail" exits with an error):
    sherox.align --wav audio.wav --transcript t.txt --quality-check

    # Add finer units: tokens, Japanese morae, or English phones
    # (pip install 'sherox[align-phone]'):
    sherox.align --wav audio.wav --transcript t.txt --language ja --units mora
    sherox.align --wav audio.wav --transcript t.txt --backend pocketsphinx --units phone

Requires the optional ``align`` extra (``pip install 'sherox[align]'``).
The JSON schema is documented in ALIGN_MODEL.md.  Logs go to stderr so that
stdout carries only JSON when ``--output`` is omitted.
"""
import argparse
import json
import unicodedata
from pathlib import Path
from typing import Optional

import numpy as np
from rich.console import Console
from rich.text import Text

from . import AlignmentError, AudioError, ConfigError, SherpaError
from .alignment import (
    UNIT_TYPES,
    AlignmentResult,
    DetailedAlignment,
    available_backends,
    backend_class,
    get_backend,
    split_words,
)
from .alignment import japanese
from .audio import read_wav
from .utils import run_cli as _run_cli, write_stdout, write_text_atomic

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
        help="Transcript language code (default models: en, id, ja)",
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
        "--units", default=None, choices=UNIT_TYPES,
        help="Also output the units inside each word: token (what the model "
             "emits: letters or kana) or mora (Japanese) with the ctc backend, "
             "phone (English) with the pocketsphinx backend",
    )
    parser.add_argument(
        "--quality-check", nargs="?", default="off", const="warn",
        choices=["off", "warn", "fail"],
        help="Also output diagnostics on how well the transcript matches the "
             "audio, and warn about problems, or fail if a mismatch is suspected "
             "or the model lacks some characters (the option alone means warn)",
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
    check = args.quality_check != "off"
    is_japanese = japanese.is_japanese(args.language)
    # Before any model is downloaded:
    backend_class(args.backend).check_support(args.units, check)
    if args.units == "mora" and not is_japanese:
        _error(f"--units mora is only available for Japanese, not '{args.language}'")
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
    if args.units or check:
        detailed = backend.align_detailed(
            audio, _SAMPLE_RATE, words, args.language, units=args.units, diagnostics=check)
    else:
        detailed = DetailedAlignment(
            backend.align(audio, _SAMPLE_RATE, words, args.language))
    if len(detailed.words) != len(words):  # backend contract violation
        raise AlignmentError(
            f"Backend returned {len(detailed.words)} words for {len(words)} input words"
        )
    return AlignmentResult(
        language=args.language,
        backend=backend.name,
        model=backend.model_name,
        audio_path=str(args.wav),
        duration=audio.size / _SAMPLE_RATE,
        sample_rate=_SAMPLE_RATE,
        transcript=transcript,
        words=detailed.words,
        units=detailed.units,
        diagnostics=detailed.diagnostics,
    )


def _main_impl() -> None:
    args = parse_args()
    try:
        result = run_alignment(args)
        if args.quality_check == "fail" and result.diagnostics.verdict != "ok":
            raise AlignmentError(
                f"Quality check failed ({result.diagnostics.verdict}): "
                f"{result.diagnostics.summary()}. Nothing was written; use "
                "--quality-check warn to get the alignment and its diagnostics."
            )
        payload = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
        if args.output:
            out = write_text_atomic(Path(args.output), payload + "\n")
            _info(f"Wrote {out}")
        else:
            write_stdout(payload + "\n")
    except SherpaError as exc:
        _log("error", "red", str(exc))
        raise
    if result.num_unaligned:
        missed = [w.word for w in result.words if w.status != "aligned"]
        reason = ("not in the dictionary" if result.backend == "pocketsphinx"
                  else "no vocabulary characters")
        _warn(
            f"{result.num_unaligned} of {len(result.words)} words could not be "
            f"aligned ({reason}): {', '.join(missed[:10])}"
            + (" …" if len(missed) > 10 else "")
            + ". They are kept in the output with status 'unaligned'."
        )
    if result.diagnostics is not None and result.diagnostics.verdict != "ok":
        _warn(f"Quality check: {result.diagnostics.verdict}: {result.diagnostics.summary()}")


def main() -> None:
    _run_cli(_main_impl)


if __name__ == "__main__":
    main()
