"""Keyword Spotting — entry point.

Listens for one or more trigger words in real-time microphone audio or a WAV
file and prints each match with a timestamp.

Usage::

    # Microphone — watch for two keywords:
    sherox.kws --mic --keywords "hey sherpa, ok google"

    # WAV file — same keywords:
    sherox.kws --wav audio.wav --keywords "hey sherpa"

    # Load keywords from a file (one per line):
    sherox.kws --mic --keywords-file my_keywords.txt

    # Custom model directory:
    sherox.kws --mic --keywords "hey sherpa" --model-dir models/my-kws-model

Keyword file format (plain text, one keyword per line)::

    hey sherpa
    ok google
    stop recording

Notes
-----
* Spelling keywords with the model's tokens needs ``sentencepiece``:
  ``pip install 'sherox[kws]'``.  A keywords file that already contains the
  tokens (``▁HE Y ▁S I RI``) works without it.
* The default model is ``sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01``
  (English, ~3.3 MB, auto-downloaded on first run).
* Keywords are **case-insensitive** at the specification level — the model
  internally uses its own token vocabulary.
* Each keyword hit is printed as ``[HH:MM:SS] keyword: <matched text>``.
* After a hit the stream is automatically reset so the same keyword can
  trigger again on subsequent utterances.
"""
from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np

from .audio import add_channel_arg, load_audio, mic_stream, resample_stream
from .config import KwsConfig
from .utils import _error, _info, clear_line, download_file, extract_archive, print_errors, render_mic_level
from .utils import run_cli as _run_cli

# ── Model constants ───────────────────────────────────────────────────────────

_MODEL_NAME = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "kws-models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2"
)


# ── Lazy imports ──────────────────────────────────────────────────────────────

def _require_sherpa_onnx():
    try:
        import sherpa_onnx  # noqa: PLC0415
        return sherpa_onnx
    except ImportError:
        _error(
            "sherpa-onnx is not installed. Run: pip install sherpa-onnx"
        )


def _require_sentencepiece():
    try:
        import sentencepiece  # noqa: PLC0415
        return sentencepiece
    except ImportError:
        _error(
            "sentencepiece is required to spell keywords for this model. "
            "Install it with: pip install 'sherox[kws]'"
        )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _validate_model(model_dir_override: str, project_dir: Path) -> Path:
    """Return the resolved model directory, auto-downloading if needed."""
    if model_dir_override:
        p = Path(model_dir_override)
        if not p.is_dir():
            _error(f"Model directory not found: {model_dir_override}")
        return p

    model_dir = project_dir / "models" / _MODEL_NAME
    if model_dir.is_dir():
        return model_dir

    models_dir = project_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    archive = models_dir / f"{_MODEL_NAME}.tar.bz2"
    _info(f"Downloading KWS model → {archive}")
    download_file(_MODEL_URL, archive)

    _info("Extracting…")
    extract_archive(archive, _MODEL_NAME, model_dir)
    return model_dir


def _find(directory: Path, pattern: str) -> Path:
    """Return the first file matching *pattern* inside *directory*."""
    matches = sorted(directory.rglob(pattern))
    if not matches:
        _error(f"No file matching '{pattern}' found in {directory}")
    return matches[0]


def _encode_keyword(line: str, sp) -> str:
    """Spell one keyword with the tokens of the BPE model *sp* (``None``: upper case only).

    ``:score``, ``#threshold`` and ``@name`` keep their place after the tokens,
    as sherpa-onnx expects.  A line that has tokens (``▁``) already is unchanged.
    """
    if "▁" in line:
        return line
    words = [w for w in line.split() if w[0] not in ":#@"]
    options = [w for w in line.split() if w[0] in ":#@"]
    phrase = " ".join(words).upper()
    return " ".join([*(sp.encode(phrase, out_type=str) if sp else [phrase]), *options])


def _resolve_keywords(cfg: KwsConfig, model_dir: Path) -> str:
    """Return the path of a keywords file that sherpa-onnx can read.

    sherpa-onnx's ``KeywordSpotter`` takes a ``keywords_file`` with one keyword
    per line, written with the tokens of the model.  Keywords in plain text,
    from ``--keywords`` or ``--keywords-file``, are encoded into a temporary
    file, which the caller deletes; a file with tokens is used as it is.
    """
    bpe_model = model_dir / "bpe.model"
    if cfg.keywords_str:
        lines = [w.strip() for w in cfg.keywords_str.split(",") if w.strip()]
        if not lines:
            _error("--keywords produced an empty keyword list.")
    elif cfg.keywords_file:
        p = Path(cfg.keywords_file)
        if not p.is_file():
            _error(f"Keywords file not found: {cfg.keywords_file}")
        try:
            text = p.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            _error(f"Cannot read keywords file '{cfg.keywords_file}': {exc}")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            _error(f"Keywords file is empty: {cfg.keywords_file}")
        if not bpe_model.is_file() or all("▁" in line for line in lines):
            return cfg.keywords_file
    else:
        _error("Provide --keywords or --keywords-file.")

    sp = None
    if bpe_model.is_file():
        sp = _require_sentencepiece().SentencePieceProcessor(model_file=str(bpe_model))
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write("".join(_encode_keyword(line, sp) + "\n" for line in lines))
        return tmp.name


def _build_spotter(model_dir: Path, keywords_file_path: str, cfg: KwsConfig):
    """Construct and return a ``sherpa_onnx.KeywordSpotter`` instance."""
    sherpa_onnx = _require_sherpa_onnx()

    return sherpa_onnx.KeywordSpotter(
        tokens=str(_find(model_dir, "tokens.txt")),
        encoder=str(_find(model_dir, "encoder*.onnx")),
        decoder=str(_find(model_dir, "decoder*.onnx")),
        joiner=str(_find(model_dir, "joiner*.onnx")),
        keywords_file=keywords_file_path,
        num_threads=cfg.num_threads,
        sample_rate=cfg.sample_rate,
        max_active_paths=cfg.max_active_paths,
        keywords_score=cfg.keywords_score,
        keywords_threshold=cfg.keywords_threshold,
        num_trailing_blanks=cfg.num_trailing_blanks,
    )


# ── Runtime loops ─────────────────────────────────────────────────────────────

def run_mic(spotter, cfg: KwsConfig) -> None:
    """Stream microphone audio into *spotter* and print keyword hits."""
    stream = spotter.create_stream()
    audio = resample_stream(
        mic_stream(capture_rate=cfg.capture_rate, chunk_size=cfg.chunk_size),
        cfg.capture_rate, cfg.sample_rate,
    )

    _info("Listening… (press Ctrl+C to stop)")
    start_time = time.time()

    try:
        for samples in audio:
            if cfg.show_mic_level:
                render_mic_level(samples)

            stream.accept_waveform(cfg.sample_rate, samples)

            while spotter.is_ready(stream):
                spotter.decode_stream(stream)

            # Use the underlying keyword_spotter to access the score attribute
            # which is lost in the high-level wrapper's get_result().
            result = spotter.keyword_spotter.get_result(stream)
            if result.keyword:
                elapsed = time.time() - start_time
                h, rem = divmod(int(elapsed), 3600)
                m, s = divmod(rem, 60)
                if cfg.show_mic_level:
                    clear_line()

                keyword = result.keyword.strip()
                if cfg.verbose:
                    token_str = " ".join(result.tokens)
                    print(
                        f"[{h:02d}:{m:02d}:{s:02d}] keyword: {keyword}"
                        f"  (tokens=[{token_str}])"
                    )
                else:
                    print(f"[{h:02d}:{m:02d}:{s:02d}] keyword: {keyword}")
                # Reset stream so the same keyword can trigger again.
                spotter.reset_stream(stream)

    except KeyboardInterrupt:
        pass


def run_wav(spotter, cfg: KwsConfig) -> None:
    """Feed a WAV file through *spotter* and print keyword hits."""
    with print_errors():
        audio = load_audio(cfg.wav, cfg.sample_rate, info=_info, channel=cfg.channel)

    # The model needs some audio after a keyword before it reports it.
    duration = len(audio)
    audio = np.concatenate([audio, np.zeros(int(0.66 * cfg.sample_rate), np.float32)])

    stream = spotter.create_stream()
    chunk = int(cfg.sample_rate * cfg.chunk_size)
    offset = 0
    hits: list[str] = []

    while offset < len(audio):
        segment = audio[offset : offset + chunk]
        stream.accept_waveform(cfg.sample_rate, segment)
        if offset + chunk >= len(audio):
            stream.input_finished()

        while spotter.is_ready(stream):
            spotter.decode_stream(stream)

        # Use the underlying keyword_spotter to access the score attribute.
        result = spotter.keyword_spotter.get_result(stream)
        if result.keyword:
            timestamp = min(offset, duration) / cfg.sample_rate
            h, rem = divmod(int(timestamp), 3600)
            m, s = divmod(rem, 60)

            keyword = result.keyword.strip()
            if cfg.verbose:
                token_str = " ".join(result.tokens)
                print(
                    f"[{h:02d}:{m:02d}:{s:02d}] keyword: {keyword}"
                    f"  (tokens=[{token_str}])"
                )
            else:
                print(f"[{h:02d}:{m:02d}:{s:02d}] keyword: {keyword}")
            hits.append(keyword)
            spotter.reset_stream(stream)

        offset += chunk

    if not hits:
        _info("No keywords detected.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Keyword Spotting with Sherpa-ONNX",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mic", action="store_true", help="Stream from microphone")
    mode.add_argument("--wav", metavar="PATH", help="Spot keywords in a WAV file")
    add_channel_arg(parser, default=KwsConfig.channel)

    kw_src = parser.add_mutually_exclusive_group(required=True)
    kw_src.add_argument(
        "--keywords",
        metavar="LIST",
        help=(
            "Comma-separated keyword phrases to detect. "
            "Example: --keywords 'hey sherpa, ok google'"
        ),
    )
    kw_src.add_argument(
        "--keywords-file",
        metavar="PATH",
        help="Plain-text file with one keyword per line (or tokens of the model)",
    )

    parser.add_argument(
        "--model-dir",
        metavar="PATH",
        default="",
        help=f"Custom KWS model directory (default: auto-download {_MODEL_NAME})",
    )
    parser.add_argument(
        "--sample-rate", type=int, default=16000,
        help="Model input sample rate (Hz)",
    )
    parser.add_argument(
        "--capture-rate", type=int, default=16000, metavar="HZ",
        help="Microphone capture rate — use 48000 for some devices",
    )
    parser.add_argument(
        "--chunk-size", type=float, default=0.1,
        help="Audio chunk duration per decode call (seconds)",
    )
    parser.add_argument(
        "--threads", type=int, default=4,
        help="CPU thread count for ONNX runtime",
    )
    parser.add_argument(
        "--max-active-paths", type=int, default=4,
        help="Beam width for keyword search (higher = more sensitive, slower)",
    )
    parser.add_argument(
        "--keywords-score", type=float, default=KwsConfig.keywords_score,
        help="Boost score for each keyword token (higher = more sensitive)",
    )
    parser.add_argument(
        "--keywords-threshold", type=float, default=KwsConfig.keywords_threshold,
        help="Trigger threshold for keywords (higher = fewer false positives)",
    )
    parser.add_argument(
        "--num-trailing-blanks", type=int, default=KwsConfig.num_trailing_blanks,
        help=(
            "Blank tokens required after keyword tokens before firing. "
            "Increase to 2–4 to improve detection rate of short/common words"
        ),
    )
    parser.add_argument(
        "--no-mic-level",
        action="store_true",
        help="Suppress the live RMS energy bar during microphone capture",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print BPE tokens, score, and threshold alongside each keyword hit",
    )
    return parser.parse_args()


def main() -> None:
    _run_cli(_main_impl)


def _main_impl() -> None:
    args = parse_args()
    project_dir = Path(__file__).resolve().parent.parent

    cfg = KwsConfig(
        model_dir=args.model_dir,
        keywords_str=args.keywords or "",
        keywords_file=args.keywords_file or "",
        sample_rate=args.sample_rate,
        capture_rate=args.capture_rate,
        chunk_size=args.chunk_size,
        num_threads=args.threads,
        max_active_paths=args.max_active_paths,
        keywords_score=args.keywords_score,
        keywords_threshold=args.keywords_threshold,
        num_trailing_blanks=args.num_trailing_blanks,
        show_mic_level=not args.no_mic_level,
        verbose=args.verbose,
        channel=args.channel,
    )
    if int(cfg.sample_rate * cfg.chunk_size) <= 0:
        _error(f"--chunk-size must be at least one sample, got {args.chunk_size}")
    if args.wav:
        cfg.wav = args.wav  # type: ignore[attr-defined]

    model_dir = _validate_model(cfg.model_dir, project_dir)
    keywords_file_path = _resolve_keywords(cfg, model_dir)

    try:
        spotter = _build_spotter(model_dir, keywords_file_path, cfg)
        _info(
            "KWS settings: "
            f"keywords_score={cfg.keywords_score}, "
            f"keywords_threshold={cfg.keywords_threshold}, "
            f"max_active_paths={cfg.max_active_paths}, "
            f"num_trailing_blanks={cfg.num_trailing_blanks}"
        )

        if args.mic:
            run_mic(spotter, cfg)
        else:
            run_wav(spotter, cfg)
    finally:
        if keywords_file_path != cfg.keywords_file:     # a temporary file
            Path(keywords_file_path).unlink(missing_ok=True)


if __name__ == "__main__":  # pragma: no cover
    main()
