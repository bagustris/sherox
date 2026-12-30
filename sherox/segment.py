"""VAD-based audio segmentation — entry point.

Usage:
    # Segment microphone input (Silero VAD, default):
    sherox.segment --mic

    # Segment a WAV file:
    sherox.segment --wav path/to/audio.wav

    # Use Ten-VAD instead of Silero:
    sherox.segment --mic --vad-model ten-vad

    # Save each detected speech segment to a directory:
    sherox.segment --wav audio.wav --output-dir segments/

    # Also write the times to a table for sherox.predict --segments or Nkululeko:
    sherox.segment --wav audio.wav --csv segments.csv

    # Suppress live microphone level:
    sherox.segment --mic --no-mic-level

Output format (stdout):
    [00:00.120 – 00:02.560]  (speech detected)
    [00:05.040 – 00:08.210]
    ...
"""

import argparse
import csv
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from rich.console import Console
from rich.markup import escape

from . import ConfigError
from .asr_engine import build_vad
from .utils import download_file as _download_file
from .utils import render_mic_level as _render_mic_level
from .utils import clear_line, print_errors, split_seconds, write_text_atomic
from .utils import run_cli as _run_cli
from .audio import (
    add_channel_arg, channel_count, mic_stream, probe_audio, read_wav, resample_stream,
)
from .config import SegmentConfig

sf = SimpleNamespace(write=None)

_console = Console()
_err_console = Console(stderr=True)

_VAD_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "asr-models/silero_vad.onnx"
)
_TEN_VAD_MODEL_URLS = {
    "ten-vad.onnx": (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
        "asr-models/ten-vad.onnx"
    ),
    "ten-vad.int8.onnx": (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
        "asr-models/ten-vad.int8.onnx"
    ),
}


def _info(msg: str) -> None:
    _console.print(f"[bold green]\\[info][/bold green] {escape(msg)}")


def _error(msg: str) -> None:
    _err_console.print(f"[bold red]\\[error][/bold red] {escape(msg)}")
    raise ConfigError(msg)


def _require_soundfile():
    global sf
    if getattr(sf, "write", None) is not None:
        return sf
    try:
        import soundfile as _soundfile  # noqa: PLC0415
    except ImportError:  # pragma: no cover - depends on environment
        _error(
            "soundfile is required for reading and writing segment audio. "
            "Install it with: pip install soundfile"
        )
    sf = _soundfile
    return sf


def _validate_runtime_args(args: argparse.Namespace) -> None:
    if not 0.0 <= args.threshold <= 1.0:
        _error(f"--threshold must be between 0.0 and 1.0, got {args.threshold}")
    if args.min_silence < 0:
        _error(f"--min-silence must be >= 0, got {args.min_silence}")
    if args.min_speech < 0:
        _error(f"--min-speech must be >= 0, got {args.min_speech}")
    if args.sample_rate <= 0:
        _error(f"--sample-rate must be > 0, got {args.sample_rate}")
    if args.capture_rate <= 0:
        _error(f"--capture-rate must be > 0, got {args.capture_rate}")
    if args.capture_rate < args.sample_rate:
        _error(
            f"--capture-rate ({args.capture_rate}) must be >= --sample-rate ({args.sample_rate}). "
            "Use --capture-rate 48000 for better device compatibility."
        )
    if args.threads <= 0:
        _error(f"--threads must be > 0, got {args.threads}")
    if args.csv and not args.wav:
        _error("--csv needs --wav: the table names the file that the times belong to.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VAD-based audio segmentation with Sherpa-ONNX",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mic", action="store_true", help="Segment microphone input")
    mode.add_argument("--wav", metavar="PATH", help="Segment a WAV file")
    add_channel_arg(parser, default="mix")

    parser.add_argument(
        "--vad-model",
        dest="vad_type",
        default="silero",
        choices=["silero", "ten-vad"],
        help="VAD model to use for segmentation (default: silero)",
    )
    parser.add_argument(
        "--ten-vad-model",
        default="ten-vad.int8.onnx",
        choices=["ten-vad.onnx", "ten-vad.int8.onnx"],
        help="Ten-VAD model variant (default: ten-vad.int8.onnx)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        metavar="F",
        help="VAD speech probability threshold (0.0–1.0)",
    )
    parser.add_argument(
        "--min-silence",
        type=float,
        default=0.5,
        metavar="SEC",
        help="Minimum silence duration to end a segment (seconds)",
    )
    parser.add_argument(
        "--min-speech",
        type=float,
        default=0.25,
        metavar="SEC",
        help="Minimum speech duration to start a segment (seconds)",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        metavar="HZ",
        help="Audio sample rate expected by the VAD model",
    )
    parser.add_argument(
        "--capture-rate",
        type=int,
        default=16000,
        metavar="HZ",
        help="Microphone capture rate (Hz). Use 48000 for better device compatibility.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="CPU thread count for ONNX runtime",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        metavar="DIR",
        help="Save each detected segment as a WAV file into this directory",
    )
    parser.add_argument(
        "--csv",
        default="",
        metavar="PATH",
        help="With --wav, also write the segments as a CSV table (file, start, end)",
    )
    parser.add_argument(
        "--no-mic-level",
        action="store_true",
        help="Suppress the live RMS energy bar during microphone capture",
    )
    return parser.parse_args()


def _resolve_vad(cfg: SegmentConfig, project_dir: Path) -> str:
    """Return the path to the VAD model file, downloading it if necessary."""
    models_dir = project_dir / "models"
    if cfg.vad_type == "ten-vad":
        if cfg.ten_vad_model not in _TEN_VAD_MODEL_URLS:
            _error(
                f"Unknown --ten-vad-model '{cfg.ten_vad_model}'. "
                f"Supported: {', '.join(_TEN_VAD_MODEL_URLS)}."
            )
        vad_path = models_dir / cfg.ten_vad_model
        if not vad_path.exists():
            vad_path.parent.mkdir(parents=True, exist_ok=True)
            _info(f"VAD model not found, downloading {cfg.ten_vad_model}…")
            _download_file(_TEN_VAD_MODEL_URLS[cfg.ten_vad_model], vad_path)
        return str(vad_path)
    # silero (default)
    vad_path = models_dir / "silero_vad.onnx"
    if not vad_path.exists():
        vad_path.parent.mkdir(parents=True, exist_ok=True)
        _info("VAD model not found, downloading silero_vad.onnx…")
        _download_file(_VAD_URL, vad_path)
    return str(vad_path)


def _fmt_time(seconds: float) -> str:
    h, m, s, ms = split_seconds(seconds)
    return f"{h * 60 + m:02d}:{s:02d}.{ms:03d}"


def run_segment(
    vad,
    audio_gen,
    cfg: SegmentConfig,
    sample_rate: int,
    output_dir: Path | None = None,
    segment_counter: list | None = None,
) -> list[tuple[float, float, str]]:
    """Consume *audio_gen* chunks, detect speech segments, and print timestamps.

    Optionally saves each segment as a WAV file into *output_dir*.
    *segment_counter* is a mutable list used to persist the segment index
    across calls (pass ``[0]`` to start from zero).
    Returns the start, end (seconds) and saved file ("" if none) of each segment.
    """
    if segment_counter is None:
        segment_counter = [0]
    sf = _require_soundfile() if output_dir is not None else None

    prefix = "  "
    segments: list[tuple[float, float, str]] = []

    def drain() -> None:
        while not vad.empty():
            seg = vad.front
            samples = np.array(seg.samples, dtype=np.float32)
            start_sec = seg.start / sample_rate
            end_sec = (seg.start + len(samples)) / sample_rate
            vad.pop()

            label = (
                f"{prefix}[{_fmt_time(start_sec)} – {_fmt_time(end_sec)}]"
                f"  ({end_sec - start_sec:.2f}s)"
            )
            clear_line()
            _console.print(f"[bold cyan]{label}[/bold cyan]")

            out_path = ""
            if output_dir is not None:
                idx = segment_counter[0]
                out_path = str(output_dir / f"segment_{idx:04d}.wav")
                sf.write(out_path, samples, samplerate=sample_rate)
                segment_counter[0] += 1
            segments.append((start_sec, end_sec, out_path))

    try:
        for chunk in audio_gen:
            vad.accept_waveform(chunk)

            if cfg.show_mic_level:
                _render_mic_level(chunk, prefix)

            drain()

    except KeyboardInterrupt:
        pass
    finally:
        # Flush remaining buffered audio
        clear_line()
        vad.flush()
        drain()

        sys.stdout.write("\n")
        sys.stdout.flush()
    return segments


def write_csv(path: str, wav: str, segments: list[tuple[float, float, str]]) -> None:
    """Write *segments* of *wav* as a table that sherox.predict and Nkululeko read.

    The columns are ``file``, ``start`` and ``end`` (seconds), as in audformat,
    and ``segment_file`` if the segments were saved.
    """
    saved = any(segment_file for _, _, segment_file in segments)
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["file", "start", "end"] + ["segment_file"] * saved)
    for start, end, segment_file in segments:
        writer.writerow([wav, f"{start:.6f}", f"{end:.6f}"] + [segment_file] * saved)
    with print_errors():
        write_text_atomic(Path(path), table.getvalue())


def main() -> None:
    _run_cli(_main_impl)


def _main_impl() -> None:
    args = parse_args()
    _validate_runtime_args(args)

    project_dir = Path(__file__).resolve().parent.parent

    cfg = SegmentConfig(
        vad_type=args.vad_type,
        ten_vad_model=args.ten_vad_model,
        vad_threshold=args.threshold,
        vad_min_silence_duration=args.min_silence,
        vad_min_speech_duration=args.min_speech,
        sample_rate=args.sample_rate,
        capture_rate=args.capture_rate,
        num_threads=args.threads,
        show_mic_level=args.mic and not args.no_mic_level,
        output_dir=args.output_dir,
        csv=args.csv,
        channel=args.channel,
    )

    if args.wav:
        with print_errors():
            probe_audio(args.wav, _info, cfg.channel)

    cfg.vad_model = _resolve_vad(cfg, project_dir)

    output_dir: Path | None = None
    if cfg.output_dir:
        output_dir = Path(cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    if args.wav:
        audio = read_wav(
            args.wav, target_sr=cfg.sample_rate, chunk_size=cfg.chunk_size, channel=cfg.channel)
        _info(f"Segmenting: {args.wav}\n")
    else:
        audio = resample_stream(
            mic_stream(capture_rate=cfg.capture_rate, chunk_size=cfg.chunk_size),
            cfg.capture_rate, cfg.sample_rate,
        )
        _info("Listening on microphone — press Ctrl+C to stop.\n")

    from .config import Config as AsrConfig  # noqa: PLC0415
    vad_cfg = AsrConfig(
        vad_type=cfg.vad_type,
        vad_model=cfg.vad_model,
        ten_vad_model=cfg.ten_vad_model,
        vad_threshold=cfg.vad_threshold,
        vad_min_silence_duration=cfg.vad_min_silence_duration,
        vad_min_speech_duration=cfg.vad_min_speech_duration,
        sample_rate=cfg.sample_rate,
        num_threads=cfg.num_threads,
    )
    with print_errors():
        vad = build_vad(vad_cfg)

    segments = run_segment(vad, audio, cfg, sample_rate=cfg.sample_rate, output_dir=output_dir)
    if cfg.csv:
        write_csv(cfg.csv, args.wav, segments)
        _info(f"Saved → {cfg.csv}")
        if channel_count(args.wav) > 1:
            _info(f"The table refers to '{args.wav}' with all its channels, which "
                  "sherox.predict does not read. SEGMENT_MODEL.md tells how to select a "
                  "channel first.")


if __name__ == "__main__":  # pragma: no cover
    main()
