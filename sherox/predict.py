"""Classification/regression from features or audio with an ONNX bundle — entry point.

Runs a model that was trained and exported elsewhere (e.g. by Nkululeko).  The
training framework is not needed.

Usage:
    sherox.predict --model-dir ./bundle --features features.csv \\
                   --output predictions.json

    # Audio files, or parts of them; prints JSON to stdout without --output:
    sherox.predict --model-dir ./bundle --audio a.wav b.wav
    sherox.predict --model-dir ./bundle --segments segments.csv

    # A bundle from Hugging Face, pinned to a commit:
    sherox.predict --hf-repo user/model --revision <commit> --audio a.wav

The feature CSV needs a header with the feature names, in any order.  Columns
called ``file``, ``start`` and ``end`` are copied to the output to identify the
rows.  The segment CSV has the columns ``file`` and, optionally, ``start`` and
``end``.  Audio input works only if the bundle declares a supported extractor.

Requires the optional ``predict`` extra (``pip install 'sherox[predict]'``), or
``predict-audio`` for audio input.
The bundle and JSON formats are documented in PREDICT_MODEL.md.  Logs go to
stderr so that stdout carries only JSON when ``--output`` is omitted.
"""
import argparse
import csv
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple, Optional

from rich.console import Console
from rich.markup import escape

from . import ConfigError, SherpaError
from .audio_features import AudioFeatureExtractor
from .bundle import OnnxBundle, PredictionResult, parse_number
from .config import PredictConfig
from .hub import HubSource, fetch_bundle
from .utils import run_cli as _run_cli, write_stdout, write_text_atomic

SCHEMA_VERSION = 1
_ID_COLUMNS = ("file", "start", "end")
_TIMEDELTA = re.compile(r"(?:(\d+) days? )?(\d+):(\d{2}):(\d{2}(?:\.\d+)?)")
_err_console = Console(stderr=True)


def _info(msg: str) -> None:
    _err_console.print(f"[bold green]\\[info][/bold green] {escape(msg)}")


def _warn(msg: str) -> None:
    _err_console.print(f"[bold yellow]\\[warn][/bold yellow] {escape(msg)}")


def _error(msg: str) -> None:
    _err_console.print(f"[bold red]\\[error][/bold red] {escape(msg)}")


def add_bundle_args(parser: argparse.ArgumentParser) -> None:
    """Add the options that select a bundle and how to run it."""
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--model-dir", default="", metavar="DIR", help="ONNX bundle directory")
    model.add_argument(
        "--hf-repo", default="", metavar="USER/NAME",
        help="Public Hugging Face model repository with an ONNX bundle; needs --revision",
    )
    parser.add_argument(
        "--revision", default="", metavar="COMMIT",
        help="Full commit hash of the Hugging Face repository",
    )
    parser.add_argument(
        "--device", default="cpu", choices=["cpu", "cuda"],
        help="Inference device; an unavailable device is an error",
    )
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for inference")


def check_bundle_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.revision and not args.hf_repo:
        parser.error("--revision needs --hf-repo")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classification/regression from features or audio with an ONNX bundle",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_bundle_args(parser)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--features", default="", metavar="PATH",
        help="CSV file with a header of feature names and one row per sample",
    )
    source.add_argument(
        "--audio", default=[], nargs="+", metavar="PATH",
        help="Mono audio files at the sampling rate of the training audio",
    )
    source.add_argument(
        "--segments", default="", metavar="PATH",
        help="CSV file with the columns file, start and end; one prediction per row",
    )
    parser.add_argument(
        "--output", default="", metavar="PATH",
        help="Write JSON here (default: print to stdout)",
    )
    args = parser.parse_args(argv)
    check_bundle_args(parser, args)
    return args


def _read_csv(path: str, what: str) -> tuple[list[str], list[tuple[int, list[str]]]]:
    """Return the header and the rows of a CSV file with their line numbers.

    A blank line is returned as an empty row.
    """
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"{what} not found: {path}")
    try:
        with p.open(encoding="utf-8-sig", newline="") as f:
            # strict: otherwise an unclosed quote swallows all following rows.
            reader = csv.reader(f, strict=True)
            header = next(reader, [])
            table = [(reader.line_num, row) for row in reader]
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise ConfigError(f"Could not read '{path}': {exc}") from exc
    if not any(row for _, row in table):
        raise ConfigError(f"{what} has no data rows: {path}")
    for line, row in table:
        if row and len(row) != len(header):
            raise ConfigError(
                f"{path}, line {line}: expected {len(header)} values, got {len(row)}"
            )
    return header, table


def read_features(
    path: str, required: tuple[str, ...]
) -> tuple[list[str], list[list[float]], list[dict[str, str]]]:
    """Read a feature CSV.

    Returns the names of the feature columns found, their values, and the
    identifying columns of each row.  Columns that are neither are skipped with
    a warning, so they may hold text.
    """
    header, table = _read_csv(path, "Feature file")
    if len(header) == 1:
        blank = next((line for line, row in table if not row), None)
        if blank is not None:
            raise ConfigError(
                f"{path}, line {blank}: blank line in a file with one column. Write "
                'a missing value as "" (two quotes), or delete the line.'
            )
    table = [(line, row) for line, row in table if row]
    wanted = set(required)
    feature_idx = [i for i, name in enumerate(header) if name in wanted]
    id_idx = [i for i, name in enumerate(header) if name in _ID_COLUMNS and name not in wanted]
    ignored = [n for i, n in enumerate(header) if i not in {*feature_idx, *id_idx}]
    # An unnamed column is just the index that pandas writes.
    ignored = [n for n in ignored if n]
    if ignored:
        _warn(
            f"Ignoring {len(ignored)} columns the model does not use: "
            f"{', '.join(ignored[:5])}{' …' if len(ignored) > 5 else ''}"
        )

    rows, ids = [], []
    for line, row in table:
        values = []
        for i in feature_idx:
            try:
                values.append(parse_number(row[i]))
            except ValueError:
                raise ConfigError(
                    f"{path}, line {line}: '{row[i]}' in column '{header[i]}' is not a number"
                ) from None
        rows.append(values)
        ids.append({header[i]: row[i] for i in id_idx})
    return [header[i] for i in feature_idx], rows, ids


class Segment(NamedTuple):
    """A part of an audio file; ``end`` is None for the end of the file."""

    file: str
    start: float = 0.0
    end: Optional[float] = None


def parse_time(text: str) -> Optional[float]:
    """Parse seconds or a pandas time ("0 days 00:00:01.5"); None if empty."""
    match = _TIMEDELTA.fullmatch(text.strip())
    if match:
        days, hours, minutes = (int(g or 0) for g in match.groups()[:3])
        seconds = (days * 24 + hours) * 3600 + minutes * 60 + float(match[4])
    else:
        seconds = parse_number(text)
        if math.isnan(seconds):
            return None
    if not 0 <= seconds < math.inf:
        raise ValueError(f"not a valid time: {text!r}")
    return seconds


def read_segments(path: str) -> tuple[list[Segment], list[dict[str, str]]]:
    """Read a segment CSV; returns the segments and the identifying columns."""
    header, table = _read_csv(path, "Segment file")
    # Also accepts "file, start, end": a limit must not get lost over a space.
    # audiokit's segment tables call the first column source_file.
    header = ["file" if name.strip() == "source_file" else name.strip() for name in header]
    index = {name: i for i, name in enumerate(header) if name in _ID_COLUMNS}
    if "file" not in index or len(index) != sum(name in _ID_COLUMNS for name in header):
        raise ConfigError(f"{path}: expected the columns file, start and end, each once")
    ignored = [name for name in header if name and name not in index]
    if ignored:
        limits = {"start": "start at the beginning", "end": "end at the end"}
        absent = [text for name, text in limits.items() if name not in index]
        _warn(
            f"Ignoring {len(ignored)} columns of {path}: "
            f"{', '.join(ignored[:5])}{' …' if len(ignored) > 5 else ''}."
            + (f" Segments {' and '.join(absent)} of the file." if absent else "")
        )
    segments, ids = [], []
    for line, row in table:
        if not row:
            continue
        entry = {name: row[i] for name, i in index.items()}
        times = []
        for name in ("start", "end"):
            try:
                times.append(parse_time(entry.get(name, "")))
            except ValueError:
                raise ConfigError(
                    f"{path}, line {line}: '{entry[name]}' in column '{name}' is not a time"
                ) from None
        segments.append(Segment(entry["file"], times[0] or 0.0, times[1]))
        ids.append(entry)
    return segments, ids


def open_bundle(cfg: PredictConfig) -> tuple[OnnxBundle, Optional[HubSource]]:
    """Load the configured bundle, from Hugging Face if ``hf_repo`` is set."""
    model_dir, source = cfg.model_dir, None
    if cfg.hf_repo:
        model_dir, source = fetch_bundle(cfg.hf_repo, cfg.revision)
        if source.license:
            _info(f"{source.repo}: license '{source.license}'")
        else:
            _warn(f"{source.repo} does not state a license for the model.")
    return OnnxBundle(model_dir, device=cfg.device, num_threads=cfg.num_threads), source


def build_document(
    bundle: OnnxBundle,
    result: PredictionResult,
    ids: list[dict[str, str]],
    extractor: Optional[AudioFeatureExtractor] = None,
    source: Optional[HubSource] = None,
) -> dict[str, Any]:
    """Return the JSON document for a prediction result."""
    spec = bundle.spec
    predictions = []
    for i, prediction in enumerate(result.predictions):
        entry: dict[str, Any] = {"index": i, **ids[i], "prediction": prediction}
        for name in ("probabilities", "scores"):
            matrix = getattr(result, name)
            if matrix is not None:
                entry[name] = dict(zip(result.classes, matrix[i].tolist()))
        predictions.append(entry)
    document: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "task": spec.task,
        "target": spec.target,
        "model_type": spec.model_type,
        "model_sha256": spec.model_sha256,
    }
    if source is not None:
        document["source"] = {
            "hf_repo": source.repo,
            "revision": source.revision,
            "license": source.license or None,
        }
    document["input_stage"] = spec.input_stage
    if extractor is not None:
        document["feature_extractor"] = {
            "name": extractor.spec.extractor,
            "version": extractor.version,
            "set": extractor.spec.feature_set,
            "level": extractor.spec.feature_level,
            "sampling_rate": extractor.spec.sampling_rate,
        }
    # Shown because other tools may report the value without this factor.
    if spec.target_factor != 1:
        document["target_divide_by"] = spec.target_factor
    document["provider"] = bundle.provider
    document["classes"] = list(spec.class_labels)
    document["predictions"] = predictions
    return document


def run_predict(cfg: PredictConfig) -> dict[str, Any]:
    """Run the bundle on the configured input and return the JSON document."""
    bundle, source = open_bundle(cfg)
    spec = bundle.spec
    extractor = None
    if cfg.features:
        if spec.input_stage == "transformed":
            _warn(
                "This bundle expects features that were already preprocessed "
                "(e.g. scaled) as in training; raw features give wrong predictions."
            )
        columns, rows, ids = read_features(cfg.features, spec.columns)
    else:
        if cfg.segments:
            segments, ids = read_segments(cfg.segments)
        elif cfg.audio:
            segments = [Segment(path) for path in cfg.audio]
            ids = [{"file": path} for path in cfg.audio]
        else:
            raise ConfigError("No input: give a feature file, audio files or a segment file")
        extractor = AudioFeatureExtractor(spec)
        columns = extractor.columns
        _info(f"Computing {extractor.spec.feature_set} features of {len(segments)} segments…")
        with ThreadPoolExecutor(cfg.num_threads) as pool:
            rows = list(pool.map(lambda s: extractor.extract(*s), segments))
    _info(f"Predicting {len(rows)} rows on {bundle.provider}…")
    return build_document(bundle, bundle.predict(rows, columns), ids, extractor, source)


def _main_impl() -> None:
    args = parse_args()
    cfg = PredictConfig(
        model_dir=args.model_dir,
        hf_repo=args.hf_repo,
        revision=args.revision,
        features=args.features,
        audio=args.audio,
        segments=args.segments,
        device=args.device,
        num_threads=args.threads,
    )
    try:
        payload = json.dumps(
            run_predict(cfg), ensure_ascii=False, indent=2, allow_nan=False
        ) + "\n"
        if args.output:
            write_text_atomic(Path(args.output), payload)
            _info(f"Wrote {args.output}")
        else:
            write_stdout(payload)
    except SherpaError as exc:
        _error(str(exc))
        raise


def main() -> None:
    _run_cli(_main_impl)


if __name__ == "__main__":
    main()
