"""Classification/regression from feature vectors with an ONNX bundle — entry point.

Runs a model that was trained and exported elsewhere (e.g. by Nkululeko).  The
training framework is not needed.

Usage:
    sherox.predict --model-dir ./bundle --features features.csv \\
                   --output predictions.json

    # Print JSON to stdout instead of a file:
    sherox.predict --model-dir ./bundle --features features.csv

The CSV needs a header with the feature names, in any order.  Columns called
``file``, ``start`` and ``end`` are copied to the output to identify the rows.

Requires the optional ``predict`` extra (``pip install 'sherox[predict]'``).
The bundle and JSON formats are documented in PREDICT_MODEL.md.  Logs go to
stderr so that stdout carries only JSON when ``--output`` is omitted.
"""
import argparse
import csv
import json
from pathlib import Path
from typing import Any, Optional

from rich.console import Console
from rich.markup import escape

from . import ConfigError, SherpaError
from .bundle import OnnxBundle, parse_number
from .config import PredictConfig
from .utils import run_cli as _run_cli, write_stdout, write_text_atomic

SCHEMA_VERSION = 1
_ID_COLUMNS = ("file", "start", "end")
_err_console = Console(stderr=True)


def _info(msg: str) -> None:
    _err_console.print(f"[bold green]\\[info][/bold green] {escape(msg)}")


def _warn(msg: str) -> None:
    _err_console.print(f"[bold yellow]\\[warn][/bold yellow] {escape(msg)}")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classification/regression from feature vectors with an ONNX bundle",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model-dir", required=True, metavar="DIR", help="ONNX bundle directory",
    )
    parser.add_argument(
        "--features", required=True, metavar="PATH",
        help="CSV file with a header of feature names and one row per sample",
    )
    parser.add_argument(
        "--output", default="", metavar="PATH",
        help="Write JSON here (default: print to stdout)",
    )
    parser.add_argument(
        "--device", default="cpu", choices=["cpu", "cuda"],
        help="Inference device; an unavailable device is an error",
    )
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for inference")
    return parser.parse_args(argv)


def read_features(
    path: str, required: tuple[str, ...]
) -> tuple[list[str], list[list[float]], list[dict[str, str]]]:
    """Read a feature CSV.

    Returns the names of the feature columns found, their values, and the
    identifying columns of each row.  Columns that are neither are skipped with
    a warning, so they may hold text.
    """
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"Feature file not found: {path}")
    try:
        with p.open(encoding="utf-8-sig", newline="") as f:
            # strict: otherwise an unclosed quote swallows all following rows.
            reader = csv.reader(f, strict=True)
            header = next(reader, [])
            table = [(reader.line_num, row) for row in reader]
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise ConfigError(f"Could not read features '{path}': {exc}") from exc
    if len(header) == 1:
        blank = next((line for line, row in table if not row), None)
        if blank is not None:
            raise ConfigError(
                f"{path}, line {blank}: blank line in a file with one column. Write "
                'a missing value as "" (two quotes), or delete the line.'
            )
    table = [(line, row) for line, row in table if row]
    if not table:
        raise ConfigError(f"Feature file has no data rows: {path}")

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
        if len(row) != len(header):
            raise ConfigError(
                f"{path}, line {line}: expected {len(header)} values, got {len(row)}"
            )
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


def run_predict(cfg: PredictConfig) -> dict[str, Any]:
    """Run the bundle on the feature file and return the JSON document."""
    bundle = OnnxBundle(cfg.model_dir, device=cfg.device, num_threads=cfg.num_threads)
    spec = bundle.spec
    if spec.input_stage == "transformed":
        _warn(
            "This bundle expects features that were already preprocessed "
            "(e.g. scaled) as in training; raw features give wrong predictions."
        )
    columns, rows, ids = read_features(cfg.features, spec.columns)
    _info(f"Predicting {len(rows)} rows on {bundle.provider}…")
    result = bundle.predict(rows, columns)

    predictions = []
    for i, prediction in enumerate(result.predictions):
        entry: dict[str, Any] = {"index": i, **ids[i], "prediction": prediction}
        for name in ("probabilities", "scores"):
            matrix = getattr(result, name)
            if matrix is not None:
                entry[name] = dict(zip(result.classes, matrix[i].tolist()))
        predictions.append(entry)
    # Shown because other tools may report the value without this factor.
    scale = {} if spec.target_factor == 1 else {"target_divide_by": spec.target_factor}
    return {
        "schema_version": SCHEMA_VERSION,
        "task": spec.task,
        "target": spec.target,
        "model_type": spec.model_type,
        "model_sha256": spec.model_sha256,
        "input_stage": spec.input_stage,
        **scale,
        "provider": bundle.provider,
        "classes": list(spec.class_labels),
        "predictions": predictions,
    }


def _main_impl() -> None:
    args = parse_args()
    cfg = PredictConfig(
        model_dir=args.model_dir,
        features=args.features,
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
        _err_console.print(f"[bold red]\\[error][/bold red] {escape(str(exc))}")
        raise


def main() -> None:
    _run_cli(_main_impl)


if __name__ == "__main__":
    main()
