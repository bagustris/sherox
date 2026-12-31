"""Portable ONNX bundles: validation and fixed-size feature-vector inference.

A bundle is a directory with a ``manifest.json``, a ``feature_schema.json`` and
one self-contained ONNX graph.  The contract is documented in PREDICT_MODEL.md;
it extends the Nkululeko bundle manifest but does not depend on Nkululeko.
Extraction of the features from audio is in ``audio_features.py``.

    from sherox.bundle import OnnxBundle

    bundle = OnnxBundle("my_bundle")
    result = bundle.predict(rows, columns=["f0_mean", "loudness_mean"])
    result.predictions      # ["anger", "neutral", ...] or [0.12, ...]

Everything the graph does not state about itself (what an output means, which
column is which class) must be declared in the manifest.  Anything missing or
inconsistent is an error: nothing is guessed, zero-filled or unpickled.
"""
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Optional, Sequence, Union

import numpy as np

from . import ConfigError, ModelNotFoundError

SUPPORTED_MAJOR = 2
TASKS = ("classification", "regression")

_ORT_TYPES = {
    "float32": "tensor(float)",
    "float64": "tensor(double)",
    "int32": "tensor(int32)",
    "int64": "tensor(int64)",
    "string": "tensor(string)",
}
_ZIPMAP_KEYS = {"int64": int, "string": str}
_TASK_ROLES = {
    "classification": ("label", "probabilities", "scores"),
    "regression": ("value",),
}
_SOURCE_ROLES = {
    "label": ("label",),
    "argmax": ("probabilities", "scores"),
    "value": ("value",),
}
_PROVIDERS = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}
_BATCH_ROWS = 1024
_PROBABILITY_TOLERANCE = 1e-3


# ── Manifest ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class OutputSpec:
    """One declared graph output."""

    name: str
    role: str   # label | probabilities | scores | value
    kind: str   # tensor | zipmap
    dtype: str
    shape: Optional[tuple[Optional[int], ...]] = None   # if declared; None = dynamic axis


@dataclass(frozen=True)
class BundleSpec:
    """Validated contents of ``manifest.json`` and ``feature_schema.json``."""

    version: str
    task: str
    target: str
    model_type: str
    model_path: Path
    model_sha256: str
    columns: tuple[str, ...]
    class_ids: tuple[Union[int, str], ...]
    class_labels: tuple[str, ...]
    input_name: str
    input_dtype: str
    batch_size: Optional[int]   # None = dynamic batch axis
    outputs: tuple[OutputSpec, ...]
    prediction_source: str
    prediction_output: str
    input_stage: str            # raw | transformed
    allow_nan: bool
    target_factor: float        # multiplies regression outputs
    manifest: dict[str, Any] = field(repr=False, compare=False)


def _get(obj: dict, key: str, kind: type, where: str) -> Any:
    if key not in obj:
        raise ConfigError(f"Invalid bundle: {where} is missing '{key}'")
    value = obj[key]
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise ConfigError(
            f"Invalid bundle: '{key}' in {where} must be of type {kind.__name__}"
        )
    return value


def _choice(obj: dict, key: str, allowed: Sequence[str], where: str) -> str:
    value = _get(obj, key, str, where)
    if value not in allowed:
        raise ConfigError(
            f"Unsupported bundle: '{key}' in {where} is '{value}' "
            f"(supported: {', '.join(allowed)})"
        )
    return value


def _parse_json(data: bytes, name: str) -> dict:
    try:
        obj = json.loads(data.decode("utf-8"))
    except ValueError as exc:
        raise ConfigError(f"Invalid bundle: {name} is not valid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ConfigError(f"Invalid bundle: {name} must contain a JSON object")
    return obj


def _artifact_name(manifest: dict, key: str) -> str:
    """Return the relative name of an artifact inside the bundle.

    The check is lexical on purpose: Hugging Face snapshots are symlinks, so
    resolving the path would reject legitimate files.
    """
    artifacts = _get(manifest, "artifacts", dict, "manifest.json")
    name = _get(artifacts, key, str, "manifest.artifacts")
    posix = PurePosixPath(name)
    if (
        not name
        or "\\" in name
        or posix.is_absolute()
        or PureWindowsPath(name).drive
        or ".." in posix.parts
    ):
        raise ConfigError(f"Invalid bundle: unsafe artifact path '{name}'")
    return name


def _artifact_path(root: Path, manifest: dict, key: str) -> tuple[str, Path]:
    name = _artifact_name(manifest, key)
    path = root / name
    if not path.is_file():
        raise ModelNotFoundError(f"Bundle artifact not found: {path}")
    return name, path


def artifact_names(manifest_json: bytes) -> list[str]:
    """Return the files that inference needs besides ``manifest.json``.

    Lets a downloader fetch nothing else, and refuse an unsupported bundle
    before it downloads the model.
    """
    manifest = _parse_json(manifest_json, "manifest.json")
    _check_version(manifest)
    return [_artifact_name(manifest, key) for key in ("feature_schema", "model")]


def _read_verified(path: Path, name: str, expected: str) -> bytes:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ModelNotFoundError(f"Could not read bundle artifact '{path}': {exc}") from exc
    if hashlib.sha256(data).hexdigest() != expected.lower():
        raise ConfigError(
            f"Checksum mismatch for '{name}': the file is corrupt or was changed "
            f"after export ({path})"
        )
    return data


def _check_version(manifest: dict) -> str:
    version = _get(manifest, "bundle_version", str, "manifest.json")
    major = version.split(".")[0]
    if major == "1":
        raise ConfigError(
            "This is a native (pickle) bundle, which sherox does not load. "
            "Re-export the model as an ONNX bundle."
        )
    if major != str(SUPPORTED_MAJOR):
        raise ConfigError(
            f"Unsupported bundle_version '{version}' (supported: {SUPPORTED_MAJOR}.x)"
        )
    _choice(manifest, "format", ("onnx",), "manifest.json")
    return version


def _parse_columns(schema: dict) -> tuple[str, ...]:
    raw = _get(schema, "columns", list, "feature_schema.json")
    count = _get(schema, "num_features", int, "feature_schema.json")
    # Embedding extractors name their columns 0, 1, 2, …; a CSV header cannot
    # tell those from strings, so names are always compared as strings.
    columns = tuple(str(c) for c in raw)
    if not columns:
        raise ConfigError("Invalid bundle: feature_schema.json lists no columns")
    if len(columns) != count:
        raise ConfigError(
            f"Invalid bundle: num_features is {count} but {len(columns)} columns are listed"
        )
    if len(set(columns)) != len(columns):
        raise ConfigError("Invalid bundle: feature_schema.json has duplicate columns")
    return columns


def _parse_classes(manifest: dict) -> tuple[tuple, tuple[str, ...]]:
    ids, labels = [], []
    for i, entry in enumerate(_get(manifest, "classes", list, "manifest.json")):
        where = f"manifest.classes[{i}]"
        if not isinstance(entry, dict):
            raise ConfigError(f"Invalid bundle: {where} must be an object")
        labels.append(_get(entry, "label", str, where))
        ids.append(_get(entry, "id", int if isinstance(entry.get("id"), int) else str, where))
    if len(ids) < 2:
        raise ConfigError("Invalid bundle: classification needs at least two classes")
    if len({type(i) for i in ids}) != 1:
        raise ConfigError("Invalid bundle: class ids must be all integers or all strings")
    if len(set(ids)) != len(ids) or len(set(labels)) != len(labels):
        raise ConfigError("Invalid bundle: class ids and labels must be unique")
    return tuple(ids), tuple(labels)


def _parse_output_shape(
    entry: dict, role: str, batch_size: Optional[int], class_ids: tuple, where: str
) -> Optional[tuple[Optional[int], ...]]:
    """Return the shape of a tensor output, which a manifest need not declare."""
    shape = entry.get("shape")
    if shape is None:
        return None
    if not isinstance(shape, list) or any(type(d) not in (int, type(None)) for d in shape):
        raise ConfigError(f"Invalid bundle: 'shape' in {where} must list integers or null")
    per_class = role in ("probabilities", "scores")
    width = len(class_ids) if per_class else 1
    if (
        not (len(shape) == 2 or (len(shape) == 1 and not per_class))
        or shape[0] not in (None, batch_size)
        or shape[1:] not in ([], [None], [width])
    ):
        raise ConfigError(
            f"Invalid bundle: shape {shape} in {where} does not match [batch, {width}]"
        )
    return tuple(shape)


def _parse_outputs(
    onnx: dict, task: str, batch_size: Optional[int], class_ids: tuple
) -> tuple[OutputSpec, ...]:
    outputs = []
    for i, entry in enumerate(_get(onnx, "outputs", list, "manifest.onnx")):
        where = f"manifest.onnx.outputs[{i}]"
        if not isinstance(entry, dict):
            raise ConfigError(f"Invalid bundle: {where} must be an object")
        role = _choice(entry, "role", _TASK_ROLES[task], where)
        kind = _choice(entry, "kind", ("tensor", "zipmap"), where)
        dtypes = ("float32", "float64")
        if role == "label":
            dtypes = ("string",) if isinstance(class_ids[0], str) else ("int64", "int32")
        if kind == "zipmap" and (role not in ("probabilities", "scores")):
            raise ConfigError(f"Invalid bundle: {where} with role '{role}' cannot be a zipmap")
        outputs.append(
            OutputSpec(
                _get(entry, "name", str, where), role, kind,
                _choice(entry, "dtype", dtypes, where),
                None if kind == "zipmap"
                else _parse_output_shape(entry, role, batch_size, class_ids, where),
            )
        )
    for what, values in (("names", [o.name for o in outputs]),
                         ("roles", [o.role for o in outputs])):
        if len(set(values)) != len(values):
            raise ConfigError(f"Invalid bundle: duplicate output {what} in manifest.onnx")
    return tuple(outputs)


def _parse_preprocessing(manifest: dict) -> tuple[str, bool]:
    where = "manifest.preprocessing"
    pre = _get(manifest, "preprocessing", dict, "manifest.json")
    stage = _choice(pre, "input_stage", ("raw", "transformed"), where)
    embedded = _get(pre, "embedded", list, where)
    external = _get(pre, "external", list, where)
    allow_nan = _choice(pre, "nan", ("reject", "graph"), where) == "graph"
    if external:
        raise ConfigError(
            f"Unsupported bundle: preprocessing outside the ONNX graph ({external}). "
            "Export the fitted transforms inside the graph."
        )
    scale = None
    if "features" in manifest:
        scale = _get(manifest, "features", dict, "manifest.json").get("scale")
    if stage == "raw" and scale and scale not in embedded:
        raise ConfigError(
            f"Invalid bundle: the model was trained with '{scale}' scaling, but the "
            "manifest does not list it as embedded in the graph"
        )
    return stage, allow_nan


def _parse_target_factor(manifest: dict, task: str) -> float:
    """Return the factor that brings a regression output back to its scale."""
    if task != "regression" or "target_divide_by" not in manifest:
        return 1.0
    factor = manifest["target_divide_by"]
    if (
        isinstance(factor, bool)
        or not isinstance(factor, (int, float))
        or not math.isfinite(factor)
        or factor == 0
    ):
        raise ConfigError(
            f"Invalid bundle: target_divide_by must be a finite, non-zero number, "
            f"got {factor!r}"
        )
    return float(factor)


def load_spec(model_dir: Union[str, Path]) -> BundleSpec:
    """Read and validate the bundle metadata, without touching the ONNX graph."""
    root = Path(model_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ModelNotFoundError(f"Not a bundle directory (no manifest.json): {root}")
    try:
        manifest = _parse_json(manifest_path.read_bytes(), "manifest.json")
    except OSError as exc:
        raise ModelNotFoundError(f"Could not read '{manifest_path}': {exc}") from exc

    version = _check_version(manifest)
    task = _choice(manifest, "task", TASKS, "manifest.json")
    target = _get({"target": "", **manifest}, "target", str, "manifest.json")
    if manifest.get("targets"):
        targets = _get(manifest, "targets", list, "manifest.json")
        if len(targets) > 1:
            raise ConfigError(
                f"Unsupported bundle: it has several targets ({targets}). "
                "Export one model per target."
            )
        if not isinstance(targets[0], str) or target not in ("", targets[0]):
            raise ConfigError(
                f"Invalid bundle: targets {targets} does not match target '{target}'"
            )
        target = targets[0]

    checksums = _get(manifest, "checksums", dict, "manifest.json")
    model_name, model_path = _artifact_path(root, manifest, "model")
    schema_name, schema_path = _artifact_path(root, manifest, "feature_schema")
    model_sha256 = _get(checksums, model_name, str, "manifest.checksums")
    schema_sha256 = _get(checksums, schema_name, str, "manifest.checksums")
    columns = _parse_columns(
        _parse_json(_read_verified(schema_path, schema_name, schema_sha256), schema_name)
    )

    class_ids, class_labels = (
        _parse_classes(manifest) if task == "classification" else ((), ())
    )

    onnx = _get(manifest, "onnx", dict, "manifest.json")
    graph_input = _get(onnx, "input", dict, "manifest.onnx")
    shape = _get(graph_input, "shape", list, "manifest.onnx.input")
    # type() and not ==, because JSON 1.0 and true both equal 1.
    if len(shape) != 2 or type(shape[1]) is not int or shape[1] != len(columns):
        raise ConfigError(
            f"Invalid bundle: input shape {shape} does not match "
            f"[batch, {len(columns)}] from the feature schema"
        )
    if shape[0] is not None and (type(shape[0]) is not int or shape[0] != 1):
        raise ConfigError(
            f"Unsupported bundle: fixed batch size {shape[0]} (use a dynamic batch axis)"
        )
    outputs = _parse_outputs(onnx, task, shape[0], class_ids)

    prediction = _get(manifest, "prediction", dict, "manifest.json")
    sources = ("label", "argmax") if task == "classification" else ("value",)
    source = _choice(prediction, "source", sources, "manifest.prediction")
    pred_output = _get(prediction, "output", str, "manifest.prediction")
    role = next((o.role for o in outputs if o.name == pred_output), None)
    if role not in _SOURCE_ROLES[source]:
        raise ConfigError(
            f"Invalid bundle: prediction source '{source}' needs an output with role "
            f"{' or '.join(_SOURCE_ROLES[source])}, but '{pred_output}' "
            + ("is not declared" if role is None else f"has role '{role}'")
        )
    stage, allow_nan = _parse_preprocessing(manifest)

    return BundleSpec(
        version=version,
        task=task,
        target=target,
        model_type=str(manifest.get("model_type", "")),
        model_path=model_path,
        model_sha256=model_sha256,
        columns=columns,
        class_ids=class_ids,
        class_labels=class_labels,
        input_name=_get(graph_input, "name", str, "manifest.onnx.input"),
        input_dtype=_choice(
            graph_input, "dtype", ("float32", "float64"), "manifest.onnx.input"
        ),
        batch_size=shape[0],
        outputs=outputs,
        prediction_source=source,
        prediction_output=pred_output,
        input_stage=stage,
        allow_nan=allow_nan,
        target_factor=_parse_target_factor(manifest, task),
        manifest=manifest,
    )


def verify_files(model_dir: Union[str, Path]) -> None:
    """Validate the metadata and compare all files with their checksums."""
    spec = load_spec(model_dir)
    _read_verified(spec.model_path, spec.model_path.name, spec.model_sha256)


# ── Audio input ──────────────────────────────────────────────────────────────

# openSMILE sets whose features were compared with Nkululeko's (PREDICT_MODEL.md).
AUDIO_FEATURE_SETS = ("eGeMAPSv02", "eGeMAPSv01a", "GeMAPSv01a", "ComParE_2016")
_AUDIO_KEYS = {
    "type", "set", "level", "sampling_rate", "granularity", "extractor_versions",
    # Applied to the features after extraction, or without effect on openSMILE
    # functionals: the graph scales, and the feature schema lists a selection.
    "scale", "features", "pooling", "nan_strategy",
}
_GRANULARITY = "one vector per file or segment"


@dataclass(frozen=True)
class AudioSpec:
    """How to compute a bundle's features from audio, as declared by its manifest."""

    extractor: str          # opensmile
    extractor_version: str
    feature_set: str
    feature_level: str
    sampling_rate: int


def load_audio_spec(spec: BundleSpec) -> AudioSpec:
    """Read the feature extraction from the manifest's ``features`` section.

    Separate from :func:`load_spec`, because a bundle without a supported
    extractor is still valid for ready-made features.  Everything that can
    change the features must be declared and supported; otherwise this raises
    :class:`ConfigError`.
    """
    where = "manifest.features"
    hint = " Compute the features as in training and pass those instead of audio."

    def unsupported(why: str) -> ConfigError:
        return ConfigError(f"This bundle does not support audio input: {why}.{hint}")

    if spec.input_stage != "raw":
        raise unsupported("its features need preprocessing outside the ONNX graph")
    features = spec.manifest.get("features")
    if not isinstance(features, dict):
        raise unsupported("its manifest does not describe the feature extraction")
    if features.get("omitted_settings"):
        raise unsupported(
            f"the exporter left out feature settings ({features['omitted_settings']})"
        )
    if features.get("type") != ["os"]:
        raise unsupported(
            f"feature type {features.get('type')} is not available (only ['os'], openSMILE)"
        )
    if features.get("set") not in AUDIO_FEATURE_SETS:
        raise unsupported(
            f"openSMILE set '{features.get('set')}' is not available "
            f"(only {', '.join(AUDIO_FEATURE_SETS)})"
        )
    if str(features.get("level")).lower() != "functionals":     # openSMILE: Functionals
        raise unsupported(
            f"feature level '{features.get('level')}' is not available (only 'functionals')"
        )
    if features.get("granularity", _GRANULARITY) != _GRANULARITY:
        raise unsupported(f"unknown granularity '{features['granularity']}'")
    unknown = sorted(set(features) - _AUDIO_KEYS - {"omitted_settings"})
    if unknown:
        raise unsupported(f"unknown feature settings: {', '.join(unknown)}")
    rate = features.get("sampling_rate")
    if type(rate) is not int or rate <= 0:
        raise unsupported(
            f"'sampling_rate' in {where} is {rate!r}, so the sampling rate of the "
            "training audio is mixed or unknown"
        )
    versions = features.get("extractor_versions")
    version = versions.get("opensmile") if isinstance(versions, dict) else None
    if not isinstance(version, str) or not version:
        raise unsupported(f"'extractor_versions' in {where} does not state the "
                          "openSMILE version")
    return AudioSpec("opensmile", version, features["set"], "functionals", rate)


# ── External tensor data ─────────────────────────────────────────────────────

# Protobuf fields that can lead from a ModelProto to a TensorProto.
_ONNX_CHILDREN = {
    "model": {7: "graph", 20: "training", 25: "function"},
    "training": {1: "graph", 2: "graph"},
    "function": {7: "node", 11: "attribute"},
    "graph": {1: "node", 5: "tensor", 15: "sparse"},
    "node": {5: "attribute"},
    "attribute": {
        5: "tensor", 6: "graph", 10: "tensor", 11: "graph", 22: "sparse", 23: "sparse",
    },
    "sparse": {1: "tensor", 2: "tensor"},
}
_TENSOR_EXTERNAL_FIELDS = (13, 14)     # external_data, data_location
# Tree models store millions of numbers as separate fields; skip them in bulk.
_NUMBER_RUN = re.compile(rb"(?:\x3d.{4})+|(?:\x40[\x80-\xff]*[\x00-\x7f])+", re.DOTALL)


def _read_varint(data: bytes, pos: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, pos
        shift += 7
        if shift >= 70:
            raise ValueError("invalid protobuf number")


def _uses_external_data(data: bytes, start: int, end: int, kind: str = "model") -> bool:
    """Tell whether a serialized ONNX message refers to tensor data in other files.

    onnxruntime reads such files itself, unverified and, for a graph loaded from
    memory, relative to the working directory.  This reads just enough of the
    protobuf encoding to find them, so that the ``onnx`` package is not needed.
    """
    children = _ONNX_CHILDREN.get(kind, {})
    pos = start
    while pos < end:
        if kind == "attribute":
            run = _NUMBER_RUN.match(data, pos, end)
            if run:
                pos = run.end()
                continue
        tag, pos = _read_varint(data, pos)
        number, wire_type = tag >> 3, tag & 7
        if number == 0:
            raise ValueError("invalid protobuf field")
        if wire_type == 0:
            value, pos = _read_varint(data, pos)
            size = 0
        elif wire_type == 2:
            size, pos = _read_varint(data, pos)
            value = size
        elif wire_type in (1, 5):
            size, value = (8 if wire_type == 1 else 4), 1
        else:
            raise ValueError(f"unexpected protobuf wire type {wire_type}")
        if pos + size > end:
            raise ValueError("truncated protobuf message")
        if kind == "tensor" and number in _TENSOR_EXTERNAL_FIELDS and value:
            return True
        if wire_type == 2 and number in children:
            if _uses_external_data(data, pos, pos + size, children[number]):
                return True
        pos += size
    return False


# ── Inference ────────────────────────────────────────────────────────────────

@dataclass
class PredictionResult:
    """Predictions for a batch; row order matches the input."""

    predictions: list[Union[str, float]]
    classes: tuple[str, ...] = ()                  # column order of the arrays below
    probabilities: Optional[np.ndarray] = None     # (rows, classes), if the model has them
    scores: Optional[np.ndarray] = None            # raw decision values, not probabilities


def _require_onnxruntime():
    try:
        import onnxruntime  # noqa: PLC0415
    except ImportError as exc:
        raise ConfigError(
            "onnxruntime is required for bundle inference. "
            "Install it with: pip install 'sherox[predict]'"
        ) from exc
    return onnxruntime


class OnnxBundle:
    """A validated bundle with a ready ONNX Runtime session."""

    def __init__(
        self, model_dir: Union[str, Path], device: str = "cpu", num_threads: int = 4
    ) -> None:
        if device not in _PROVIDERS:
            raise ConfigError(f"--device must be 'cpu' or 'cuda', got '{device}'")
        if num_threads <= 0:
            raise ConfigError(f"--threads must be > 0, got {num_threads}")
        self.spec = load_spec(model_dir)
        self._session = self._create_session(device, num_threads)
        self.provider: str = self._session.get_providers()[0]
        self._check_graph()

    def _create_session(self, device: str, num_threads: int):
        ort = _require_onnxruntime()
        provider = _PROVIDERS[device]
        if provider not in ort.get_available_providers():
            raise ConfigError(
                f"--device {device} requested but onnxruntime has no "
                f"{provider}. Install onnxruntime-gpu or use --device cpu."
            )
        spec = self.spec
        # Loading the verified bytes (not the path), and only if they are the whole
        # model, guarantees that what runs is what was checksummed.
        model = _read_verified(spec.model_path, spec.model_path.name, spec.model_sha256)
        try:
            external = _uses_external_data(model, 0, len(model))
        except (ValueError, IndexError, RecursionError) as exc:
            raise ConfigError(
                f"'{spec.model_path.name}' is not a valid ONNX file: {exc}"
            ) from exc
        if external:
            raise ConfigError(
                f"Unsupported bundle: '{spec.model_path.name}' keeps weights in other "
                "files, which are not verified. Export the model as a single file."
            )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        hint = ""
        if device != "cpu":
            # Otherwise onnxruntime quietly runs on the CPU whatever the provider
            # does not implement, which is most of a scikit-learn model.
            opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            hint = f" The whole graph must run on {provider}; if it cannot, use --device cpu."
        try:
            # By default a provider failure, now or in run(), prints to stdout and
            # continues on the CPU.  Older versions ignore enable_fallback here and
            # need disable_fallback() for run().
            session = ort.InferenceSession(
                model, sess_options=opts, providers=[provider], enable_fallback=0
            )
            session.disable_fallback()
        except Exception as exc:  # noqa: BLE001 - onnxruntime has no common base class
            raise ConfigError(
                f"onnxruntime {ort.__version__} could not load the bundle's graph "
                f"(declared opset: {spec.manifest['onnx'].get('opset', 'unknown')}): {exc}{hint}"
            ) from exc
        # A listed provider can still fail to initialise, and onnxruntime then
        # continues on the CPU without raising.
        if session.get_providers()[0] != provider:
            raise ConfigError(f"onnxruntime could not start {provider}. Use --device cpu.")
        return session

    def _check_graph(self) -> None:
        """Compare the manifest's declared inputs and outputs with the graph."""
        spec = self.spec
        inputs = self._session.get_inputs()
        if [i.name for i in inputs] != [spec.input_name]:
            raise ConfigError(
                f"Graph inputs {[i.name for i in inputs]} do not match the declared "
                f"input '{spec.input_name}'"
            )
        graph_input = inputs[0]
        if graph_input.type != _ORT_TYPES[spec.input_dtype]:
            raise ConfigError(
                f"Graph input is {graph_input.type} but the manifest declares "
                f"{spec.input_dtype}"
            )
        # Dynamic axes are reported as None or a symbolic name.
        dims = [d if isinstance(d, int) else None for d in graph_input.shape]
        if (
            len(dims) != 2
            or dims[0] != spec.batch_size
            or dims[1] not in (None, len(spec.columns))
        ):
            raise ConfigError(
                f"Graph input shape {graph_input.shape} does not match the declared "
                f"[{spec.batch_size}, {len(spec.columns)}]"
            )
        graph_outputs = {o.name: o for o in self._session.get_outputs()}
        for out in spec.outputs:
            graph_output = graph_outputs.get(out.name)
            if graph_output is None:
                raise ConfigError(
                    f"Declared output '{out.name}' is not in the graph "
                    f"(graph outputs: {', '.join(graph_outputs)})"
                )
            expected = _ORT_TYPES[out.dtype]
            if out.kind == "zipmap":
                key = "string" if isinstance(spec.class_ids[0], str) else "int64"
                expected = f"seq(map({key},{expected}))"
            if graph_output.type != expected:
                raise ConfigError(
                    f"Graph output '{out.name}' is {graph_output.type} but the manifest "
                    f"declares {expected}"
                )
            if out.shape is None or not graph_output.shape:     # not declared, or not known
                continue
            if len(out.shape) != len(graph_output.shape) or any(
                isinstance(actual, int) and declared not in (None, actual)
                for declared, actual in zip(out.shape, graph_output.shape)
            ):
                raise ConfigError(
                    f"Graph output '{out.name}' has shape {graph_output.shape} but the "
                    f"manifest declares {list(out.shape)}"
                )

    def _prepare(self, rows: Any, columns: Sequence[str]) -> np.ndarray:
        """Order ``rows`` by the schema and convert them to the graph's dtype."""
        spec = self.spec
        names = [str(c) for c in columns]
        # Unused columns may hold anything, so nothing is converted or checked
        # before the model's own columns are selected.
        table = rows if isinstance(rows, np.ndarray) else np.asarray(rows, dtype=object)
        if table.ndim == 1:
            table = table[np.newaxis, :]
        if table.ndim != 2 or table.shape[1] != len(names):
            raise ConfigError(
                f"Features have shape {table.shape} but {len(names)} column names were given"
            )
        if table.shape[0] == 0:
            raise ConfigError("No feature rows to predict")
        index: dict[str, int] = {}
        dupes = set()
        wanted = set(spec.columns)
        for i, name in enumerate(names):
            if name in wanted and index.setdefault(name, i) != i:
                dupes.add(name)
        if dupes:
            raise ConfigError(f"Duplicate feature columns: {', '.join(sorted(dupes)[:5])}")
        missing = [c for c in spec.columns if c not in index]
        if missing:
            raise ConfigError(
                f"{len(missing)} of {len(spec.columns)} required features are missing: "
                f"{', '.join(missing[:5])}{' …' if len(missing) > 5 else ''}"
            )
        table = table[:, [index[c] for c in spec.columns]]
        try:
            if table.dtype.kind in "OSU" and any(
                isinstance(v, (str, bytes)) for v in table.flat
            ):
                raise ValueError("the table contains text")
            data = table.astype(np.float64)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"Features must be numeric: {exc}") from exc
        with np.errstate(over="ignore"):
            data = data.astype(spec.input_dtype)
        # Checked after the cast: a finite float64 can overflow float32.
        bad = np.isinf(data) if spec.allow_nan else ~np.isfinite(data)
        if bad.any():
            row, col = (int(i) for i in np.argwhere(bad)[0])
            raise ConfigError(
                f"Unexpected non-finite value ({data[row, col]}) in feature "
                f"'{spec.columns[col]}', row {row}"
            )
        return data

    def predict(self, rows: Any, columns: Sequence[str]) -> PredictionResult:
        """Predict one row (1-D) or a batch (2-D) of named features.

        ``columns`` names the features in ``rows``.  They may be in any order
        and may include extra columns of any type, which are ignored; a missing
        one raises :class:`ConfigError`.  Regression values are on the original
        scale of the target: ``target_divide_by`` is already undone.
        """
        data = self._prepare(rows, columns)
        step = self.spec.batch_size or _BATCH_ROWS
        parts: dict[str, list[np.ndarray]] = {o.role: [] for o in self.spec.outputs}
        names = [o.name for o in self.spec.outputs]
        for start in range(0, len(data), step):
            chunk = data[start:start + step]
            try:
                raw = self._session.run(names, {self.spec.input_name: chunk})
            except Exception as exc:  # noqa: BLE001
                raise ConfigError(f"ONNX inference failed: {exc}") from exc
            for out, value in zip(self.spec.outputs, raw):
                parts[out.role].append(self._read_output(out, value, len(chunk)))
        return self._build_result({r: np.concatenate(p) for r, p in parts.items()})

    def _read_output(self, out: OutputSpec, value: Any, rows: int) -> np.ndarray:
        """Return ``(rows,)`` for labels/values, ``(rows, classes)`` otherwise."""
        ids = self.spec.class_ids
        if out.kind == "zipmap":
            # Look values up by class id; the dict order carries no meaning.
            if len(value) != rows or any(set(row) != set(ids) for row in value):
                raise ConfigError(
                    f"Output '{out.name}' does not contain exactly the declared classes"
                )
            arr = np.array([[row[i] for i in ids] for row in value], dtype=out.dtype)
        else:
            arr = np.asarray(value)
        if out.role in ("label", "value"):
            if arr.shape not in ((rows,), (rows, 1)):
                raise ConfigError(
                    f"Output '{out.name}' has shape {arr.shape}, expected ({rows},)"
                )
            arr = arr.reshape(rows)
        elif arr.shape != (rows, len(ids)):
            raise ConfigError(
                f"Output '{out.name}' has shape {arr.shape}, expected ({rows}, {len(ids)})"
            )
        if out.role != "label" and not np.isfinite(arr).all():
            raise ConfigError(f"Output '{out.name}' contains non-finite values")
        if out.role == "probabilities" and (
            arr.min() < -_PROBABILITY_TOLERANCE
            or np.abs(arr.sum(axis=1) - 1).max() > _PROBABILITY_TOLERANCE
        ):
            raise ConfigError(
                f"Output '{out.name}' is declared as probabilities but its rows are not "
                "a distribution (use role 'scores' for decision values)"
            )
        return arr

    def _build_result(self, by_role: dict[str, np.ndarray]) -> PredictionResult:
        spec = self.spec
        if spec.prediction_source == "value":
            values = [float(v) * spec.target_factor for v in by_role["value"]]
            if not all(map(math.isfinite, values)):
                raise ConfigError("Predictions overflow when multiplied by target_divide_by")
            return PredictionResult(values)
        # Checked even if the prediction does not use this output: an unknown id
        # means that "classes" does not describe this graph.
        by_label = None
        if "label" in by_role:
            to_label = dict(zip(spec.class_ids, spec.class_labels))
            try:
                by_label = [to_label[i] for i in by_role["label"].tolist()]
            except KeyError as exc:
                raise ConfigError(
                    f"The model predicted class id {exc}, which the manifest does not declare"
                ) from exc
        if spec.prediction_source == "argmax":
            role = next(o.role for o in spec.outputs if o.name == spec.prediction_output)
            labels = [spec.class_labels[i] for i in by_role[role].argmax(axis=1)]
        else:
            labels = by_label
        return PredictionResult(
            labels, spec.class_labels, by_role.get("probabilities"), by_role.get("scores")
        )


def parse_number(text: str) -> float:
    """Parse one table cell; an empty cell is NaN (a missing value)."""
    if "_" in text:      # float() would read the typo "1_5" as 15
        raise ValueError(f"not a number: {text!r}")
    return float(text) if text.strip() else math.nan
