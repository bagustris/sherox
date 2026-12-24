"""Feature extraction from audio for ONNX bundles (sherox.predict).

    from sherox.audio_features import AudioFeatureExtractor
    from sherox.bundle import OnnxBundle

    bundle = OnnxBundle("my_bundle")
    extractor = AudioFeatureExtractor(bundle.spec)
    row = extractor.extract("speech.wav", start=0.5, end=2.0)
    bundle.predict(row, extractor.columns)

A model is only valid for features computed exactly as in training, so the
extractor, its version and the sampling rate must match what the bundle
declares.  Audio is never resampled or mixed down here.  Requires the optional
``predict-audio`` extra.
"""
import importlib.metadata
from pathlib import Path
from typing import BinaryIO, Optional, Union

import numpy as np

from . import AudioError, ConfigError
from .audio import _require_soundfile
from .bundle import BundleSpec, load_audio_spec

# Releases that were checked to compute identical features.
_EQUIVALENT_OPENSMILE = {"2.4.2", "2.5.0", "2.5.1", "2.6.0"}
_END_TOLERANCE = 0.01       # seconds; segment lists often have rounded times
_UNKNOWN_FRAMES = 2**63 - 1     # libsndfile's length of e.g. a FLAC written to a pipe


def _require_opensmile():
    try:
        import opensmile  # noqa: PLC0415
    except ImportError as exc:
        raise ConfigError(
            "opensmile is required for audio input. "
            "Install it with: pip install 'sherox[predict-audio]'"
        ) from exc
    return opensmile


def read_segment(
    source: Union[str, Path, BinaryIO],
    sampling_rate: int,
    start: float = 0.0,
    end: Optional[float] = None,
    name: str = "",
) -> np.ndarray:
    """Read a mono file, or a part of it given in seconds, as float32 samples.

    Rounds segment limits to samples like audEERING's audiofile, which
    Nkululeko uses.  ``name`` replaces ``source`` in error messages.
    """
    sf = _require_soundfile()
    name = name or str(source)
    if isinstance(source, (str, Path)) and not Path(source).is_file():
        raise AudioError(f"Audio file not found: {name}")
    try:
        with sf.SoundFile(source) as f:
            if f.channels != 1:
                raise AudioError(
                    f"{name}: expected mono audio, got {f.channels} channels. To keep "
                    "the first channel: ffmpeg -i <in> -af 'pan=mono|c0=c0' <out>.wav"
                )
            if f.samplerate != sampling_rate:
                raise AudioError(
                    f"{name}: the model was trained on {sampling_rate} Hz audio, got "
                    f"{f.samplerate} Hz. Resample it first: "
                    f"ffmpeg -i <in> -ar {sampling_rate} <out>.wav"
                )
            if f.frames == _UNKNOWN_FRAMES:
                raise AudioError(
                    f"{name}: the file does not state its length. Convert it first: "
                    "ffmpeg -i <in> <out>.wav"
                )
            duration = f.frames / sampling_rate
            stop = duration if end is None else end
            if not 0 <= start < stop or stop > duration + _END_TOLERANCE:
                raise AudioError(
                    f"{name}: invalid segment {start:g} s to {stop:g} s "
                    f"(the file has {duration:g} s)"
                )
            f.seek(min(round(start * sampling_rate), f.frames))
            frames = -1 if end is None else round((end - start) * sampling_rate)
            signal = f.read(frames, dtype="float32")
    # soundfile errors are RuntimeErrors, a .raw file is a TypeError, and a wrong
    # length in the header a ValueError or MemoryError.
    except (OSError, RuntimeError, TypeError, ValueError, MemoryError) as exc:
        raise AudioError(f"Could not read audio '{name}': {exc}") from exc
    # openSMILE would convert these to arbitrary 16-bit samples.
    if not np.isfinite(signal).all():
        raise AudioError(f"{name}: the audio contains non-finite samples")
    return signal


class AudioFeatureExtractor:
    """Computes the features a bundle declares; safe to use from several threads."""

    def __init__(self, bundle_spec: BundleSpec) -> None:
        self.spec = load_audio_spec(bundle_spec)
        opensmile = _require_opensmile()
        self.version = importlib.metadata.version("opensmile")
        declared = self.spec.extractor_version
        if self.version != declared and not {self.version, declared} <= _EQUIVALENT_OPENSMILE:
            raise ConfigError(
                f"The model was trained with features of openSMILE {declared}, but "
                f"{self.version} is installed and may compute them differently. "
                f"Install the same version: pip install opensmile=={declared}"
            )
        self._smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet[self.spec.feature_set],
            feature_level=opensmile.FeatureLevel.Functionals,
        )
        self.columns: tuple[str, ...] = tuple(self._smile.feature_names)
        missing = [c for c in bundle_spec.columns if c not in set(self.columns)]
        if missing:
            raise ConfigError(
                f"openSMILE {self.spec.feature_set} does not compute {len(missing)} "
                f"features that the bundle needs, e.g. {', '.join(missing[:5])}"
            )

    def extract(
        self,
        source: Union[str, Path, BinaryIO],
        start: float = 0.0,
        end: Optional[float] = None,
        name: str = "",
    ) -> np.ndarray:
        """Return one feature vector, in the order of ``columns``."""
        name = name or str(source)
        signal = read_segment(source, self.spec.sampling_rate, start, end, name)
        try:
            row = self._smile(signal, self.spec.sampling_rate).reshape(-1)
        except Exception as exc:  # noqa: BLE001 - no common base class
            raise AudioError(f"{name}: feature extraction failed: {exc}") from exc
        # openSMILE returns only NaN if it has no complete frame.  A graph that
        # imputes missing values would turn that into a meaningless prediction.
        if np.isnan(row).all():
            raise AudioError(
                f"{name}: {len(signal) / self.spec.sampling_rate:g} s of audio is too "
                "short to compute features"
            )
        return row
