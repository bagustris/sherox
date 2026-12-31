from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import ConfigError
from .audio import SAMPLE_RATE
from .config import Config

_SHERPA_ONNX_IMPORT_ERROR = (
    "sherpa-onnx is required for ASR and diarization features. "
    "Install it with: pip install sherpa-onnx"
)


class _MissingSherpaSymbol:
    def __call__(self, *args, **kwargs):
        raise RuntimeError(_SHERPA_ONNX_IMPORT_ERROR)

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return self


class _MissingSherpaOnnxProxy(SimpleNamespace):
    def __init__(self):
        super().__init__(
            VadModelConfig=_MissingSherpaSymbol(),
            SileroVadModelConfig=_MissingSherpaSymbol(),
            TenVadModelConfig=_MissingSherpaSymbol(),
            VoiceActivityDetector=_MissingSherpaSymbol(),
            OnlineRecognizer=_MissingSherpaSymbol(),
            OfflineRecognizer=_MissingSherpaSymbol(),
            OfflineSpeakerDiarizationConfig=_MissingSherpaSymbol(),
            OfflineSpeakerSegmentationModelConfig=_MissingSherpaSymbol(),
            OfflineSpeakerSegmentationPyannoteModelConfig=_MissingSherpaSymbol(),
            SpeakerEmbeddingExtractorConfig=_MissingSherpaSymbol(),
            FastClusteringConfig=_MissingSherpaSymbol(),
            OfflineSpeakerDiarization=_MissingSherpaSymbol(),
            OfflinePunctuationConfig=_MissingSherpaSymbol(),
            OfflinePunctuationModelConfig=_MissingSherpaSymbol(),
            OfflinePunctuation=_MissingSherpaSymbol(),
        )

    def __getattr__(self, name):
        raise RuntimeError(_SHERPA_ONNX_IMPORT_ERROR)


try:
    import sherpa_onnx
except ImportError:  # pragma: no cover - depends on environment
    sherpa_onnx = _MissingSherpaOnnxProxy()


def _require_sherpa_onnx():
    global sherpa_onnx
    if sherpa_onnx is not None and not isinstance(
        sherpa_onnx, _MissingSherpaOnnxProxy
    ):
        return sherpa_onnx
    try:
        import sherpa_onnx as _sherpa_onnx  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(_SHERPA_ONNX_IMPORT_ERROR) from exc
    sherpa_onnx = _sherpa_onnx
    return sherpa_onnx


def _find(directory: Path, pattern: str) -> str:
    """Return the first file matching glob pattern inside directory."""
    matches = sorted(directory.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No file matching '{pattern}' in {directory}")
    return str(matches[0])


# ── Online (streaming) model type routing ────────────────────────────────────
# Supported --model-type values for online mode:
#   transducer variants : "" (auto), transducer, zipformer, zipformer2, conformer, lstm
#   paraformer          : streaming paraformer (encoder + decoder, no joiner)
#   ctc                 : generic online CTC
#   wenet_ctc           : WeNet CTC models
#   zipformer2_ctc      : Zipformer2 CTC models

_ONLINE_PARAFORMER = {"paraformer"}
_ONLINE_CTC = {"ctc"}
_ONLINE_WENET_CTC = {"wenet_ctc"}
_ONLINE_ZIPFORMER2_CTC = {"zipformer2_ctc"}

# ── Offline model type routing ───────────────────────────────────────────────
# Supported --model-type values for offline mode:
#   transducer variants : "" (auto), transducer, nemo_transducer
#   paraformer          : offline paraformer (single model file)
#   whisper             : OpenAI Whisper (encoder + decoder)
#   ctc / nemo_ctc      : CTC / NVIDIA NeMo CTC (single model file)
#   sense_voice         : FunAudioLLM SenseVoice (single model file)
#   moonshine           : UsefulSensors Moonshine (4 separate files)
#   fire_red_asr        : FireRedASR (encoder + decoder)

_OFFLINE_PARAFORMER = {"paraformer"}
_OFFLINE_WHISPER = {"whisper"}
_OFFLINE_NEMO_CTC = {"nemo_ctc"}
# Convenience aliases sherpa-onnx's from_transducer() doesn't accept; mapped to
# nemo_transducer here (not by callers) so validation/download/cache see the alias.
_NEMO_TRANSDUCER_ALIASES = {"haas-ja"}
_OFFLINE_CTC = {"ctc"}
_OFFLINE_SENSE_VOICE = {"sense_voice"}
_OFFLINE_MOONSHINE = {"moonshine"}
_OFFLINE_FIRE_RED_ASR = {"fire_red_asr"}
_OFFLINE_COHERE_TRANSCRIBE = {"cohere_transcribe"}

# Seconds. Shorter audio holds no word, and sherpa-onnx crashes the process when
# an offline model gets none at all.
MIN_DECODE_S = 0.1
# Seconds. Whisper ignores what comes after the first 30 s of its input.
WHISPER_MAX_S = 28

_ENDPOINT = dict(
    enable_endpoint_detection=True,
    rule1_min_trailing_silence=2.4,
    rule2_min_trailing_silence=1.2,
    rule3_min_utterance_length=300.0,  # effectively disabled (upstream recommendation)
)


def build_recognizer(cfg: Config):
    """Load a Sherpa-ONNX streaming recognizer for any supported online model type.

    Endpoint rules (tradeoff: adds ~1–2 s boundary latency, prevents runaway lines):
      rule1: 2.4 s silence → hard endpoint
      rule2: 1.2 s silence after sufficient speech → early endpoint
      rule3: force endpoint after 300 s utterance (effectively disabled)
    """
    sherpa_onnx = _require_sherpa_onnx()
    d = Path(cfg.model_dir)
    mt = cfg.model_type.lower()
    tokens = _find(d, "tokens.txt")

    if mt in _ONLINE_PARAFORMER:
        return sherpa_onnx.OnlineRecognizer.from_paraformer(
            tokens=tokens,
            encoder=_find(d, "encoder*.onnx"),
            decoder=_find(d, "decoder*.onnx"),
            num_threads=cfg.num_threads,
            sample_rate=cfg.sample_rate,
            feature_dim=80,
            decoding_method="greedy_search",
            provider=cfg.device,
            **_ENDPOINT,
        )
    if mt in _ONLINE_WENET_CTC:
        return sherpa_onnx.OnlineRecognizer.from_wenet_ctc(
            tokens=tokens,
            model=_find(d, "model*.onnx"),
            num_threads=cfg.num_threads,
            sample_rate=cfg.sample_rate,
            feature_dim=80,
            provider=cfg.device,
            **_ENDPOINT,
        )
    if mt in _ONLINE_ZIPFORMER2_CTC:
        return sherpa_onnx.OnlineRecognizer.from_zipformer2_ctc(
            tokens=tokens,
            model=_find(d, "model*.onnx"),
            num_threads=cfg.num_threads,
            sample_rate=cfg.sample_rate,
            feature_dim=80,
            provider=cfg.device,
            **_ENDPOINT,
        )
    if mt in _ONLINE_CTC:
        return sherpa_onnx.OnlineRecognizer.from_ctc(
            tokens=tokens,
            model=_find(d, "model*.onnx"),
            num_threads=cfg.num_threads,
            sample_rate=cfg.sample_rate,
            feature_dim=80,
            provider=cfg.device,
            **_ENDPOINT,
        )
    # Default: transducer (zipformer, zipformer2, conformer, lstm, or auto-detect)
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=tokens,
        encoder=_find(d, "encoder*.onnx"),
        decoder=_find(d, "decoder*.onnx"),
        joiner=_find(d, "joiner*.onnx"),
        num_threads=cfg.num_threads,
        sample_rate=cfg.sample_rate,
        feature_dim=80,
        decoding_method="greedy_search",
        model_type=cfg.model_type,
        provider=cfg.device,
        **_ENDPOINT,
    )


def ensure_model_dir(model_dir: str, model_type: str = "") -> str:
    """Ensure `model_dir` exists, auto-downloading it via sherox's model
    registry (the same one `sherox.asr`'s CLI uses) if missing. Downloads are
    shared across every project on this machine via `sherox.model_cache` — if
    another project already downloaded this model, it's symlinked in instead
    of being fetched again.

    For library consumers (e.g. proscor) that want the same "auto-download
    into models/ on first use" behavior as the sherox CLI without
    reimplementing the download/extraction logic themselves.

    `model_type` defaults to "" (auto-detect from `model_dir`'s basename,
    same as omitting --model-type on the CLI). Pass it explicitly whenever
    `model_dir`'s name doesn't already identify the model — otherwise
    `_download_model` may fall back to sherox's default English model
    instead of the one you intended.
    """
    from . import model_cache
    from .asr import _download_model

    return model_cache.ensure_model(model_dir, model_type, _download_model)


def build_offline_recognizer(cfg: Config):
    """Load a Sherpa-ONNX offline recognizer for any supported offline model type.

    Pair with build_vad() and run_offline_vad_streaming() for live microphone use.
    """
    sherpa_onnx = _require_sherpa_onnx()
    d = Path(cfg.model_dir)
    mt = cfg.model_type.lower()
    tokens = _find(d, "*tokens.txt")

    if mt in _OFFLINE_WHISPER:
        return sherpa_onnx.OfflineRecognizer.from_whisper(
            tokens=tokens,
            encoder=_find(d, "*encoder*.onnx"),
            decoder=_find(d, "*decoder*.onnx"),
            num_threads=cfg.num_threads,
            language=cfg.language,
            task="translate" if cfg.translate else "transcribe",
            provider=cfg.device,
        )
    if mt in _OFFLINE_PARAFORMER:
        return sherpa_onnx.OfflineRecognizer.from_paraformer(
            tokens=tokens,
            model=_find(d, "model*.onnx"),
            num_threads=cfg.num_threads,
            sample_rate=cfg.sample_rate,
            feature_dim=80,
            decoding_method="greedy_search",
            provider=cfg.device,
        )
    if mt in _OFFLINE_NEMO_CTC:
        return sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            tokens=tokens,
            model=_find(d, "model*.onnx"),
            num_threads=cfg.num_threads,
            sample_rate=cfg.sample_rate,
            feature_dim=80,
            provider=cfg.device,
        )
    if mt in _OFFLINE_CTC:
        return sherpa_onnx.OfflineRecognizer.from_wenet_ctc(
            tokens=tokens,
            model=_find(d, "model*.onnx"),
            num_threads=cfg.num_threads,
            sample_rate=cfg.sample_rate,
            feature_dim=80,
            provider=cfg.device,
        )
    if mt in _OFFLINE_SENSE_VOICE:
        return sherpa_onnx.OfflineRecognizer.from_sense_voice(
            tokens=tokens,
            model=_find(d, "model*.onnx"),
            num_threads=cfg.num_threads,
            language=cfg.language,
            use_itn=True,
            provider=cfg.device,
        )
    if mt in _OFFLINE_MOONSHINE:
        return sherpa_onnx.OfflineRecognizer.from_moonshine(
            tokens=tokens,
            preprocessor=_find(d, "preprocess*.onnx"),
            encoder=_find(d, "encode.onnx"),
            uncached_decoder=_find(d, "uncached_decode*.onnx"),
            cached_decoder=_find(d, "cached_decode*.onnx"),
            num_threads=cfg.num_threads,
            provider=cfg.device,
        )
    if mt in _OFFLINE_FIRE_RED_ASR:
        return sherpa_onnx.OfflineRecognizer.from_fire_red_asr(
            tokens=tokens,
            encoder=_find(d, "encoder*.onnx"),
            decoder=_find(d, "decoder*.onnx"),
            num_threads=cfg.num_threads,
            provider=cfg.device,
        )
    if mt in _OFFLINE_COHERE_TRANSCRIBE:
        return sherpa_onnx.OfflineRecognizer.from_cohere_transcribe(
            encoder=_find(d, "encoder*.onnx"),
            decoder=_find(d, "decoder*.onnx"),
            tokens=tokens,
            language=cfg.language,
            debug=False,
            provider=cfg.device,
        )
    # Default: transducer (nemo_transducer or auto-detect)
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        tokens=tokens,
        encoder=_find(d, "encoder*.onnx"),
        decoder=_find(d, "decoder*.onnx"),
        joiner=_find(d, "joiner*.onnx"),
        num_threads=cfg.num_threads,
        sample_rate=cfg.sample_rate,
        feature_dim=80,
        decoding_method="greedy_search",
        model_type="nemo_transducer" if mt in _NEMO_TRANSDUCER_ALIASES else cfg.model_type,
        provider=cfg.device,
    )


def warmup_offline_recognizer(recognizer: Any, sample_rate: int) -> None:
    """Run one throwaway decode to pay ONNX Runtime's cold-start cost up front.

    The first call into a freshly-built OfflineRecognizer is slower than
    subsequent ones (session thread-pool spin-up, kernel/algo selection).
    Absorbing that cost here — during "Loading model…" — keeps it off the
    user's first spoken utterance.
    """
    silence = np.zeros(int(sample_rate * 0.2), dtype=np.float32)
    stream = recognizer.create_stream()
    stream.accept_waveform(sample_rate, silence)
    recognizer.decode_stream(stream)


def transcribe_buffer(cfg: Config, audio: np.ndarray, sample_rate: int) -> SimpleNamespace:
    """One-shot transcription of an in-memory waveform — not the live
    mic/pipe streaming sherox.asr's CLI is built around. Builds whichever
    recognizer type cfg.offline calls for, feeds the whole buffer, drains
    it, and returns a normalized result.

    Returns a SimpleNamespace with:
      text:       str
      tokens:     list[str]
      timestamps: list[float]  (per-token, seconds)
      durations:  list[float]  (per-token, seconds; empty when the model
                  doesn't predict them — true for every architecture except
                  TDT transducers, e.g. CTC models and streaming/online models)

    For library consumers (e.g. ai-pronunciation-trainer) that want a single
    call working across sherox's online and offline model types, rather than
    hand-rolling the accept_waveform/decode/drain loop for each.
    """
    audio = np.asarray(audio, dtype=np.float32)
    if cfg.offline:
        out = SimpleNamespace(text="", tokens=[], timestamps=[], durations=[])
        if len(audio) < MIN_DECODE_S * sample_rate:
            return out
        recognizer = build_offline_recognizer(cfg)
        texts: list[str] = []
        offset_s = 0.0
        for piece in split_for_whisper(recognizer, audio, sample_rate):
            if len(piece) >= MIN_DECODE_S * sample_rate:
                stream = recognizer.create_stream()
                stream.accept_waveform(sample_rate, piece)
                recognizer.decode_stream(stream)
                result = stream.result
                texts.append(result.text)
                out.tokens += result.tokens
                out.timestamps += [offset_s + t for t in result.timestamps]
                out.durations += getattr(result, "durations", []) or []
            offset_s += len(piece) / sample_rate
        out.text = texts[0] if len(texts) == 1 else " ".join(t.strip() for t in texts if t.strip())
        return out

    recognizer = build_recognizer(cfg)
    stream = recognizer.create_stream()
    stream.accept_waveform(sample_rate, audio)
    stream.input_finished()
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)
    result = recognizer.get_result_all(stream)
    return SimpleNamespace(
        text=result.text,
        tokens=list(result.tokens),
        timestamps=list(result.timestamps),
        durations=[],
    )


def split_for_whisper(
    recognizer: Any, samples: np.ndarray, sample_rate: int
) -> list[np.ndarray]:
    """Cut audio that is too long for one Whisper decode; other models get it whole.

    Cuts at the quietest moment of the last 5 s before the limit. The VAD's
    maximum duration is no guarantee: it still waits for a short pause.
    """
    if not recognizer.config.model_config.whisper.encoder:
        return [samples]
    frame = sample_rate // 10
    limit, search = WHISPER_MAX_S * 10 * frame, 50 * frame
    pieces = []
    while len(samples) > limit:
        frames = samples[limit - search : limit].reshape(-1, frame)
        quietest = int((frames ** 2).sum(axis=1).argmin())
        cut = limit - search + quietest * frame + frame // 2
        pieces.append(samples[:cut])
        samples = samples[cut:]
    return [*pieces, samples]


def check_vad_rate(sample_rate: int) -> None:
    """Raise ConfigError for a rate that the VAD models cannot take: they end the process."""
    if sample_rate != SAMPLE_RATE:
        raise ConfigError(
            f"Voice detection needs a sample rate of {SAMPLE_RATE} Hz, got {sample_rate}. "
            "Leave --sample-rate at its default; audio files are resampled to it."
        )


def build_vad(cfg: Config):
    """Build a VAD (Silero or Ten-VAD) for segmenting live audio into utterances.

    Required for offline models because they cannot decode incrementally —
    the VAD accumulates audio until silence is detected, then the full
    segment is sent to the offline recognizer. It only takes 16 kHz audio;
    use audio.resample_stream() for other capture rates.
    """
    check_vad_rate(cfg.sample_rate)
    if not cfg.vad_model:
        raise ValueError(
            "cfg.vad_model path is empty — the resolved VAD model path must be set "
            "before calling build_vad() (normally done by main._validate_vad())."
        )
    sherpa_onnx = _require_sherpa_onnx()
    if cfg.vad_type == "ten-vad":
        vad_config = sherpa_onnx.VadModelConfig(
            ten_vad=sherpa_onnx.TenVadModelConfig(
                model=cfg.vad_model,
                threshold=cfg.vad_threshold,
                min_silence_duration=cfg.vad_min_silence_duration,
                min_speech_duration=cfg.vad_min_speech_duration,
                max_speech_duration=cfg.vad_max_speech_duration,
            ),
            sample_rate=cfg.sample_rate,
            num_threads=cfg.num_threads,
        )
    elif cfg.vad_type == "silero":
        vad_config = sherpa_onnx.VadModelConfig(
            silero_vad=sherpa_onnx.SileroVadModelConfig(
                model=cfg.vad_model,
                threshold=cfg.vad_threshold,
                min_silence_duration=cfg.vad_min_silence_duration,
                min_speech_duration=cfg.vad_min_speech_duration,
                max_speech_duration=cfg.vad_max_speech_duration,
            ),
            sample_rate=cfg.sample_rate,
            num_threads=cfg.num_threads,
        )
    else:
        raise ValueError(
            f"Unknown vad_type '{cfg.vad_type}'. Supported: 'silero', 'ten-vad'."
        )
    return sherpa_onnx.VoiceActivityDetector(vad_config, buffer_size_in_seconds=60)


def build_diarization(cfg: Config):
    """Build an OfflineSpeakerDiarization pipeline using pyannote segmentation.

    Models required (auto-downloaded by main.py when --diarization is set):
      - diarization_seg_model: path to pyannote model.onnx
      - diarization_emb_model: path to speaker embedding extractor .onnx
    """
    if not cfg.diarization_seg_model or not cfg.diarization_emb_model:
        raise ValueError(
            "Both diarization_seg_model and diarization_emb_model must be set."
        )
    sherpa_onnx = _require_sherpa_onnx()
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=cfg.diarization_seg_model,
            ),
            num_threads=cfg.num_threads,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=cfg.diarization_emb_model,
            num_threads=cfg.num_threads,
        ),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=cfg.diarization_num_speakers,
            threshold=cfg.diarization_cluster_threshold,
        ),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise RuntimeError(
            "Diarization config is invalid. "
            "Check that the model files exist and are valid .onnx files."
        )
    return sherpa_onnx.OfflineSpeakerDiarization(config)


def build_punctuation(cfg: Config):
    """Build a Sherpa-ONNX OfflinePunctuation model.

    The model at *cfg.punct_model* must be a CT-Transformer model directory
    (e.g. sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-*).
    Note: this model was primarily trained on Chinese and English text;
    punctuation quality for other languages may be lower.
    """
    if not cfg.punct_model:
        raise ValueError(
            "cfg.punct_model path is empty — set it before calling build_punctuation()."
        )
    sherpa_onnx = _require_sherpa_onnx()
    config = sherpa_onnx.OfflinePunctuationConfig(
        model=sherpa_onnx.OfflinePunctuationModelConfig(
            ct_transformer=_find(Path(cfg.punct_model), "model*.onnx"),     # not the directory
        ),
    )
    return sherpa_onnx.OfflinePunctuation(config)
