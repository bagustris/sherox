"""CTC forced-alignment backend running on ``onnxruntime`` (no PyTorch).

Works with any character-level CTC acoustic model exported to ONNX that takes
a raw 16 kHz waveform ``(batch, samples)`` and returns logits
``(batch, frames, vocab)`` — e.g. wav2vec2 / HuBERT / MMS CTC checkpoints.  The
model directory must contain an ``.onnx`` file and a ``vocab.json``
(``{token: id}``); ``preprocessor_config.json`` is optional (used for
``do_normalize``).

Default models exist for English (``wav2vec2-base-960h``), Indonesian
(``wav2vec2-large-xlsr-indonesian``) and Japanese
(``wav2vec2-japanese-hiragana``); the one for the requested language is
auto-downloaded to the shared cache.  The Japanese model emits hiragana, so
words are converted to their reading first (see ``japanese.py``).
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .. import AlignmentError, ConfigError, ModelNotFoundError
from .. import model_cache
from ..utils import download_file as _download_file
from . import japanese, quality
from .base import (
    STATUS_ALIGNED,
    STATUS_UNALIGNED,
    AlignerBackend,
    DetailedAlignment,
    UnitAlignment,
    UnitTier,
    WordAlignment,
    WordUnits,
)

DEFAULT_MODEL_NAME = "wav2vec2-base-960h-onnx"
# Pinned revisions, so every install aligns with the same model.
_HF_BASE = (
    "https://huggingface.co/Xenova/wav2vec2-base-960h/resolve/"
    "a19f851b3d42865797e410752b4c570c871e4825"
)
_DEFAULT_MODEL_FILES = {
    "model.onnx": f"{_HF_BASE}/onnx/model_quantized.onnx",
    "vocab.json": f"{_HF_BASE}/vocab.json",
    "preprocessor_config.json": f"{_HF_BASE}/preprocessor_config.json",
}
# 8-bit export of indonesian-nlp/wav2vec2-large-xlsr-indonesian.
_HF_BASE_ID = (
    "https://huggingface.co/nauvalwastaken/wav2vec2-large-xlsr-indonesian-onnx/resolve/"
    "6d496466e44dd1d422fc53a413a39f45a9f66c4a"
)
# 8-bit export of vumichien/wav2vec2-large-xlsr-japanese-hiragana (Apache-2.0).
_HF_BASE_JA = (
    "https://huggingface.co/juujika/wav2vec2-japanese-hiragana-onnx/resolve/"
    "abf0bd2a4c52bfcb958f2200508100007712cc09"
)


@dataclass(frozen=True)
class DefaultModel:
    """An auto-downloaded model: ``files`` maps local file names to URLs."""

    name: str
    dir_name: str
    files: dict[str, str]


DEFAULT_LANGUAGE = "en"
DEFAULT_MODELS = {
    "en": DefaultModel("wav2vec2-base-960h", DEFAULT_MODEL_NAME, _DEFAULT_MODEL_FILES),
    "id": DefaultModel(
        "wav2vec2-large-xlsr-indonesian",
        "wav2vec2-large-xlsr-indonesian-onnx",
        {
            "model.onnx": f"{_HF_BASE_ID}/onnx/model_quantized.onnx",
            "vocab.json": f"{_HF_BASE_ID}/vocab.json",
            "preprocessor_config.json": f"{_HF_BASE_ID}/preprocessor_config.json",
        },
    ),
    "ja": DefaultModel(
        "wav2vec2-japanese-hiragana",
        "wav2vec2-japanese-hiragana-onnx",
        {
            "model.onnx": f"{_HF_BASE_JA}/onnx/model.onnx",
            "vocab.json": f"{_HF_BASE_JA}/vocab.json",
            "preprocessor_config.json": f"{_HF_BASE_JA}/preprocessor_config.json",
        },
    ),
}
DEFAULT_LANGUAGES = frozenset(DEFAULT_MODELS)
_LANGUAGE_ALIASES = {
    "eng": "en", "english": "en", "en-us": "en", "en-gb": "en",
    "ind": "id", "indonesian": "id", "id-id": "id",
}

_BLANK_CANDIDATES = ("<pad>", "[PAD]", "<blank>", "<blk>", "[blank]")
_DELIMITER_CANDIDATES = ("|",)
_SPECIAL_RE = re.compile(r"^(<.*>|\[.*\])$")

_SAMPLE_RATE = 16000
_MIN_SAMPLES = 400            # wav2vec2 conv receptive field
_HOP = 320                    # wav2vec2 frame stride in samples (20 ms @ 16 kHz)
_CHUNK_SAMPLES = 1000 * _HOP  # 20 s of audio per forward pass on long inputs
_CONTEXT_SAMPLES = 100 * _HOP  # 2 s of extra context on each side of a chunk
_MAX_TRELLIS_CELLS = 400_000_000


def normalize_language(language: str) -> str:
    lang = language.strip().lower().replace("_", "-")
    if japanese.is_japanese(lang):
        return "ja"
    return _LANGUAGE_ALIASES.get(lang, lang)


def _check_default_language(language: str) -> None:
    if normalize_language(language) not in DEFAULT_LANGUAGES:
        raise ConfigError(
            f"Language '{language}' is not supported by the default alignment "
            f"models (supported: {', '.join(sorted(DEFAULT_LANGUAGES))}). "
            "Pass --model-dir with a CTC model for that language."
        )


# ── Viterbi ──────────────────────────────────────────────────────────────────

def check_trellis_size(frames: int, states: int) -> None:
    """Fail early, with advice, when the Viterbi trellis would not fit."""
    if frames * states > _MAX_TRELLIS_CELLS:
        raise AlignmentError(
            f"Input too long to align in one pass ({frames} frames x {states} "
            "states). Split the audio and transcript into shorter pieces "
            "(e.g. with sherox.segment) and align each separately."
        )


def ctc_forced_align(
    log_probs: np.ndarray, labels: list[int], blank: int
) -> list[tuple[int, int, float]]:
    """Viterbi-align ``labels`` to CTC ``log_probs`` of shape ``(T, V)``.

    Uses the standard blank-interleaved CTC topology (2L+1 states, with the
    skip transition forbidden between identical consecutive labels), so
    repeated letters such as "LL" are handled correctly.

    Returns one ``(first_frame, last_frame_exclusive, mean_posterior)`` per
    label, in order.  Raises :class:`AlignmentError` if no valid alignment
    exists (audio too short for the label sequence) or the trellis would be
    too large to hold in memory.
    """
    T = log_probs.shape[0]
    L = len(labels)
    if L == 0:
        return []
    repeats = sum(1 for a, b in zip(labels, labels[1:]) if a == b)
    if T < L + repeats:
        raise AlignmentError(
            f"Audio is too short for the transcript: {T} model frames available "
            f"but at least {L + repeats} are needed. Check that the transcript "
            "matches the audio."
        )
    S = 2 * L + 1
    check_trellis_size(T, S)

    ext = np.full(S, blank, dtype=np.int64)
    ext[1::2] = labels

    skip_ok = np.zeros(S, dtype=bool)
    skip_ok[3::2] = ext[3::2] != ext[1:-2:2]

    neg = np.float32(-np.inf)
    dp = np.full(S, neg, dtype=np.float32)
    e0 = log_probs[0, ext]
    dp[0] = e0[0]
    dp[1] = e0[1]
    back = np.zeros((T, S), dtype=np.int8)                # 0 stay, 1 +1, 2 +2
    arange_s = np.arange(S)
    cand = np.full((3, S), neg, dtype=np.float32)
    for t in range(1, T):
        cand[0] = dp
        cand[1, 0] = neg
        cand[1, 1:] = dp[:-1]
        cand[2, :2] = neg
        cand[2, 2:] = np.where(skip_ok[2:], dp[:-2], neg)
        choice = cand.argmax(axis=0)
        back[t] = choice
        dp = cand[choice, arange_s] + log_probs[t, ext].astype(np.float32)

    s = S - 1 if dp[S - 1] >= dp[S - 2] else S - 2
    if not np.isfinite(dp[s]):
        raise AlignmentError("No valid CTC alignment path found.")
    path = np.empty(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])

    first = [-1] * L
    last = [-1] * L
    post_sum = [0.0] * L
    count = [0] * L
    for t in range(T):
        st = int(path[t])
        if st % 2 == 1:
            j = (st - 1) // 2
            if first[j] < 0:
                first[j] = t
            last[j] = t
            post_sum[j] += float(np.exp(log_probs[t, ext[st]]))
            count[j] += 1
    return [(first[j], last[j] + 1, post_sum[j] / count[j]) for j in range(L)]


def _frame_to_seconds(n_samples: int, n_frames: int, sample_rate: int):
    """Return a function mapping a frame index to seconds from audio start.

    For the standard wav2vec2 geometry (``(N - 400) // 320 + 1`` frames) frame
    ``k`` covers samples ``[k*320 + 40, (k+1)*320 + 40)``: a 320-sample hop,
    offset by half the difference between the 400-sample receptive field and
    the hop.  Other models fall back to spreading frames evenly over the audio.
    """
    if n_frames == (n_samples - _MIN_SAMPLES) // _HOP + 1:
        offset = (_MIN_SAMPLES - _HOP) // 2
        return lambda k: (k * _HOP + offset) / sample_rate
    stride = n_samples / n_frames / sample_rate
    return lambda k: k * stride


# ── Model resolution ─────────────────────────────────────────────────────────

def _download_default_model(target: Path, files: dict[str, str]) -> None:
    """Download a default model's ``files`` into ``target`` atomically.

    Files go into a process-unique temp directory next to ``target`` that is
    renamed into place only once every file has downloaded completely, so a
    failed, interrupted or concurrent run can never leave (or clobber) a
    half-written model directory.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{target.name}.", suffix=".part", dir=target.parent))
    try:
        for fname, url in files.items():
            # Progress goes to stderr: stdout may carry the JSON result.
            _download_file(url, tmp / fname, to_stderr=True)
        try:
            tmp.rename(target)
        except OSError:
            if not target.is_dir():      # not a lost race with another process
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def default_model_dir(language: str = DEFAULT_LANGUAGE) -> Path:
    """User-writable location of ``language``'s default model (shared sherox cache)."""
    return model_cache.cache_root() / DEFAULT_MODELS[language].dir_name


def resolve_model_dir(
    model_dir: Optional[str], language: str = DEFAULT_LANGUAGE
) -> tuple[Path, bool]:
    """Return ``(directory, is_default_model)``, downloading the default if needed.

    ``language`` (a key of :data:`DEFAULT_MODELS`) selects the default model and
    is ignored when ``model_dir`` is given.  Default models live in the shared cache (``SHEROX_CACHE_DIR`` or
    ``~/.cache/sherox/models``) rather than under the installed package, so they
    work from read-only installs.
    """
    if model_dir:
        p = Path(model_dir)
        if not p.is_dir():
            raise ModelNotFoundError(f"Alignment model directory not found: {p}")
        return p, False
    target = default_model_dir(language)
    files = DEFAULT_MODELS[language].files
    if not all((target / f).is_file() for f in files):
        if target.exists():          # incomplete leftovers from an older run
            shutil.rmtree(target, ignore_errors=True)
        _download_default_model(target, files)
    return target, True


def _find_onnx(model_dir: Path) -> Path:
    for name in ("model.onnx", "model_quantized.onnx", "model.int8.onnx"):
        if (model_dir / name).is_file():
            return model_dir / name
    onnx_files = sorted(model_dir.glob("*.onnx"))
    if len(onnx_files) == 1:
        return onnx_files[0]
    raise ModelNotFoundError(
        f"Expected exactly one .onnx file (or model.onnx) in {model_dir}, "
        f"found {len(onnx_files)}."
    )


def _require_onnxruntime():
    try:
        import onnxruntime  # noqa: PLC0415
    except ImportError as exc:
        raise ConfigError(
            "onnxruntime is required for the 'ctc' alignment backend. "
            "Install it with: pip install 'sherox[align]'"
        ) from exc
    return onnxruntime


# ── Text ─────────────────────────────────────────────────────────────────────

@dataclass
class _Token:
    """One character of a word's spoken form and, once aligned, its frames."""

    text: str
    id: Optional[int]                   # None if the model has no such token
    offset: Optional[int] = None        # position in the word as written
    span: Optional[tuple[int, int, float]] = None   # see ctc_forced_align


def _is_spoken(ch: str) -> bool:
    """Whether a character stands for something said, unlike punctuation."""
    category = unicodedata.category(ch)
    if category in ("Mn", "Mc"):
        return "VARIATION SELECTOR" not in unicodedata.name(ch, "")
    return category[0] in "LN" or category == "Sc" or ch in "%‰&@#°+=±×÷−"


def _nfkc(text: str) -> str:
    """NFKC without spaces, which it makes of some signs: ´ is a space and an accent."""
    return unicodedata.normalize("NFC", "".join(unicodedata.normalize("NFKC", text).split()))


def _offsets(word: str, spoken: str) -> Optional[list[int]]:
    """Position in ``word`` of each character of ``spoken``.

    ``None`` if ``spoken`` is not ``word`` in other characters (NFKC, hiragana)
    but a reading of it.
    """
    # Characters that combine into one (e + ´, ｶ + ﾞ) count at the position of the first.
    clusters: list[tuple[int, str]] = []
    for i, ch in enumerate(word):
        if clusters and _nfkc(clusters[-1][1] + ch) != _nfkc(clusters[-1][1]) + _nfkc(ch):
            clusters[-1] = (clusters[-1][0], clusters[-1][1] + ch)
        else:
            clusters.append((i, ch))
    chars = [(i, c) for i, cluster in clusters for c in _nfkc(cluster)]
    text = "".join(c for _, c in chars)
    if spoken in (text, japanese.write_out_marks(text), japanese.to_hiragana(text)):
        return [i for i, _ in chars]
    return None


# ── Backend ──────────────────────────────────────────────────────────────────

class CtcOnnxBackend(AlignerBackend):
    """Character-level CTC forced alignment with an ONNX acoustic model."""

    name = "ctc"
    unit_types = ("token", "mora")
    has_diagnostics = True

    def __init__(
        self,
        model_dir: Optional[str] = None,
        device: str = "cpu",
        num_threads: int = 4,
        language: Optional[str] = None,
    ) -> None:
        if device not in ("cpu", "cuda"):
            raise ConfigError(f"--device must be 'cpu' or 'cuda', got '{device}'")
        ort = _require_onnxruntime()
        # Reject an unsupported language *before* downloading the default model.
        if not model_dir and language is not None:
            _check_default_language(language)
        default_lang = DEFAULT_LANGUAGE
        if not model_dir and language is not None:
            default_lang = normalize_language(language)
        self.model_dir, self.is_default_model = resolve_model_dir(model_dir, default_lang)
        self.model_name = (
            DEFAULT_MODELS[default_lang].name if self.is_default_model
            else self.model_dir.name
        )
        self.languages: Optional[frozenset[str]] = (
            frozenset({default_lang}) if self.is_default_model else None
        )
        self._load_vocab()
        self._load_preprocessor()

        providers = ["CPUExecutionProvider"]
        if device == "cuda":
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise ConfigError(
                    "--device cuda requested but onnxruntime has no "
                    "CUDAExecutionProvider. Install onnxruntime-gpu or use --device cpu."
                )
            providers.insert(0, "CUDAExecutionProvider")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        try:
            self._session = ort.InferenceSession(
                str(_find_onnx(self.model_dir)), sess_options=opts, providers=providers
            )
        except Exception as exc:  # noqa: BLE001
            raise ModelNotFoundError(f"Could not load alignment model: {exc}") from exc
        self._input_name = self._session.get_inputs()[0].name

    # -- setup helpers -------------------------------------------------------

    def _load_vocab(self) -> None:
        vocab_path = self.model_dir / "vocab.json"
        if not vocab_path.is_file():
            raise ModelNotFoundError(f"vocab.json not found in {self.model_dir}")
        try:
            vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
            vocab = {str(k): int(v) for k, v in vocab.items()}
        except (ValueError, TypeError, AttributeError) as exc:
            raise ModelNotFoundError(f"Invalid vocab.json: {exc}") from exc
        blank = next((vocab[t] for t in _BLANK_CANDIDATES if t in vocab), None)
        if blank is None:
            raise ModelNotFoundError(
                f"vocab.json has no CTC blank token (looked for {_BLANK_CANDIDATES})"
            )
        self.blank_id = blank
        self.delimiter_id = next(
            (vocab[t] for t in _DELIMITER_CANDIDATES if t in vocab), None
        )
        self._char_ids = {
            tok: i
            for tok, i in vocab.items()
            if len(tok) == 1 and tok not in _DELIMITER_CANDIDATES
        }
        self._id_chars = {i: tok for tok, i in self._char_ids.items() if not tok.isspace()}
        # What the model emits where no character is said.
        self._silent_ids = [i for tok, i in vocab.items()
                            if i == blank or tok in _DELIMITER_CANDIDATES or tok.isspace()]
        # Hiragana but no kanji: Japanese words must be given as their reading.
        self.kana_only = "あ" in self._char_ids and not any(
            "\u4e00" <= tok <= "\u9fff" for tok in self._char_ids
        )
        self.has_katakana = "ア" in self._char_ids

    def _load_preprocessor(self) -> None:
        self.do_normalize = True
        cfg = self.model_dir / "preprocessor_config.json"
        if cfg.is_file():
            try:
                self.do_normalize = bool(
                    json.loads(cfg.read_text(encoding="utf-8")).get("do_normalize", True)
                )
            except ValueError:
                pass

    # -- text → labels -------------------------------------------------------

    def tokenize_word(self, word: str) -> list[int]:
        """Map a word to vocabulary ids, dropping chars the model can't emit.

        Punctuation and out-of-vocabulary characters are skipped (the original
        word, punctuation included, is still reported in the output).
        """
        return [t.id for t in self._tokens(word, word) if t.id is not None]

    def _tokens(self, word: str, spoken: str) -> list[_Token]:
        """The characters of ``spoken`` except punctuation the model can't emit."""
        spoken = _nfkc(spoken)
        offsets = _offsets(word, spoken) or [None] * len(spoken)
        tokens = []
        for ch, offset in zip(spoken, offsets):
            variant = next((v for v in (ch, ch.upper(), ch.lower()) if v in self._char_ids), None)
            if variant is not None:
                tokens.append(_Token(variant, self._char_ids[variant], offset))
            elif _is_spoken(ch):
                tokens.append(_Token(ch, None, offset))
        return tokens

    def _reads_kana(self, language: str) -> bool:
        return self.kana_only and normalize_language(language) == "ja"

    def _spoken_forms(self, words: list[str], language: str) -> list[str]:
        """The text to align for each word: its reading for a kana model."""
        if self._reads_kana(language):
            return japanese.readings(words, keep_katakana=self.has_katakana)
        return words

    # -- inference -----------------------------------------------------------

    def _forward(self, x: np.ndarray) -> np.ndarray:
        try:
            return self._session.run(None, {self._input_name: x[None, :]})[0][0]
        except Exception as exc:  # noqa: BLE001 - onnxruntime raises many types
            raise AlignmentError(
                f"Alignment model inference failed: {exc}. If the audio is very "
                "long, split it into shorter pieces; if you passed --model-dir, "
                "check that the model maps a (batch, samples) waveform to "
                "(batch, frames, vocab) logits."
            ) from exc

    def _logits(self, x: np.ndarray) -> np.ndarray:
        """Frame logits for ``x``; long inputs run in overlapping 20 s windows.

        wav2vec2 self-attention is quadratic in length (a 5-minute file needs
        tens of GB in one pass), so long audio is processed in fixed windows
        with 2 s of context on each side, keeping only each window's core
        frames.  Windows start on multiples of the 320-sample frame stride, so
        window frames map exactly onto global frame indices.
        """
        n = x.size
        if n <= _CHUNK_SAMPLES + 2 * _CONTEXT_SAMPLES:
            return self._forward(x)
        total = (n - _MIN_SAMPLES) // _HOP + 1
        out = None
        for core_start in range(0, n, _CHUNK_SAMPLES):
            core_end = min(core_start + _CHUNK_SAMPLES, n)
            win_start = max(0, core_start - _CONTEXT_SAMPLES)
            win_end = min(n, core_end + _CONTEXT_SAMPLES)
            win = self._forward(x[win_start:win_end])
            expected = (win_end - win_start - _MIN_SAMPLES) // _HOP + 1
            if win.shape[0] != expected:
                raise AlignmentError(
                    "Chunked inference assumes a 20 ms (320-sample) model frame "
                    f"stride, but the model produced {win.shape[0]} frames for "
                    f"{expected} expected. Align shorter audio with this model."
                )
            if out is None:
                out = np.empty((total, win.shape[1]), dtype=win.dtype)
            lo = core_start // _HOP
            hi = total if core_end == n else core_end // _HOP
            off = win_start // _HOP
            out[lo:hi] = win[lo - off:hi - off]
        return out

    def _log_probs(self, audio: np.ndarray) -> np.ndarray:
        x = audio.astype(np.float32)
        if self.do_normalize:
            x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
        logits = self._logits(x).astype(np.float64)
        logits -= logits.max(axis=-1, keepdims=True)
        return logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))

    def align(
        self,
        audio: np.ndarray,
        sample_rate: int,
        words: list[str],
        language: str,
    ) -> list[WordAlignment]:
        return self.align_detailed(audio, sample_rate, words, language).words

    def align_detailed(
        self,
        audio: np.ndarray,
        sample_rate: int,
        words: list[str],
        language: str,
        units: Optional[str] = None,
        diagnostics: bool = False,
    ) -> DetailedAlignment:
        if self.languages is not None and normalize_language(language) not in self.languages:
            raise ConfigError(
                f"Language '{language}' is not supported by the loaded alignment "
                f"model '{self.model_name}' ({', '.join(sorted(self.languages))})."
            )
        self.check_support(units, diagnostics)
        if units == "mora" and not self._reads_kana(language):
            raise ConfigError("Mora units need language 'ja' and a model that emits kana.")
        if sample_rate != _SAMPLE_RATE:
            raise AlignmentError(f"Expected {_SAMPLE_RATE} Hz audio, got {sample_rate} Hz")
        if audio.size < _MIN_SAMPLES:
            raise AlignmentError("Audio is too short to align (< 25 ms).")
        if not np.isfinite(audio).all():
            raise AlignmentError("Audio contains NaN or infinite samples.")

        tokens = [self._tokens(w, spoken)
                  for w, spoken in zip(words, self._spoken_forms(words, language))]
        # Build the label sequence, remembering which token each label belongs to.
        labels: list[int] = []
        owner: list[Optional[_Token]] = []      # None for delimiters
        for word_tokens in tokens:
            known = [t for t in word_tokens if t.id is not None]
            if known and labels and self.delimiter_id is not None:
                labels.append(self.delimiter_id)
                owner.append(None)
            labels.extend(t.id for t in known)
            owner.extend(known)

        log_probs = None
        to_seconds = None
        if labels or diagnostics:
            # Reject inputs whose trellis cannot fit *before* spending time on inference.
            check_trellis_size((audio.size - _MIN_SAMPLES) // _HOP + 1, 2 * len(labels) + 1)
            log_probs = self._log_probs(audio)
            spans = ctc_forced_align(log_probs, labels, self.blank_id)
            for token, span in zip(owner, spans):
                if token is not None:
                    token.span = span
            frame_to_seconds = _frame_to_seconds(audio.size, log_probs.shape[0], sample_rate)
            duration = audio.size / sample_rate

            def to_seconds(frame: int) -> float:
                return round(min(frame_to_seconds(frame), duration), 3)

        def timing(aligned: list[_Token]) -> dict:
            """start, end, score and status of the stretch covered by ``aligned``."""
            known = [t.span for t in aligned if t.span is not None]
            if not known:               # nothing alignable
                return {"status": STATUS_UNALIGNED}
            frames = sum(e - s for s, e, _ in known)
            return {
                "start": to_seconds(known[0][0]),
                "end": to_seconds(known[-1][1]),
                "score": round(sum(p * (e - s) for s, e, p in known) / frames, 4),
                "status": STATUS_ALIGNED,
            }

        return DetailedAlignment(
            words=[WordAlignment(index=i, word=w, **timing(tokens[i]))
                   for i, w in enumerate(words)],
            units=self._unit_tier(units, words, tokens, language, timing) if units else None,
            diagnostics=self._diagnose(words, tokens, log_probs, timing, to_seconds, language)
            if diagnostics else None,
        )

    # -- optional outputs ----------------------------------------------------

    def _unit_tier(self, unit_type, words, tokens, language, timing) -> UnitTier:
        kana = self._reads_kana(language)
        tier = UnitTier(type=unit_type, notation="kana" if kana else "grapheme",
                        timing="emission")
        for i, (word, word_tokens) in enumerate(zip(words, tokens)):
            groups: list[list[_Token]] = []
            starts = (japanese.mora_starts([t.text for t in word_tokens])
                      if unit_type == "mora" else [True] * len(word_tokens))
            for token, is_start in zip(word_tokens, starts):
                if is_start:
                    groups.append([])
                groups[-1].append(token)
            from_spelling = all(t.offset is not None for t in word_tokens)
            tier.words.append(WordUnits(
                index=i,
                word=word,
                spoken="".join(t.text for t in word_tokens),
                source=None if not word_tokens else "spelling" if from_spelling else "dictionary",
                ambiguous=kana and not from_spelling and japanese.has_other_readings(word),
                units=[
                    UnitAlignment(
                        unit="".join(t.text for t in group),
                        offset=group[0].offset,
                        # A unit the model knows only a part of gets no time.
                        **timing(group if all(t.id is not None for t in group) else []),
                    )
                    for group in groups
                ],
            ))
        if kana and any(w.source == "dictionary" for w in tier.words):
            tier.lexicon = japanese.dictionary_name()
        return tier

    def _diagnose(
        self, words, tokens, log_probs, timing, to_seconds, language
    ) -> quality.Diagnostics:
        """Compare the forced alignment with what the model hears without a transcript."""
        best = log_probs.argmax(axis=1)
        heard = []
        for frame, tok in enumerate(best):
            if tok in self._id_chars and (frame == 0 or best[frame - 1] != tok):
                last = frame + 1
                while last < len(best) and best[last] == tok:
                    last += 1
                heard.append(quality.Heard(self._id_chars[tok], frame, last))
        # Per frame, how much less likely the forced path is than the best one. Between
        # characters it does not matter which silent token (blank or delimiter) it is.
        forced = log_probs[:, self._silent_ids].max(axis=1)
        for token in (t for word_tokens in tokens for t in word_tokens if t.span):
            start, end, _ = token.span
            forced[start:end] = log_probs[start:end, token.id]
        log_ratio = forced - log_probs.max(axis=1)
        return quality.diagnose(
            [quality.Expected(
                word=word,
                tokens=[t.text for t in word_tokens if t.id is not None],
                unsupported=[t.text for t in word_tokens if t.id is None],
                spans=[t.span[:2] for t in word_tokens if t.span],
                score=timing(word_tokens).get("score"),
            ) for word, word_tokens in zip(words, tokens)],
            heard,
            log_ratio,
            to_seconds,
            variants=japanese.sound_variants if self._reads_kana(language) else None,
            readings=japanese.dictionary_readings if self._reads_kana(language) else None,
        )
