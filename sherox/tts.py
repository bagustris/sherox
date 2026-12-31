"""Text-to-speech synthesis — entry point.

Usage:
    # Synthesise from inline text (English, default):
    sherox.tts --text "Hello, how are you today?"

    # Synthesise Indonesian:
    sherox.tts --text "Selamat pagi, apa kabar?" --lang ind-supertonic

    # Synthesise Chinese (Mandarin, 8 kHz VITS, plain Chinese text):
    sherox.tts --text "你好，今天天气不错。" --lang zho

    # Synthesise German:
    sherox.tts --text "Guten Morgen, wie geht es Ihnen?" --lang deu-supertonic

    # Synthesise French:
    sherox.tts --text "Bonjour, comment allez-vous?" --lang fra-supertonic

    # Synthesise Spanish:
    sherox.tts --text "Hola, ¿cómo estás hoy?" --lang spa-supertonic

    # Synthesise Japanese with Piper Plus:
    sherox.tts --text "こんにちは、今日は良い天気ですね。" --lang jpn

    # Read from file:
    sherox.tts --file input.txt --lang ind-supertonic

    # Read from stdin:
    echo "Halo dunia" | sherox.tts --lang ind-supertonic

    # Save to a specific output file:
    sherox.tts --text "Hello" --output hello.wav

    # Play through the system speaker (requires sounddevice):
    sherox.tts --text "Hello" --play

    # Play without saving a WAV file:
    sherox.tts --text "Hello" --play --no-save

    # Control speech speed:
    sherox.tts --text "Hello" --speed 0.85

    # Without network access (see TTS_MODEL.md for the files it needs):
    sherox.tts --text "Hello" --no-download

    # Teach the English voices words that their dictionary lacks:
    sherox.tts --text "Hello from Sherox" --lexicon my_words.txt

    # Synthesise English with Kitten TTS (quantized, 24 kHz):
    sherox.tts --text "Hello, how are you today?" --lang eng-kitten

    # Synthesise Korean (Supertonic-3, 44.1 kHz):
    sherox.tts --text "안녕하세요." --lang kor

    # Synthesise Russian (Supertonic-3, 44.1 kHz):
    sherox.tts --text "Привет, как дела?" --lang rus

    # Synthesise Hindi (Supertonic-3, 44.1 kHz):
    sherox.tts --text "नमस्ते, आप कैसे हैं?" --lang hin

    # Synthesise Vietnamese (Supertonic-3, 44.1 kHz):
    sherox.tts --text "Xin chào, bạn khỏe không?" --lang vie

Supported languages (ISO 639-3 code → model):
    eng           English US   — vits-piper-en_US-amy-medium       (22050 Hz, 1 speaker)
    eng-kitten    English      — Kitten TTS Nano v0.8, quantized    (24000 Hz, 8 speakers)
    eng-supertonic English      — Supertonic-3 (44100 Hz, 10 speakers)
    deu-supertonic German       — Supertonic-3; also used for deu
    fra-supertonic French       — Supertonic-3; also used for fra
    spa-supertonic Spanish      — Supertonic-3; also used for spa
    ind-supertonic Indonesian   — Supertonic-3; also used for ind
    zho           Chinese      — vits-icefall-zh-aishell3           (8 kHz, 174 speakers)
    jpn           Japanese     — piper-plus tsukuyomi               (22050 Hz, 1 speaker)
    jpn-supertonic Japanese     — Supertonic-3 (44100 Hz, 10 speakers)
    kor           Korean       — Supertonic-3 (44100 Hz, 10 speakers)
    ara           Arabic       — Supertonic-3 (44100 Hz, 10 speakers)
    bul           Bulgarian    — Supertonic-3 (44100 Hz, 10 speakers)
    ces           Czech        — Supertonic-3 (44100 Hz, 10 speakers)
    dan           Danish       — Supertonic-3 (44100 Hz, 10 speakers)
    ell           Greek        — Supertonic-3 (44100 Hz, 10 speakers)
    est           Estonian     — Supertonic-3 (44100 Hz, 10 speakers)
    fin           Finnish      — Supertonic-3 (44100 Hz, 10 speakers)
    hin           Hindi        — Supertonic-3 (44100 Hz, 10 speakers)
    hrv           Croatian     — Supertonic-3 (44100 Hz, 10 speakers)
    hun           Hungarian    — Supertonic-3 (44100 Hz, 10 speakers)
    ita           Italian      — Supertonic-3 (44100 Hz, 10 speakers)
    lit           Lithuanian   — Supertonic-3 (44100 Hz, 10 speakers)
    lav           Latvian      — Supertonic-3 (44100 Hz, 10 speakers)
    nld           Dutch        — Supertonic-3 (44100 Hz, 10 speakers)
    pol           Polish       — Supertonic-3 (44100 Hz, 10 speakers)
    por           Portuguese   — Supertonic-3 (44100 Hz, 10 speakers)
    ron           Romanian     — Supertonic-3 (44100 Hz, 10 speakers)
    rus           Russian      — Supertonic-3 (44100 Hz, 10 speakers)
    slk           Slovak       — Supertonic-3 (44100 Hz, 10 speakers)
    slv           Slovenian    — Supertonic-3 (44100 Hz, 10 speakers)
    swe           Swedish      — Supertonic-3 (44100 Hz, 10 speakers)
    tur           Turkish      — Supertonic-3 (44100 Hz, 10 speakers)
    ukr           Ukrainian    — Supertonic-3 (44100 Hz, 10 speakers)
    vie           Vietnamese   — Supertonic-3 (44100 Hz, 10 speakers)

Language aliases (short forms also accepted):
    en / eng-us                 → eng
    eng-kitten                 → eng-kitten
    de / ger                    → deu
    fr                          → fra
    es                          → spa
    id / id-id                  → ind
    zh / zh-cn / zh-tw / cmn    → zho
    ja / jp / ja-jp             → jpn
    ko                          → kor
    ar                          → ara
    bg                          → bul
    cs                          → ces
    da                          → dan
    el                          → ell
    et                          → est
    fi                          → fin
    hi                          → hin
    hr                          → hrv
    hu                          → hun
    it                          → ita
    lt                          → lit
    lv                          → lav
    nl / dut                    → nld
    pl                          → pol
    pt                          → por
    ro / rum                    → ron
    ru                          → rus
    sk                          → slk
    sl                          → slv
    sv                          → swe
    tr                          → tur
    uk                          → ukr
    vi                          → vie

Notes:
    deu, fra, spa and ind had Piper voices that make no sound with sherpa-onnx 2.0 or
    newer, which sherox needs. The Supertonic voice of the language replaces them, with
    a warning; --strict-lang makes this an error.

    eng and eng-kitten leave out words that their pronunciation dictionary lacks, such
    as rare names, and warn about them. --lexicon adds words. eng-supertonic needs no
    dictionary and copes with more words, but may mispronounce them.

    Chinese (zho): input must be plain Simplified Chinese text; digits and Latin
    letters are left out without a warning, so write numbers in Chinese characters,
    with 零 and not 〇 for zero. Use 8 kHz output; quality is acceptable for voice assistants and dev/test use.

    Supertonic-3: shared model for 25+ languages (44.1 kHz, 10 speakers).  First use
    downloads ~120 MB.  Select speaker with --speaker-id 0-9, language via --lang.

Models are auto-downloaded on first use into  models/<model-dir>/  at the project root.
"""

import argparse
import io
import numbers
import re
import sys
import unicodedata
import wave
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Optional

import numpy as np
from rich.console import Console
from rich.markup import escape

from . import AudioError, ConfigError, SherpaError
from .config import TtsConfig
from .english_lexicon import EnglishLexicon, check_custom_lexicon, merged_lexicon
from .english_lexicon import normalize as _normalize_english
from .utils import download_file as _download_file
from .utils import run_cli as _run_cli
from .utils import extract_archive as _extract_archive
from .utils import print_errors

sf = SimpleNamespace(write=None)
piper_runtime = None

_console = Console()
_err_console = Console(stderr=True)

# ── Model registry (ISO 639-3 → model metadata) ──────────────────────────────
# The Piper and Kitten voices need phonemes. sherpa-onnx got them from espeak-ng, which
# it removed in 2.0. "english": True marks the voices that use the dictionary and the
# number rules its authors publish instead; "silent": True those without a replacement,
# for which resolve_voice() takes the Supertonic voice of the language.

_TTS_MODELS: dict[str, dict] = {
    "eng": {
        "backend": "sherpa_onnx",
        "url": (
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "tts-models/vits-piper-en_US-amy-medium.tar.bz2"
        ),
        "archive": "vits-piper-en_US-amy-medium.tar.bz2",
        "extracted": "vits-piper-en_US-amy-medium",
        "model": "en_US-amy-medium.onnx",
        "tokens": "tokens.txt",
        "english": True,
        "sample_rate": 22050,
        "description": "English US (Piper VITS, Amy, medium quality)",
    },
    "deu": {
        "backend": "sherpa_onnx",
        "url": (
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "tts-models/vits-piper-de_DE-thorsten-medium.tar.bz2"
        ),
        "archive": "vits-piper-de_DE-thorsten-medium.tar.bz2",
        "extracted": "vits-piper-de_DE-thorsten-medium",
        "model": "de_DE-thorsten-medium.onnx",
        "tokens": "tokens.txt",
        "silent": True,
        "sample_rate": 22050,
        "description": "German (Piper VITS, Thorsten, medium quality; no sound with sherpa-onnx 2.0, replaced by deu-supertonic)",
    },
    "fra": {
        "backend": "sherpa_onnx",
        "url": (
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "tts-models/vits-piper-fr_FR-upmc-medium.tar.bz2"
        ),
        "archive": "vits-piper-fr_FR-upmc-medium.tar.bz2",
        "extracted": "vits-piper-fr_FR-upmc-medium",
        "model": "fr_FR-upmc-medium.onnx",
        "tokens": "tokens.txt",
        "silent": True,
        "sample_rate": 22050,
        "description": "French (Piper VITS, UPMC, medium quality; no sound with sherpa-onnx 2.0, replaced by fra-supertonic)",
    },
    "spa": {
        "backend": "sherpa_onnx",
        "url": (
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "tts-models/vits-piper-es_ES-mls_10246-medium.tar.bz2"
        ),
        "archive": "vits-piper-es_ES-mls_10246-medium.tar.bz2",
        "extracted": "vits-piper-es_ES-mls_10246-medium",
        "model": "es_ES-mls_10246-medium.onnx",
        "tokens": "tokens.txt",
        "silent": True,
        "sample_rate": 22050,
        "description": "Spanish (Piper VITS, MLS, medium quality; no sound with sherpa-onnx 2.0, replaced by spa-supertonic)",
    },
    "ind": {
        "backend": "sherpa_onnx",
        "url": (
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "tts-models/vits-piper-id_ID-news_tts-medium.tar.bz2"
        ),
        "archive": "vits-piper-id_ID-news_tts-medium.tar.bz2",
        "extracted": "vits-piper-id_ID-news_tts-medium",
        "model": "id_ID-news_tts-medium.onnx",
        "tokens": "tokens.txt",
        "silent": True,
        "sample_rate": 22050,
        "description": "Indonesian (Piper VITS, medium quality; no sound with sherpa-onnx 2.0, replaced by ind-supertonic)",
    },
    "zho": {
        # Chinese Mandarin — VITS with AiShell3 corpus (174 speakers, 8 kHz).
        #
        # Input must be plain Simplified Chinese text. Digits and Latin letters
        # are left out: sherox does not use the number rules (*.fst) of the archive.
        #
        # Unlike the Piper-VITS models, this model uses a lexicon file instead
        # of espeak-ng data for G2P conversion.
        #
        # Model source:
        #   https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models
        # Direct download:
        #   vits-icefall-zh-aishell3.tar.bz2
        "backend": "sherpa_onnx",
        "url": (
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "tts-models/vits-icefall-zh-aishell3.tar.bz2"
        ),
        "archive": "vits-icefall-zh-aishell3.tar.bz2",
        "extracted": "vits-icefall-zh-aishell3",
        "model": "model.onnx",
        "tokens": "tokens.txt",
        # lexicon.txt provides the pronunciation dictionary for Chinese characters.
        "lexicon": "lexicon.txt",
        "sample_rate": 8000,
        "description": "Chinese Mandarin (VITS, AiShell3, 174 speakers, 8 kHz)",
    },
    "jpn": {
        "backend": "piper_plus",
        "voice_name": "ja_JP-tsukuyomi-chan-medium",
        "files": ["tsukuyomi-chan-6lang-fp16.onnx", "config.json"],
        "language_id": 0,
        "sample_rate": 22050,
        "description": "Japanese (Piper Plus Tsukuyomi)",
    },
    "eng-kitten": {
        "backend": "kitten",
        "folder": "kitten",
        "url": (
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "tts-models/kitten-nano-en-v0_8-int8.tar.bz2"
        ),
        "archive": "kitten-nano-en-v0_8-int8.tar.bz2",
        "extracted": "kitten-nano-en-v0_8-int8",
        "model": "model.int8.onnx",
        "voices": "voices.bin",
        "tokens": "tokens.txt",
        "english": True,
        "sample_rate": 24000,
        "description": "English (Kitten TTS Nano v0.8, quantized)",
    },
}

_ENGLISH_LEXICON_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt"
)
_ENGLISH_RULES_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/english-tn.tar.bz2"
)
# Where the two files go, below models/ or a --model-dir.
_ENGLISH_LEXICON = "lexicon-en-us.txt"
_ENGLISH_RULES = "english-tn/english_tn.fst"

# ── Supertonic-3 shared model metadata ───────────────────────────────────────
_SUPERTONIC_BASE: dict = {
    "backend": "supertonic",
    "folder": "supertonic",
    "url": (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
        "tts-models/sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2"
    ),
    "archive": "sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2",
    "extracted": "sherpa-onnx-supertonic-3-tts-int8-2026-05-11",
    "files": {
        "duration_predictor": "duration_predictor.int8.onnx",
        "text_encoder": "text_encoder.int8.onnx",
        "vector_estimator": "vector_estimator.int8.onnx",
        "vocoder": "vocoder.int8.onnx",
        "tts_json": "tts.json",
        "unicode_indexer": "unicode_indexer.bin",
        "voice_style": "voice.bin",
    },
    # Informational only — synthesise_to_file reads the true rate from the
    # generation result (audio.sample_rate), since this static value doesn't
    # actually match the model's real output rate (see model card comment
    # below); a prior bug used this value directly and produced audio at the
    # wrong speed/pitch.
    "sample_rate": 44100,
}

# Supertonic-3 supported languages: en, ko, ja, ar, bg, cs, da, de, el, es, et,
# fi, fr, hi, hr, hu, id, it, lt, lv, nl, pl, pt, ro, ru, sk, sl, sv, tr, uk, vi
#
# Languages that already have a dedicated model in _TTS_MODELS (eng, zho, jpn) keep
# their existing default.  All others use supertonic-3 (deu, fra, spa and ind too, whose
# dedicated models make no sound any more).
# <code>-supertonic provides Supertonic-3 as an alternative for those it supports.
_SUPERTONIC_LANGUAGES: dict[str, dict] = {
    "kor": {
        "lang_code": "ko",
        "description": "Korean (Supertonic-3, 10 speakers)",
    },
    "ara": {
        "lang_code": "ar",
        "description": "Arabic (Supertonic-3, 10 speakers)",
    },
    "bul": {
        "lang_code": "bg",
        "description": "Bulgarian (Supertonic-3, 10 speakers)",
    },
    "ces": {
        "lang_code": "cs",
        "description": "Czech (Supertonic-3, 10 speakers)",
    },
    "dan": {
        "lang_code": "da",
        "description": "Danish (Supertonic-3, 10 speakers)",
    },
    "ell": {
        "lang_code": "el",
        "description": "Greek (Supertonic-3, 10 speakers)",
    },
    "est": {
        "lang_code": "et",
        "description": "Estonian (Supertonic-3, 10 speakers)",
    },
    "fin": {
        "lang_code": "fi",
        "description": "Finnish (Supertonic-3, 10 speakers)",
    },
    "hin": {
        "lang_code": "hi",
        "description": "Hindi (Supertonic-3, 10 speakers)",
    },
    "hrv": {
        "lang_code": "hr",
        "description": "Croatian (Supertonic-3, 10 speakers)",
    },
    "hun": {
        "lang_code": "hu",
        "description": "Hungarian (Supertonic-3, 10 speakers)",
    },
    "ita": {
        "lang_code": "it",
        "description": "Italian (Supertonic-3, 10 speakers)",
    },
    "lit": {
        "lang_code": "lt",
        "description": "Lithuanian (Supertonic-3, 10 speakers)",
    },
    "lav": {
        "lang_code": "lv",
        "description": "Latvian (Supertonic-3, 10 speakers)",
    },
    "nld": {
        "lang_code": "nl",
        "description": "Dutch (Supertonic-3, 10 speakers)",
    },
    "pol": {
        "lang_code": "pl",
        "description": "Polish (Supertonic-3, 10 speakers)",
    },
    "por": {
        "lang_code": "pt",
        "description": "Portuguese (Supertonic-3, 10 speakers)",
    },
    "ron": {
        "lang_code": "ro",
        "description": "Romanian (Supertonic-3, 10 speakers)",
    },
    "rus": {
        "lang_code": "ru",
        "description": "Russian (Supertonic-3, 10 speakers)",
    },
    "slk": {
        "lang_code": "sk",
        "description": "Slovak (Supertonic-3, 10 speakers)",
    },
    "slv": {
        "lang_code": "sl",
        "description": "Slovenian (Supertonic-3, 10 speakers)",
    },
    "swe": {
        "lang_code": "sv",
        "description": "Swedish (Supertonic-3, 10 speakers)",
    },
    "tur": {
        "lang_code": "tr",
        "description": "Turkish (Supertonic-3, 10 speakers)",
    },
    "ukr": {
        "lang_code": "uk",
        "description": "Ukrainian (Supertonic-3, 10 speakers)",
    },
    "vie": {
        "lang_code": "vi",
        "description": "Vietnamese (Supertonic-3, 10 speakers)",
    },
    "eng-supertonic": {
        "lang_code": "en",
        "description": "English (Supertonic-3, 10 speakers)",
    },
    "deu-supertonic": {
        "lang_code": "de",
        "description": "German (Supertonic-3, 10 speakers)",
    },
    "fra-supertonic": {
        "lang_code": "fr",
        "description": "French (Supertonic-3, 10 speakers)",
    },
    "spa-supertonic": {
        "lang_code": "es",
        "description": "Spanish (Supertonic-3, 10 speakers)",
    },
    "ind-supertonic": {
        "lang_code": "id",
        "description": "Indonesian (Supertonic-3, 10 speakers)",
    },
    "jpn-supertonic": {
        "lang_code": "ja",
        "description": "Japanese (Supertonic-3, 10 speakers)",
    },
}

# Merge supertonic entries into _TTS_MODELS
for _code, _meta in _SUPERTONIC_LANGUAGES.items():
    _TTS_MODELS[_code] = {
        **_SUPERTONIC_BASE,
        "lang_code": _meta["lang_code"],
        "description": _meta["description"],
    }

_SUPPORTED_LANGS = ", ".join(
    f"{code} ({meta['description']})" for code, meta in _TTS_MODELS.items()
)

_LANGUAGE_ALIASES = {
    # English
    "en": "eng",
    "en-us": "eng",
    "en-gb": "eng",
    # English Kitten
    "eng-kitten": "eng-kitten",
    # Korean
    "ko": "kor",
    "kor": "kor",
    # Japanese
    "ja": "jpn",
    "jp": "jpn",
    "ja-jp": "jpn",
    # Japanese Supertonic-3
    "jpn-supertonic": "jpn-supertonic",
    # Arabic
    "ar": "ara",
    "ara": "ara",
    # Bulgarian
    "bg": "bul",
    "bul": "bul",
    # Czech
    "cs": "ces",
    "ces": "ces",
    # Danish
    "da": "dan",
    "dan": "dan",
    # German
    "de": "deu",
    "ger": "deu",
    "de-de": "deu",
    # Greek
    "el": "ell",
    "ell": "ell",
    # Spanish
    "es": "spa",
    "es-es": "spa",
    # Estonian
    "et": "est",
    "est": "est",
    # Finnish
    "fi": "fin",
    "fin": "fin",
    # French
    "fr": "fra",
    "fre": "fra",
    "fr-fr": "fra",
    # Hindi
    "hi": "hin",
    "hin": "hin",
    # Croatian
    "hr": "hrv",
    "hrv": "hrv",
    # Hungarian
    "hu": "hun",
    "hun": "hun",
    # Indonesian
    "id": "ind",
    "id-id": "ind",
    "ind": "ind",
    "ind-supertonic": "ind-supertonic",
    # Italian
    "it": "ita",
    "ita": "ita",
    # Lithuanian
    "lt": "lit",
    "lit": "lit",
    # Latvian
    "lv": "lav",
    "lav": "lav",
    # Dutch
    "nl": "nld",
    "nld": "nld",
    "dut": "nld",
    # Polish
    "pl": "pol",
    "pol": "pol",
    # Portuguese
    "pt": "por",
    "por": "por",
    # Romanian
    "ro": "ron",
    "ron": "ron",
    "rum": "ron",
    # Russian
    "ru": "rus",
    "rus": "rus",
    # Slovak
    "sk": "slk",
    "slk": "slk",
    # Slovenian
    "sl": "slv",
    "slv": "slv",
    # Swedish
    "sv": "swe",
    "swe": "swe",
    # Turkish
    "tr": "tur",
    "tur": "tur",
    # Ukrainian
    "uk": "ukr",
    "ukr": "ukr",
    # Vietnamese
    "vi": "vie",
    "vie": "vie",
    # Chinese
    "zh": "zho",
    "zh-cn": "zho",
    "zh-tw": "zho",
    "cmn": "zho",
    "chi": "zho",
}


def _info(msg: str) -> None:
    _console.print(f"[bold green]\\[info][/bold green] {escape(msg)}")


def _warn(msg: str) -> None:
    _err_console.print(f"[bold yellow]\\[warn][/bold yellow] {escape(msg)}")


def _error(msg: str) -> None:
    _err_console.print(f"[bold red]\\[error][/bold red] {escape(msg)}")
    raise ConfigError(msg)


def _normalize_language(language: str) -> str:
    normalized = language.lower().replace("_", "-")
    return _LANGUAGE_ALIASES.get(normalized, normalized)


def _require_soundfile():
    global sf
    if getattr(sf, "write", None) is not None:
        return sf
    try:
        import soundfile as _soundfile  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise AudioError(
            "soundfile is required for writing synthesized audio. "
            "Install it with: pip install soundfile"
        ) from exc
    sf = _soundfile
    return sf


def _require_piper_plus():
    global piper_runtime
    if piper_runtime is not None:
        return piper_runtime
    try:
        from piper.download import ensure_voice_exists, find_voice, get_voices  # noqa: PLC0415
        from piper.voice import PiperVoice  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on environment
        _error(
            "piper-plus 1.x is required for Japanese TTS (2.x is not supported). "
            "Install it with: pip install 'sherox[tts-ja]'"
        )
        raise AssertionError("unreachable") from exc
    piper_runtime = SimpleNamespace(
        ensure_voice_exists=ensure_voice_exists,
        find_voice=find_voice,
        get_voices=get_voices,
        PiperVoice=PiperVoice,
    )
    return piper_runtime


def _validate_runtime_args(args: argparse.Namespace) -> None:
    if args.speaker_id < 0:
        _error(f"--speaker-id must be >= 0, got {args.speaker_id}")
    if args.speed <= 0:
        _error(f"--speed must be > 0, got {args.speed}")
    if args.threads <= 0:
        _error(f"--threads must be > 0, got {args.threads}")
    if (args.no_save or _output_disables_save(args.output)) and not args.play:
        _error("--no-save, --output none, and --output - require --play so generated audio is used.")
    if not args.no_save and not _output_disables_save(args.output):
        from soundfile import available_formats  # noqa: PLC0415

        if Path(args.output).suffix[1:].upper() not in available_formats():
            _error(f"--output needs the extension of an audio format, such as .wav: {args.output}")


def add_voice_args(parser: argparse.ArgumentParser) -> None:
    """Add the options on how voices are found, which sherox.tts_server has, too."""
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Offline mode: never use the network; missing model files are an error",
    )
    parser.add_argument(
        "--strict-lang",
        action="store_true",
        help=(
            "Stop with an error for deu, fra, spa and ind, whose Piper voices make no "
            "sound any more, instead of using the Supertonic voice of the language"
        ),
    )
    parser.add_argument(
        "--lexicon",
        default="",
        metavar="PATH",
        help=(
            "Pronunciations to add to the dictionary of the voices eng and eng-kitten: "
            "a text file with lines such as 'hello || h ə l ˈ o ʊ'"
        ),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Text-to-speech synthesis with Sherpa-ONNX",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    text_src = parser.add_mutually_exclusive_group()
    text_src.add_argument("--text", metavar="TEXT", help="Text to synthesise")
    text_src.add_argument("--file", metavar="PATH", help="Read text from a file")

    parser.add_argument(
        "--lang",
        default="eng",
        metavar="LANG",
        help=f"ISO 639-3 language code. Supported: {_SUPPORTED_LANGS}",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        metavar="PATH",
        help=(
            "Directory with the model files of the --lang voice. "
            "If omitted, models/ is used, and the model is downloaded if needed."
        ),
    )
    add_voice_args(parser)
    parser.add_argument(
        "--speaker-id",
        type=int,
        default=0,
        metavar="N",
        help="Speaker identity index for multi-speaker models",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        metavar="F",
        help="Speech rate multiplier (0.5 = slower, 2.0 = faster)",
    )
    parser.add_argument(
        "--output",
        default="output.wav",
        metavar="PATH",
        help="Output WAV file path. Use 'none' or '-' with --play to disable saving.",
    )
    parser.add_argument(
        "--play",
        action="store_true",
        help="Play audio through the default output device after synthesis",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write a WAV file. Requires --play.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="CPU thread count for ONNX runtime",
    )
    return parser.parse_args()


# ── Model download helpers ────────────────────────────────────────────────────

def _ensure_model(
    lang: str, model_dir: Optional[Path], project_dir: Path, download: bool = True
) -> Path:
    """Return the resolved TTS model directory, downloading if needed (and allowed)."""
    lang = _normalize_language(lang)
    if lang not in _TTS_MODELS:
        _error(
            f"Unsupported language '{lang}'. Supported: {list(_TTS_MODELS.keys())}"
        )

    meta = _TTS_MODELS[lang]
    if meta["backend"] == "piper_plus":
        _error(
            f"Language '{lang}' uses the '{meta['backend']}' backend and does not "
            "support sherpa-onnx model auto-resolution."
        )
    if model_dir is not None:
        if not model_dir.is_dir():
            _error(f"Model directory not found: {model_dir}")
        return model_dir

    folder = meta.get("folder", "")
    models_root = project_dir / "models" / folder
    target_dir = models_root / meta["extracted"]

    if target_dir.is_dir():
        return target_dir

    from . import model_cache

    if not folder and model_cache.try_link(target_dir, f"tts_{lang}"):
        return target_dir

    if not download:
        _no_download_error([target_dir])

    # Download and extract
    models_root.mkdir(parents=True, exist_ok=True)
    archive = models_root / meta["archive"]
    _info(f"TTS model for '{lang}' not found.")
    _download_file(meta["url"], archive)

    _info("Extracting…")
    _extract_archive(archive, meta["extracted"], target_dir)

    if not folder:
        model_cache.migrate(target_dir, f"tts_{lang}")
    _info(f"Model saved to '{target_dir}'.\n")
    return target_dir


def _no_download_error(missing: list[Path]) -> None:
    _error(
        f"Not found, and downloads are off: {', '.join(map(str, missing))}. "
        "TTS_MODEL.md lists the files that each voice needs."
    )


def _check_model_files(model_dir: Path, meta: dict, custom: bool) -> None:
    """Stop with an error that names the files *model_dir* lacks; sherpa-onnx does not."""
    names = meta["files"].values() if "files" in meta else [
        meta[key] for key in ("model", "voices", "tokens", "lexicon") if key in meta]
    missing = [name for name in names if not (model_dir / name).is_file()]
    if missing:
        hint = "" if custom else " Delete the directory to download the model again."
        _error(f"Model directory '{model_dir}' lacks {', '.join(missing)}.{hint}")


# ── TTS engine ────────────────────────────────────────────────────────────────

def resolve_voice(
    language: str,
    *,
    model_dir: str = "",
    strict: bool = False,
    warn: Optional[Callable[[str], None]] = None,
) -> str:
    """Return the key in the registry of the voice that speaks *language*.

    A voice that makes no sound any more is replaced, which *warn* is told, by the
    Supertonic one for the language. This is a ConfigError instead, like an unknown
    language, if *strict*, or with a *model_dir*: that has a certain model, which must
    not be taken for another one.
    """
    lang = _normalize_language(language)
    if lang not in _TTS_MODELS:
        _error(
            f"Unsupported language '{lang}'. Supported: {list(_TTS_MODELS.keys())}"
        )
    old = _TTS_MODELS[lang]
    if not old.get("silent"):
        return lang

    voice = f"{lang}-supertonic"
    problem = f"The '{lang}' voice makes no sound with sherpa-onnx 2.0 or newer."
    if strict or model_dir:
        _error(f"{problem} Use --lang {voice} instead.")
    (warn or _warn)(
        f"{problem} Using '{voice}' instead: another speaker, and "
        f"{_TTS_MODELS[voice]['sample_rate']} Hz instead of {old['sample_rate']} Hz. "
        "Its model is downloaded on first use (about 120 MB)."
    )
    return voice


def takes_lexicon(voice: str) -> bool:
    """Whether *voice* uses the English dictionary, which TtsConfig.lexicon extends."""
    return bool(_TTS_MODELS[voice].get("english"))


def _english_frontend(
    project_dir: Path, model_dir: Optional[Path] = None, download: bool = True
) -> tuple[str, str]:
    """Return the paths of the English dictionary and number rules.

    They are in *model_dir* or in ``models/``, where they are downloaded to if needed.
    """
    models_root = project_dir / "models"

    def locate(name: str) -> Path:
        if model_dir is not None and (model_dir / name).is_file():
            return model_dir / name
        return models_root / name

    lexicon, rules = locate(_ENGLISH_LEXICON), locate(_ENGLISH_RULES)
    missing = [path for path in (lexicon, rules) if not path.is_file()]
    if missing and not download:
        _no_download_error(missing)
    if missing:
        models_root.mkdir(parents=True, exist_ok=True)
    if lexicon in missing:
        _info("English pronunciation dictionary not found.")
        _download_file(_ENGLISH_LEXICON_URL, lexicon)
    if rules in missing:
        _info("English number rules not found.")
        archive = models_root / "english-tn.tar.bz2"
        _download_file(_ENGLISH_RULES_URL, archive)
        _extract_archive(archive, "english-tn", rules.parent)
    return str(lexicon), str(rules)


# What the Japanese voice reads: digits, Latin and Greek letters, kana and kanji. It makes a
# noise of other scripts, or fails.
_JAPANESE_LETTERS = frozenset(re.findall(
    "[0-9A-Za-zÀ-ɏͰ-Ͽぁ-ゖァ-ヺ々〆〇㐀-䶿一-鿿豈-﫿０-９Ａ-Ｚａ-ｚｦ-ﾝ]", "".join(map(chr, range(0x10000)))))


def _build_piper_plus(cfg: TtsConfig, meta: dict, project_dir: Path):
    if cfg.model_dir:
        _error(
            "--model-dir is not currently supported for Piper Plus models. "
            "Use the built-in 'jpn' language model."
        )
    piper_plus_mod = _require_piper_plus()
    models_root = project_dir / "models" / "piper-plus"
    if cfg.no_download:
        missing = [path for name in meta["files"] if not (path := models_root / name).is_file()]
        if missing:
            _no_download_error(missing)
    else:
        models_root.mkdir(parents=True, exist_ok=True)
        voices = piper_plus_mod.get_voices(models_root, update_voices=False)
        piper_plus_mod.ensure_voice_exists(
            meta["voice_name"],
            [models_root],
            models_root,
            voices,
        )
    model_path, config_path = piper_plus_mod.find_voice(meta["voice_name"], [models_root])
    return SimpleNamespace(
        backend="piper_plus",
        model=piper_plus_mod.PiperVoice.load(model_path, config_path),
        language_id=meta["language_id"],
        letters=_JAPANESE_LETTERS,
    )


def _known_letters(model_dir: Path, meta: dict) -> frozenset[str]:
    """Return the letters and digits of which a voice without English dictionary knows a sound."""
    if "lexicon" in meta:           # lines with a Chinese character and its phones
        lines = (model_dir / meta["lexicon"]).read_text(encoding="utf-8").splitlines()
        return frozenset("".join(line.split(" ", 1)[0] for line in lines))
    # A table of the characters up to U+FFFF: a number, or -1 for an unknown one.
    # sherpa-onnx ignores the characters above, and decomposes the others.
    table = np.fromfile(model_dir / meta["files"]["unicode_indexer"], dtype="<i4")
    known = set(map(chr, np.flatnonzero(table >= 0)))
    return frozenset(
        c for c in map(chr, range(len(table)))
        if any(part.isalnum() and part in known for part in unicodedata.normalize("NFKD", c)))


def build_tts(cfg: TtsConfig, project_dir: Path):
    """Build a TTS backend instance from *cfg*."""

    lang = resolve_voice(cfg.language, model_dir=cfg.model_dir, strict=cfg.strict_language)
    meta = _TTS_MODELS[lang]
    if cfg.lexicon and not takes_lexicon(lang):
        _error(f"The voice '{lang}' has no English dictionary that --lexicon could add to.")
    if meta["backend"] == "piper_plus":
        return _build_piper_plus(cfg, meta, project_dir)

    # What the user gave is checked before the first download.
    if cfg.lexicon and not Path(cfg.lexicon).is_file():
        _error(f"Pronunciation dictionary not found: {cfg.lexicon}")
    custom_dir = Path(cfg.model_dir) if cfg.model_dir else None
    model_dir = _ensure_model(lang, custom_dir, project_dir, download=not cfg.no_download)
    _check_model_files(model_dir, meta, custom=custom_dir is not None)

    tts = SimpleNamespace(backend=meta["backend"])
    dictionary, rules = nullcontext(""), ""
    if takes_lexicon(lang):
        if cfg.lexicon:
            with print_errors():
                check_custom_lexicon(cfg.lexicon, model_dir / meta["tokens"])
        lexicon, rules = _english_frontend(project_dir, custom_dir, download=not cfg.no_download)
        with print_errors():
            tts.lexicon = EnglishLexicon(
                *filter(None, (lexicon, cfg.lexicon)),
                # sherpa-onnx's Piper code does this, its Kitten code does not
                split_apostrophes=meta["backend"] == "sherpa_onnx",
            )
        dictionary = merged_lexicon(lexicon, cfg.lexicon)
    else:
        tts.letters = _known_letters(model_dir, meta)
        if "lexicon" in meta:
            dictionary = nullcontext(str(model_dir / meta["lexicon"]))

    import sherpa_onnx  # noqa: PLC0415

    with dictionary as lexicon:
        if meta["backend"] == "supertonic":
            tts.lang_code = meta["lang_code"]
            voice = {"supertonic": sherpa_onnx.OfflineTtsSupertonicModelConfig(
                **{key: str(model_dir / name) for key, name in meta["files"].items()},
            )}
        elif meta["backend"] == "kitten":
            voice = {"kitten": sherpa_onnx.OfflineTtsKittenModelConfig(
                model=str(model_dir / meta["model"]),
                voices=str(model_dir / meta["voices"]),
                tokens=str(model_dir / meta["tokens"]),
                lexicon=lexicon,
            )}
        else:
            voice = {"vits": sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(model_dir / meta["model"]),
                lexicon=lexicon,
                tokens=str(model_dir / meta["tokens"]),
            )}
        config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(**voice, num_threads=cfg.num_threads),
            rule_fsts=rules,
        )
        if not config.validate():
            _error(
                "TTS config is invalid — check that all model files exist and are valid."
            )
        tts.model = sherpa_onnx.OfflineTts(config)
    return tts


def _has_words(text: str) -> bool:
    return any(c.isalnum() for c in text)


def check_text(text: str) -> None:
    """Raise AudioError for a text without words, e.g. blank or "...".

    The voices make nothing or a short noise of it.
    """
    if not _has_words(text):
        raise AudioError("There is nothing to speak: the text has no letters or digits.")


_NO_LETTER = " The voice knows no letter of it."


def _check_letters(tts, text: str, hint: str) -> None:
    """Raise AudioError if *tts* is known to have no letter or digit of *text*.

    What it makes of such a text can be as loud as speech.
    """
    letters = getattr(tts, "__dict__", {}).get("letters")
    # sherpa-onnx also looks for the words of a dictionary in lower case.
    if letters and letters.isdisjoint(unicodedata.normalize("NFC", text + text.lower())):
        raise _no_audio(text, hint)


def missing_words(tts, text: str) -> list[str]:
    """Return the words of *text* that *tts* will probably leave out.

    Only the voices with an English dictionary are known to do that. An empty list does
    not mean that every word is pronounced well.
    """
    lexicon = getattr(tts, "__dict__", {}).get("lexicon")
    return lexicon.missing(text) if lexicon else []


def missing_words_warning(words: list[str], limit: int = 10) -> str:
    return (
        "The voice will probably leave out words that its dictionary lacks: "
        f"{', '.join(words[:limit])}{' …' if len(words) > limit else ''}. "
        "Add them with --lexicon, or try --lang eng-supertonic."
    )


def synthesise(tts, text: str, cfg: TtsConfig) -> tuple[np.ndarray, int]:
    """Synthesise *text* and return (samples, sample_rate)."""
    explicit_backend = getattr(tts, "__dict__", {}).get("backend")
    engine = getattr(tts, "__dict__", {}).get("model", tts) if explicit_backend else tts
    audio = engine.generate(text=text, sid=cfg.speaker_id, speed=cfg.speed)
    samples = np.array(audio.samples, dtype=np.float32)
    return samples, audio.sample_rate


def _output_disables_save(output: str) -> bool:
    return output.lower() in {"none", "-"}


def _should_save(cfg: TtsConfig) -> bool:
    return not cfg.no_save and not _output_disables_save(cfg.output)


# ── Supertonic-3 inter-sentence pausing ─────────────────────────────────────
# supertonic-3's own pausing at sentence-ending punctuation is too weak to be
# reliably audible (~150-200ms at best), but each individual generate() call
# pads its own clip with substantial leading/trailing silence (measured:
# ~400-550ms per edge) — enough to swamp any pause length we'd insert between
# clips if left untrimmed. So: split on sentence-ending punctuation, generate
# each sentence separately, trim each clip's own silence, then join with a
# fixed, audible gap. Validated against real audio (durations/values below
# tuned by ear): 200ms reads as a natural sentence break without dragging.
_SUPERTONIC_SENTENCE_PAUSE_MS = 200
_SUPERTONIC_SILENCE_TRIM_THRESH = 0.01
# . ! ? also occur inside 3.14 and example.com: a space or Japanese text must follow.
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[。！？])(?![。！？])\s*|(?<=[.!?])(?:\s+|(?=[ぁ-ヿ一-鿿]))")


def _split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for part in filter(None, (s.strip() for s in _SENTENCE_SPLIT_RE.split(text))):
        # Alone, a part without words ("...", "😀") would become a noise or nothing.
        if sentences and not (_has_words(part) and _has_words(sentences[-1])):
            sentences[-1] += f" {part}"
        else:
            sentences.append(part)
    return sentences


def _trim_silence(samples: np.ndarray, sample_rate: int, thresh: float = _SUPERTONIC_SILENCE_TRIM_THRESH, window_ms: float = 5.0) -> np.ndarray:
    """Trim leading/trailing near-silence (RMS below *thresh* per window).
    Leaves internal pauses (e.g. mid-sentence commas) untouched — only cuts
    the outer edges, and never touches non-empty audio's own content since it
    stops at the first/last window that's actually voiced."""
    win = max(1, int(sample_rate * window_ms / 1000))
    n_win = len(samples) // win
    if n_win == 0:
        return samples
    envs = np.array([np.sqrt(np.mean(samples[i * win:(i + 1) * win] ** 2)) for i in range(n_win)])
    voiced = np.where(envs >= thresh)[0]
    if len(voiced) == 0:
        return samples
    start = int(voiced[0]) * win
    end = min((int(voiced[-1]) + 1) * win, len(samples))
    return samples[start:end]


def _no_audio(text: str, hint: str = "") -> AudioError:
    excerpt = text if len(text) <= 60 else f"{text[:60]}…"
    return AudioError(f"No audio was made for '{excerpt}'.{hint}")


# -60 dBFS. Not higher: short words of some zho speakers only have a peak of about 0.01.
_INAUDIBLE = 0.001


def _check_audio(samples: np.ndarray, sample_rate: int, text: str, hint: str = "") -> None:
    """Refuse what a voice returned for *text* if it is not audio.

    Nothing or silence is an AudioError: the voice can speak nothing of the text.
    Anything else is not the fault of the text, and a plain SherpaError.
    """
    if samples.ndim != 1:
        raise SherpaError(f"The voice returned samples of the shape {samples.shape}")
    if not samples.size or np.abs(samples).max() < _INAUDIBLE:      # NaN is not below it
        raise _no_audio(text, hint)
    if not isinstance(sample_rate, numbers.Integral) or sample_rate <= 0:
        raise SherpaError(f"The voice returned an invalid sample rate: {sample_rate}")
    if not np.isfinite(samples).all():
        raise SherpaError("The voice returned audio with NaN or infinite samples.")


class _SpeechWave(wave.Wave_write):
    """A WAV file for Piper Plus, which writes one block per sentence."""

    def writeframes(self, data: bytes) -> None:
        if not bytes(data).strip(b"\0"):       # nothing, or only the padding
            raise AudioError("No audio was made for a part of the text.")
        super().writeframes(data)


def synthesise_to_file(tts, text: str, cfg: TtsConfig) -> Optional[tuple[np.ndarray, int]]:
    """Synthesise *text*, optionally writing cfg.output.

    Returns audio when available in memory for playback.
    Raises AudioError when the voice can speak nothing of *text*, or nothing of one of
    the sentences that are synthesised on their own, and SherpaError when what it
    returns is not audio. Nothing is written then.
    """
    backend = getattr(tts, "__dict__", {}).get("backend", "sherpa_onnx")
    should_save = _should_save(cfg)
    check_text(text)

    if backend in ("sherpa_onnx", "kitten"):
        lang = _normalize_language(cfg.language)
        hint = f" The '{lang}' voice probably knows no word of this text."
        if _TTS_MODELS.get(lang, {}).get("english"):
            text = _normalize_english(text)
            hint += " Add words with --lexicon, or try --lang eng-supertonic."
        lexicon = getattr(tts, "__dict__", {}).get("lexicon")
        if lexicon and not lexicon.knows_any(text):     # its punctuation still makes a noise
            raise _no_audio(text, hint)
        _check_letters(tts, text, hint)
        samples, sample_rate = synthesise(tts, text, cfg)
        _check_audio(samples, sample_rate, text, hint)

    elif backend == "piper_plus":
        for sentence in _split_sentences(text):
            _check_letters(tts, sentence, _NO_LETTER)
        length_scale = 1.0 / cfg.speed
        buffer = io.BytesIO()
        with _SpeechWave(buffer) as wav_file:
            tts.model.synthesize(
                text,
                wav_file,
                speaker_id=cfg.speaker_id,
                length_scale=length_scale,
                language_id=getattr(tts, "language_id", None),
            )
        buffer.seek(0)
        samples, sample_rate = _require_soundfile().read(buffer, dtype="float32")
        _check_audio(samples, sample_rate, text)
        if should_save:
            Path(cfg.output).parent.mkdir(parents=True, exist_ok=True)
            Path(cfg.output).write_bytes(buffer.getvalue())
        return samples, sample_rate

    elif backend == "supertonic":
        import sherpa_onnx  # noqa: PLC0415

        lang_code = getattr(tts, "lang_code", "en")
        letters = getattr(tts, "__dict__", {}).get("letters")
        if letters:     # Hindi digits, for example, are not among them
            text = re.sub(r"\d", lambda m: m[0] if m[0] in letters else str(int(m[0])), text)
        sample_rate = None
        parts: list[np.ndarray] = []
        sentences = _split_sentences(text)
        for sentence in sentences:
            _check_letters(tts, sentence, _NO_LETTER)
        for sentence in sentences:
            gen_config = sherpa_onnx.GenerationConfig()
            gen_config.sid = cfg.speaker_id
            gen_config.num_steps = 8
            gen_config.speed = cfg.speed
            gen_config.extra = {"lang": lang_code}
            audio = tts.model.generate(sentence, gen_config)
            clip = np.array(audio.samples, dtype=np.float32)
            _check_audio(clip, audio.sample_rate, sentence)
            if sample_rate not in (None, audio.sample_rate):
                raise SherpaError(
                    "The voice changed its sample rate between two sentences: "
                    f"{sample_rate} Hz, then {audio.sample_rate} Hz"
                )
            if parts:
                pause = int(audio.sample_rate * _SUPERTONIC_SENTENCE_PAUSE_MS / 1000)
                parts.append(np.zeros(pause, dtype=np.float32))
            sample_rate = audio.sample_rate
            parts.append(_trim_silence(clip, sample_rate))
        samples = np.concatenate(parts)

    else:
        _error(f"Unsupported TTS backend: {backend}")
        raise AssertionError("unreachable")

    if should_save:
        soundfile = _require_soundfile()
        Path(cfg.output).parent.mkdir(parents=True, exist_ok=True)
        soundfile.write(cfg.output, samples, samplerate=sample_rate)
    return samples, sample_rate


def _play(samples: np.ndarray, sample_rate: int) -> None:
    try:
        import sounddevice as sd  # noqa: PLC0415
    except ImportError:
        _error(
            "sounddevice is required for --play. "
            "Install it with: pip install sounddevice"
        )
    sd.play(samples, samplerate=sample_rate)
    sd.wait()


# ── CLI entry point ───────────────────────────────────────────────────────────

def main() -> None:
    _run_cli(_main_impl)


def _main_impl() -> None:
    args = parse_args()
    _validate_runtime_args(args)

    project_dir = Path(__file__).resolve().parent.parent

    # Resolve text input
    if args.text is not None:
        text = args.text.strip()
    elif args.file:
        p = Path(args.file)
        if not p.exists():
            _error(f"Input file not found: {args.file}")
        text = p.read_text(encoding="utf-8").strip()
    else:
        if sys.stdin.isatty():
            _console.print("[dim]Reading text from stdin (Ctrl+D to finish)…[/dim]")
        text = sys.stdin.read().strip()

    if not text:
        _error("No text provided. Use --text, --file, or pipe text via stdin.")
    with print_errors():
        check_text(text)

    model_dir = args.model_dir or ""
    cfg = TtsConfig(
        model_dir=model_dir,
        language=resolve_voice(args.lang, model_dir=model_dir, strict=args.strict_lang),
        speaker_id=args.speaker_id,
        speed=args.speed,
        output=args.output,
        play=args.play,
        no_save=args.no_save or _output_disables_save(args.output),
        num_threads=args.threads,
        lexicon=args.lexicon,
        no_download=args.no_download,
        strict_language=args.strict_lang,
    )

    _info(f"Language: {cfg.language}  |  speed: {cfg.speed}  |  speaker: {cfg.speaker_id}")
    _info("Loading TTS model…")
    tts = build_tts(cfg, project_dir)
    missing = missing_words(tts, text)
    if missing:
        _warn(missing_words_warning(missing))
    _info("Synthesising…")

    with print_errors():
        result = synthesise_to_file(tts, text, cfg)

    if cfg.play:
        if result is None:
            _error("Playback requested but no audio samples were returned.")
        samples, sample_rate = result
        _info("Playing audio…")
        _play(samples, sample_rate)

    if _should_save(cfg):
        _info(f"Saved → {cfg.output}")


if __name__ == "__main__":  # pragma: no cover
    main()
