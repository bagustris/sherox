"""English phone-level forced alignment with PocketSphinx.

The ``pocketsphinx`` package (optional extra ``align-phone``) contains a US
English acoustic model with one hidden Markov model per phone and the CMU
pronouncing dictionary, so nothing is downloaded.  Unlike CTC models, which emit
a symbol in a short spike, these models are trained to cover each phone from
start to end.

Words are looked up in the dictionary; if it lists several pronunciations, the
one that fits the audio best is used.  Words it lacks are ``unaligned``.
"""
from __future__ import annotations

import re
import unicodedata
from importlib.metadata import version
from typing import Optional

import numpy as np

from .. import AlignmentError, ConfigError
from .base import (
    STATUS_UNALIGNED,
    AlignerBackend,
    DetailedAlignment,
    UnitAlignment,
    UnitTier,
    WordAlignment,
    WordUnits,
)

_SAMPLE_RATE = 16000
_FRAME = 0.01                       # seconds
_LEXICON = "cmudict-en-us"          # its version is that of the package, see model_name
_ENGLISH = {"en", "eng", "english", "en-us", "en-gb"}
# The default beams lose correct transcripts of about a minute and more. Without any
# beam, on the other hand, words are found even in silence.
_BEAMS = {"beam": 1e-80, "pbeam": 1e-80, "wbeam": 1e-60}
_VARIANT_RE = re.compile(r"\(\d+\)$")      # the(2)


def _require_pocketsphinx():
    try:
        import pocketsphinx  # noqa: PLC0415
    except ImportError as exc:
        raise ConfigError(
            "pocketsphinx is required for the 'pocketsphinx' alignment backend. "
            "Install it with: pip install 'sherox[align-phone]'"
        ) from exc
    return pocketsphinx


class PocketSphinxBackend(AlignerBackend):
    """Forced alignment of English words and their phones (ARPAbet)."""

    name = "pocketsphinx"
    unit_types = ("phone",)

    def __init__(
        self,
        model_dir: Optional[str] = None,
        device: str = "cpu",
        num_threads: int = 1,
        language: Optional[str] = None,
    ) -> None:
        if model_dir:
            raise ConfigError("The 'pocketsphinx' backend uses its own model, not --model-dir.")
        if device != "cpu":
            raise ConfigError("The 'pocketsphinx' backend only runs on the CPU.")
        if language is not None:
            self._check_language(language)
        pocketsphinx = _require_pocketsphinx()
        self.model_name = f"pocketsphinx-{version('pocketsphinx')}-en-us"
        self._decoder = pocketsphinx.Decoder(
            samprate=_SAMPLE_RATE, bestpath=False, loglevel="FATAL", **_BEAMS)

    @staticmethod
    def _check_language(language: str) -> None:
        if language.strip().lower().replace("_", "-") not in _ENGLISH:
            raise ConfigError(
                f"The 'pocketsphinx' backend only supports English, not '{language}'.")

    # -- text ----------------------------------------------------------------

    def _entries(self, word: str) -> list[str]:
        """Dictionary entries that make up ``word``; empty if a part is unknown."""
        text = unicodedata.normalize("NFKC", word).lower().replace("’", "'").replace("‘", "'")
        text = re.sub(r"^[^\w']+|[^\w']+$", "", text)
        parts = [text] if self._entry(text) else [
            p for p in re.split(r"[-‐‑–—/]+", text) if p]
        entries = [self._entry(p) for p in parts]
        return entries if all(entries) else []

    def _entry(self, text: str) -> Optional[str]:
        """``text`` as the dictionary spells it: 'tis, but also tea without quotes, a.m."""
        bare = text.strip("'")
        # The period comes last: "in." at the end of a sentence is not the entry for inch.
        forms = (text, bare, f"{bare}.")
        if "." in bare or bare == "vs":     # but "u.s" and "vs" are other words than "u.s.", "vs."
            forms = forms[::-1]
        return next((e for e in forms if self._known(e)), None)

    def _known(self, entry: str) -> bool:
        # Fillers such as <sil> and [NOISE] are also in the dictionary, but not words.
        return entry.strip("'.")[:1].isalnum() and bool(self._phones(entry))

    def _phones(self, entry: str) -> list[str]:
        return (self._decoder.lookup_word(entry) or "").split()

    # -- alignment -----------------------------------------------------------

    def _decode(self, pcm: bytes) -> None:
        self._decoder.start_utt()
        self._decoder.process_raw(pcm, full_utt=True)
        self._decoder.end_utt()

    def _segments(self, audio: np.ndarray, entries: list[str]) -> list[tuple[str, list]]:
        """``(entry, [(phone, start, end), …])`` for each of ``entries``, in seconds."""
        pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
        failed = AlignmentError(
            "PocketSphinx found no alignment. Check that the transcript matches the audio."
        )
        self._decoder.reinit_feat()         # forget the previous recording's noise level
        try:
            # First pass: words and pronunciations. Second pass: phones.
            self._decoder.set_align_text(" ".join(entries))
            self._decode(pcm)
            if self._decoder.hyp() is None:
                raise failed
            self._decoder.set_alignment()
            self._decode(pcm)
            alignment = self._decoder.get_alignment()
        except RuntimeError as exc:
            raise failed from exc
        segments = []
        for word in alignment or []:
            if word.name.startswith(("<", "[")):        # silence and noise
                continue
            segments.append((word.name, [
                (p.name, p.start * _FRAME, (p.start + p.duration) * _FRAME) for p in word]))
        if [_VARIANT_RE.sub("", name) for name, _ in segments] != entries:
            raise failed
        return segments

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
        self._check_language(language)
        self.check_support(units, diagnostics)
        if sample_rate != _SAMPLE_RATE:
            raise AlignmentError(f"Expected {_SAMPLE_RATE} Hz audio, got {sample_rate} Hz")
        entries = [self._entries(w) for w in words]
        flat = [e for word_entries in entries for e in word_entries]
        segments = iter(self._segments(audio, flat) if flat else [])

        duration = audio.size / sample_rate
        aligned = []
        tier = UnitTier(type="phone", notation="arpabet", timing="segment", lexicon=_LEXICON)
        for i, (word, word_entries) in enumerate(zip(words, entries)):
            phones = [
                UnitAlignment(unit=name, start=round(start, 3), end=round(min(end, duration), 3))
                for _ in word_entries for name, start, end in next(segments)[1]
            ]
            if phones:
                aligned.append(WordAlignment(i, word, phones[0].start, phones[-1].end))
            else:
                aligned.append(WordAlignment(i, word, status=STATUS_UNALIGNED))
            tier.words.append(WordUnits(
                index=i,
                word=word,
                spoken=" ".join(p.unit for p in phones),
                source="dictionary" if phones else None,
                ambiguous=any(self._phones(f"{e}(2)") for e in word_entries),
                units=phones,
            ))
        return DetailedAlignment(words=aligned, units=tier if units else None)
