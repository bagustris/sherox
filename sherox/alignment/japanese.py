"""Japanese text support for forced alignment: word segmentation and readings.

Japanese is written without spaces and mostly in kanji, while the default
Japanese model emits hiragana.  :func:`segment` splits a transcript into words
and :func:`readings` gives the hiragana of each word; both use ``fugashi`` with
the ``unidic-lite`` dictionary (optional extra ``align-ja``), imported lazily.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from .. import ConfigError

# Particles, auxiliaries and suffixes join the word before them (食べ+まし+た),
# prefixes the word after them (お+母+さん).
_GLUE_POS = {"助詞", "助動詞", "接尾辞"}
_PREFIX_POS = "接頭辞"
_PUNCT_POS = {"補助記号", "記号"}
_OPENING = set("「『（(【［[〈《〔“‘{｛")
_KANA_RE = re.compile(r"[\u3041-\u3096\u30a1-\u30f6ー]")
# Kanji (with 々〆〇ヶ) and digits need a reading; anything else is kana or is skipped.
_NEEDS_READING_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff々〆〇ヶヵ0-9]")
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
# UniDic lists the formal reading first; these are the ones normally spoken.
_READING_OVERRIDES = {("私", "わたくし"): "わたし"}
# unidic-lite reads these as はは, ちち, あに, あね.
_FAMILY_RE = re.compile(r"([母父兄姉])(?=さん|ちゃん|さま|様)")
_FAMILY = {"母": "かあ", "父": "とう", "兄": "にい", "姉": "ねえ"}

_DIGITS = ("", "いち", "に", "さん", "よん", "ご", "ろく", "なな", "はち", "きゅう")
_SOUND_CHANGES = {
    "さんひゃく": "さんびゃく", "ろくひゃく": "ろっぴゃく", "はちひゃく": "はっぴゃく",
    "さんせん": "さんぜん", "はちせん": "はっせん",
}


def is_japanese(language: str) -> bool:
    return language.strip().lower().replace("_", "-") in {
        "ja", "ja-jp", "jp", "jpn", "japanese"}


def _require_tagger():
    try:
        import fugashi  # noqa: PLC0415
        import unidic_lite  # noqa: F401, PLC0415
    except ImportError as exc:
        raise ConfigError(
            "Japanese text needs fugashi and unidic-lite. "
            "Install them with: pip install 'sherox[align-ja]'"
        ) from exc
    return _load_tagger(fugashi, unidic_lite.DICDIR)


@lru_cache(maxsize=1)
def _load_tagger(fugashi, dicdir: str):
    # Name the dictionary: fugashi would otherwise prefer a full `unidic` if installed.
    return fugashi.Tagger(f'-d "{dicdir}"')


def to_hiragana(text: str) -> str:
    """Shift katakana to hiragana; ー and everything else is unchanged."""
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in text)


def number_reading(n: int) -> str:
    """Plain reading of ``0 <= n < 10**8`` (counters' sound changes are not applied)."""
    if n == 0:
        return "ぜろ"
    if n >= 10_000:
        high, low = divmod(n, 10_000)
        return number_reading(high) + "まん" + (number_reading(low) if low else "")
    out = ""
    for unit, name in ((1000, "せん"), (100, "ひゃく"), (10, "じゅう")):
        q, n = divmod(n, unit)
        if q:
            part = ("" if q == 1 else _DIGITS[q]) + name
            out += _SOUND_CHANGES.get(part, part)
    return out + _DIGITS[n]


def _token_reading(token) -> str:
    surface = unicodedata.normalize("NFKC", token.surface)
    if re.fullmatch(r"[0-9]+", surface):
        if len(surface) > 8 or (len(surface) > 1 and surface[0] == "0"):
            return "".join(number_reading(int(d)) for d in surface)   # read digit by digit
        return number_reading(int(surface))
    kana = to_hiragana(token.feature.kana or "")
    if not kana or kana == "*":
        return to_hiragana(surface)
    return _READING_OVERRIDES.get((surface, kana), kana)


def readings(words: list[str]) -> list[str]:
    """Return the hiragana reading of each word, in order.

    Words are read in the context of the whole list, because many kanji have
    several readings.  Kana words are only shifted to hiragana.  Parts without a
    known reading (Latin script, symbols) are left as they are; the caller drops
    what its vocabulary lacks.
    """
    plain = [_THOUSANDS_RE.sub("", unicodedata.normalize("NFKC", w)) for w in words]
    plain = [_FAMILY_RE.sub(lambda m: _FAMILY[m[1]], "".join(w.split())) for w in plain]
    if not any(_NEEDS_READING_RE.search(w) for w in plain):
        return [to_hiragana(w) for w in plain]

    # MeCab never builds a token across a space, so tokens map onto words exactly.
    text = " ".join(plain)
    owner = [i for i, w in enumerate(plain) for _ in range(len(w) + 1)]
    out = [""] * len(words)
    pos = 0
    for token in _require_tagger()(text):
        start = text.find(token.surface, pos)
        if start < 0 or not token.surface.strip():
            continue
        pos = start + len(token.surface)
        out[owner[start]] += _token_reading(token)
    return [r if _NEEDS_READING_RE.search(w) else to_hiragana(w) for w, r in zip(plain, out)]


def segment(text: str) -> list[str]:
    """Split Japanese ``text`` into words.

    A word is a content word with the particles, auxiliaries and suffixes that
    follow it (``学校へ``, ``食べました``).  Punctuation stays on the word before
    it, opening brackets on the word after.  Existing whitespace always
    separates words, and the words joined give back the text without whitespace.
    """
    tagger = _require_tagger()
    words: list[str] = []
    for chunk in text.split():
        units: list[str] = []
        attach_next = False          # last unit is a prefix or opening bracket
        for token in tagger(chunk):
            surface, pos = token.surface, token.feature.pos1
            opening = surface[0] in _OPENING
            after_punct = bool(units) and not _is_word_char(units[-1][-1])
            in_number = surface[0].isdigit() and bool(
                units and re.search(r"\d[,.]$", unicodedata.normalize("NFKC", units[-1])))
            glue = bool(units) and not opening and (
                attach_next
                or in_number
                or pos in _PUNCT_POS
                or (pos in _GLUE_POS and (not after_punct or units[-1][-1] in "」』）)】］]"))
            )
            if glue or (opening and attach_next):
                units[-1] += surface
            else:
                units.append(surface)
            attach_next = opening or pos == _PREFIX_POS or (
                attach_next and pos in _PUNCT_POS)
        words.extend(units)
    return words


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or bool(_KANA_RE.match(ch)) or ch in "々〆〇"
