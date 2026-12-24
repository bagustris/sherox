"""Japanese text support for forced alignment: word segmentation and readings.

Japanese is written without spaces and mostly in kanji, while the default
Japanese model emits hiragana.  :func:`segment` splits a transcript into words
and :func:`readings` gives the hiragana of each word; both use ``fugashi`` with
the ``unidic-lite`` dictionary (optional extra ``align-ja``), imported lazily.
:func:`mora_starts` and :func:`sound_variants` work on kana and need no dictionary.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Optional

from .. import ConfigError

# Particles, auxiliaries and suffixes join the word before them (食べ+まし+た),
# prefixes the word after them (お+母+さん).
_GLUE_POS = {"助詞", "助動詞", "接尾辞"}
_PREFIX_POS = "接頭辞"
_PUNCT_POS = {"補助記号", "記号"}
_OPENING = set("「『（(【［[〈《〔“‘{｛")
_QUOTES = set("\"＂")                   # opening and closing by turns
# Particles after these still belong to the word (「はい」と, 50%の), unlike after 。or 、
_CLOSING = set("」』）)】］]〉》〕”’}｝%％‰℃°") | _QUOTES
_KANA_RE = re.compile(r"[\u3041-\u3096\u30a1-\u30f6ー]")
_KATAKANA_RE = re.compile(r"[ァ-ヴー]+")

# Kanji (with 々〆〇ヶ) and digits cannot be aligned without a reading.
_NEEDS_READING = r"\u3400-\u9fff\uf900-\ufaff\U00020000-\U0003ffff々〆〇ヶヵ0-9"
_NEEDS_READING_RE = re.compile(f"[{_NEEDS_READING}]")
# Letters and symbols only have one if the dictionary knows them (ＮＨＫ, ％, ℃, Ⅲ).
_MAY_HAVE_READING_RE = re.compile(f"[{_NEEDS_READING}Ａ-Ｚａ-ｚⅠ-ⅿ％℃]")

# How the dictionary spells things: narrow digits, wide letters and %, usual kanji.
# One character for one, so that positions in the text do not move.
_DICTIONARY_FORM = str.maketrans({
    **{chr(ord("０") + d): str(d) for d in range(10)},
    **{chr(c): chr(c + 0xFEE0) for c in (*range(0x41, 0x5B), *range(0x61, 0x7B), 0x25)},
    "𠮟": "叱", "𠮷": "吉", "髙": "高", "濵": "濱",
})
_WIDE_POINT_RE = re.compile(r"(?<=[0-9０-９])[．，](?=[0-9０-９])")
_NUMBER_RE = re.compile(r"[0-9]+(?:,[0-9]{3}(?![0-9]))*(?:\.[0-9]+)*")

# A line break between two of these (kana, kanji, their punctuation) is only a wrap.
# Not ・, which starts list items.
_WRAPPABLE = (r"[\u3001-\u30fa\u30fc-\u30ff\u3400-\u9fff\uf900-\ufaff\uff66-\uff9f"
              r"！？，．（）\U00020000-\U0003ffff]")
_LINE_WRAP_RE = re.compile(rf"(?<={_WRAPPABLE})[^\S\n]*\n[^\S\n]*(?={_WRAPPABLE})")

# UniDic lists the formal reading first; these are the ones normally spoken.
_READING_OVERRIDES = {("私", "わたくし"): "わたし"}
# Before さん etc. unidic-lite still reads these as はは, ちち, あに, あね, そふ, そぼ.
_FAMILY = {"母": "かあ", "父": "とう", "兄": "にい", "姉": "ねえ", "祖父": "じい", "祖母": "ばあ"}
_FAMILY_SUFFIXES = {"さん", "ちゃん", "さま", "様"}

_DIGITS = ("", "いち", "に", "さん", "よん", "ご", "ろく", "なな", "はち", "きゅう")
_SOUND_CHANGES = {
    "さんひゃく": "さんびゃく", "ろくひゃく": "ろっぴゃく", "はちひゃく": "はっぴゃく",
    "さんせん": "さんぜん", "はちせん": "はっせん",
}
_MONTHS = {4: "し", 7: "しち", 9: "く"}
_KANJI_MONTHS = {"四": "し", "七": "しち", "九": "く"}
# Days read with か (ふつか); all others are a plain number with にち.
_DAYS = {2: "ふつ", 3: "みっ", 4: "よっ", 5: "いつ", 6: "むい", 7: "なの", 8: "よう",
         9: "ここの", 10: "とお", 14: "じゅうよっ", 20: "はつ", 24: "にじゅうよっ"}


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


def check_dictionary(words: list[str]) -> None:
    """Raise :class:`ConfigError` if ``words`` need the dictionary and it is missing."""
    if any(_NEEDS_READING_RE.search(_plain(w)) for w in words):
        _require_tagger()


# ── Characters and numbers ───────────────────────────────────────────────────

def to_hiragana(text: str) -> str:
    """Shift katakana to hiragana; ー and everything else is unchanged."""
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in text)


def join_lines(text: str) -> str:
    """Undo line wrapping: drop single line breaks between Japanese characters.

    Japanese wraps anywhere, even inside a word.  Blank lines are kept.
    """
    return _LINE_WRAP_RE.sub("", text)


def _dictionary_form(text: str) -> str:
    """``text`` as the dictionary spells it, with the same length."""
    text = _WIDE_POINT_RE.sub(lambda m: "." if m[0] == "．" else ",", text)
    return text.translate(_DICTIONARY_FORM)


def _plain(word: str) -> str:
    """``word`` without compatibility characters or spaces, ready for the dictionary."""
    # NFKC would turn Ⅲ into Latin letters and ℃ into °C, which have no reading.
    text = "".join(c if "Ⅰ" <= c <= "ⅿ" else unicodedata.normalize("NFKC", c) for c in word)
    text = unicodedata.normalize("NFC", text).replace("°C", "℃")
    return _dictionary_form("".join(text.split()))


def number_reading(n: int) -> str:
    """Plain reading of ``0 <= n < 10**16`` (counters' sound changes are not applied)."""
    if n == 0:
        return "ぜろ"
    for unit, name in ((10**12, "ちょう"), (10**8, "おく"), (10**4, "まん")):
        if n >= unit:
            high, low = divmod(n, unit)
            out = number_reading(high) + name
            if name == "ちょう":
                out = out.replace("ちちょう", "っちょう").replace("じゅうちょう", "じゅっちょう")
            return out + (number_reading(low) if low else "")
    out = ""
    for unit, name in ((1000, "せん"), (100, "ひゃく"), (10, "じゅう")):
        q, n = divmod(n, unit)
        if q:
            part = ("" if q == 1 else _DIGITS[q]) + name
            out += _SOUND_CHANGES.get(part, part)
    return out + _DIGITS[n]


def _digit_by_digit(digits: str) -> str:
    return "".join(number_reading(int(d)) for d in digits)


def _written_number_reading(number: str) -> str:
    """Reading of a match of ``_NUMBER_RE``: ``1,200``, ``3.14``, ``0120``."""
    whole, *decimals = number.split(".")
    digits = whole.replace(",", "")
    # Long numbers without separators and those with a leading 0 are phone numbers, codes…
    is_code = (len(digits) > 1 and digits[0] == "0") or len(digits) > (8 if digits == whole else 16)
    if is_code:
        out = _digit_by_digit(digits)
    elif decimals and digits == "0":
        out = "れい"
    else:
        out = number_reading(int(digits))
    return "てん".join([out, *map(_digit_by_digit, decimals)])


def _date_reading(number: str, before: str, after: str) -> Optional[tuple[str, str]]:
    """Readings of ``number`` and ``after`` if they are a month or a day, else ``None``."""
    if after not in ("月", "日", "日間"):
        return None
    n = int(number) if number.isdigit() and len(number) <= 2 else None      # 04月 is 4月
    plain = _written_number_reading(number) if n is None else number_reading(n)
    if after == "月":
        return _MONTHS.get(n, plain), "がつ"
    if n == 1 and before.endswith("月") and after == "日":
        return "つい", "たち"           # otherwise 1日 is a duration, いちにち
    if n in (19, 29):
        plain = plain.replace("きゅう", "く")
    number_part, day = (_DAYS[n], "か") if n in _DAYS else (plain, "にち")
    return number_part, day + ("かん" if after == "日間" else "")


# ── Readings ─────────────────────────────────────────────────────────────────

def _token_reading(token, before: str, after: str, keep_katakana: bool) -> str:
    surface = token.surface
    if keep_katakana and _KATAKANA_RE.fullmatch(surface):
        return surface
    if after in _FAMILY_SUFFIXES:
        # お義父さん is said like お父さん.
        name = surface[1:] if surface[0] == "義" and before in ("お", "御") else surface
        if name in _FAMILY:
            return _FAMILY[name]
    if after == "月" and surface in _KANJI_MONTHS:
        return _KANJI_MONTHS[surface]
    kana = to_hiragana(token.feature.kana or "")
    if not kana or kana == "*":
        return to_hiragana(unicodedata.normalize("NFKC", surface))
    return _READING_OVERRIDES.get((surface, kana), kana)


def readings(words: list[str], keep_katakana: bool = False) -> list[str]:
    """Return the hiragana reading of each word, in order.

    Words are read in the context of the whole list, because many kanji have
    several readings.  Kana words are only shifted to hiragana, or left as they
    are with ``keep_katakana`` (for models that emit both).  Parts without a
    known reading (most Latin words, symbols) are left as they are; the caller
    drops what its vocabulary lacks.
    """
    plain = [_plain(w) for w in words]
    kana_only = [unicodedata.normalize("NFKC", w) for w in plain]
    if not keep_katakana:
        kana_only = [to_hiragana(w) for w in kana_only]
    if not any(_MAY_HAVE_READING_RE.search(w) for w in plain):
        return kana_only
    try:
        tagger = _require_tagger()
    except ConfigError:
        if any(_NEEDS_READING_RE.search(w) for w in plain):
            raise
        return kana_only                # only letters or symbols: they stay unaligned

    # MeCab never builds a token across a space, so tokens map onto words exactly.
    text = " ".join(plain)
    owner = [i for i, w in enumerate(plain) for _ in range(len(w) + 1)]
    numbers = {m.start(): m for m in _NUMBER_RE.finditer(text)}
    tokens = []                         # (start, token); a number is a match, not a token
    pos = 0
    for token in tagger(text):
        start = text.find(token.surface, pos)
        if start < 0 or not token.surface.strip():
            continue
        end = start + len(token.surface)
        if start in numbers and end <= numbers[start].end():
            tokens.append((start, numbers[start]))
            end = numbers[start].end()  # skips the rest of 3.14, which is several tokens
        else:
            tokens.append((start, token))
        pos = end

    surfaces = ["", *(t[0] if isinstance(t, re.Match) else t.surface for _, t in tokens), ""]
    out = [""] * len(words)
    unit = None                         # reading of 月 or 日, set by the number before it
    for k, (start, token) in enumerate(tokens, 1):
        before, surface, after = surfaces[k - 1:k + 2]
        if unit is not None:
            reading, unit = unit, None
        elif isinstance(token, re.Match):
            date = _date_reading(surface, before, after)
            reading, unit = date or (_written_number_reading(surface), None)
        else:
            reading = _token_reading(token, before, after, keep_katakana)
        out[owner[start]] += reading
    return [reading if _MAY_HAVE_READING_RE.search(w) else kana
            for w, reading, kana in zip(plain, out, kana_only)]


def has_other_readings(word: str) -> bool:
    """Whether the reading of ``word`` was a choice between several.

    True if the dictionary knows another reading for the same division into
    tokens (何, 日本, 明日), or if there are digits, whose reading depends on the
    counter.  Other divisions (東京 as 東 + 京) are nearly always wrong and ignored.
    """
    text = _plain(word)
    if not _MAY_HAVE_READING_RE.search(text):
        return False
    if re.search("[0-9]", text):
        return True
    paths = [[(t.surface, to_hiragana(t.feature.kana or "")) for t in path]
             for path in _require_tagger().nbestToNodeList(text, 10)]
    best = paths[0]
    return any(path != best and [t[0] for t in path] == [t[0] for t in best]
               for path in paths[1:])


# ── Kana ─────────────────────────────────────────────────────────────────────

_SMALL_VOWELS = set("ぁぃぅぇぉ")
_NO_VOWEL = set("っん")
_SAME_SOUND = str.maketrans("ぢづを", "じずお")


def is_kana(ch: str) -> bool:
    return bool(_KANA_RE.fullmatch(ch))


def _vowel(ch: str) -> str:
    """``"A"``, ``"I"``, ``"U"``, ``"E"`` or ``"O"`` of a kana, or ``""``."""
    if ch == "ー" or ch in _NO_VOWEL or not is_kana(ch):
        return ""
    return unicodedata.name(ch)[-1]         # "HIRAGANA LETTER SMALL YA" → "A"


def mora_starts(chars: list[str]) -> list[bool]:
    """Whether each character starts a mora.

    きゃ, ふぁ and てぃ are one mora; っ, ん and ー are one each, and so is a small
    vowel that only lengthens the one before it (ねぇ).  A run of characters that
    are not kana counts as one unit.
    """
    kana = [to_hiragana(c) for c in chars]
    starts = []
    for i, c in enumerate(kana):
        before = kana[i - 1] if i else ""
        if not is_kana(c):
            joins = bool(before) and not is_kana(before)
        elif c in "ゃゅょゎ":
            joins = bool(_vowel(before)) and before not in "ゃゅょゎ"
        elif c in _SMALL_VOWELS:
            joins = bool(_vowel(before)) and _vowel(before) != _vowel(c)
        else:
            joins = False
        starts.append(not joins)
    return starts


def sound_variants(chars: list[str]) -> list[list[str]]:
    """Ways to write the same sounds, one character for one, as written first.

    Two spellings of one pronunciation have a variant in common at every
    position: とおり, とうり and とーり are all とおり, ねぇ and ねえ are ねえ, and
    ぢ, づ and を are じ, ず and お; a final は or へ, usually the particle, can
    be わ or え.
    """
    out: list[str] = []
    for c in (to_hiragana(c).translate(_SAME_SOUND) for c in chars):
        before = _vowel(out[-1]) if out else ""
        if c == "ー" and before:
            c = "あいうえお"["AIUEO".index(before)]
        elif (before, c) in {("O", "う"), ("E", "い")}:
            c = "お" if c == "う" else "え"
        elif c in _SMALL_VOWELS and _vowel(c) == before:
            c = chr(ord(c) + 1)                 # ぁ → あ
        out.append(c)
    variants = [[to_hiragana(c) for c in chars], out]
    if len(out) > 1 and out[-1] in "はへ":
        variants.append([*out[:-1], {"は": "わ", "へ": "え"}[out[-1]]])
    return variants


# ── Segmentation ─────────────────────────────────────────────────────────────

def segment(text: str) -> list[str]:
    """Split Japanese ``text`` into words.

    A word is a content word with the particles, auxiliaries and suffixes that
    follow it (``学校へ``, ``食べました``).  Punctuation stays on the word before
    it, opening brackets and leading punctuation on the word after.  Existing
    whitespace always separates words, and the words joined give back the text
    (in Unicode NFC) without whitespace.
    """
    tagger = _require_tagger()
    words: list[str] = []
    in_quotes = False
    for chunk in unicodedata.normalize("NFC", text).split():
        units: list[str] = []
        attach_next = False          # last unit is a prefix, opening bracket or punctuation
        end = 0
        for surface, pos in _split_punctuation(tagger(_dictionary_form(chunk))):
            start, end = end, end + len(surface)
            surface = chunk[start:end]                      # as written
            quote = surface in _QUOTES
            in_quotes ^= quote
            opening = surface[0] in _OPENING or (quote and in_quotes)
            after_number = bool(units) and units[-1][-1].isdigit()
            after_punct = bool(units) and not _is_word_char(units[-1][-1])
            in_number = surface[0].isdigit() and bool(
                units and re.search(r"\d[,.]$", unicodedata.normalize("NFKC", units[-1])))
            glue = bool(units) and not opening and (
                attach_next
                or in_number
                or pos in _PUNCT_POS
                or (surface in ("%", "％") and after_number)
                or (pos in _GLUE_POS and (not after_punct or units[-1][-1] in _CLOSING))
            )
            if glue or (opening and attach_next):
                units[-1] += surface
            else:
                units.append(surface)
            attach_next = opening or pos == _PREFIX_POS or (
                pos in _PUNCT_POS and (attach_next or len(units[-1]) == len(surface)))
        words.extend(units)
    return words


def _split_punctuation(tokens):
    """Yield ``(surface, part of speech)``, one character at a time for punctuation.

    The tagger returns runs such as ``,"`` as one token.
    """
    for token in tokens:
        pos = token.feature.pos1
        for surface in token.surface if pos in _PUNCT_POS else [token.surface]:
            yield surface, pos


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or bool(_KANA_RE.match(ch)) or ch in "々〆〇"
