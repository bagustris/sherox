"""Pronunciation dictionary of the English Piper and Kitten voices (sherox.tts).

sherpa-onnx looks every word up in a file with lines such as ``hello || h ə l ˈ o ʊ`` and
leaves out the words it does not find, with no more than a message of its C++ code.
This module tells which words those are, and adds a user's own entries.
"""
import codecs
import re
import tempfile
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator

from . import ConfigError

_SEPARATOR = "||"
# The only ones of the 3000 most frequent English words that the published dictionary
# lacks, apart from abbreviations.
_COMMON_WORDS = {"or": "ɔː ɹ", "her": "h ɜː", "per": "p ɜː", "seem": "sˈ iː m"}
# The lookup fails for words that touch these characters.
_PUNCTUATION = str.maketrans({
    "‘": "'", "’": "'", "“": " ", "”": " ", '"': " ", "(": " ", ")": " ", "–": ", ", "—": ", ",
    "\u2010": "-", "\u2011": "-", "\u2212": "-",         # hyphens and the minus sign
    "\u00ad": "",                                       # soft hyphen
    "、": ", ", "，": ", ", "。": ". ", "！": "! ", "？": "? ", "：": ": ", "；": "; ",
})
# The number rules read €80, but not 80€. A space would turn the hyphen of 80€-90€ into
# a minus, so that one follows only before a letter or digit: 25°C.
_UNITS = {"€": "euros", "£": "pounds", "°": "degrees"}
_UNIT_AFTER_NUMBER = re.compile(r"(?<=\d)(?:\s*°|\s*[€£](?!\.?\d)|[€£])(?=(\w?))")
# All but words, and what the number rules or the voices understand.
_OTHER_SIGN = re.compile(r"[^\w \t\r\n'.,:;!?…$€£%&*+=/\\|~#@<>-]|[€£](?!\.?\d)")
# 'hello' and dogs', but not it's
_OUTER_APOSTROPHE = re.compile(r"(?<!\w)'|'(?!\w)")
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
# What the number rules write out: 5, 3rd and 5pm, but not 10km, 1990s or mp3.
_NUMBER = re.compile(r"[0-9]+(?:st|nd|rd|th|am|pm)?")


def normalize(text: str) -> str:
    """Separate the words of *text* from quotes, brackets, dashes and other signs."""
    text = unicodedata.normalize("NFC", text).translate(_PUNCTUATION)
    text = _UNIT_AFTER_NUMBER.sub(lambda m: f" {_UNITS[m[0][-1]]}{' ' if m[1] else ''}", text)
    return _OUTER_APOSTROPHE.sub(" ", _OTHER_SIGN.sub(" ", text))


def _entries(path: Path) -> Iterator[tuple[int, str, str]]:
    """Yield the line number, the word and the phones of every entry of a dictionary."""
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ConfigError(f"Cannot read the pronunciation dictionary '{path}': {exc}") from exc
    for number, line in enumerate(lines, 1):
        if line.strip() and not line.startswith("#"):
            word, _, phones = line.partition(_SEPARATOR)
            yield number, unicodedata.normalize("NFC", word.strip()), phones.strip()


class EnglishLexicon:
    """The words that an English voice can pronounce."""

    def __init__(self, *paths: str | Path, split_apostrophes: bool) -> None:
        """*split_apostrophes*: the voice reads an unknown "Tokyo's" as "Tokyo" and "s"."""
        self._split_apostrophes = split_apostrophes
        self._words = set(_COMMON_WORDS)
        self._phrases: dict[str, list[str]] = {}       # those that contain a word
        for path in paths:
            for _, entry, _ in _entries(Path(path)):
                words = _WORD.findall(entry.lower())
                if " " not in entry:
                    self._words.add(entry.lower())
                else:
                    for word in words:
                        self._phrases.setdefault(word, []).append(f" {' '.join(words)} ")

    def missing(self, text: str) -> list[str]:
        """Return the words of *text*, each once, that the voice will probably leave out."""
        words = _WORD.findall(normalize(text))
        spoken = f" {' '.join(words).lower()} "
        return [word for word in dict.fromkeys(words) if not self._knows(word.lower(), spoken)]

    def knows_any(self, text: str) -> bool:
        """Whether the voice can speak at least one word of *text*."""
        words = dict.fromkeys(_WORD.findall(normalize(text)))
        return len(self.missing(text)) < len(words)

    def _knows(self, word: str, spoken: str) -> bool:
        if word in self._words or _NUMBER.fullmatch(word):
            return True
        if any(phrase in spoken for phrase in self._phrases.get(word, ())):
            return True
        return self._split_apostrophes and "'" in word and all(
            self._knows(part, spoken) for part in word.split("'"))


def check_custom_lexicon(path: str | Path, tokens: str | Path) -> None:
    """Raise ConfigError unless *path* has only entries that a voice can use.

    *tokens* is the ``tokens.txt`` of the voice. sherpa-onnx ignores what it does not
    understand, so that a typing error would only be heard.
    """
    # "<symbol> <id>"
    known = {line[0] for line in Path(tokens).read_text(encoding="utf-8").splitlines() if line}
    known.add(" ")                                     # stands between the phones
    empty = True
    for number, word, phones in _entries(Path(path)):
        where = f"{path}, line {number}"
        if not word or not phones:
            raise ConfigError(f"{where}: expected 'word {_SEPARATOR} phones'")
        unknown = sorted(set(phones) - known)
        if unknown:
            raise ConfigError(
                f"{where}: the voice has no phone {', '.join(map(repr, unknown))} in '{phones}'")
        if normalize(word).split() != word.split():
            raise ConfigError(f"{where}: '{word}' has a sign that is taken out of the text")
        empty = False
    if empty:
        raise ConfigError(f"The pronunciation dictionary is empty: {path}")


@contextmanager
def merged_lexicon(lexicon: str, custom: str) -> Iterator[str]:
    """Give the path of a dictionary in which the entries of *custom* replace the others.

    The file is temporary: sherpa-onnx reads it while it loads the voice.
    """
    def lines(entries: Iterable[tuple[str, str]]) -> bytes:
        return "".join(f"{word} {_SEPARATOR} {phones}\n" for word, phones in entries).encode()

    with tempfile.TemporaryDirectory(prefix="sherox-") as folder:
        merged = Path(folder) / "lexicon.txt"
        # The last entry of a word counts.
        with merged.open("wb") as out:
            out.write(lines(_COMMON_WORDS.items()))
            out.write(Path(lexicon).read_bytes().removeprefix(codecs.BOM_UTF8) + b"\n")
            if custom:
                out.write(lines(entry[1:] for entry in _entries(Path(custom))))
        yield str(merged)
