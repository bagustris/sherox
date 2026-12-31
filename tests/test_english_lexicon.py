"""Tests for sherox.english_lexicon.

What sherpa-onnx 2.0.4 leaves out was read from the messages of its C++ code.
"""
from pathlib import Path

import pytest

from sherox import ConfigError
from sherox.english_lexicon import EnglishLexicon, check_custom_lexicon, merged_lexicon, normalize

_WORDS = """\
# Lexicon: word(s) || space-separated phones
a || ə
and || æ n d
it's || ɪ t s
i || a ɪ
john || d ʒ
known || n o ʊ n
hello || h ə
rock || ɹ
n || ɛ n
s || ɛ s
well || w ɛ l
baton rouge || b æ
I've had || a ɪ v
"""


@pytest.fixture
def lexicon(tmp_path):
    path = tmp_path / "lexicon.txt"
    path.write_text(_WORDS, encoding="utf-8")
    return path


@pytest.mark.parametrize("text, piper, kitten", [
    ("Hello, hello!", [], []),
    ("Sherox and Zürich and sherox.", ["Sherox", "Zürich", "sherox"], ["Sherox", "Zürich", "sherox"]),
    ("Sherox and Sherox", ["Sherox"], ["Sherox"]),
    ("It’s John's", [], ["John's"]),                        # Piper reads "John", "s"
    ("Sherox's", ["Sherox's"], ["Sherox's"]),
    ("'hello' “hello” (hello) hello—hello", [], []),
    ("rock 'n' rock", [], []),
    ("well-known", [], []),
    ("5 3rd 11TH 5pm $5.20 1,000 3/14/2026 50%", [], []),   # the number rules
    ("10km 1990s mp3 4K", ["10km", "1990s", "mp3", "4K"], ["10km", "1990s", "mp3", "4K"]),
    ("Baton Rouge", [], []),
    ("Baton, and Rouge", ["Baton", "Rouge"], ["Baton", "Rouge"]),
    ("I've had, I've", [], []),
    ("I've", ["I've"], ["I've"]),
    ("日本語 😀", ["日本語"], ["日本語"]),
    ("cafe\u0301 hello", ["café"], ["café"]),
])
def test_missing(lexicon, text, piper, kitten):
    assert EnglishLexicon(lexicon, split_apostrophes=True).missing(text) == piper
    assert EnglishLexicon(lexicon, split_apostrophes=False).missing(text) == kitten


def test_knows_any(lexicon):
    words = EnglishLexicon(lexicon, split_apostrophes=False)
    assert words.knows_any("Sherox, hello")
    assert not words.knows_any("Sherox, Sherox.")
    assert not words.knows_any("...")


@pytest.mark.parametrize("text, words", [
    ("A man—my uncle: “it’s (fine)” 'now'", "A man, my uncle: it's fine now"),
    ("Good\u00a0morning,\u202feveryone\u200b.", "Good morning, everyone ."),
    ("Windows® and Linux™", "Windows and Linux"),
    ("Press [enter], run `help`", "Press enter , run help"),
    ("«hello» „hello‚ {hello} • hello§ hello→hello", "hello hello hello hello hello hello"),
    ("well\u2011known well\u2010known co\u00adoperate", "well-known well-known cooperate"),
    ("cafe\u0301", "café"),
    ("It is \u22125 now", "It is -5 now"),             # the rules read -5 as "minus five"
    ("80€ now, 5.20 € or 80£.", "80 euros now, 5.20 euros or 80 pounds."),
    ("25°C, 90° and 25 °C", "25 degrees C, 90 degrees and 25 degrees C"),
    ("80€-90€ 20°-25°C", "80 euros-90 euros 20 degrees-25 degrees C"),      # not " -90"
    ("1€50 and the £sign or €", "1 euros 50 and the sign or"),
])
def test_normalize(text, words):
    assert normalize(text).split() == words.split()


@pytest.mark.parametrize("text", [
    "€80, £5.20 and $5.20", "£.50 or €.99", "Buy 5 €20 notes", "50% of 3 + 4 = 7", "AT&T, R&D, and/or", "3/14/2026",
    "me@example.com", "Wait… what?! snake_case; it's #5: ~3 * 2 < 10 > 1 \\ | x",
])
def test_normalize_keeps_what_the_voices_understand(text):
    assert normalize(text) == text


def test_custom_entries_come_last(tmp_path, lexicon):
    custom = tmp_path / "custom.txt"
    custom.write_text("\ufeff# mine\n\nSherox||ʃ ə\n", encoding="utf-8")
    with merged_lexicon(str(lexicon), str(custom)) as path:
        text = Path(path).read_text(encoding="utf-8")
    assert text.endswith(f"{_WORDS}\nSherox || ʃ ə\n")
    assert not Path(path).exists()
    assert EnglishLexicon(lexicon, custom, split_apostrophes=True).missing("Sherox hello") == []


@pytest.mark.parametrize("bom", ["", "\ufeff"])
def test_common_words_that_the_dictionary_lacks(lexicon, bom):
    """"or" and "her" are not in the file that sherpa-onnx's authors publish."""
    lexicon.write_text(bom + "or || ɔ", encoding="utf-8")
    with merged_lexicon(str(lexicon), "") as path:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    assert "her || h ɜː" in lines
    assert lines.index("or || ɔː ɹ") < lines.index("or || ɔ")      # the last one counts
    assert EnglishLexicon(lexicon, split_apostrophes=False).missing("Or per her, seem") == []


def test_custom_entries_with_decomposed_letters(tmp_path, lexicon):
    """As macOS writes them. sherpa-onnx composes the text and its dictionary."""
    custom = tmp_path / "custom.txt"
    custom.write_text("Cafe\u0301 || ə\n", encoding="utf-8")
    words = EnglishLexicon(lexicon, custom, split_apostrophes=False)
    assert words.missing("café cafe\u0301 hello") == []


def test_full_width_punctuation_still_makes_pauses():
    assert normalize("Hello，world。Yes！").split() == ["Hello,", "world.", "Yes!"]


@pytest.mark.parametrize("word", ["×", "5¢"])
def test_custom_entry_that_no_text_can_reach(tmp_path, word):
    tokens, custom = tmp_path / "tokens.txt", tmp_path / "custom.txt"
    tokens.write_text("ə 1\n", encoding="utf-8")
    custom.write_text(f"{word} || ə\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=f"line 1: '{word}' has a sign"):
        check_custom_lexicon(custom, tokens)


def test_unreadable_dictionary(tmp_path):
    (tmp_path / "bad.txt").write_bytes(b"caf\xe9 || k")
    with pytest.raises(ConfigError, match="bad.txt"):
        EnglishLexicon(tmp_path / "bad.txt", split_apostrophes=True)


def test_check_custom_lexicon(tmp_path):
    tokens, custom = tmp_path / "tokens.txt", tmp_path / "custom.txt"
    tokens.write_text("ʃ 1\nə 2\n", encoding="utf-8")
    custom.write_text("Sherox || ʃ ə\nsherox too || ʃə\n", encoding="utf-8")
    check_custom_lexicon(custom, tokens)
    custom.write_text("Sherox || ʃ X Y\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="line 1: the voice has no phone 'X', 'Y'"):
        check_custom_lexicon(custom, tokens)
