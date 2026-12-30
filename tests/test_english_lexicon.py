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
])
def test_missing(lexicon, text, piper, kitten):
    assert EnglishLexicon(lexicon, split_apostrophes=True).missing(text) == piper
    assert EnglishLexicon(lexicon, split_apostrophes=False).missing(text) == kitten


def test_knows_any(lexicon):
    words = EnglishLexicon(lexicon, split_apostrophes=False)
    assert words.knows_any("Sherox, hello")
    assert not words.knows_any("Sherox, Sherox.")
    assert not words.knows_any("...")


def test_normalize():
    assert normalize("A man—my uncle: “it’s (fine)” 'now'").split() == [
        "A", "man,", "my", "uncle:", "it's", "fine", "now"]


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
