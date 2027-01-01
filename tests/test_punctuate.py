"""Tests for streaming._punctuate; the model outputs are those of the real model."""
from types import SimpleNamespace

import pytest

from sherox.streaming import _punctuate


def punctuate(text, output):
    return _punctuate(SimpleNamespace(add_punctuation=lambda _: output), text)


@pytest.mark.parametrize("text, output, expected", [
    ("how are you i am fine what is your name", "how are you？i am fine。what is your name？",
     "how are you? i am fine. what is your name?"),
    ("THE LAMPS LIGHT UP", "THE LAMPS LIGHT UP。", "THE LAMPS LIGHT UP."),
    ("well-known 3.14 value", "well，- known 3 . 14 value。", "well-known 3.14 value."),
    ("привет как дела", "приветкакдела。", "привет как дела."),
    ("안녕하세요 반갑습니다", "안녕하세요反", "안녕하세요 반갑습니다"),      # another text: unchanged
    ("我们都是木头人不会说话", "我们都是木头人，不会说话。", "我们都是木头人，不会说话。"),
    ("这个 API 很好用 我用 Python", "这个API很好用，我用Python。", "这个 API 很好用，我用 Python。"),
    ("你好吗how are you我很好", "你好吗？how are you？我很好。", "你好吗？how are you？我很好。"),
    ("天気がいいので行きます", "天気がいいので，行きます。", "天気がいいので、行きます。"),
    (" hello ", "hello。", " hello. "),
])
def test_marks_are_added_to_the_text(text, output, expected):
    assert punctuate(text, output) == expected


@pytest.mark.parametrize("text", [
    "It is nice today, so we walk.", "He paid $5.20!", "今天天气很好，我们去公园。", "はい。"])
def test_punctuated_text_is_unchanged(text):
    assert punctuate(text, "wrong，text。") == text


def test_decimal_point_is_not_punctuation():
    assert punctuate("it is 3.5 percent", "it is 3 . 5 percent。") == "it is 3.5 percent."
