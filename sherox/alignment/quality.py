"""Quality diagnostics: does the transcript match the audio, and how well?

Forced alignment returns a path for any transcript, right or wrong.  This module
compares that path with what the same acoustic model hears when it is *not* told
the transcript (greedy CTC decoding).  Two independent signs must agree before a
word is reported as mismatched:

* at most half of the word's characters were heard, and
* the forced path is much less likely than the unconstrained one there.  The
  log-ratio is summed over frames, so a short word needs clearer evidence.

All results are suspicions.  The model also mishears correct speech, and it
cannot tell a wrong transcript from an unusual pronunciation.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Callable, NamedTuple, Optional

import numpy as np

DIAGNOSTICS_VERSION = 1

VERDICT_OK = "ok"
VERDICT_INCOMPLETE = "incomplete"   # no mismatch, but some characters are not in the model
VERDICT_MISMATCH = "mismatch"

OMISSION = "omission"               # in the transcript, not heard
SUBSTITUTION = "substitution"       # something else was heard
_MISMATCHED = {OMISSION, SUBSTITUTION}
UNSUPPORTED = "unsupported_characters"
# Hints that the boundaries may be off. They do not change the verdict.
OTHER_READING = "other_reading"     # another dictionary reading of the word was heard
NEAR_MISMATCH = "near_mismatch"
LOW_SCORE = "low_score"
LONG_GAP = "long_gap"               # a hole between two characters of the word

# Chosen on the "dev" speakers of benchmark/benchmark_align.py; see ALIGN_MODEL.md.
MAX_MATCH_RATE = 0.5
MAX_WORD_LOG_RATIO = -30.0
MAX_EXTRA_LOG_RATIO = -10.0
MIN_EXTRA_TOKENS = 2
# How many heard characters a replaced word, and each character that the model lacks,
# can account for: "5" is FIVE, "$" is DOLLARS, but "é" is not a whole sentence.
MAX_REPLACEMENT = 10
MAX_PER_LETTER = 3
MAX_PER_SYMBOL = 9
MIN_SCORE = 0.5
MAX_GAP_SECONDS = 0.3

# Edit costs: opening a gap inside a word is dearer than between words, so that
# a missing word is not spread over its neighbours.
_EDIT = 4
_GAP_INSIDE_WORD = 2


class Heard(NamedTuple):
    """A character decoded without the transcript, with its frames."""

    text: str
    start: int
    end: int


@dataclass
class Expected:
    """A transcript word as the model sees it; ``spans`` are the frames of its tokens."""

    word: str
    tokens: list[str]
    unsupported: list[str]
    spans: list[tuple[int, int]]
    score: Optional[float]


@dataclass
class WordDiagnostics:
    """Evidence for one word; see ``ALIGN_MODEL.md``."""

    index: int
    word: str
    expected: str
    heard: Optional[str]
    coverage: Optional[float]
    unsupported: list[str]
    match_rate: Optional[float]
    log_ratio: Optional[float]
    issues: list[str]


@dataclass
class ExtraSpeech:
    """Speech that the transcript lacks, after word ``after_index`` or inside it.

    ``after_index`` is -1 before the first word.
    """

    after_index: int
    heard: str
    start: float
    end: float
    log_ratio: float


@dataclass
class Diagnostics:
    """Quality of one alignment; ``to_dict`` is the JSON ``diagnostics`` object."""

    heard: str
    log_ratio: float = 0.0
    words: list[WordDiagnostics] = field(default_factory=list)
    extra_speech: list[ExtraSpeech] = field(default_factory=list)

    @property
    def match_rate(self) -> Optional[float]:
        """Share of the expected characters that were heard."""
        expected = sum(len(w.expected) for w in self.words)
        if not expected:
            return None
        # Whole characters again: the rates are rounded, and exactly half is a mismatch.
        heard = sum(round(w.match_rate * len(w.expected)) for w in self.words if w.expected)
        return heard / expected

    @property
    def little_heard(self) -> bool:
        """Silence or a wholly wrong text, even if no single word has enough evidence."""
        # One misheard letter is half of "oh", so something heard needs evidence, too.
        return (self.match_rate is not None and self.match_rate <= MAX_MATCH_RATE
                and (not self.heard or self.log_ratio <= MAX_WORD_LOG_RATIO))

    @property
    def verdict(self) -> str:
        issues = {issue for w in self.words for issue in w.issues}
        if self.little_heard or self.extra_speech or issues & _MISMATCHED:
            return VERDICT_MISMATCH
        return VERDICT_INCOMPLETE if UNSUPPORTED in issues else VERDICT_OK

    def summary(self) -> str:
        """One line for people: the kinds of issue and the first words affected."""
        parts = []
        if self.little_heard:
            parts.append(f"only {self.match_rate:.0%} of the transcript was heard")
        for issue, label in (
            (SUBSTITUTION, "heard differently"),
            (OMISSION, "not heard"),
            (UNSUPPORTED, "with characters the model does not know"),
        ):
            words = [w.word for w in self.words if issue in w.issues]
            if words:
                parts.append(f"{len(words)} {label} ({_shorten(words)})")
        if self.extra_speech:
            parts.append(f"{len(self.extra_speech)} stretches of speech missing from the "
                         f"transcript ({_shorten([e.heard for e in self.extra_speech])})")
        return "; ".join(parts) or "no issues"

    def to_dict(self) -> dict:
        expected = sum(len(w.expected) for w in self.words)
        unsupported = Counter(c for w in self.words for c in w.unsupported)
        spoken = expected + unsupported.total()
        issues = Counter(issue for w in self.words for issue in w.issues)
        return {
            "version": DIAGNOSTICS_VERSION,
            "verdict": self.verdict,
            "coverage": round(expected / spoken, 4) if spoken else None,
            "match_rate": None if self.match_rate is None else round(self.match_rate, 4),
            "log_ratio": round(self.log_ratio, 2),
            "unsupported": dict(unsupported),
            "issue_counts": {**issues, "extra_speech": len(self.extra_speech)},
            "heard": self.heard,
            "words": [asdict(w) for w in self.words],
            "extra_speech": [asdict(e) for e in self.extra_speech],
        }


def _shorten(items: list[str], limit: int = 5) -> str:
    return ", ".join(items[:limit]) + (" …" if len(items) > limit else "")


def align_tokens(
    expected: list[set[str]], word_starts: list[bool], heard: list[set[str]]
) -> list[tuple[Optional[int], Optional[int], bool]]:
    """Minimum-edit alignment of two token sequences, given as sets of variants.

    Tokens match if their sets intersect.  Returns ``(i, j, match)`` in order,
    with ``None`` for the side that has no counterpart.
    """
    n, m = len(expected), len(heard)
    by_variant: dict[str, np.ndarray] = {}
    for j, variants in enumerate(heard):
        for v in variants:
            by_variant.setdefault(v, np.zeros(m, dtype=bool))[j] = True
    no_match = np.zeros(m, dtype=bool)
    # An insertion after token i is cheap if a new word starts there (or it is the end).
    boundary = [True, *word_starts[1:], True] if n else [True]

    SKIP, INSERT, SKIP_ON, INSERT_ON, MATCH = 1, 2, 4, 8, 16
    ramp = np.arange(m + 1, dtype=np.int32) * _EDIT
    back = np.zeros((n + 1, m + 1), dtype=np.uint8)

    def add_insertions(row: np.ndarray, i: int) -> np.ndarray:
        """Best of ``row`` and of inserting heard tokens after a cell to the left."""
        base = row - ramp
        reach = np.minimum.accumulate(base)
        inserted = np.full(m + 1, np.iinfo(np.int32).max // 2, dtype=np.int32)
        inserted[1:] = reach[:-1] + ramp[1:] + (0 if boundary[i] else _GAP_INSIDE_WORD)
        back[i][inserted < row] |= INSERT
        back[i, 1:][reach[:-1] < base[:-1]] |= INSERT_ON
        return np.minimum(row, inserted)

    infinity = np.iinfo(np.int32).max // 2
    first = np.full(m + 1, infinity, dtype=np.int32)
    first[0] = 0
    cost = add_insertions(first, 0)
    skipping = np.full(m + 1, infinity, dtype=np.int32)
    for i in range(1, n + 1):
        opened = cost + (0 if word_starts[i - 1] else _GAP_INSIDE_WORD)
        back[i][skipping < opened] |= SKIP_ON
        skipping = np.minimum(skipping, opened) + _EDIT
        match = no_match.copy()
        for v in expected[i - 1]:
            if v in by_variant:
                match |= by_variant[v]
        row = np.full(m + 1, infinity, dtype=np.int32)
        row[1:] = cost[:-1] + np.where(match, 0, _EDIT)
        back[i, 1:][match] |= MATCH
        back[i][skipping < row] |= SKIP
        cost = add_insertions(np.minimum(row, skipping), i)

    pairs: list[tuple[Optional[int], Optional[int], bool]] = []
    i, j, state = n, m, 0
    while i or j:
        flags = back[i, j]
        if state != SKIP and state != INSERT:
            # After an insertion run ends, its left cell must not be an insertion again.
            state = INSERT if flags & INSERT and state != -INSERT else SKIP if flags & SKIP else 0
        if state == INSERT:
            pairs.append((None, j - 1, False))
            state = INSERT if flags & INSERT_ON else -INSERT
            j -= 1
        elif state == SKIP:
            pairs.append((i - 1, None, False))
            state = SKIP if flags & SKIP_ON else 0
            i -= 1
        else:
            pairs.append((i - 1, j - 1, bool(flags & MATCH)))
            state = 0
            i, j = i - 1, j - 1
    return pairs[::-1]


def diagnose(
    words: list[Expected],
    heard: list[Heard],
    log_ratio: np.ndarray,
    to_seconds: Callable[[int], float],
    variants: Optional[Callable[[list[str]], list[list[str]]]] = None,
    readings: Optional[Callable[[str], set[str]]] = None,
) -> Diagnostics:
    """Judge an alignment.

    ``log_ratio`` is, per frame, the log-probability of the forced path minus that
    of the best path (0 where they agree).  ``variants`` gives alternative
    spellings of a token sequence that must not count as differences, ``readings``
    all the readings of a word that are as good as the expected one.
    """
    def sets(tokens: list[str]) -> list[set[str]]:
        return [set(v) for v in zip(*variants(tokens))] if variants else [{t} for t in tokens]

    def same_sound(a: str, b: str) -> bool:
        return len(a) == len(b) and all(x & y for x, y in zip(sets(list(a)), sets(list(b))))

    owner = [i for i, w in enumerate(words) for _ in w.tokens]
    pairs = align_tokens(
        [s for w in words if w.tokens for s in sets(w.tokens)],
        [k == 0 for w in words for k in range(len(w.tokens))],
        sets([h.text for h in heard]) if heard else [],
    )

    matches = [0] * len(words)
    missing = [0] * len(words)
    heard_by: list[list[int]] = [[] for _ in words]
    extras: list[tuple[int, int, bool, list[int]]] = []
    k = 0
    while k < len(pairs):
        i, j, match = pairs[k]
        if i is not None:
            w = owner[i]
            matches[w] += match
            missing[w] += j is None
            if j is not None:
                heard_by[w].append(j)
            k += 1
            continue
        run = []
        while k < len(pairs) and pairs[k][0] is None:
            run.append(pairs[k][1])
            k += 1
        before = next((owner[p[0]] for p in reversed(pairs[:k]) if p[0] is not None), -1)
        after = next((owner[p[0]] for p in pairs[k:] if p[0] is not None), None)
        extras.append((before, len(words) - 1 if after is None else after, before == after, run))

    result = Diagnostics(heard="".join(h.text for h in heard), log_ratio=float(log_ratio.sum()))
    for i, w in enumerate(words):
        n = len(w.tokens)
        spoken = n + len(w.unsupported)
        issues = [UNSUPPORTED] if w.unsupported else []
        rate = ratio = None
        if n:
            rate = matches[i] / n
            ratio = float(log_ratio[w.spans[0][0]:w.spans[-1][1]].sum())
            if rate <= MAX_MATCH_RATE and ratio <= MAX_WORD_LOG_RATIO:
                issues.append(OMISSION if missing[i] > n / 2 else SUBSTITUTION)
            if w.score < MIN_SCORE:
                issues.append(LOW_SCORE)
            if any(to_seconds(b[0]) - to_seconds(a[1]) > MAX_GAP_SECONDS
                   for a, b in zip(w.spans, w.spans[1:])):
                issues.append(LONG_GAP)
        result.words.append(WordDiagnostics(
            index=i,
            word=w.word,
            expected="".join(w.tokens),
            heard=None,
            coverage=round(n / spoken, 4) if spoken else None,
            unsupported=w.unsupported,
            match_rate=None if rate is None else round(rate, 4),
            log_ratio=None if ratio is None else round(ratio, 2),
            issues=issues,
        ))

    _assign_extras(result, heard, extras, heard_by, log_ratio, to_seconds)
    for w, tokens in zip(result.words, heard_by):
        if w.expected or tokens:
            w.heard = "".join(heard[j].text for j in sorted(tokens))
        if readings and w.heard and _MISMATCHED & set(w.issues) and any(
                same_sound(r, w.heard) for r in readings(w.word)):
            w.issues = [OTHER_READING, *(i for i in w.issues if i not in _MISMATCHED)]
            w.match_rate = 1.0
    _mark_neighbours(result, words)
    return result


def _allowance(w: WordDiagnostics) -> int:
    """How many characters heard at ``w`` its issues can explain."""
    # W is だぶりゅー and X is えっくす, longer than any other letter.
    return (SUBSTITUTION in w.issues) * MAX_REPLACEMENT + sum(
        MAX_PER_LETTER if c.isalpha() and c not in "WwXx" else MAX_PER_SYMBOL
        for c in w.unsupported)


def _assign_extras(result, heard, extras, heard_by, log_ratio, to_seconds) -> None:
    """Give each run of unexpected characters to a word that explains it, or report it.

    ``extras`` holds ``(word before, word after, whether that is one word, run)``.  A
    replaced word or one with characters the model lacks explains a run of plausible
    length: "5" is unsupported, and what is heard there is FIVE.
    """
    left = [_allowance(w) for w in result.words]
    for before, after, inside, run in extras:
        word = next((i for i in range(max(before, 0), after + 1) if left[i] >= len(run)), None)
        if word is not None:
            left[word] -= len(run)
            heard_by[word].extend(run)
            continue
        start, end = heard[run[0]].start, heard[run[-1]].end
        ratio = float(log_ratio[start:end].sum())
        if len(run) >= MIN_EXTRA_TOKENS and ratio <= MAX_EXTRA_LOG_RATIO:
            result.extra_speech.append(ExtraSpeech(
                after_index=before,
                heard="".join(heard[j].text for j in run),
                start=to_seconds(start),
                end=to_seconds(end),
                log_ratio=round(ratio, 2),
            ))
        elif inside:
            heard_by[before].extend(run)


def _mark_neighbours(result, words) -> None:
    """Flag the words next to a mismatch: the wrong part pushes their boundaries."""
    aligned = [i for i, w in enumerate(words) if w.tokens]
    bad = {i for i in aligned if _MISMATCHED & set(result.words[i].issues)}
    near = set()
    for left, right in zip(aligned, aligned[1:]):
        near |= {left} if right in bad else set()
        near |= {right} if left in bad else set()
    for extra in result.extra_speech:
        near |= {extra.after_index} & set(aligned)
        near |= set([i for i in aligned if i > extra.after_index][:1])
    for i in near - bad:
        result.words[i].issues.append(NEAR_MISMATCH)
