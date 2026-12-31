"""Tests for benchmark/diarization_scoring.py."""

import random
from itertools import permutations

import pytest

import diarization_scoring as ds

REFERENCE = [(0, 4, "A"), (1, 3, "B")]


def _der(reference, hypothesis, **kwargs):
    ref = [{"start_s": s, "end_s": e, "speaker": k} for s, e, k in reference]
    counts = ds.der_counts(ref, hypothesis, **kwargs)
    return ds.rate(counts["errors"], counts["reference"])


@pytest.mark.parametrize("reference", [REFERENCE, REFERENCE[::-1]])
def test_missed_simultaneous_speaker(reference):
    """NIST md-eval-22 reports 37.50% (review of #35)."""
    assert _der(reference, [(0, 4, "X")]) == pytest.approx(0.375)


@pytest.mark.parametrize("reference", [REFERENCE, REFERENCE[::-1]])
@pytest.mark.parametrize("hypothesis", [[(0, 4, 0), (1, 3, 1)], [(1, 3, 1), (0, 4, 0)]])
def test_perfect_overlap_has_no_errors(reference, hypothesis):
    assert _der(reference, hypothesis) == pytest.approx(0)


@pytest.mark.parametrize("reference, hypothesis, collar, expected", [
    ([(0, 4, "A")], [(0, 4, 0), (1, 3, 1)], 0, 0.5),            # false alarm during speech
    ([(0, 1, "A")], [(0, 1, 0), (1, 4, 0)], 0, 3.0),            # over 100%
    ([(0, 4, "A")], [(0, 3, 0)], 0, 0.25),
    ([(0, 2, "A"), (2, 4, "B")], [(0, 4, 0)], 0, 0.5),          # confusion
    ([(0, 4, "A")], [(0.2, 4.2, 0)], 0.25, 0),                  # inside the collar
    ([(0, 2, "A"), (1, 3, "A")], [(0, 3, 0)], 0, 0),            # one speaker counts once
    ([(0, 4, "A")], [], 0.25, 1),
    ([], [(0, 1, 0)], 0.25, 1),
    ([], [], 0.25, 0),
    ([(0.6, 1.1, "A")], [(5, 6, 0)], 0.25, 1),                  # only a false alarm is left
    ([(0, 0.4, "A")], [], 0.25, 0),                             # nothing left to score
])
def test_der(reference, hypothesis, collar, expected):
    assert _der(reference, hypothesis, collar=collar) == pytest.approx(expected)


def _der_by_ticks(reference, hypothesis, collar):
    """DER in steps of 0.1 s, with every mapping of the speakers."""
    errors_without_matches = total = 0
    matches = {}
    for tick in range(100):
        if any(t - collar <= tick < t + collar for s in reference for t in s[:2]):
            continue
        ref = {k for s, e, k in reference if s <= tick < e}
        hyp = {k for s, e, k in hypothesis if s <= tick < e}
        total += len(ref)
        errors_without_matches += max(len(ref), len(hyp))
        for pair in ((r, h) for r in ref for h in hyp):
            matches[pair] = matches.get(pair, 0) + 1
    refs = sorted({s[2] for s in reference})
    hyps = sorted({s[2] for s in hypothesis}) + [None] * len(refs)
    best = max(sum(matches.get(pair, 0) for pair in zip(refs, p))
               for p in permutations(hyps, len(refs)))
    return ds.rate(errors_without_matches - best, total)


def test_der_of_random_conversations():
    rng = random.Random(0)

    def segments(speakers):
        starts = [(rng.randrange(80), rng.choice(speakers)) for _ in range(rng.randint(1, 6))]
        return [(s, s + rng.randint(1, 20), k) for s, k in starts]

    for _ in range(200):
        reference, hypothesis = segments("ABC"), segments("XYZ")
        collar = rng.choice([0, 1, 3])
        expected = _der_by_ticks(reference, hypothesis, collar)
        seconds = [[(s / 10, e / 10, k) for s, e, k in side] for side in (reference, hypothesis)]
        assert _der(*seconds, collar=collar / 10) == pytest.approx(expected), (reference, hypothesis)


@pytest.mark.parametrize("refs, hyps, errors", [
    (["abcd"], ["abcd", "x"], 1),                               # an extra speaker
    (["abcd", "x"], ["abcd"], 1),                               # a missing one
    (["aaaa", "aaab"], ["aaab"], 4),
    (["abcdefgh", "b"], ["b"], 8),
    (["ab", "cd"], ["cd", "ab"], 0),
    (["ab"], [], 2),
    ([], ["ab"], 2),
    ([], [], 0),
])
def test_unequal_numbers_of_speakers(refs, hyps, errors):
    counts = ds.cp_edit_counts(refs, hyps, str)
    assert counts == {"errors": errors, "reference": sum(map(len, refs))}


def test_missing_speaker_takes_part_in_the_mapping():
    """The cheapest pair (a/b: 1 edit) would leave ten characters to delete: 11 edits."""
    assert ds.cp_edit_counts(["a", "abcdefghij"], ["b"], str)["errors"] == 10


def _conversation(reference, hypothesis, ref_text="", hyp_text=""):
    ref = [{"start_s": s, "end_s": e, "speaker": k} for s, e, k in reference]
    hyp = [(s, e, k, hyp_text) for s, e, k in hypothesis]
    return {"audio_duration_s": 10, "processing_time_s": 1,
            "counts": ds.score_conversation(ref, hyp, ref_text, {"A": [ref_text]})}


def test_conversations_are_pooled():
    agg = ds.aggregate([_conversation([(0, 4, "A")], [(0, 4, 0)], "abcdefgh", "abcdefgh"),
                        _conversation([(0, 1, "A")], [], "ab")])
    assert agg["der"] == pytest.approx(0.125)
    assert agg["cer"] == agg["cpcer"] == pytest.approx(0.2)
    assert agg["mean_rtf"] == pytest.approx(0.1)
