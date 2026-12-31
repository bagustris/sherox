"""Scores of the diarization benchmark, shared with its leaderboard.

Every score is a pair of raw counts, errors and reference size, so that the rate of
several conversations is always sum(errors) / sum(reference), never a mean of rates.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np

from benchmark_utils import _adlib_normalize, _bootstrap_ci, _content_normalize, _levenshtein
from kana_utils import _text_to_kana

COLLAR_S = 0.25

# Saved with the results. Results with another protocol can't be compared: raise the
# version when a change of the scoring or of the reference text changes any count.
PROTOCOL = {
    "version": 2,
    "collar_s": COLLAR_S,
    "overlap": "scored",
    "aggregation": "pooled",
}

TEXT_METRICS = ("cer", "ker", "cpcer", "cpker")
METRICS = ("der",) + TEXT_METRICS


def rate(errors: float, reference: float) -> float:
    """errors / reference. Without a reference, any error counts as 100%."""
    if reference > 0:
        return float(errors / reference)
    return 1.0 if errors > 0 else 0.0


# ---------------------------------------------------------------------------
# DER
# ---------------------------------------------------------------------------

def _activity(segments: Sequence[Tuple[float, float, object]], edges: np.ndarray) -> np.ndarray:
    """Matrix [speaker x interval]: who speaks between two neighbouring edges."""
    index = {spk: i for i, spk in enumerate(dict.fromkeys(s[2] for s in segments))}
    active = np.zeros((len(index), max(len(edges) - 1, 0)), dtype=bool)
    for start, end, spk in segments:
        active[index[spk], np.searchsorted(edges, start):np.searchsorted(edges, end)] = True
    return active


def der_counts(
    ref_segs: Iterable[Dict],
    hyp_segs: Iterable[Tuple[float, float, object]],
    collar: float = COLLAR_S,
) -> Dict[str, float]:
    """Diarization errors in seconds of speaker time, as NIST md-eval defines them.

    ref_segs: {start_s, end_s, speaker}
    hyp_segs: (start_s, end_s, speaker)
    collar:   time within ±collar seconds of a reference boundary is not scored

    When n speakers talk at once, that time counts n times. False alarms are also
    counted outside the reference speech, so errors / reference can exceed 1.
    """
    from scipy.optimize import linear_sum_assignment  # noqa: PLC0415

    def us(seconds: float) -> int:      # whole microseconds, so that sums are exact
        return round(seconds * 1_000_000)

    ref = [(us(s["start_s"]), us(s["end_s"]), s["speaker"]) for s in ref_segs]
    hyp = [(us(start), us(end), spk) for start, end, spk in hyp_segs]
    ref, hyp = ([s for s in side if s[1] > s[0]] for side in (ref, hyp))
    collar = us(collar)
    unscored = [(t - collar, t + collar, "") for s in ref for t in s[:2]] if collar > 0 else []

    edges = np.unique(np.array([t for s in ref + hyp + unscored for t in s[:2]], dtype=np.int64))
    duration = np.diff(edges)
    if unscored:
        duration = np.where(_activity(unscored, edges)[0], 0, duration)
    ref_active, hyp_active = _activity(ref, edges), _activity(hyp, edges)
    n_ref, n_hyp = ref_active.sum(axis=0), hyp_active.sum(axis=0)

    together = (ref_active * duration) @ hyp_active.T      # [ref speaker x hyp speaker]
    correct = together[linear_sum_assignment(-together)].sum()
    missed = (duration * np.maximum(n_ref - n_hyp, 0)).sum()
    false_alarm = (duration * np.maximum(n_hyp - n_ref, 0)).sum()
    confusion = (duration * np.minimum(n_ref, n_hyp)).sum() - correct
    counts = {
        "errors": missed + false_alarm + confusion,
        "reference": (duration * n_ref).sum(),
        "missed": missed,
        "false_alarm": false_alarm,
        "confusion": confusion,
    }
    return {name: int(value) / 1_000_000 for name, value in counts.items()}


# ---------------------------------------------------------------------------
# CER, KER and their speaker-wise variants
# ---------------------------------------------------------------------------

def _characters(text: str) -> str:
    return _content_normalize(_adlib_normalize(text))


def edit_counts(ref: str, hyp: str, normalize: Callable[[str], str]) -> Dict[str, int]:
    """Edits between two texts after *normalize*, and the length of the reference."""
    ref, hyp = normalize(ref), normalize(hyp)
    return {"errors": _levenshtein(list(ref), list(hyp)), "reference": len(ref)}


def cp_edit_counts(
    ref_texts: Iterable[str], hyp_texts: Iterable[str], normalize: Callable[[str], str]
) -> Dict[str, int]:
    """Like edit_counts, for one text per speaker and the best mapping of the speakers.

    The smaller side is filled up with silent speakers: the text of an extra speaker is
    inserted, that of a missing one deleted, and both take part in the mapping.
    """
    from scipy.optimize import linear_sum_assignment  # noqa: PLC0415

    refs = [list(normalize(text)) for text in ref_texts]
    hyps = [list(normalize(text)) for text in hyp_texts]
    reference = sum(map(len, refs))
    size = max(len(refs), len(hyps))
    refs += [[]] * (size - len(refs))
    hyps += [[]] * (size - len(hyps))
    cost = np.array([[_levenshtein(r, h) for h in hyps] for r in refs]).reshape(size, size)
    return {"errors": int(cost[linear_sum_assignment(cost)].sum()), "reference": reference}


# ---------------------------------------------------------------------------
# Conversations and corpora
# ---------------------------------------------------------------------------

def score_conversation(
    ref_segs: Iterable[Dict],
    hyp_segs: List[Tuple[float, float, object, str]],
    ref_text: str,
    ref_text_by_spk: Dict[str, List[str]],
) -> Dict[str, Dict[str, float]]:
    """Counts of all METRICS. hyp_segs: (start_s, end_s, speaker, text), in order of time."""
    hyp_by_spk: Dict[object, List[str]] = {}
    for *_, spk, text in hyp_segs:
        hyp_by_spk.setdefault(spk, []).append(text)
    ref_texts = [" ".join(texts) for texts in ref_text_by_spk.values()]
    hyp_texts = [" ".join(texts) for texts in hyp_by_spk.values()]
    hyp_text = " ".join(s[3] for s in hyp_segs)
    return {
        "der": der_counts(ref_segs, [s[:3] for s in hyp_segs]),
        "cer": edit_counts(ref_text, hyp_text, _characters),
        "ker": edit_counts(ref_text, hyp_text, _text_to_kana),
        "cpcer": cp_edit_counts(ref_texts, hyp_texts, _characters),
        "cpker": cp_edit_counts(ref_texts, hyp_texts, _text_to_kana),
    }


def rates(counts: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """The rate of each metric. Text rates stop at 100%, as in the other benchmarks."""
    result = {m: rate(counts[m]["errors"], counts[m]["reference"]) for m in METRICS}
    return {m: r if m == "der" else min(r, 1.0) for m, r in result.items()}


def aggregate(conversations: List[Dict]) -> Dict:
    """Pooled scores of conversations that have ``counts`` and their duration and time."""
    n = len(conversations)
    counts = {
        m: {key: sum(c["counts"][m][key] for c in conversations) for key in ("errors", "reference")}
        for m in METRICS
    }
    audio = sum(c["audio_duration_s"] for c in conversations)
    proc = sum(c["processing_time_s"] for c in conversations)

    def interval(metric: str) -> List[float]:
        pairs = [(c["counts"][metric]["errors"], c["counts"][metric]["reference"])
                 for c in conversations]
        return list(_bootstrap_ci(pairs))

    return {
        "n_conversations": n,
        **rates(counts),
        "cer_ci_95": interval("cer"),
        "ker_ci_95": interval("ker"),
        "counts": counts,
        "mean_rtf": proc / audio if audio > 0 else float("inf"),
        "mean_latency_ms": proc / n * 1000.0 if n else float("inf"),
        "total_audio_s": audio,
        "total_proc_s": proc,
    }
