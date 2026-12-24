"""Evaluate ``sherox.align`` against human annotations in TIMIT.

    # Free 160-utterance sample (16 speakers):
    curl -LO https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/timit.zip
    unzip timit.zip

    python benchmark/benchmark_align.py boundaries --timit timit
    python benchmark/benchmark_align.py boundaries --timit timit --backend pocketsphinx
    python benchmark/benchmark_align.py mismatch --timit timit

``boundaries`` compares word (and phone) times with the hand-labelled ones.
``mismatch`` edits one word of each transcript and measures how often
``--quality-check`` notices.  Its speakers are split in two: thresholds may only
be tuned on ``--split dev``.  Any directory with ``<speaker>/<utterance>.wav``
(16 kHz), ``.wrd`` and ``.phn`` files works.
"""
from __future__ import annotations

import argparse
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from sherox import AlignmentError
from sherox.align import load_audio
from sherox.alignment import get_backend
from sherox.alignment.quality import VERDICT_MISMATCH, align_tokens

_SR = 16000
_TOLERANCES_MS = (20, 50, 100)

# TIMIT's 61 labels as CMU dictionary phones. Reduced vowels and flaps have several.
_CMU = {
    "ix": "IH AH", "ax": "AH IH", "ax-h": "AH IH", "axr": "ER", "ux": "UW", "hv": "HH",
    "el": "L", "em": "M", "en": "N", "nx": "N", "eng": "NG", "dx": "T D",
}
_CLOSURES = {"bcl": "b", "dcl": "d", "gcl": "g", "pcl": "p", "tcl": "t", "kcl": "k"}
_NOT_PHONES = {"h#", "pau", "epi", "q"}


@dataclass
class Utterance:
    wav: Path
    words: list[tuple[str, float, float]]
    phones: list[tuple[set[str], float, float]]

    @property
    def speaker(self) -> str:
        return self.wav.parent.name


def _read_labels(path: Path) -> list[tuple[str, float, float]]:
    rows = (line.split() for line in path.read_text().splitlines() if line.strip())
    return [(label, int(start) / _SR, int(end) / _SR) for start, end, label in rows]


def fold_phones(rows: list[tuple[str, float, float]]) -> list[tuple[set[str], float, float]]:
    """TIMIT phones as sets of CMU phones, with each closure joined to its release."""
    out = []
    k = 0
    while k < len(rows):
        label, start, end = rows[k]
        k += 1
        if label in _NOT_PHONES:
            continue
        if label in _CLOSURES:
            label = _CLOSURES[label]
            released = {label, {"t": "ch", "d": "jh"}.get(label)}
            if k < len(rows) and rows[k][0] in released:
                label, _, end = rows[k]
                k += 1
        out.append((set(_CMU.get(label, label.upper()).split()), start, end))
    return out


def load_corpus(root: Path) -> list[Utterance]:
    corpus = [
        Utterance(wav, _read_labels(wav.with_suffix(".wrd")),
                  fold_phones(_read_labels(wav.with_suffix(".phn"))))
        for wav in sorted(root.glob("*/*.wav"))
        if wav.with_suffix(".wrd").is_file() and wav.with_suffix(".phn").is_file()
    ]
    if not corpus:
        raise SystemExit(f"No <speaker>/<utterance>.wav with .wrd and .phn files in {root}")
    return corpus


# ── Workers ──────────────────────────────────────────────────────────────────

_backend = None


def _init_worker(name: str, model_dir: Optional[str]) -> None:
    global _backend
    _backend = get_backend(name, model_dir=model_dir, num_threads=1, language="en")


def _boundary_errors(utt: Utterance) -> dict:
    """Signed errors in seconds, one ``(start, end)`` row per aligned word and phone."""
    with_phones = "phone" in _backend.unit_types
    out = {"num_words": len(utt.words), "num_phones": len(utt.phones), "words": [], "phones": []}
    try:
        got = _backend.align_detailed(
            load_audio(str(utt.wav)), _SR, [w for w, _, _ in utt.words], "en",
            units="phone" if with_phones else None)
    except AlignmentError:
        return {**out, "failed": True}
    out["words"] = [(a.start - s, a.end - e) for a, (_, s, e) in zip(got.words, utt.words)
                    if a.start is not None]
    if with_phones:
        phones = [u for w in got.units.words for u in w.units]
        pairs = align_tokens([p[0] for p in utt.phones], [False] * len(utt.phones),
                             [{p.unit} for p in phones])
        out["phones"] = [(phones[j].start - utt.phones[i][1], phones[j].end - utt.phones[i][2])
                         for i, j, match in pairs if match]
    return out


def make_mismatches(utt: Utterance, vocabulary: list[str]) -> dict[str, list[str]]:
    """The right transcript and one with a word removed, added and replaced."""
    rng = random.Random(f"{utt.speaker}/{utt.wav.stem}")
    words = [w for w, _, _ in utt.words]
    k = rng.randrange(len(words))
    other = rng.choice([w for w in vocabulary if w not in words])
    return {
        "match": words,
        "removed": words[:k] + words[k + 1:],
        "added": words[:k] + [other] + words[k:],
        "replaced": words[:k] + [other] + words[k + 1:],
    }


def _judge(job: tuple[Utterance, list[str]]) -> list[dict]:
    utt, vocabulary = job
    audio = load_audio(str(utt.wav))
    log_probs = _backend._log_probs(audio)
    _backend._log_probs = lambda _audio: log_probs          # the same for every transcript
    rows = []
    for kind, words in make_mismatches(utt, vocabulary).items():
        row = {"kind": kind, "speaker": utt.speaker, "flagged": True, "score": 0.0}
        try:
            got = _backend.align_detailed(audio, _SR, words, "en", diagnostics=True)
            row["flagged"] = got.diagnostics.verdict == VERDICT_MISMATCH
            row["score"] = float(np.mean([w.score for w in got.words if w.score is not None]))
        except AlignmentError:          # a transcript that cannot fit was noticed, too
            pass
        rows.append(row)
    del _backend._log_probs
    return rows


# ── Reports ──────────────────────────────────────────────────────────────────

def print_boundaries(title: str, errors: list, total: int) -> None:
    ms = np.abs(np.array(errors)) * 1000
    print(f"{title}: {len(ms)} of {total} compared ({len(ms) / total:.1%})")
    for side, column in (("start", 0), ("end", 1)):
        e = ms[:, column]
        within = ", ".join(f"{(e <= t).mean():.1%} within {t} ms" for t in _TOLERANCES_MS)
        print(f"  {side:5}  mean {e.mean():.0f} ms, median {np.median(e):.0f} ms, {within}")


def detection_metrics(truth: np.ndarray, flagged: np.ndarray) -> dict[str, float]:
    tp = int((truth & flagged).sum())
    precision = tp / flagged.sum() if flagged.any() else 0.0
    recall = tp / truth.sum()
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if tp else 0.0,
        "false-positive rate": float(flagged[~truth].mean()),
    }


def best_threshold(truth: np.ndarray, scores: np.ndarray) -> float:
    """The score below which calling a mismatch gives the best F1."""
    return max(np.unique(scores),
               key=lambda t: detection_metrics(truth, scores <= t)["f1"])


def print_detection(rows: list[dict], split: str) -> None:
    speakers = sorted({r["speaker"] for r in rows})
    dev = set(speakers[::2])
    parts = {"dev": [r for r in rows if r["speaker"] in dev],
             "test": [r for r in rows if r["speaker"] not in dev]}

    def columns(part):
        return (np.array([r["kind"] != "match" for r in part]),
                np.array([r["flagged"] for r in part]), np.array([r["score"] for r in part]))

    threshold = best_threshold(columns(parts["dev"])[0], columns(parts["dev"])[2])
    truth, flagged, scores = columns(parts[split])
    print(f"{split}: {int((~truth).sum())} matching and {int(truth.sum())} edited transcripts")
    for name, decision in (("--quality-check", flagged),
                           (f"mean score <= {threshold:.3f} (chosen on dev)", scores <= threshold)):
        metrics = detection_metrics(truth, decision)
        print(f"  {name}: " + ", ".join(f"{k} {v:.1%}" for k, v in metrics.items()))
        for kind in ("removed", "added", "replaced"):
            mask = np.array([r["kind"] == kind for r in parts[split]])
            print(f"    {kind}: {decision[mask].mean():.1%} found")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=["boundaries", "mismatch"])
    parser.add_argument("--timit", type=Path, required=True, metavar="DIR")
    parser.add_argument("--backend", default="ctc")
    parser.add_argument("--model-dir", default=None, metavar="DIR")
    parser.add_argument("--split", default="test", choices=["dev", "test"],
                        help="speakers to report mismatch detection on (default: test)")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    corpus = load_corpus(args.timit)
    if args.model_dir is None:
        get_backend(args.backend, language="en")        # download once, not in every worker
    with ProcessPoolExecutor(
        args.jobs, initializer=_init_worker, initargs=(args.backend, args.model_dir)
    ) as pool:
        if args.task == "boundaries":
            results = list(pool.map(_boundary_errors, corpus, chunksize=4))
            print(f"{len(corpus)} utterances, {len({u.speaker for u in corpus})} speakers, "
                  f"{sum('failed' in r for r in results)} not aligned at all")
            for tier in ("words", "phones"):
                errors = [row for r in results for row in r[tier]]
                if errors:
                    print_boundaries(tier, errors, sum(r[f"num_{tier}"] for r in results))
        else:
            # Everyone reads sa1 and sa2: they would be in both splits.
            corpus = [u for u in corpus if not u.wav.stem.startswith("sa")]
            vocabulary = sorted({w for u in corpus for w, _, _ in u.words})
            jobs = [(u, vocabulary) for u in corpus]
            print_detection([row for rows in pool.map(_judge, jobs, chunksize=4) for row in rows],
                            args.split)


if __name__ == "__main__":
    main()
