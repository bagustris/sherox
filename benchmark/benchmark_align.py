"""Evaluate ``sherox.align`` against human annotations in TIMIT.

    # Free 160-utterance sample (16 speakers):
    curl -LO https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/timit.zip
    unzip timit.zip

    python benchmark/benchmark_align.py boundaries --timit timit
    python benchmark/benchmark_align.py mismatch --timit timit

``boundaries`` compares word times with the hand-labelled ones.
``mismatch`` edits one word of each transcript and measures how often
``--quality-check`` notices.  Its speakers are split in two: thresholds may only
be tuned on ``--split dev``.  Any directory with ``<speaker>/<utterance>.wav``
(16 kHz) and ``.wrd`` files works.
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
from sherox.alignment.quality import VERDICT_MISMATCH

_SR = 16000
_TOLERANCES_MS = (20, 50, 100)


@dataclass
class Utterance:
    wav: Path
    words: list[tuple[str, float, float]]

    @property
    def speaker(self) -> str:
        return self.wav.parent.name


def _read_labels(path: Path) -> list[tuple[str, float, float]]:
    rows = (line.split() for line in path.read_text().splitlines() if line.strip())
    return [(label, int(start) / _SR, int(end) / _SR) for start, end, label in rows]


def load_corpus(root: Path) -> list[Utterance]:
    corpus = [
        Utterance(wav, _read_labels(wav.with_suffix(".wrd")))
        for wav in sorted(root.glob("*/*.wav")) if wav.with_suffix(".wrd").is_file()
    ]
    if not corpus:
        raise SystemExit(f"No <speaker>/<utterance>.wav with .wrd files in {root}")
    return corpus


# ── Workers ──────────────────────────────────────────────────────────────────

_backend = None


def _init_worker(name: str, model_dir: Optional[str]) -> None:
    global _backend
    _backend = get_backend(name, model_dir=model_dir, num_threads=1, language="en")


def _boundary_errors(utt: Utterance) -> Optional[list[tuple[float, float]]]:
    """Signed ``(start, end)`` errors in seconds of the aligned words, ``None`` on failure."""
    try:
        got = _backend.align(load_audio(str(utt.wav)), _SR, [w for w, _, _ in utt.words], "en")
    except AlignmentError:
        return None
    return [(a.start - s, a.end - e) for a, (_, s, e) in zip(got, utt.words)
            if a.start is not None]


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

def print_boundaries(errors: list, total: int) -> None:
    ms = np.abs(np.array(errors)) * 1000
    print(f"words: {len(ms)} of {total} compared ({len(ms) / total:.1%})")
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
                  f"{sum(r is None for r in results)} not aligned at all")
            print_boundaries([row for r in results if r for row in r],
                             sum(len(u.words) for u in corpus))
        else:
            # Everyone reads sa1 and sa2: they would be in both splits.
            corpus = [u for u in corpus if not u.wav.stem.startswith("sa")]
            vocabulary = sorted({w for u in corpus for w, _, _ in u.words})
            jobs = [(u, vocabulary) for u in corpus]
            print_detection([row for rows in pool.map(_judge, jobs, chunksize=4) for row in rows],
                            args.split)


if __name__ == "__main__":
    main()
