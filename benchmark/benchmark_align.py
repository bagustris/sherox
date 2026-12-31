"""Evaluate ``sherox.align`` against the word boundaries of TIMIT, WildPhonemes or VoxCommunis.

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

Japanese and 13 other languages: ``--wildphonemes`` reads WildPhonemes, whose word
edges people have checked and corrected.  Its phones inside a word come from an
aligner and are not used:

    python benchmark/benchmark_align.py boundaries --wildphonemes WildPhonemes_v1.0.0 --language ja
    python benchmark/benchmark_align.py morae --wildphonemes WildPhonemes_v1.0.0 --language ja
    python benchmark/benchmark_align.py mismatch --wildphonemes WildPhonemes_v1.0.0 --language ja

``morae`` aligns the sentence as sherox splits it, and compares the morae that begin
or end at one of those word edges.

Other languages: ``--common-voice`` reads Common Voice recordings with the word
boundaries of VoxCommunis, which were set by the Montreal Forced Aligner and not
by hand.  See ``benchmark/README.md`` for the download:

    python benchmark/benchmark_align.py boundaries --common-voice cv-id --language id
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from sherox import AlignmentError
from sherox.align import load_audio
from sherox.alignment import get_backend, japanese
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
_PARTICLES = {"は": "わ", "へ": "え"}


@dataclass
class Utterance:
    wav: Path
    words: list[tuple[str, float, float]]
    phones: list[tuple[set[str], float, float]]
    speaker: str
    split: str          # "dev" or "test"; decisions may only be based on "dev"
    sentence: Optional[list[str]] = None        # its words, if `words` are divided otherwise

    @property
    def transcript(self) -> list[str]:
        return self.sentence or [word for word, _, _ in self.words]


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
    wavs = [
        wav for wav in sorted(root.glob("*/*.wav"))
        if wav.with_suffix(".wrd").is_file() and wav.with_suffix(".phn").is_file()
    ]
    if not wavs:
        raise SystemExit(f"No <speaker>/<utterance>.wav with .wrd and .phn files in {root}")
    dev = sorted({wav.parent.name for wav in wavs})[::2]
    return [
        Utterance(wav, _read_labels(wav.with_suffix(".wrd")),
                  fold_phones(_read_labels(wav.with_suffix(".phn"))), wav.parent.name,
                  "dev" if wav.parent.name in dev else "test")
        for wav in wavs
    ]


def read_textgrid_words(path: Path) -> list[tuple[str, float, float]]:
    """The non-empty intervals of the ``words`` tier of a (long format) TextGrid."""
    tier = path.read_text(encoding="utf-8").split('name = "words"')[1].split('name = "')[0]
    rows = re.findall(r'xmin = (\S+)\s+xmax = (\S+)\s+text = "(.*)"', tier)
    return [(word, float(start), float(end)) for start, end, word in rows if word]


def common_voice_split(speaker: str) -> str:
    """The half of a speaker, which must not depend on what else is in the corpus.

    Otherwise another ``--min-clip`` would turn dev speakers into test speakers.
    """
    return "test" if zlib.crc32(speaker.encode()) % 2 else "dev"


def load_common_voice(root: Path, min_clip: int = 0, per_speaker: int = 5) -> list[Utterance]:
    """Clips listed in ``root/test.tsv``, from ``clips/`` and ``textgrids/``.

    Skips clips numbered below ``min_clip``, those with a word that the Montreal
    Forced Aligner could not read, and all but the first few of each speaker.
    """
    corpus = []
    clips = Counter()
    with open(root / "test.tsv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            clip = root / "clips" / row["path"]
            grid = root / "textgrids" / f"{clip.stem}.TextGrid"
            if (int(clip.stem.split("_")[-1]) < min_clip or not grid.is_file()
                    or clips[row["client_id"]] == per_speaker):
                continue
            words = read_textgrid_words(grid)
            if words and not any(word.startswith("<") for word, _, _ in words):
                clips[row["client_id"]] += 1
                corpus.append(Utterance(clip, words, [], row["client_id"],
                                        common_voice_split(row["client_id"])))
    if not corpus:
        raise SystemExit(f"No clips with a TextGrid found in {root}")
    return corpus


def load_wildphonemes(root: Path, language: str, min_clip: int = 0) -> list[Utterance]:
    """The clips of one language in WildPhonemes.

    Its Japanese words are phonetic and short (キョーシツ, ニ), so the sentence is kept, too.
    """
    corpus = []
    with open(root / "metadata.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if (row["lang"] != language or row["included"] != "1"
                    or int(row["clip_id"].split("_")[-1]) < min_clip):
                continue
            text = (root / row["transcript_path"]).read_text(encoding="utf-8")
            corpus.append(Utterance(
                root / row["audio_path"], read_textgrid_words(root / row["textgrid_path"]), [],
                row["speaker"], common_voice_split(row["speaker"]),
                japanese.segment(text) if japanese.is_japanese(language) else text.split()))
    if not corpus:
        raise SystemExit(f"No clips for the language '{language}' in {root}")
    return corpus


def _sounds(kana: list[str]) -> list[set[str]]:
    """The ways to write each kana: おう/おお/おー, づ/ず, and は/わ and へ/え for the particles."""
    return [{*ways, *(_PARTICLES.get(way, way) for way in ways)}
            for ways in zip(*japanese.sound_variants(kana))]


def match_morae(words: list[tuple[str, float, float]], tier: list) -> list[tuple]:
    """Compare morae with the word edges that they begin or end at.

    ``tier`` has the units of each word of sherox, whose words are longer than those of
    the reference.  Returns ``(side, error in seconds, inside)`` rows: ``side`` is
    ``"start"`` or ``"end"``, and ``inside`` tells that the edge is inside a sherox word.
    """
    reference, edges = [], {}       # edges: side and position in the reference -> time
    for word, start, end in words:
        kana = [c for c in word if japanese.is_kana(c)]
        if kana:
            edges["start", len(reference)] = start
            reference += _sounds(kana)
            edges["end", len(reference) - 1] = end

    ours, positions = [], []        # positions: mora, and whether it starts or ends there
    for units in tier:
        ours += _sounds([c for u in units for c in u.unit])
        for k, u in enumerate(units):
            last = len(u.unit) - 1
            positions += [(u, {"start": n == 0, "end": n == last},
                           {"start": k > 0, "end": k < len(units) - 1}) for n in range(last + 1)]

    out = []
    for i, j, match in align_tokens(reference, [False] * len(reference), ours):
        if not match or positions[j][0].start is None:
            continue
        mora, at_edge, inside = positions[j]
        for side, time in (("start", mora.start), ("end", mora.end)):
            if at_edge[side] and (side, i) in edges:
                out.append((side, time - edges[side, i], inside[side]))
    return out


# ── Workers ──────────────────────────────────────────────────────────────────

_backend = None
_language = "en"


def _init_worker(name: str, model_dir: Optional[str], language: str) -> None:
    global _backend, _language
    _language = language
    _backend = get_backend(name, model_dir=model_dir, num_threads=1, language=language)


def _boundary_errors(utt: Utterance) -> dict:
    """Signed errors in seconds, one ``(start, end)`` row per aligned word and phone."""
    with_phones = "phone" in _backend.unit_types
    out = {"num_words": len(utt.words), "num_phones": len(utt.phones), "words": [], "phones": [],
           "tokens_inside": []}
    try:
        got = _backend.align_detailed(
            load_audio(str(utt.wav)), _SR, [w for w, _, _ in utt.words], _language,
            units="phone" if with_phones else "token")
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
    else:
        # A letter is not a phone and has no edges to compare, but it belongs in its word.
        out["tokens_inside"] = [
            start <= (u.start + u.end) / 2 <= end
            for (_, start, end), w in zip(utt.words, got.units.words)
            for u in w.units if u.start is not None]
    return out


def _mora_errors(utt: Utterance) -> list[tuple]:
    got = _backend.align_detailed(
        load_audio(str(utt.wav)), _SR, utt.transcript, _language, units="mora")
    return match_morae(utt.words, [w.units for w in got.units.words])


def make_mismatches(utt: Utterance, vocabulary: list[str]) -> dict[str, list[str]]:
    """The right transcript and one with a word removed, added and replaced.

    Nothing is removed from a single word: an empty transcript cannot be aligned.
    """
    rng = random.Random(f"{utt.speaker}/{utt.wav.stem}")
    words = utt.transcript
    k = rng.randrange(len(words))
    other = rng.choice([w for w in vocabulary if w not in words])
    transcripts = {
        "match": words,
        "removed": words[:k] + words[k + 1:],
        "added": words[:k] + [other] + words[k:],
        "replaced": words[:k] + [other] + words[k + 1:],
    }
    return {kind: words for kind, words in transcripts.items() if words}


def _judge(job: tuple[Utterance, list[str]]) -> list[dict]:
    utt, vocabulary = job
    audio = load_audio(str(utt.wav))
    log_probs = _backend._log_probs(audio)
    _backend._log_probs = lambda _audio: log_probs          # the same for every transcript
    rows = []
    for kind, words in make_mismatches(utt, vocabulary).items():
        row = {"kind": kind, "split": utt.split, "flagged": True, "score": 0.0}
        try:
            got = _backend.align_detailed(audio, _SR, words, _language, diagnostics=True)
            row["flagged"] = got.diagnostics.verdict == VERDICT_MISMATCH
            row["score"] = float(np.mean([w.score for w in got.words if w.score is not None]))
        except AlignmentError:          # a transcript that cannot fit was noticed, too
            pass
        rows.append(row)
    del _backend._log_probs
    return rows


# ── Reports ──────────────────────────────────────────────────────────────────

def describe(errors: list[float]) -> str:
    ms = np.array(errors) * 1000
    e = np.abs(ms)
    within = ", ".join(f"{(e <= t).mean():.1%} within {t} ms" for t in _TOLERANCES_MS)
    return (f"mean {e.mean():.0f} ms, median {np.median(e):.0f} ms, {within}; "
            f"median with sign {np.median(ms):+.0f} ms")


def print_boundaries(title: str, errors: list, total: int) -> None:
    print(f"{title}: {len(errors)} of {total} compared ({len(errors) / total:.1%})")
    for side, column in (("start", 0), ("end", 1)):
        print(f"  {side:5}  {describe([row[column] for row in errors])}")


def print_morae(rows: list[tuple], total: int) -> None:
    for title, part in (("at all word edges", rows),
                        ("at those inside a word of sherox", [r for r in rows if r[2]])):
        print(f"morae {title}:")
        for side in ("start", "end"):
            errors = [error for which, error, _ in part if which == side]
            if errors:
                print(f"  {side:5}  {len(errors)} of {total} words, {describe(errors)}")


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
    parts = {name: [r for r in rows if r["split"] == name] for name in ("dev", "test")}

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
    parser.add_argument("task", choices=["boundaries", "morae", "mismatch"])
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--timit", type=Path, metavar="DIR")
    data.add_argument("--common-voice", type=Path, metavar="DIR",
                      help="directory with test.tsv, clips/ and textgrids/")
    data.add_argument("--wildphonemes", type=Path, metavar="DIR",
                      help="directory with metadata.csv, raw/ and labels/")
    parser.add_argument("--min-clip", type=int, default=0, metavar="N",
                        help="Common Voice and WildPhonemes: skip clips with a lower number, "
                             "e.g. those from before the model was trained")
    parser.add_argument("--language", default="en")
    parser.add_argument("--backend", default="ctc")
    parser.add_argument("--model-dir", default=None, metavar="DIR")
    parser.add_argument("--split", default=None, choices=["dev", "test"],
                        help="speakers to report on (default: test for mismatch, "
                             "otherwise everyone)")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    if args.task == "morae" and not (args.wildphonemes and japanese.is_japanese(args.language)):
        parser.error("morae needs --wildphonemes and --language ja")

    if args.timit:
        corpus = load_corpus(args.timit)
    elif args.wildphonemes:
        corpus = load_wildphonemes(args.wildphonemes, args.language, args.min_clip)
    else:
        corpus = load_common_voice(args.common_voice, args.min_clip)
    if args.split and args.task != "mismatch":
        corpus = [u for u in corpus if u.split == args.split]
    if args.model_dir is None:
        get_backend(args.backend, language=args.language)   # download once, not in every worker
    with ProcessPoolExecutor(
        args.jobs, initializer=_init_worker, initargs=(args.backend, args.model_dir, args.language)
    ) as pool:
        if args.task == "boundaries":
            results = list(pool.map(_boundary_errors, corpus, chunksize=4))
            print(f"{len(corpus)} utterances, {len({u.speaker for u in corpus})} speakers, "
                  f"{sum('failed' in r for r in results)} not aligned at all")
            for tier in ("words", "phones"):
                errors = [row for r in results for row in r[tier]]
                if errors:
                    print_boundaries(tier, errors, sum(r[f"num_{tier}"] for r in results))
            tokens = [inside for r in results for inside in r["tokens_inside"]]
            if tokens:
                print(f"tokens: {np.mean(tokens):.1%} of {len(tokens)} lie inside their word")
        elif args.task == "morae":
            rows = [row for part in pool.map(_mora_errors, corpus, chunksize=4) for row in part]
            print_morae(rows, sum(len(u.words) for u in corpus))
        else:
            # Everyone reads sa1 and sa2: they would be in both splits.
            corpus = [u for u in corpus if not u.wav.stem.startswith("sa")]
            vocabulary = sorted({w for u in corpus for w in u.transcript})
            jobs = [(u, vocabulary) for u in corpus]
            print_detection([row for rows in pool.map(_judge, jobs, chunksize=4) for row in rows],
                            args.split or "test")


if __name__ == "__main__":
    main()
