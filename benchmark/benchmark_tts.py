"""Compare the English voices of ``sherox.tts``: what do they leave out, and at what cost?

    python benchmark/benchmark_tts.py
    python benchmark/benchmark_tts.py --voices eng eng-supertonic --save-dir wavs

Every voice reads the same prompts: plain sentences, names, possessives, acronyms,
numbers, dates and currency. A recogniser that is the same for all voices writes down
what it hears. The table gives, for each voice:

- WER: the word error rate against the closest accepted wording of the prompt.
- Terms: how many of the difficult terms the recogniser heard.
- RTF: synthesis time / duration of the speech, without loading the voice.
- Memory: the peak of a process that loads only this voice, Python included.

A recogniser makes errors, too, above all with names: compare the voices with each
other, and listen to the files of ``--save-dir`` before you conclude that one sounds
better. The models are downloaded on first use.
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from metrics import AggregateMetrics, UtteranceResult, normalize_text

_PROJECT_DIR = Path(__file__).resolve().parent.parent
_ASR_MODEL = "models/parakeet-tdt-0.6b-v2-int8"
_TERM = re.compile(r"\{(.*?)\}")

# Category -> (text, accepted wordings). {a|b} is a difficult term that may be written
# in these ways; without wordings, the text itself is one.
PROMPTS: dict[str, list[tuple[str, str]]] = {
    "plain": [
        ("The weather is nice today, so we will walk to the park.", ""),
        ("Please close the window before you leave the room.", ""),
        ("She bought fresh bread and a bottle of milk.", ""),
        ("Can you tell me where the nearest station is?", ""),
        ("The children were playing in the garden after lunch.", ""),
    ],
    "names": [
        ("Yesterday Zendaya met Timothée Chalamet in Zürich.",
         "Yesterday {Zendaya} met {Timothée|Timothee|Timothy} {Chalamet} in {Zürich|Zurich}."),
        ("Bagus and Siti work at Tokopedia in Yogyakarta.",
         "{Bagus} and {Siti|Sidi|City} work at {Tokopedia} in {Yogyakarta}."),
        ("Professor Nguyen moved from Reykjavik to Ljubljana.",
         "Professor {Nguyen|Win} moved from {Reykjavik} to {Ljubljana}."),
        ("Have you seen the new store of Decathlon near Shibuya?",
         "Have you seen the new store of {Decathlon} near {Shibuya}?"),
        ("Satya Nadella talked about GitHub and Kubernetes.",
         "{Satya} {Nadella} talked about {GitHub|Git Hub} and {Kubernetes}."),
    ],
    "possessives": [
        ("John's brother borrowed Mary's bicycle.",
         "{John's} brother borrowed {Mary's} bicycle."),
        ("The dog's bowl is next to the cat's basket.",
         "The {dog's|dogs} bowl is next to the {cat's|cats} basket."),
        ("Tokyo's trains are faster than London's.",
         "{Tokyo's} trains are faster than {London's|Londons}."),
        ("We stayed at my parents' house in Kenya's capital.",
         "We stayed at my {parents'|parents|parent's} house in {Kenya's} capital."),
        ("The company's lawyer read the students' letters.",
         "The {company's|companies} lawyer read the {students'|students|student's} letters."),
    ],
    "acronyms": [
        ("NASA and the FBI opened an office in the USA.",
         "{NASA} and the {FBI|F B I} opened an office in the {USA|U S A}."),
        ("Save the PDF on the USB drive.",
         "Save the {PDF|P D F} on the {USB|U S B} drive."),
        ("The CEO of NVIDIA showed a new GPU.",
         "The {CEO|C E O} of {NVIDIA} showed a new {GPU|G P U}."),
        ("You can export HTML, JSON or an MP3 file.",
         "You can export {HTML|H T M L}, {JSON|Jason} or an {MP3|MP 3|MP three} file."),
        ("The WHO and UNESCO published an FAQ.",
         "The {WHO|W H O} and {UNESCO} published an {FAQ|F A Q}."),
    ],
    "numbers": [
        ("The tower is 324 metres tall.",
         "The tower is {324|three hundred twenty four|three hundred and twenty four} "
         "{metres|meters} tall."),
        ("About 12,500 people live here, or 3.5% of the total.",
         "About {12,500|12500|twelve thousand five hundred} people live here, or "
         "{3.5%|3.5 percent|three point five percent|three point five per cent} of the total."),
        ("He ran 10km in 42 minutes.",
         "He ran {10km|10 km|10 kilometers|10 kilometres|10 K M|ten kilometers} in "
         "{42|forty two} minutes."),
        ("She finished 3rd of 21 runners.",
         "She finished {3rd|third} of {21|twenty one} runners."),
        ("Room 215 is open from 9am to 5pm.",
         "Room {215|two fifteen|two hundred fifteen|two hundred and fifteen} is open from "
         "{9am|9 am|9 a m|nine a m} to {5pm|5 pm|5 p m|five p m}."),
    ],
    "dates": [
        ("The shop opens on March 3rd, 2026.",
         "The shop opens on {March 3rd|March third|March 3} "
         "{2026|twenty twenty six|two thousand twenty six}."),
        ("She was born in 1987 and moved here in 2005.",
         "She was born in {1987|nineteen eighty seven} and moved here in "
         "{2005|two thousand five|two thousand and five|twenty oh five}."),
        ("The music of the 1990s is popular again.",
         "The music of the {1990s|1990's|nineteen nineties|nineties|90s} is popular again."),
        ("The meeting is on 14 July at 3:30.",
         "The meeting is on {14 July|fourteen July|July 14|14th July|fourteenth of July} at "
         "{3:30|330|three thirty}."),
        ("Send the form before 12/31/2026.",
         "Send the form before {12/31/2026|December 31st 2026|December 31 2026|"
         "December thirty first twenty twenty six}."),
    ],
    "currency": [
        ("The ticket costs $5.20.",
         "The ticket costs {$5.20|5 dollars and 20 cents|5 dollars 20 cents|"
         "five dollars and twenty cents|five dollars twenty cents|five dollars twenty}."),
        ("They paid $1,250 for the sofa.",
         "They paid {$1,250|1250|1250 dollars|1,250 dollars|"
         "twelve hundred fifty dollars|one thousand two hundred fifty dollars|"
         "one thousand two hundred and fifty dollars} for the sofa."),
        ("The room is €80 a night.",
         "The room is {€80|80 euros|80 euro|eighty euros} a night."),
        ("Lunch was £12 for two people.",
         "Lunch was {£12|12 pounds|twelve pounds} for two people."),
        ("The project got $3 million last year.",
         "The project got {$3 million|3 million dollars|three million dollars} last year."),
    ],
}


def wordings(accepted: str) -> tuple[list[str], list[list[str]]]:
    """Return every accepted wording, and the ways to write each difficult term."""
    terms = [term.split("|") for term in _TERM.findall(accepted)]
    frame = _TERM.sub("{}", accepted)
    return [frame.format(*choice) for choice in itertools.product(*terms)], terms


def score(accepted: str, heard: str) -> tuple[UtteranceResult, int, int]:
    """Return the result for the closest wording, the terms heard, and their number."""
    references, terms = wordings(accepted)
    best = min((UtteranceResult("", reference, heard, 0.0, 0.0).compute()
                for reference in references), key=lambda result: result.wer)
    spoken = f" {normalize_text(heard)} "
    found = sum(any(f" {normalize_text(way)} " in spoken for way in term) for term in terms)
    return best, found, len(terms)


def synthesise(voice: str, texts: list[str], threads: int, save_dir: str) -> dict[str, Any]:
    """Read *texts* in a process of its own; its peak memory is that of the voice."""
    import resource                                     # not on Windows

    from sherox import AudioError
    from sherox.config import TtsConfig
    from sherox.tts import build_tts, synthesise_to_file

    cfg = TtsConfig(language=voice, num_threads=threads, no_save=True)
    start = time.perf_counter()
    tts = build_tts(cfg, _PROJECT_DIR)
    load_time = time.perf_counter() - start
    synthesise_to_file(tts, "Hello world.", cfg)        # the first run is slower
    clips = []
    if save_dir:
        cfg.no_save = False
        (Path(save_dir) / voice).mkdir(parents=True, exist_ok=True)
    for number, text in enumerate(texts):
        cfg.output = str(Path(save_dir) / voice / f"{number:02d}.wav")
        start = time.perf_counter()
        try:
            samples, sample_rate = synthesise_to_file(tts, text, cfg)
        except AudioError as exc:
            print(f"{voice}: {exc}", file=sys.stderr)
            samples, sample_rate = [], 0
        clips.append((samples, sample_rate, time.perf_counter() - start))
    # KiB on Linux, bytes on macOS
    unit = 1024 ** 2 if sys.platform == "darwin" else 1024
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit
    return {"load_time_s": load_time, "peak_memory_mb": peak, "clips": clips}


def _recogniser(model_dir: str, threads: int):
    from sherox.asr_engine import build_offline_recognizer
    from sherox.config import Config

    return build_offline_recognizer(Config(
        model_dir=model_dir, model_type="nemo_transducer", offline=True, num_threads=threads,
    ))


def _hear(recogniser, samples, sample_rate: int) -> str:
    from audiokit import resample

    from sherox.streaming import _run_asr

    if not len(samples):
        return ""
    return _run_asr(recogniser, resample(samples, sample_rate, 16000), 16000)


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Error rate and terms, for all prompts and for each category."""
    summary = {}
    for category in ("all", *PROMPTS):
        chosen = [row for row in rows if category in ("all", row["category"])]
        words = sum(row["words"] for row in chosen)
        summary[category] = {
            "wer_pct": 100 * sum(row["errors"] for row in chosen) / words if words else 0.0,
            "terms_heard": sum(row["terms_heard"] for row in chosen),
            "terms": sum(row["terms"] for row in chosen),
        }
    return summary


def print_tables(report: dict[str, dict[str, Any]]) -> None:
    print("\n| Voice | WER | Terms | RTF | Load | Memory |\n|---|---|---|---|---|---|")
    for voice, result in report.items():
        total = result["summary"]["all"]
        print(f"| `{voice}` | {total['wer_pct']:.1f}% | {total['terms_heard']}/{total['terms']} "
              f"| {result['rtf']:.3f} | {result['load_time_s']:.1f} s "
              f"| {result['peak_memory_mb']:.0f} MB |")
    print(f"\n| WER (terms) | {' | '.join(f'`{voice}`' for voice in report)} |")
    print("|---" * (len(report) + 1) + "|")
    for category in PROMPTS:
        cells = []
        for result in report.values():
            part = result["summary"][category]
            terms = f" ({part['terms_heard']}/{part['terms']})" if part["terms"] else ""
            cells.append(f"{part['wer_pct']:.1f}%{terms}")
        print(f"| {category} | {' | '.join(cells)} |")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--voices", nargs="+", metavar="LANG",
                        default=["eng", "eng-kitten", "eng-supertonic"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--asr-model-dir", default=str(_PROJECT_DIR / _ASR_MODEL), metavar="DIR",
                        help="NeMo transducer that writes down the speech")
    parser.add_argument("--save-dir", default="", metavar="DIR",
                        help="keep the WAV files, as DIR/<voice>/<number>.wav")
    parser.add_argument("--output", metavar="FILE", help="save all results as JSON")
    args = parser.parse_args()

    prompts = [(category, text, accepted or text)
               for category, rows in PROMPTS.items() for text, accepted in rows]
    recogniser = _recogniser(args.asr_model_dir, args.threads)
    report = {}
    for voice in args.voices:
        # "spawn": a fork would start with the memory of the recogniser.
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
            result = pool.submit(
                synthesise, voice, [text for _, text, _ in prompts], args.threads, args.save_dir,
            ).result()
        rows, results = [], []
        for (category, text, accepted), clip in zip(prompts, result.pop("clips")):
            samples, sample_rate, seconds = clip
            heard = _hear(recogniser, samples, sample_rate)
            best, found, terms = score(accepted, heard)
            best.audio_duration = len(samples) / sample_rate if sample_rate else 0.0
            best.processing_time = seconds
            results.append(best)
            rows.append({"category": category, "text": text, "heard": heard,
                         "errors": best.edit_distance, "words": len(best.ref_words),
                         "terms_heard": found, "terms": terms})
        result["rtf"] = AggregateMetrics.from_results(results).mean_rtf
        report[voice] = {**result, "summary": summarise(rows), "prompts": rows}
    print_tables(report)
    if args.output:
        Path(args.output).write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
