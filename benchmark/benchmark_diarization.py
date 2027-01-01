#!/usr/bin/env python3
"""
Japanese ASR Diarization Benchmark on Callhome Japan and Sakura datasets.

Evaluates diarization-aware ASR by loading full conversation audio from
HuggingFace (talkbank/callhome Japanese subset, talkbank/sakura) and
reference transcriptions from local .cha zip archives.

Metrics:
  - RTF         real-time factor (processing_time / audio_duration)
  - Latency     mean per-conversation processing time (ms)
  - DER         diarization error rate (missed + false alarm + confusion)
  - CER         character error rate (content-level, chronological concat)
  - cpCER       concatenated minimum-permutation CER (optimal speaker mapping)

Usage examples:
    # Smoke test: 2 conversations, verbose output
    python benchmark/benchmark_diarization.py \\
      --dataset callhome --offline --max-convs 2 --verbose

    # Full run, save results
    python benchmark/benchmark_diarization.py \\
      --dataset both --offline \\
      --output benchmark/results_diarization_parakeet.json

    # Score saved results again after a change of the scoring, without the models
    python benchmark/benchmark_diarization.py \\
      --rescore benchmark/results_diarization_parakeet.json \\
      --output benchmark/results_diarization_parakeet.json

    # Regenerate leaderboard after saving results
    python benchmark/update_asr_diarization_leaderboard_jp.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

_PROJECT_DIR = _BENCH_DIR.parent
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

from benchmark_utils import transcribe_offline  # noqa: E402
from diarization_scoring import PROTOCOL, aggregate, rates, score_conversation  # noqa: E402

DEFAULT_CALLHOME_ZIP = str(_PROJECT_DIR / "data" / "jpn.zip")
DEFAULT_SAKURA_ZIP = str(_PROJECT_DIR / "data" / "Sakura.zip")
DEFAULT_OFFLINE_MODEL_TYPE = "parakeet-ctc-ja"

# Maps --model-type to the default model directory name under models/
# Must stay in sync with the target names in sherox/asr.py
_DEFAULT_MODEL_DIR_BY_TYPE: Dict[str, str] = {
    "parakeet-ctc-ja":            "parakeet-ctc-ja-int8",
    "reazonspeech-ja":            "reazonspeech-ja",
    "reazonspeech-ja-en":         "reazonspeech-ja-en",
    "reazonspeech-ja-en-mls-5k":  "reazonspeech-ja-en-mls-5k",
    "whisper":                    "sherpa-onnx-whisper-large-v3",
    "sense_voice":                "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
    "cohere_transcribe":          "cohere-transcribe-14-lang-int8",
}

_MODEL_TYPE_ALIASES = {
    "parakeet-ctc-ja": "nemo_ctc",
    "reazonspeech-ja": "",
    "reazonspeech-ja-en": "",
    "reazonspeech-ja-en-mls-5k": "",
}

# CHAT annotation cleanup regexes
_RE_CORRECTION = re.compile(r"\[:\s*([^\]]+)\]")   # [: word] → word
_RE_NONVERBAL = re.compile(r"&=\w+")               # &=noise, &=laugh etc.
_RE_RETRACE = re.compile(r"\[/{1,3}\]")            # [/], [//], [///]
_RE_OVERLAP_OPEN = re.compile(r"<")                 # < (keep inner content)
_RE_OVERLAP_CLOSE = re.compile(r">")
_RE_PROSODIC = re.compile(r"[⇘⇗→↑↓⇒⇑]")
_RE_AT_SUFFIX = re.compile(r"@\w+")                # @g, @l, @s suffixes
_RE_TIMESTAMP = re.compile(r"\x15(\d+)_(\d+)\x15")  # CHAT bullet time-code \x15start_end\x15
_RE_UNINTELLIGIBLE = re.compile(r"\bxxx\b")
_RE_EXTRA_SPACE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# CHAT (.cha) file parsing
# ---------------------------------------------------------------------------

def _clean_chat_text(raw: str) -> str:
    """Strip CHAT annotations from utterance text, return plain Japanese text."""
    text = _RE_TIMESTAMP.sub("", raw)
    text = text.replace("\x15", "")  # remove any stray CHAT bullet markers
    text = _RE_CORRECTION.sub(r"\1", text)
    text = _RE_NONVERBAL.sub("", text)
    text = _RE_UNINTELLIGIBLE.sub("", text)
    text = _RE_RETRACE.sub("", text)
    text = re.sub(r"<([^>]*)>", r"\1", text)
    text = _RE_PROSODIC.sub("", text)
    text = _RE_AT_SUFFIX.sub("", text)
    text = text.replace(",", " ").replace(".", " ")
    text = _RE_EXTRA_SPACE.sub(" ", text).strip()
    return text


def parse_cha(content: str) -> List[Dict]:
    """Parse CHAT-format .cha file into a list of utterance dicts.

    Returns list of {speaker, start_ms, end_ms, text}.
    Utterances without a timestamp get start_ms=end_ms=None.
    """
    lines = content.splitlines()
    utterances: List[Dict] = []
    current_speaker: Optional[str] = None
    current_lines: List[str] = []

    def _flush():
        if current_speaker is None or not current_lines:
            return
        raw = " ".join(current_lines)
        m = _RE_TIMESTAMP.search(raw)
        start_ms = int(m.group(1)) if m else None
        end_ms = int(m.group(2)) if m else None
        text = _clean_chat_text(raw)
        if text:
            utterances.append({
                "speaker": current_speaker,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "text": text,
            })

    for line in lines:
        if line.startswith("@") or line.startswith("%"):
            _flush()
            current_speaker = None
            current_lines = []
            continue
        if line.startswith("*"):
            _flush()
            current_speaker = None
            current_lines = []
            colon = line.find(":")
            if colon == -1:
                continue
            current_speaker = line[1:colon].strip()
            current_lines = [line[colon + 1:].strip()]
        elif line.startswith("\t") and current_speaker is not None:
            current_lines.append(line.strip())

    _flush()
    return utterances


def chronological(utterances: List[Dict]) -> List[Dict]:
    """Sort by start time. One without a timestamp stays behind the one before it."""
    start = 0
    keys = []
    for utt in utterances:
        if utt["start_ms"] is not None:
            start = utt["start_ms"]
        keys.append(start)
    return [utterances[i] for i in sorted(range(len(keys)), key=keys.__getitem__)]


def reference_text(cha_utts: List[Dict]) -> Dict:
    """Reference texts of a conversation, as a whole and per speaker, in order of time."""
    utts = chronological(cha_utts)
    by_spk: Dict[str, List[str]] = {}
    for utt in utts:
        by_spk.setdefault(utt["speaker"], []).append(utt["text"])
    return {"ref_text": " ".join(utt["text"] for utt in utts), "ref_text_by_spk": by_spk}


def load_cha_from_zip(zip_path: Path) -> Dict[str, List[Dict]]:
    """Load all .cha files from a zip archive.

    Returns {conversation_id: [utterances]} where id is the stem (e.g. "2238").
    """
    result: Dict[str, List[Dict]] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if not name.endswith(".cha"):
                continue
            stem = Path(name).stem
            content = zf.read(name).decode("utf-8", errors="replace")
            result[stem] = parse_cha(content)
    return result


# ---------------------------------------------------------------------------
# Audio loading from HuggingFace
# ---------------------------------------------------------------------------

def _resample(audio: np.ndarray, src_sr: int, tgt_sr: int) -> np.ndarray:
    if src_sr == tgt_sr:
        return audio
    try:
        import soxr  # noqa: PLC0415
        return soxr.resample(audio, src_sr, tgt_sr, quality="HQ").astype(np.float32)
    except ImportError:
        from math import gcd  # noqa: PLC0415
        from scipy.signal import resample_poly  # noqa: PLC0415
        g = gcd(tgt_sr, src_sr)
        return resample_poly(
            audio, tgt_sr // g, src_sr // g,
            window=("kaiser", 14.0), padtype="line",
        ).astype(np.float32)


def load_hf_samples(
    hf_name: str,
    hf_config: Optional[str],
    cha_ids: List[str],
    cha_map: Dict[str, List[Dict]],
    max_convs: Optional[int],
    target_sr: int = 16000,
) -> List[Dict]:
    """Stream audio from HuggingFace and pair with local .cha transcriptions.

    The HF records have no explicit conversation ID.  They are matched to .cha
    files by position: record[i] ↔ cha_ids[i] (both sorted alphabetically).

    The HF dataset's timestamps_start/end/speakers fields are used as the
    ground-truth diarization reference for DER.  The .cha text is used for CER.

    Returns list of {id, dataset, audio, audio_duration,
                      ref_diar_segs, ref_text_by_spk, ref_text}.
    """
    try:
        from datasets import load_dataset  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError("pip install datasets") from exc

    load_kwargs: Dict = {"streaming": True}
    for split_name in ("test", "data", "train"):
        try:
            if hf_config:
                ds = load_dataset(hf_name, hf_config, split=split_name, **load_kwargs)
            else:
                ds = load_dataset(hf_name, split=split_name, **load_kwargs)
            break
        except ValueError:
            continue
    else:
        raise RuntimeError(
            f"Could not find a usable split in {hf_name}. "
            "Try specifying the dataset split manually."
        )

    samples: List[Dict] = []
    for idx, record in enumerate(ds):
        if idx >= len(cha_ids):
            break

        conv_id = cha_ids[idx]

        audio_data = record["audio"]
        audio = np.array(audio_data["array"], dtype=np.float32)
        sr = int(audio_data["sampling_rate"])
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        audio = _resample(audio, sr, target_sr)

        # Ground-truth diarization from HF (complete, second-precision)
        ref_diar_segs = [
            {"start_s": s, "end_s": e, "speaker": spk}
            for s, e, spk in zip(
                record.get("timestamps_start", []),
                record.get("timestamps_end", []),
                record.get("speakers", []),
            )
        ]

        samples.append({
            "id": conv_id,
            "dataset": hf_name,
            "audio": audio,
            "audio_duration": len(audio) / target_sr,
            "ref_diar_segs": ref_diar_segs,
            **reference_text(cha_map.get(conv_id, [])),   # from the .cha file
        })

        if max_convs and len(samples) >= max_convs:
            break

    return samples


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def run_benchmark(
    diarizer,
    recognizer,
    samples: List[Dict],
    sample_rate: int = 16000,
    verbose: bool = False,
) -> Tuple[List[Dict], Dict]:
    """Run diarization+ASR on each conversation and compute DER/CER/cpCER/KER/cpKER."""
    results: List[Dict] = []

    for i, sample in enumerate(samples, 1):
        conv_id = sample["id"]
        audio = sample["audio"]
        duration = sample["audio_duration"]
        ref_diar_segs = sample["ref_diar_segs"]        # from HF: {start_s,end_s,speaker}

        print(f"  [{i:3d}/{len(samples)}] {conv_id}  ({duration:.1f}s)", flush=True)

        error = None
        t_start = time.monotonic()
        try:
            raw_hyp_segs = diarizer.process(audio).sort_by_start_time()
            hyp_segs: List[Tuple[float, float, int, str]] = []
            for seg in raw_hyp_segs:
                seg_audio = audio[int(seg.start * sample_rate): int(seg.end * sample_rate)]
                if len(seg_audio) < 160:
                    continue
                text = transcribe_offline(recognizer, seg_audio, sample_rate)
                hyp_segs.append((seg.start, seg.end, seg.speaker, text))
        except Exception as exc:
            print(f"    ERROR: {exc}", flush=True)
            hyp_segs = []
            error = str(exc)
        proc_time = time.monotonic() - t_start
        rtf = proc_time / duration if duration > 0 else float("inf")

        counts = score_conversation(
            ref_diar_segs, hyp_segs, sample["ref_text"], sample["ref_text_by_spk"]
        )
        scores = rates(counts)

        conv_result = {
            "id": conv_id,
            "dataset": sample["dataset"],
            "audio_duration_s": duration,
            "processing_time_s": proc_time,
            "rtf": rtf,
            "latency_ms": proc_time * 1000.0,
            **scores,
            "counts": counts,
            "error": error,
            "ref_diar_segs": ref_diar_segs,
            "hypothesis_segments": [
                {"start_s": s[0], "end_s": s[1], "speaker": s[2], "text": s[3]}
                for s in hyp_segs
            ],
        }
        results.append(conv_result)

        marker = "✓" if scores["der"] < 0.2 else "✗"
        print(
            f"    {marker}  RTF={rtf:.3f}  DER={scores['der'] * 100:.1f}%"
            f"  CER={scores['cer'] * 100:.1f}%  cpCER={scores['cpcer'] * 100:.1f}%"
            f"  KER={scores['ker'] * 100:.1f}%  cpKER={scores['cpker'] * 100:.1f}%"
            f"  Lat={proc_time * 1000:.0f}ms",
            flush=True,
        )
        if verbose and hyp_segs:
            print(f"    REF (concat): {sample['ref_text'][:120]}")
            print(f"    HYP (concat): {' '.join(s[3] for s in hyp_segs)[:120]}")

    return results, aggregate(results)


def rescore(data: Dict, cha_maps: Dict[str, Dict[str, List[Dict]]]) -> Dict:
    """Score saved results again with the current protocol.

    data:     content of a results file
    cha_maps: {dataset: {conversation_id: [utterances]}}
    """
    results = []
    for conv in data["conversations"]:
        ref = reference_text(cha_maps[conv["dataset"]][conv["id"]])
        hyp_segs = [(s["start_s"], s["end_s"], s["speaker"], s["text"])
                    for s in conv["hypothesis_segments"]]
        counts = score_conversation(
            conv["ref_diar_segs"], hyp_segs, ref["ref_text"], ref["ref_text_by_spk"]
        )
        results.append({**conv, **rates(counts), "counts": counts})
    return {
        **data,
        "scoring": PROTOCOL,
        "cohort": cohort(results, {ds: len(m) for ds, m in cha_maps.items()}),
        "aggregate": aggregate(results),
        "conversations": results,
    }


def cohort(results: List[Dict], available: Dict[str, int]) -> Dict[str, Dict[str, int]]:
    """How many conversations of each dataset were evaluated, out of how many."""
    return {
        ds: {"evaluated": sum(r["dataset"] == ds for r in results), "available": available[ds]}
        for ds in sorted({r["dataset"] for r in results})
    }


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def print_summary(model_name: str, results: List[Dict], agg: Dict) -> None:
    datasets = sorted({r["dataset"] for r in results})
    print("\n" + "=" * 72)
    print("  SUMMARY — Japanese ASR Diarization Benchmark")
    print("=" * 72)
    print(f"  Model             : {model_name}")
    print(f"  Datasets          : {', '.join(datasets)}")
    print(f"  Conversations     : {agg['n_conversations']}")
    print(f"  DER               : {agg['der'] * 100:.2f}%")
    print(f"  CER               : {agg['cer'] * 100:.2f}%"
          f"  (95% CI: {agg['cer_ci_95'][0] * 100:.1f}% – {agg['cer_ci_95'][1] * 100:.1f}%)")
    print(f"  cpCER             : {agg['cpcer'] * 100:.2f}%")
    print(f"  KER               : {agg['ker'] * 100:.2f}%"
          f"  (95% CI: {agg['ker_ci_95'][0] * 100:.1f}% – {agg['ker_ci_95'][1] * 100:.1f}%)")
    print(f"  cpKER             : {agg['cpker'] * 100:.2f}%")
    print(f"  Mean RTF          : {agg['mean_rtf']:.4f}")
    print(f"  Mean Latency (ms) : {agg['mean_latency_ms']:.1f}")
    print("=" * 72)

    # Per-dataset breakdown
    for ds in datasets:
        ds_results = [r for r in results if r["dataset"] == ds]
        if not ds_results:
            continue
        ds_agg = aggregate(ds_results)
        print(f"\n  {ds}  ({len(ds_results)} conversations)")
        print(f"    DER   : {ds_agg['der'] * 100:.2f}%")
        print(f"    CER   : {ds_agg['cer'] * 100:.2f}%")
        print(f"    cpCER : {ds_agg['cpcer'] * 100:.2f}%")
        print(f"    KER   : {ds_agg['ker'] * 100:.2f}%")
        print(f"    cpKER : {ds_agg['cpker'] * 100:.2f}%")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Benchmark Japanese ASR diarization on Callhome Japan and Sakura datasets. "
            "Audio is streamed from HuggingFace; reference transcriptions are parsed from "
            "local .cha zip archives."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--dataset", default="both", choices=["callhome", "sakura", "both"],
        help="Dataset(s) to benchmark",
    )
    p.add_argument(
        "--callhome-zip", default=DEFAULT_CALLHOME_ZIP, metavar="PATH",
        help="Path to jpn.zip with Callhome Japan .cha transcriptions",
    )
    p.add_argument(
        "--sakura-zip", default=DEFAULT_SAKURA_ZIP, metavar="PATH",
        help="Path to Sakura.zip with Sakura .cha transcriptions",
    )
    p.add_argument("--model-dir", default=None, metavar="PATH")
    p.add_argument("--model-type", default=DEFAULT_OFFLINE_MODEL_TYPE, metavar="TYPE")
    p.add_argument("--offline", action="store_true", help="Use offline (non-streaming) recognizer")
    p.add_argument("--diarization-seg-model", default="", metavar="PATH",
                   help="Path to pyannote segmentation model.onnx (auto-downloaded if empty)")
    p.add_argument("--diarization-emb-model", default="", metavar="PATH",
                   help="Path to speaker embedding model.onnx (auto-downloaded if empty)")
    p.add_argument("--num-speakers", type=int, default=-1, metavar="N",
                   help="Known number of speakers per conversation (-1 = auto-detect)")
    p.add_argument("--sample-rate", type=int, default=16000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--language", default="ja", metavar="LANG")
    p.add_argument("--max-convs", type=int, default=None, metavar="N",
                   help="Limit number of conversations (smoke test)")
    p.add_argument("--verbose", "-v", action="store_true",
                   help="Print concatenated REF/HYP per conversation")
    p.add_argument("--output", metavar="FILE",
                   help="Save full results to JSON")
    p.add_argument("--rescore", metavar="FILE",
                   help="Score the saved results in FILE again, without audio and models. "
                        "Needs --output and the zip archives of its datasets")
    return p


def _validate_args(args: argparse.Namespace) -> None:
    if not args.offline:
        print("Warning: --offline is recommended for diarization benchmarks.", file=sys.stderr)
    if args.dataset in ("callhome", "both"):
        zp = Path(args.callhome_zip)
        if not zp.exists():
            print(f"Error: Callhome zip not found: {zp}", file=sys.stderr)
            sys.exit(1)
    if args.dataset in ("sakura", "both"):
        zp = Path(args.sakura_zip)
        if not zp.exists():
            print(f"Error: Sakura zip not found: {zp}", file=sys.stderr)
            sys.exit(1)


def _rescore_file(args: argparse.Namespace) -> None:
    if not args.output:
        sys.exit("Error: --rescore needs --output")
    data = json.loads(Path(args.rescore).read_text(encoding="utf-8"))
    zips = {"callhome-jpn": args.callhome_zip, "sakura": args.sakura_zip}
    cha_maps = {}
    for ds in sorted({c["dataset"] for c in data["conversations"]}):
        if not Path(zips[ds]).exists():
            sys.exit(f"Error: zip archive for {ds} not found: {zips[ds]}")
        cha_maps[ds] = load_cha_from_zip(Path(zips[ds]))
    try:
        data = rescore(data, cha_maps)
    except KeyError as exc:
        sys.exit(f"Error: {args.rescore} or the zip archives lack {exc}")
    print_summary(Path(data["model_dir"]).name, data["conversations"], data["aggregate"])
    _save(args.output, data)


def _save(path: str, data: Dict) -> None:
    text = json.dumps(data, indent=2, ensure_ascii=False)
    Path(path).write_text(text, encoding="utf-8")
    print(f"\nResults saved to: {path}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.rescore:
        _rescore_file(args)
        return
    _validate_args(args)

    from sherox.asr import _validate_diarization_models, _validate_model  # noqa: PLC0415
    from sherox.asr_engine import build_diarization, build_offline_recognizer, build_recognizer  # noqa: PLC0415
    from sherox.config import Config  # noqa: PLC0415

    # Resolve model directory: explicit > per-type default > parakeet fallback
    if args.model_dir:
        model_dir = args.model_dir
    else:
        dir_name = _DEFAULT_MODEL_DIR_BY_TYPE.get(
            args.model_type, "parakeet-ctc-ja-int8"
        )
        model_dir = str(_PROJECT_DIR / "models" / dir_name)

    engine_model_type = _MODEL_TYPE_ALIASES.get(args.model_type, args.model_type)

    # Auto-download ASR model if the directory is missing
    _validate_model(model_dir, args.model_type)

    cfg = Config(
        model_dir=model_dir,
        model_type=engine_model_type,
        offline=args.offline,
        num_threads=args.threads,
        sample_rate=args.sample_rate,
        language=args.language,
        diarization=True,
        diarization_num_speakers=args.num_speakers,
    )

    # Resolve / download diarization models
    print("\nResolving diarization models…")
    cfg.diarization_seg_model, cfg.diarization_emb_model = _validate_diarization_models(
        args.diarization_seg_model, args.diarization_emb_model, _PROJECT_DIR
    )

    mode_str = "offline" if args.offline else "online (streaming)"
    print(f"\nLoading {mode_str} recognizer: {Path(model_dir).name}")
    print(f"  model_type : '{args.model_type or '(auto-detect)'}'")
    print(f"  language   : {cfg.language}")
    print(f"  threads    : {cfg.num_threads}")
    t0 = time.monotonic()
    recognizer = build_offline_recognizer(cfg) if args.offline else build_recognizer(cfg)
    print(f"  Loaded in {time.monotonic() - t0:.1f}s")

    print("\nLoading diarization models…")
    t0 = time.monotonic()
    diarizer = build_diarization(cfg)
    print(f"  Loaded in {time.monotonic() - t0:.1f}s\n")

    # Load transcriptions from zip files
    all_samples: List[Dict] = []
    available: Dict[str, int] = {}

    if args.dataset in ("callhome", "both"):
        print(f"Parsing Callhome Japan transcriptions from {args.callhome_zip} …")
        cha_map = load_cha_from_zip(Path(args.callhome_zip))
        cha_ids = sorted(cha_map.keys())  # sorted order matches HF record order
        available["callhome-jpn"] = len(cha_ids)
        print(f"  {len(cha_map)} conversations found in zip")
        print("Loading Callhome Japan audio from HuggingFace (talkbank/callhome) …")
        samples = load_hf_samples(
            "talkbank/callhome", "jpn", cha_ids, cha_map,
            max_convs=args.max_convs,
            target_sr=args.sample_rate,
        )
        print(f"  {len(samples)} conversations loaded\n")
        for s in samples:
            s["dataset"] = "callhome-jpn"
        all_samples.extend(samples)

    if args.dataset in ("sakura", "both"):
        remaining = None
        if args.max_convs:
            remaining = max(0, args.max_convs - len(all_samples))
            if remaining == 0:
                print("Skipping Sakura (max-convs already reached)")
        if remaining != 0:
            print(f"Parsing Sakura transcriptions from {args.sakura_zip} …")
            cha_map = load_cha_from_zip(Path(args.sakura_zip))
            cha_ids = sorted(cha_map.keys())
            available["sakura"] = len(cha_ids)
            print(f"  {len(cha_map)} conversations found in zip")
            print("Loading Sakura audio from HuggingFace (talkbank/sakura) …")
            samples = load_hf_samples(
                "talkbank/sakura", None, cha_ids, cha_map,
                max_convs=remaining,
                target_sr=args.sample_rate,
            )
            print(f"  {len(samples)} conversations loaded\n")
            for s in samples:
                s["dataset"] = "sakura"
            all_samples.extend(samples)

    if not all_samples:
        print(
            "Error: No conversations loaded. "
            "Check that the HuggingFace datasets are accessible and the zip paths are correct.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Running benchmark on {len(all_samples)} conversation(s)…\n")
    results, agg = run_benchmark(
        diarizer, recognizer, all_samples,
        sample_rate=args.sample_rate,
        verbose=args.verbose,
    )

    print_summary(Path(model_dir).name, results, agg)

    if args.output:
        datasets_run = sorted({r["dataset"] for r in results})
        output_data = {
            "dataset": datasets_run[0] if len(datasets_run) == 1 else "mixed",
            "datasets": datasets_run,
            "model_dir": model_dir,
            "model_type": args.model_type,
            "offline": args.offline,
            "language": args.language,
            "threads": cfg.num_threads,
            "num_speakers": args.num_speakers,
            "scoring": PROTOCOL,
            "cohort": cohort(results, available),
            "aggregate": agg,
            "conversations": results,
        }
        _save(args.output, output_data)


if __name__ == "__main__":
    main()
