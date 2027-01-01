from __future__ import annotations

import json
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, Future
from pathlib import Path
from typing import Any, Callable, Deque, Generator, NamedTuple, Optional, Tuple

import logging
import re
import numpy as np
from rich.console import Console
from rich.text import Text

from .asr_engine import MIN_DECODE_S, split_for_whisper
from .utils import clear_line, split_seconds, write_text_atomic
from .utils import render_mic_level as _render_mic_level

# ── Rich console (no markup auto-escaping needed; we build Text objects) ────
_console = Console(highlight=False, markup=False)


def _is_dark_terminal() -> bool:
    """Detect whether the terminal has a dark background.

    Primary signal: the COLORFGBG environment variable (set by many
    xterm-compatible terminals). Its format is ``foreground;background`` where
    the background field is a standard ANSI colour index:

    +---------+-------------------------------------------+-----------+
    | Index   | Colour                                    | BG type   |
    +=========+===========================================+===========+
    | 0–6     | black, red, green, yellow, blue,          | dark      |
    |         | magenta, cyan                             |           |
    +---------+-------------------------------------------+-----------+
    | 7       | white / light-grey                        | light     |
    +---------+-------------------------------------------+-----------+
    | 8–15    | bright variants (bright-black … white)    | light     |
    +---------+-------------------------------------------+-----------+

    Falls back to ``True`` (dark) when the signal is absent — dark backgrounds
    are the common default in developer environments.
    """
    colorfgbg = os.environ.get("COLORFGBG", "")
    if colorfgbg:
        try:
            bg = int(colorfgbg.split(";")[-1])
            # Indices 0-6: standard dark colours (black … cyan) → dark bg.
            # Index 7 (white) and 8-15 (bright variants) → treat as light.
            return bg <= 6
        except (ValueError, IndexError):
            pass
    return True  # Safe default: most developer terminals use a dark background.


# ── Speaker colour palettes ──────────────────────────────────────────────────
# Dark-background palette: bright/saturated colours contrast well against dark.
_DARK_SPEAKER_COLOURS = [
    "bright_cyan",
    "bright_magenta",
    "bright_yellow",
    "bright_green",
    "bright_blue",
    "bright_red",
    "cyan",
    "magenta",
    "yellow",
    "green",
]

# Light-background palette: darker/richer shades that contrast against white.
_LIGHT_SPEAKER_COLOURS = [
    "dark_cyan",
    "dark_magenta",
    "dark_green",
    "blue",
    "red",
    "dark_orange",
    "dark_violet",
    "dark_goldenrod",
    "teal",
    "purple",
]

# Palette chosen once at import time based on the detected terminal background.
_SPEAKER_COLOURS = _DARK_SPEAKER_COLOURS if _is_dark_terminal() else _LIGHT_SPEAKER_COLOURS

_PREFIX = "  "


def _speaker_colour(speaker_id: int) -> str:
    return _SPEAKER_COLOURS[speaker_id % len(_SPEAKER_COLOURS)]


def _rich_print(
    text: str,
    speaker_id: Optional[int] = None,
    show_speaker_tag: bool = False,
    console: Optional[Console] = None,
) -> None:
    """Print a finalised line, optionally coloured (and tagged) by speaker.

    When *speaker_id* is set, the text is coloured with that speaker's colour.
    The ``[Speaker N]`` label prefix is only shown when *show_speaker_tag* is
    ``True`` (default: colour-only, no tag).

    Pass *console* to override the module-level ``_console`` (e.g. pass a
    ``Console(no_color=True)`` instance for plain-text output).
    """
    c = console if console is not None else _console
    # Rich breaks lines at 80 columns when there is no terminal: keep redirected
    # and piped transcripts at one line per segment.
    soft_wrap = not c.is_terminal
    if speaker_id is not None:
        colour = _speaker_colour(speaker_id)
        t = Text()
        if show_speaker_tag:
            t.append(f"{_PREFIX}[Speaker {speaker_id}] ", style=f"bold {colour}")
            t.append(text, style=colour)
        else:
            t.append(f"{_PREFIX}{text}", style=colour)
        c.print(t, soft_wrap=soft_wrap)
    else:
        c.print(f"{_PREFIX}{text}", soft_wrap=soft_wrap)


def _emit_segment(
    text: str,
    start_s: float,
    end_s: float,
    speaker_id: Optional[int],
    show_speaker_tag: bool,
    json_output: bool,
    console: Console,
) -> None:
    """Emit a finalised segment — JSON line or Rich-formatted text.

    JSON mode (``--json``)::

        {"type": "segment", "text": "hello world", "start": 0.0, "end": 1.5}
        {"type": "segment", "text": "how are you", "start": 1.5, "end": 3.2, "speaker": 0}

    The ``"speaker"`` key is only included when diarization is active.  Times
    are in seconds, rounded to 3 decimal places.

    Plain mode uses Rich-formatted coloured output per speaker.
    """
    if json_output:
        obj: dict = {
            "type": "segment",
            "text": text,
            "start": round(start_s, 3),
            "end": round(end_s, 3),
        }
        if speaker_id is not None:
            obj["speaker"] = speaker_id
        print(json.dumps(obj, ensure_ascii=False), flush=True)
    else:
        _rich_print(text, speaker_id, show_speaker_tag=show_speaker_tag, console=console)


def _dominant_speaker(result: Any) -> int:
    """Return the speaker id that covers the most time in this segment."""
    segments = result.sort_by_start_time()
    if not segments:
        return 0
    duration: dict[int, float] = {}
    for seg in segments:
        duration[seg.speaker] = duration.get(seg.speaker, 0.0) + (seg.end - seg.start)
    return max(duration, key=duration.__getitem__)


# ── Result types ─────────────────────────────────────────────────────────────

class _ASRResult(NamedTuple):
    text: str
    tokens: list[str]
    timestamps: list[float]


class _Utterance(NamedTuple):
    """A finished utterance of the online loop, waiting for its diarization."""
    result: _ASRResult
    diar_future: Optional[Future]
    start_s: float
    end_s: float


class _PendingSegment(NamedTuple):
    asr_future: Future
    diar_future: Optional[Future]
    start_s: float
    end_s: float
    endpoint_wall: float = 0.0  # perf_counter() when the VAD handed off this segment


class _TimedASRResult(NamedTuple):
    result: _ASRResult
    decode_start_wall: float
    decode_done_wall: float


# ── Core ASR helpers ─────────────────────────────────────────────────────────

def _run_asr(
    recognizer: Any,
    samples: np.ndarray,
    sample_rate: int,
) -> str:
    """Decode *samples* with an offline recognizer and return stripped text."""
    return _run_asr_full(recognizer, samples, sample_rate).text


def _run_asr_online(
    recognizer: Any,
    samples: np.ndarray,
    sample_rate: int,
) -> str:
    """Decode all of *samples* with an online recognizer and return stripped text."""
    stream = recognizer.create_stream()
    stream.accept_waveform(sample_rate, samples)
    return _flush_tail(recognizer, stream, sample_rate)


def _run_asr_full(
    recognizer: Any,
    samples: np.ndarray,
    sample_rate: int,
) -> _ASRResult:
    """Decode *samples* and return text + per-token timing (when available)."""
    texts: list[str] = []
    tokens: list[str] = []
    timestamps: list[float] = []
    offset_s = 0.0
    for piece in split_for_whisper(recognizer, samples, sample_rate):
        if len(piece) >= MIN_DECODE_S * sample_rate:
            stream = recognizer.create_stream()
            stream.accept_waveform(sample_rate, piece)
            recognizer.decode_stream(stream)
            result = stream.result
            texts.append(result.text.strip())
            tokens += getattr(result, "tokens", []) or []
            timestamps += [offset_s + t for t in getattr(result, "timestamps", []) or []]
        offset_s += len(piece) / sample_rate
    return _ASRResult(" ".join(filter(None, texts)), tokens, timestamps)


def _run_asr_full_timed(
    recognizer: Any,
    samples: np.ndarray,
    sample_rate: int,
) -> _TimedASRResult:
    """Like _run_asr_full, but also records when decoding actually started.

    The gap between submission (endpoint_wall) and decode_start_wall reveals
    executor queueing delay — segments arriving faster than they can be
    decoded — as distinct from raw decode time.
    """
    decode_start_wall = time.perf_counter()
    result = _run_asr_full(recognizer, samples, sample_rate)
    return _TimedASRResult(result, decode_start_wall, time.perf_counter())


def _print_word_timestamps(tokens: list[str], timestamps: list[float]) -> None:
    """Print per-token timing in a compact table below the transcript line."""
    if not tokens or not timestamps:
        return
    pairs = list(zip(tokens, timestamps, strict=False))
    parts = "  ".join(f"{t}@{ts:.2f}s" for t, ts in pairs)
    _console.print(f"{_PREFIX}  [{parts}]", style="dim", soft_wrap=not _console.is_terminal)


# ── Subtitle / caption writers ───────────────────────────────────────────────

def _fmt_srt_time(seconds: float) -> str:
    h, m, s, ms = split_seconds(seconds)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_vtt_time(seconds: float) -> str:
    h, m, s, ms = split_seconds(seconds)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def write_srt(
    subtitles: list[tuple[float, float, str]],
    path: str,
) -> None:
    """Write *subtitles* as an SRT file to *path*.

    Each subtitle is a (start_s, end_s, text) tuple.
    """
    lines: list[str] = []
    for idx, (start, end, text) in enumerate(subtitles, start=1):
        lines.append(str(idx))
        lines.append(f"{_fmt_srt_time(start)} --> {_fmt_srt_time(end)}")
        lines.append(text)
        lines.append("")
    write_text_atomic(Path(path), "\n".join(lines))


def write_vtt(
    subtitles: list[tuple[float, float, str]],
    path: str,
) -> None:
    """Write *subtitles* as a WebVTT file to *path*."""
    lines: list[str] = ["WEBVTT", ""]
    for start, end, text in subtitles:
        lines.append(f"{_fmt_vtt_time(start)} --> {_fmt_vtt_time(end)}")
        lines.append(text)
        lines.append("")
    write_text_atomic(Path(path), "\n".join(lines))


def write_txt(
    subtitles: list[tuple[float, float, str]],
    path: str,
) -> None:
    """Write plain transcript text (one line per segment) to *path*."""
    write_text_atomic(Path(path), "".join(text + "\n" for _, _, text in subtitles))


# Marks that the punctuation model adds, and what they are outside Chinese and Japanese
_ADDED_MARKS = {"，": ",", "、": ",", "。": ".", "？": "?", "！": "!", **{c: c for c in ",.?!"}}
_PUNCTUATED = re.compile(r"[，、。？！；：]|[,.?!;:](?=\s|$)")     # not the point in 3.5
_KANA = re.compile(r"[\u3040-\u30ff]")
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def _punctuate(punctuation: Any, text: str) -> str:
    """Return *text* with the marks that the model *punctuation* adds, else unchanged.

    The model writes "$ 5 . 20" for "$5.20", removes the spaces of Russian and Korean and
    always uses Chinese marks. So only its marks are taken, and written as in the language
    of the text. A text that has punctuation keeps it: the model would double the marks.
    """
    if _PUNCTUATED.search(text):
        return text
    cjk = _CJK.search(text) is not None
    kana = _KANA.search(text) is not None
    result, pos = [], 0         # text[:pos] is in the result
    for char in punctuation.add_punctuation(text):
        if char.isspace():
            continue
        start = pos
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos < len(text) and text[pos] == char:
            pos += 1
            result.append(text[start:pos])
            continue
        if char not in _ADDED_MARKS:
            logging.debug("The punctuation model changed the text: %r", text)
            return text
        at_word_end = pos > start or pos == len(text)
        if cjk and (at_word_end or _CJK.search(text[start - 1:start + 1])):
            result.append("、" if kana and char == "，" else char)      # needs no space after it
        else:
            pos = start
            if at_word_end:
                result.append(_ADDED_MARKS[char])
    return "".join(result) + text[pos:]


# ── Online (streaming) recogniser loop ──────────────────────────────────────

def run_streaming(
    recognizer: Any,
    audio_gen: Generator[np.ndarray, None, None],
    sample_rate: int = 16000,
    show_mic_level: bool = False,
    diarization: Any = None,
    show_speaker_tag: bool = False,
    word_timestamps: bool = False,
    punctuation: Any = None,
    subtitles: Optional[list[tuple[float, float, str]]] = None,
    final_only: bool = False,
    json_output: bool = False,
    no_color: bool = False,
) -> None:
    """Feed incremental audio chunks into the recognizer and render output.

    Display strategy:
      - Partial hypotheses: overwrite the current terminal line with \\r
        (near-zero latency feedback, avoids line spam).  Suppressed when
        *json_output* is ``True``, *final_only* is ``True`` or stdout is not
        a terminal.
      - Finalized segments: printed on a new line when an endpoint is detected
        and, for the last one, when the audio ends.

    When *diarization* is provided the accumulated audio for each utterance is
    sent to the diarization pipeline in a background thread so that it runs
    concurrently with the next ASR utterance. Utterances are printed in order,
    each as soon as its speaker is known.
    Each speaker's output is colour-coded; when *show_speaker_tag* is ``True``
    a ``[Speaker N]`` prefix is also printed.

    When *word_timestamps* is ``True``, per-token timing is printed after each
    finalised segment (model-dependent; silently skipped when unavailable).

    When *punctuation* is set (an ``OfflinePunctuation`` instance), the
    finalised text is punctuated before display.

    When *subtitles* is a list, finalised (start_s, end_s, text) tuples are
    appended to it for later serialisation.

    When *final_only* is ``True``, intermediate partial hypotheses are suppressed
    and only finalised segments are printed.

    When *json_output* is ``True``, each finalised segment is emitted as a
    JSON line (``{"type": "segment", "text": ..., "start": ..., "end": ...}``)
    suitable for piping to downstream tools.  Partial hypotheses are suppressed
    in this mode.

    When *no_color* is ``True``, terminal ANSI colour codes are disabled so
    the output can be redirected to a file or piped to tools that do not
    interpret colour escapes.
    """
    # Build the output console once — reuse for every segment in this call.
    _out_console = (
        Console(no_color=True, highlight=False, markup=False) if no_color else _console
    )
    stream = recognizer.create_stream()
    last_partial = ""
    # Buffer raw audio for the current utterance (used for diarization).
    audio_buf: list[np.ndarray] = []
    elapsed_s = 0.0
    utt_start_s = 0.0  # start of the current (in-progress) utterance
    # In JSON mode the mic-level bar would corrupt the JSON stream; disable it.
    if json_output:
        show_mic_level = False
    executor: Optional[ThreadPoolExecutor] = (
        ThreadPoolExecutor(max_workers=1) if diarization is not None else None
    )
    pending: Deque[_Utterance] = deque()
    show_partials = not final_only and not json_output and sys.stdout.isatty()

    def _queue_utterance(text: str, start_s: float, end_s: float) -> None:
        """Queue a finished utterance; call before the stream is reset."""
        tokens: list[str] = []
        timestamps: list[float] = []
        if word_timestamps:
            full = recognizer.get_result_all(stream)
            tokens, timestamps = list(full.tokens), list(full.timestamps)
        diar_future = None
        if executor is not None and audio_buf:
            diar_future = executor.submit(diarization.process, np.concatenate(audio_buf))
        pending.append(
            _Utterance(_ASRResult(text, tokens, timestamps), diar_future, start_s, end_s)
        )

    def _print_utterance(utt: _Utterance) -> None:
        text = utt.result.text
        if punctuation is not None:
            try:
                text = _punctuate(punctuation, text)
            except Exception as exc:
                logging.debug("Punctuation failed: %s", exc)
        speaker_id = None
        if utt.diar_future is not None:
            try:
                speaker_id = _dominant_speaker(utt.diar_future.result())
            except Exception as exc:
                logging.debug("Diarization failed for utterance %r: %s", text, exc, exc_info=True)
        if not json_output:
            clear_line()
        _emit_segment(text, utt.start_s, utt.end_s, speaker_id, show_speaker_tag, json_output, _out_console)
        if word_timestamps and not json_output:
            _print_word_timestamps(utt.result.tokens, utt.result.timestamps)
        if subtitles is not None:
            subtitles.append((utt.start_s, utt.end_s, text))

    def _print_ready() -> bool:
        """Print the utterances at the front of the queue whose diarization is done."""
        printed = False
        while pending and (pending[0].diar_future is None or pending[0].diar_future.done()):
            _print_utterance(pending.popleft())
            printed = True
        return printed

    try:
        for chunk in audio_gen:
            chunk_s = len(chunk) / sample_rate
            stream.accept_waveform(sample_rate, chunk)
            if diarization is not None:
                audio_buf.append(chunk)

            # Decode all queued frames immediately
            while recognizer.is_ready(stream):
                recognizer.decode_stream(stream)

            text = recognizer.get_result(stream).strip()

            if show_mic_level and not text:
                _render_mic_level(chunk, _PREFIX)

            if recognizer.is_endpoint(stream):
                next_elapsed = elapsed_s + chunk_s
                if text:
                    _queue_utterance(text, utt_start_s, next_elapsed)
                    if show_partials:
                        clear_line()
                recognizer.reset(stream)
                utt_start_s = next_elapsed
                audio_buf.clear()
                last_partial = ""
            elif show_partials and text != last_partial:
                sys.stdout.write(f"\r{_PREFIX}{text}")
                sys.stdout.flush()
                last_partial = text

            if _print_ready():
                last_partial = ""       # draw the current partial again

            elapsed_s += chunk_s

    except KeyboardInterrupt:
        pass
    finally:
        # The audio rarely ends with enough silence for an endpoint.
        tail = _flush_tail(recognizer, stream, sample_rate)
        if tail:
            _queue_utterance(tail, utt_start_s, elapsed_s)
        while pending:
            _print_utterance(pending.popleft())
        if executor is not None:
            executor.shutdown(wait=True)
        if not json_output:
            sys.stdout.write("\n")
            sys.stdout.flush()


# ── Offline VAD-segmented loop ───────────────────────────────────────────────

def run_offline_vad_streaming(
    recognizer: Any,
    vad: Any,
    audio_gen: Generator[np.ndarray, None, None],
    sample_rate: int = 16000,
    show_mic_level: bool = False,
    diarization: Any = None,
    show_speaker_tag: bool = False,
    word_timestamps: bool = False,
    punctuation: Any = None,
    subtitles: Optional[list[tuple[float, float, str]]] = None,
    progress_callback: Optional[Callable[[float], None]] = None,
    json_output: bool = False,
    no_color: bool = False,
    debug_latency: bool = False,
) -> None:
    """VAD-segmented offline ASR with optional concurrent speaker diarization.

    ASR runs in a background executor so the mic level bar keeps updating
    while transcription is in progress. Results are flushed in submission
    order (FIFO) so the transcript stays sequential. Each speaker's output
    is colour-coded; when *show_speaker_tag* is ``True`` a ``[Speaker N]``
    prefix is also printed.

    *word_timestamps*: print per-token timing after each segment (model-dependent).
    *punctuation*: an OfflinePunctuation instance for post-processing.
    *subtitles*: if a list, (start_s, end_s, text) tuples are appended.
    *progress_callback*: called with elapsed_seconds after each audio chunk.
    *json_output*: emit each segment as a JSON line instead of styled text.
    *no_color*: disable ANSI colour codes in transcript output.
    *debug_latency*: print per-segment endpoint→text timing to stderr.
    """
    # Build the output console once — reuse for every segment in this call.
    _out_console = (
        Console(no_color=True, highlight=False, markup=False) if no_color else _console
    )
    # In JSON mode the mic-level bar would corrupt the JSON stream; disable it.
    if json_output:
        show_mic_level = False
    max_workers = 4 if diarization is not None else 2
    executor = ThreadPoolExecutor(max_workers=max_workers)
    pending: Deque[_PendingSegment] = deque()
    elapsed_s = 0.0

    def _submit(samples: np.ndarray, start_s: float, end_s: float) -> None:
        endpoint_wall = time.perf_counter()
        asr_f = executor.submit(_run_asr_full_timed, recognizer, samples, sample_rate)
        diar_f = (
            executor.submit(diarization.process, samples)
            if diarization is not None
            else None
        )
        pending.append(_PendingSegment(asr_f, diar_f, start_s, end_s, endpoint_wall))

    def _print_result(seg: _PendingSegment) -> None:
        timed: _TimedASRResult = seg.asr_future.result()
        asr_result: _ASRResult = timed.result
        if debug_latency:
            queue_s = timed.decode_start_wall - seg.endpoint_wall
            decode_s = timed.decode_done_wall - timed.decode_start_wall
            total_s = timed.decode_done_wall - seg.endpoint_wall
            print(
                f"[latency] segment {seg.start_s:.2f}-{seg.end_s:.2f}s  "
                f"queue={queue_s:.3f}s  decode={decode_s:.3f}s  "
                f"endpoint→text={total_s:.3f}s",
                file=sys.stderr,
            )
        text = asr_result.text
        if not text:
            return
        if punctuation is not None:
            try:
                text = _punctuate(punctuation, text)
            except Exception as exc:
                logging.debug("Punctuation failed: %s", exc)
        speaker_id: Optional[int] = None
        if seg.diar_future is not None:
            try:
                speaker_id = _dominant_speaker(seg.diar_future.result())
            except Exception as exc:
                logging.debug("Diarization failed: %s", exc, exc_info=True)
        if not json_output:
            clear_line()
        _emit_segment(text, seg.start_s, seg.end_s, speaker_id, show_speaker_tag, json_output, _out_console)
        if word_timestamps and not json_output:
            _print_word_timestamps(asr_result.tokens, asr_result.timestamps)
        if subtitles is not None:
            subtitles.append((seg.start_s, seg.end_s, text))

    def _flush_ready() -> None:
        """Print results for futures at the front of the queue that are done."""
        while pending:
            seg = pending[0]
            if not seg.asr_future.done():
                break
            if seg.diar_future is not None and not seg.diar_future.done():
                break
            pending.popleft()
            _print_result(seg)

    def _drain_all() -> None:
        """Block until every pending result has been printed."""
        while pending:
            _print_result(pending.popleft())

    vad.reset()     # segment times count from the start of audio_gen
    try:
        for chunk in audio_gen:
            elapsed_s += len(chunk) / sample_rate
            vad.accept_waveform(chunk)

            if show_mic_level:
                _render_mic_level(chunk, _PREFIX)

            if progress_callback is not None:
                progress_callback(elapsed_s)

            while not vad.empty():
                segment = vad.front
                samples = np.array(segment.samples, dtype=np.float32)
                start_s = getattr(segment, "start", 0) / sample_rate
                end_s = start_s + len(samples) / sample_rate
                vad.pop()
                _submit(samples, start_s, end_s)

            _flush_ready()

    except KeyboardInterrupt:
        pass
    finally:
        _drain_all()
        vad.flush()
        while not vad.empty():
            segment = vad.front
            samples = np.array(segment.samples, dtype=np.float32)
            start_s = getattr(segment, "start", 0) / sample_rate
            end_s = start_s + len(samples) / sample_rate
            vad.pop()
            _submit(samples, start_s, end_s)
        executor.shutdown(wait=True)
        _drain_all()
        if not json_output:
            sys.stdout.write("\n")
            sys.stdout.flush()


def _decode_and_print(
    recognizer: Any,
    samples: np.ndarray,
    sample_rate: int,
    diarization: Any = None,
    executor: Optional[ThreadPoolExecutor] = None,
    show_speaker_tag: bool = False,
    show_mic_level: bool = False,
) -> None:
    """Run ASR (and optionally diarization) on *samples* and print the result.

    ASR and diarization are submitted concurrently to *executor* so that the
    combined latency is max(asr_time, diarization_time) rather than the sum.
    """
    if diarization is not None and executor is not None:
        asr_future = executor.submit(_run_asr, recognizer, samples, sample_rate)
        diar_future = executor.submit(diarization.process, samples)
        text = asr_future.result()
        diar_result = diar_future.result()
        speaker_id: Optional[int] = _dominant_speaker(diar_result) if text else None
    else:
        text = _run_asr(recognizer, samples, sample_rate)
        speaker_id = None

    if text:
        clear_line()
        _rich_print(text, speaker_id, show_speaker_tag=show_speaker_tag)


def _flush_tail(recognizer: Any, stream: Any, sample_rate: int) -> str:
    """Decode the audio still in the recognizer pipeline and return the stream's text."""
    tail = np.zeros(int(sample_rate * 0.5), dtype=np.float32)
    stream.accept_waveform(sample_rate, tail)
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)
    return recognizer.get_result(stream).strip()
