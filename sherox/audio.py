import argparse
import logging
import numbers
import queue
from contextlib import contextmanager
from io import BytesIO
from math import gcd
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Generator, Iterable

import numpy as np

# The polyphase resampler now lives in the shared audiokit package (it was
# originally extracted from this module). Import it under the historical
# private name so read_wav and any other callers are unchanged.
from audiokit import resample as _resample

from . import AudioError, ConfigError, SherpaError

SAMPLE_RATE = 16000     # Hz; what the models and the VAD work with

# What to take from a file with several channels: a channel (counted from 0), their
# average ("mix"), or nothing, because only mono is expected ("strict").
Channel = int | str

sd = SimpleNamespace(InputStream=None)
sf = SimpleNamespace(SoundFile=None)


def _require_soundfile():
    global sf
    if getattr(sf, "SoundFile", None) is not None:
        return sf
    try:
        import soundfile as _soundfile  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "soundfile is required for reading audio files. "
            "Install it with: pip install soundfile"
        ) from exc
    sf = _soundfile
    return sf


def _require_sounddevice():
    global sd
    if getattr(sd, "InputStream", None) is not None:
        return sd
    try:
        import sounddevice as _sounddevice  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "sounddevice is required for microphone input. "
            "Install it with: pip install sounddevice"
        ) from exc
    sd = _sounddevice
    return sd


@contextmanager
def _open_audio(source: str | bytes):
    """Open a file path or the bytes of an upload; whatever is unreadable is an AudioError."""
    sf = _require_soundfile()
    uploaded = isinstance(source, bytes)
    try:
        with sf.SoundFile(BytesIO(source) if uploaded else source) as f:
            yield f
    except SherpaError:         # from the code that uses f
        raise
    except Exception as exc:  # noqa: BLE001 - soundfile raises several types
        if not uploaded and not Path(source).exists():
            raise AudioError(f"Audio file not found: {source}") from exc
        name = "the audio" if uploaded else f"audio file '{source}'"
        reason = str(getattr(exc, "error_string", exc)).rstrip(".")
        raise AudioError(
            f"Cannot read {name}: {reason}. "
            "Other formats can be converted first: ffmpeg -i <in> out.wav"
        ) from exc


def parse_channel(value: Channel) -> Channel:
    """Return *value* (e.g. "1" from a form) as a channel selection, or raise ConfigError."""
    if isinstance(value, numbers.Integral) and value >= 0:
        return int(value)
    text = str(value).strip().lower()
    if text in ("mix", "strict"):
        return text
    if text.isascii() and text.isdigit():
        return int(text)
    raise ConfigError(
        f"Invalid channel '{value}': use 'mix', 'strict', or a number, 0 for the first channel."
    )


def add_channel_arg(parser: argparse.ArgumentParser, default: Channel, files: str = "--wav") -> None:
    """Add ``--channel``, which selects a channel of the audio *files*."""
    def channel(value: str) -> Channel:
        try:
            return parse_channel(value)
        except ConfigError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc

    parser.add_argument(
        "--channel", type=channel, default=default, metavar="CHANNEL",
        help=(
            f"What to use of {files} with several channels: a number (0 is the first "
            "channel), 'mix' (their average), or 'strict' (stop with an error)"
        ),
    )


def _check_channel(source: str | bytes, channels: int, channel: Channel) -> Channel:
    """Return the parsed *channel*; AudioError if audio with so many *channels* lacks it."""
    channel = parse_channel(channel)
    name = "The audio" if isinstance(source, bytes) else f"Audio file '{source}'"
    count = f"{channels} channel{'s' * (channels != 1)}"
    if channel == "strict" and channels != 1:
        raise AudioError(f"{name} has {count}, but the channel selection 'strict' needs mono.")
    if isinstance(channel, int) and channel >= channels:
        raise AudioError(f"{name} has {count}: there is no channel {channel} (0 is the first).")
    return channel


def _to_mono(data: np.ndarray, channel: Channel) -> np.ndarray:
    if data.ndim == 1:
        return data
    if channel == "mix":
        return data.mean(axis=1)
    return data[:, channel].copy()


def probe_audio(
    source: str | bytes, info: Callable[[str], None], channel: Channel = "mix"
) -> int:
    """Check that the audio is readable and has *channel*, and return its sample rate.

    *info* is told what will be used of audio with several channels. Mixing them is
    wrong for recordings with a different speaker on each channel.
    """
    with _open_audio(source) as f:
        channel = _check_channel(source, f.channels, channel)
        if f.channels > 1:
            use = ("mixing them to mono" if channel == "mix"
                   else f"using only channel {channel} (0 is the first)")
            info(f"Audio has {f.channels} channels; {use}.")
        return f.samplerate


def read_wav(
    path: str | bytes,
    target_sr: int = SAMPLE_RATE,
    chunk_size: float = 0.16,
    channel: Channel = "mix",
) -> Generator[np.ndarray, None, None]:
    """Read an audio file (WAV, FLAC, MP3, etc.) and yield mono float32 chunks.

    *channel* tells what to use of several channels: their average ("mix"), the
    channel with this number (from 0), or none ("strict": only mono is accepted).

    When the file's sample rate matches *target_sr*, audio is streamed directly
    in chunks without loading the full file into RAM.  When resampling is
    required, the file is loaded once and resampled with
    scipy.signal.resample_poly before chunking, avoiding boundary artifacts that
    block-wise resampling would introduce.
    """
    with _open_audio(path) as f:
        channel = _check_channel(path, f.channels, channel)
        orig_sr = f.samplerate
        chunk_frames = int(target_sr * chunk_size)

        if orig_sr == target_sr:
            # Stream directly: no resampling, no full-file load.
            while True:
                block = f.read(frames=chunk_frames, dtype="float32")
                if len(block) == 0:
                    break
                yield _to_mono(block, channel)
        else:
            # Rates differ: load full file, resample once, then chunk.
            data = _to_mono(f.read(dtype="float32"), channel)

    if orig_sr != target_sr:
        data = _resample(data, orig_sr, target_sr)
        offset = 0
        while offset < len(data):
            yield data[offset : offset + chunk_frames]
            offset += chunk_frames


def load_audio(
    source: str | bytes,
    target_sr: int = SAMPLE_RATE,
    info: Callable[[str], None] | None = None,
    channel: Channel = "mix",
) -> np.ndarray:
    """Load an audio file or upload of any rate and channel count as mono float32.

    Raises ``AudioError`` when it is missing, unreadable or empty, or lacks *channel*
    (see :func:`read_wav`).  *info*: see :func:`probe_audio`.
    """
    if info is not None:
        probe_audio(source, info, channel)
    chunks = list(read_wav(source, target_sr, chunk_size=10.0, channel=channel))
    if not chunks:
        raise AudioError("The audio is empty" if isinstance(source, bytes)
                         else f"Audio file is empty: {source}")
    return np.concatenate(chunks)


def resample_stream(
    chunks: Iterable[np.ndarray], orig_sr: int, target_sr: int
) -> Generator[np.ndarray, None, None]:
    """Resample live audio chunk by chunk, without artifacts where chunks meet.

    Each chunk is resampled together with the few milliseconds around it that
    the filter reaches, so the result is the same as for the whole signal.
    """
    if orig_sr == target_sr:
        yield from chunks
        return
    divisor = gcd(orig_sr, target_sr)
    up, down = target_sr // divisor, orig_sr // divisor
    # resample_poly's filter reaches 10 * max(up, down) / up input samples to
    # each side.  Whole multiples of `down` keep the output on the same grid.
    margin = -(-10 * max(up, down) // (up * down)) * down
    skip = margin // down * up
    buffer = np.zeros(margin, dtype=np.float32)
    for chunk in chunks:
        buffer = np.concatenate([buffer, chunk])
        ready = (len(buffer) - 2 * margin) // down * down
        if ready > 0:
            out = _resample(buffer[: ready + 2 * margin], orig_sr, target_sr)
            yield out[skip : skip + ready // down * up]
            buffer = buffer[ready:]
    rest = len(buffer) - margin
    if rest > 0:
        out = _resample(np.concatenate([buffer, np.zeros(margin, np.float32)]), orig_sr, target_sr)
        yield out[skip : skip + -(-rest * up // down)]


def channel_count(path: str) -> int:
    """Return the number of channels of an audio file."""
    with _open_audio(path) as f:
        return f.channels


def wav_duration(path: str) -> float:
    """Return the duration of a WAV/audio file in seconds."""
    with _open_audio(path) as f:
        return len(f) / f.samplerate


def mic_stream(
    capture_rate: int = 16000,
    chunk_size: float = 0.1,
) -> Generator[np.ndarray, None, None]:
    """Capture microphone audio and yield float32 chunks via a queue.

    capture_rate: sample rate for the microphone (default 16 kHz).
    Use 48000 for better compatibility with system microphones that prefer
    48/44.1 kHz, and :func:`resample_stream` to get the model's rate from it.

    Uses a callback-based InputStream so audio capture never blocks the
    decoding loop — chunks are queued and consumed independently.

    PortAudio status messages (overflows, underflows) are logged as
    warnings rather than printed to stdout.
    """
    sd = _require_sounddevice()
    chunk_frames = int(capture_rate * chunk_size)
    q: queue.Queue[np.ndarray] = queue.Queue()

    def _callback(
        indata: np.ndarray, frames: int, time, status  # noqa: ANN001
    ) -> None:
        if status:
            logging.warning("[audio] %s", status)
        # indata shape: (frames, 1) — flatten to 1-D
        q.put(indata[:, 0].copy())

    stream = sd.InputStream(
        samplerate=capture_rate,
        channels=1,
        dtype="float32",
        blocksize=chunk_frames,
        callback=_callback,
    )
    stream.start()
    try:
        while True:
            yield q.get()
    finally:
        stream.stop()
        stream.close()


def pipe_stream(
    capture_rate: int = 16000,
    chunk_size: float = 0.16,
) -> Generator[np.ndarray, None, None]:
    """Read raw 16-bit little-endian mono PCM from stdin and yield float32 chunks.

    Stops cleanly when stdin reaches EOF so the ASR loop terminates naturally.

    Typical usage::

        arecord -f S16_LE -r 16000 -c 1 | sherox.asr --pipe
        ffmpeg -i audio.mp4 -f s16le -ar 16000 -ac 1 - | sherox.asr --pipe
    """
    import sys  # noqa: PLC0415
    chunk_frames = int(capture_rate * chunk_size)
    bytes_per_chunk = chunk_frames * 2  # int16 = 2 bytes per sample
    stdin_buf = sys.stdin.buffer
    while True:
        data = stdin_buf.read(bytes_per_chunk)
        if not data:
            break
        if len(data) < bytes_per_chunk:
            # Pad the last incomplete chunk so array shape is consistent.
            data = data + b"\x00" * (bytes_per_chunk - len(data))
        yield np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


def denoise_gen(
    audio_gen: Generator[np.ndarray, None, None],
    sample_rate: int,
    min_duration: float = 1.0,
) -> Generator[np.ndarray, None, None]:
    """Wrap an audio generator with noisereduce denoising.

    Audio is accumulated for at least *min_duration* seconds before
    denoising, which gives noisereduce enough context to estimate the
    noise profile.  The denoised audio is then re-chunked at the
    original chunk size and yielded.

    Only suitable for offline (WAV file) processing where the added
    latency is acceptable.
    """
    try:
        import noisereduce as nr  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "noisereduce is required for --denoise. "
            "Install it with: pip install 'sherox[denoise]'"
        ) from exc

    min_samples = int(sample_rate * min_duration)
    buf: list[np.ndarray] = []
    buf_len = 0

    def _flush(buffer: list[np.ndarray], chunk_size: int) -> Generator[np.ndarray, None, None]:
        combined = np.concatenate(buffer)
        denoised = nr.reduce_noise(y=combined, sr=sample_rate).astype(np.float32)
        offset = 0
        while offset < len(denoised):
            yield denoised[offset : offset + chunk_size]
            offset += chunk_size

    chunk_size = 0
    for chunk in audio_gen:
        chunk_size = len(chunk)
        buf.append(chunk)
        buf_len += chunk_size
        if buf_len >= min_samples:
            yield from _flush(buf, chunk_size)
            buf = []
            buf_len = 0

    if buf:
        yield from _flush(buf, chunk_size or 1)
