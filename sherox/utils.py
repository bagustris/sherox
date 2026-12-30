"""Shared utilities for the sherox package."""
import os
import secrets
import shutil
import stat
import sys
import tarfile
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

from audiokit import safe_tar_members
from rich.console import Console
from rich.markup import escape

from . import ConfigError, SherpaError

_console = Console()
_err_console = Console(stderr=True)


def _info(msg: str) -> None:
    _console.print(f"[bold green]\\[info][/bold green] {escape(msg)}")


def _error(msg: str) -> None:
    _err_console.print(f"[bold red]\\[error][/bold red] {escape(msg)}")
    raise SherpaError(msg)


@contextmanager
def print_errors():
    """Print a library error before it reaches ``run_cli``, which only sets the exit code.

    For CLI code that calls functions which raise without printing.
    """
    try:
        yield
    except SherpaError as exc:
        _err_console.print(f"[bold red]\\[error][/bold red] {escape(str(exc))}")
        raise


def render_mic_level(chunk, prefix: str = "  ") -> None:
    """Write a live RMS energy bar for ``chunk`` to stdout in place (no newline).

    Used by all microphone-capture commands to give visual feedback on input
    level. Overwrites the current line with ``\\r``; callers clear it with
    :func:`clear_line` before printing other output. Nothing is drawn when
    stdout is not a terminal.
    """
    if not sys.stdout.isatty():
        return
    import numpy as np  # noqa: PLC0415

    energy = float(np.sqrt(np.mean(chunk ** 2)))
    # ASCII, and cut or padded to the terminal width, so that the bar never
    # wraps and has the same width everywhere.
    line = f"{prefix}mic: {'#' * min(int(energy * 500), 40):<40} {energy:.4f}"
    width = shutil.get_terminal_size().columns - 1
    sys.stdout.write(f"\r{line[:width]:<{width}}")
    sys.stdout.flush()


def clear_line() -> None:
    """Blank the current terminal line (level bar, partial text); no-op without a terminal."""
    if sys.stdout.isatty():
        sys.stdout.write("\r" + " " * (shutil.get_terminal_size().columns - 1) + "\r")
        sys.stdout.flush()


def split_seconds(seconds: float) -> tuple[int, int, int, int]:
    """Return ``seconds`` as (hours, minutes, seconds, milliseconds), rounded once."""
    s, ms = divmod(round(seconds * 1000), 1000)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return h, m, s, ms


_DOWNLOAD_TIMEOUT = 60  # seconds without data before a download attempt fails


def download_file(url: str, dest: Path | str, *, to_stderr: bool = False) -> None:
    """Download ``url`` to ``dest`` with a simple percentage progress callback.

    The data goes to ``<dest>.part``, which becomes ``dest`` only when it is
    complete, so an existing ``dest`` is always a whole file. A stalled
    connection fails after ``_DOWNLOAD_TIMEOUT`` seconds, and a transfer that
    ends short of the advertised size is an error; a retry resumes the partial file.
    With ``to_stderr=True`` all messages and progress go to stderr, for callers
    whose stdout must stay machine-readable.
    """
    dest = Path(dest)
    part = dest.with_name(dest.name + ".part")
    out = sys.stderr if to_stderr else sys.stdout
    log = _err_console if to_stderr else _console

    def info(msg: str) -> None:
        log.print(f"[bold green]\\[info][/bold green] {escape(msg)}")

    info(f"Downloading from:\n  {url}")
    info("This may take a few minutes…")

    # Check if partial download exists
    existing_size = 0
    if part.exists():
        existing_size = part.stat().st_size
        if existing_size > 0:
            info(f"Resuming from {existing_size} bytes…")

    req = urllib.request.Request(url)
    if existing_size > 0:
        req.add_header("Range", f"bytes={existing_size}-")

    try:
        with urllib.request.urlopen(req, timeout=_DOWNLOAD_TIMEOUT) as response:
            # If we requested a range but server ignored it (200 OK), don't append
            if existing_size > 0 and response.status != 206:
                info("Server does not support resume — restarting download…")
                existing_size = 0

            # Get total size from Content-Range header if resuming, or Content-Length otherwise
            if "Content-Range" in response.headers:
                # Format: "bytes start-end/total"
                content_range = response.headers["Content-Range"]
                total_size = int(content_range.split("/")[-1])
            else:
                total_size = int(response.headers.get("Content-Length", 0))

            mode = "ab" if existing_size > 0 else "wb"
            with part.open(mode) as f:
                downloaded = existing_size
                chunk_size = 8192
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        pct = min(100, downloaded * 100 // total_size)
                        out.write(f"\r  {pct}%")
                        out.flush()
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and existing_size > 0:
            info("Server rejected resume range — restarting download…")
            part.unlink(missing_ok=True)
            download_file(url, dest, to_stderr=to_stderr)
            return
        _error(f"Download failed: {exc}")
    except Exception as exc:  # noqa: BLE001
        _error(f"Download failed: {exc}")
    received = part.stat().st_size      # not `downloaded`: another process may write too
    if total_size > 0 and received != total_size:
        _error(
            f"Download incomplete: received {received} of {total_size} bytes "
            f"for {url}. Re-run to resume."
        )
    os.replace(part, dest)
    print(file=out)


def extract_archive(archive: Path, extracted_name: str, target: Path) -> None:
    """Extract the model directory ``extracted_name`` from ``archive`` to ``target``.

    Extracts into a staging directory next to ``target`` and publishes it with
    one rename, so that an interrupted extraction leaves nothing behind that
    could be mistaken for a model. The archive is deleted when all is done.
    """
    staging = target.parent / f".{archive.name}.extract"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    try:
        try:
            with tarfile.open(archive, "r:bz2") as tf:
                if sys.version_info >= (3, 12):
                    tf.extractall(staging, filter="data")
                else:  # pragma: no cover
                    tf.extractall(staging, members=safe_tar_members(tf, staging))
        except Exception as exc:  # noqa: BLE001
            _error(f"Extraction failed: {exc}")
        extracted = staging / extracted_name
        if not extracted.is_dir():
            _error(f"Expected extracted directory '{extracted_name}' not found.")
        if target.is_dir():
            # It exists but lacks files: add them one by one, keep what else is there.
            shutil.copytree(extracted, target, dirs_exist_ok=True, copy_function=shutil.move)
        else:
            if target.is_symlink():    # into a shared cache that was deleted
                target.unlink()
            extracted.rename(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    archive.unlink(missing_ok=True)


def write_text_atomic(out: Path, text: str) -> Path:
    """Write ``text`` to ``out`` as UTF-8, atomically.

    Writes to a temp file next to the target and renames it into place, so a
    failure never truncates an existing file or leaves partial output.  An
    existing file keeps its permissions, a symlink keeps pointing to its (now
    updated) target, and devices and pipes such as ``/dev/stdout`` are written
    directly.  Failures surface as a ``ConfigError`` naming the path.
    """
    tmp = None
    try:
        data = text.encode("utf-8")
        target = Path(os.path.realpath(out))
        if out.exists() and not target.is_file():
            with out.open("wb") as f:
                f.write(data)
            return out
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{secrets.token_hex(8)}.tmp")
        with tmp.open("xb") as f:      # a new file gets the permissions of the umask
            if target.exists():
                os.chmod(tmp, stat.S_IMODE(target.stat().st_mode))
            f.write(data)
        os.replace(tmp, target)
        tmp = None
    except (OSError, UnicodeError) as exc:
        raise ConfigError(f"Could not write output '{out}': {exc}") from exc
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return out


def write_stdout(text: str) -> None:
    """Write ``text`` to stdout as UTF-8, whatever the locale's encoding is."""
    try:
        data = text.encode("utf-8")
    except UnicodeError as exc:
        raise ConfigError(f"Could not write output: {exc}") from exc
    sys.stdout.flush()
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is None:                 # replaced by a text-only stream
        sys.stdout.write(text)
    else:
        buffer.write(data)
    sys.stdout.flush()


def run_cli(impl: Callable[[], None]) -> None:
    """Run a CLI entrypoint, mapping library exceptions to exit codes.

    ``SherpaError`` (and subclasses) → exit 1; ``KeyboardInterrupt`` → exit 130.
    Characters that the output's encoding lacks (e.g. cp932 when redirected on
    Japanese Windows) are printed as "?" instead of ending the program.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    try:
        impl()
    except SherpaError:
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
