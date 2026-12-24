"""Shared utilities for the sherox package."""
import os
import secrets
import stat
import sys
import urllib.request
from pathlib import Path
from typing import Callable

from audiokit import safe_tar_members  # noqa: F401  re-exported; shared impl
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


def render_mic_level(chunk, prefix: str = "  ") -> None:
    """Write a live RMS energy bar for ``chunk`` to stdout in place (no newline).

    Used by all microphone-capture commands to give visual feedback on input
    level. Overwrites the current line with ``\\r``; callers are responsible for
    clearing or advancing the line before printing other output.
    """
    import numpy as np  # noqa: PLC0415

    energy = float(np.sqrt(np.mean(chunk ** 2)))
    bar = "█" * min(int(energy * 500), 40)
    sys.stdout.write(f"\r{prefix}mic: {bar:<40} {energy:.4f}")
    sys.stdout.flush()


_DOWNLOAD_TIMEOUT = 60  # seconds without data before a download attempt fails


def download_file(url: str, dest: Path | str, *, to_stderr: bool = False) -> None:
    """Download ``url`` to ``dest`` with a simple percentage progress callback.

    Supports resuming interrupted downloads. A stalled connection fails after
    ``_DOWNLOAD_TIMEOUT`` seconds, and a transfer that ends short of the
    advertised size is an error (the partial file is kept so a retry resumes).
    With ``to_stderr=True`` all messages and progress go to stderr, for callers
    whose stdout must stay machine-readable.
    """
    dest = Path(dest)
    out = sys.stderr if to_stderr else sys.stdout
    log = _err_console if to_stderr else _console

    def info(msg: str) -> None:
        log.print(f"[bold green]\\[info][/bold green] {escape(msg)}")

    info(f"Downloading from:\n  {url}")
    info("This may take a few minutes…")

    # Check if partial download exists
    existing_size = 0
    if dest.exists():
        existing_size = dest.stat().st_size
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
                dest.write_bytes(b"")

            # Get total size from Content-Range header if resuming, or Content-Length otherwise
            if "Content-Range" in response.headers:
                # Format: "bytes start-end/total"
                content_range = response.headers["Content-Range"]
                total_size = int(content_range.split("/")[-1])
            else:
                total_size = int(response.headers.get("Content-Length", 0))

            mode = "ab" if existing_size > 0 else "wb"
            with dest.open(mode) as f:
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
            dest.unlink(missing_ok=True)
            download_file(url, dest, to_stderr=to_stderr)
            return
        _error(f"Download failed: {exc}")
    except Exception as exc:  # noqa: BLE001
        _error(f"Download failed: {exc}")
    if total_size > 0 and downloaded != total_size:
        _error(
            f"Download incomplete: received {downloaded} of {total_size} bytes "
            f"for {url}. Re-run to resume."
        )
    print(file=out)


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
    """
    try:
        impl()
    except SherpaError:
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
