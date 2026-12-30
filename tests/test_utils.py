"""Tests for sherox.utils module."""
import io
import os
import stat
import sys
import tarfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from sherox import ConfigError, SherpaError
from sherox.utils import (
    clear_line,
    download_file,
    extract_archive,
    print_errors,
    render_mic_level,
    run_cli,
    split_seconds,
    write_stdout,
    write_text_atomic,
)


class TestDownloadFile:
    """Tests for download_file function."""

    def test_downloads_from_scratch_when_no_file_exists(self, tmp_path):
        """Test that download starts from beginning when file doesn't exist."""
        dest = tmp_path / "test.txt"
        url = "http://example.com/test.txt"

        mock_response = MagicMock()
        mock_response.status = 200
        mock_response.headers = {"Content-Length": "12"}
        mock_response.__enter__ = MagicMock(return_value=mock_response)
        mock_response.__exit__ = MagicMock(return_value=False)
        mock_response.read.side_effect = [b"chunk1", b"chunk2", b""]

        with patch("urllib.request.urlopen", return_value=mock_response):
            download_file(url, dest)

        assert dest.exists()
        assert dest.read_text() == "chunk1chunk2"

    def test_accepts_string_destination(self, tmp_path):
        """Test that string paths are accepted as documented."""
        dest = str(tmp_path / "test.txt")
        url = "http://example.com/test.txt"

        mock_response = MagicMock()
        mock_response.status = 200
        mock_response.headers = {"Content-Length": "5"}
        mock_response.__enter__ = MagicMock(return_value=mock_response)
        mock_response.__exit__ = MagicMock(return_value=False)
        mock_response.read.side_effect = [b"hello", b""]

        with patch("urllib.request.urlopen", return_value=mock_response):
            download_file(url, dest)

        assert Path(dest).read_text() == "hello"

    def test_resumes_download_when_partial_file_exists(self, tmp_path):
        """Test that download resumes from existing file position."""
        dest = tmp_path / "test.txt"
        url = "http://example.com/test.txt"

        # Create partial file with existing content
        (tmp_path / "test.txt.part").write_bytes(b"existing")

        mock_response = MagicMock()
        mock_response.status = 206
        mock_response.headers = {"Content-Range": "bytes 8-12/13"}
        mock_response.__enter__ = MagicMock(return_value=mock_response)
        mock_response.__exit__ = MagicMock(return_value=False)
        mock_response.read.side_effect = [b"chunk", b""]

        with patch("urllib.request.urlopen", return_value=mock_response) as mock_urlopen:
            download_file(url, dest)

        # Verify Range header was added
        call_args = mock_urlopen.call_args
        assert call_args[0][0].headers.get("Range") == "bytes=8-"

        # Verify file was appended to, not overwritten
        assert dest.read_bytes() == b"existingchunk"
        assert list(tmp_path.iterdir()) == [dest]

    def test_handles_missing_content_length(self, tmp_path):
        """Test that download works when Content-Length is missing."""
        dest = tmp_path / "test.txt"
        url = "http://example.com/test.txt"

        mock_response = MagicMock()
        mock_response.headers = {}
        mock_response.__enter__ = MagicMock(return_value=mock_response)
        mock_response.__exit__ = MagicMock(return_value=False)
        mock_response.read.side_effect = [b"chunk1", b""]

        with patch("urllib.request.urlopen", return_value=mock_response):
            download_file(url, dest)

        assert dest.exists()
        assert dest.read_text() == "chunk1"


def _response(chunks, headers):
    r = MagicMock()
    r.status = 200
    r.headers = headers
    r.__enter__ = MagicMock(return_value=r)
    r.__exit__ = MagicMock(return_value=False)
    r.read.side_effect = chunks
    return r


class TestDownloadFileRobustness:
    def test_truncated_download_is_an_error_and_keeps_partial(self, tmp_path):
        dest = tmp_path / "f.bin"
        resp = _response([b"abc", b""], {"Content-Length": "10"})
        with patch("urllib.request.urlopen", return_value=resp):
            with pytest.raises(SherpaError, match="incomplete"):
                download_file("http://example.com/f", dest)
        # Callers take an existing dest for a complete file; the part is for a retry.
        assert not dest.exists()
        assert (tmp_path / "f.bin.part").read_bytes() == b"abc"

    @pytest.mark.parametrize("failure", [TimeoutError("timed out"), KeyboardInterrupt()])
    def test_interrupted_download_leaves_dest_alone(self, tmp_path, failure):
        dest = tmp_path / "f.bin"
        dest.write_bytes(b"old")
        resp = _response([b"abc", failure], {"Content-Length": "10"})
        with patch("urllib.request.urlopen", return_value=resp):
            with pytest.raises((SherpaError, KeyboardInterrupt)):
                download_file("http://example.com/f", dest)
        assert dest.read_bytes() == b"old"
        assert (tmp_path / "f.bin.part").read_bytes() == b"abc"

    def test_passes_a_finite_timeout(self, tmp_path):
        resp = _response([b"abc", b""], {"Content-Length": "3"})
        with patch("urllib.request.urlopen", return_value=resp) as m:
            download_file("http://example.com/f", tmp_path / "f")
        assert 0 < m.call_args.kwargs["timeout"] < 600

    def test_to_stderr_keeps_stdout_clean(self, tmp_path, capsys):
        resp = _response([b"abc", b""], {"Content-Length": "3"})
        with patch("urllib.request.urlopen", return_value=resp):
            download_file("http://example.com/f", tmp_path / "f", to_stderr=True)
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "Downloading from" in captured.err and "100%" in captured.err


def _make_archive(path, *names):
    """Write a model archive in which each of *names* is a file with the text "new"."""
    with tarfile.open(path, "w:bz2") as tf:
        for name in names:
            info = tarfile.TarInfo(name)
            info.size = 3
            tf.addfile(info, io.BytesIO(b"new"))
    return path


class TestExtractArchive:
    def test_publishes_the_model_directory(self, tmp_path):
        archive = _make_archive(tmp_path / "a.tar.bz2", "model-2024/model.onnx", "model-2024/data/x")
        extract_archive(archive, "model-2024", tmp_path / "model")
        assert (tmp_path / "model" / "data" / "x").read_text() == "new"
        assert list(tmp_path.iterdir()) == [tmp_path / "model"]

    def test_adds_missing_files_to_an_existing_directory(self, tmp_path):
        target = tmp_path / "model"
        (target / "data").mkdir(parents=True)
        (target / "model.onnx").write_text("cut")
        (target / "mine.txt").write_text("keep")
        archive = _make_archive(tmp_path / "a.tar.bz2", "m/model.onnx", "m/data/x")
        extract_archive(archive, "m", target)
        assert (target / "model.onnx").read_text() == "new"
        assert (target / "data" / "x").read_text() == "new"
        assert (target / "mine.txt").read_text() == "keep"
        assert list(tmp_path.iterdir()) == [target]

    def test_replaces_a_link_into_a_deleted_cache(self, tmp_path):
        target = tmp_path / "m"
        target.symlink_to(tmp_path / "deleted", target_is_directory=True)
        extract_archive(_make_archive(tmp_path / "a.tar.bz2", "m/1"), "m", target)
        assert (target / "1").read_text() == "new"
        assert not target.is_symlink()

    def test_interruption_leaves_no_directory(self, tmp_path, monkeypatch):
        """Callers take an existing directory for a whole model."""
        archive = _make_archive(tmp_path / "a.tar.bz2", "m/1", "m/2")

        def extract_half(self, path, **kwargs):
            (Path(path) / "m").mkdir()
            (Path(path) / "m" / "1").write_text("new")
            raise KeyboardInterrupt

        monkeypatch.setattr(tarfile.TarFile, "extractall", extract_half)
        with pytest.raises(KeyboardInterrupt):
            extract_archive(archive, "m", tmp_path / "m")
        assert list(tmp_path.iterdir()) == [archive]

    def test_leftovers_of_a_killed_run_are_replaced(self, tmp_path):
        archive = _make_archive(tmp_path / "a.tar.bz2", "m/1")
        stale = tmp_path / ".a.tar.bz2.extract" / "m"
        stale.mkdir(parents=True)
        (stale / "old").touch()
        extract_archive(archive, "m", tmp_path / "m")
        assert [p.name for p in (tmp_path / "m").iterdir()] == ["1"]

    def test_damaged_or_unexpected_archive(self, tmp_path):
        archive = tmp_path / "a.tar.bz2"
        archive.write_bytes(b"cut")
        with pytest.raises(SherpaError, match="Extraction failed"):
            extract_archive(archive, "m", tmp_path / "m")
        _make_archive(archive, "other/1")
        with pytest.raises(SherpaError, match="'m' not found"):
            extract_archive(archive, "m", tmp_path / "m")
        assert list(tmp_path.iterdir()) == [archive]

    def test_member_outside_the_directory_is_not_written(self, tmp_path):
        models = tmp_path / "models"
        models.mkdir()
        archive = _make_archive(models / "a.tar.bz2", "m/1", "../../evil")
        with pytest.raises(SherpaError):
            extract_archive(archive, "m", models / "m")
        assert not (tmp_path / "evil").exists()


class TestLevelBar:
    def test_nothing_without_a_terminal(self, capsys):
        render_mic_level(np.ones(160))
        clear_line()
        assert capsys.readouterr().out == ""

    @pytest.mark.parametrize("columns", [80, 30])
    def test_stays_on_one_line(self, capsys, tty, monkeypatch, columns):
        """Text that reaches the last column wraps, and the next redraw starts a new line."""
        monkeypatch.setenv("COLUMNS", str(columns))
        render_mic_level(np.ones(160))
        clear_line()
        out = capsys.readouterr().out
        assert out.isascii()        # a block character cannot be encoded in cp932 or cp1252
        _, bar, blank, end = out.split("\r")
        assert len(bar) == len(blank) == columns - 1
        assert "mic: #####" in bar
        assert (blank.strip(), end) == ("", "")


def test_split_seconds_carries_the_rounding():
    assert split_seconds(0) == (0, 0, 0, 0)
    assert split_seconds(2.3) == (0, 0, 2, 300)        # 2.3 % 1 is 0.29999999999999982
    assert split_seconds(59.9996) == (0, 1, 0, 0)
    assert split_seconds(3599.9999) == (1, 0, 0, 0)
    assert split_seconds(100 * 3600 + 61.5) == (100, 1, 1, 500)


def test_print_errors_prints_and_raises(capsys):
    with pytest.raises(ConfigError), print_errors():
        raise ConfigError("bad [value]")
    assert capsys.readouterr().err == "[error] bad [value]\n"


def test_run_cli_survives_characters_the_console_lacks(monkeypatch):
    """The level bar and the dashes in messages ended the program on Japanese Windows."""
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp932"))
    run_cli(lambda: print("0.5–1 █ 日本", flush=True))
    assert raw.getvalue().decode("cp932") == "0.5?1 ? 日本\n"


posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX file semantics")


class TestWriteTextAtomic:
    @staticmethod
    def mode(path):
        return stat.S_IMODE(path.stat().st_mode)

    def test_creates_parents_and_writes_utf8(self, tmp_path):
        out = tmp_path / "a" / "b.json"
        assert write_text_atomic(out, "日本\n") == out
        assert out.read_bytes() == "日本\n".encode()
        assert os.listdir(out.parent) == ["b.json"]

    @posix_only
    @pytest.mark.parametrize("mode", [0o644, 0o600, 0o664])
    def test_existing_file_keeps_its_permissions(self, tmp_path, mode):
        out = tmp_path / "o.json"
        out.write_text("old")
        out.chmod(mode)
        write_text_atomic(out, "new")
        assert (out.read_text(), self.mode(out)) == ("new", mode)

    @posix_only
    def test_new_file_follows_the_umask(self, tmp_path):
        old = os.umask(0o027)
        try:
            write_text_atomic(tmp_path / "o.json", "x")
        finally:
            os.umask(old)
        assert self.mode(tmp_path / "o.json") == 0o640

    @posix_only
    @pytest.mark.parametrize("target_exists", [True, False])
    def test_symlink_is_followed(self, tmp_path, target_exists):
        (tmp_path / "runs").mkdir()
        target = tmp_path / "runs" / "42.json"
        if target_exists:
            target.write_text("old")
        link = tmp_path / "latest.json"
        link.symlink_to("runs/42.json")
        write_text_atomic(link, "new")
        assert link.is_symlink() and target.read_text() == "new"

    @posix_only
    def test_pipe_is_written_directly(self, tmp_path):
        read_fd, write_fd = os.pipe()
        try:
            write_text_atomic(Path(f"/dev/fd/{write_fd}"), "data")
            assert os.read(read_fd, 100) == b"data"
        finally:
            os.close(read_fd)
            os.close(write_fd)

    @pytest.mark.parametrize("error,expected", [
        (OSError("disk full"), ConfigError), (KeyboardInterrupt(), KeyboardInterrupt),
    ])
    def test_failure_keeps_old_file_and_leaves_no_temp_file(self, tmp_path, error, expected):
        out = tmp_path / "o.json"
        out.write_text("old")
        with patch("os.replace", side_effect=error), pytest.raises(expected):
            write_text_atomic(out, "new")
        assert os.listdir(tmp_path) == ["o.json"] and out.read_text() == "old"

    def test_text_that_is_not_encodable(self, tmp_path):
        with pytest.raises(ConfigError, match="Could not write output"):
            write_text_atomic(tmp_path / "o.json", "\ud800")
        assert os.listdir(tmp_path) == []

    def test_directory_is_an_error(self, tmp_path):
        with pytest.raises(ConfigError, match="Could not write output"):
            write_text_atomic(tmp_path, "x")


class TestWriteStdout:
    def test_utf8_in_any_locale_and_in_order(self, monkeypatch):
        raw = io.BytesIO()
        monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252"))
        sys.stdout.write("first ")
        write_stdout("日本")
        assert raw.getvalue() == "first 日本".encode()

    def test_text_only_stream(self, monkeypatch):
        stream = io.StringIO()
        monkeypatch.setattr(sys, "stdout", stream)
        write_stdout("日本")
        assert stream.getvalue() == "日本"

    def test_text_that_is_not_encodable(self):
        with pytest.raises(ConfigError, match="Could not write output"):
            write_stdout("\ud800")
