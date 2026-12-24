"""Tests for sherox.utils module."""
import io
import os
import stat
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from sherox import ConfigError, SherpaError
from sherox.utils import download_file, write_stdout, write_text_atomic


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
        dest.write_bytes(b"existing")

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
        assert dest.read_bytes() == b"abc"      # kept so a retry can resume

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
