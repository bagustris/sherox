"""File paths, names and install hints may contain [brackets]: print them as they are."""
import importlib
from unittest.mock import patch

import numpy as np
import pytest

from sherox import SherpaError, sid
from sherox.config import SidConfig
from sherox.models import print_model_table

TEXT = "song [live] [/x].wav"      # looks like an opening and a closing rich tag


@pytest.mark.parametrize("module", ["asr", "lid", "segment", "sid", "tts", "utils"])
class TestMessages:
    def test_info(self, module, capsys):
        importlib.import_module(f"sherox.{module}")._info(TEXT)
        assert capsys.readouterr().out == f"[info] {TEXT}\n"

    def test_error(self, module, capsys):
        with pytest.raises(SherpaError):
            importlib.import_module(f"sherox.{module}")._error(TEXT)
        assert capsys.readouterr().err == f"[error] {TEXT}\n"


def test_download_messages(tmp_path, capsys):
    from sherox.utils import download_file

    with patch("urllib.request.urlopen", side_effect=OSError("offline")), \
            pytest.raises(SherpaError):
        download_file("http://example.com/[live]/[/x]", tmp_path / "f")
    assert "http://example.com/[live]/[/x]" in capsys.readouterr().out


def test_identified_speaker_name(capsys):
    with patch.object(sid, "_build_extractor"), patch.object(sid, "_build_manager"), \
            patch.object(sid, "_load_wav_flat", return_value=(np.zeros(1), 16000)), \
            patch.object(sid, "_identify", return_value="ann [hr] [/x]"):
        sid.run_wav(SidConfig(wav="a.wav"), {})
    assert "ann [hr] [/x]" in capsys.readouterr().out


def test_model_table_keeps_the_extra_in_install_hints(capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "300")
    print_model_table("other", no_color=True)
    assert "needs sherox[align]" in capsys.readouterr().out
