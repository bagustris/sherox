"""Tests for sherox.tts_server — FastAPI HTTP TTS API."""
import io
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile

# ── Attempt to import FastAPI test deps; skip entire module if unavailable ────
pytest.importorskip("fastapi", reason="fastapi not installed (pip install 'sherox[server]')")
pytest.importorskip("httpx", reason="httpx not installed (pip install httpx)")

from fastapi.testclient import TestClient  # noqa: E402

import sherox.tts_server as tts_srv  # noqa: E402
from sherox import AudioError  # noqa: E402

from .test_tts import (  # noqa: E402, F401
    _REQUESTS, _audio, _default_dir, _stage, _stage_english, _stage_letters, no_network, sherpa,
)


# ── Shared fixtures ───────────────────────────────────────────────────────────

def _make_samples(sr: int = 22050, duration: float = 0.3) -> tuple[np.ndarray, int]:
    return np.zeros(int(sr * duration), dtype=np.float32), sr


@pytest.fixture()
def client():
    """TestClient backed by mocked build_tts/synthesise_to_file (no model I/O)."""
    mock_tts = MagicMock()

    with (
        patch.object(tts_srv, "build_tts", return_value=mock_tts) as mock_build,
        patch.object(tts_srv, "synthesise_to_file", return_value=_make_samples()) as mock_synth,
    ):
        app = tts_srv._create_app(Path("/fake/project"), num_threads=1)
        with TestClient(app) as c:
            yield c, mock_build, mock_synth


# ── /health ───────────────────────────────────────────────────────────────────

class TestHealth:
    def test_returns_200(self, client):
        c, _, _ = client
        resp = c.get("/health")
        assert resp.status_code == 200

    def test_no_languages_loaded_before_first_request(self, client):
        c, _, _ = client
        assert c.get("/health").json() == {"status": "ok", "languages_loaded": []}

    def test_lists_language_after_synthesize(self, client):
        c, _, _ = client
        c.post("/synthesize", json={"text": "hello", "lang": "eng"})
        assert c.get("/health").json()["languages_loaded"] == ["eng"]


# ── /synthesize ───────────────────────────────────────────────────────────────

class TestSynthesize:
    def test_returns_wav_audio(self, client):
        c, _, _ = client
        resp = c.post("/synthesize", json={"text": "hello world", "lang": "eng"})
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "audio/wav"
        assert resp.content[:4] == b"RIFF"

    def test_missing_text_is_422(self, client):
        c, _, _ = client
        resp = c.post("/synthesize", json={"lang": "eng"})
        assert resp.status_code == 422

    def test_empty_text_is_422(self, client):
        c, _, _ = client
        resp = c.post("/synthesize", json={"text": "", "lang": "eng"})
        assert resp.status_code == 422

    @pytest.mark.parametrize("body", [
        b"text=hello", b"", b'["hello"]', b'"hello"',
        *(json.dumps({"text": "hello", **bad}).encode() for bad in (
            {"text": None}, {"text": 5}, {"text": " \n"}, {"text": "..."}, {"text": "😀"},
            {"lang": 5}, {"lang": None}, {"lang": "klingon"}, {"lang": ""},
            {"speed": "abc"}, {"speed": None}, {"speed": 0}, {"speed": -1},
            {"speed": float("nan")}, {"speed": float("inf")},
            {"speaker_id": -1}, {"speaker_id": "x"}, {"speaker_id": 1.5},
        )),
    ])
    def test_bad_input_is_422(self, client, body):
        c, mock_build, _ = client
        resp = c.post("/synthesize", content=body, headers={"content-type": "application/json"})
        assert resp.status_code == 422
        assert resp.json()["detail"]
        mock_build.assert_not_called()

    def test_json_without_its_content_type(self, client):
        """As sent by `curl -d`."""
        c, _, mock_synth = client
        resp = c.post("/synthesize", content=b'{"text": "hi", "speed": 2, "speaker_id": 1}')
        assert resp.status_code == 200
        _, text, cfg = mock_synth.call_args.args
        assert (text, cfg.language, cfg.speed, cfg.speaker_id) == ("hi", "eng", 2.0, 1)

    def test_defaults_lang_to_eng(self, client):
        c, mock_build, _ = client
        c.post("/synthesize", json={"text": "hello"})
        mock_build.assert_called_once()

    def test_backend_failure_is_500(self, client):
        c, _, mock_synth = client
        mock_synth.side_effect = RuntimeError("boom")
        resp = c.post("/synthesize", json={"text": "hello", "lang": "eng"})
        assert resp.status_code == 500

    def test_text_that_the_voice_cannot_speak_is_422(self, client):
        c, _, mock_synth = client
        mock_synth.side_effect = AudioError("No audio was made")
        resp = c.post("/synthesize", json={"text": "sherox", "lang": "eng"})
        assert (resp.status_code, resp.json()["detail"]) == (422, "No audio was made")

    def test_builds_each_language_at_most_once(self, client):
        c, mock_build, _ = client
        c.post("/synthesize", json={"text": "hello", "lang": "eng"})
        c.post("/synthesize", json={"text": "world", "lang": "eng"})
        c.post("/synthesize", json={"text": "안녕", "lang": "kor"})
        assert mock_build.call_count == 2  # once for "eng", once for "kor"

    def test_language_aliases_share_cache(self, client):
        """'en' and 'eng' both resolve to the Piper 'eng' model and should
        not trigger separate builds."""
        c, mock_build, _ = client
        c.post("/synthesize", json={"text": "hello", "lang": "en"})
        c.post("/synthesize", json={"text": "hello", "lang": "eng"})
        assert mock_build.call_count == 1


# ── The same with sherox.tts instead of a mock; only sherpa-onnx is not real ──

@pytest.mark.usefixtures("no_network")
class TestVoices:
    @pytest.fixture
    def post(self, tmp_path, sherpa):
        def post(text="Hello world.", options={}, **body):
            nonlocal client
            client = client or TestClient(
                tts_srv._create_app(tmp_path, 3, no_download=True, **options))
            return client.post("/synthesize", json={"text": text, **body})

        client = None
        return post

    @pytest.mark.parametrize("lang, voice, code", _REQUESTS)
    def test_replaced_voices(self, tmp_path, sherpa, post, caplog, lang, voice, code):
        _stage(_default_dir(tmp_path, voice), voice)
        response = post(lang=lang, speaker_id=7, speed=1.5)
        assert response.status_code == 200
        assert response.headers["X-Sherox-Voice"] == voice
        assert soundfile.info(io.BytesIO(response.content)).samplerate == 44100
        assert sherpa.OfflineTtsModelConfig.call_args.kwargs["num_threads"] == 3
        generation = sherpa.OfflineTts.return_value.generate.call_args.args[1]
        assert (generation.sid, generation.speed, generation.extra) == (7, 1.5, {"lang": code})
        assert ("another speaker" in caplog.text) is (lang != voice)

    def test_one_cache_entry_for_each_voice(self, tmp_path, sherpa, post):
        _stage(_default_dir(tmp_path, "deu-supertonic"), "deu-supertonic")
        for lang in ("deu", "de", "de_DE", "ger", "deu-supertonic"):
            assert post(lang=lang).status_code == 200
        assert sherpa.OfflineTts.call_count == 1

    @pytest.mark.parametrize("lang", ["deu", "fr_FR", "es", "ind"])
    def test_strict_server(self, sherpa, post, lang):
        response = post(lang=lang, options={"strict_language": True})
        assert response.status_code == 422
        assert "-supertonic instead" in response.json()["detail"]
        sherpa.OfflineTts.assert_not_called()

    def test_missing_model_is_a_fault_of_the_server(self, tmp_path, sherpa, post):
        response = post(lang="kor")
        assert response.status_code == 500
        assert "downloads are off" in response.json()["detail"]
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize("results, status", [
        ([_audio(), _audio()], 200),
        ([_audio([])], 422),
        ([_audio([]), _audio([])], 422),
        ([_audio([]), _audio()], 422),
        ([_audio(), _audio([1e-5] * 100)], 422),
        ([_audio(), _audio([], 0)], 422),
        ([_audio(), _audio([float("nan")])], 500),
        ([_audio(), _audio([0.5], 0)], 500),
        ([_audio(), _audio(sample_rate=22050)], 500),
    ])
    def test_status_tells_unspeakable_text_from_a_fault(self, tmp_path, sherpa, post, results, status):
        _stage(_default_dir(tmp_path, "kor"), "kor")
        sherpa.OfflineTts.return_value.generate.side_effect = results
        response = post(" ".join(["One.", "Two."][:len(results)]), lang="kor")
        assert response.status_code == status
        assert (response.headers["content-type"] == "audio/wav") is (status == 200)

    @pytest.mark.parametrize("lang, letters", [("zho", "你好"), ("eng-supertonic", "Helo")])
    def test_text_in_unknown_letters(self, tmp_path, sherpa, post, lang, letters):
        _stage_letters(_stage(_default_dir(tmp_path, lang), lang), lang, letters)
        assert post(f"{letters}.", lang=lang).status_code == 200
        sherpa.OfflineTts.return_value.generate.reset_mock()
        response = post("გამა.", lang=lang)
        assert response.status_code == 422
        assert "გამა." in response.json()["detail"]
        sherpa.OfflineTts.return_value.generate.assert_not_called()

    @pytest.mark.parametrize("lang", ["eng", "eng-kitten"])
    def test_missing_words(self, tmp_path, post, lang):
        _stage(_default_dir(tmp_path, lang), lang)
        _stage_english(tmp_path / "models")
        assert "X-Sherox-Missing-Words" not in post(lang=lang).headers
        response = post("Hello Zürich, Sherox!", lang=lang)
        assert response.status_code == 200
        assert response.headers["X-Sherox-Missing-Words"] == "Z%C3%BCrich,Sherox"
        assert len(post("hello " + " ".join(f"x{i}" for i in range(999)), lang=lang)
                   .headers["X-Sherox-Missing-Words"].split(",")) == 50
        assert post("Sherox!", lang=lang).status_code == 422

    def test_own_words(self, tmp_path, post):
        (tmp_path / "words.txt").write_text("Sherox || h")
        for voice in ("eng", "kor"):        # the words are for the English voices only
            _stage(_default_dir(tmp_path, voice), voice)
        _stage_english(tmp_path / "models")
        for voice in ("eng", "kor"):
            response = post("Sherox", lang=voice, options={"lexicon": str(tmp_path / "words.txt")})
            assert response.status_code == 200
            assert "X-Sherox-Missing-Words" not in response.headers


# ── CLI ───────────────────────────────────────────────────────────────────────

class TestMain:
    def test_options(self, tmp_path):
        words = tmp_path / "words.txt"
        words.touch()
        with patch("sys.argv", ["sherox.tts_server", "--no-download", "--strict-lang",
                                "--lexicon", str(words)]), \
             patch.object(tts_srv.uvicorn, "run") as run:
            tts_srv.main()
        cache = run.call_args.args[0].state.tts_cache
        assert (cache.no_download, cache.strict_language, cache.lexicon) == (True, True, str(words))

    def test_missing_dictionary_is_an_error_at_the_start(self, tmp_path):
        with patch("sys.argv", ["sherox.tts_server", "--lexicon", str(tmp_path / "words.txt")]), \
             patch.object(tts_srv.uvicorn, "run") as run, pytest.raises(SystemExit) as exit_info:
            tts_srv.main()
        assert exit_info.value.code == 1
        run.assert_not_called()


class TestParseServerArgs:
    def test_defaults(self):
        with patch("sys.argv", ["sherox.tts_server"]):
            args = tts_srv.parse_server_args()
        assert args.host == "0.0.0.0"
        assert args.port == 8100
        assert args.threads == 1

    def test_custom_port_and_threads(self):
        with patch("sys.argv", ["sherox.tts_server", "--port", "9000", "--threads", "4"]):
            args = tts_srv.parse_server_args()
        assert args.port == 9000
        assert args.threads == 4
