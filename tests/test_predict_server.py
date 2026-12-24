"""Tests for sherox.predict_server — FastAPI prediction API with real bundles."""
import io
import json
import sys
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("fastapi", reason="fastapi not installed (pip install 'sherox[server]')")
pytest.importorskip("httpx", reason="httpx not installed (pip install httpx)")

from fastapi.testclient import TestClient  # noqa: E402

import sherox.predict_server as srv  # noqa: E402
from sherox.bundle import OnnxBundle  # noqa: E402
from sherox.hub import HubSource  # noqa: E402
from tests.test_predict import (  # noqa: E402, F401  some are fixtures
    COLUMNS,
    X_TEST,
    classifier,
    clf_dir,
    edit_manifest,
    reg_dir,
    regressor,
)
from tests.test_predict_audio import (  # noqa: E402, F401  some are fixtures
    RATE,
    bundle_dir,
    flac_without_length,
    model,
    smile,
    voice,
)


def make_client(path, source=None):
    return TestClient(srv._create_app(OnnxBundle(path), source))


def wav_bytes(samples, rate=RATE, **kwargs):
    buf = io.BytesIO()
    sf.write(buf, samples, rate, format="WAV", **kwargs)
    return buf.getvalue()


def upload(client, data, name="a.wav"):
    return client.post("/predict/audio", files={"file": (name, data, "audio/wav")})


class TestFeatures:
    def test_same_as_library(self, clf_dir):  # noqa: F811
        response = make_client(clf_dir).post(
            "/predict", json={"columns": COLUMNS[::-1], "rows": X_TEST[:, ::-1].tolist()}
        )
        assert response.status_code == 200
        doc = response.json()
        expected = OnnxBundle(clf_dir).predict(X_TEST, COLUMNS)
        assert [p["prediction"] for p in doc["predictions"]] == expected.predictions
        np.testing.assert_array_equal(
            [[p["probabilities"][c] for c in doc["classes"]] for p in doc["predictions"]],
            expected.probabilities.astype(float),
        )

    def test_regression_and_integers(self, reg_dir):  # noqa: F811
        doc = make_client(reg_dir).post(
            "/predict", json={"columns": COLUMNS, "rows": [[1, 2, 3, 4.5]]}
        ).json()
        expected = OnnxBundle(reg_dir).predict([1, 2, 3, 4.5], COLUMNS)
        assert [p["prediction"] for p in doc["predictions"]] == expected.predictions

    def test_null_is_a_missing_value(self, clf_dir):  # noqa: F811
        body = {"columns": COLUMNS, "rows": [[None, 1, 2, 3]]}
        doc = make_client(clf_dir).post("/predict", json=body).json()
        expected = OnnxBundle(clf_dir).predict([np.nan, 1, 2, 3], COLUMNS)
        assert doc["predictions"][0]["prediction"] == expected.predictions[0]
        edit_manifest(clf_dir, lambda m: m["preprocessing"].update(nan="reject"))
        response = make_client(clf_dir).post("/predict", json=body)
        assert response.status_code == 422 and "non-finite" in response.json()["detail"]

    @pytest.mark.parametrize("body", [
        {}, {"columns": COLUMNS}, {"columns": COLUMNS, "rows": []},
        {"columns": COLUMNS, "rows": [[1, 2, 3]]},
        {"columns": COLUMNS, "rows": [[1, 2, 3, 4], [1, 2]]},
        {"columns": COLUMNS[:3], "rows": [[1, 2, 3]]},
        {"columns": COLUMNS, "rows": [[1, 2, 3, "4"]]},
        {"columns": COLUMNS, "rows": [[1, 2, 3, True]]},
        {"columns": COLUMNS, "rows": [[1, 2, 3, 1e300]]},
    ])
    def test_invalid_body_is_422(self, clf_dir, body):  # noqa: F811
        assert make_client(clf_dir).post("/predict", json=body).status_code == 422

    def test_source(self, clf_dir):  # noqa: F811
        client = make_client(clf_dir, HubSource("user/model", "0" * 40, "mit"))
        doc = client.post("/predict", json={"columns": COLUMNS, "rows": [[1, 2, 3, 4]]}).json()
        assert doc["source"] == {"hf_repo": "user/model", "revision": "0" * 40, "license": "mit"}


class TestAudio:
    def test_same_as_native_model(self, bundle_dir, model, smile):  # noqa: F811
        audio = voice(180, seed=50)
        response = upload(make_client(bundle_dir), wav_bytes(audio, subtype="FLOAT"))
        assert response.status_code == 200
        doc = response.json()
        prediction = doc["predictions"][0]
        assert prediction["file"] == "a.wav"
        np.testing.assert_allclose(
            [prediction["probabilities"][c] for c in doc["classes"]],
            model.predict_proba(smile(audio, RATE).reshape(1, -1))[0], atol=1e-5,
        )

    @pytest.mark.parametrize("data, message", [
        (b"not audio", "Could not read audio 'a.wav'"),
        (b"", "Could not read audio 'a.wav'"),
        (wav_bytes(np.zeros(8000), 8000), "got 8000 Hz"),
        (wav_bytes(np.zeros((16000, 2))), "expected mono"),
        (wav_bytes(np.zeros(100)), "too short"),
        (flac_without_length(), "does not state its length"),
        (wav_bytes(np.full(16000, np.nan), subtype="FLOAT"), "non-finite"),
    ])
    def test_unusable_audio_is_422(self, bundle_dir, data, message):  # noqa: F811
        response = upload(make_client(bundle_dir), data)
        assert response.status_code == 422
        assert message in response.json()["detail"]

    def test_unsupported_extractor_is_501(self, clf_dir):  # noqa: F811
        client = make_client(clf_dir)
        response = upload(client, wav_bytes(np.zeros(16000)))
        assert response.status_code == 501
        assert "does not support audio input" in response.json()["detail"]
        assert client.get("/health").json()["inputs"] == ["features"]


class TestServer:
    def test_health(self, bundle_dir):  # noqa: F811
        health = make_client(bundle_dir).get("/health").json()
        assert health["status"] == "ok"
        assert health["task"] == "classification"
        assert health["classes"] == ["neutral", "anger", "fear"]
        assert health["inputs"] == ["features", "audio"]

    def test_main_starts_uvicorn(self, clf_dir):  # noqa: F811
        argv = ["sherox.predict_server", "--model-dir", str(clf_dir), "--port", "9999"]
        with patch.object(sys, "argv", argv), patch.object(srv.uvicorn, "run") as run:
            srv.main()
        assert run.call_args.kwargs["port"] == 9999

    def test_invalid_bundle_stops_the_start(self, tmp_path, capsys):
        (tmp_path / "manifest.json").write_text(json.dumps({"bundle_version": "1.0"}))
        argv = ["sherox.predict_server", "--model-dir", str(tmp_path)]
        with patch.object(sys, "argv", argv), patch.object(srv.uvicorn, "run") as run:
            with pytest.raises(SystemExit) as exc:
                srv.main()
        assert exc.value.code == 1
        run.assert_not_called()
        assert "pickle" in capsys.readouterr().err
