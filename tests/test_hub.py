"""Tests for ONNX bundles from Hugging Face (sherox.hub).

A local HTTP server plays the part of Hugging Face, so the real requests,
redirects and downloads run without network access.
"""
import http.server
import json
import os
import sys
import threading
from unittest.mock import patch
from urllib.parse import unquote

import numpy as np
import pytest

from sherox import ConfigError, ModelNotFoundError, model_cache
from sherox.bundle import OnnxBundle
from sherox.hub import HubSource, fetch_bundle
from sherox.predict import main
from tests.test_predict import (  # noqa: F401  classifier and clf_dir are fixtures
    COLUMNS,
    X_TEST,
    classifier,
    clf_dir,
    edit_manifest,
)

COMMIT = "0123456789abcdef0123456789abcdef01234567"
REPO = "user/model"


class FakeHub:
    """Serves one repository from a directory and records the requested paths."""

    def __init__(self, root):
        self.root = root
        self.card = {"license": "cc-by-4.0"}
        self.requests = []
        self.corrupt = ""       # name of a file to damage in transit
        hub = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                hub.requests.append(self.path)
                hub.respond(self)

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def respond(self, handler):
        path = unquote(handler.path)
        api = f"/api/models/{REPO}/revision/"
        files = f"/{REPO}/resolve/{COMMIT}/"
        if path in (api + "main", api + COMMIT, api + "v1.0"):
            names = [str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file()]
            info = {"sha": COMMIT, "siblings": [{"rfilename": n} for n in names]}
            if self.card is not None:
                info["cardData"] = self.card
            return self.send(handler, 200, json.dumps(info).encode())
        if path.startswith(files) and path.endswith(".onnx"):    # large files are redirected
            handler.send_response(302)
            handler.send_header("Location", f"{self.url}/cdn/{path[len(files):]}")
            handler.send_header("Content-Length", "0")
            return handler.end_headers()
        for prefix in (files, "/cdn/"):
            if path.startswith(prefix):
                name = path[len(prefix):]
                data = (self.root / name).read_bytes()
                if name == self.corrupt:
                    data = data[:-1] + bytes([data[-1] ^ 1])
                return self.send(handler, 200, data)
        return self.send(handler, 401, b'{"error": "Invalid username or password."}')

    @staticmethod
    def send(handler, status, data):
        handler.send_response(status)
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)


@pytest.fixture
def hub(clf_dir, monkeypatch):  # noqa: F811
    (clf_dir / "README.md").write_text("card")
    (clf_dir / "evil.py").write_text("raise SystemExit")
    hub = FakeHub(clf_dir)
    thread = threading.Thread(target=hub.server.serve_forever, args=(0.05,), daemon=True)
    thread.start()
    monkeypatch.setenv("HF_ENDPOINT", hub.url + "/")
    yield hub
    hub.server.shutdown()
    hub.server.server_close()


def cached_files():
    return sorted(
        str(p.relative_to(model_cache.cache_root()))
        for p in model_cache.cache_root().rglob("*") if p.is_file()
    )


class TestFetch:
    def test_downloads_only_the_bundle(self, hub, clf_dir):  # noqa: F811
        path, source = fetch_bundle(REPO, COMMIT)
        assert source == HubSource(REPO, COMMIT, "cc-by-4.0")
        assert sorted(p.name for p in path.iterdir()) == [
            ".sherox-source.json", "feature_schema.json", "manifest.json", "model.onnx",
        ]
        expected = OnnxBundle(clf_dir).predict(X_TEST, COLUMNS)
        actual = OnnxBundle(path).predict(X_TEST, COLUMNS)
        np.testing.assert_array_equal(actual.probabilities, expected.probabilities)

    def test_second_use_is_offline(self, hub, monkeypatch):
        first = fetch_bundle(REPO, COMMIT)
        monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:9")
        assert fetch_bundle(REPO, COMMIT) == first

    @pytest.mark.parametrize("revision", ["", "main", "v1.0"])
    def test_moving_revision_is_an_error(self, hub, revision):
        with pytest.raises(ConfigError, match=f"--revision {COMMIT}"):
            fetch_bundle(REPO, revision)
        assert cached_files() == []

    @pytest.mark.parametrize("name", ["model.onnx", "feature_schema.json"])
    def test_damaged_download_is_not_cached(self, hub, name):
        hub.corrupt = name
        with pytest.raises(ConfigError, match=f"Checksum mismatch for '{name}'"):
            fetch_bundle(REPO, COMMIT)
        assert cached_files() == []
        hub.corrupt = ""
        fetch_bundle(REPO, COMMIT)

    def test_file_changed_in_the_cache(self, hub):
        path, _ = fetch_bundle(REPO, COMMIT)
        (path / "model.onnx").write_bytes(b"other")
        with pytest.raises(ConfigError, match="Checksum mismatch"):
            OnnxBundle(fetch_bundle(REPO, COMMIT)[0])

    def test_pickle_bundle_is_refused_before_download(self, hub, clf_dir):  # noqa: F811
        edit_manifest(clf_dir, lambda m: m.update(bundle_version="1.0"))
        with pytest.raises(ConfigError, match="pickle"):
            fetch_bundle(REPO, COMMIT)
        assert not any("model" in r.rsplit("/", 1)[-1] for r in hub.requests)

    @pytest.mark.parametrize("name", ["../model.onnx", "/etc/passwd", "a\\b.onnx", "C:/x.onnx"])
    def test_unsafe_artifact_name(self, hub, clf_dir, name):  # noqa: F811
        edit_manifest(clf_dir, lambda m: m["artifacts"].update(model=name))
        with pytest.raises(ConfigError, match="unsafe artifact path"):
            fetch_bundle(REPO, COMMIT)
        assert cached_files() == []

    def test_artifact_in_a_subfolder(self, hub, clf_dir):  # noqa: F811
        def move(manifest):
            manifest["artifacts"]["model"] = "onnx files/model 1.onnx"
            manifest["checksums"]["onnx files/model 1.onnx"] = manifest["checksums"]["model.onnx"]

        (clf_dir / "onnx files").mkdir()
        (clf_dir / "model.onnx").rename(clf_dir / "onnx files" / "model 1.onnx")
        edit_manifest(clf_dir, move)
        OnnxBundle(fetch_bundle(REPO, COMMIT)[0])

    def test_repository_without_manifest(self, hub, clf_dir):  # noqa: F811
        (clf_dir / "manifest.json").unlink()
        with pytest.raises(ModelNotFoundError, match="not a bundle"):
            fetch_bundle(REPO, COMMIT)

    @pytest.mark.parametrize("repo, revision", [
        ("user/private", COMMIT), (REPO, "f" * 40), ("user/private", "main"),
    ])
    def test_unknown_or_private(self, hub, repo, revision):
        with pytest.raises(ModelNotFoundError, match="hf download"):
            fetch_bundle(repo, revision)

    @pytest.mark.parametrize("repo", ["model", "a/b/c", "../x", "a/..", "a/b?x=1", "/a", ""])
    def test_invalid_repository_name(self, hub, repo):
        with pytest.raises(ConfigError, match="Invalid Hugging Face repository"):
            fetch_bundle(repo, COMMIT)
        assert hub.requests == []

    def test_no_connection(self, monkeypatch):
        monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:9")
        with pytest.raises(ConfigError, match="Could not reach Hugging Face"):
            fetch_bundle(REPO, COMMIT)

    @pytest.mark.parametrize("card, expected", [
        (None, ""), ({}, ""), ({"license": ["mit", "apache-2.0"]}, "mit, apache-2.0"),
        ({"license": "other", "license_name": "audeering"}, "audeering"),
        ({"license": "other"}, "other"),
    ])
    def test_license(self, hub, card, expected):
        hub.card = card
        assert fetch_bundle(REPO, COMMIT)[1].license == expected

    def test_cache_that_cannot_be_written(self, hub, tmp_path, monkeypatch):
        (tmp_path / "file").write_text("")
        monkeypatch.setenv("SHEROX_CACHE_DIR", str(tmp_path / "file" / "cache"))
        with pytest.raises(ConfigError, match="Could not use the model cache.*SHEROX_CACHE_DIR"):
            fetch_bundle(REPO, COMMIT)

    def test_unreadable_cache_is_not_called_damaged(self, hub):
        fetch_bundle(REPO, COMMIT)
        with patch("sherox.hub.Path.read_text", side_effect=PermissionError("denied")):
            with pytest.raises(ConfigError, match="Could not use the model cache"):
                fetch_bundle(REPO, COMMIT)

    def test_damaged_cache_entry(self, hub):
        path, _ = fetch_bundle(REPO, COMMIT)
        (path / ".sherox-source.json").unlink()
        with pytest.raises(ConfigError, match="Damaged bundle"):
            fetch_bundle(REPO, COMMIT)

    @pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
    def test_cache_is_readable_for_others(self, hub):
        old = os.umask(0o022)
        try:
            path, _ = fetch_bundle(REPO, COMMIT)
        finally:
            os.umask(old)
        assert path.stat().st_mode & 0o777 == 0o755
        assert all(p.stat().st_mode & 0o777 == 0o644 for p in path.iterdir())

    def test_concurrent_downloads(self, hub):
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda _: fetch_bundle(REPO, COMMIT), range(4)))
        assert len({str(path) for path, _ in results}) == 1
        assert not any(".part" in name for name in cached_files())


class TestCli:
    def run(self, *args):
        with patch.object(sys, "argv", ["sherox.predict", *map(str, args)]):
            main()

    @pytest.fixture
    def features(self, tmp_path):
        path = tmp_path / "f.csv"
        np.savetxt(path, X_TEST, delimiter=",", header=",".join(COLUMNS), comments="")
        return path

    def test_source_is_in_the_output(self, hub, features, capsys):
        self.run("--hf-repo", REPO, "--revision", COMMIT, "--features", features)
        out, err = capsys.readouterr()
        doc = json.loads(out)       # download progress must not be on stdout
        assert doc["source"] == {"hf_repo": REPO, "revision": COMMIT, "license": "cc-by-4.0"}
        assert "license 'cc-by-4.0'" in err

    def test_missing_license_is_reported(self, hub, features, capsys):
        hub.card = None
        self.run("--hf-repo", REPO, "--revision", COMMIT, "--features", features)
        out, err = capsys.readouterr()
        assert json.loads(out)["source"]["license"] is None
        assert "does not state a license" in err

    def test_failure_exits_1(self, hub, features, capsys):
        with pytest.raises(SystemExit) as exc:
            self.run("--hf-repo", REPO, "--features", features)
        assert exc.value.code == 1
        assert capsys.readouterr().out == ""
