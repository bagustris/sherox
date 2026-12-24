"""ONNX bundles from Hugging Face model repositories (sherox.predict).

Only the files that the bundle's manifest names are downloaded, from a commit
given in full: branches and tags can move, a commit cannot.  Nothing from the
repository is executed or unpickled.  Verified bundles are kept in the shared
sherox model cache, so later runs work offline.
"""
import http.client
import json
import os
import re
import secrets
import shutil
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import quote

from . import ConfigError, ModelNotFoundError, model_cache
from .bundle import artifact_names, verify_files
from .utils import download_file as _download_file

_CACHE_NAME = "hf-bundles"
_SOURCE_FILE = ".sherox-source.json"
_COMMIT = re.compile(r"[0-9a-f]{40}")
_REPO_PART = r"[A-Za-z0-9_][A-Za-z0-9_.-]*"
_REPO = re.compile(f"{_REPO_PART}/{_REPO_PART}")
_API_TIMEOUT = 30       # seconds


@dataclass(frozen=True)
class HubSource:
    """Where a bundle came from; ``license`` is empty if the repository states none."""

    repo: str
    revision: str
    license: str = ""


def _endpoint() -> str:
    return os.environ.get("HF_ENDPOINT", "").rstrip("/") or "https://huggingface.co"


def _model_info(repo: str, revision: str) -> dict:
    url = f"{_endpoint()}/api/models/{repo}/revision/{quote(revision, safe='')}"
    try:
        with urllib.request.urlopen(url, timeout=_API_TIMEOUT) as response:
            info = json.load(response)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 404):
            raise ModelNotFoundError(
                f"Hugging Face has no public model repository '{repo}' with revision "
                f"'{revision}'. Download a private or gated one with "
                f"'hf download {repo} --local-dir <dir>' and use --model-dir <dir>."
            ) from exc
        raise ConfigError(f"Hugging Face request failed: {exc}") from exc
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise ConfigError(f"Could not reach Hugging Face: {exc}") from exc
    if not isinstance(info, dict) or not _COMMIT.fullmatch(str(info.get("sha"))):
        raise ConfigError(f"Unexpected response from Hugging Face for '{repo}'")
    return info


def _license(info: dict) -> str:
    card = info.get("cardData")
    card = card if isinstance(card, dict) else {}
    value = card.get("license")
    if value == "other":        # the card names a custom license separately
        value = card.get("license_name") or value
    return ", ".join(map(str, value)) if isinstance(value, list) else str(value or "")


def fetch_bundle(repo: str, revision: str) -> tuple[Path, HubSource]:
    """Return the local directory of a bundle, downloading it on first use.

    ``revision`` must be a full commit hash.  For anything else the error names
    the commit it currently stands for.
    """
    if not _REPO.fullmatch(repo) or ".." in repo:
        raise ConfigError(f"Invalid Hugging Face repository '{repo}' (expected <user>/<name>)")
    if not _COMMIT.fullmatch(revision):
        commit = _model_info(repo, revision or "main")["sha"]
        raise ConfigError(
            ("No revision given" if not revision else f"Revision '{revision}' is not a commit")
            + ". Pin the model with a full commit hash, so that it cannot change; "
            f"currently: --revision {commit}"
        )
    target = model_cache.cache_root() / _CACHE_NAME / repo.replace("/", "--") / revision
    try:
        if not target.is_dir():
            _download(repo, revision, target)
        source = HubSource(**json.loads((target / _SOURCE_FILE).read_text(encoding="utf-8")))
    except (FileNotFoundError, ValueError, TypeError) as exc:
        raise ConfigError(
            f"Damaged bundle in the cache, delete {target} to download it again: {exc}"
        ) from exc
    except OSError as exc:
        raise ConfigError(
            f"Could not use the model cache {model_cache.cache_root()}: {exc}. "
            "Set SHEROX_CACHE_DIR to use another directory."
        ) from exc
    return target, source


def _download(repo: str, revision: str, target: Path) -> None:
    """Download into a temp directory that is renamed to ``target`` once verified."""
    info = _model_info(repo, revision)
    if info["sha"] != revision:
        raise ConfigError(f"Hugging Face returned commit {info['sha']} instead of {revision}")
    if "manifest.json" not in {
        s.get("rfilename") for s in info.get("siblings") or [] if isinstance(s, dict)
    }:
        raise ModelNotFoundError(f"'{repo}' is not a bundle (no manifest.json at the top level)")
    # Not mkdtemp: its private permissions would lock others out of a shared cache.
    tmp = target.with_name(f".{revision}.{secrets.token_hex(8)}.part")
    tmp.mkdir(parents=True)

    def get(name: str) -> None:
        (tmp / name).parent.mkdir(parents=True, exist_ok=True)
        url = f"{_endpoint()}/{repo}/resolve/{revision}/{quote(name)}"
        _download_file(url, tmp / name, to_stderr=True)

    try:
        get("manifest.json")
        for name in artifact_names((tmp / "manifest.json").read_bytes()):
            get(name)
        verify_files(tmp)
        source = HubSource(repo, revision, _license(info))
        (tmp / _SOURCE_FILE).write_text(json.dumps(asdict(source)), encoding="utf-8")
        try:
            tmp.rename(target)
        except OSError:
            if not target.is_dir():      # not a lost race with another process
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
