"""Check sherox.predict with bundles from export_nkululeko.py.

Runs in an environment without Nkululeko and its training frameworks:

    BUNDLES=bundles/ pytest interop/test_nkululeko.py

Not a part of the test suite in tests/, which needs no other project.
"""
import csv
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

BUNDLES = Path(os.environ["BUNDLES"]).resolve()
FEATURE_CASES = sorted(p.parent for p in BUNDLES.glob("features/*/expected.csv"))
AUDIO_CASES = sorted(p.parent for p in BUNDLES.glob("audio/*/expected.csv"))
assert FEATURE_CASES and AUDIO_CASES, f"No bundles in {BUNDLES}"


def predict(*args) -> dict:
    result = subprocess.run(
        [sys.executable, "-m", "sherox.predict", *map(str, args)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def check(case: Path, document: dict) -> None:
    """Compare predictions with those that Nkululeko recorded."""
    with open(case / "expected.csv", encoding="utf-8") as f:
        expected = list(csv.DictReader(f))
    # what the exporter promises, relative to the larger values
    atol = json.loads((case / "bundle" / "manifest.json").read_text())["tolerance"]["atol"]
    rows = document["predictions"]
    assert len(rows) == len(expected) > 1
    assert len({row["predicted"] for row in expected}) > 1, "the reference is constant"
    for row, reference in zip(rows, expected):
        prediction = reference.pop("predicted")
        if document["task"] == "regression":
            assert row["prediction"] == pytest.approx(float(prediction), abs=atol, rel=atol)
        else:
            assert row["prediction"] == prediction
        if "file" in reference:
            assert row["file"] == reference.pop("file")
        if document["task"] == "classification":
            assert row["probabilities"] == pytest.approx(
                {label: float(p) for label, p in reference.items()}, abs=atol)
            assert math.isclose(sum(row["probabilities"].values()), 1, abs_tol=1e-3)


@pytest.mark.parametrize("name", ["nkululeko", "sklearn", "torch", "xgboost", "skl2onnx"])
def test_environment_has_no_training_framework(name):
    assert importlib.util.find_spec(name) is None


@pytest.mark.parametrize("case", FEATURE_CASES, ids=lambda case: case.name)
def test_features(case):
    check(case, predict("--model-dir", case / "bundle", "--features", case / "features.csv"))


@pytest.mark.parametrize("case", AUDIO_CASES, ids=lambda case: case.name)
def test_audio(case):
    with open(case / "expected.csv", encoding="utf-8") as f:
        files = [row["file"] for row in csv.DictReader(f)]
    check(case, predict("--model-dir", case / "bundle", "--audio", *files))
