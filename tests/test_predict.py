"""Tests for ONNX bundle inference (sherox.bundle, sherox.predict).

Models are really trained, exported and run with onnxruntime; nothing is mocked
except execution providers this machine may not have.
"""
import hashlib
import json
import subprocess
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from sherox import ConfigError, ModelNotFoundError
from sherox.bundle import OnnxBundle, load_spec
from sherox.predict import main

pytest.importorskip("onnxruntime")
pytest.importorskip("sklearn")
pytest.importorskip("skl2onnx")

COLUMNS = ["f0", "loudness", "jitter", "hnr"]
CLASSES = [(2, "neutral"), (5, "anger"), (9, "fear")]   # non-contiguous ids
RNG = np.random.default_rng(0)
_SCALES = np.array([100.0, 1.0, 0.01, 10.0])            # scaling matters
X_TRAIN = RNG.normal(size=(150, 4)) * _SCALES + 5 * _SCALES
X_TEST = RNG.normal(size=(40, 4)) * _SCALES + 5 * _SCALES
_Z = X_TRAIN / _SCALES - 5
Y_CLASS = np.array([2, 5, 9])[np.digitize(_Z[:, 0] + _Z[:, 1], [-0.6, 0.6])]
Y_REG = _Z @ np.array([0.5, -1.0, 2.0, 0.1])


def _pipeline(estimator):
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # Same order as Nkululeko's native inference: scale, then replace NaN by 0.
    return make_pipeline(
        StandardScaler(), SimpleImputer(strategy="constant", fill_value=0.0), estimator
    )


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_bundle(path, model, *, task, outputs, prediction, zipmap=False,
                 dtype="float32", batch=None):
    """Export a fitted sklearn pipeline as a bundle and return its directory."""
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import DoubleTensorType, FloatTensorType

    path.mkdir(parents=True, exist_ok=True)
    tensor = {"float32": FloatTensorType, "float64": DoubleTensorType}[dtype]
    options = None
    if task == "classification":
        options = {id(model): {"zipmap": zipmap}}
    graph = to_onnx(
        model, initial_types=[("input", tensor([batch, len(COLUMNS)]))],
        options=options, target_opset={"": 17, "ai.onnx.ml": 3},
    )
    (path / "model.onnx").write_bytes(graph.SerializeToString())
    (path / "feature_schema.json").write_text(
        json.dumps({"columns": COLUMNS, "num_features": len(COLUMNS)})
    )
    manifest = {
        "bundle_version": "2.0",
        "format": "onnx",
        "task": task,
        "target": "emotion",
        "model_type": "test",
        "artifacts": {"model": "model.onnx", "feature_schema": "feature_schema.json"},
        "checksums": {n: _sha(path / n) for n in ("model.onnx", "feature_schema.json")},
        "features": {"type": ["os"], "scale": "standard"},
        "onnx": {
            "opset": {"": 17, "ai.onnx.ml": 3},
            "input": {"name": "input", "dtype": dtype, "shape": [batch, len(COLUMNS)]},
            "outputs": outputs,
        },
        "prediction": prediction,
        "preprocessing": {
            "input_stage": "raw", "embedded": ["standard", "impute_zero"],
            "external": [], "nan": "graph",
        },
    }
    if task == "classification":
        manifest["classes"] = [{"id": i, "label": name} for i, name in CLASSES]
        manifest["labels"] = ["anger", "fear", "neutral"]   # informational, other order
    (path / "manifest.json").write_text(json.dumps(manifest))
    return path


def _out(name, role, kind="tensor", dtype="float32"):
    return {"name": name, "role": role, "kind": kind, "dtype": dtype}


LABEL = _out("label", "label", dtype="int64")
PROBA = _out("probabilities", "probabilities")
ARGMAX = {"source": "argmax", "output": "probabilities"}
BY_LABEL = {"source": "label", "output": "label"}


@pytest.fixture(scope="module")
def classifier():
    from sklearn.linear_model import LogisticRegression

    return _pipeline(LogisticRegression()).fit(X_TRAIN, Y_CLASS)


@pytest.fixture(scope="module")
def regressor():
    from sklearn.svm import SVR

    return _pipeline(SVR()).fit(X_TRAIN, Y_REG)


@pytest.fixture
def clf_dir(tmp_path, classifier):
    return write_bundle(tmp_path / "clf", classifier, task="classification",
                        outputs=[LABEL, PROBA], prediction=ARGMAX)


@pytest.fixture
def reg_dir(tmp_path, regressor):
    return write_bundle(tmp_path / "reg", regressor, task="regression",
                        outputs=[_out("variable", "value")],
                        prediction={"source": "value", "output": "variable"})


def edit_manifest(path, change):
    manifest = json.loads((path / "manifest.json").read_text())
    change(manifest)
    (path / "manifest.json").write_text(json.dumps(manifest))


def native_labels(model, x):
    names = dict(CLASSES)
    return [names[int(c)] for c in model.classes_[model.predict_proba(x).argmax(axis=1)]]


class TestParity:
    @pytest.mark.parametrize("zipmap", [False, True])
    @pytest.mark.parametrize("prediction", [ARGMAX, BY_LABEL])
    def test_classifier(self, tmp_path, classifier, zipmap, prediction):
        name = "output_probability" if zipmap else "probabilities"
        label = "output_label" if zipmap else "label"
        path = write_bundle(
            tmp_path / "b", classifier, task="classification", zipmap=zipmap,
            outputs=[_out(label, "label", dtype="int64"),
                     _out(name, "probabilities", "zipmap" if zipmap else "tensor")],
            prediction={"source": prediction["source"],
                        "output": name if prediction is ARGMAX else label},
        )
        result = OnnxBundle(path).predict(X_TEST, COLUMNS)
        assert result.classes == ("neutral", "anger", "fear")
        assert result.predictions == native_labels(classifier, X_TEST)
        assert len(set(result.predictions)) == 3
        np.testing.assert_allclose(
            result.probabilities, classifier.predict_proba(X_TEST), atol=1e-5
        )

    def test_regressor(self, reg_dir, regressor):
        result = OnnxBundle(reg_dir).predict(X_TEST, COLUMNS)
        np.testing.assert_allclose(result.predictions, regressor.predict(X_TEST), atol=1e-4)
        assert result.probabilities is None and result.classes == ()

    def test_float64_graph(self, tmp_path):
        from sklearn.linear_model import LinearRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        # No imputer: onnxruntime does not implement it for float64.
        model = make_pipeline(StandardScaler(), LinearRegression()).fit(X_TRAIN, Y_REG)
        path = write_bundle(
            tmp_path / "b", model, task="regression", dtype="float64",
            outputs=[_out("variable", "value", dtype="float64")],
            prediction={"source": "value", "output": "variable"},
        )
        result = OnnxBundle(path).predict(X_TEST, COLUMNS)
        np.testing.assert_allclose(result.predictions, model.predict(X_TEST), atol=1e-10)

    def test_scores_are_not_reported_as_probabilities(self, tmp_path):
        from sklearn.svm import SVC

        model = _pipeline(SVC()).fit(X_TRAIN, Y_CLASS)
        path = write_bundle(
            tmp_path / "b", model, task="classification",
            prediction=BY_LABEL,
            outputs=[LABEL, _out("probabilities", "scores")],
        )
        result = OnnxBundle(path).predict(X_TEST, COLUMNS)
        assert result.probabilities is None
        assert result.predictions == [dict(CLASSES)[int(c)] for c in model.predict(X_TEST)]
        np.testing.assert_allclose(result.scores, model.decision_function(X_TEST), atol=1e-4)

        # The exporter calls this output "probabilities"; declaring it so must fail.
        edit_manifest(path, lambda m: m["onnx"].update(outputs=[LABEL, PROBA]))
        with pytest.raises(ConfigError, match="not a distribution"):
            OnnxBundle(path).predict(X_TEST, COLUMNS)

    def test_string_class_ids(self, tmp_path):
        from sklearn.linear_model import LogisticRegression

        y = np.array([dict(CLASSES)[c] for c in Y_CLASS])
        model = _pipeline(LogisticRegression()).fit(X_TRAIN, y)
        path = write_bundle(
            tmp_path / "b", model, task="classification", prediction=BY_LABEL,
            outputs=[_out("label", "label", dtype="string"), PROBA],
        )
        edit_manifest(path, lambda m: m.update(
            classes=[{"id": c, "label": c.upper()} for c in model.classes_]))
        result = OnnxBundle(path).predict(X_TEST, COLUMNS)
        assert result.predictions == [c.upper() for c in model.predict(X_TEST)]

    def test_single_matches_batch(self, clf_dir):
        bundle = OnnxBundle(clf_dir)
        batch = bundle.predict(X_TEST, COLUMNS)
        for i, row in enumerate(X_TEST):
            single = bundle.predict(row, COLUMNS)
            assert single.predictions == [batch.predictions[i]]
            np.testing.assert_allclose(single.probabilities[0], batch.probabilities[i], atol=1e-6)

    def test_large_batch_is_chunked_in_order(self, reg_dir, regressor):
        x = np.tile(X_TEST, (60, 1))
        result = OnnxBundle(reg_dir).predict(x, COLUMNS)
        np.testing.assert_allclose(result.predictions, regressor.predict(x), atol=1e-4)

    def test_fixed_batch_of_one(self, tmp_path, regressor):
        path = write_bundle(
            tmp_path / "b", regressor, task="regression", batch=1,
            outputs=[_out("variable", "value")],
            prediction={"source": "value", "output": "variable"},
        )
        result = OnnxBundle(path).predict(X_TEST, COLUMNS)
        np.testing.assert_allclose(result.predictions, regressor.predict(X_TEST), atol=1e-4)

    def test_nan_goes_through_embedded_imputation(self, clf_dir, classifier):
        x = X_TEST.copy()
        x[::3, 1] = np.nan
        result = OnnxBundle(clf_dir).predict(x, COLUMNS)
        assert result.predictions == native_labels(classifier, x)
        np.testing.assert_allclose(
            result.probabilities, classifier.predict_proba(x), atol=1e-5
        )


class TestFeatures:
    def test_reordered_and_extra_columns(self, clf_dir):
        bundle = OnnxBundle(clf_dir)
        expected = bundle.predict(X_TEST, COLUMNS)
        shuffled = np.column_stack([X_TEST[:, [2, 0, 3, 1]], np.zeros(len(X_TEST))])
        result = bundle.predict(shuffled, ["jitter", "f0", "hnr", "loudness", "unused"])
        np.testing.assert_array_equal(result.probabilities, expected.probabilities)

    @pytest.mark.parametrize("rows,columns,message", [
        (X_TEST[:, :3], COLUMNS[:3], "1 of 4 required features are missing: hnr"),
        (X_TEST, ["f0", "f0", "jitter", "hnr"], "Duplicate feature columns: f0"),
        (X_TEST[:, :3], COLUMNS, "4 column names"),
        (np.empty((0, 4)), COLUMNS, "No feature rows"),
        ([["a", 1, 2, 3]], COLUMNS, "numeric"),
        ([[np.inf, 1, 2, 3]], COLUMNS, "non-finite value .inf. in feature 'f0', row 0"),
        ([[1, 2, 3, 4], [1, 1e300, 2, 3]], COLUMNS, "'loudness', row 1"),
    ])
    def test_rejected(self, clf_dir, rows, columns, message):
        with pytest.raises(ConfigError, match=message):
            OnnxBundle(clf_dir).predict(rows, columns)

    def test_nan_rejected_unless_graph_handles_it(self, clf_dir):
        edit_manifest(clf_dir, lambda m: m["preprocessing"].update(nan="reject"))
        with pytest.raises(ConfigError, match="non-finite value .nan."):
            OnnxBundle(clf_dir).predict([[1, np.nan, 2, 3]], COLUMNS)

    def test_integer_schema_names(self, reg_dir):
        schema = reg_dir / "feature_schema.json"
        schema.write_text(json.dumps({"columns": [0, 1, 2, 3], "num_features": 4}))
        edit_manifest(reg_dir, lambda m: m["checksums"].update(
            {"feature_schema.json": _sha(schema)}))
        assert load_spec(reg_dir).columns == ("0", "1", "2", "3")
        assert OnnxBundle(reg_dir).predict(X_TEST, range(4)).predictions


class TestManifest:
    @pytest.mark.parametrize("change,message", [
        (lambda m: m.update(bundle_version="1.0"), "native .pickle. bundle"),
        (lambda m: m.update(bundle_version="3.0"), "Unsupported bundle_version '3.0'"),
        (lambda m: m.pop("bundle_version"), "missing 'bundle_version'"),
        (lambda m: m.update(format="torch"), "'format'"),
        (lambda m: m.update(task="clustering"), "'task'"),
        (lambda m: m.pop("checksums"), "missing 'checksums'"),
        (lambda m: m["checksums"].update({"model.onnx": "0" * 64}), "Checksum mismatch"),
        (lambda m: m["artifacts"].update(model="../model.onnx"), "unsafe artifact path"),
        (lambda m: m["artifacts"].update(model="/etc/passwd"), "unsafe artifact path"),
        (lambda m: m["artifacts"].update(model="..\\model.onnx"), "unsafe artifact path"),
        (lambda m: m.pop("classes"), "missing 'classes'"),
        (lambda m: m["classes"].pop(), "shape"),
        (lambda m: m["classes"][0].update(id="2"), "all integers or all strings"),
        (lambda m: m["classes"][0].update(id=True), "must be of type int"),
        (lambda m: m["classes"][0].update(id=5), "must be unique"),
        (lambda m: m["onnx"]["input"].update(shape=[None, 5]), "does not match"),
        (lambda m: m["onnx"]["input"].update(shape=[8, 4]), "fixed batch size 8"),
        (lambda m: m["onnx"]["input"].update(shape=[1, 4]), "Graph input shape"),
        (lambda m: m["onnx"]["input"].update(name="x"), "Graph inputs"),
        (lambda m: m["onnx"]["input"].update(dtype="float64"), "Graph input is"),
        (lambda m: m["onnx"]["outputs"][1].update(name="p"), "not declared"),
        (lambda m: m["onnx"]["outputs"][0].update(name="p"), "not in the graph"),
        (lambda m: m["onnx"]["outputs"][1].update(kind="zipmap"), "Graph output"),
        (lambda m: m["onnx"]["outputs"][1].update(role="logits"), "'role'"),
        (lambda m: m["onnx"]["outputs"][1].update(role="label"), "dtype"),
        (lambda m: m["prediction"].update(output="label"), "has role 'label'"),
        (lambda m: m["prediction"].update(source="value"), "'source'"),
        (lambda m: m.pop("prediction"), "missing 'prediction'"),
        (lambda m: m["preprocessing"].update(external=["pca"]), "outside the ONNX graph"),
        (lambda m: m["preprocessing"].update(embedded=["impute_zero"]), "'standard' scaling"),
    ])
    def test_rejected(self, clf_dir, change, message):
        edit_manifest(clf_dir, change)
        with pytest.raises(ConfigError, match=message):
            OnnxBundle(clf_dir).predict(X_TEST, COLUMNS)

    def test_unknown_keys_and_minor_versions_are_accepted(self, clf_dir):
        edit_manifest(clf_dir, lambda m: m.update(
            bundle_version="2.7", tolerance={"atol": 1e-4}))
        assert OnnxBundle(clf_dir).predict(X_TEST, COLUMNS).predictions

    def test_undeclared_class_id(self, clf_dir):
        def change(m):
            m["classes"][0]["id"] = 77
            m["prediction"] = BY_LABEL
        edit_manifest(clf_dir, change)
        with pytest.raises(ConfigError, match="class id 2"):
            OnnxBundle(clf_dir).predict(X_TEST, COLUMNS)

    def test_zipmap_with_other_classes(self, tmp_path, classifier):
        path = write_bundle(
            tmp_path / "b", classifier, task="classification", zipmap=True,
            outputs=[_out("output_probability", "probabilities", "zipmap")],
            prediction={"source": "argmax", "output": "output_probability"},
        )
        edit_manifest(path, lambda m: m["classes"][0].update(id=77))
        with pytest.raises(ConfigError, match="exactly the declared classes"):
            OnnxBundle(path).predict(X_TEST, COLUMNS)

    def test_missing_files(self, clf_dir, tmp_path):
        with pytest.raises(ModelNotFoundError, match="no manifest.json"):
            OnnxBundle(tmp_path / "nowhere")
        (clf_dir / "model.onnx").unlink()
        with pytest.raises(ModelNotFoundError, match="artifact not found"):
            OnnxBundle(clf_dir)

    def test_malformed_json(self, clf_dir):
        (clf_dir / "manifest.json").write_text("{")
        with pytest.raises(ConfigError, match="not valid JSON"):
            OnnxBundle(clf_dir)

    def test_file_that_is_not_onnx(self, clf_dir):
        model = clf_dir / "model.onnx"
        model.write_bytes(b"not a model")
        edit_manifest(clf_dir, lambda m: m["checksums"].update({"model.onnx": _sha(model)}))
        with pytest.raises(ConfigError, match="could not load the bundle's graph"):
            OnnxBundle(clf_dir)

    @pytest.mark.parametrize("schema,message", [
        ({"columns": COLUMNS, "num_features": 5}, "num_features is 5"),
        ({"columns": ["a", "a"], "num_features": 2}, "duplicate columns"),
        ({"columns": [], "num_features": 0}, "no columns"),
    ])
    def test_bad_schema(self, clf_dir, schema, message):
        path = clf_dir / "feature_schema.json"
        path.write_text(json.dumps(schema))
        edit_manifest(clf_dir, lambda m: m["checksums"].update(
            {"feature_schema.json": _sha(path)}))
        with pytest.raises(ConfigError, match=message):
            load_spec(clf_dir)


class TestProvider:
    def test_unavailable_provider(self, clf_dir):
        with patch("onnxruntime.get_available_providers", return_value=["CPUExecutionProvider"]):
            with pytest.raises(ConfigError, match="no CUDAExecutionProvider"):
                OnnxBundle(clf_dir, device="cuda")

    def test_silent_cpu_fallback_is_an_error(self, clf_dir):
        session = MagicMock()
        session.get_providers.return_value = ["CPUExecutionProvider"]
        with (
            patch("onnxruntime.get_available_providers",
                  return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]),
            patch("onnxruntime.InferenceSession", return_value=session),
            pytest.raises(ConfigError, match="could not start CUDAExecutionProvider"),
        ):
            OnnxBundle(clf_dir, device="cuda")

    def test_missing_onnxruntime(self, clf_dir):
        with patch.dict(sys.modules, {"onnxruntime": None}):
            with pytest.raises(ConfigError, match=r"sherox\[predict\]"):
                OnnxBundle(clf_dir)


def write_csv(path, rows, header):
    lines = [",".join(header)] + [",".join(str(v) for v in row) for row in rows]
    path.write_text("\n".join(lines) + "\n")
    return path


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["sherox.predict", *map(str, args)])
    main()


class TestCli:
    def test_classification_to_stdout(self, clf_dir, classifier, tmp_path, monkeypatch, capsys):
        rows = [[f"{i}.wav", *map(repr, map(float, row[::-1])), "note"]
                for i, row in enumerate(X_TEST)]
        path = write_csv(tmp_path / "f.csv", rows, ["file", *COLUMNS[::-1], "comment"])
        run(monkeypatch, "--model-dir", clf_dir, "--features", path)
        out, err = capsys.readouterr()
        doc = json.loads(out)
        assert doc["schema_version"] == 1
        assert doc["classes"] == ["neutral", "anger", "fear"]
        assert doc["provider"] == "CPUExecutionProvider"
        assert [p["prediction"] for p in doc["predictions"]] == native_labels(classifier, X_TEST)
        first = doc["predictions"][0]
        assert first["file"] == "0.wav" and first["index"] == 0
        assert list(first["probabilities"]) == doc["classes"]
        assert "comment" in err

    def test_regression_to_file(self, reg_dir, regressor, tmp_path, monkeypatch, capsys):
        path = write_csv(tmp_path / "f.csv", X_TEST.tolist(), COLUMNS)
        out = tmp_path / "sub" / "p.json"
        run(monkeypatch, "--model-dir", reg_dir, "--features", path, "--output", out)
        assert capsys.readouterr().out == ""
        doc = json.loads(out.read_text())
        values = [p["prediction"] for p in doc["predictions"]]
        np.testing.assert_allclose(values, regressor.predict(X_TEST), atol=1e-4)
        assert "probabilities" not in doc["predictions"][0]

    def test_empty_cell_is_missing_value(self, clf_dir, classifier, tmp_path, monkeypatch, capsys):
        path = write_csv(tmp_path / "f.csv", [[500, "", 0.05, 50]], COLUMNS)
        run(monkeypatch, "--model-dir", clf_dir, "--features", path)
        doc = json.loads(capsys.readouterr().out)
        expected = native_labels(classifier, np.array([[500, np.nan, 0.05, 50]]))
        assert [p["prediction"] for p in doc["predictions"]] == expected

    def test_transformed_input_warns(self, clf_dir, tmp_path, monkeypatch, capsys):
        edit_manifest(clf_dir, lambda m: m["preprocessing"].update(input_stage="transformed"))
        path = write_csv(tmp_path / "f.csv", X_TEST.tolist(), COLUMNS)
        run(monkeypatch, "--model-dir", clf_dir, "--features", path)
        out, err = capsys.readouterr()
        assert json.loads(out)["input_stage"] == "transformed"
        assert "already preprocessed" in " ".join(err.split())

    def test_error_text_with_brackets_is_printed_in_full(
        self, clf_dir, tmp_path, monkeypatch, capsys
    ):
        path = write_csv(tmp_path / "f.csv", X_TEST.tolist(), COLUMNS)
        with patch.dict(sys.modules, {"onnxruntime": None}), pytest.raises(SystemExit):
            run(monkeypatch, "--model-dir", clf_dir, "--features", path)
        assert "sherox[predict]" in capsys.readouterr().err

    @pytest.mark.parametrize("content,message", [
        ("f0,loudness,jitter\n1,2,3\n", "missing: hnr"),
        ("f0,loudness,jitter,hnr\n1,2,x,4\n", "'x' in column 'jitter' is not a number"),
        ("f0,loudness,jitter,hnr\n1,2,3\n", "expected 4 values, got 3"),
        ("f0,f0,loudness,jitter,hnr\n1,1,2,3,4\n", "Duplicate feature columns"),
        ("f0,loudness,jitter,hnr\n", "no data rows"),
        ("", "no data rows"),
    ])
    def test_bad_csv_keeps_existing_output(
        self, clf_dir, tmp_path, monkeypatch, capsys, content, message
    ):
        path = tmp_path / "f.csv"
        path.write_text(content)
        out = tmp_path / "p.json"
        out.write_text("old")
        with pytest.raises(SystemExit) as exc:
            run(monkeypatch, "--model-dir", clf_dir, "--features", path, "--output", out)
        assert exc.value.code == 1
        assert message in " ".join(capsys.readouterr().err.split())
        assert out.read_text() == "old"


def test_inference_does_not_import_training_frameworks(clf_dir):
    code = (
        "import sys; from sherox.bundle import OnnxBundle; import sherox.predict; "
        f"OnnxBundle({str(clf_dir)!r}).predict([500, 5, 0.05, 50], {COLUMNS!r}); "
        "assert not {'sklearn', 'torch', 'nkululeko', 'skl2onnx', 'sherpa_onnx'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
