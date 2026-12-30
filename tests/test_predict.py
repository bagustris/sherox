"""Tests for ONNX bundle inference (sherox.bundle, sherox.predict).

Models are really trained, exported and run with onnxruntime; nothing is mocked
except execution providers this machine may not have.
"""
import hashlib
import json
import os
import subprocess
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from sherox import ConfigError, ModelNotFoundError
from sherox.bundle import (
    _ONNX_CHILDREN,
    _TENSOR_EXTERNAL_FIELDS,
    OnnxBundle,
    load_spec,
)
from sherox.predict import main, read_features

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
                 dtype="float32", batch=None, columns=COLUMNS):
    """Export a fitted sklearn pipeline as a bundle and return its directory."""
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import DoubleTensorType, FloatTensorType

    path.mkdir(parents=True, exist_ok=True)
    tensor = {"float32": FloatTensorType, "float64": DoubleTensorType}[dtype]
    options = None
    if task == "classification":
        options = {id(model): {"zipmap": zipmap}}
    graph = to_onnx(
        model, initial_types=[("input", tensor([batch, len(columns)]))],
        options=options, target_opset={"": 17, "ai.onnx.ml": 3},
    )
    (path / "model.onnx").write_bytes(graph.SerializeToString())
    (path / "feature_schema.json").write_text(
        json.dumps({"columns": columns, "num_features": len(columns)})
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
            "input": {"name": "input", "dtype": dtype, "shape": [batch, len(columns)]},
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


def _probabilities_shape(manifest, shape):
    manifest["onnx"]["outputs"][1]["shape"] = shape


def replace_model(path, data):
    (path / "model.onnx").write_bytes(data)
    edit_manifest(path, lambda m: m["checksums"].update(
        {"model.onnx": _sha(path / "model.onnx")}))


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

    def test_label_output_wins_over_the_highest_column(self, tmp_path):
        """The two can differ: skl2onnx flips the scores of a two-class SVC."""
        from sklearn.svm import SVC

        y = np.where(Y_CLASS == 9, 5, Y_CLASS)
        model = _pipeline(SVC()).fit(X_TRAIN, y)
        path = write_bundle(
            tmp_path / "b", model, task="classification", prediction=BY_LABEL,
            outputs=[_out("probabilities", "scores"), LABEL],     # label is not first
        )
        edit_manifest(path, lambda m: m["classes"].pop())
        result = OnnxBundle(path).predict(X_TEST, COLUMNS)
        assert result.predictions == [dict(CLASSES)[int(c)] for c in model.predict(X_TEST)]
        highest = [result.classes[i] for i in result.scores.argmax(axis=1)]
        assert highest != result.predictions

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


class TestTargetScale:
    def test_target_divide_by_is_undone(self, reg_dir, regressor):
        edit_manifest(reg_dir, lambda m: m.update(target_divide_by=100.0))
        result = OnnxBundle(reg_dir).predict(X_TEST, COLUMNS)
        np.testing.assert_allclose(
            result.predictions, regressor.predict(X_TEST) * 100, atol=1e-2)

    @pytest.mark.parametrize("factor", [0, True, "100", None, float("nan"), float("inf")])
    def test_invalid_factor(self, reg_dir, factor):
        edit_manifest(reg_dir, lambda m: m.update(target_divide_by=factor))
        with pytest.raises(ConfigError, match="target_divide_by"):
            load_spec(reg_dir)

    def test_overflow(self, reg_dir):
        edit_manifest(reg_dir, lambda m: m.update(target_divide_by=1.7e308))
        with pytest.raises(ConfigError, match="overflow"):
            OnnxBundle(reg_dir).predict(X_TEST, COLUMNS)


class TestExternalData:
    """Weights in other files are unverified, so such graphs are refused."""

    @staticmethod
    def model(where):
        import onnx
        from onnx import TensorProto, helper

        weight = onnx.numpy_helper.from_array(np.ones((4, 1), dtype=np.float32), "w")
        weight.data_location = TensorProto.EXTERNAL
        weight.ClearField("raw_data")
        weight.external_data.add(key="location", value="w.bin")
        constant = helper.make_node("Constant", [], ["c"], value=weight)
        graph = helper.make_graph([], "g", [], [])
        if where == "initializer":
            graph.initializer.append(weight)
        elif where == "constant node":
            graph.node.append(constant)
        elif where == "sparse initializer":
            graph.sparse_initializer.add().values.CopyFrom(weight)
        elif where == "subgraph":
            inner = helper.make_graph([constant], "inner", [], [])
            # the numbers in front must not hide what follows them
            graph.node.append(helper.make_node("If", ["x"], ["y"], then_branch=inner))
            graph.node[0].attribute[0].floats.extend([1.5] * 1000)
            graph.node[0].attribute[0].ints.extend([-1, 0, 300] * 1000)
        model = helper.make_model(graph)
        if where == "function":
            model.functions.add().node.append(constant)
        return model

    @pytest.mark.parametrize("where", [
        "initializer", "constant node", "sparse initializer", "subgraph", "function",
    ])
    def test_refused(self, reg_dir, where):
        replace_model(reg_dir, self.model(where).SerializeToString())
        with pytest.raises(ConfigError, match="keeps weights in other files"):
            OnnxBundle(reg_dir)

    def test_field_numbers_match_the_onnx_format(self):
        """The scanner must follow every path from a model to a tensor."""
        import onnx

        kinds = {
            "ModelProto": "model", "TrainingInfoProto": "training", "NodeProto": "node",
            "FunctionProto": "function", "GraphProto": "graph", "TensorProto": "tensor",
            "AttributeProto": "attribute", "SparseTensorProto": "sparse",
        }
        for name, kind in kinds.items():
            fields = getattr(onnx, name).DESCRIPTOR.fields
            expected = {
                f.number: kinds[f.message_type.name] for f in fields
                if f.message_type is not None and f.message_type.name in kinds
            }
            assert _ONNX_CHILDREN.get(kind, {}) == expected, name
        tensor = onnx.TensorProto.DESCRIPTOR.fields_by_name
        assert set(_TENSOR_EXTERNAL_FIELDS) == {
            tensor["external_data"].number, tensor["data_location"].number}
        attribute = onnx.AttributeProto.DESCRIPTOR.fields_by_name
        assert (attribute["floats"].number, attribute["ints"].number) == (7, 8)

    @pytest.mark.parametrize("data", [
        b"\x3a", b"\x3a\x05ab", b"\x3a" + b"\xff" * 20, b"\x00\x00", b"\x0b",
    ])
    def test_malformed_file(self, reg_dir, data):
        replace_model(reg_dir, data)
        with pytest.raises(ConfigError, match="not a valid ONNX file"):
            OnnxBundle(reg_dir)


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

    def test_unused_columns_may_hold_anything(self, clf_dir):
        bundle = OnnxBundle(clf_dir)
        rows = [["a.wav", *row, None, "x"] for row in X_TEST.tolist()]
        result = bundle.predict(rows, ["file", *COLUMNS, "note", "note"])
        expected = bundle.predict(X_TEST, COLUMNS)
        np.testing.assert_array_equal(result.probabilities, expected.probabilities)
        single = bundle.predict(rows[0], ["file", *COLUMNS, "note", "note"])
        assert single.predictions == expected.predictions[:1]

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
        (lambda m: m["onnx"]["input"].update(shape=[1.0, 4]), "fixed batch size 1.0"),
        (lambda m: m["onnx"]["input"].update(shape=[True, 4]), "fixed batch size True"),
        (lambda m: m["onnx"]["input"].update(shape=[None, 4.0]), "does not match"),
        (lambda m: m.update(features="standard"), "'features' .* must be of type dict"),
        (lambda m: m.update(features=["standard"]), "'features' .* must be of type dict"),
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
        (lambda m: m.update(targets=["emotion", "age"]), "several targets"),
        (lambda m: m.update(targets=["age"]), "does not match target 'emotion'"),
        (lambda m: m.update(target="", targets=[7]), "does not match target"),
        (lambda m: m.update(targets="emotion"), "'targets' .* must be of type list"),
        (lambda m: m.update(target=["emotion", "age"]), "'target' .* must be of type str"),
        (lambda m: _probabilities_shape(m, [None, 7]), r"does not match \[batch, 3\]"),
        (lambda m: _probabilities_shape(m, [None]), r"does not match \[batch, 3\]"),
        (lambda m: _probabilities_shape(m, [2, 3]), r"does not match \[batch, 3\]"),
        (lambda m: _probabilities_shape(m, ["x", 3]), "integers or null"),
        (lambda m: _probabilities_shape(m, [None, True]), "integers or null"),
        (lambda m: m["onnx"]["outputs"][0].update(shape=[None, 3]), r"does not match \[batch, 1\]"),
        (lambda m: m["onnx"]["outputs"][0].update(shape=[None, 1]), "Graph output 'label' has shape"),
        (lambda m: m["preprocessing"].update(external=["pca"]), "outside the ONNX graph"),
        (lambda m: m["preprocessing"].update(embedded=["impute_zero"]), "'standard' scaling"),
    ])
    def test_rejected(self, clf_dir, change, message):
        edit_manifest(clf_dir, change)
        with pytest.raises(ConfigError, match=message):
            OnnxBundle(clf_dir).predict(X_TEST, COLUMNS)

    @pytest.mark.parametrize("change", [
        lambda m: _probabilities_shape(m, [None, 3]),
        lambda m: _probabilities_shape(m, [None, None]),
        lambda m: _probabilities_shape(m, None),
        lambda m: m["onnx"]["outputs"][0].update(shape=[None]),
        lambda m: m.update(targets=["emotion"]),
        lambda m: m.update(targets=None),
        lambda m: m.pop("target"),
    ])
    def test_accepted(self, clf_dir, change):
        edit_manifest(clf_dir, change)
        assert OnnxBundle(clf_dir).predict(X_TEST, COLUMNS).predictions

    def test_single_name_in_targets_is_the_target(self, clf_dir):
        def change(m):
            m.pop("target")
            m["targets"] = ["emotion"]
        edit_manifest(clf_dir, change)
        bundle = OnnxBundle(clf_dir)
        assert bundle.spec.target == "emotion"
        assert bundle.predict(X_TEST, COLUMNS).predictions

    def test_output_shape_of_a_fixed_batch(self, tmp_path, regressor):
        path = write_bundle(tmp_path / "b", regressor, task="regression", batch=1,
                            outputs=[{**_out("variable", "value"), "shape": [1, 1]}],
                            prediction={"source": "value", "output": "variable"})
        assert len(OnnxBundle(path).predict(X_TEST, COLUMNS).predictions) == len(X_TEST)

    def test_unknown_keys_and_minor_versions_are_accepted(self, clf_dir):
        edit_manifest(clf_dir, lambda m: m.update(
            bundle_version="2.7", tolerance={"atol": 1e-4}))
        assert OnnxBundle(clf_dir).predict(X_TEST, COLUMNS).predictions

    @pytest.mark.parametrize("prediction", [BY_LABEL, ARGMAX])
    def test_undeclared_class_id(self, clf_dir, prediction):
        def change(m):
            m["classes"][0]["id"] = 77
            m["prediction"] = prediction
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
        with pytest.raises(ConfigError, match="not a valid ONNX file"):
            OnnxBundle(clf_dir)

    def test_graph_that_onnxruntime_refuses(self, clf_dir):
        import onnx

        model = onnx.load(clf_dir / "model.onnx")
        model.graph.node[0].op_type = "NoSuchOperator"
        replace_model(clf_dir, model.SerializeToString())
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

    def test_model_the_provider_cannot_run_is_not_moved_to_the_cpu(self, clf_dir):
        """Uses a real provider that takes no nodes, as CUDA does for tree models."""
        import onnxruntime

        provider = "AzureExecutionProvider"
        if provider not in onnxruntime.get_available_providers():
            pytest.skip(f"onnxruntime without {provider}")
        with patch.dict("sherox.bundle._PROVIDERS", cuda=provider):
            with pytest.raises(ConfigError, match="whole graph must run on Azure"):
                OnnxBundle(clf_dir, device="cuda")

    def test_provider_failure_during_run_is_not_moved_to_the_cpu(self, clf_dir, capsys):
        from onnxruntime.capi.onnxruntime_pybind11_state import EPFail

        class Failing:
            def __init__(self, session):
                self._real = session

            def __getattr__(self, name):
                return getattr(self._real, name)

            def run(self, *args, **kwargs):
                raise EPFail("out of memory")

        bundle = OnnxBundle(clf_dir)
        bundle._session._sess = Failing(bundle._session._sess)
        with pytest.raises(ConfigError, match="out of memory"):
            bundle.predict(X_TEST, COLUMNS)
        assert capsys.readouterr().out == ""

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
        assert "target_divide_by" not in doc

    def test_target_divide_by_is_reported(self, reg_dir, tmp_path, monkeypatch, capsys):
        edit_manifest(reg_dir, lambda m: m.update(target_divide_by=100))
        path = write_csv(tmp_path / "f.csv", X_TEST.tolist(), COLUMNS)
        run(monkeypatch, "--model-dir", reg_dir, "--features", path)
        assert json.loads(capsys.readouterr().out)["target_divide_by"] == 100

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
        ("f0,loudness,jitter,hnr\n1,2,3,1_5\n", "'1_5' in column 'hnr' is not a number"),
        ('f0,loudness,jitter,hnr,note\n1,2,3,4,"loud\n1,2,3,4,ok\n', "unexpected end of data"),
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


class TestSingleColumn:
    def test_blank_line_is_an_error(self, tmp_path):
        path = tmp_path / "f.csv"
        path.write_text("f0\n1\n\n3\n")
        with pytest.raises(ConfigError, match="line 3: blank line"):
            read_features(str(path), ("f0",))

    def test_quoted_empty_cell_is_a_missing_value(self, tmp_path):
        path = tmp_path / "f.csv"
        path.write_text('f0\n1\n""\n3\n')
        rows = read_features(str(path), ("f0",))[1]
        np.testing.assert_array_equal(rows, [[1], [np.nan], [3]])


def test_json_is_utf8_whatever_the_locale(clf_dir, tmp_path):
    path = write_csv(tmp_path / "f.csv", [["日本.wav", 500, 5, 0.05, 50]], ["file", *COLUMNS])
    done = subprocess.run(
        [sys.executable, "-m", "sherox.predict", "--model-dir", clf_dir, "--features", path],
        capture_output=True, check=True, env={**os.environ, "PYTHONIOENCODING": "cp1252"},
    )
    assert json.loads(done.stdout.decode("utf-8"))["predictions"][0]["file"] == "日本.wav"


def test_inference_does_not_import_training_frameworks(clf_dir):
    code = (
        "import sys; from sherox.bundle import OnnxBundle; import sherox.predict; "
        f"OnnxBundle({str(clf_dir)!r}).predict([500, 5, 0.05, 50], {COLUMNS!r}); "
        "assert not {'sklearn', 'torch', 'nkululeko', 'skl2onnx', 'sherpa_onnx'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
