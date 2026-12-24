# ONNX Bundle Prediction (`sherox.predict`)

`sherox.predict` runs a classifier or regressor that was trained and exported
elsewhere, on feature vectors you already have. It needs only `onnxruntime`: no
training framework, no scikit-learn, no PyTorch, and it never loads pickle files.

```bash
pip install 'sherox[predict]'

sherox.predict --model-dir ./bundle --features features.csv \
               --output predictions.json
```

To export a bundle from a trained Nkululeko experiment (needs a Nkululeko
version with ONNX bundles,
[felixbur/nkululeko#507](https://github.com/felixbur/nkululeko/issues/507)):

```bash
pip install 'nkululeko[onnx]'
python -m nkululeko.bundle --config exp.ini --format onnx --output ./bundle
```

Without `--output` the JSON is printed to stdout (logs go to stderr). The exit
code is `1` on any runtime error (nothing is written; an existing output file is
left untouched) and `2` for command-line usage errors.

## Feature file

A UTF-8 CSV with a header and one row per sample.

- Every feature the bundle lists must be present, in any order. A missing
  feature is an error; it is never filled with zeros.
- `file`, `start` and `end` columns are copied to the output to identify rows
  (unless the model uses them as features).
- Other columns are ignored with a warning.
- An empty cell is a missing value (NaN). NaN is accepted only if the bundle
  declares that its graph handles it. Infinite values are always rejected.
- Blank lines are skipped, except in a file with a single column, where they are
  an error because they could be missing values. Write those as `""`.
- Malformed rows, unclosed quotes and numbers such as `1_5` are errors.

## Output

```json
{
  "schema_version": 1,
  "task": "classification",
  "target": "emotion",
  "model_type": "svm",
  "model_sha256": "…",
  "input_stage": "raw",
  "provider": "CPUExecutionProvider",
  "classes": ["anger", "neutral"],
  "predictions": [
    {
      "index": 0,
      "file": "a.wav",
      "prediction": "anger",
      "probabilities": {"anger": 0.91, "neutral": 0.09}
    }
  ]
}
```

`probabilities` is present only if the bundle declares a probability output. The
bundle decides how `prediction` is derived, so it is not always the class with the
highest probability: an SVM predicts by voting and estimates probabilities
separately.
Models with only decision values report them as `scores`. For regression,
`prediction` is a number on the original scale of the target (see
`target_divide_by`) and `classes` is empty.

The JSON is always UTF-8. `--output` keeps the permissions of an existing file and
follows symlinks.

## Python API

```python
from sherox.bundle import OnnxBundle

bundle = OnnxBundle("./bundle")                 # device="cpu", num_threads=4
result = bundle.predict(rows, columns=names)    # rows: 1-D sample or 2-D batch;
                                                # unused columns are ignored
result.predictions                              # labels (str) or values (float)
result.probabilities                            # (rows, classes) array or None
result.classes                                  # column order of the array
```

Invalid bundles or inputs raise `sherox.ConfigError`; missing files raise
`sherox.ModelNotFoundError`.

## Bundle format (version 2.x)

The format extends the Nkululeko bundle manifest and is shared with its exporter,
but any tool can write it.

```text
bundle/
  manifest.json
  feature_schema.json     # {"columns": ["f1", "f2"], "num_features": 2}
  model.onnx              # one self-contained file; external data is refused
```

```json
{
  "bundle_version": "2.0",
  "format": "onnx",
  "task": "classification",
  "target": "emotion",
  "model_type": "svm",
  "artifacts": {"model": "model.onnx", "feature_schema": "feature_schema.json"},
  "checksums": {"model.onnx": "<sha256>", "feature_schema.json": "<sha256>"},
  "classes": [{"id": 0, "label": "anger"}, {"id": 1, "label": "neutral"}],
  "onnx": {
    "opset": {"": 17, "ai.onnx.ml": 3},
    "input": {"name": "input", "dtype": "float32", "shape": [null, 2]},
    "outputs": [
      {"name": "probabilities", "role": "probabilities", "kind": "tensor", "dtype": "float32"}
    ]
  },
  "prediction": {"source": "argmax", "output": "probabilities"},
  "preprocessing": {
    "input_stage": "raw",
    "embedded": ["standard", "impute_zero"],
    "external": [],
    "nan": "graph"
  }
}
```

| Key | Meaning |
|-----|---------|
| `bundle_version` | `2.x` is accepted. `1.x` is the native pickle bundle and is rejected. |
| `task` | `classification` or `regression`. |
| `artifacts`, `checksums` | Relative paths inside the bundle, and the SHA-256 of each. Both are required for the graph and the feature schema and are checked before use. |
| `classes` | Classification only: class ids (all integers or all strings) and labels, **in probability column order**. |
| `onnx.input` | Name, `float32` or `float64`, and shape `[null, features]`. A batch size of `1` is also accepted. |
| `onnx.outputs[]` | `role` is `label`, `probabilities`, `scores` or `value` (regression). `kind` is `tensor` or `zipmap` (a list of class-id-to-value maps; `probabilities` and `scores` only). `dtype` is the element or map value type. |
| `target_divide_by` | Regression only, optional: the target was divided by this number for training. `sherox` multiplies the output by it, so predictions are on the original scale, and repeats the number in the JSON. `nkululeko.infer` and Nkululeko experiments report the divided value instead, so divide by it before comparing. Must be finite and not zero. |
| `prediction` | How the prediction is derived. `label`: decode that output's class id. `argmax`: largest column of a `probabilities` or `scores` output. `value`: regression. Exporters should choose the rule the original model uses; for some models (e.g. SVC with probabilities) `label` and `argmax` can disagree. `argmax` over `scores` needs scores that are higher for more likely classes; skl2onnx breaks this for a two-class `SVC` without probabilities (the columns are sign-flipped), so use `label` there. |
| `preprocessing.input_stage` | `raw`: pass features as extracted. `transformed`: the caller must already have applied the training-time preprocessing; `sherox.predict` warns. |
| `preprocessing.embedded` | Fitted transforms inside the graph, in order. If `features.scale` is set and the stage is `raw`, that scaler must be listed. |
| `preprocessing.external` | Must be empty. Transforms outside the graph are not supported. |
| `preprocessing.nan` | `graph`: the graph handles NaN. `reject`: NaN is an error. |

Unknown keys are ignored. Nkululeko also writes these, which `sherox` does not
check or enforce: `labels`, `tolerance` (the numerical bound its exporter tested
the graph against), `onnx.ir_version`, `onnx.exporter`, `onnx.outputs[].shape`
and `artifacts.inference_config`. `features` describes how the features were
extracted; if it has `omitted_settings`, the extraction cannot be reproduced from
the bundle, so future audio input must refuse such a bundle.

If a `label` output is declared, its class ids are checked against `classes` even
when the prediction comes from `argmax`. Declaring it lets `sherox` detect a wrong
`classes` list.

The declared input and outputs are compared with the
real graph, so a manifest that does not match its model fails at load time.

## Verified models

Checked on 2026-12-24 with bundles from
[felixbur/nkululeko#508](https://github.com/felixbur/nkululeko/pull/508) (commit
4eb506b9): 90 Polish emotional speech files, 88 eGeMAPSv02 features, and inference
in an environment without scikit-learn, PyTorch or Nkululeko. The reference is what
the Nkululeko experiment itself predicted. "Difference" is the largest absolute
difference in any probability or predicted value.

| Nkululeko model | Task | Labels equal | Difference |
|-----------------|------|--------------|------------|
| `svm` | classification | 90/90 | 7e-7 |
| `xgb` | classification | 90/90 | 1e-7 |
| `knn` | classification | 90/90 | 2e-8 |
| `tree` | classification | 90/90 | 0 |
| `bayes` | classification | 90/90 | 8e-6 |
| `mlp` | classification | 90/90 | 6e-8 |
| `svr` | regression | – | 8e-7 |
| `knn_reg` | regression | – | 7e-8 |
| `tree_reg` | regression | – | 3e-8 |
| `xgr` | regression | – | 8e-7 |
| `lin_reg` | regression | – | 9e-7 |
| `mlp_reg` | regression | – | 4e-7 |

Other models may work if they can be exported to this format, but are untested.

With `knn` and `knn_reg`, single predictions can differ from native ones when
several training samples are exactly equally far away, e.g. duplicates.

## Limitations

- Fixed-size feature vectors only. WAV input, frame sequences and automatic
  feature extraction are not supported; feature extraction must match training.
- Single-target regression only.
- Local directories only; no Hugging Face download and no REST endpoint.
- Checksums detect corruption, not tampering: whoever can change the model can
  also change the manifest. ONNX graphs cannot run Python code, but a graph can
  still use a lot of memory or CPU, so load bundles from sources you trust.
- `--device cuda` needs a CUDA build of `onnxruntime` and never falls back to the
  CPU: it fails if CUDA is unavailable, if CUDA cannot run every operator of the
  graph, or if it fails during inference. Expect models converted from
  scikit-learn or XGBoost to need the CPU. It has not been tested on a real GPU.
