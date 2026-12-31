# ONNX Bundle Prediction (`sherox.predict`)

`sherox.predict` runs a classifier or regressor that was trained and exported
elsewhere, on feature vectors you already have or on audio files. It needs only
`onnxruntime`, and openSMILE for audio: no training framework, no scikit-learn, no
PyTorch, and it never loads pickle files. `sherox.predict_server` offers the same
over HTTP.

```bash
pip install 'sherox[predict]'

sherox.predict --model-dir ./bundle --features features.csv \
               --output predictions.json

pip install 'sherox[predict-audio]'     # adds openSMILE, see "Audio input"

sherox.predict --model-dir ./bundle --audio a.wav b.wav
sherox.predict --model-dir ./bundle --segments segments.csv
```

To export a bundle from a trained Nkululeko experiment, install Nkululeko from the
pull request that adds ONNX bundles,
[felixbur/nkululeko#508](https://github.com/felixbur/nkululeko/pull/508). It was not
merged on 2026-12-30, and no release on PyPI has `--format onnx` yet:

```bash
pip install 'nkululeko[onnx] @ git+https://github.com/felixbur/nkululeko@refs/pull/508/head'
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

## Audio input

A model is only valid for features computed exactly as in training. `sherox`
therefore computes features only if the bundle declares an extraction it
supports, and refuses everything else instead of guessing. Such a bundle can still
be used with `--features`.

| `features` key in the manifest | Must be |
|---|---|
| `type` | `["os"]` (openSMILE), nothing else and no combination |
| `set` | `eGeMAPSv02`, `eGeMAPSv01a`, `GeMAPSv01a` or `ComParE_2016` |
| `level` | `functionals` or `Functionals` |
| `sampling_rate` | The rate of the training audio. `null` (mixed or unknown) is refused. |
| `extractor_versions.opensmile` | The installed openSMILE version. 2.4.2, 2.5.0, 2.5.1 and 2.6.0 count as the same, because they compute identical features. |
| `granularity` | `one vector per file or segment`, or absent |
| `omitted_settings` | Absent or empty |

`scale`, `features`, `pooling` and `nan_strategy` are accepted, because they do not
change openSMILE functionals. Any other key is refused, because it could.
`preprocessing.input_stage` must be `raw`.

The audio must be mono and have exactly the declared sampling rate. Nothing is
resampled or mixed down; the error message shows an `ffmpeg` command that does it.
(Nkululeko itself does not check either: it computes features at whatever rate a
file has, and uses the first channel.) All formats that `soundfile` can read work.
Audio too short for a single openSMILE frame (about 60 ms), audio with NaN or
infinite samples, and files that do not state their length (FLAC written to a pipe)
are errors.

`--segments` takes a CSV with the column `file` and optionally `start` and `end`,
and predicts once per row. Other columns are ignored with a warning.
`sherox.segment --wav audio.wav --csv segments.csv` writes such a table. For recordings with
several channels, [select one first](SEGMENT_MODEL.md#one-channel-of-a-recording-for-sheroxpredict).
The column
`file` may also be called `source_file`, as in tables written by `audiokit`.

- Times are seconds (`1.25`) or pandas times as in Nkululeko's segmented CSV files
  (`0 days 00:00:01.250000`). An empty `start` is the beginning of the file, an
  empty `end` its end.
- Relative paths are relative to the current directory.
- A segment that is empty or ends after the file (by more than 10 ms) is an error.

If one file fails, the command fails and writes nothing.

openSMILE is not free software: its
[license](https://github.com/audeering/opensmile-python/blob/main/LICENSE) allows
research and other non-commercial use only. `sherox[predict]` does not install it.

## Bundles from Hugging Face

```bash
sherox.predict --hf-repo user/model --revision <commit> --audio a.wav
```

- The bundle must be at the top level of a public model repository.
- `--revision` must be a full commit hash, because branches and tags can move.
  Without it, the error message shows the current commit.
- Only `manifest.json`, the feature schema and the graph are downloaded. No code
  from the repository runs, and pickle bundles are refused before the download.
- A bundle enters the cache (`~/.cache/sherox/models/hf-bundles`, or below
  `SHEROX_CACHE_DIR`) only after its checksums match, and they are checked again at
  every start. Cached bundles work offline.
- The repository, commit and license are written to `source` in the JSON. A missing
  license is reported with a warning.
- Private or gated repositories: `hf download user/model --local-dir ./bundle`, then
  `--model-dir ./bundle`.
- `HF_ENDPOINT` selects a mirror.

## REST API

```bash
pip install 'sherox[server,predict-audio]'

sherox.predict_server --model-dir ./bundle      # or --hf-repo and --revision; port 8300

curl localhost:8300/health
curl localhost:8300/predict -H 'Content-Type: application/json' \
     -d '{"columns": ["f1", "f2"], "rows": [[0.1, 0.2], [0.3, null]]}'
curl localhost:8300/predict/audio -F file=@a.wav
```

Both `POST` endpoints return the JSON document described below. `null` is a missing
value. Unusable input gives status `422`. If the bundle does not support audio, or
openSMILE is not installed, `/predict/audio` gives `501` with the reason and
`/health` lists only `features` in `inputs`.

The server runs one bundle, which it validates at startup. It has no
authentication and no limits on request size or rate, and listens on all network
interfaces like the other sherox servers. Use `--host 127.0.0.1` or a reverse proxy
if others can reach the machine.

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

For audio input, `feature_extractor` has the `name`, installed `version`, `set`,
`level` and `sampling_rate` that were used. For Hugging Face bundles, `source` has
`hf_repo`, `revision` and `license` (`null` if not stated).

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

With audio:

```python
from sherox.audio_features import AudioFeatureExtractor

extractor = AudioFeatureExtractor(bundle.spec)
row = extractor.extract("a.wav", start=0.5, end=2.0)    # seconds; default: whole file
result = bundle.predict(row, columns=extractor.columns)
```

`sherox.hub.fetch_bundle(repo, revision)` downloads a bundle and returns its
directory and source.

Invalid bundles or inputs raise `sherox.ConfigError`; missing files raise
`sherox.ModelNotFoundError`, and unusable audio raises `sherox.AudioError`.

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
| `target` | Name of the target, optional. A manifest with several names in `targets` is refused: export one model per target. |
| `artifacts`, `checksums` | Relative paths inside the bundle, and the SHA-256 of each. Both are required for the graph and the feature schema and are checked before use. |
| `classes` | Classification only: class ids (all integers or all strings) and labels, **in probability column order**. |
| `format` | Must be `onnx`. |
| `model_type` | Name of the original model, optional. Only repeated in the output. |
| `onnx.opset` | Optional, for information: the opset version of each operator domain. It is not compared with the graph. The installed `onnxruntime` (1.19 or newer) decides at load time whether it can run the graph; if not, the error names this value. |
| `onnx.input` | Name, `float32` or `float64`, and shape `[null, features]`. A batch size of `1` is also accepted. |
| `onnx.outputs[]` | `role` is `label`, `probabilities`, `scores` or `value` (regression). `kind` is `tensor` or `zipmap` (a list of class-id-to-value maps; `probabilities` and `scores` only). `dtype` is the element or map value type. `shape` is optional and checked for a `tensor`: `[null, classes]` for `probabilities` and `scores`, `[null]` or `[null, 1]` for `label` and `value`. |
| `target_divide_by` | Regression only, optional: the target was divided by this number for training. `sherox` multiplies the output by it, so predictions are on the original scale, and repeats the number in the JSON. `nkululeko.infer` and Nkululeko experiments report the divided value instead, so divide by it before comparing. Must be finite and not zero. |
| `prediction` | How the prediction is derived. `label`: decode that output's class id. `argmax`: largest column of a `probabilities` or `scores` output. `value`: regression. Exporters should choose the rule the original model uses; for some models (e.g. SVC with probabilities) `label` and `argmax` can disagree. `argmax` over `scores` needs scores that are higher for more likely classes; skl2onnx breaks this for a two-class `SVC` without probabilities (the columns are sign-flipped), so use `label` there. |
| `preprocessing.input_stage` | `raw`: pass features as extracted. `transformed`: the caller must already have applied the training-time preprocessing; `sherox.predict` warns. |
| `preprocessing.embedded` | Fitted transforms inside the graph, in order. If `features.scale` is set and the stage is `raw`, that scaler must be listed. |
| `preprocessing.external` | Must be empty. Transforms outside the graph are not supported. |
| `preprocessing.nan` | `graph`: the graph handles NaN. `reject`: NaN is an error. |

Unknown keys are ignored. Nkululeko also writes these, which `sherox` does not
check or enforce: `labels`, `tolerance` (the numerical bound its exporter tested
the graph against), `onnx.ir_version`, `onnx.exporter` and
`artifacts.inference_config`. `features` describes how the features were
extracted. It is used only for [audio input](#audio-input), where unknown keys in
it are an error.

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

These figures are from one run with real speech. A second run on 2026-12-30 with commit
3a7774a8, the head of the pull request on that day, used the same corpus and all 12 model
types: all labels were equal, and the largest difference was 1.4e-5 in a probability
(`bayes`) and 4.8e-5 in a predicted value (`xgr`; another target, the level in dB). It has
to be repeated when the pull request is merged. In addition, a
[CI job](.github/workflows/interop.yml) runs for every change to `sherox.predict`:
the pinned Nkululeko commit named there (the head of the pull request above, until it
is merged) trains all of these model types on synthetic
data and exports them, together with variants (two classes, class weights, a tuned
model) and two whole experiments from audio files. `sherox.predict` must then give
the predictions of Nkululeko within the tolerance in the manifest. To run it on your
computer, see `interop/`.

### Audio input

Checked on 2026-12-24 with openSMILE 2.6.0 and the same Nkululeko commit: models
trained on 360 files of the Polish data set and tested on the other 90, given to
`sherox.predict` as audio files, in an environment without scikit-learn, PyTorch or
Nkululeko. The reference is `nkululeko.infer`'s own feature extraction and
prediction from the same files.

| Feature set | Model | Input | Labels equal | Difference |
|-------------|-------|-------|--------------|------------|
| `eGeMAPSv02` | `svm`, `xgb` | files | 90/90 | < 1e-9 |
| `eGeMAPSv02` | `svr` | files | – | < 1e-7 |
| `eGeMAPSv02` | `svm` | segments | 90/90 | < 1e-9 |
| `eGeMAPSv01a`, `GeMAPSv01a`, `ComParE_2016` | `svm` | files | 90/90 | < 1e-9 |

## Limitations

- One fixed-size feature vector per file or segment. Models on frame sequences are
  not supported, and neither are extractors other than openSMILE.
- Single-target regression only.
- openSMILE converts audio to 16 bits without clipping, so samples at or above full
  scale, which only floating-point files can have, wrap around. Nkululeko does the
  same, so this is not corrected.
- Checksums detect corruption, not tampering: whoever can change the model can
  also change the manifest. ONNX graphs cannot run Python code, but a graph can
  still use a lot of memory or CPU, so load bundles from sources you trust.
- `--device cuda` needs a CUDA build of `onnxruntime` and never falls back to the
  CPU: it fails if CUDA is unavailable, if CUDA cannot run every operator of the
  graph, or if it fails during inference. Expect models converted from
  scikit-learn or XGBoost to need the CPU. It has not been tested on a real GPU.
