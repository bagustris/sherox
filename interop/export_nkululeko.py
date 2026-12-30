"""Train models with Nkululeko, export them as ONNX bundles and record its own predictions.

Runs in an environment with the dependencies of Nkululeko, including its training
frameworks (Nkululeko itself is taken from the checkout):

    python interop/export_nkululeko.py path/to/nkululeko bundles/

test_nkululeko.py then checks that sherox.predict gives the same predictions, in an
environment without them. The training code is that of Nkululeko's own tests, so
this works with the commit in .github/workflows/interop.yml and may need changes
for others. All data are synthetic.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# One case for each supported model type, and variants with a different graph or manifest.
# name: (model type, scaler, number of classes, [MODEL] options)
CASES = {
    "svm": ("svm", "standard", 3, {}),
    "svm-two-classes": ("svm", "standard", 2, {}),
    # predict() disagrees with the most probable class for about half of the samples
    "svm-class-weight": ("svm", "robust", 3, {"C_val": "0.3", "class_weight": "True"}),
    "svm-tuned": ("svm", "standard", 3, {
        "tuning_params": "['C']", "C": "[0.1, 1]", "scoring": "recall_macro"}),
    "xgb": ("xgb", "robust", 3, {"n_estimators": "20"}),
    "xgb-two-classes": ("xgb", "standard", 2, {"n_estimators": "20"}),
    "knn": ("knn", "minmax", 3, {}),
    "tree": ("tree", "maxabs", 3, {}),
    "bayes": ("bayes", None, 3, {}),
    "mlp": ("mlp", "standard", 3, {}),
    "svr": ("svr", "standard", 3, {"C_val": "1"}),
    "xgr": ("xgr", "minmax", 3, {}),
    "knn_reg": ("knn_reg", "robust", 3, {}),
    "tree_reg": ("tree_reg", None, 3, {}),
    "lin_reg": ("lin_reg", "standard", 3, {}),
    "mlp_reg": ("mlp_reg", "robust", 3, {}),
}

DIVIDE_BY = 50      # [DATA] target_divide_by of the regression experiment


def export_features(output: Path) -> None:
    """Export every case, with raw features and what Nkululeko predicts from them."""
    from test_onnx_bundle import Trained

    for name, (model_type, scale, n_classes, options) in CASES.items():
        case = output / "features" / name
        trained = Trained(case / "experiment", model_type, scale, n_classes, options)
        trained.export(case / "bundle")
        trained.held_out.to_csv(case / "features.csv", index=False)
        trained.native().to_csv(case / "expected.csv", index=False)


def write_audio(folder: Path) -> list[str]:
    """Write tones and the tables of the two databases; return the files."""
    import audiofile

    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    time = np.arange(12000) / 16000
    rows = []
    for i in range(36):
        pitch = [120, 220, 320][i % 3] + rng.normal(0, 25)
        tone = sum(np.sin(2 * np.pi * pitch * k * time) / k for k in range(1, 6))
        signal = 0.2 * tone + rng.normal(0, 0.02, len(time))
        path = folder / f"tone_{i:02}.wav"
        audiofile.write(str(path), signal.astype(np.float32), 16000)
        rows.append((str(path), f"speaker_{i % 4}", ["low", "mid", "high"][i % 3], pitch))
    table = pd.DataFrame(rows, columns=["file", "speaker", "register", "pitch"])
    table.to_csv(folder / "tones.csv", index=False)
    return list(table.file)


def export_audio(output: Path, nkululeko: Path) -> None:
    """Whole experiments from audio files, with the commands in PREDICT_MODEL.md."""
    from nkululeko.infer import infer_from_bundle

    files = write_audio(output / "audio" / "wav")
    experiments = {
        "classification": ("svm", "register", "labels = ['low', 'mid', 'high']"),
        "regression": ("svr", "pitch", f"type = continuous\ntarget_divide_by = {DIVIDE_BY}"),
    }
    for task, (model, target, data) in experiments.items():
        case = output / "audio" / task
        case.mkdir()
        config = case / "exp.ini"
        config.write_text(f"""[EXP]
root = {case}/
name = exp
type = {task}
save = True
[DATA]
databases = ['tones']
tones = {Path(files[0]).parent}/tones.csv
tones.type = csv
tones.absolute_path = True
tones.split_strategy = random
tones.test_size = 25
target = {target}
{data}
[FEATS]
type = ['os']
set = eGeMAPSv02
scale = standard
[MODEL]
type = {model}
C_val = 10
save = True
""")
        for command in (
            ["nkululeko.nkululeko"],
            ["nkululeko.bundle", "--format", "onnx", "--output", case / "bundle"],
            ["nkululeko.bundle", "--output", case / "native"],
        ):
            module, *options = command
            subprocess.run(
                [sys.executable, "-m", module, "--config", config, *options],
                check=True, cwd=case, env={**os.environ, "PYTHONPATH": str(nkululeko)})
        # A native bundle does not store the feature set, and predicts the most probable
        # class where the experiment uses SVC.predict(). So the label is the one that
        # Nkululeko gets from the ONNX bundle.
        native = case / "native" / "inference.ini"
        native.write_text(native.read_text().replace("[FEATS]", "[FEATS]\nset = eGeMAPSv02"))
        expected = infer_from_bundle(str(case / "native"), files=files)
        if task == "classification":
            expected["predicted"] = infer_from_bundle(str(case / "bundle"), files=files)["predicted"]
        else:
            expected["predicted"] *= DIVIDE_BY
        expected.insert(0, "file", files)
        expected.to_csv(case / "expected.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("nkululeko", type=Path, help="Checkout of Nkululeko")
    parser.add_argument("output", type=Path, help="New directory for the bundles")
    args = parser.parse_args()
    nkululeko, output = args.nkululeko.resolve(), args.output.resolve()
    sys.path[:0] = [str(nkululeko), str(nkululeko / "tests")]
    output.mkdir(parents=True)
    export_features(output)
    export_audio(output, nkululeko)
    print(f"Exported {len(list(output.glob('*/*/expected.csv')))} cases to {output}")


if __name__ == "__main__":
    main()
