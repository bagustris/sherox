"""Tests for audio input of sherox.predict (sherox.audio_features, load_audio_spec).

Features are really computed by openSMILE and models really exported and run.
"""
import io
import json
import re
import subprocess
import sys
from unittest.mock import patch

import audiokit
import numpy as np
import pytest
import soundfile as sf

from sherox import AudioError, ConfigError
from sherox.audio import load_audio
from sherox.audio_features import AudioFeatureExtractor, read_segment
from sherox.bundle import OnnxBundle, load_audio_spec, load_spec
from sherox.config import PredictConfig
from sherox.predict import Segment, main, parse_time, read_segments, run_predict
from tests.test_predict import (
    ARGMAX,
    CLASSES,
    LABEL,
    PROBA,
    _pipeline,
    edit_manifest,
    write_bundle,
)

opensmile = pytest.importorskip("opensmile")

RATE = 16000
FEATURES = {
    "type": ["os"], "set": "eGeMAPSv02", "level": "functionals", "scale": "standard",
    "sampling_rate": RATE, "granularity": "one vector per file or segment",
    "extractor_versions": {"opensmile": "2.6.0"},
}


def voice(pitch, seconds=1.0, seed=0, rate=RATE):
    """A harmonic tone with some noise, so that voiced features exist."""
    t = np.arange(int(seconds * rate)) / rate
    tone = sum(np.sin(2 * np.pi * pitch * k * t) / k for k in range(1, 8))
    noise = np.random.default_rng(seed).normal(size=t.size)
    return (0.1 * tone + 0.01 * noise).astype(np.float32)


def flac_without_length():
    """A FLAC file as an encoder writes it to a pipe: total samples = 0 (unknown)."""
    buf = io.BytesIO()
    sf.write(buf, voice(150), RATE, format="FLAC")
    data = bytearray(buf.getvalue())
    data[21] &= 0xF0        # the 36-bit field ends the STREAMINFO numbers
    data[22:26] = bytes(4)
    return bytes(data)


@pytest.fixture(scope="module")
def smile():
    return opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )


@pytest.fixture(scope="module")
def model(smile):
    """A pipeline that separates three pitch ranges."""
    from sklearn.linear_model import LogisticRegression

    ids = [i for i, _ in CLASSES]
    x, y = [], []
    for seed in range(24):
        pitch = [110, 180, 260][seed % 3] * (1 + seed / 200)
        x.append(smile(voice(pitch, seed=seed), RATE).reshape(-1))
        y.append(ids[seed % 3])
    return _pipeline(LogisticRegression()).fit(np.array(x), y)


@pytest.fixture
def bundle_dir(tmp_path, model, smile):
    path = write_bundle(
        tmp_path / "bundle", model, task="classification", outputs=[LABEL, PROBA],
        prediction=ARGMAX, columns=list(smile.feature_names),
    )
    edit_manifest(path, lambda m: m.update(features=dict(FEATURES)))
    return path


@pytest.fixture
def wavs(tmp_path):
    paths = []
    for i, pitch in enumerate((115, 185, 265, 120)):
        path = tmp_path / f"{i}.wav"
        sf.write(path, voice(pitch, seconds=1 + i / 4, seed=100 + i), RATE, subtype="PCM_16")
        paths.append(str(path))
    return paths


def run_cli(*args):
    with patch.object(sys, "argv", ["sherox.predict", *map(str, args)]):
        main()


class TestAudioSpec:
    def test_reads_declaration(self, bundle_dir):
        spec = load_audio_spec(load_spec(bundle_dir))
        assert spec.feature_set == "eGeMAPSv02"
        assert spec.sampling_rate == RATE
        assert spec.extractor_version == "2.6.0"

    def test_level_as_opensmile_spells_it(self, bundle_dir):
        edit_manifest(bundle_dir, lambda m: m["features"].update(level="Functionals"))
        assert load_audio_spec(load_spec(bundle_dir)).feature_level == "functionals"

    @pytest.mark.parametrize("change, message", [
        ({"type": ["os", "praat"]}, "feature type"),
        ({"type": ["wav2vec2-base"]}, "feature type"),
        ({"set": "emobase"}, "set 'emobase'"),
        ({"set": None}, "set 'None'"),
        ({"level": "frame"}, "level 'frame'"),
        ({"level": None}, "level 'None'"),
        ({"granularity": "one vector per second"}, "granularity"),
        ({"sampling_rate": None}, "mixed or unknown"),
        ({"sampling_rate": True}, "mixed or unknown"),
        ({"sampling_rate": 16000.0}, "mixed or unknown"),
        ({"extractor_versions": {}}, "openSMILE version"),
        ({"extractor_versions": None}, "openSMILE version"),
        ({"omitted_settings": ["os.config"]}, "left out feature settings"),
        ({"os.preemphasis": "0.97"}, "unknown feature settings: os.preemphasis"),
    ])
    def test_unsupported_extraction_is_an_error(self, bundle_dir, change, message):
        edit_manifest(bundle_dir, lambda m: m["features"].update(change))
        # Still a valid bundle for ready-made features.
        spec = load_spec(bundle_dir)
        with pytest.raises(ConfigError, match=message):
            load_audio_spec(spec)

    @pytest.mark.parametrize("features", [None, "os", ["os"]])
    def test_missing_or_malformed_section(self, bundle_dir, features):
        spec = load_spec(bundle_dir)
        spec.manifest["features"] = features
        with pytest.raises(ConfigError, match="does not describe"):
            load_audio_spec(spec)

    def test_transformed_input_stage(self, bundle_dir):
        edit_manifest(bundle_dir, lambda m: m["preprocessing"].update(input_stage="transformed"))
        with pytest.raises(ConfigError, match="preprocessing outside"):
            load_audio_spec(load_spec(bundle_dir))

    def test_settings_without_effect_are_accepted(self, bundle_dir):
        edit_manifest(bundle_dir, lambda m: m["features"].update(
            pooling="['mean']", nan_strategy="zero", features="['F0']", omitted_settings=[]
        ))
        assert load_audio_spec(load_spec(bundle_dir)).feature_set == "eGeMAPSv02"


class TestExtractor:
    @pytest.mark.parametrize("name, sampling_rate", [
        ("eGeMAPSv02", 16000), ("eGeMAPSv01a", 16000), ("GeMAPSv01a", 8000),
        ("ComParE_2016", 44100),
    ])
    def test_equals_opensmile(self, bundle_dir, tmp_path, name, sampling_rate):
        smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet[name],
            feature_level=opensmile.FeatureLevel.Functionals,
        )
        edit_manifest(bundle_dir, lambda m: m["features"].update(
            set=name, sampling_rate=sampling_rate
        ))
        schema = {"columns": list(smile.feature_names)[:3]}
        spec = load_spec(bundle_dir)
        spec = type(spec)(**{**vars(spec), "columns": tuple(schema["columns"])})
        path = tmp_path / "x.flac"
        sf.write(path, voice(150, rate=sampling_rate), sampling_rate)
        extractor = AudioFeatureExtractor(spec)
        row = extractor.extract(path, start=0.2, end=0.9)
        expected = smile.process_file(str(path), start=0.2, end=0.9)
        assert list(extractor.columns) == list(expected.columns)
        np.testing.assert_array_equal(row, expected.to_numpy()[0])

    def test_missing_feature_is_an_error(self, bundle_dir):
        edit_manifest(bundle_dir, lambda m: m["features"].update(set="GeMAPSv01a"))
        with pytest.raises(ConfigError, match="does not compute"):
            AudioFeatureExtractor(load_spec(bundle_dir))

    @pytest.mark.parametrize("declared, installed, ok", [
        ("2.4.2", "2.6.0", True), ("2.6.0", "2.4.2", True), ("3.1.0", "3.1.0", True),
        ("2.6.0", "3.1.0", False), ("2.0.0", "2.6.0", False),
    ])
    def test_version_must_match(self, bundle_dir, declared, installed, ok):
        edit_manifest(bundle_dir, lambda m: m["features"].update(
            extractor_versions={"opensmile": declared}
        ))
        spec = load_spec(bundle_dir)
        with patch("sherox.audio_features.importlib.metadata.version", return_value=installed):
            if ok:
                assert AudioFeatureExtractor(spec).version == installed
            else:
                with pytest.raises(ConfigError, match=f"pip install opensmile=={declared}"):
                    AudioFeatureExtractor(spec)

    def test_without_opensmile(self, bundle_dir):
        with patch.dict(sys.modules, {"opensmile": None}):
            with pytest.raises(ConfigError, match=r"sherox\[predict-audio\]"):
                AudioFeatureExtractor(load_spec(bundle_dir))

    @pytest.mark.parametrize("seconds", [0.0, 0.001, 0.02])
    def test_too_short_audio_is_an_error(self, bundle_dir, tmp_path, seconds):
        # openSMILE returns NaN, which this bundle's graph would impute.
        path = tmp_path / "short.wav"
        sf.write(path, voice(150, seconds=seconds), RATE)
        with pytest.raises(AudioError, match="too short|invalid segment"):
            AudioFeatureExtractor(load_spec(bundle_dir)).extract(path)


class TestReadSegment:
    @pytest.fixture
    def path(self, tmp_path):
        path = tmp_path / "a.wav"
        sf.write(path, np.arange(1000, dtype=np.int16), 1000)       # 1 s
        return path

    def read(self, *args, **kwargs):
        return np.round(read_segment(*args, **kwargs) * 32768).astype(int)

    def test_whole_file(self, path):
        assert self.read(path, 1000).tolist() == list(range(1000))

    def test_segment(self, path):
        assert self.read(path, 1000, 0.25, 0.5).tolist() == list(range(250, 500))

    def test_to_the_end(self, path):
        assert self.read(path, 1000, 0.9).tolist() == list(range(900, 1000))

    def test_rounded_end_is_tolerated(self, path):
        assert len(self.read(path, 1000, 0.5, 1.005)) == 500

    @pytest.mark.parametrize("start, end", [
        (0.5, 0.5), (0.6, 0.5), (1.0, None), (2.0, None), (0.0, 1.5), (-0.1, 0.5),
    ])
    def test_invalid_segment(self, path, start, end):
        with pytest.raises(AudioError, match="invalid segment"):
            read_segment(path, 1000, start, end)

    def test_wrong_rate_is_not_resampled(self, path):
        with pytest.raises(AudioError, match="trained on 16000 Hz audio, got 1000 Hz"):
            read_segment(path, 16000)

    def test_stereo_is_an_error(self, tmp_path):
        path = tmp_path / "stereo.wav"
        sf.write(path, np.zeros((1000, 2)), 1000)
        with pytest.raises(AudioError, match="expected mono"):
            read_segment(path, 1000)

    def test_missing_and_unreadable_files(self, tmp_path):
        with pytest.raises(AudioError, match="not found"):
            read_segment(tmp_path / "none.wav", 1000)
        (tmp_path / "text.wav").write_text("not audio")
        with pytest.raises(AudioError, match="Could not read audio"):
            read_segment(tmp_path / "text.wav", 1000)

    @pytest.mark.parametrize("value", [np.nan, np.inf])
    def test_non_finite_samples(self, tmp_path, value):
        samples = np.zeros(1000, dtype=np.float32)
        samples[500] = value
        path = tmp_path / "bad.wav"
        sf.write(path, samples, 1000, subtype="FLOAT")
        with pytest.raises(AudioError, match="non-finite samples"):
            read_segment(path, 1000)
        assert len(read_segment(path, 1000, 0.0, 0.5)) == 500

    @pytest.mark.parametrize("end", [None, 0.5])
    def test_flac_without_length(self, tmp_path, end):
        path = tmp_path / "pipe.flac"
        path.write_bytes(flac_without_length())
        with pytest.raises(AudioError, match="does not state its length"):
            read_segment(path, RATE, 0.0, end)

    def test_headerless_file(self, tmp_path):
        (tmp_path / "x.raw").write_bytes(bytes(2000))
        with pytest.raises(AudioError, match="Could not read audio .*x.raw"):
            read_segment(tmp_path / "x.raw", 1000)

    def test_same_samples_as_nkululeko(self, tmp_path):
        """Nkululeko reads segments with audinterface."""
        import pandas as pd
        from audinterface.utils import read_audio

        path = tmp_path / "long.wav"
        sf.write(path, voice(150, seconds=2), RATE)
        rng = np.random.default_rng(0)
        for start, length in zip(rng.uniform(0, 1, 200), rng.uniform(0.1, 0.9, 200)):
            texts = [str(pd.Timedelta(t, "s")) for t in (start, start + length)]
            expected, _ = read_audio(
                str(path), start=pd.Timedelta(texts[0]), end=pd.Timedelta(texts[1])
            )
            actual = read_segment(path, RATE, *map(parse_time, texts))
            np.testing.assert_array_equal(actual, expected[0])


class TestSegmentFile:
    @pytest.mark.parametrize("text, seconds", [
        ("1.5", 1.5), (" 2 ", 2.0), ("", None), ("nan", None),
        ("0 days 00:00:01.250000", 1.25), ("1 days 01:01:01", 90061.0), ("00:01:00", 60.0),
    ])
    def test_parse_time(self, text, seconds):
        assert parse_time(text) == seconds

    @pytest.mark.parametrize("text", ["-1", "inf", "1_5", "abc", "-1 days +23:59:59", "1:2"])
    def test_invalid_time(self, text):
        with pytest.raises(ValueError):
            parse_time(text)

    def test_read(self, tmp_path):
        path = tmp_path / "s.csv"
        path.write_text("speaker,file,end,start\nx,a.wav,2.5,1\n\ny,b.wav,,\n")
        segments, ids = read_segments(str(path))
        assert segments == [Segment("a.wav", 1.0, 2.5), Segment("b.wav", 0.0, None)]
        assert ids[0] == {"file": "a.wav", "end": "2.5", "start": "1"}

    def test_audiokit_table(self, tmp_path):
        path = tmp_path / "s.csv"
        audiokit.write_segments_csv(path, [
            {"source_file": "a.wav", "start": 1.0, "end": 2.5, "segment_file": "s0.wav"}])
        segments, ids = read_segments(str(path))
        assert segments == [Segment("a.wav", 1.0, 2.5)]
        assert ids[0]["file"] == "a.wav"

    def test_spaces_in_the_header(self, tmp_path):
        path = tmp_path / "s.csv"
        path.write_text("file, start, end\na.wav, 1, 2.5\n")
        assert read_segments(str(path))[0] == [Segment("a.wav", 1.0, 2.5)]

    @pytest.mark.parametrize("header, warning", [
        ("file,start,stop", "Ignoring 1 columns.*stop. Segments end at the end of the file."),
        ("file,Start,End", "Start, End. Segments start at the beginning and end at the end"),
        ("file,start,end", ""),
        ("speaker,file,start,end", "Ignoring 1 columns.*speaker.$"),
    ])
    def test_ignored_columns_are_reported(self, tmp_path, capsys, header, warning):
        path = tmp_path / "s.csv"
        path.write_text(header + "\n" + ",".join(["0"] * header.count(",")) + ",1\n")
        read_segments(str(path))
        err = " ".join(capsys.readouterr().err.split())
        assert re.search(warning, err) if warning else err == ""

    def test_file_list_with_blank_line(self, tmp_path):
        path = tmp_path / "s.csv"
        path.write_text("file\na.wav\n\nb.wav\n")
        assert read_segments(str(path))[0] == [Segment("a.wav"), Segment("b.wav")]

    @pytest.mark.parametrize("text, message", [
        ("path,start\na.wav,1\n", "expected the columns"),
        ("file,start,start\na.wav,1,2\n", "expected the columns"),
        ("file,source_file\na.wav,b.wav\n", "expected the columns"),
        ("file,start\na.wav,one\n", "line 2: 'one' in column 'start' is not a time"),
        ("file,start\na.wav\n", "line 2: expected 2 values"),
        ("file,start\n", "no data rows"),
    ])
    def test_errors(self, tmp_path, text, message):
        path = tmp_path / "s.csv"
        path.write_text(text)
        with pytest.raises(ConfigError, match=message):
            read_segments(str(path))


class TestCli:
    def test_audio_matches_native_model(self, bundle_dir, wavs, model, smile, capsys):
        run_cli("--model-dir", bundle_dir, "--audio", *wavs)
        doc = json.loads(capsys.readouterr().out)
        features = smile.process_files(wavs).to_numpy()
        labels = dict(CLASSES)
        assert [p["prediction"] for p in doc["predictions"]] == [
            labels[i] for i in model.predict(features)
        ]
        actual = [[p["probabilities"][c] for c in doc["classes"]] for p in doc["predictions"]]
        np.testing.assert_allclose(actual, model.predict_proba(features), atol=1e-5)
        assert [p["file"] for p in doc["predictions"]] == wavs
        assert doc["feature_extractor"] == {
            "name": "opensmile", "version": opensmile.__version__, "set": "eGeMAPSv02",
            "level": "functionals", "sampling_rate": RATE,
        }

    def test_segments(self, bundle_dir, wavs, model, smile, tmp_path, capsys):
        path = tmp_path / "segments.csv"
        path.write_text(
            f"file,start,end\n{wavs[1]},0.1,0.8\n{wavs[0]},,\n"
            f"{wavs[1]},0 days 00:00:00.5,0 days 00:00:01.2\n"
        )
        run_cli("--model-dir", bundle_dir, "--segments", path)
        rows = json.loads(capsys.readouterr().out)["predictions"]
        features = np.concatenate([
            smile.process_file(f, start=s, end=e).to_numpy()
            for f, s, e in ((wavs[1], 0.1, 0.8), (wavs[0], None, None), (wavs[1], 0.5, 1.2))
        ])
        np.testing.assert_allclose(
            [list(r["probabilities"].values()) for r in rows],
            model.predict_proba(features), atol=1e-5,
        )
        assert rows[0]["start"] == "0.1" and rows[1]["end"] == ""

    def _segment(self, wav, table):
        """Run sherox.segment with a VAD that finds speech from 0.25 to 1.25 s."""
        from types import SimpleNamespace

        import sherox.segment as segment_module

        found = [SimpleNamespace(start=4000, samples=np.zeros(16000))]
        vad = SimpleNamespace(
            accept_waveform=lambda chunk: None, flush=lambda: None,
            empty=lambda: not found, pop=lambda: found.pop(), front=found[0])
        with patch.object(sys, "argv", ["sherox.segment", "--wav", str(wav), "--csv", str(table)]), \
             patch.object(segment_module, "_resolve_vad", return_value=""), \
             patch.object(segment_module, "build_vad", return_value=vad):
            segment_module.main()

    @pytest.mark.parametrize("channel, pitch", [(0, 115), (1, 265)])
    def test_channel_selected_before_segmentation(
            self, bundle_dir, model, smile, tmp_path, capsys, channel, pitch):
        """The workflow in SEGMENT_MODEL.md, from a 48 kHz interview to predictions."""
        interview, speaker = tmp_path / "interview.wav", tmp_path / "speaker.wav"
        both = [voice(115, 2, rate=48000), voice(265, 2, rate=48000)]
        sf.write(interview, np.column_stack(both), 48000)
        sf.write(speaker, load_audio(str(interview), RATE, channel=channel), RATE)
        table = tmp_path / "segments.csv"
        self._segment(speaker, table)
        assert "with all its channels" not in " ".join(capsys.readouterr().out.split())
        run_cli("--model-dir", bundle_dir, "--segments", table)
        [row] = json.loads(capsys.readouterr().out)["predictions"]
        assert (row["file"], row["start"], row["end"]) == (str(speaker), "0.250000", "1.250000")
        features = smile.process_file(str(speaker), start=0.25, end=1.25)
        np.testing.assert_allclose(
            list(row["probabilities"].values()), model.predict_proba(features)[0], atol=1e-5)

        expected = smile(voice(pitch, seed=1), RATE).reshape(1, -1)
        assert np.argmax(list(row["probabilities"].values())) == np.argmax(
            model.predict_proba(expected)[0])

    @pytest.mark.parametrize("rate, channels, message", [
        (RATE, 2, "expected mono audio, got 2 channels"), (48000, 1, "got 48000 Hz")])
    def test_prediction_stays_strict_about_segmented_files(
            self, bundle_dir, tmp_path, capsys, rate, channels, message):
        wav, table = tmp_path / "a.wav", tmp_path / "segments.csv"
        sf.write(wav, np.column_stack([voice(115, 2, rate=rate)] * channels), rate)
        self._segment(wav, table)
        out = " ".join(capsys.readouterr().out.split())
        assert ("with all its channels" in out) is (channels > 1)
        with pytest.raises(SystemExit):
            run_cli("--model-dir", bundle_dir, "--segments", table)
        assert message in " ".join(capsys.readouterr().err.split())

    def test_one_bad_file_writes_nothing(self, bundle_dir, wavs, tmp_path, capsys):
        out = tmp_path / "out.json"
        with pytest.raises(SystemExit) as exc:
            run_cli("--model-dir", bundle_dir, "--audio", wavs[0], "none.wav", "--output", out)
        assert exc.value.code == 1
        assert not out.exists()
        assert "none.wav" in capsys.readouterr().err

    def test_unsupported_bundle_still_accepts_features(self, bundle_dir, wavs, tmp_path, smile,
                                                       capsys):
        edit_manifest(bundle_dir, lambda m: m["features"].update(type=["mystery"]))
        with pytest.raises(SystemExit):
            run_cli("--model-dir", bundle_dir, "--audio", wavs[0])
        path = tmp_path / "f.csv"
        smile.process_files(wavs).to_csv(path, index=False)
        capsys.readouterr()
        run_cli("--model-dir", bundle_dir, "--features", path)
        doc = json.loads(capsys.readouterr().out)
        assert len(doc["predictions"]) == 4 and "feature_extractor" not in doc

    @pytest.mark.parametrize("args", [
        [], ["--audio", "a.wav", "--features", "f.csv"], ["--audio", "a.wav", "--revision", "x"],
    ])
    def test_usage_errors(self, bundle_dir, args):
        with pytest.raises(SystemExit) as exc:
            run_cli("--model-dir", bundle_dir, *args)
        assert exc.value.code == 2

    def test_config_without_input(self, bundle_dir):
        with pytest.raises(ConfigError, match="No input"):
            run_predict(PredictConfig(model_dir=str(bundle_dir)))

    def test_stdout_is_only_json(self, bundle_dir, wavs):
        """openSMILE is a C library and could write to stdout itself."""
        result = subprocess.run(
            [sys.executable, "-m", "sherox.predict", "--model-dir", str(bundle_dir),
             "--audio", wavs[0]],
            capture_output=True, check=True,
        )
        assert json.loads(result.stdout)["predictions"][0]["file"] == wavs[0]


def test_threads_give_the_same_features(bundle_dir, wavs):
    from concurrent.futures import ThreadPoolExecutor

    extractor = AudioFeatureExtractor(OnnxBundle(bundle_dir).spec)
    expected = [extractor.extract(w) for w in wavs]
    with ThreadPoolExecutor(8) as pool:
        for i, row in enumerate(pool.map(extractor.extract, wavs * 10)):
            np.testing.assert_array_equal(row, expected[i % len(wavs)])
