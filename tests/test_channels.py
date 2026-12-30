"""Tests for --channel: every command and server hears the same channel of a file.

Each channel has a tone of its own; the tests look at what arrives at the model.
"""
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf

import sherox.align as align
import sherox.asr as asr
import sherox.kws as kws
import sherox.lid as lid
import sherox.segment as segment
import sherox.sid as sid
import sherox.wake as wake
from sherox import AudioError, ConfigError
from sherox.audio import channel_count, load_audio, parse_channel, probe_audio, read_wav

TONES = (500, 1500, 2500)           # Hz; of channel 0, 1 and 2
RATES = [8000, 16000, 44100, 48000]


def tone(hz, rate=16000, seconds=1.0):
    return 0.5 * np.sin(2 * np.pi * hz * np.arange(int(rate * seconds)) / rate)


def write(path, *channels, rate=16000):
    sf.write(path, np.column_stack(channels), rate, subtype="FLOAT")
    return str(path)


@pytest.fixture(params=[16000, 44100], ids=["native rate", "resampled"])
def stereo(tmp_path, request):
    return write(tmp_path / "in.wav", *(tone(hz, request.param) for hz in TONES[:2]),
                 rate=request.param)


def heard(samples) -> dict[int, float]:
    """The amplitude of each tone in *samples* (16 kHz, one second)."""
    samples = np.asarray(samples, dtype=np.float64)[1000:15000]
    time = np.arange(1000, 15000) / 16000
    return {hz: round(2 * abs(np.mean(samples * np.exp(-2j * np.pi * hz * time))), 2)
            for hz in TONES}


ONLY = [{hz: 0.5 if hz == only else 0.0 for hz in TONES} for only in TONES]
MIX = {500: 0.25, 1500: 0.25, 2500: 0.0}


# ---------------------------------------------------------------------------
# sherox.audio
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("uploaded", [False, True], ids=["path", "bytes"])
class TestReaders:
    @staticmethod
    def _source(path, uploaded):
        return Path(path).read_bytes() if uploaded else path

    @pytest.mark.parametrize("rate", RATES)
    @pytest.mark.parametrize("count", [2, 3])
    def test_one_channel(self, tmp_path, uploaded, rate, count):
        path = write(tmp_path / "a.wav", *(tone(hz, rate) for hz in TONES[:count]), rate=rate)
        for channel in range(count):
            # At 8 kHz, 2500 Hz is close to the edge of the resampling filter.
            samples = load_audio(self._source(path, uploaded), channel=channel)
            assert heard(samples) == pytest.approx(ONLY[channel], abs=0.02)
            assert samples.dtype == np.float32 and samples.flags.c_contiguous

    @pytest.mark.parametrize("rate", RATES)
    def test_opposite_channels_cancel_only_in_a_mix(self, tmp_path, uploaded, rate):
        path = write(tmp_path / "a.wav", tone(500, rate), -tone(500, rate), rate=rate)
        source = self._source(path, uploaded)
        assert not load_audio(source, channel="mix").any()
        for channel in (0, 1):
            assert heard(load_audio(source, channel=channel)) == pytest.approx(ONLY[0], abs=0.01)

    @pytest.mark.parametrize("rate", RATES)
    def test_isolated_channel(self, tmp_path, uploaded, rate):
        path = write(tmp_path / "a.wav", 0 * tone(500, rate), tone(500, rate), rate=rate)
        source = self._source(path, uploaded)
        assert not load_audio(source, channel=0).any()
        assert heard(load_audio(source, channel=1))[500] == pytest.approx(0.5, abs=0.01)
        assert heard(load_audio(source))[500] == pytest.approx(0.25, abs=0.01)     # the default

    @pytest.mark.parametrize("rate", RATES)
    @pytest.mark.parametrize("channel", ["mix", 0, 1])
    def test_chunks_and_whole_files_agree(self, tmp_path, uploaded, rate, channel):
        path = write(tmp_path / "a.wav", *(tone(hz, rate) for hz in TONES[:2]), rate=rate)
        whole = load_audio(path, channel=channel)
        chunks = list(read_wav(self._source(path, uploaded), chunk_size=0.1, channel=channel))
        assert len(chunks) == 10
        assert np.array_equal(np.concatenate(chunks), whole)

    @pytest.mark.parametrize("rate", RATES)
    def test_mono_is_unchanged(self, tmp_path, uploaded, rate):
        path = write(tmp_path / "a.wav", tone(500, rate), rate=rate)
        source, notes = self._source(path, uploaded), []
        results = [load_audio(source, target_sr=rate, info=notes.append, channel=channel)
                   for channel in ("mix", "strict", 0)]
        expected = tone(500, rate).astype(np.float32)
        assert all(np.array_equal(samples, expected) for samples in results)
        assert notes == []

    @pytest.mark.parametrize("rate", [16000, 44100])
    @pytest.mark.parametrize("count, channel, message", [
        (1, 1, "has 1 channel: there is no channel 1"),
        (2, 2, "has 2 channels: there is no channel 2"),
        (2, 99, "there is no channel 99"),
        (2, "strict", "has 2 channels, but .* 'strict' needs mono"),
    ])
    def test_impossible_selection(self, tmp_path, uploaded, rate, count, channel, message):
        path = write(tmp_path / "a.wav", *[tone(500, rate)] * count, rate=rate)
        source = self._source(path, uploaded)
        with patch("sherox.audio._resample") as resample:
            for read in (load_audio, lambda s, channel: list(read_wav(s, channel=channel)),
                         lambda s, channel: probe_audio(s, print, channel)):
                with pytest.raises(AudioError, match=message) as error:
                    read(source, channel=channel)
                assert ("a.wav" in str(error.value)) is not uploaded
                assert "Cannot read" not in str(error.value)
        resample.assert_not_called()

    def test_selection_is_reported(self, tmp_path, uploaded):
        path = write(tmp_path / "a.wav", tone(500), tone(500))
        notes = []
        for channel in ("mix", 1):
            load_audio(self._source(path, uploaded), info=notes.append, channel=channel)
        assert notes == ["Audio has 2 channels; mixing them to mono.",
                         "Audio has 2 channels; using only channel 1 (0 is the first)."]


@pytest.mark.parametrize("value, channel", [
    (0, 0), (np.int64(1), 1), ("0", 0), (" 12 ", 12), ("mix", "mix"), ("MIX", "mix"),
    ("strict", "strict"),
])
def test_parse_channel(value, channel):
    assert parse_channel(value) == channel


@pytest.mark.parametrize("value", [-1, "-1", "1.0", 1.0, "", "left", "²", "1,2", None])
def test_parse_channel_refuses(value):
    with pytest.raises(ConfigError, match="Invalid channel"):
        parse_channel(value)


def test_channel_count(tmp_path):
    assert channel_count(write(tmp_path / "a.wav", *[tone(500)] * 3)) == 3


# ---------------------------------------------------------------------------
# Commands: each returns what the model got
# ---------------------------------------------------------------------------

def run_asr(wav, *options, model="models/x-whisper-tiny"):
    def loop(*args, **kwargs):
        fed.extend(kwargs["audio_gen"] if "audio_gen" in kwargs else args[1])

    fed = []
    with patch.object(asr, "_validate_model"), patch.object(asr, "_validate_vad", return_value=""), \
         patch.object(asr, "build_recognizer"), patch.object(asr, "build_offline_recognizer"), \
         patch.object(asr, "warmup_offline_recognizer"), patch.object(asr, "build_vad"), \
         patch.object(asr, "_json_mode", False), \
         patch.object(asr, "run_streaming", loop), \
         patch.object(asr, "run_offline_vad_streaming", loop), \
         patch("sys.argv", ["sherox.asr", "--wav", wav, "--model-dir", model, *options]):
        asr.main()
    return fed


def run_streaming_asr(wav, *options):
    return run_asr(wav, *options, model="models/zipformer-en-2023")


def run_segment(wav, *options):
    with patch.object(segment, "_resolve_vad", return_value=""), \
         patch.object(segment, "build_vad"), patch.object(segment, "run_segment") as run, \
         patch("sys.argv", ["sherox.segment", "--wav", wav, *options]):
        segment.main()
        return list(run.call_args.args[1])


def run_align(wav, *options):
    text = Path(wav).with_suffix(".txt")
    text.write_text("Hello")
    backend = MagicMock()
    backend.name = backend.model_name = "x"
    backend.align.return_value = []
    with patch.object(align, "get_backend", return_value=backend), \
         patch.object(align, "split_words", return_value=[]), \
         patch("sys.argv", ["sherox.align", "--wav", wav, "--transcript", str(text), *options]):
        align.main()
    return [backend.align.call_args.args[0]]


def run_kws(wav, *options):
    spotter = MagicMock()
    spotter.is_ready.return_value = False
    spotter.keyword_spotter.get_result.return_value = SimpleNamespace(keyword="")
    with patch.object(kws, "_validate_model"), patch.object(kws, "_build_spotter", return_value=spotter), \
         patch.object(kws, "_resolve_keywords", return_value=""), \
         patch("sys.argv", ["sherox.kws", "--wav", wav, "--keywords", "x", *options]):
        kws.main()
    return [c.args[1] for c in spotter.create_stream.return_value.accept_waveform.call_args_list]


def run_wake(wav, *options):
    model = MagicMock()
    model.predict.return_value = {}
    with patch.object(wake, "_validate_model_paths"), patch.object(wake, "_load_model", return_value=model), \
         patch("sys.argv", ["sherox.wake", "--wav", wav, "--model", "x", *options]):
        wake.main()
    return [c.args[0] / 32767 for c in model.predict.call_args_list]


def run_lid(wav, *options):
    slid = MagicMock()
    slid.compute.return_value = "en"
    with patch.object(lid, "_resolve_model", return_value=("", "")), \
         patch.object(lid, "_build_slid", return_value=slid), patch.object(lid, "_json_mode", False), \
         patch("sys.argv", ["sherox.lid", "--wav", wav, *options]):
        lid.main()
    return [slid.create_stream.return_value.accept_waveform.call_args.kwargs["waveform"]]


def run_sid(wav, *options):
    fed = []
    with patch.object(sid, "_validate_model"), patch.object(sid, "_build_extractor"), \
         patch.object(sid, "_load_speaker_file", return_value={}), patch.object(sid, "_build_manager"), \
         patch.object(sid, "_identify", lambda e, m, samples, *_: fed.append(samples) or "ann"), \
         patch("sys.argv", ["sherox.sid", "--wav", wav, *options]):
        sid.main()
    return fed


MIXES = [run_asr, run_streaming_asr, run_segment, run_align]
FIRST_CHANNEL = [run_kws, run_wake, run_lid, run_sid]
COMMANDS = MIXES + FIRST_CHANNEL


class TestCommands:
    @pytest.mark.parametrize("run", COMMANDS)
    @pytest.mark.parametrize("option, expected", [("0", ONLY[0]), ("1", ONLY[1]), ("mix", MIX)])
    def test_selection(self, stereo, capsys, run, option, expected):
        fed = run(stereo, "--channel", option)
        assert heard(np.concatenate(fed)) == pytest.approx(expected, abs=0.02)
        what = "mixing them" if option == "mix" else f"only channel {option}"
        assert f"2 channels; {'using ' * (option != 'mix')}{what}" in "".join(
            " ".join(text.split()) for text in capsys.readouterr())

    @pytest.mark.parametrize("run", COMMANDS)
    def test_default(self, stereo, run):
        expected = MIX if run in MIXES else ONLY[0]
        assert heard(np.concatenate(run(stereo))) == pytest.approx(expected, abs=0.02)

    @pytest.mark.parametrize("run", COMMANDS)
    @pytest.mark.parametrize("option, message", [
        ("2", "there is no channel 2"), ("strict", "'strict' needs mono")])
    def test_file_without_that_channel(self, stereo, capsys, run, option, message):
        with pytest.raises(SystemExit) as exit_info:
            run(stereo, "--channel", option)
        assert exit_info.value.code == 1
        assert message in " ".join(capsys.readouterr().err.split())

    @pytest.mark.parametrize("run", COMMANDS)
    def test_strict_accepts_mono(self, tmp_path, run):
        fed = run(write(tmp_path / "a.wav", tone(500)), "--channel", "strict")
        assert heard(np.concatenate(fed)) == pytest.approx(ONLY[0], abs=0.02)

    @pytest.mark.parametrize("run", COMMANDS)
    @pytest.mark.parametrize("option", ["left", "-1", "1.5"])
    def test_invalid_option(self, capsys, run, option, tmp_path):
        with pytest.raises(SystemExit) as exit_info:
            run(str(tmp_path / "a.wav"), "--channel", option)
        assert exit_info.value.code == 2
        assert f"Invalid channel '{option}'" in capsys.readouterr().err

    @pytest.mark.parametrize("run", [run_asr, run_lid])
    def test_json_output_has_no_messages(self, stereo, capsys, run):
        run(stereo, "--channel", "1", "--json")
        out, err = capsys.readouterr()
        assert all(json.loads(line) for line in out.splitlines())
        assert "using only channel 1" in " ".join(err.split())

    def test_alignment_on_stdout_has_no_messages(self, stereo, capsys):
        run_align(stereo, "--channel", "1")
        out, err = capsys.readouterr()
        assert json.loads(out)["audio"]["duration"] == 1.0
        assert "using only channel 1" in " ".join(err.split())


# ---------------------------------------------------------------------------
# Speaker identification: references and input
# ---------------------------------------------------------------------------

class _Extractor:
    """Embeds the spectrum, so that a speaker is a tone."""
    dim = 4001

    def create_stream(self):
        return MagicMock()

    def compute(self, stream):
        samples = stream.accept_waveform.call_args.kwargs["waveform"]
        return np.abs(np.fft.rfft(samples[4000:12000]))


class _Manager:
    def __init__(self, dim):
        self._speakers = {}

    def add(self, name, embedding):
        self._speakers[name] = embedding / np.linalg.norm(embedding)
        return True

    def search(self, embedding, threshold):
        embedding = embedding / np.linalg.norm(embedding)
        score, name = max((float(e @ embedding), name) for name, e in self._speakers.items())
        return name if score >= threshold else ""


class TestSpeakers:
    def _identify(self, tmp_path, wav, references, *options):
        speakers = tmp_path / "speakers.txt"
        for name, reference in references.items():
            sid.enroll_speaker(name, [reference], str(speakers))
        sherpa = SimpleNamespace(SpeakerEmbeddingManager=_Manager)
        with patch.object(sid, "_validate_model"), \
             patch.object(sid, "_build_extractor", return_value=_Extractor()), \
             patch.object(sid, "_require_sherpa_onnx", return_value=sherpa), \
             patch.object(sid, "_console") as console, \
             patch("sys.argv", ["sherox.sid", "--wav", wav, "--speaker-file", str(speakers),
                                *options]):
            sid.main()
        return console.print.call_args.args[0].split("]")[1].split("[")[0]

    @pytest.fixture
    def references(self, tmp_path):
        return {"ann": write(tmp_path / "ann.wav", tone(500), tone(900)),
                "bob": write(tmp_path / "bob.wav", tone(1500, 48000), tone(2100, 48000), rate=48000)}

    @pytest.mark.parametrize("options, name", [
        ([], "ann"), (["--channel", "0"], "ann"), (["--channel", "1"], "bob")])
    def test_same_channel_of_references_and_input(self, tmp_path, references, options, name):
        wav = write(tmp_path / "in.wav", tone(500), tone(2100))
        assert self._identify(tmp_path, wav, references, *options) == name

    def test_mono_reference_for_any_channel(self, tmp_path):
        wav = write(tmp_path / "in.wav", tone(500), tone(2100))
        references = {"cat": write(tmp_path / "cat.wav", tone(2100)),
                      "dan": write(tmp_path / "dan.wav", tone(500))}
        assert self._identify(tmp_path, wav, references, "--channel", "1") == "cat"

    def test_reference_without_that_channel(self, tmp_path, references, capsys):
        wav = write(tmp_path / "in.wav", *[tone(500)] * 3)
        with pytest.raises(SystemExit):
            self._identify(tmp_path, wav, references, "--channel", "2")
        assert "ann.wav" in "".join(capsys.readouterr().err.split())

    @pytest.mark.parametrize("options, told", [([], False), (["--channel", "1"], True)])
    def test_enrollment_tells_that_it_does_not_keep_the_channel(
            self, tmp_path, references, capsys, options, told):
        with patch("sys.argv", ["sherox.sid", "--enroll", "ann", references["ann"],
                                "--speaker-file", str(tmp_path / "s.txt"), *options]):
            sid.main()
        assert ("does not keep the channel" in " ".join(capsys.readouterr().out.split())) is told


# ---------------------------------------------------------------------------
# Servers
# ---------------------------------------------------------------------------

class TestServers:
    @pytest.fixture(params=["server", "asr_server"])
    def post(self, request):
        """Returns the response, and what the recognizer got."""
        pytest.importorskip("fastapi")
        from fastapi.testclient import TestClient

        from sherox import asr_server, server
        from sherox.config import Config

        def run_asr(_, samples, rate):
            fed.append(samples)
            return "hello"

        def post(wav, **form):
            fed.clear()
            response = client.post(
                "/transcribe", files={"file": ("a.wav", Path(wav).read_bytes())}, data=form)
            return response, fed

        fed = []
        if request.param == "server":
            module = server
            app = server._create_app(Config(offline=True), Path("/fake"))
            setup = [patch.object(server, "_startup_validate_model"),
                     patch.object(server, "_startup_validate_vad", return_value="")]
        else:
            module = asr_server
            app = asr_server._create_app(Path("/fake"), 1)
            setup = [patch.object(asr_server, "ensure_model"), nullcontext()]
        with setup[0], setup[1], patch.object(module, "build_offline_recognizer"), \
             patch.object(module, "warmup_offline_recognizer"), \
             patch.object(module, "_run_asr", run_asr), TestClient(app) as client:
            yield post

    @pytest.mark.parametrize("form, expected, used", [
        ({}, MIX, "mix"), ({"channel": "mix"}, MIX, "mix"), ({"channel": "0"}, ONLY[0], "0"),
        ({"channel": 1}, ONLY[1], "1"),
    ])
    def test_selection(self, post, stereo, form, expected, used):
        response, [samples] = post(stereo, **form)
        assert response.status_code == 200
        assert response.json()["text"] == "hello"
        assert response.headers["X-Sherox-Channel"] == used
        assert heard(samples) == pytest.approx(expected, abs=0.02)

    @pytest.mark.parametrize("channel, message", [
        ("2", "no channel 2"), ("strict", "needs mono"), ("left", "Invalid channel"), ("-1", "Invalid")])
    def test_impossible_selection_is_422(self, post, stereo, channel, message):
        response, fed = post(stereo, channel=channel)
        assert response.status_code == 422
        assert message in response.text
        assert fed == []
