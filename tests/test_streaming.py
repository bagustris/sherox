import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest

from sherox import ConfigError
from sherox.streaming import (
    _flush_tail,
    _is_dark_terminal,
    _speaker_colour,
    _rich_print,
    _dominant_speaker,
    _decode_and_print,
    _run_asr,
    _run_asr_full,
    run_offline_vad_streaming,
    run_streaming,
)


# ---------------------------------------------------------------------------
# _flush_tail
# ---------------------------------------------------------------------------

class TestFlushTail:
    def _make_recognizer(self, text: str) -> tuple:
        recognizer = MagicMock()
        stream = MagicMock()
        recognizer.create_stream.return_value = stream
        recognizer.is_ready.return_value = False
        recognizer.get_result.return_value = MagicMock(
            strip=MagicMock(return_value=text)
        )
        return recognizer, stream

    def test_returns_remaining_text(self):
        recognizer, stream = self._make_recognizer("hello world")
        assert _flush_tail(recognizer, stream, 16000) == "hello world"

    def test_appends_half_second_of_silence(self):
        recognizer, stream = self._make_recognizer("")
        _flush_tail(recognizer, stream, 16000)
        tail = stream.accept_waveform.call_args[0][1]
        assert len(tail) == 8000  # int(16000 * 0.5)
        assert np.all(tail == 0.0)

    def test_tail_silence_uses_correct_sample_rate(self):
        recognizer, stream = self._make_recognizer("")
        _flush_tail(recognizer, stream, 48000)
        tail = stream.accept_waveform.call_args[0][1]
        assert len(tail) == 24000  # int(48000 * 0.5)

    def test_decodes_remaining_frames(self):
        recognizer, stream = self._make_recognizer("")
        # Simulate two decode iterations needed
        recognizer.is_ready.side_effect = [True, True, False]
        _flush_tail(recognizer, stream, 16000)
        assert recognizer.decode_stream.call_count == 2


# ---------------------------------------------------------------------------
# run_streaming
# ---------------------------------------------------------------------------

class TestRunStreaming:
    def _make_recognizer(self):
        rec = MagicMock()
        stream = MagicMock()
        rec.create_stream.return_value = stream
        rec.is_ready.return_value = False
        return rec, stream

    def test_prints_finalized_segment_on_endpoint(self, capsys):
        rec, stream = self._make_recognizer()
        rec.get_result.return_value = MagicMock(
            strip=MagicMock(return_value="hello world")
        )
        rec.is_endpoint.return_value = True

        with patch("sherox.streaming._flush_tail", return_value=""):
            run_streaming(rec, iter([np.zeros(2560, dtype="float32")]))

        assert "hello world" in capsys.readouterr().out

    def test_empty_endpoint_does_not_print(self, capsys):
        rec, stream = self._make_recognizer()
        rec.get_result.return_value = MagicMock(strip=MagicMock(return_value=""))
        rec.is_endpoint.return_value = True

        with patch("sherox.streaming._flush_tail", return_value=""):
            run_streaming(rec, iter([np.zeros(2560, dtype="float32")]))

        assert capsys.readouterr().out.strip() == ""

    def test_partial_written_in_place(self, capsys, tty):
        rec, stream = self._make_recognizer()
        results = ["partial", "partial longer"]
        rec.get_result.side_effect = [
            MagicMock(strip=MagicMock(return_value=r)) for r in results
        ]
        rec.is_endpoint.return_value = False

        with patch("sherox.streaming._flush_tail", return_value=""):
            run_streaming(rec, iter([np.zeros(2560, dtype="float32"),
                                     np.zeros(2560, dtype="float32")]))

        out = capsys.readouterr().out
        assert "\r" in out
        assert "partial" in out

    def test_reset_called_on_endpoint(self):
        rec, stream = self._make_recognizer()
        rec.get_result.return_value = MagicMock(strip=MagicMock(return_value="text"))
        rec.is_endpoint.return_value = True

        with patch("sherox.streaming._flush_tail", return_value=""):
            run_streaming(rec, iter([np.zeros(2560, dtype="float32")]))

        rec.reset.assert_called_once_with(stream)

    def test_accepts_waveform_for_each_chunk(self):
        rec, stream = self._make_recognizer()
        rec.get_result.return_value = MagicMock(strip=MagicMock(return_value=""))
        rec.is_endpoint.return_value = False
        chunks = [np.zeros(2560, dtype="float32")] * 3

        with patch("sherox.streaming._flush_tail", return_value=""):
            run_streaming(rec, iter(chunks), sample_rate=16000)

        assert stream.accept_waveform.call_count == 3

    def test_handles_keyboard_interrupt_gracefully(self):
        rec, stream = self._make_recognizer()
        rec.get_result.return_value = MagicMock(strip=MagicMock(return_value=""))
        rec.is_endpoint.return_value = False

        def interrupt_gen():
            yield np.zeros(2560, dtype="float32")
            raise KeyboardInterrupt

        with patch("sherox.streaming._flush_tail", return_value=""):
            run_streaming(rec, interrupt_gen())  # must not propagate

    def test_flush_tail_always_called(self):
        rec, stream = self._make_recognizer()
        rec.get_result.return_value = MagicMock(strip=MagicMock(return_value=""))
        rec.is_endpoint.return_value = False

        with patch("sherox.streaming._flush_tail", return_value="") as mock_flush:
            run_streaming(rec, iter([np.zeros(2560, dtype="float32")]))

        mock_flush.assert_called_once()

    def test_mic_level_bar_shown_when_enabled(self, capsys, tty):
        rec, stream = self._make_recognizer()
        rec.get_result.return_value = MagicMock(strip=MagicMock(return_value=""))
        rec.is_endpoint.return_value = False

        with patch("sherox.streaming._flush_tail", return_value=""):
            run_streaming(
                rec,
                iter([np.ones(2560, dtype="float32") * 0.1]),
                show_mic_level=True,
            )

        assert "mic:" in capsys.readouterr().out

    def test_mic_level_bar_hidden_when_disabled(self, capsys, tty):
        rec, stream = self._make_recognizer()
        rec.get_result.return_value = MagicMock(strip=MagicMock(return_value=""))
        rec.is_endpoint.return_value = False

        with patch("sherox.streaming._flush_tail", return_value=""):
            run_streaming(
                rec,
                iter([np.ones(2560, dtype="float32") * 0.1]),
                show_mic_level=False,
            )

        assert "mic:" not in capsys.readouterr().out

    def test_final_only_suppresses_partial(self, capsys, tty):
        """When final_only=True, intermediate partial hypotheses are not printed."""
        rec, stream = self._make_recognizer()
        partials = ["partial one", "partial two longer"]
        rec.get_result.side_effect = [
            MagicMock(strip=MagicMock(return_value=p)) for p in partials
        ]
        rec.is_endpoint.return_value = False

        with patch("sherox.streaming._flush_tail", return_value=""):
            run_streaming(
                rec,
                iter([np.zeros(2560, dtype="float32"),
                      np.zeros(2560, dtype="float32")]),
                final_only=True,
            )

        out = capsys.readouterr().out
        assert "partial" not in out

    def test_final_only_still_prints_finalised_segment(self, capsys):
        """final_only must NOT suppress finalised endpoint segments."""
        rec, stream = self._make_recognizer()
        rec.get_result.return_value = MagicMock(
            strip=MagicMock(return_value="final segment")
        )
        rec.is_endpoint.return_value = True

        with patch("sherox.streaming._flush_tail", return_value=""):
            run_streaming(
                rec,
                iter([np.zeros(2560, dtype="float32")]),
                final_only=True,
            )

        assert "final segment" in capsys.readouterr().out

    def test_final_only_default_is_false(self, capsys, tty):
        """Omitting final_only keeps the previous partial-output behaviour."""
        rec, stream = self._make_recognizer()
        rec.get_result.return_value = MagicMock(
            strip=MagicMock(return_value="streaming partial")
        )
        rec.is_endpoint.return_value = False

        with patch("sherox.streaming._flush_tail", return_value=""):
            run_streaming(rec, iter([np.zeros(2560, dtype="float32")]))

        assert "streaming partial" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# run_offline_vad_streaming
# ---------------------------------------------------------------------------

class TestRunOfflineVadStreaming:
    def _make_recognizer_with_text(self, text: str):
        rec = MagicMock()
        stream = MagicMock()
        result = MagicMock()
        result.text = text
        stream.result = result
        rec.create_stream.return_value = stream
        return rec

    def test_processes_completed_speech_segment(self, capsys):
        rec = self._make_recognizer_with_text("  hello  ")
        vad = MagicMock()
        segment = MagicMock()
        segment.samples = np.ones(8000, dtype="float32").tolist()
        vad.front = segment
        # not empty once (has segment), empty after pop, empty in finally
        vad.empty.side_effect = [False, True, True]

        run_offline_vad_streaming(rec, vad, iter([np.zeros(1600, dtype="float32")]))

        assert "hello" in capsys.readouterr().out

    def test_vad_accept_waveform_called_per_chunk(self):
        rec = self._make_recognizer_with_text("")
        vad = MagicMock()
        vad.empty.return_value = True
        chunks = [np.zeros(1600, dtype="float32")] * 4

        run_offline_vad_streaming(rec, vad, iter(chunks))

        assert vad.accept_waveform.call_count == 4

    def test_vad_pop_called_after_segment_processed(self):
        rec = self._make_recognizer_with_text("")
        vad = MagicMock()
        segment = MagicMock()
        segment.samples = []
        vad.front = segment
        vad.empty.side_effect = [False, True, True]

        run_offline_vad_streaming(rec, vad, iter([np.zeros(1600, dtype="float32")]))

        vad.pop.assert_called()

    def test_flush_called_in_finally(self):
        rec = self._make_recognizer_with_text("")
        vad = MagicMock()
        vad.empty.return_value = True

        run_offline_vad_streaming(rec, vad, iter([]))

        vad.flush.assert_called_once()

    def test_flushes_buffered_segments_in_finally(self):
        rec = self._make_recognizer_with_text("buffered speech")
        vad = MagicMock()
        segment = MagicMock()
        segment.samples = np.ones(8000, dtype="float32").tolist()
        vad.front = segment
        # During iteration: empty (skip). In finally: not empty once, then empty.
        vad.empty.side_effect = [False, True]

        run_offline_vad_streaming(rec, vad, iter([]))

        vad.flush.assert_called_once()
        # pop must have been called for the buffered segment
        vad.pop.assert_called()

    def test_handles_keyboard_interrupt_gracefully(self):
        rec = self._make_recognizer_with_text("")
        vad = MagicMock()
        vad.empty.return_value = True

        def interrupt_gen():
            yield np.zeros(1600, dtype="float32")
            raise KeyboardInterrupt

        run_offline_vad_streaming(rec, vad, interrupt_gen())  # must not propagate

    def test_mic_level_bar_shown_when_enabled(self, capsys, tty):
        rec = self._make_recognizer_with_text("")
        vad = MagicMock()
        vad.empty.return_value = True

        run_offline_vad_streaming(
            rec, vad,
            iter([np.ones(1600, dtype="float32") * 0.1]),
            show_mic_level=True,
        )

        assert "mic:" in capsys.readouterr().out

    def test_vad_is_reset_for_every_file(self):
        """The VAD counts samples until reset(), so times of a second file would be shifted."""
        rec = self._make_recognizer_with_text("")
        vad = MagicMock()
        vad.empty.return_value = True

        run_offline_vad_streaming(rec, vad, iter([np.zeros(1600, dtype="float32")]))

        assert [c[0] for c in vad.method_calls[:2]] == ["reset", "accept_waveform"]

    def test_too_short_segment_never_reaches_the_recognizer(self):
        """sherpa-onnx crashes the process (SIGSEGV) on 0 or 1 samples."""
        rec = self._make_recognizer_with_text("text")
        for samples in (0, 1, 1599):
            assert _run_asr(rec, np.zeros(samples, dtype="float32"), 16000) == ""
        rec.create_stream.assert_not_called()
        assert _run_asr(rec, np.zeros(1600, dtype="float32"), 16000) == "text"

    @pytest.mark.parametrize("whisper_encoder, decoded_s", [
        ("tiny.en-encoder.onnx", [25.05, 24.95]),
        ("", [50.0]),
    ])
    def test_long_audio_is_cut_for_whisper_only(self, whisper_encoder, decoded_s):
        """Whisper ignores everything after 30 s; the cut is made where it is quiet."""
        audio = np.ones(50 * 16000, dtype="float32")
        audio[25 * 16000 : 25 * 16000 + 1600] = 0.01
        rec = MagicMock()
        rec.config.model_config.whisper.encoder = whisper_encoder
        fed = []

        def make_stream():
            n = len(fed) + 1
            stream = MagicMock()
            stream.accept_waveform.side_effect = lambda sr, x: fed.append(len(x) / sr)
            stream.result = SimpleNamespace(text=f" part{n} ", tokens=[f"t{n}"], timestamps=[1.0])
            return stream

        rec.create_stream.side_effect = make_stream
        result = _run_asr_full(rec, audio, 16000)
        assert fed == pytest.approx(decoded_s)
        parts = range(1, len(decoded_s) + 1)
        assert result.text == " ".join(f"part{n}" for n in parts)
        assert result.tokens == [f"t{n}" for n in parts]
        assert result.timestamps == pytest.approx([1.0, 26.05][: len(decoded_s)])

    def test_json_output_has_no_blank_line(self, capsys):
        vad = MagicMock()
        vad.empty.return_value = True
        run_offline_vad_streaming(MagicMock(), vad, iter([]), json_output=True)
        assert capsys.readouterr().out == ""

    def test_empty_segment_text_not_printed(self, capsys):
        rec = self._make_recognizer_with_text("   ")  # whitespace only
        vad = MagicMock()
        segment = MagicMock()
        segment.samples = np.ones(8000, dtype="float32").tolist()
        vad.front = segment
        vad.empty.side_effect = [False, True, True]

        run_offline_vad_streaming(rec, vad, iter([np.zeros(1600, dtype="float32")]))

        # "   ".strip() == "" so nothing content-ful is printed
        out = capsys.readouterr().out.strip()
        assert out == ""


# ---------------------------------------------------------------------------
# _is_dark_terminal
# ---------------------------------------------------------------------------

class TestIsDarkTerminal:
    def test_returns_true_when_no_env_var(self):
        with patch.dict("os.environ", {}, clear=True):
            # COLORFGBG not set at all — must use os.environ.get fallback
            import os
            env = {k: v for k, v in os.environ.items() if k != "COLORFGBG"}
            with patch.dict("os.environ", env, clear=True):
                result = _is_dark_terminal()
        assert result is True

    def test_dark_bg_index_zero(self):
        with patch.dict("os.environ", {"COLORFGBG": "15;0"}):
            assert _is_dark_terminal() is True

    def test_dark_bg_index_six(self):
        with patch.dict("os.environ", {"COLORFGBG": "0;6"}):
            assert _is_dark_terminal() is True

    def test_light_bg_index_seven(self):
        with patch.dict("os.environ", {"COLORFGBG": "0;7"}):
            assert _is_dark_terminal() is False

    def test_light_bg_index_fifteen(self):
        with patch.dict("os.environ", {"COLORFGBG": "15;15"}):
            assert _is_dark_terminal() is False

    def test_invalid_colorfgbg_falls_back_to_true(self):
        with patch.dict("os.environ", {"COLORFGBG": "not-a-number"}):
            assert _is_dark_terminal() is True


# ---------------------------------------------------------------------------
# _speaker_colour
# ---------------------------------------------------------------------------

class TestSpeakerColour:
    def test_returns_string(self):
        result = _speaker_colour(0)
        assert isinstance(result, str)

    def test_cycles_through_palette(self):
        c0 = _speaker_colour(0)
        c1 = _speaker_colour(1)
        assert c0 != c1

    def test_modulo_wraps(self):
        from sherox.streaming import _SPEAKER_COLOURS
        length = len(_SPEAKER_COLOURS)
        assert _speaker_colour(0) == _speaker_colour(length)


# ---------------------------------------------------------------------------
# _rich_print
# ---------------------------------------------------------------------------

class TestRichPrint:
    def test_plain_print_no_speaker(self, capsys):
        _rich_print("hello world")
        assert "hello world" in capsys.readouterr().out

    def test_with_speaker_id_colour_only(self, capsys):
        _rich_print("some text", speaker_id=0, show_speaker_tag=False)
        assert "some text" in capsys.readouterr().out

    def test_with_speaker_id_and_tag(self, capsys):
        _rich_print("tagged text", speaker_id=1, show_speaker_tag=True)
        out = capsys.readouterr().out
        assert "tagged text" in out
        assert "Speaker 1" in out

    def test_no_tag_when_show_speaker_tag_false(self, capsys):
        _rich_print("no tag here", speaker_id=2, show_speaker_tag=False)
        out = capsys.readouterr().out
        assert "Speaker" not in out

    def test_long_text_stays_on_one_line_when_not_a_terminal(self, capsys):
        text = "word " * 40 + "end"
        _rich_print(text)
        _rich_print(text, speaker_id=1)
        assert capsys.readouterr().out == f"  {text}\n" * 2


# ---------------------------------------------------------------------------
# _dominant_speaker
# ---------------------------------------------------------------------------

class TestDominantSpeaker:
    def _make_result(self, segments):
        """segments: list of (speaker, start, end)"""
        result = MagicMock()
        segs = []
        for speaker, start, end in segments:
            seg = MagicMock()
            seg.speaker = speaker
            seg.start = start
            seg.end = end
            segs.append(seg)
        result.sort_by_start_time.return_value = segs
        return result

    def test_returns_zero_for_empty_segments(self):
        result = self._make_result([])
        assert _dominant_speaker(result) == 0

    def test_returns_speaker_with_most_time(self):
        result = self._make_result([
            (0, 0.0, 2.0),  # speaker 0: 2 seconds
            (1, 2.0, 3.0),  # speaker 1: 1 second
        ])
        assert _dominant_speaker(result) == 0

    def test_multiple_segments_same_speaker(self):
        result = self._make_result([
            (0, 0.0, 1.0),
            (1, 1.0, 1.5),
            (0, 1.5, 3.0),  # speaker 0 total: 2.5 seconds
        ])
        assert _dominant_speaker(result) == 0


# ---------------------------------------------------------------------------
# run_streaming — decode_stream when is_ready=True
# ---------------------------------------------------------------------------

class TestRunStreamingIsReady:
    def test_decode_stream_called_when_is_ready(self):
        rec = MagicMock()
        stream = MagicMock()
        rec.create_stream.return_value = stream
        # is_ready returns True once, then False (to exit the while loop)
        rec.is_ready.side_effect = [True, False]
        rec.get_result.return_value = MagicMock(strip=MagicMock(return_value=""))
        rec.is_endpoint.return_value = False

        with patch("sherox.streaming._flush_tail", return_value=""):
            run_streaming(rec, iter([np.zeros(2560, dtype="float32")]))

        rec.decode_stream.assert_called_once_with(stream)


# ---------------------------------------------------------------------------
# run_streaming — show_mic_level clear at endpoint with text
# ---------------------------------------------------------------------------

class TestRunStreamingMicLevelEndpoint:
    def test_clears_mic_level_line_at_endpoint_with_text(self, capsys, tty):
        rec = MagicMock()
        rec.is_ready.return_value = False
        rec.get_result.side_effect = ["", "text"]
        rec.is_endpoint.side_effect = [False, True]

        with patch("sherox.streaming._flush_tail", return_value=""):
            run_streaming(
                rec,
                iter([np.ones(2560, dtype="float32") * 0.1] * 2),
                show_mic_level=True,
            )

        bar, after = capsys.readouterr().out.split("text")[0].rsplit("0.1000", 1)
        assert "mic:" in bar
        assert after.endswith(" \r  ")     # blanked before the text is printed


# ---------------------------------------------------------------------------
# run_streaming — one queue for finished utterances
# ---------------------------------------------------------------------------

class _FakeOnlineRecognizer:
    """Turns each chunk into the word given for it; "" is silence that ends the utterance."""

    def __init__(self, *words):
        self.words = list(words)

    def create_stream(self):
        self.said = []
        return self

    def accept_waveform(self, sample_rate, chunk):
        self.said.append(self.words.pop(0) if self.words else "")

    def is_ready(self, stream):
        return False

    def get_result(self, stream):
        return " ".join(w for w in self.said if w)

    def get_result_all(self, stream):
        words = [w for w in self.said if w]
        return SimpleNamespace(tokens=words, timestamps=[float(i) for i in range(len(words))])

    def is_endpoint(self, stream):
        return self.said[-1] == ""

    def reset(self, stream):
        self.said = []


def _turns(speaker):
    return SimpleNamespace(
        sort_by_start_time=lambda: [SimpleNamespace(start=0.0, end=1.0, speaker=speaker)]
    )


def _seconds(count):
    return iter([np.ones(16000, dtype="float32")] * count)


class TestRunStreamingUtterances:
    def test_last_utterance_without_endpoint_reaches_the_subtitles(self, capsys):
        subtitles = []
        rec = _FakeOnlineRecognizer("one", "", "two", "three")
        run_streaming(rec, _seconds(4), subtitles=subtitles)
        assert subtitles == [(0.0, 2.0, "one"), (2.0, 4.0, "two three")]
        assert capsys.readouterr().out.count("two three") == 1

    def test_last_utterance_gets_speaker_and_punctuation(self, capsys):
        diarization = SimpleNamespace(process=lambda samples: _turns(1))
        punctuation = SimpleNamespace(add_punctuation=lambda text: text + ".")
        run_streaming(
            _FakeOnlineRecognizer("tail"), _seconds(1), diarization=diarization,
            punctuation=punctuation, show_speaker_tag=True, no_color=True,
        )
        assert "[Speaker 1] tail." in capsys.readouterr().out

    def test_every_utterance_is_diarized_while_the_worker_is_busy(self, capsys):
        started, release = threading.Event(), threading.Event()
        lengths = []

        def process(samples):
            lengths.append(len(samples))
            started.set()
            assert release.wait(5)
            return _turns(len(lengths))

        def audio():
            for i, chunk in enumerate(_seconds(5)):
                if i == 4:
                    assert started.wait(5)
                    release.set()
                yield chunk

        subtitles = []
        run_streaming(
            _FakeOnlineRecognizer("one", "", "two", "", "three"), audio(),
            diarization=SimpleNamespace(process=process), show_speaker_tag=True,
            subtitles=subtitles, no_color=True,
        )
        out = capsys.readouterr().out
        lines = [line.strip() for line in out.splitlines() if line.strip()]
        assert lines == ["[Speaker 1] one", "[Speaker 2] two", "[Speaker 3] three"]
        assert [text for _, _, text in subtitles] == ["one", "two", "three"]
        assert lengths == [32000, 32000, 16000]

    def test_word_timestamps_belong_to_the_printed_utterance(self, capsys):
        run_streaming(
            _FakeOnlineRecognizer("one", "two", "", "three"), _seconds(4), word_timestamps=True,
        )
        out = capsys.readouterr().out
        assert "[one@0.00s  two@1.00s]" in out
        assert "[three@0.00s]" in out

    def test_no_control_characters_when_not_a_terminal(self, capsys):
        run_streaming(
            _FakeOnlineRecognizer("one", "two", "", "three"), _seconds(4), show_mic_level=True,
        )
        out = capsys.readouterr().out
        assert "\r" not in out
        assert "mic:" not in out
        assert out == "  one two\n  three\n\n"

    def test_json_output_is_only_json(self, capsys, tty):
        run_streaming(
            _FakeOnlineRecognizer("one", "", "two"), _seconds(3), json_output=True,
            show_mic_level=True,
        )
        lines = capsys.readouterr().out.splitlines()
        assert [_json.loads(line)["text"] for line in lines] == ["one", "two"]


# ---------------------------------------------------------------------------
# run_streaming — diarization paths
# ---------------------------------------------------------------------------

class TestRunStreamingDiarization:
    def _make_recognizer(self, text="hello"):
        rec = MagicMock()
        stream = MagicMock()
        rec.create_stream.return_value = stream
        rec.is_ready.return_value = False
        rec.get_result.return_value = MagicMock(strip=MagicMock(return_value=text))
        rec.is_endpoint.return_value = True
        return rec, stream

    def test_diarization_submits_on_endpoint(self):
        rec, stream = self._make_recognizer("hello world")
        diarization = MagicMock()

        mock_future = MagicMock()
        mock_future.done.return_value = True
        diar_result = MagicMock()
        diar_result.sort_by_start_time.return_value = []
        mock_future.result.return_value = diar_result

        mock_executor = MagicMock()
        mock_executor.submit.return_value = mock_future

        with patch("sherox.streaming._flush_tail", return_value=""), \
             patch("sherox.streaming.ThreadPoolExecutor", return_value=mock_executor):
            run_streaming(
                rec,
                iter([np.ones(2560, dtype="float32")]),
                diarization=diarization,
            )

        mock_executor.submit.assert_called()

    def test_flush_pending_called_with_done_future_in_finally(self, capsys):
        """The result from a completed future is used to colour the output."""
        rec, stream = self._make_recognizer("final text")
        diarization = MagicMock()

        mock_future = MagicMock()
        mock_future.done.return_value = True
        diar_result = MagicMock()
        diar_result.sort_by_start_time.return_value = []
        mock_future.result.return_value = diar_result

        mock_executor = MagicMock()
        mock_executor.submit.return_value = mock_future

        with patch("sherox.streaming._flush_tail", return_value=""), \
             patch("sherox.streaming.ThreadPoolExecutor", return_value=mock_executor):
            run_streaming(
                rec,
                iter([np.ones(2560, dtype="float32")]),
                diarization=diarization,
            )

        # The pending_text "final text" should eventually be printed
        assert "final text" in capsys.readouterr().out

    def test_flush_pending_with_future_exception_logs_debug(self, capsys):
        """Exception from diarization future is logged, not raised."""
        rec, stream = self._make_recognizer("hello")
        diarization = MagicMock()

        mock_future = MagicMock()
        mock_future.done.return_value = True
        mock_future.result.side_effect = RuntimeError("diarization error")

        mock_executor = MagicMock()
        mock_executor.submit.return_value = mock_future

        with patch("sherox.streaming._flush_tail", return_value=""), \
             patch("sherox.streaming.ThreadPoolExecutor", return_value=mock_executor), \
             patch("sherox.streaming.logging.debug") as mock_log:
            run_streaming(
                rec,
                iter([np.ones(2560, dtype="float32")]),
                diarization=diarization,
            )

        # logging.debug should have been called for the exception
        mock_log.assert_called()

    def test_audio_buf_populated_with_diarization(self):
        """audio_buf is accumulated when diarization is enabled."""
        rec, stream = self._make_recognizer("hello")
        diarization = MagicMock()

        mock_future = MagicMock()
        mock_future.done.return_value = True
        diar_result = MagicMock()
        diar_result.sort_by_start_time.return_value = []
        mock_future.result.return_value = diar_result

        mock_executor = MagicMock()
        mock_executor.submit.return_value = mock_future

        with patch("sherox.streaming._flush_tail", return_value=""), \
             patch("sherox.streaming.ThreadPoolExecutor", return_value=mock_executor):
            run_streaming(
                rec,
                iter([np.ones(2560, dtype="float32")]),
                diarization=diarization,
            )

        # submit must have been called (audio_buf was populated and concatenated)
        mock_executor.submit.assert_called()


# ---------------------------------------------------------------------------
# _decode_and_print — with diarization
# ---------------------------------------------------------------------------

class TestDecodeAndPrint:
    def test_with_diarization_and_text(self, capsys):
        rec = MagicMock()
        stream = MagicMock()
        result = MagicMock()
        result.text = "diar text"
        stream.result = result
        rec.create_stream.return_value = stream

        diarization = MagicMock()
        executor = MagicMock()

        asr_future = MagicMock()
        asr_future.result.return_value = "diar text"

        diar_result = MagicMock()
        diar_result.sort_by_start_time.return_value = []
        diar_future = MagicMock()
        diar_future.result.return_value = diar_result

        executor.submit.side_effect = [asr_future, diar_future]

        _decode_and_print(rec, np.zeros(8000, dtype="float32"), 16000, diarization, executor)

        assert "diar text" in capsys.readouterr().out

    def test_with_diarization_and_empty_text(self, capsys):
        rec = MagicMock()
        stream = MagicMock()
        result = MagicMock()
        result.text = ""
        stream.result = result
        rec.create_stream.return_value = stream

        diarization = MagicMock()
        executor = MagicMock()

        asr_future = MagicMock()
        asr_future.result.return_value = ""

        diar_result = MagicMock()
        diar_future = MagicMock()
        diar_future.result.return_value = diar_result

        executor.submit.side_effect = [asr_future, diar_future]

        _decode_and_print(rec, np.zeros(8000, dtype="float32"), 16000, diarization, executor)

        # Empty text should not be printed
        assert capsys.readouterr().out.strip() == ""


# ---------------------------------------------------------------------------
# run_offline_vad_streaming — diarization executor shutdown
# ---------------------------------------------------------------------------

class TestRunOfflineVadStreamingDiarization:
    def test_executor_shutdown_called_with_diarization(self):
        rec = MagicMock()
        stream = MagicMock()
        result = MagicMock()
        result.text = ""
        stream.result = result
        rec.create_stream.return_value = stream

        vad = MagicMock()
        vad.empty.return_value = True

        diarization = MagicMock()
        mock_executor = MagicMock()

        with patch("sherox.streaming.ThreadPoolExecutor", return_value=mock_executor):
            run_offline_vad_streaming(
                rec, vad, iter([]), diarization=diarization
            )

        mock_executor.shutdown.assert_called_once_with(wait=True)


# ---------------------------------------------------------------------------
# Subtitle writers
# ---------------------------------------------------------------------------

from sherox.streaming import write_srt, write_vtt, write_txt


class TestWriteSrt:
    def test_writes_correctly_formatted_srt(self, tmp_path):
        subtitles = [(0.0, 1.5, "Hello world"), (2.0, 3.0, "Goodbye")]
        out = str(tmp_path / "out.srt")
        write_srt(subtitles, out)
        text = open(out).read()
        assert "1\n" in text
        assert "00:00:00,000 --> 00:00:01,500" in text
        assert "Hello world" in text
        assert "2\n" in text
        assert "00:00:02,000 --> 00:00:03,000" in text
        assert "Goodbye" in text

    def test_times_are_rounded_not_cut(self, tmp_path):
        out = tmp_path / "out.srt"
        write_srt([(2.3, 59.9996, "Hi")], str(out))     # 2.3 % 1 is 0.29999999999999982
        assert "00:00:02,300 --> 00:01:00,000" in out.read_text(encoding="utf-8")

    def test_empty_subtitles_creates_file(self, tmp_path):
        out = str(tmp_path / "empty.srt")
        write_srt([], out)
        assert open(out).read() == ""


class TestWriteVtt:
    def test_starts_with_webvtt_header(self, tmp_path):
        out = str(tmp_path / "out.vtt")
        write_vtt([(0.0, 1.0, "Hi")], out)
        text = open(out).read()
        assert text.startswith("WEBVTT")

    def test_formats_timestamps(self, tmp_path):
        out = str(tmp_path / "out.vtt")
        write_vtt([(3661.5, 3662.0, "Late")], out)
        text = open(out).read()
        # 3661.5s = 1h01m01.500s
        assert "01:01:01.500 --> 01:01:02.000" in text


class TestWriteTxt:
    def test_writes_one_line_per_segment(self, tmp_path):
        out = str(tmp_path / "out.txt")
        write_txt([(0.0, 1.0, "Line one"), (1.0, 2.0, "Line two")], out)
        lines = open(out).read().splitlines()
        assert lines == ["Line one", "Line two"]

    def test_empty_subtitles_creates_empty_file(self, tmp_path):
        out = str(tmp_path / "empty.txt")
        write_txt([], out)
        assert open(out).read() == ""


@pytest.mark.parametrize("writer, name", [(write_srt, "a.srt"), (write_vtt, "a.vtt"), (write_txt, "a.txt")])
class TestSubtitleFiles:
    def test_creates_missing_folders(self, writer, name, tmp_path):
        out = tmp_path / "new" / "dir" / name
        writer([(0.0, 1.0, "Hi")], str(out))
        assert "Hi" in out.read_text(encoding="utf-8")

    def test_unwritable_path_is_a_config_error(self, writer, name, tmp_path):
        (tmp_path / "file").write_text("")
        with pytest.raises(ConfigError, match="Could not write output"):
            writer([(0.0, 1.0, "Hi")], str(tmp_path / "file" / name))


# ---------------------------------------------------------------------------
# _emit_segment
# ---------------------------------------------------------------------------

import json as _json
from sherox.streaming import _emit_segment
from rich.console import Console as _Console


class TestEmitSegment:
    """Tests for _emit_segment() — the unified segment output helper."""

    def _plain_console(self) -> _Console:
        return _Console(no_color=True, highlight=False, markup=False)

    def test_json_output_no_speaker(self, capsys):
        _emit_segment("hello world", 0.0, 1.5, None, False, json_output=True, console=self._plain_console())
        out = capsys.readouterr().out.strip()
        obj = _json.loads(out)
        assert obj == {"type": "segment", "text": "hello world", "start": 0.0, "end": 1.5}

    def test_json_output_with_speaker(self, capsys):
        _emit_segment("hi", 1.0, 2.0, 3, False, json_output=True, console=self._plain_console())
        obj = _json.loads(capsys.readouterr().out.strip())
        assert obj["speaker"] == 3
        assert obj["text"] == "hi"

    def test_json_output_rounds_timestamps(self, capsys):
        _emit_segment("x", 1.23456789, 2.9876543, None, False, json_output=True, console=self._plain_console())
        obj = _json.loads(capsys.readouterr().out.strip())
        assert obj["start"] == 1.235
        assert obj["end"] == 2.988

    def test_json_speaker_key_absent_when_no_diarization(self, capsys):
        _emit_segment("text", 0.0, 1.0, None, False, json_output=True, console=self._plain_console())
        obj = _json.loads(capsys.readouterr().out.strip())
        assert "speaker" not in obj

    def test_plain_output_contains_text(self, capsys):
        console = _Console(highlight=False, markup=False)
        _emit_segment("hello", 0.0, 1.0, None, False, json_output=False, console=console)
        out = capsys.readouterr().out
        assert "hello" in out

    def test_json_type_field_is_segment(self, capsys):
        _emit_segment("test", 0.0, 0.5, None, False, json_output=True, console=self._plain_console())
        obj = _json.loads(capsys.readouterr().out.strip())
        assert obj["type"] == "segment"


# ---------------------------------------------------------------------------
# run_streaming json_output / no_color integration
# ---------------------------------------------------------------------------

class TestRunStreamingJsonOutput:
    """Integration tests for --json and --no-color in the online streaming loop."""

    def _make_recognizer(self, text: str):
        """Return a mock recognizer that yields one endpoint with *text*."""
        recognizer = MagicMock()
        stream = MagicMock()
        recognizer.create_stream.return_value = stream
        recognizer.is_ready.return_value = False

        call_count = [0]

        def is_endpoint(s):
            call_count[0] += 1
            return call_count[0] == 1

        recognizer.is_endpoint.side_effect = is_endpoint
        recognizer.get_result.return_value = MagicMock(strip=MagicMock(return_value=text))
        return recognizer, stream

    def _audio_gen(self, sr=16000):
        yield np.zeros(sr, dtype=np.float32)  # one second of silence

    def test_json_output_emits_json_line(self, capsys):
        recognizer, _ = self._make_recognizer("hello test")
        run_streaming(recognizer, self._audio_gen(), sample_rate=16000, json_output=True)
        lines = [l for l in capsys.readouterr().out.split("\n") if l.strip()]
        json_lines = []
        for line in lines:
            try:
                json_lines.append(_json.loads(line))
            except _json.JSONDecodeError:
                pass
        assert any(obj.get("type") == "segment" and "hello test" in obj.get("text", "") for obj in json_lines)

    def test_json_output_suppresses_partials(self, capsys, tty):
        """Partial hypothesis writes (\r lines) must not appear in json_output mode."""
        recognizer = MagicMock()
        stream = MagicMock()
        recognizer.create_stream.return_value = stream
        recognizer.is_ready.return_value = False
        recognizer.is_endpoint.return_value = False
        recognizer.get_result.return_value = MagicMock(strip=MagicMock(return_value="partial"))

        audio = (np.zeros(160, dtype=np.float32) for _ in range(2))
        run_streaming(recognizer, audio, sample_rate=16000, json_output=True)
        out = capsys.readouterr().out
        assert "\r" not in out


class TestRunOfflineVadStreamingJsonOutput:
    """Integration tests for json_output in the offline VAD loop."""

    def _make_recognizer_offline(self, text: str):
        recognizer = MagicMock()
        result = MagicMock()
        result.text = text
        result.tokens = []
        result.timestamps = []
        full_result = MagicMock()
        full_result.text = text
        full_result.tokens = []
        full_result.timestamps = []
        recognizer.create_stream.return_value = MagicMock()
        recognizer.decode_stream.return_value = None
        recognizer.create_stream.return_value.result = result
        return recognizer

    def test_json_output_offline(self, capsys):
        """Each VAD segment should produce a JSON line."""
        recognizer = MagicMock()
        vad = MagicMock()
        vad.empty.side_effect = [False, True, True]
        seg = MagicMock()
        seg.samples = [0.0] * 16000
        setattr(seg, "start", 0)
        vad.front = seg

        from concurrent.futures import Future
        fut = Future()
        from sherox.streaming import _ASRResult, _TimedASRResult
        fut.set_result(
            _TimedASRResult(
                _ASRResult(text="offline text", tokens=[], timestamps=[]), 0.0, 0.0
            )
        )

        with patch("sherox.streaming.ThreadPoolExecutor") as mock_exec_cls:
            mock_exec = MagicMock()
            mock_exec_cls.return_value.__enter__ = MagicMock(return_value=mock_exec)
            mock_exec_cls.return_value = mock_exec
            mock_exec.submit.return_value = fut
            mock_exec.shutdown.return_value = None

            audio = iter([np.zeros(160, dtype=np.float32)])
            run_offline_vad_streaming(
                recognizer, vad, audio, sample_rate=16000, json_output=True
            )

        lines = capsys.readouterr().out.split("\n")
        json_lines = []
        for line in lines:
            line = line.strip()
            if line:
                try:
                    json_lines.append(_json.loads(line))
                except _json.JSONDecodeError:
                    pass
        # Verify at least one segment JSON line was emitted
        assert any(obj.get("type") == "segment" for obj in json_lines)


# ---------------------------------------------------------------------------
# JSON timestamp correctness
# ---------------------------------------------------------------------------

class TestJsonTimestamps:
    """Verify that segment start/end timestamps span the full utterance, not just
    the final chunk, and are never negative."""

    def _make_recognizer_multi_chunk(self, text: str, endpoint_on: int):
        """Return a mock recognizer that fires endpoint on the Nth is_endpoint call."""
        recognizer = MagicMock()
        stream = MagicMock()
        recognizer.create_stream.return_value = stream
        recognizer.is_ready.return_value = False
        call_count = [0]

        def is_endpoint(s):
            call_count[0] += 1
            return call_count[0] == endpoint_on

        recognizer.is_endpoint.side_effect = is_endpoint
        recognizer.get_result.return_value = MagicMock(strip=MagicMock(return_value=text))
        return recognizer, stream

    def test_first_segment_start_is_non_negative(self, capsys):
        """First segment must have start >= 0."""
        recognizer, _ = self._make_recognizer_multi_chunk("hello", endpoint_on=1)
        # One chunk of 1 second
        audio = iter([np.zeros(16000, dtype=np.float32)])
        with patch("sherox.streaming._flush_tail", return_value=""):
            run_streaming(recognizer, audio, sample_rate=16000, json_output=True)
        lines = [l.strip() for l in capsys.readouterr().out.split("\n") if l.strip()]
        objs = [_json.loads(l) for l in lines if l.startswith("{")]
        segs = [o for o in objs if o.get("type") == "segment"]
        assert segs, "No segment emitted"
        assert segs[0]["start"] >= 0.0, f"start is negative: {segs[0]['start']}"

    def test_multi_chunk_segment_spans_full_utterance(self, capsys):
        """Utterance spanning 3 chunks of 0.5s each: end should be ~1.5s."""
        chunk_size = 8000   # 0.5 s @ 16 kHz
        recognizer, _ = self._make_recognizer_multi_chunk("three chunks", endpoint_on=3)
        audio = iter([np.zeros(chunk_size, dtype=np.float32)] * 3)
        with patch("sherox.streaming._flush_tail", return_value=""):
            run_streaming(recognizer, audio, sample_rate=16000, json_output=True)
        lines = [l.strip() for l in capsys.readouterr().out.split("\n") if l.strip()]
        objs = [_json.loads(l) for l in lines if l.startswith("{")]
        segs = [o for o in objs if o.get("type") == "segment"]
        assert segs, "No segment emitted"
        seg = segs[0]
        assert seg["start"] == 0.0, f"expected start=0.0, got {seg['start']}"
        assert abs(seg["end"] - 1.5) < 0.01, f"expected end≈1.5, got {seg['end']}"

    def test_second_segment_start_is_after_first_end(self, capsys):
        """Second utterance start must be >= first utterance end (no overlap)."""
        recognizer = MagicMock()
        stream = MagicMock()
        recognizer.create_stream.return_value = stream
        recognizer.is_ready.return_value = False
        endpoint_calls = [0]

        def is_endpoint(s):
            endpoint_calls[0] += 1
            # fire endpoint on chunk 2 and chunk 4
            return endpoint_calls[0] in (2, 4)

        recognizer.is_endpoint.side_effect = is_endpoint
        recognizer.get_result.return_value = MagicMock(strip=MagicMock(return_value="word"))

        chunk_size = 8000  # 0.5s
        audio = iter([np.zeros(chunk_size, dtype=np.float32)] * 4)
        with patch("sherox.streaming._flush_tail", return_value=""):
            run_streaming(recognizer, audio, sample_rate=16000, json_output=True)
        lines = [l.strip() for l in capsys.readouterr().out.split("\n") if l.strip()]
        objs = [_json.loads(l) for l in lines if l.startswith("{")]
        segs = [o for o in objs if o.get("type") == "segment"]
        assert len(segs) >= 2, f"Expected two segments, got: {segs}"
        assert segs[1]["start"] >= segs[0]["end"], (
            f"Overlapping segments: {segs[0]} / {segs[1]}"
        )

    def test_last_segment_ends_with_the_audio(self, capsys):
        """The segment flushed after the audio has the times of its utterance."""
        run_streaming(
            _FakeOnlineRecognizer("one", "", "tail"), _seconds(3), json_output=True,
        )
        obj = _json.loads(capsys.readouterr().out.splitlines()[-1])
        assert obj["start"] == 2.0
        assert obj["end"] == 3.0

