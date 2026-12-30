[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/bagustris/live-asr-sherpa)

# Sherox: Speech AI Inference Toolkit

*Minimal, light, live speech recognition (and others) on Local PC*

A terminal-based toolkit originally built with [**SHER**rpa-**O**nn**X**](https://github.com/k2-fsa/sherpa-onnx). Transcribe speech in real-time from your microphone or offline from WAV files — no GPU required. Also supports speaker diarization, speaker identification, TTS, language identification, keyword spotting, wake-word detection, and speech segmentation.

Documentation: https://deepwiki.com/bagustris/live-asr-sherpa

Supported tasks:  
- Automatic Speech Recognition (ASR): `sherox.asr` (with optional diarization)
- Speaker Identification (SID): `sherox.sid`
- Text-to-Speech (TTS): `sherox.tts`
- Language Identification (LID): `sherox.lid`
- Keyword Spotting (KWS): `sherox.kws`
- Wake-word Detection: `sherox.wake`
- Speech Segmentation: `sherox.segment`
- Forced Alignment (word, mora and phone timestamps, transcript check): `sherox.align`
- Classification/regression from audio or features with exported ONNX bundles (e.g. from Nkululeko): `sherox.predict`

## Features

- **Real-time microphone transcription** — partial hypotheses update live with <500 ms latency
- **Offline WAV transcription** — process audio files through the same pipeline
- **Speaker diarization** — colour-coded per-speaker output; ASR and diarization run concurrently to keep latency low
- **Speaker identification** — enroll speakers via microphone or WAV files and identify them in real-time using neural embeddings
- **Unified model loading** — all sherpa-onnx model families supported via a single `--model-type` flag
- **CPU-optimized** — runs efficiently on any modern CPU using ONNX Runtime
- **GPU support** — to run on the network/server 
- **Auto model download** — fetches default models on first run
- **Endpoint detection** — intelligently segments speech with configurable silence rules
- **Wake-word detection** — run custom `livekit-wakeword` ONNX triggers from a microphone or WAV file
- **Rich terminal output** — colour-coded speaker labels and styled status messages via the `rich` library
- **Pytorch free** — targetting ONNX format, avoid whole pytorch when possible  

## Prerequisites

- Python 3.11+
- A working microphone (for `--mic` mode)
- Linux recommended (Ubuntu compatible)

## Getting Started

### 1. Install

```bash
# activate venv 
source .venv/bin/activate 

# install audiokit 
uv pip install git+https://github.com/bagustris/audiokit  
uv pip install -e .
```

> **Note:** This installs all dependencies and registers the `sherox`, `sherox.asr`, `sherox.sid`, `sherox.segment`, `sherox.align`, `sherox.predict`, `sherox.predict_server`, `sherox.tts`, `sherox.kws`, `sherox.wake`, `sherox.lid`, `sherox.server`, and `sherox.models` CLI commands.
>
> Japanese TTS uses the `piper-plus` backend rather than `sherpa-onnx`. Install it with:
> ```bash
> uv pip install -e '.[tts-ja]'
> ```

### 2. Run ASR

**Microphone mode** — stream and transcribe live audio:

```bash
sherox.asr --mic
```

**WAV file mode** — transcribe a pre-recorded file:

```bash
sherox.asr --wav path/to/audio.wav
```

> [!NOTE]
> WAV, FLAC, OGG and MP3 files of any sample rate work: audio is resampled to 16 kHz. The same goes for `sherox.segment`, `sherox.align`, `sherox.sid`, `sherox.lid`, `sherox.kws`, `sherox.wake` and the ASR servers. Files with several channels: see [below](#files-with-several-channels). Convert other formats, such as M4A or video, with:
> ```bash
> ffmpeg -i input.m4a output.wav
> ```

The default English Parakeet int8 model is downloaded automatically on first run.

### Files with several channels

Recordings of interviews and calls often have each speaker on a channel of their own. `--channel` selects what the models hear:

| `--channel` | Audio used |
|---|---|
| `0`, `1`, … | Only this channel; `0` is the first. An error if the file does not have it |
| `mix` | The average of all channels. Sound that is inverted between channels cancels out |
| `strict` | Mono files only; several channels are an error |

```bash
sherox.asr --wav interview.wav --channel 0      # the first speaker
sherox.asr --wav interview.wav --channel 1      # the second one
```

| Command | Default |
|---|---|
| `sherox.asr`, `sherox.segment`, `sherox.align`, `POST /transcribe` of `sherox.server` and `sherox.asr_server` | `mix` |
| `sherox.sid`, `sherox.lid`, `sherox.kws`, `sherox.wake` | `0` |
| `sherox.predict`, `sherox.predict_server` | Always strict, no option: see [selecting a channel for prediction](SEGMENT_MODEL.md#one-channel-of-a-recording-for-sheroxpredict) |

Mono files sound the same with every setting. For a file with several channels, a message tells what is used; with `--json`, and in `sherox.align`, it goes to stderr. The servers take a form field, and name the selection in the `X-Sherox-Channel` header:

```bash
curl localhost:8000/transcribe -F file=@interview.wav -F channel=1
```

In Python: `load_audio("interview.wav", channel=1)` from `sherox.audio`, or the `channel` field of `Config`, `SegmentConfig`, `SidConfig`, `LidConfig`, `KwsConfig` and `WakeConfig`.

## Speaker Diarization

Add `--diarization` to any command to colour-code the transcript by speaker. Two lightweight models are downloaded automatically on first use (~7 MB segmentation + ~23 MB embedding):

See [DIARIZATION_MODEL.md](DIARIZATION_MODEL.md) for the diarization model files, defaults, and manual override paths.

```bash
# Microphone with diarization (auto-downloads all models)
sherox.asr --mic --offline --diarization

# With a known speaker count for better accuracy
sherox.asr --mic --offline --diarization --num-speakers 2

# Show [Speaker N] prefix in addition to colour
sherox.asr --mic --offline --diarization --speaker-tag

# WAV file with diarization
sherox.asr --wav meeting.wav --offline --diarization --num-speakers 3
```

Each speaker's transcript is printed in a distinct colour:

```
  [Speaker 00] Good morning everyone.
  [Speaker 01] Thanks for joining the call.
  [Speaker 00] Let's get started.
```

Diarization and ASR run **concurrently** (using a background thread pool), so the combined latency is approximately `max(ASR_time, diarization_time)` rather than the sum.

## Speaker Identification

`sherox.sid` identifies known speakers from a reference database using neural speaker embeddings. The default model (`nemo_en_titanet_large.onnx`, ~96 MB) is downloaded automatically on first run.

### 1. Enroll speakers

**From microphone** — speak for a few seconds, press Ctrl+C when done:

```bash
# Saves recordings as alice_mic_enroll_001.wav alongside speakers.txt
sherox.sid --enroll-mic alice
```

**From WAV files** — point to existing recordings:

```bash
sherox.sid --enroll alice ref1.wav ref2.wav
```

Both modes append entries to `speakers.txt` (default, created if absent). Duplicate `name+path` pairs are silently skipped. Multiple WAV files for the same speaker are averaged into a single embedding.

The speaker file format (one `name /path/wav` per line; a name with spaces needs a tab before the path):

```
alice /path/to/alice_mic_enroll_001.wav
bob   /path/to/bob1.wav
```

### 2. Identify

**Microphone mode** — real-time identification (VAD-segmented):

```bash
sherox.sid --mic
```

**WAV file mode** — identify speaker in a recording:

```bash
sherox.sid --wav audio.wav
```

Each identified speaker is printed in a distinct colour; audio that does not match any registered speaker prints as `unknown`.

**Options:**

```
--enroll-mic NAME      Enroll a speaker by recording from microphone (Ctrl+C to stop)
--enroll NAME WAV...   Enroll a speaker from WAV file(s)
--mic                  Identify speakers from microphone (VAD-segmented)
--wav PATH             Identify speaker in a WAV file
--speaker-file PATH    Text file with 'name /path/wav' entries (default: speakers.txt)
--model PATH           Speaker embedding ONNX model (default: models/nemo_en_titanet_large.onnx)
--threshold FLOAT      Cosine similarity threshold (0–1, higher = stricter; default: 0.6)
--capture-rate HZ      Mic capture rate (default: 16000; use 48000 for device compatibility)
```

> **Tip:** A live RMS energy bar is shown by default in `--mic` and `--enroll-mic` modes. Use it to verify your microphone is picking up audio and to calibrate your speaking volume.

See [SID_MODEL.md](SID_MODEL.md) for the default speaker ID model, alternative embedding models, and related VAD dependency.

## Supported ASR Models

See [ASR_MODEL.md](ASR_MODEL.md) for the complete supported ASR model catalog, grouped by streaming and offline usage, including built-in aliases and auto-downloaded defaults.

## CLI Reference

### `sherox.asr`

```
--mic                   Stream from microphone
--wav PATH              Transcribe a WAV file
--channel CHANNEL       What to use of files with several channels: a number (0 is
                        the first), mix or strict (default: mix)
--model-dir PATH        Sherpa-ONNX model directory
                          Default English: models/parakeet-tdt-0.6b-v2-int8
                          Other languages: selected from --lang/--language when supported
--model-type TYPE       Model architecture hint (leave blank for auto-detect)
                          Online:  transducer, zipformer, zipformer2, conformer, lstm,
                                   paraformer, ctc, wenet_ctc, zipformer2_ctc
                          Offline: transducer, nemo_transducer, paraformer, whisper,
                                   ctc, nemo_ctc, sense_voice, moonshine, fire_red_asr,
                                   cohere_transcribe
                          ReazonSpeech (offline): ja, ja-en, ja-en-mls-5k
--offline               Use VAD-segmented offline pipeline instead of streaming
--language LANG         Language code for Whisper / SenseVoice / Cohere Transcribe (default: en)
--sample-rate INT       Audio sample rate in Hz (default: 16000)
--chunk-size FLOAT      Chunk size in seconds (default: 0.16)
--threads INT           CPU thread count for ONNX runtime (default: 4)
--capture-rate HZ       Microphone capture rate — use 48000 for device compatibility
--vad-model {silero,ten-vad}
                        VAD type for offline segmentation (default: silero)
--ten-vad-model {ten-vad.onnx,ten-vad.int8.onnx}
                        Ten-VAD model variant (default: ten-vad.int8.onnx)
--no-mic-level          Do not show the RMS energy bar during microphone capture
--diarization           Enable speaker diarization with colour-coded output
--speaker-tag           Prefix each diarized line with [Speaker N] (requires --diarization)
--num-speakers N        Number of speakers (-1 = auto-detect, default: -1)
--diarization-seg-model PATH
                        Pyannote segmentation model.onnx (auto-downloaded if absent)
--diarization-emb-model PATH
                        Speaker embedding extractor .onnx (auto-downloaded if absent)
```

### `sherox.sid`

```
--enroll-mic NAME        Enroll a speaker by recording from microphone
                         (Ctrl+C to stop; recordings saved alongside --speaker-file)
--enroll NAME WAV [WAV…] Enroll a speaker from one or more WAV files
--mic                    Stream from microphone (VAD-segmented)
--wav PATH               Identify speaker in a WAV file
--channel CHANNEL        What to use of --wav and reference files with several
                         channels: a number (0 is the first), mix or strict (default: 0)
--speaker-file PATH      Text file with 'name /path/to/ref.wav' entries
                           (default: speakers.txt)
--model PATH             Speaker embedding ONNX model
                           (default: models/nemo_en_titanet_large.onnx; auto-downloaded)
--threshold FLOAT        Cosine similarity threshold for a match (default: 0.6)
--sample-rate INT        Unused: audio files are resampled to 16000 Hz
--capture-rate HZ        Microphone capture rate (default: 16000)
--chunk-size FLOAT       Mic audio chunk size in seconds (default: 0.1)
--threads INT            CPU thread count for ONNX runtime (default: 4)
```

### `sherox.tts`

```
--text TEXT             Text to synthesise
--file PATH             Read text from a file
--lang LANG             ISO 639-3 language code (default: eng)
                        eng = English (Sherpa-ONNX Piper VITS)
                        eng-supertonic = English (Supertonic-3), leaves out fewer words
                        jpn = Japanese (Piper Plus Tsukuyomi)
--strict-lang           Stop for deu, fra, spa and ind instead of using the Supertonic
                        voice of the language (their Piper voices make no sound any more)
--model-dir PATH        Custom Sherpa-ONNX TTS model directory
                        (not used for the built-in Japanese Piper Plus backend)
--no-download           Never use the network; missing model files are an error
--lexicon PATH          Pronunciations to add to the dictionary of eng and eng-kitten
--speaker-id N          Speaker identity index for multi-speaker models
--speed F               Speech rate multiplier (default: 1.0)
--output PATH           Output WAV file path (default: output.wav; use none or - with --play to skip saving)
--play                  Play audio after synthesis
--no-save               Do not write a WAV file; requires --play
--threads INT           CPU thread count for ONNX runtime (default: 4)
```

Examples:

```bash
# Default English model via sherpa-onnx
sherox.tts --text "Hello world"

# Play without saving a WAV file
sherox.tts --text "Hello world" --play --no-save

# Equivalent playback-only form
sherox.tts --text "Hello world" --play --output none

# Japanese via Piper Plus Tsukuyomi
sherox.tts --text "こんにちは、今日は良い天気ですね。" --lang jpn
```

See [TTS_MODEL.md](TTS_MODEL.md) for the supported built-in TTS languages, backends, and model details, the [words that the English voices leave out](TTS_MODEL.md#missing-english-words), and [using `sherox.tts` without network access](TTS_MODEL.md#without-network-access).

## Practical Examples

### Meeting Transcription with Speaker Diarization

```bash
# Record a meeting and transcribe with speaker identification
sherox.asr --mic --offline --diarization --num-speakers 3 --output meeting.txt
```

### Multi-language Speech Recognition

```bash
# Transcribe Japanese audio
sherox.asr --wav japanese_speech.wav --language ja

# Transcribe German audio  
sherox.asr --wav german_speech.wav --offline --language de --model-type nemo_ctc
```

### Voice Identification System

```bash
# Enroll speakers from reference recordings
sherox.sid --enroll alice alice_ref1.wav alice_ref2.wav
sherox.sid --enroll bob bob_ref1.wav bob_ref2.wav

# Identify speakers in real-time
sherox.sid --mic --speaker-file speakers.txt
```

### Batch Audio Processing

```bash
# Process multiple WAV files with ASR
for file in recordings/*.wav; do
    sherox.asr --wav "$file" --offline --output "transcripts/$(basename $file .wav).txt"
done
```

### Custom Wake Word Detection

```bash
# Train and use custom wake word (requires livekit-wakeword)
livekit-wakeword run configs/my_wake_word.yaml
sherox.wake --mic --model models/my_wake_word.onnx
```

## Troubleshooting

### Common Issues

**Problem**: "No input devices found" error
- **Solution**: Check microphone permissions and ensure a microphone is connected. Use `arecord -l` (Linux) to list available devices.

**Problem**: Model download fails
- **Solution**: Check internet connection and firewall settings. Models are downloaded from GitHub releases and Hugging Face.

**Problem**: High CPU usage during transcription
- **Solution**: Reduce `--threads` parameter, use a smaller model, or enable GPU support with `--device cuda`.

**Problem**: Poor transcription accuracy
- **Solution**: Use `--offline` mode for better accuracy on files. Try different model types.

**Problem**: Segmentation issues with silence detection
- **Solution**: Adjust VAD parameters with `--vad-model` and experiment with different segmentation thresholds.

### Performance Tips

1. **Use smaller models for real-time**: `parakeet-tdt-0.6b-v2-int8` is optimized for CPU
2. **Batch process files**: Use `--offline` mode for better accuracy on pre-recorded audio
3. **Adjust thread count**: Set `--threads` based on your CPU cores (typically 2-4x physical cores)

### Model Selection Guide

| Use Case | Recommended Model | Speed | Accuracy |
|----------|------------------|-------|----------|
| Real-time English | `parakeet-tdt-0.6b-v2-int8` (default) | Fast | Good |
| Offline English | `--model-type whisper --model-dir models/sherpa-onnx-whisper-large-v3` | Slow | Excellent |
| Japanese | `--model-type reazonspeech-ja` | Medium | Good |
| Multilingual | `--model-type whisper --model-dir models/sherpa-onnx-whisper-turbo` | Fast | Good |
| German | `--language de --offline` | Fast | Good |

### `sherox.kws`

```
--mic                    Stream from microphone
--wav PATH               Spot keywords in a WAV file
--channel CHANNEL        What to use of files with several channels: a number (0 is
                         the first), mix or strict (default: 0)
--keywords LIST          Comma-separated keyword phrases (required, or --keywords-file)
--keywords-file PATH     Plain-text file with one keyword per line (required, or --keywords);
                           may also contain the tokens of the model
--model-dir PATH         Custom KWS model directory
                           (default: auto-download zipformer-gigaspeech-3.3M)
--sample-rate INT        Model input sample rate (default: 16000)
--capture-rate HZ        Microphone capture rate (default: 16000)
--chunk-size FLOAT       Audio chunk duration per decode (default: 0.1)
--threads INT            CPU thread count for ONNX runtime (default: 4)
--max-active-paths INT   Beam width for keyword search (default: 4)
--keywords-score FLOAT   Boost score for keyword tokens (default: 1.0)
--keywords-threshold FLOAT
                         Trigger threshold; higher = stricter (default: 0.25)
```

Requires the optional extra: `pip install 'sherox[kws]'` (spells the keywords with
the model's tokens).

### `sherox.wake`

Wake-word detection powered by [`livekit-wakeword`](https://github.com/livekit/livekit-wakeword). Use any custom ONNX model trained via `livekit-wakeword run configs/foo.yaml` — works for any language, including non-English names like "Hey Bagus".

Examples:

```bash
sherox.wake --mic --model models/hey_bagus.onnx
sherox.wake --wav audio.wav --model models/hey_bagus.onnx --threshold 0.7
sherox.wake --mic --model hey_bagus --model models/hey_sherox.onnx
```

Model paths must point to `.onnx` files. Relative names are also searched under `models/`, so `--model hey_bagus` resolves to `models/hey_bagus.onnx` when present. Each detection prints `[HH:MM:SS] model_name: confidence`.

```
--mic                    Stream from microphone
--wav PATH               Scan a WAV file
--channel CHANNEL        What to use of files with several channels: a number (0 is
                         the first), mix or strict (default: 0)
--model PATH             Path to a wake-word ONNX model (may be repeated for multiple)
--threshold FLOAT        Detection threshold 0.0-1.0 (default: 0.5)
--debounce SECS          Minimum seconds between detections (default: 2.0)
--chunk-size SECS        Audio chunk duration per inference (default: 2.0)
```

### `sherox.lid`

```
--mic                    Stream from microphone
--wav PATH [PATH ...]    Identify the language of WAV files
--channel CHANNEL        What to use of files with several channels: a number (0 is
                         the first), mix or strict (default: 0)
--json                   With --wav, print a JSON line per file:
                           {"file": "a.wav", "language": "en", "name": "English"}
--size {tiny,base,small,medium}
                         Whisper variant (default: tiny)
--encoder PATH           Custom Whisper encoder .onnx (overrides --size)
--decoder PATH           Custom Whisper decoder .onnx (overrides --size)
--sample-rate INT        Unused: audio files are resampled to 16000 Hz
--capture-rate HZ        Microphone capture rate (default: 16000)
--chunk-size FLOAT       Mic audio chunk size in seconds (default: 0.1)
--threads INT            CPU thread count for ONNX runtime (default: 4)
--provider {cpu,cuda,coreml}
                         ONNX Runtime execution provider (default: cpu)
--no-mic-level           Do not show the RMS energy bar during microphone capture
```

### `sherox.segment`

```
--mic                    Segment microphone input
--wav PATH               Segment a WAV file
--channel CHANNEL        What to use of files with several channels: a number (0 is
                         the first), mix or strict (default: mix)
--vad-model {silero,ten-vad}
                         VAD model (default: silero)
--ten-vad-model {ten-vad.onnx,ten-vad.int8.onnx}
                         Ten-VAD model variant (default: ten-vad.int8.onnx)
--threshold F            VAD speech probability threshold 0.0–1.0 (default: 0.5)
--min-silence SEC        Silence to end a segment in seconds (default: 0.5)
--min-speech SEC         Speech to start a segment in seconds (default: 0.25)
--sample-rate HZ         Audio sample rate for VAD model (default: 16000)
--capture-rate HZ        Microphone capture rate (default: 16000)
--threads INT            CPU thread count for ONNX runtime (default: 4)
--output-dir DIR         Save segments as WAV files into this directory
--csv PATH               With --wav, write the segments as a CSV table (file, start, end),
                           e.g. for sherox.predict --segments
--no-mic-level           Do not show the RMS energy bar during microphone capture
```

### `sherox.align`

Word-level forced alignment of an existing transcript to audio (no ASR).
Requires the optional extra: `pip install 'sherox[align]'` (English and, with
`--language id`, Indonesian) or
`pip install 'sherox[align-ja]'` (adds Japanese: `--language ja`).
English phones need `pip install 'sherox[align-phone]'`.

```bash
sherox.align --wav audio.wav --transcript transcript.txt \
             --language en --output alignment.json
```

```
--wav PATH               Audio file (required)
--channel CHANNEL        What to use of files with several channels: a number (0 is
                         the first), mix or strict (default: mix)
--transcript PATH        UTF-8 text file with the transcript (required)
--language CODE          Transcript language (default: en; default models: en, id, ja)
--pretokenized           Japanese: transcript words are already space-separated
--output PATH            Write JSON here (default: stdout)
--backend {ctc,pocketsphinx}
                         Alignment backend (default: ctc; pocketsphinx: English phones)
--units {token,mora,phone}
                         Also output the units inside each word: letters/kana or
                         Japanese morae (ctc), English phones (pocketsphinx)
--quality-check [{warn,fail}]
                         Check that the transcript matches the audio; warn (default)
                         or exit with an error
--model-dir DIR          Custom CTC ONNX model directory (default: auto-downloaded)
--device {cpu,cuda}      Inference device (default: cpu)
--threads INT            CPU thread count (default: 4)
```

Output (abridged): `{"schema_version": 1, "language": "en", "words": [{"index": 0, "word": "Hello,", "start": 0.02, "end": 0.361, "score": 0.635, "status": "aligned"}, ...]}`.
Words that cannot be aligned are kept with `"status": "unaligned"` and `null` timestamps.
See [ALIGN_MODEL.md](ALIGN_MODEL.md) for the JSON schema, backends, supported languages and limitations.

### `sherox.predict`

Classification or regression from feature vectors or audio, using a model that was
trained and exported elsewhere as an ONNX bundle (e.g. by Nkululeko). The
training framework is not needed.
Requires the optional extra: `pip install 'sherox[predict]'`, or
`'sherox[predict-audio]'` for audio input with openSMILE (non-commercial license).

```bash
sherox.predict --model-dir ./bundle --features features.csv \
               --output predictions.json
sherox.predict --hf-repo user/model --revision <commit> --audio a.wav b.wav
```

```
--model-dir DIR          ONNX bundle directory (this or --hf-repo is required)
--hf-repo USER/NAME      Public Hugging Face model repository with an ONNX bundle
--revision COMMIT        Full commit hash of the Hugging Face repository
--features PATH          CSV with a header of feature names (one input is required)
--audio PATH [PATH ...]  Mono audio files at the training sampling rate
--segments PATH          CSV with the columns file, start and end
--output PATH            Write JSON here (default: stdout)
--device {cpu,cuda}      Inference device; no silent fallback (default: cpu)
--threads INT            CPU thread count (default: 4)
```

Audio input needs a bundle that declares a supported openSMILE feature set.
See [PREDICT_MODEL.md](PREDICT_MODEL.md) for the bundle format, Python API, JSON output and limitations.

### `sherox.predict_server`

The same over HTTP (`GET /health`, `POST /predict`, `POST /predict/audio`) for one bundle.
Requires `pip install 'sherox[server,predict-audio]'`.

```bash
sherox.predict_server --model-dir ./bundle
curl localhost:8300/predict/audio -F file=@a.wav
```

```
--model-dir, --hf-repo, --revision, --device, --threads
                         As for sherox.predict
--host HOST              Host address to listen on (default: 0.0.0.0)
--port PORT              Port to listen on (default: 8300)
--log-level {debug,info,warning,error}
                         Uvicorn log level (default: info)
```

### `sherox.server`

```
--model-dir PATH         Path to model directory (auto-selected if omitted)
--model-type TYPE        Model architecture hint (blank = auto-detect)
--offline                Use VAD-segmented offline pipeline
--sample-rate HZ         Sample rate of the PCM sent to /ws (default: 16000)
--threads INT            CPU thread count for ONNX runtime (default: 4)
--language LANG          Language code for Whisper/SenseVoice/Cohere (default: en)
--vad-model {silero,ten-vad}
                         VAD type for offline segmentation (default: silero)
--ten-vad-model {ten-vad.onnx,ten-vad.int8.onnx}
                         Ten-VAD model variant (default: ten-vad.int8.onnx)
--host HOST              Host address to listen on (default: 0.0.0.0)
--port PORT              Port to listen on (default: 8000)
--log-level {debug,info,warning,error}
                         Uvicorn log level (default: info)
```

### `sherox list-models`

```
--module {asr,tts,other,all}
                         Filter by module (default: all)
--no-color               Disable colour output
```

See [SEGMENT_MODEL.md](SEGMENT_MODEL.md) for the VAD models used by `sherox.segment`.

## Architecture

```
sherox/
├── asr.py         # sherox.asr — CLI, model download, validation, dispatch
├── sid.py         # sherox.sid — Speaker identification CLI
├── segment.py     # sherox.segment — VAD-based audio segmentation CLI
├── align.py       # sherox.align — word-level forced alignment CLI
├── alignment/     # Alignment backend interface + CTC/onnxruntime backend
├── predict.py     # sherox.predict — ONNX bundle classification/regression CLI
├── predict_server.py  # sherox.predict_server — HTTP API for one ONNX bundle
├── bundle.py      # ONNX bundle validation and inference API
├── audio_features.py  # openSMILE features from audio for ONNX bundles
├── hub.py         # ONNX bundles from Hugging Face, pinned to a commit
├── tts.py         # sherox.tts — Text-to-speech CLI
├── english_lexicon.py  # Pronunciation dictionary of the English voices
├── wake.py        # sherox.wake — Wake-word detection CLI
├── asr_engine.py  # Unified model loading: ASR, VAD, diarization, embeddings
├── streaming.py   # Streaming & offline decode loops; rich terminal output
├── audio.py       # Microphone capture and WAV file reading generators
└── config.py      # Configuration dataclasses for all modules
```

| Module | Responsibility |
|--------|----------------|
| `asr.py` | Parses arguments, validates inputs, auto-downloads ASR/VAD/diarization models, dispatches to streaming |
| `sid.py` | Parses arguments, builds speaker database from reference WAVs, runs mic/WAV identification |
| `segment.py` | VAD-based segmentation of audio into timestamped speech clips |
| `predict.py` | Reads feature CSVs, audio files or segment lists, runs an ONNX bundle, writes prediction JSON |
| `predict_server.py` | Serves one ONNX bundle over HTTP |
| `bundle.py` | Validates bundle manifests and graphs; provides the importable `OnnxBundle` |
| `audio_features.py` | Computes the features a bundle declares from audio, or refuses |
| `hub.py` | Downloads, verifies and caches ONNX bundles from Hugging Face |
| `tts.py` | Text-to-speech synthesis and playback |
| `english_lexicon.py` | Predicts the words that the English voices leave out; adds a user's pronunciations |
| `wake.py` | Wake-word detection from microphone or WAV using custom `livekit-wakeword` ONNX models |
| `asr_engine.py` | Builds `OnlineRecognizer`, `OfflineRecognizer`, `VoiceActivityDetector`, `OfflineSpeakerDiarization`, and `SpeakerEmbeddingExtractor` |
| `streaming.py` | Feeds audio chunks to the recognizer; runs ASR and diarization concurrently; renders colour-coded output via `rich` |
| `audio.py` | Provides two generators: `mic_stream()` for live capture, `read_wav()` for file input |
| `config.py` | Holds runtime parameters (`Config`, `SidConfig`, `SegmentConfig`, `TtsConfig`, `WakeConfig`, `PredictConfig`) |

## Endpoint Detection (Online Mode)

| Rule | Behavior |
|------|----------|
| Rule 1 | 2.4 s trailing silence → hard endpoint |
| Rule 2 | 1.2 s silence after sufficient speech → early endpoint |
| Rule 3 | 300 s max utterance → forced endpoint (effectively disabled) |

## Advanced Usage Examples

### Keyword Spotting

```bash
# Detect specific keywords in real-time audio
sherox.kws --mic --keywords "hello,goodbye,stop" --keywords-threshold 0.3

# Detect keywords from a file
sherox.kws --wav recording.wav --keywords-file keywords.txt
```

### Language Identification

```bash
# Identify language in an audio file
sherox.lid --wav unknown_language.wav

# Several files, one JSON line each
sherox.lid --wav a.wav b.wav --json

# Real-time language identification
sherox.lid --mic
```

### Speech Segmentation

```bash
# Segment speech from silence in real-time
sherox.segment --mic --output-dir segments/

# Segment a pre-recorded file
sherox.segment --wav interview.wav --output-dir interview_segments/

# Write the times as a table and predict once per segment
sherox.segment --wav interview.wav --csv segments.csv
sherox.predict --model-dir ./bundle --segments segments.csv
```

`sherox.predict` needs mono files at the sample rate of its model: see [one channel of a recording](SEGMENT_MODEL.md#one-channel-of-a-recording-for-sheroxpredict).

### HTTP Server Mode

```bash
# Start a simple HTTP server for ASR
sherox.server --host 0.0.0.0 --port 8000

# Server with custom model and language
sherox.server --model-type whisper --model-dir models/sherpa-onnx-whisper-turbo --language ja --port 8080
```

## Integration Examples

### Python API for Custom Workflows

```python
from sherox.asr_engine import transcribe_buffer
from sherox.audio import load_audio
from sherox.config import Config

# The model directory must exist: `sherox.asr` downloads the default models on first use.
config = Config(
    model_dir="models/parakeet-tdt-0.6b-v2-int8",
    model_type="nemo_transducer",
    offline=True,
)
result = transcribe_buffer(config, load_audio("audio.wav"), 16000)
print(result.text)
print(list(zip(result.tokens, result.timestamps)))
```

### Combining Multiple Sherox Features

```bash
# Workflow: Identify language → Transcribe with appropriate model
language=$(sherox.lid --wav audio.wav --json | jq -r '.language')
sherox.asr --wav audio.wav --language "$language" --offline
```
