# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
source .venv/bin/activate
uv pip install -e '.[dev]'        # pytest, pytest-cov, fastapi, httpx, editdistance
                                  # other extras: server, tts-ja, align, align-ja, align-phone, predict, predict-audio, kws, wake, denoise, benchmark

pytest                            # whole suite (CPU-only, no models/hardware needed)
pytest tests/test_asr.py          # one file
pytest tests/test_asr.py::TestParseArgs::test_mic_mode   # one test
pytest --cov=sherox --cov=benchmark

python -m sherox.asr --wav data/happy_50_gtts.wav        # run a CLI without the console script
python benchmark/benchmark.py --data-dir /path/to/LibriSpeech/dev-clean-2 --offline
```

No linter/formatter is configured. `audiokit` (shared resampling + safe tar extraction) is a git dependency pulled via `[tool.uv.sources]`; `sherox.audio` and `sherox.utils` re-export from it.

## Architecture

sherox is a collection of independent CLIs (one module + one `[project.scripts]` entry each: `asr`, `sid`, `lid`, `segment`, `align`, `predict`, `tts`, `kws`, `wake`, `server`, `asr_server`, `tts_server`, `predict_server`, `models`) built on sherpa-onnx. `sherox/main.py` is only a help/`list-models` dispatcher, not a router to the other CLIs.

**ASR data flow** (the core, spans several files): `asr.py` (arg parsing, validation, model auto-download, `resolve_language_model`) → fills a `Config` → `asr_engine.py` (builds sherpa-onnx `OnlineRecognizer`/`OfflineRecognizer`, VAD, diarization, embedding extractor) → `streaming.py` (decode loops fed by the generators in `audio.py`, rich output).
- Online mode: `build_recognizer()` → `run_streaming()`. Offline mode (`--offline`): `build_offline_recognizer()` + `build_vad()` → `run_offline_vad_streaming()`; audio accumulates until VAD silence, then is decoded.
- Diarization runs concurrently with ASR in a `ThreadPoolExecutor` in `streaming.py`.
- Decode offline audio with `streaming._run_asr()` or `_run_asr_full()`: they skip audio that is too short (0 samples crash sherpa-onnx) and cut what is too long for Whisper (it ignores everything after 30 s).
- `config.py` dataclasses (`Config`, `SidConfig`, `SegmentConfig`, `TtsConfig`, `KwsConfig`, `WakeConfig`, …) are the only way CLI modules pass parameters to engine/streaming layers — add a field rather than a kwarg to `build_*()`.
- `cfg.vad_model` starts empty; `asr._validate_vad()` downloads/resolves it. Never call `build_vad()` before that.
- The VAD only takes 16 kHz (sherpa-onnx ends the process otherwise): pass microphone and pipe audio through `audio.resample_stream()`, and give the VAD, the models and saved files 16 kHz.
- Default models: `asr._resolve_default_model()` raises `ConfigError` when it has none for a language or `--model-type`; never fall back to an English model. `asr._uses_offline()` picks the pipeline. `server.py` and `asr_server.py` use this code, not a copy.
- `asr_engine._find(dir, glob)` is the canonical way to locate ONNX files in a model dir (sorted, first match); follow the glob convention (`"encoder*.onnx"`) for new model types.

**Servers**: `server.py` is a single eagerly-loaded model with WebSocket streaming and a browser demo (`sherox/static/`). `asr_server.py` and `tts_server.py` are separate FastAPI apps that lazily build and cache one recognizer/TTS backend per language (`/transcribe`, `/synthesize`, `/health`); languages with the same ASR model share one recognizer. On `/ws` the client ends with `{"type": "stop"}` to get its last words. FastAPI is optional (`[server]` extra).

**Forced alignment** (`align.py` + `alignment/`): CLI and JSON schema depend only on `alignment/base.py` (`AlignerBackend`, `WordAlignment`, `AlignmentResult`). New backends subclass `AlignerBackend` and are registered in `_BACKENDS` as `"name": "module:Class"`, imported lazily. The `ctc` backend uses `onnxruntime` (extra `[align]`) + NumPy Viterbi, no PyTorch. Default models are per language (`DEFAULT_MODELS`: en, id, ja); Japanese words are segmented and converted to hiragana in `alignment/japanese.py` (extra `[align-ja]`). They are stored directly in the shared cache dir (not `models/`), downloaded atomically via a temp dir. Unalignable words are kept with `status: "unaligned"` and null timestamps. `--units` and `--quality-check` add optional `units` / `diagnostics` JSON blocks through `align_detailed()`; without them the output must stay the same. The `pocketsphinx` backend (`sphinx.py`, extra `[align-phone]`) gives English phones. Thresholds in `quality.py` were chosen on the dev speakers of `benchmark/benchmark_align.py`; don't tune on its test speakers. See `ALIGN_MODEL.md`.

**ONNX bundle prediction** (`predict.py` + `bundle.py`): classification/regression from named feature vectors with a model exported elsewhere (e.g. Nkululeko). `bundle.py` holds the whole bundle contract (`load_spec`) and the importable `OnnxBundle`; it must stay free of Nkululeko/sklearn/PyTorch imports and never unpickle or guess: undeclared or inconsistent metadata is an error. The contract is shared with Nkululeko's exporter, so change it in `PREDICT_MODEL.md` and coordinate. Extra `[predict]`. Audio input: `bundle.load_audio_spec` reads the manifest's `features` section and refuses anything that is not a verified openSMILE pipeline; `audio_features.py` (extra `[predict-audio]`) computes the features and never resamples or mixes down. Add a feature set only after comparing it with Nkululeko's output. `hub.py` fetches bundles from Hugging Face at a full commit hash. `predict_server.py` serves one bundle and shares `open_bundle`/`build_document` with `predict.py`. `interop/` and `.github/workflows/interop.yml` check the contract against a pinned Nkululeko commit in two environments; update that commit on purpose, not to make the job pass.

**TTS**: most voices go through sherpa-onnx, which has no espeak-ng since 2.0: the English Piper and Kitten voices need the shared dictionary (`tts._english_frontend`; `english_lexicon.py` predicts the words it lacks and merges a user's entries), the other Piper voices are marked `silent` and `tts.resolve_voice()` replaces them. `_ensure_model()` must not touch the network for an explicit `model_dir` or `no_download`, and every sentence goes through `_check_audio()` before anything is written. Japanese uses the separate `piper-plus` backend (`[tts-ja]` extra, 1.x only).

**Model storage**: models live in `models/<name>/` (gitignored). `model_cache.py` moves downloaded dirs into a shared cache (`~/.cache/sherox/models`, override with `SHEROX_CACHE_DIR`) and leaves a symlink, so sibling projects share one copy. Cache keys include `model_type`. Per-feature model docs: `ASR_MODEL.md`, `TTS_MODEL.md`, `SID_MODEL.md`, `SEGMENT_MODEL.md`, `DIARIZATION_MODEL.md`, `ALIGN_MODEL.md`, `PREDICT_MODEL.md`; `models.py` holds the catalog behind `sherox list-models`. Callers take an existing file or directory for a complete model, so publish downloads only when complete: `utils.download_file()` (via `<name>.part`) and `utils.extract_archive()` (via a staging directory) do that.

`benchmark/` is separate tooling (WER/CER, diarization, Japanese leaderboards) with its own README; tests import from it via a `sys.path` entry in `tests/conftest.py`.

## Conventions

- **Lazy heavy imports**: `sherpa_onnx`, `sounddevice`, `soundfile`, `onnxruntime` are imported inside `_require_*()` helpers at call time, so modules import (and tests run) without them. `asr_engine.py` uses `_MissingSherpaOnnxProxy` so `import sherpa_onnx` never fails at module level — reuse that pattern for new sherpa-onnx types.
- **Errors**: library code raises `SherpaError` subclasses (`ModelNotFoundError`, `AudioError`, `ConfigError`, `AlignmentError` in `sherox/__init__.py`), never `sys.exit()`. CLI `main()` wraps its impl in `utils.run_cli` (`SherpaError` → exit 1, Ctrl+C → 130).
- **Output**: use `rich`; status messages via `_info()` / `_error()` from `utils.py`. The console is `Console(highlight=False, markup=False)` so transcript text isn't parsed as markup.
- **Audio input**: any file that soundfile reads; `audio.load_audio()` (whole file or uploaded bytes) and `read_wav()` (chunks) resample, select `channel` (`mix`, `strict` or an index) and raise `AudioError`. Pass `cfg.channel` on: the default is `mix` for ASR, segment and align, but `0` for kws, wake, lid and sid. `sherox.predict` stays strict and must not use them. New audio sources should follow the generator protocol of `mic_stream()` / `read_wav()`.
- **Tests** (`tests/test_<feature>.py`): patch `sys.argv` for CLI tests, replace sherpa-onnx objects with `MagicMock`, patch `sounddevice.InputStream`; never download models. An autouse fixture in `conftest.py` redirects `SHEROX_CACHE_DIR` to a temp dir so tests can't touch the real cache. `test_docs.py` parses every command line in the docs and docstrings, and checks the README's option tables.
- Keep patches targeted; match nearby import ordering. Commit subjects are short and imperative. Update `CHANGELOG.md` (`[Unreleased]`) for user-visible changes; the version must match across `pyproject.toml`, `sherox/__init__.py`, and the latest released heading in `CHANGELOG.md` (enforced by `tests/test_version.py`).
