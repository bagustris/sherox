# Supported ASR Models

All models from the [Sherpa-ONNX model zoo](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/) can be used with `sherox.asr`. Download and extract a model into the `models/` directory, then pass the directory via `--model-dir` and the architecture via `--model-type`.

> [!TIP]
> Models marked **auto** are downloaded automatically on first run. All others must be downloaded manually from the [Sherpa-ONNX releases page](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models).

## Online (Streaming) Models

Use these with the default pipeline and do not pass `--offline`. They support real-time partial hypotheses.

| Model | `--model-dir` | `--model-type` | Lang | Notes |
|-------|--------------|----------------|------|-------|
| Zipformer En 2023 | `models/zipformer-en-2023` | *(blank)* | en | Online streaming; **auto-downloaded when selected** |
| Zipformer En 2024 | `models/sherpa-onnx-streaming-zipformer-en-2024-02-13` | `zipformer2` | en | Newer, slightly higher accuracy |
| Conformer En | `models/sherpa-onnx-streaming-conformer-en-2023-05-09` | `conformer` | en | Conformer transducer |
| Zipformer ZH/EN | `models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20` | `zipformer` | zh/en | Bilingual |
| Paraformer ZH/EN | `models/sherpa-onnx-streaming-paraformer-bilingual-zh-en` | `paraformer` | zh/en | Streaming paraformer |
| WeNet CTC En | `models/sherpa-onnx-streaming-wenet-librispeech` | `wenet_ctc` | en | WeNet CTC |
| Zipformer2 CTC En | `models/sherpa-onnx-streaming-zipformer2-ctc-2024-09-18` | `zipformer2_ctc` | en | CTC variant |
| Multilingual Streaming Zipformer | `models/zipformer-multilingual-2025-02-10` | `multilingual_streaming` | ar/en/id/ja/ru/th/vi/zh | **Auto-downloaded when selected**; built-in alias for `sherpa-onnx-streaming-zipformer-ar_en_id_ja_ru_th_vi_zh-2025-02-10` |
| Zipformer DE | `models/zipformer-de-2025` | *(blank)* | de | German; **auto-downloaded** when `--lang de` (default online German model) |

Example:

```bash
sherox.asr --mic \
  --model-dir models/sherpa-onnx-streaming-zipformer-en-2024-02-13 \
  --model-type zipformer2
```

Built-in multilingual example:

```bash
sherox.asr --mic --model-type multilingual_streaming
```

## Offline Models

Use these with `--offline`. Audio is VAD-segmented before recognition, which usually improves accuracy at the cost of latency. A [Silero VAD](https://github.com/snakers4/silero-vad) model (`silero_vad.onnx`) is auto-downloaded when needed.

| Model | `--model-dir` | `--model-type` | Lang | Notes |
|-------|--------------|----------------|------|-------|
| Parakeet TDT 0.6B FP16 | `models/parakeet-tdt-0.6b-v2` | `nemo_transducer` | en | **Auto-downloaded** when selected; larger, more accurate |
| Parakeet TDT 0.6B INT8 | `models/parakeet-tdt-0.6b-v2-int8` | `nemo_transducer` | en | Default English; **auto-downloaded**; smaller and faster |
| Whisper tiny.en | `models/sherpa-onnx-whisper-tiny.en` | `whisper` | en | Smallest Whisper |
| Whisper base.en | `models/sherpa-onnx-whisper-base.en` | `whisper` | en | |
| Whisper small.en | `models/sherpa-onnx-whisper-small.en` | `whisper` | en | Good accuracy and speed balance |
| Whisper medium.en | `models/sherpa-onnx-whisper-medium.en` | `whisper` | en | Higher accuracy |
| Whisper large-v3 | `models/sherpa-onnx-whisper-large-v3` | `whisper` | multi | Multilingual; **auto-downloaded** when `--model-dir` matches; ~3 GB; use `--language` |
| Paraformer ZH | `models/sherpa-onnx-paraformer-zh-2023-09-14` | `paraformer` | zh | |
| NeMo CTC En (medium) | `models/sherpa-onnx-nemo-ctc-en-conformer-medium` | `nemo_ctc` | en | **Auto-downloaded** when selected; NeMo Conformer CTC; exposes per-word confidence |
| NeMo CTC En (small) | `models/sherpa-onnx-nemo-ctc-en-conformer-small` | `nemo_ctc` | en | **Auto-downloaded** when `--model-dir` matches; lighter/faster variant |
| SenseVoice | `models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17` | `sense_voice` | multi | 5 languages; **auto-downloaded**; use `--language` |
| Moonshine tiny | `models/sherpa-onnx-moonshine-tiny-en-int8` | `moonshine` | en | Very fast, English only |
| Moonshine base | `models/sherpa-onnx-moonshine-base-en-int8` | `moonshine` | en | Better accuracy than tiny |
| FireRedASR | `models/sherpa-onnx-fire-red-asr-large-zh-2025-02-16` | `fire_red_asr` | zh | |
| NeMo Parakeet CTC JA | `models/parakeet-ctc-ja-int8` | `parakeet-ctc-ja` | ja | **Auto-downloaded**; default Japanese; 0.6B int8 CTC |
| Haas-ja v1.0 | `models/haas-ja-int8` | `haas-ja` | ja | **Auto-downloaded** (~450 MB, 5 files from a pinned Hugging Face revision); NeMo TDT with KDA prediction net; [unofficial int8 ONNX conversion](https://huggingface.co/oboroge0/Haas-ja-v1.0-onnx-quantized) of [third-intelligence/Haas-ja-v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0); CPU-only, offline |
| NeMo FastConformer DE | `models/nemo-de-int8` | `nemo_ctc` | de | **Auto-downloaded** when `--lang de --offline`; German offline default |
| ReazonSpeech JA | `models/reazonspeech-ja` | `reazonspeech-ja` | ja | **Auto-downloaded**; Japanese |
| ReazonSpeech JA-EN | `models/reazonspeech-ja-en` | `reazonspeech-ja-en` | ja/en | **Auto-downloaded**; bilingual |
| ReazonSpeech JA-EN-MLS | `models/reazonspeech-ja-en-mls-5k` | `reazonspeech-ja-en-mls-5k` | ja/en | **Auto-downloaded**; bilingual plus MLS 5k |
| Cohere Transcribe 14-Lang | `models/cohere-transcribe-14-lang-int8` | `cohere_transcribe` | multi | 14 languages; multilingual ASR |

Examples:

```bash
# Parakeet TDT (auto-downloaded offline default)
sherox.asr --mic --offline --model-type nemo_transducer

# Parakeet TDT INT8 (smaller, auto-downloaded)
sherox.asr --mic --offline \
  --model-dir models/parakeet-tdt-0.6b-v2-int8 \
  --model-type nemo_transducer

# Whisper small (English)
sherox.asr --mic --offline \
  --model-dir models/sherpa-onnx-whisper-small.en \
  --model-type whisper

# Whisper large-v3 (multilingual)
sherox.asr --mic --offline \
  --model-dir models/sherpa-onnx-whisper-large-v3 \
  --model-type whisper --language zh

# SenseVoice (5 languages)
sherox.asr --mic --offline \
  --model-dir models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 \
  --model-type sense_voice --language ja

# Moonshine tiny
sherox.asr --mic --offline \
  --model-dir models/sherpa-onnx-moonshine-tiny-en-int8 \
  --model-type moonshine

# NeMo Parakeet CTC Japanese (default for --language ja)
sherox.asr --wav audio.wav --model-type parakeet-ctc-ja

# Haas-ja Japanese TDT (offline, auto-downloaded from huggingface.co)
sherox.asr --wav audio.wav --model-type haas-ja

# German streaming (online, auto-downloaded, default for --lang de)
sherox.asr --mic --lang de
sherox.asr --wav audio.wav --lang de

# German NeMo CTC (offline, auto-downloaded, default for --lang de --offline)
sherox.asr --mic --lang de --offline
sherox.asr --wav audio.wav --lang de --offline

# NeMo CTC English (offline, auto-downloaded); per-word confidence via CTC posteriors
sherox.asr --wav audio.wav --offline --model-type nemo_ctc --language en

# NeMo CTC English, lighter/faster variant (auto-downloaded via --model-dir)
sherox.asr --wav audio.wav --offline --model-type nemo_ctc \
  --model-dir models/sherpa-onnx-nemo-ctc-en-conformer-small

# ReazonSpeech Japanese (auto-downloaded)
sherox.asr --mic --model-type reazonspeech-ja

# ReazonSpeech bilingual Japanese-English
sherox.asr --mic --model-type reazonspeech-ja-en

# ReazonSpeech bilingual + MLS 5k English
sherox.asr --wav audio.wav --model-type reazonspeech-ja-en-mls-5k

# Cohere Transcribe multilingual (14 languages)
sherox.asr --mic --offline --model-type cohere_transcribe --language en

# Cohere Transcribe with different language (e.g. Chinese)
sherox.asr --wav audio.wav --offline --model-type cohere_transcribe --language zh
```

## Supported `--model-type` Values

Online:

- `(blank)`
- `transducer`
- `zipformer`
- `zipformer2`
- `conformer`
- `lstm`
- `paraformer`
- `ctc`
- `wenet_ctc`
- `zipformer2_ctc`
- `multilingual_streaming`

Offline:

- `(blank)`
- `transducer`
- `nemo_transducer`
- `paraformer`
- `whisper`
- `ctc`
- `nemo_ctc`
- `sense_voice`
- `moonshine`
- `fire_red_asr`
- `cohere_transcribe`
- `parakeet-ctc-ja`
- `haas-ja`
- `reazonspeech-ja`
- `reazonspeech-ja-en`
- `reazonspeech-ja-en-mls-5k`
