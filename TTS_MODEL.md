# Supported TTS Models

`sherox.tts` includes a small built-in registry of language codes and backends. Models are auto-resolved from `--lang` and downloaded on first use when the backend is `sherpa-onnx`-based (`sherpa_onnx`, `kitten`, or `supertonic`).

## Built-In Languages (dedicated models)

| `--lang` | Backend | Model / Voice | Sample Rate | Notes |
|---------|---------|---------------|-------------|-------|
| `eng` | `sherpa_onnx` | `vits-piper-en_US-amy-medium` | 22050 Hz | English US, Piper VITS, Amy, medium quality. Default |
| `eng-kitten` | `kitten` | `kitten-nano-en-v0_8-int8` | 24000 Hz | English, Kitten TTS Nano v0.8, quantized, 8 speakers |
| `deu` | `sherpa_onnx` | `vits-piper-de_DE-thorsten-medium` | 22050 Hz | No sound with sherpa-onnx 2.0 (see below); use `deu-supertonic` |
| `fra` | `sherpa_onnx` | `vits-piper-fr_FR-upmc-medium` | 22050 Hz | No sound with sherpa-onnx 2.0; use `fra-supertonic` |
| `spa` | `sherpa_onnx` | `vits-piper-es_ES-mls_10246-medium` | 22050 Hz | No sound with sherpa-onnx 2.0; use `spa-supertonic` |
| `ind` | `sherpa_onnx` | `vits-piper-id_ID-news_tts-medium` | 22050 Hz | No sound with sherpa-onnx 2.0; use `ind-supertonic` |
| `zho` | `sherpa_onnx` | `vits-icefall-zh-aishell3` | 8000 Hz | Chinese Mandarin, VITS, AiShell3, 174 speakers |
| `jpn` | `piper_plus` | `ja_JP-tsukuyomi-chan-medium` | 22050 Hz | Japanese via Piper Plus Tsukuyomi |

sherpa-onnx 2.0, which sherox needs, no longer contains espeak-ng, the part that turned
text into phonemes for the Piper and Kitten voices:

- `eng` and `eng-kitten` now use the pronunciation dictionary and the number rules that
  the sherpa-onnx authors publish. Words that are not in the dictionary, such as rare
  names, are left out, and `John's` is read as "John S" or left out. `eng-supertonic`
  reads every word.
- There is no such dictionary for `deu`, `fra`, `spa` and `ind`: `sherox.tts` stops with
  an error that names the Supertonic voice for the language.

## Supertonic-3 (shared multi-language model)

A single shared model (`sherpa-onnx-supertonic-3-tts-int8-2026-05-11`, ~120 MB, 44100 Hz, 10 speakers) covers 25 additional languages plus a second voice set for six of the languages above. Select a speaker with `--speaker-id 0-9`.

| `--lang` | ISO 639-1 | Description |
|---------|-----------|--------------|
| `kor` | `ko` | Korean |
| `ara` | `ar` | Arabic |
| `bul` | `bg` | Bulgarian |
| `ces` | `cs` | Czech |
| `dan` | `da` | Danish |
| `ell` | `el` | Greek |
| `est` | `et` | Estonian |
| `fin` | `fi` | Finnish |
| `hin` | `hi` | Hindi |
| `hrv` | `hr` | Croatian |
| `hun` | `hu` | Hungarian |
| `ita` | `it` | Italian |
| `lit` | `lt` | Lithuanian |
| `lav` | `lv` | Latvian |
| `nld` | `nl` | Dutch |
| `pol` | `pl` | Polish |
| `por` | `pt` | Portuguese |
| `ron` | `ro` | Romanian |
| `rus` | `ru` | Russian |
| `slk` | `sk` | Slovak |
| `slv` | `sl` | Slovenian |
| `swe` | `sv` | Swedish |
| `tur` | `tr` | Turkish |
| `ukr` | `uk` | Ukrainian |
| `vie` | `vi` | Vietnamese |
| `eng-supertonic` | `en` | English (alternative to `eng` and `eng-kitten`) |
| `deu-supertonic` | `de` | German |
| `fra-supertonic` | `fr` | French |
| `spa-supertonic` | `es` | Spanish |
| `ind-supertonic` | `id` | Indonesian |
| `jpn-supertonic` | `ja` | Japanese (alternative to the dedicated `jpn` Piper Plus model) |

Languages that already have a dedicated model above (`eng`, `deu`, `fra`, `spa`, `ind`, `zho`, `jpn`) keep their existing default and are **not** routed through Supertonic-3.

Example:

```bash
sherox.tts --text "Привет, как дела?" --lang rus --speaker-id 3
```

## Auto-Downloaded Models

These are downloaded automatically on first use.

### VITS (Piper / Icefall) — `models/<model-dir>/`

| `--lang` | Archive | Extracted Directory | Main Model File | Extra Files |
|---------|---------|---------------------|-----------------|------------|
| `eng` | `vits-piper-en_US-amy-medium.tar.bz2` | `vits-piper-en_US-amy-medium` | `en_US-amy-medium.onnx` | `tokens.txt`; shared: `models/lexicon-en-us.txt`, `models/english-tn/english_tn.fst` |
| `zho` | `vits-icefall-zh-aishell3.tar.bz2` | `vits-icefall-zh-aishell3` | `model.onnx` | `tokens.txt`, `lexicon.txt` |

### Kitten TTS — `models/kitten/`

| `--lang` | Archive | Extracted Directory | Main Model File | Extra Files |
|---------|---------|---------------------|-----------------|------------|
| `eng-kitten` | `kitten-nano-en-v0_8-int8.tar.bz2` | `kitten-nano-en-v0_8-int8` | `model.int8.onnx` | `voices.bin`, `tokens.txt`, and the shared English files above |

### Supertonic-3 — `models/supertonic/`

One shared archive backs all 25 languages listed above plus the voices whose name ends with `-supertonic`.

| Archive | Extracted Directory | Files |
|---------|---------------------|-------|
| `sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2` | `sherpa-onnx-supertonic-3-tts-int8-2026-05-11` | `duration_predictor.int8.onnx`, `text_encoder.int8.onnx`, `vector_estimator.int8.onnx`, `vocoder.int8.onnx`, `tts.json`, `unicode_indexer.bin`, `voice.bin` |

## Non-Sherpa Backends

### Piper Plus

`jpn` uses the `piper-plus` backend rather than a model directory managed by this repo.

Requirements:

```bash
pip install -e '.[tts-ja]'
```

Example:

```bash
sherox.tts --text "こんにちは、今日は良い天気ですね。" --lang jpn
```

## Playback and Saving

By default, `sherox.tts` writes `output.wav`. Add `--play` to play the synthesized audio after saving it:

```bash
sherox.tts --text "Hello world" --play
```

For playback-only output, use either `--play --no-save` or `--play --output none`:

```bash
sherox.tts --text "Hello world" --play --no-save
sherox.tts --text "Hello world" --play --output none
```

## Language Aliases

These aliases are normalized internally before lookup:

- `en` / `en-us` / `en-gb` -> `eng`
- `id` / `id-id` -> `ind`
- `ja` / `jp` / `ja-jp` -> `jpn`
- `zh` / `zh-cn` / `zh-tw` / `cmn` / `chi` -> `zho`
- `ko` -> `kor`
- `ar` -> `ara`
- `bg` -> `bul`
- `cs` -> `ces`
- `da` -> `dan`
- `de` / `ger` / `de-de` -> `deu`
- `el` -> `ell`
- `es` / `es-es` -> `spa`
- `et` -> `est`
- `fi` -> `fin`
- `fr` / `fre` / `fr-fr` -> `fra`
- `hi` -> `hin`
- `hr` -> `hrv`
- `hu` -> `hun`
- `it` -> `ita`
- `lt` -> `lit`
- `lv` -> `lav`
- `nl` / `dut` -> `nld`
- `pl` -> `pol`
- `pt` -> `por`
- `ro` / `rum` -> `ron`
- `ru` -> `rus`
- `sk` -> `slk`
- `sl` -> `slv`
- `sv` -> `swe`
- `tr` -> `tur`
- `uk` -> `ukr`
- `vi` -> `vie`

Notes:
- Chinese (`zho`): input must be plain Simplified Chinese text; numbers and mixed scripts may not normalize well.
- `eng-kitten` is a quantized model intended for fast, low-resource synthesis; quality is lower than the medium-quality Piper voices.
