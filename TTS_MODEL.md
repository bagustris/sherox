# Supported TTS Models

`sherox.tts` includes a small built-in registry of language codes and backends. Models are auto-resolved from `--lang` and downloaded on first use when the backend is `sherpa-onnx`-based (`sherpa_onnx`, `kitten`, or `supertonic`).

## Built-In Languages (dedicated models)

| `--lang` | Backend | Model / Voice | Sample Rate | Notes |
|---------|---------|---------------|-------------|-------|
| `eng` | `sherpa_onnx` | `vits-piper-en_US-amy-medium` | 22050 Hz | English US, Piper VITS, Amy, medium quality. Default |
| `eng-kitten` | `kitten` | `kitten-nano-en-v0_8-int8` | 24000 Hz | English, Kitten TTS Nano v0.8, quantized, 8 speakers |
| `deu` | — | `vits-piper-de_DE-thorsten-medium` | — | No sound with sherpa-onnx 2.0: replaced by `deu-supertonic` (see below) |
| `fra` | — | `vits-piper-fr_FR-upmc-medium` | — | Replaced by `fra-supertonic` |
| `spa` | — | `vits-piper-es_ES-mls_10246-medium` | — | Replaced by `spa-supertonic` |
| `ind` | — | `vits-piper-id_ID-news_tts-medium` | — | Replaced by `ind-supertonic` |
| `zho` | `sherpa_onnx` | `vits-icefall-zh-aishell3` | 8000 Hz | Chinese Mandarin, VITS, AiShell3, 174 speakers |
| `jpn` | `piper_plus` | `ja_JP-tsukuyomi-chan-medium` | 22050 Hz | Japanese via Piper Plus Tsukuyomi |

sherpa-onnx 2.0, which sherox needs, no longer contains espeak-ng, the part that turned
text into phonemes for the Piper and Kitten voices:

- `eng` and `eng-kitten` now use the pronunciation dictionary and the number rules that
  the sherpa-onnx authors publish. Words that are not in the dictionary are left out: see
  [Missing English words](#missing-english-words).
- There is no such dictionary for `deu`, `fra`, `spa` and `ind`: `sherox` uses the
  Supertonic voice of the language instead.

### Replaced voices

`deu`, `fra`, `spa`, `ind` and their aliases (`de`, `de_DE`, `ger`, ...) select
`deu-supertonic`, `fra-supertonic`, `spa-supertonic` and `ind-supertonic`, with a warning.
What changes compared with the Piper voices:

| | Piper (up to sherpa-onnx 1.x) | Supertonic |
|---|---|---|
| Speaker | One | Another one; ten to choose from with `--speaker-id 0-9` |
| Sample rate | 22050 Hz | 44100 Hz |
| Download | ~60 MB for each language | ~120 MB, once for all languages |

The WAV file always has the rate that the voice reports. `sherox.tts_server` names the voice
that it used in the `X-Sherox-Voice` header.

If another voice must not be used silently, pass `--strict-lang`
(`TtsConfig(strict_language=True)` in Python): these four languages are then an error, with
status 422 from the server. They are also an error together with `--model-dir`, because a
Piper directory cannot be read as a Supertonic one: pass `--lang deu-supertonic` with a
Supertonic directory.

### Missing English words

The dictionary of `eng` and `eng-kitten` has about 168,000 words. A word that it lacks is not
spoken, without any sign of it in the audio: rare and foreign names, new acronyms (`GPU`,
`JSON`), and numbers with a unit or an ending (`10km`, `1990s`, `mp3`; `3rd`, `5pm` and
`$5.20` are fine). `sherox.tts` warns about them, and `sherox.tts_server` lists them in the
`X-Sherox-Missing-Words` header (percent-encoded, separated by commas, at most 50):

```
[warn] The voice will probably leave out words that its dictionary lacks: Zürich, GPU. ...
```

The list is a prediction from the text. It does not tell that a word is mispronounced: `eng`
reads `John's` as "John S", and `eng-kitten` leaves it out (which is reported). A text of
which the voice knows no word at all is an error.

There are two ways to get these words spoken:

- `--lang eng-supertonic` needs no dictionary and covers much more. It does not guarantee
  every word either, reads amounts of money badly, and its mistakes are not reported.
- `--lexicon PATH` adds words to the dictionary, or replaces its pronunciations. One entry
  per line, `word || phones`, with the symbols that the
  [dictionary](https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models) and the voice's
  `tokens.txt` use. The best way is to compose them from similar words in
  `models/lexicon-en-us.txt`; upper and lower case do not matter, and lines that start with
  `#` are comments:

  ```
  # my_words.txt
  Sherox || ʃ ˈɛ ɹ ɑː k s
  John's || dʒ ˈɑː n z
  ```

  ```bash
  sherox.tts --text "Hello from Sherox" --lexicon my_words.txt
  ```

### Comparison of the English voices

`python benchmark/benchmark_tts.py` lets the voices read the same 35 sentences and compares
what a recogniser (Parakeet TDT 0.6B v2) writes down with the text. "Terms" are the difficult
words that it heard. RTF is synthesis time / duration of the speech with 4 threads on an Intel
Xeon virtual machine with 4 cores; memory is the peak of the whole process.

| Voice | WER | Terms | RTF | Load | Memory |
|---|---|---|---|---|---|
| `eng` | 15.5% | 36/65 | 0.034 | 1.6 s | 656 MB |
| `eng-kitten` | 14.5% | 32/65 | 0.204 | 1.1 s | 932 MB |
| `eng-supertonic` | 3.6% | 58/65 | 0.305 | 0.5 s | 948 MB |

| WER (terms) | `eng` | `eng-kitten` | `eng-supertonic` |
|---|---|---|---|
| plain | 4.2% | 4.2% | 0.0% |
| names | 38.5% (4/17) | 41.0% (2/17) | 7.7% (14/17) |
| possessives | 33.3% (4/10) | 22.2% (2/10) | 0.0% (10/10) |
| acronyms | 19.5% (9/14) | 22.0% (8/14) | 0.0% (14/14) |
| numbers | 2.4% (10/11) | 2.4% (10/11) | 2.5% (10/11) |
| dates | 7.3% (6/8) | 7.5% (6/8) | 4.9% (7/8) |
| currency | 8.1% (3/5) | 5.4% (4/5) | 12.5% (3/5) |

`eng` stays the default: it is by far the fastest, and equal to the others on ordinary text.
`eng-supertonic` is clearly better for names, possessives and acronyms, but check prices and
numbers with units: `$5.20` was heard as "520" and `$1,250` as "$1.50".

The recogniser makes mistakes of its own, and the voices vary from run to run by one or two
percentage points. **Nobody has judged these voices by listening yet**: the table says which
words can be understood, and nothing about how natural a voice sounds. `--save-dir` keeps the
WAV files for that.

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

`eng`, `jpn` and `zho` keep their dedicated models above and are **not** routed through Supertonic-3.

Example:

```bash
sherox.tts --text "Привет, как дела?" --lang rus --speaker-id 3
```

## Auto-Downloaded Models

These are downloaded automatically on first use. See [Without network access](#without-network-access) for installing them by hand.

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

### Without network access

With `--no-download` (`TtsConfig(no_download=True)` in Python), `sherox.tts` and
`sherox.tts_server` never use the network, and an error names the files that are missing. Without
it they only download what is missing. Prepare the files on a machine with network access:

- Either run every voice that you need once, and copy `models/` with its symbolic links
  followed (`cp -rL models /media/usb/`), because the models are in a shared cache.
- Or unpack the archives listed above, from the sherpa-onnx
  [tts-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models) release, to the
  directories in the headings.

`models/` is next to the `sherox` package, in the root of the repository for an editable
install. For `--lang eng`, for example, the files are:

```
models/
├── vits-piper-en_US-amy-medium/
│   ├── en_US-amy-medium.onnx
│   └── tokens.txt
├── lexicon-en-us.txt               # dictionary of eng and eng-kitten
└── english-tn/english_tn.fst       # number rules of eng and eng-kitten
```

`--model-dir PATH` reads a voice from any other directory. It must hold the files of the voice
that `--lang` names; nothing is downloaded or created then except the two English files, which
may also be in that directory (`PATH/lexicon-en-us.txt`, `PATH/english-tn/english_tn.fst`):

```bash
sherox.tts --text "Hello world" --lang eng-kitten --model-dir /opt/voices/kitten --no-download
```

For `jpn`, put `tsukuyomi-chan-6lang-fp16.onnx` and `config.json` into `models/piper-plus/`.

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
- Chinese (`zho`): input must be plain Simplified Chinese text; digits and Latin letters are left out without a warning, so write numbers in Chinese characters, with 零 and not 〇 for zero. A text without any Chinese character is an error.
- The Supertonic voices refuse a text if they know no letter of one of its sentences, for example a sentence in Hebrew or Georgian.
- `eng-kitten` is a small download (~25 MB, quantized) with 8 speakers. It is slower and needs more memory than `eng`: see [Comparison of the English voices](#comparison-of-the-english-voices).
