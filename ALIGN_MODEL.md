# Forced Alignment (`sherox.align`)

`sherox.align` takes a recording **and its existing transcript** and returns
word-level start/end timestamps (seconds) as JSON. No ASR is run — the text is
only used to constrain the alignment.

```bash
pip install 'sherox[align]'        # adds onnxruntime (no PyTorch)

sherox.align --wav audio.wav --transcript transcript.txt \
             --language en --output alignment.json
```

For Indonesian, pass `--language id` (same extra; see [Indonesian](#indonesian)):

```bash
sherox.align --wav audio.wav --transcript transcript.txt \
             --language id --output alignment.json
```

For Japanese, install the `align-ja` extra and pass `--language ja` (see
[Japanese](#japanese)):

```bash
pip install 'sherox[align-ja]'     # onnxruntime + fugashi + unidic-lite

sherox.align --wav audio.wav --transcript transcript.txt \
             --language ja --output alignment.json
```

Two options add detail to the output:

```bash
# Does the transcript match the audio?
sherox.align --wav audio.wav --transcript transcript.txt --quality-check

# Times inside each word: letters/kana, Japanese morae, English phones
sherox.align --wav audio.wav --transcript transcript.txt --language ja --units mora
pip install 'sherox[align-phone]'  # pocketsphinx
sherox.align --wav audio.wav --transcript transcript.txt --backend pocketsphinx --units phone
```

Without `--output` the JSON is printed to stdout (logs go to stderr, so the
stream stays valid JSON). Exit code is `1` on any runtime error (nothing is written; an existing output file is left untouched) and `2` for command-line usage errors.

## Backends

| `--backend` | Engine | Extra dependency | Status |
|-------------|--------|------------------|--------|
| `ctc` (default) | Character-level CTC Viterbi over an ONNX acoustic model, run with `onnxruntime` | `sherox[align]` | Implemented |
| `pocketsphinx` | English word and phone alignment with [PocketSphinx](https://github.com/cmusphinx/pocketsphinx) (one hidden Markov model per phone) | `sherox[align-phone]` | Implemented |

Alignment engines sit behind a small interface
(`sherox/alignment/base.py::AlignerBackend`). To add one (e.g. WhisperX or
Montreal Forced Aligner), subclass it, implement `align(audio, sample_rate,
words, language)` and register `"name": "module:Class"` in `_BACKENDS`.
Units and diagnostics are optional: set `unit_types` / `has_diagnostics` and
override `align_detailed`.
The CLI passes `model_dir`, `device`, `num_threads` and `language` as keyword
arguments to the constructor; the base class accepts and ignores them, so an
align-only backend works unchanged. Backends are imported lazily, so heavyweight dependencies (PyTorch, WhisperX,
MFA) never become requirements of a default install. The CLI and JSON schema do
not change when a backend is added.

> Sherpa-ONNX itself currently exposes no forced-alignment API (its decoders do
> not return CTC posteriors), which is why the default backend drives
> `onnxruntime` directly and does the Viterbi alignment in NumPy.

## Models and languages

| Model | Language | Size | Location |
|-------|----------|------|----------|
| `wav2vec2-base-960h` (int8 ONNX, [Xenova export](https://huggingface.co/Xenova/wav2vec2-base-960h)) | `en` | ~95 MB | `~/.cache/sherox/models/wav2vec2-base-960h-onnx` (auto-downloaded on first use; override the cache root with `SHEROX_CACHE_DIR`) |
| `wav2vec2-large-xlsr-indonesian` (int8 ONNX, [nauvalwastaken export](https://huggingface.co/nauvalwastaken/wav2vec2-large-xlsr-indonesian-onnx) of [indonesian-nlp/wav2vec2-large-xlsr-indonesian](https://huggingface.co/indonesian-nlp/wav2vec2-large-xlsr-indonesian)) | `id` | ~317 MB | `~/.cache/sherox/models/wav2vec2-large-xlsr-indonesian-onnx` (same) |
| `wav2vec2-japanese-hiragana` (int8 ONNX, [juujika export](https://huggingface.co/juujika/wav2vec2-japanese-hiragana-onnx) of [vumichien/wav2vec2-large-xlsr-japanese-hiragana](https://huggingface.co/vumichien/wav2vec2-large-xlsr-japanese-hiragana)) | `ja` | ~317 MB | `~/.cache/sherox/models/wav2vec2-japanese-hiragana-onnx` (same) |
| `en-us` (inside the `pocketsphinx` package, with the CMU pronouncing dictionary; BSD licence) | `en` | ~30 MB | installed with `sherox[align-phone]` |

All downloads are pinned to a revision. `wav2vec2-base-960h`,
`wav2vec2-large-xlsr-indonesian` and `wav2vec2-large-xlsr-japanese-hiragana` are
Apache-2.0. The weights of the Indonesian and Japanese exports were compared with the
original models: they are the same, rounded to 8 bits.
The `model` field of the output names the model, including the PocketSphinx version.

`--language` selects the model; languages other than **English, Indonesian
and Japanese** are rejected with an error. The repository of the Japanese export has no
model card and no licence of its own; the licence above is that of the original model
(commit `017225bb`), which was trained on Common Voice and JSUT. To align another language, pass `--model-dir` pointing
at any character-level CTC model exported to ONNX:

- `*.onnx` (or `model.onnx`) taking a 16 kHz waveform `(batch, samples)` and
  returning logits `(batch, frames, vocab)` — wav2vec2 / HuBERT / MMS CTC
  checkpoints exported with e.g. `optimum-cli export onnx`;
- `vocab.json` (`{token: id}`) with a blank token (`<pad>`, `[PAD]`,
  `<blank>` or `<blk>`) and optionally `|` as the word delimiter;
- optional `preprocessor_config.json` (`do_normalize`, default `true`).

With `--model-dir` the `--language` value is just recorded in the output.

### Indonesian

`--language id` (or `ind`, `indonesian`) works like English: a word is what stands
between spaces, and it is aligned by its letters.

- **Reduplication** is one word: `anak-anak` has one start and one end. The model
  was trained without hyphens and ignores them. For a time for each half, write
  `anak anak`. In `anak2` the `2` is skipped, so write the word out.
- **Numbers and symbols** are not read out: `5` and `Rp` + digits come back
  `unaligned` or aligned in part. Write `lima`, `lima ribu rupiah`.
- **`q` and accented letters** are not in the model's vocabulary (`a`–`z` without
  `q`). `Qur'an` is timed by its other letters, and `--quality-check` reports the
  `q` as an unsupported character (verdict `incomplete`).

There is no phone output for Indonesian; `--units token` gives letters. The digraphs
`ng`, `ny`, `sy` and `kh` are two letters each.

### Japanese

The Japanese model emits **hiragana**, so with `--language ja` sherox:

1. **segments** the transcript into words. A word is a content word plus the
   particles, auxiliaries and suffixes after it: `私は学校へ行きました。` →
   `私は` / `学校へ` / `行きました。`. A space or a blank line always separates
   words; a single line break inside Japanese text is treated as line wrapping
   and ignored. If your transcript already has a space between words, pass
   `--pretokenized` to keep them as they are;
2. **converts each word to its hiragana reading** (kanji, katakana, numbers,
   dates such as `4月1日`, counters such as `4時` or `一本`, and the symbols and
   Latin words the dictionary knows, such as `%`, `℃`, `kg` and `NHK`), using the
   surrounding words as context. The output still shows the word as written.

Both steps use `fugashi` with the `unidic-lite` dictionary. A `--pretokenized`
transcript written only in kana needs neither, so `sherox[align]` is enough.
Step 2 also applies to a `--model-dir` whose vocabulary has hiragana but no
kanji; if it has katakana too, katakana words are left as they are.

The readings are those of UniDic 2.1.2 (GPL, LGPL or BSD), which `unidic-lite` 1.0.8
(MIT) contains. `fugashi` is MIT and BSD-3-Clause. With `--units` the output names the
installed version (`lexicon`).

Old kana are aligned as they sound: `ゝ` and `ゞ` repeat the kana before them (いすゞ
いすず), `ゐ` is い and `ゑ` is え.

Numbers with 時, 人, つ, 分, 本, 杯, 匹, 個, 階, 年, 日 or 歳 get the standard
reading of the counter, in digits and in kanji: 4時 よじ, 1人 ひとり, 10分 じゅっぷん,
三本 さんぼん, 20歳 はたち. Where two readings are common, one is used whatever the
speaker says: 7時 しちじ (not ななじ), 7人 しちにん (not ななにん), 8階 はっかい (not
はちかい), 3階 さんがい (not さんかい).

Known limits: a wrong reading (names, 何 as なに/なん, other counters such as 1回 or
6ヶ月) shifts times slightly, and the alignment does not fail. `--quality-check` accepts
another reading that the dictionary has for the word (昨日 as きのう or さくじつ; see
`other_reading` [below](#quality-check---quality-check)). It can still report a
`mismatch` for a name or number read in another way (1日 as ついたち) or for a much longer
reading (明日 as みょうにち). Numbers of more than 8 digits are read digit by digit unless
they have thousands separators. `ゎ` (くゎ) is not in the model's vocabulary, so it gets
no time. Latin words the dictionary lacks (`YouTube`) have no reading and come back
`unaligned` unless kana is attached to them (`YouTubeを` is timed by its `を` only), so
write them in katakana for best results.

From Python, `get_backend("ctc", language="ja").align(audio, 16000, words, "ja")`
takes any list of words; `sherox.alignment.japanese.segment(text)` makes one.

## Output JSON (`schema_version` 1)

```json
{
  "schema_version": 1,
  "language": "en",
  "backend": "ctc",
  "model": "wav2vec2-base-960h",
  "status": "partial",
  "audio": {"path": "audio.wav", "duration": 4.733, "sample_rate": 16000},
  "transcript": "Hello, world! ... at 5 o'clock.",
  "num_words": 12,
  "num_unaligned": 1,
  "words": [
    {"index": 0, "word": "Hello,", "start": 0.02, "end": 0.361, "score": 0.635, "status": "aligned"},
    {"index": 10, "word": "5", "start": null, "end": null, "score": null, "status": "unaligned"}
  ]
}
```

- Every key above is always present; missing values are `null`. `units` and
  `diagnostics` are added only by `--units` and `--quality-check`, each with its
  own `version`; the other fields do not change.
- `words` has exactly one record per whitespace-separated transcript word (for
  Japanese: per segmented word), in transcript order. `word` is the original token **including punctuation and
  casing**. Whitespace in the transcript is normalised to single spaces
  (segmented Japanese is also put in Unicode NFC, with wrapped lines joined).
- `start` / `end`: seconds from the start of the audio.
- `score`: mean model posterior (0–1) over the word's frames; higher is more
  confident. Backends that cannot provide a confidence emit `null`.
- `status`: `"aligned"` or `"unaligned"`. A word is `unaligned` when it has no
  characters the model can emit (digits, symbols, characters outside the
  vocabulary). It stays in the output with `null` timestamps — it is never
  dropped, and `sherox.align` prints a warning listing them.
- Top-level `status` is `"ok"` when every word is aligned, otherwise
  `"partial"`.
- **Failures** (missing/unreadable audio, empty transcript, transcript longer
  than the audio can support, unsupported language, missing model, missing
  `onnxruntime`) abort with exit code 1 and an `[error]` message on stderr.

## Units (`--units`)

| `type` | Backend | `notation` | `timing` | What it is |
|--------|---------|------------|----------|------------|
| `token` | `ctc` | `grapheme` or `kana` | `emission` | The characters the acoustic model emits. Letters are **not** phones |
| `mora` | `ctc`, Japanese only | `kana` | `emission` | Kana grouped into morae: きゃ and ふぁ are one; っ, ん, ー, the second kana of a long vowel and a small kana that makes no new sound (ねぇ, やばぃ) are one each |
| `phone` | `pocketsphinx`, English only | `arpabet` | `segment` | Phones of the pronunciation in the CMU dictionary, without stress |

`timing` matters. **`emission`** is where a CTC model outputs the symbol: a spike
of often only one frame (20 ms), with gaps between units. It shows order and
approximate position, not how long a sound lasts. **`segment`** estimates where
the sound starts and ends; phones follow each other without gaps in a word.
sherox does not divide a letter or mora into phones, and there is no phone output
for Japanese: that needs a documented Japanese phone model.

```json
"units": {
  "version": 1, "type": "mora", "notation": "kana", "timing": "emission",
  "lexicon": "unidic-lite 1.0.8 (UniDic 2.1.2)", "num_units": 17, "num_unaligned": 0,
  "words": [
    {"index": 3, "word": "母", "spoken": "はは", "source": "dictionary", "ambiguous": true, "coverage": 1.0,
     "units": [
       {"unit": "は", "offset": null, "start": 2.042, "end": 2.062, "score": 1.0, "status": "aligned"},
       {"unit": "は", "offset": null, "start": 2.163, "end": 2.183, "score": 1.0, "status": "aligned"}
     ]}
  ]
}
```

- `units.words` has one record per entry of the top-level `words`, with the same `index`.
- `spoken` is what was aligned. `source` is `"spelling"` if that is the word as
  written, `"dictionary"` if it is a predicted reading or pronunciation (which can
  be wrong), and `null` if there is nothing to align.
- `ambiguous`: the dictionary has other readings (何: なに/なん), or the word has
  digits, which can often be read in more than one way (7時: しちじ/ななじ, 10分:
  じゅっぷん/じっぷん). For Japanese the reading comes from the context; for
  English the pronunciation that fits the audio best is used.
- `lexicon` names the dictionary behind these readings: `unidic-lite` with its version
  for Japanese, `cmudict-en-us` for phones (part of the PocketSphinx version in `model`),
  and `null` if no word needed one.
- `offset`: position of the unit in `word`, in Unicode characters; `null` if
  `source` is `"dictionary"`.
- A unit with characters the model lacks is listed as `"unaligned"` with `null`
  times. `coverage` is the share of aligned units. An English word that is not in
  the CMU dictionary has no units and is itself `unaligned`.
- `score`: mean model posterior (0–1) over the unit's frames. `aligned` only means that
  the model knows the characters, not that it heard them: with a score near 0 the time is
  a guess. Add `--quality-check` to have words that were not heard reported.
  PocketSphinx gives no confidence: its `score`s are `null`.
- A devoiced vowel (the last one in です, the first in した) still counts as a mora and is
  not marked: the model writes the kana either way.

Example: highlight each mora while the audio plays.

```python
data = json.load(open("alignment.json"))
morae = [u for w in data["units"]["words"] for u in w["units"] if u["status"] == "aligned"]
now = [u["unit"] for u in morae if u["start"] <= player.time][-1:]
```

These are times of the *expected* sounds. They say nothing about how well they were
pronounced, and neither `score` nor `--quality-check` is a pronunciation score.

## Quality check (`--quality-check`)

The check compares the transcript with what the same model hears when it is not
told the transcript (greedy CTC decoding). It needs the `ctc` backend and no extra
model. `--quality-check` (or `--quality-check warn`) prints a warning and adds
`diagnostics` to the JSON. `--quality-check fail` exits with code 1 and writes
nothing unless the verdict is `ok`.

```json
"diagnostics": {
  "version": 1, "verdict": "mismatch",
  "coverage": 0.98, "match_rate": 0.7755, "log_ratio": -173.35, "unsupported": {"5": 1},
  "issue_counts": {"near_mismatch": 2, "substitution": 1, "low_score": 2, "unsupported_characters": 1, "extra_speech": 0},
  "heard": "BELOWMIRLEDTHELITTLEAPPLEFELLOFFTHETREEATFIVEO'CLOCK",
  "words": [
    {"index": 4, "word": "pumpkin", "expected": "PUMPKIN", "heard": "APPLE", "coverage": 1.0,
     "unsupported": [], "match_rate": 0.1429, "log_ratio": -89.16, "issues": ["substitution", "low_score"]},
    {"index": 10, "word": "5", "expected": "", "heard": "FIVE", "coverage": 0.0,
     "unsupported": ["5"], "match_rate": null, "log_ratio": null, "issues": ["unsupported_characters"]}
  ],
  "extra_speech": []
}
```

| `verdict` | Meaning |
|-----------|---------|
| `mismatch` | A word is suspected not to match, there is speech the transcript lacks, or at most half of the transcript was heard |
| `incomplete` | No suspected mismatch, but some spoken characters are not in the model's vocabulary (`5`, `é`), so those words are aligned in part or not at all |
| `ok` | Neither |

| Word `issues` | Meaning |
|---------------|---------|
| `substitution` | Something else was heard (`heard`) |
| `omission` | In the transcript, but not heard |
| `unsupported_characters` | Listed in `unsupported`. Punctuation, emoji and other decoration do not count |
| `other_reading` | Japanese only: `heard` is another reading that the dictionary has for the word (昨日 as さくじつ, expected きのう). The word counts as heard (`match_rate` 1), so the verdict does not change, but its times are less exact |
| `near_mismatch`, `low_score`, `long_gap` | Hints that the word's boundaries may be off. They do not change the verdict |

- `extra_speech` is speech that the transcript lacks, after word `after_index` or
  inside it (`-1`: before the first word), with `heard`, `start`, `end` and
  `log_ratio`. Speech next to a replaced word or one with unsupported characters is
  put in that word's `heard` instead, unless it is too long for that.
- `coverage`: share of the spoken characters that the model knows. `match_rate`:
  share of the expected characters that were heard.
- `log_ratio`: log-probability of the transcript minus that of the best path, summed
  over the word's frames (at the top level: over the whole recording). 0 means that
  nothing speaks against the transcript.
- A word is reported only if at most half of it was heard **and** its `log_ratio` is
  at most −30, because models mishear correct words, too. The same goes for the
  transcript as a whole, unless nothing was heard at all. For Japanese, kana that
  sound the same are equal (おう/おお/おー, は/わ as a particle, づ/ず).

Everything reported is a suspicion. The check misses words that sound alike (かれの
for だれの) and very short ones, cannot tell a wrong transcript from an unusual
pronunciation, and shares the blind spots of the model it uses. It is unreliable for
clips of a single short word: of 180 correct words of up to four letters, cut out of
TIMIT sentences, it flagged 29%. For Japanese about one correct transcript in four is flagged
(English 3%, Indonesian 1%; see [Evaluation](#evaluation)): use `warn` and look at the words
it lists, rather than `fail`.

## Evaluation

Measured with [`benchmark/benchmark_align.py`](benchmark/README.md#benchmark_alignpy--forced-alignment-timit)
on the free TIMIT sample: 160 sentences read by 16 American English speakers, with
word and phone boundaries set by hand.

**Boundaries** (absolute error; 1394 words, all aligned, 5011 phones):

| | mean | median | ≤ 20 ms | ≤ 50 ms | ≤ 100 ms |
|---|---|---|---|---|---|
| `ctc`, word start | 54 ms | 53 ms | 18.1% | 47.8% | 91.8% |
| `ctc`, word end | 44 ms | 36 ms | 31.1% | 66.1% | 92.1% |
| `pocketsphinx`, word start | 25 ms | 15 ms | 59.8% | 88.7% | 95.8% |
| `pocketsphinx`, word end | 23 ms | 13 ms | 63.9% | 89.2% | 96.3% |
| `pocketsphinx`, phone start | 18 ms | 12 ms | 71.1% | 94.8% | 98.7% |
| `pocketsphinx`, phone end | 16 ms | 12 ms | 73.3% | 96.0% | 99.0% |

Phones are compared where the dictionary and the annotator agree on the phone
(92.2%). For English the `pocketsphinx` word times are closer to the hand-set ones;
`ctc` words typically start about 50 ms late and end about 35 ms early, because the
model emits its symbols in spikes. The times of single letters (`--units token`) cannot be
compared, because a letter is not a phone: 96.7% of the 6371 letters lie inside the
hand-set limits of their word.

**Japanese boundaries** (`ctc`; 1604 words in 68 recordings of 68 speakers, all aligned).
The reference is [WildPhonemes](https://doi.org/10.5281/zenodo.24484757) 1.0.0: recordings
from Common Voice 22 whose word edges **people checked and corrected**. They started from
the mean of two automatic aligners, and the authors give no figure for the agreement
between annotators. The words are short (教室に is キョーシツ + ニ) and were aligned as they are.

| | mean | median | ≤ 20 ms | ≤ 50 ms | ≤ 100 ms |
|---|---|---|---|---|---|
| word start | 56 ms | 53 ms | 12.2% | 45.2% | 93.3% |
| word end | 56 ms | 46 ms | 13.2% | 54.7% | 88.2% |

Starts are late and ends are early, as in English. For the **morae** (`--units mora`), the
original sentence was aligned with the words and readings of sherox. Its words are longer,
so about half of the corrected edges lie inside them, between two morae:

| | compared | mean | median | ≤ 20 ms | ≤ 50 ms | ≤ 100 ms |
|---|---|---|---|---|---|---|
| mora start, all edges | 1592 of 1604 | 52 ms | 48 ms | 19.5% | 51.6% | 94.0% |
| mora end, all edges | 1604 of 1604 | 61 ms | 49 ms | 12.5% | 51.4% | 84.2% |
| mora start, inside a word of sherox | 747 | 43 ms | 40 ms | 26.4% | 61.2% | 98.4% |
| mora end, inside a word of sherox | 747 | 44 ms | 40 ms | 17.1% | 65.1% | 97.2% |

An edge is left out if sherox expects another sound there (わたし for わたくし). The other
morae could not be tested: WildPhonemes has times inside its words, but an aligner set them.
The recordings were made after the model was trained on an older Common Voice release; with
the 14 older ones the results are the same within 2 ms.

**Indonesian boundaries** (`ctc`; 595 words in 100 recordings of 42 speakers, all
aligned). The reference is [VoxCommunis](https://huggingface.co/datasets/pacscilab/VoxCommunis):
word boundaries in Common Voice 17 that the Montreal Forced Aligner set, **not a
person**, so part of the difference is the reference's own error. The model was trained
on an older Common Voice release; these recordings were made later.

| | mean | median | ≤ 20 ms | ≤ 50 ms | ≤ 100 ms |
|---|---|---|---|---|---|
| word start | 60 ms | 53 ms | 4.4% | 37.1% | 91.8% |
| word end | 58 ms | 37 ms | 30.4% | 64.2% | 82.2% |

As in English, words typically start about 50 ms late and end about 35 ms early.

The model was chosen among three on 510 recordings of 51 speakers. They include 22 of
the 42 above; the other 20 give the same result (mean 58 ms for both). A multilingual
aligner, [Fairforth/align-20m-v2](https://huggingface.co/Fairforth/align-20m-v2)
(27 MB), put word starts closer (median 32 ms instead of 53 ms) but recognised
Indonesian too poorly for `--quality-check`: 60% of the matching transcripts were
flagged, against 5.5% with the default. It can be used with `--model-dir` when only
times are needed.

**Mismatch detection.** One word per sentence was removed, added or replaced. The
thresholds were chosen on 8 speakers (dev). These are the results on the other 8
(64 matching and 192 edited transcripts), which were never used for tuning. They were
measured twice: a first run, before some bugs were fixed, gave an F1 of 94.3%.

| | precision | recall | F1 | matching transcripts flagged |
|---|---|---|---|---|
| `--quality-check` | 98.9% | 91.1% | 94.9% | 3.1% |
| mean word `score` below 0.978 (best on dev) | 75.8% | 97.9% | 85.5% | 93.8% |

Found: 82.8% of removed, 93.8% of added and 96.9% of replaced words.

The same thresholds, not tuned again, on the Indonesian recordings above (100 matching
and 299 edited transcripts):

| | precision | recall | F1 | matching transcripts flagged |
|---|---|---|---|---|
| `--quality-check` | 99.7% | 99.7% | 99.7% | 1.0% |
| mean word `score` below 0.964 (best on the other speakers) | 85.9% | 85.6% | 85.8% | 42.0% |

Found: all removed and added words and 99.0% of replaced ones. An earlier run on another
selection (147 recordings of 50 speakers, some of them older) gave an F1 of 98.8% and
flagged 4.1% of the matching transcripts.

The same thresholds, not tuned again, on the Japanese recordings above, with the original
sentences (test: 33 matching and 99 edited transcripts; all: 68 and 204):

| | precision | recall | F1 | matching transcripts flagged |
|---|---|---|---|---|
| `--quality-check`, test | 95.1% | 99.0% | 97.0% | 15.2% |
| mean word `score` below 0.933 (best on the other speakers), test | 75.4% | 99.0% | 85.6% | 97.0% |
| `--quality-check`, all | 92.2% | 99.0% | 95.5% | 25.0% |

Another 67 matching transcripts from Common Voice 17 gave an F1 of 94.0%, and 22.4% of them
were flagged. So wrong transcripts are found, but **about one correct Japanese transcript in
four is flagged**, mostly because the model mishears a word.

**Not evaluated:** Japanese morae inside the words of WildPhonemes, Indonesian against
hand-set boundaries, spontaneous, noisy, child or learner speech, and pronunciation
assessment. We know of no Japanese speech with hand-set mora or phone times that can be
used without an agreement. The ITA corpus
[multimodal database](https://zunko.jp/multimodal_dev/login.php) has such labels, but its
audio needs a personal login and is for non-commercial use, and the hand-corrected part of
the Corpus of Spontaneous Japanese needs a licence. The labels of
[jsut-label](https://github.com/sarulab-speech/jsut-label),
[jsut-lab](https://github.com/r9y9/jsut-lab) and
[jvs_hiho](https://github.com/Hiroshiba/jvs_hiho) come from the Julius aligner.
The training data of the PocketSphinx model is not documented, so it may include
TIMIT. The thresholds were chosen for the default English model; with another
`--model-dir`, check them on your own data.

## Limitations

- **Resolution** is one model frame, ~20 ms (`pocketsphinx`: 10 ms).
- **`pocketsphinx`** knows US English pronunciations only. Words outside its
  dictionary are `unaligned`, and the words next to them may absorb their audio. It
  rejects some wrong transcripts with an error, but not reliably: check them with
  the `ctc` backend. A 6-minute recording took 23 s on one CPU core.
- **Long audio.** Inference runs in 20 s windows (2 s of context each side), so
  memory stays flat: on CPU a 5-minute file aligned in ~18 s using ~1.3 GB
  RSS (Indonesian, whose model is larger: 56 s and 1.7 GB). Each window sees only ±2 s of context rather than the whole file, so
  results can differ slightly from a single pass (in a 2-minute test every word
  start was within one 20 ms frame of the single-pass result; not guaranteed
  for all audio or models). The limit is the
  Viterbi trellis (`frames × 2·characters` ≤ 400 M cells, roughly 10–15 minutes
  of speech); beyond that `sherox.align` fails with a clear error — split the
  recording (e.g. with `sherox.segment`) and align the pieces separately.
  Windowed inference assumes the standard 20 ms wav2vec2 frame stride.
- **Transcript must match the audio.** Forced alignment always produces *a*
  result if one exists; a wrong or incomplete transcript yields misplaced words
  rather than an error. Use `--quality-check` to find it; `score` alone is a poor
  sign (see [Evaluation](#evaluation)).
- **No text normalisation** (except Japanese readings, above). Numbers, abbreviations and symbols are not
  expanded ("5" → "five"), so they come back `unaligned`; write them out as
  they are spoken for best results.
- **Word = whitespace-delimited token**, except in Japanese. Other languages
  written without spaces (Chinese, Thai) need pre-tokenised transcripts and a
  suitable `--model-dir`.
- **CPU by default**; `--device cuda` needs `onnxruntime-gpu` and fails with a
  clear message otherwise. The default int8 model is CPU-oriented.
