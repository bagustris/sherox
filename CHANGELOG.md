# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `sherox.asr --model-type haas-ja`: Japanese ASR with Haas-ja v1.0 (NeMo TDT,
  0.6B) using the int8 ONNX export published by the sherpa-onnx project.
  Auto-downloads (~540 MB) into `models/sherpa-onnx-nemo-haas-ja-v1.0-int8`;
  offline-only, CPU. Also accepted by `sherox.server`. If you tried an earlier
  `models/haas-ja-int8` (community conversion), delete it.
- `sherox.align`: word-level forced alignment of an existing transcript to
  audio, writing documented JSON (`schema_version` 1) with per-word
  `start`/`end`/`score`/`status`. Words that cannot be aligned are kept as
  `unaligned` with `null` timestamps; failures exit 1 with a clear message.
  Backends sit behind `sherox.alignment.AlignerBackend`; the default `ctc`
  backend runs a wav2vec2 CTC ONNX model (English, auto-downloaded, ~95 MB) via
  `onnxruntime` with a NumPy Viterbi — no PyTorch. Custom CTC models via
  `--model-dir`. Install with the new optional extra `sherox[align]`. See
  `ALIGN_MODEL.md`.
- `sherox.align --quality-check [{warn,fail}]`: checks the transcript against what
  the acoustic model hears without it (#21). Adds a `diagnostics` object to the
  JSON with suspected omissions, substitutions and speech missing from the
  transcript, unsupported characters, and hints on uncertain boundaries; `fail`
  exits 1 and writes nothing unless the verdict is `ok`. A Japanese word that is
  said with another reading from the dictionary (昨日 as きのう or さくじつ) is not an
  error, only the hint `other_reading`. `ctc` backend only.
- `sherox.align --units {token,mora,phone}`: adds times for units inside each word
  as a `units` object (#22): letters or kana, Japanese morae, or English phones.
  `lexicon` names the dictionary that readings and pronunciations come from, with
  its version for Japanese. Phones need the new `--backend pocketsphinx` (extra
  `sherox[align-phone]`), which also gives closer English word boundaries. Without
  these options the output is unchanged.
- `benchmark/benchmark_align.py`: word and phone boundary error and mismatch
  detection on hand-labelled TIMIT data, and word and mora boundary error and mismatch
  detection for Japanese on WildPhonemes, whose word edges people have corrected
  (#21, #22). Results are in `ALIGN_MODEL.md`.
- `sherox.align --language id`: Indonesian forced alignment with a wav2vec2 CTC
  model (auto-downloaded, ~317 MB). It needs no extra beyond `sherox[align]`.
  `benchmark/benchmark_align.py` can now measure other languages on Common Voice
  recordings with VoxCommunis word boundaries (`--common-voice`, `--language`).
- `sherox.align --language ja`: Japanese forced alignment with a hiragana
  wav2vec2 CTC model (auto-downloaded, ~317 MB). Unspaced text is segmented
  into words, and kanji, katakana, numbers, dates, common counters (4時 よじ,
  1本 いっぽん) and old kana (いすゞ, ヱビス) are converted to their reading;
  `--pretokenized` keeps existing spaces. Install with the new optional extra
  `sherox[align-ja]`.
- `sherox.predict` and `sherox.bundle.OnnxBundle`: classification and regression
  from named feature vectors with a portable ONNX bundle exported by another
  tool, such as Nkululeko (#20). The bundle's manifest, checksums, graph inputs
  and outputs, and feature names are validated; missing features, non-finite
  values, unsupported preprocessing and pickle bundles are errors. Install with
  the new optional extra `sherox[predict]`. The bundle contract is documented in
  `PREDICT_MODEL.md`.
- `sherox.predict --audio` and `--segments`: prediction from audio files or parts
  of them, for bundles that declare openSMILE functionals (`eGeMAPSv02`,
  `eGeMAPSv01a`, `GeMAPSv01a` or `ComParE_2016`). The openSMILE version, sampling
  rate and settings must match the bundle's declaration; anything else is an error.
  Install with the new optional extra `sherox[predict-audio]` (openSMILE's license
  allows non-commercial use only) (#20).
- `sherox.predict --hf-repo USER/NAME --revision COMMIT`: ONNX bundles from
  Hugging Face, pinned to a commit, verified and cached. The repository, commit and
  license are part of the JSON output (#20).
- `sherox.predict_server`: HTTP API for one ONNX bundle with `/predict` (feature
  vectors), `/predict/audio` and `/health` (#20).

- WAV, FLAC, OGG and MP3 files of any sample rate and channel count in `sherox.asr`,
  `sherox.segment`, `sherox.align`, `sherox.kws`, `sherox.wake`, `sherox.lid`,
  `sherox.sid` and the ASR servers. `sherox.predict` still accepts exactly what its
  bundle declares.
- `--channel` in the same commands, and a `channel` form field for `POST /transcribe`:
  what to use of files with several channels. A number selects one (`0` is the first),
  `mix` averages them, and `strict` accepts only mono. `mix` is the default for ASR,
  segmentation and alignment, where stereo was an error, and for the servers; `0` for
  `sherox.kws`, `sherox.wake`, `sherox.lid` and `sherox.sid`, as before. A notice tells
  what is used, on stderr for JSON output (#32).
- `sherox.server`: a WebSocket client can send `{"type": "stop"}` to get the text of
  its last words, followed by `{"type": "done"}`. The demo page does this.
- `sherox.segment --csv PATH`: writes the segments of a file as a table with the
  columns `file`, `start` and `end` (and `segment_file` with `--output-dir`), which
  `sherox.predict --segments` and Nkululeko read. `sherox.predict --segments` also
  accepts `source_file` instead of `file`, as in the tables of `audiokit`.
- `sherox.lid --wav` takes several files, and `--json` prints one line per file, e.g.
  `{"file": "a.wav", "language": "en", "name": "English"}`.
- Optional extra `sherox[kws]` (sentencepiece), needed for plain-text keywords.
- `sherox.tts`: the Supertonic voices `eng-supertonic`, `deu-supertonic`, `fra-supertonic`
  and `spa-supertonic`.
- `sherox.tts` and `sherox.tts_server` `--no-download`: offline mode that never uses the
  network; an error names the model files that are missing. `TTS_MODEL.md` lists what to
  install by hand (#30).
- `sherox.tts` and `sherox.tts_server` `--lexicon PATH`: pronunciations to add to the
  dictionary of the English voices `eng` and `eng-kitten`. Both commands also warn about
  words that these voices will probably leave out; the server lists them in the
  `X-Sherox-Missing-Words` header (#31).
- `benchmark/benchmark_tts.py`: compares the English voices on names, possessives,
  acronyms, numbers, dates and currency. Results are in `TTS_MODEL.md` (#31).
- `sherox.predict` checks the output `shape` of a bundle against the graph, accepts
  every capitalization of `level` (openSMILE writes `Functionals`), and refuses bundles
  with several targets (#20).

### Changed
- `sherox.asr` and `sherox.server` stop with an error when there is no default model
  for a `--language` or `--model-type`, instead of using an English one; pass
  `--model-dir`. `--model-type sense_voice` has its own default directory. Earlier
  versions put SenseVoice into `models/parakeet-tdt-0.6b-v2-int8`; if you used it
  without `--model-dir`, delete that directory. `sherox.asr_server` answers 422 for an
  unsupported `lang`, and languages with the same model share it in memory.
- Languages with a streaming-only model (`id`, `zh`, `ar`, `ru`, `th`, `vi`) use the
  streaming pipeline also with `--offline` and in `sherox.asr_server`, where they
  always failed.
- `sherox.asr --output-dir`: input files with the same name also get the name of their
  folder (`spk1_a.txt`, `spk2_a.txt`) instead of overwriting each other.
- `sherox.align` downloads the English model from a pinned revision.
- `sherox.wake --wav` with an empty file is an error, as in the other commands.
- `sherox.tts_server` answers 422 instead of 500 for invalid requests and unsupported
  languages, and also for a `speed` of 0 or less, which was accepted.
- `sherox.tts --lang deu`, `fra`, `spa` and `ind` use the Supertonic voice of the language,
  with a warning: another speaker, 44100 instead of 22050 Hz, and a download of ~120 MB.
  sherpa-onnx 2.0 removed espeak-ng, without which the old voices make no sound. With
  `--strict-lang` or `--model-dir` these languages are an error. `sherox.tts_server` names
  the voice that it used in the `X-Sherox-Voice` header (#30).
- `sherox.tts --model-dir` downloads only the shared English files, if they are neither in
  that directory nor in `models/`, and names the files that the directory lacks (#30).
- The extras with `onnxruntime` need version 1.19 or newer: older ones cannot be used with
  the NumPy version that sherox needs.
- `sherox[server]` needs Pydantic 2.4 or newer; `sherox.tts_server` cannot use older versions.
- `sherox[tts-ja]` installs `piper-plus` 1.x; `sherox.tts` cannot use 2.x.
- Minimum `sherpa-onnx` is now 2.0.4 (needed to load the official Haas-ja
  export, which uses TDT and `decoder_state_dim`); `uv.lock` updated to 2.0.4.
- Model archive downloads are now serialized per archive with a lock file
  (POSIX), so concurrent processes no longer race on the same download and
  extraction; a process that waited re-checks whether the model already exists.
  Archives are extracted into a hidden staging directory and published with a
  single rename, so an interrupted download never leaves a half-extracted model
  directory that later runs would accept.
- `download_file` now times out stalled connections (60 s), fails when a
  transfer ends short of the advertised size (the partial file is kept as
  `<name>.part` so a retry resumes), and accepts `to_stderr=True` to keep stdout clean.

### Fixed
- Text in square brackets is no longer lost from console output: messages
  showed `song [live].wav` as `song .wav`, a path containing `[/x]` crashed
  with a rich `MarkupError` instead of the real error, speaker names were cut
  the same way, and `sherox list-models` dropped `[align]` from the install hint.
- `sherox.asr` output files: the last utterance of a streaming run was missing, times
  of the second and later files of an `--offline` batch were shifted, `--offline --pipe
  --output` wrote nothing, and an `--output` folder that did not exist lost the
  transcript. SRT and VTT times were often 1 ms too low.
- `--capture-rate 48000` ended `sherox.asr`, `sherox.segment`, `sherox.sid` and
  `sherox.lid` as soon as the voice detection model was loaded.
- Whisper dropped everything after the first 30 s of a long segment or upload.
- Streaming mode: `--word-timestamps` printed nothing, and `--diarization` showed no
  speakers for files.
- Redirected or piped transcripts have one line per segment, without the level bar and
  its control characters, and `--json` has no blank lines. Characters that the console's
  encoding lacks (Japanese Windows) are printed as `?` instead of ending the program.
- `sherox.asr --json` printed the progress of a model download between the JSON lines.
- `sherox.lid` crashed on a file with only a few samples; the language is now `unknown`.
- An interrupted model download, extraction or copy into the shared cache was taken for
  a complete model by later runs. If a model file from an earlier version is damaged
  ("Protobuf parsing failed"), delete it once.
- A relative `SHEROX_CACHE_DIR` gave broken links.
- After the shared model cache was deleted, downloading a model again ended with a
  `NotADirectoryError`.
- `sherox.server` and `sherox.asr_server`: an upload without samples crashed the server,
  and a file that is not audio gave status 500 instead of 422.
- Demo page: the microphone never started, and the page was missing from installed
  packages.
- `sherox.kws`: `--keywords` ended with a `ModuleNotFoundError` on a normal install (now
  it says how to install `sherox[kws]`), a plain-text `--keywords-file` ended the program
  without a result, the first run failed when there was no `models/` folder, and a keyword
  at the very end of a file was not detected.
- `sherox.tts` wrote a file without sound for English (`eng`, the default, and
  `eng-kitten`) with sherpa-onnx 2.0. These voices now use the pronunciation dictionary
  and number rules of the sherpa-onnx project, downloaded on first use; words that the
  dictionary lacks, such as rare names, are left out. A text without any known word is
  an error (status 422 in `sherox.tts_server`).
- `sherox.tts` and `sherox.tts_server` report an error (status 422) instead of success for
  blank text, for a text of which the voice knows no word, and, with the Supertonic voices
  and `jpn`, for every single sentence that makes no sound. This includes a sentence in a
  script that these voices do not know, and a text without any Chinese character for `zho`:
  both became a noise. Audio with an invalid sample rate or invalid samples is
  status 500. No file is written then, and an existing one is kept (#31).
- `sherox.tts --lang eng-kitten` left out words next to signs such as `®`, `[ ]`, `« »`, a
  backtick, a no-break space or a no-break hyphen, without a warning. Both English voices
  now also read the unit in `80€`, `80£` and `25°C`, and the minus sign in `−5` (#31).
- `sherox.tts --lang eng-kitten` ignored `--model-dir` (#30).
- `sherox.tts` with Supertonic voices no longer pauses inside numbers and web addresses
  (`3.14`, `example.com`), and `sherox.tts_server` loads the `eng-kitten` model only once.
- `sherox.sid --enroll "John Smith"`: a name with spaces made the speaker file unreadable.
  Entries are now written with a tab between name and path; old files still work.
  `--enroll-mic` with a speaker file in a new folder lost the recording.
- Unreadable or missing audio files give a one-line error in `sherox.kws` and
  `sherox.wake` too, instead of a traceback.
- `sherox list-models` names the Japanese voice that is really used, and Japanese among
  the Supertonic languages.
- `sherox.asr --punctuation` always ended with a `RuntimeError` ("The model path is a
  directory"), also with `--punct-model`. `sherox list-models` gave a wrong size for the
  model: it is ~280 MB.
- `sherox.asr --punctuation` only adds marks. The model on its own doubles the marks of
  text that has punctuation, breaks numbers (`$ 5 . 20`), removes the spaces of Russian and
  Korean, and writes `，` and `。` in every language.
- `sherox.server`, streaming mode: after 5 minutes of silence in one connection, the next
  sentence was cut inside its first words (`NIGHTFA`, `LL`).
- `sherox.tts --output` with a new folder, or without the extension of an audio format,
  ended with a traceback after the synthesis. The folder is now created, and the
  extension is checked before a model is loaded.
- `sherox.sid --enroll` with a missing file enrolled the files before it, and a name that
  starts with `#` was read as a comment. `--enroll-mic` with a name that cannot be used,
  such as `a/b`, lost the recording: it is now an error before recording.
- `sherox.sid` ended with a traceback for a recording of less than ~25 ms; the speaker is
  now `unknown`, and such a reference recording is an error that names the file.
- `sherox.kws --wav` with `--chunk-size 0` never ended.
- `benchmark/benchmark_jvs.py`: `--gender` and the table by gender took `jvs001` to `jvs050`
  for women and the others for men, which is wrong for 55 of the 100 speakers. They now
  use `gender_f0range.txt` of the corpus, so earlier results by gender are wrong.
  `--subset falsetto10` found no files.
- `benchmark/benchmark_diarization.py`, whose results change: CER and KER compared the
  transcript in the order of time with a reference in the order of speakers, so a perfect
  transcript had errors; cpKER left out conversations without a transcript; and DER counted
  errors near a boundary inside a segment of another speaker, in spite of the collar.
  Further, DER lost all but one of several simultaneous speakers and depended on the
  order of the segments: overlapping speech is now scored for each speaker, as in NIST
  md-eval. cpCER and cpKER left out the text of extra speakers. The rates of a corpus are
  now total errors / total reference everywhere; they were means of rates in places. The
  reference is sorted by its timestamps. Results files have the raw counts, the scoring
  protocol and the number of conversations, and `--rescore FILE` scores older results
  again without audio and models.
- `benchmark/update_asr_diarization_leaderboard_jp.py` leaves out results with another
  scoring protocol, which includes all earlier ones, or for only a part of a dataset.
- `benchmark/update_asr_diarization_leaderboard_jp.py` crashed with a `KeyError` when a
  model had results for one dataset and for both. The newest result now counts.
- `benchmark/run_ja_benchmark.sh --precision` skipped a model that had results in another
  precision.
- `benchmark/benchmark.py --manifest` accepts pipes as separators, as its README says.
  The README named the wrong transcript files for LibriSpeech, and `benchmark_ja.py`
  printed the Adlib score, which uses the CER, as if it used the KER.
- README: options, model names and a Python example that did not exist.

## [0.9.0] - 2026-07-15

### Added
- `sherox.wake`: new wake-word detection subcommand backed by
  `livekit-wakeword`, supporting custom ONNX models (any language) from a
  microphone or WAV file. Supports multiple models at once, configurable
  `--threshold`, `--debounce`, and `--chunk-size`. Models are resolved from
  an explicit path or looked up under `models/<name>.onnx`.
- `sherox.tts --lang eng-kitten`: Kitten TTS Nano v0.8 (quantized, 24 kHz,
  8 speakers), auto-downloaded to `models/kitten/`.
- `sherox.tts`: Supertonic-3 multilingual model (24 kHz, 10 speakers,
  ~120 MB shared download) adds 25 new `--lang` codes — `kor`, `ara`, `bul`,
  `ces`, `dan`, `ell`, `est`, `fin`, `hin`, `hrv`, `hun`, `ita`, `lit`, `lav`,
  `nld`, `pol`, `por`, `ron`, `rus`, `slk`, `slv`, `swe`, `tur`, `ukr`, `vie`
  — plus `ind-supertonic` as an alternate Indonesian voice. Existing
  dedicated-model languages (`eng`, `deu`, `fra`, `spa`, `ind`, `zho`, `jpn`)
  are unaffected.
- `sherox list-models`: registry now includes `eng-kitten`, the
  Supertonic-3 entry, and the `wake` module.
- `--model-type nemo_ctc --language en`: auto-downloads
  `sherpa-onnx-nemo-ctc-en-conformer-medium` by default (small variant
  available via explicit `--model-dir`), exposing per-word CTC confidence
  for English without a manual download step.
- `sherox.asr --vad-min-silence-duration`, `--vad-threshold`,
  `--vad-min-speech-duration`: tunable VAD sensitivity/timing for the
  offline pipeline (previously only settable through `Config`, not the
  CLI), trading segmentation safety for lower end-to-end latency.
- `sherox.asr --vad-max-speech-duration`: caps how long the offline VAD
  will accumulate audio without a pause before force-cutting a segment
  (sherpa-onnx's own default is 20s and was previously not exposed at
  all); lower it for more frequent feedback during long, uninterrupted
  dictation.
- `sherox.asr --debug-latency`: prints per-segment `queue` / `decode` /
  `endpoint→text` timing to stderr for the offline pipeline, to identify
  where latency is actually going before tuning VAD or thread settings.
- `sherox.asr --mic` now auto-saves its transcript when the session ends
  or is interrupted with Ctrl+C — `--output`/`--output-dir` (previously
  WAV/pipe-only) now also apply to mic mode, and when neither is given it
  falls back to a timestamped file
  (`sherox_asr_<model>_YYYYMMDD_HHMMSS.txt`) under the system temp
  directory so a live session is never silently lost. Disable with
  `--no-save-transcript`.

### Changed
- Offline recognizers (`sherox.asr`, `sherox.server`) now run a throwaway
  warm-up decode right after model load, moving ONNX Runtime's cold-start
  cost into "Loading model…" instead of the user's first spoken utterance.

### Fixed
- `sherox.tts` Supertonic backend now reports the model's actual sample
  rate (`tts.sample_rate`) instead of an unset `audio.sample_rate`
  attribute, which could write WAV files with the wrong rate.

## [0.8.0] - 2026-06-07

### Changed
- `--listening` replaced by `--no-mic-level` across `asr`, `segment`, and `lid`
  — mic level bar is now **on by default** when using `--mic`; pass
  `--no-mic-level` to suppress it.
- `kws` (`sherox.kws --mic`) now shows the live RMS energy bar by default,
  consistent with all other mic-mode commands. Suppress with `--no-mic-level`.
- `livekit-wakeword` moved from core dependencies to the optional `wake` extra
  (`pip install sherox[wake]`).

## [Major.Minor.Patch] - YYYY-MM-DD

## [0.7.0] - 2026-06-04

### Added
- `sherox.sid --enroll-mic NAME`: enroll a new speaker by recording from the
  microphone. Uses Silero VAD to segment speech, saves each segment as a WAV
  file alongside `--speaker-file`, then appends entries. Press Ctrl+C when
  done speaking.
- `SidConfig` now exposes `vad_threshold`, `vad_min_silence_duration`, and
  `vad_min_speech_duration` fields, allowing callers to tune VAD segmentation
  for speaker identification without touching ASR defaults.

### Changed
- `--speaker-file` is no longer required; it defaults to `speakers.txt` in the
  current directory. If the default file is missing during `--mic`/`--wav`,
  the error message now suggests enrolling a speaker or specifying a custom
  path with `--speaker-file`.
- VAD parameters in `run_mic()` and `enroll_speaker_mic()` are now tuned for
  speaker identification (threshold=0.3, min_speech=1.0s, min_silence=1.0s)
  instead of the ASR defaults (threshold=0.1, min_speech=0.25s,
  min_silence=0.5s). This prevents tiny fragments from breath pauses and
  non-speech noise, producing 2-6 second segments that yield stable Titanet
  embeddings.
- Mic level bar (`show_mic_level`) is now enabled by default for both
  `--mic` and `--enroll-mic` modes, so users can see live RMS energy and
  verify the microphone is working.
- `_load_speaker_file` error message now includes actionable hints when the
  default `speakers.txt` is missing.

## [0.6.0] - 2026-06-03

### Added
- `python -m sherox`: the top-level CLI can now be invoked as a module via the
  new `sherox/__main__.py` entry point.
- Exception hierarchy in `sherox/__init__.py`: `SherpaError` (base) with
  `ModelNotFoundError`, `AudioError`, and `ConfigError`. Library code now raises
  these instead of calling `sys.exit()`, so callers (tests, embedding apps) can
  handle failures gracefully.
- `sherox.asr` / `sherox.segment`: validate that `--capture-rate` is
  `>= --sample-rate`, with a hint to use `--capture-rate 48000` for device
  compatibility.

### Changed
- CLI entry points (`asr`, `kws`, `lid`, `segment`, `server`, `sid`, `tts`) now
  delegate to a shared `utils.run_cli()` helper that maps `SherpaError` to exit
  code 1 and `KeyboardInterrupt` to 130.
- Consolidated the per-module `_safe_tar_members` implementations into a single
  `utils.safe_tar_members()` used by `asr`, `kws`, `lid`, and `tts`.

### Fixed
- `sherox.server` `/ws` online handler: network sends are no longer performed
  while holding `online_lock`, so a slow WebSocket client can no longer stall
  decoding for other connections. The decode/endpoint/reset sequence remains
  atomic under the lock.
- `utils.safe_tar_members()` now also rejects symlink/hardlink members whose
  target resolves outside the extraction directory (path-traversal hardening on
  Python < 3.12, where `tarfile` `filter="data"` is unavailable).
- `audio.mic_stream`: the input stream is now stopped and closed via
  `try/finally` so device resources are released when the generator is closed.

## [0.5.0] - 2026-05-21

### Added
- `sherox list-models`: new subcommand listing all auto-downloadable models
  across ASR, TTS, SID, KWS, VAD, punctuation and diarization modules.
  Output is a Rich table with columns: Module, Name, Language, Pipeline, Size,
  Notes. Supports `--module asr|tts|other|all` filter and `--no-color` for
  plain-text piping. Also accessible as `sherox.models`.
- `sherox.asr --no-color`: disable ANSI colour codes in transcript output,
  useful when redirecting to a file or piping to tools that do not interpret
  colour escapes (e.g. `sherox.asr --wav speech.wav --no-color > transcript.txt`).
- `sherox.asr --json`: emit each finalised segment as a newline-delimited JSON
  object `{"type":"segment","text":"...","start":0.0,"end":1.5}` (speaker key
  added when `--diarization` is active). Partial hypotheses are suppressed.
  Works with both online and offline pipelines, mic, WAV, and pipe modes.
  Example: `sherox.asr --mic --json | jq -r '.text'`
- `sherox.server` WebSocket endpoint `/ws` already streams both partial
  (`{"type":"partial"}`) and finalised (`{"type":"segment"}`) hypotheses in
  real-time (completed in v0.4.0, documented here for completeness).

### Changed
- `streaming.run_streaming()` and `streaming.run_offline_vad_streaming()` gain
  `json_output: bool` and `no_color: bool` keyword arguments.
- `streaming._rich_print()` gains an optional `console` parameter so callers
  can pass a `Console(no_color=True)` instance.
- New internal helper `streaming._emit_segment()` routes each finalised segment
  to either JSON stdout or Rich-formatted terminal output.

## [0.4.0] - 2026-05-21

### Added
- `sherox.asr --translate`: Whisper speech-to-English translation mode.
  Requires `--offline --model-type whisper`. Any non-Whisper model type
  (e.g. `sense_voice`) is rejected with a clear error.
- Chinese TTS support (`--lang zh` / `zho`): new `vits-icefall-zh-aishell3`
  model entry (8 kHz output, Simplified Chinese, lexicon-based G2P).
  Short aliases `zh`, `zh-cn`, `zh-tw`, `cmn`, `chi` all resolve to `zho`.
  The `build_tts()` path-resolution bug for lexicon-only models is fixed
  (empty `data_dir` is now passed as `""` rather than `str(model_dir / "")`).
- `sherox.sid --enroll NAME WAV [WAV…]`: enroll a new speaker without
  needing any model or VAD. Entries are appended to `--speaker-file` as
  absolute paths. Duplicate `name+path` pairs are silently skipped.
- `sherox.kws`: new keyword spotting subcommand backed by the Sherpa-ONNX
  Zipformer-GigaSpeech 3.3 M model (English, auto-downloaded).
  Supports `--mic` / `--wav`, `--keywords` (comma-separated string) or
  `--keywords-file` (plain-text file), configurable beam width and thread
  count. Each hit is printed with a wall-clock timestamp.

## [0.3.0] - 2026-05-21

### Added
- `--pipe` flag for `sherox.asr`: reads raw 16-bit LE mono PCM from stdin, enabling
  pipeline usage such as `arecord -f S16_LE -r 16000 -c 1 | sherox.asr --pipe` or
  `ffmpeg -i audio.mp4 -f s16le -ar 16000 -ac 1 - | sherox.asr --pipe`
- `sherox` bare entry point: `sherox --version` / `sherox -v` shows version, `sherox --help` lists subcommands

### Fixed
- `--model-type ja/ja-en/ja-en-mls-5k` short aliases now correctly resolve to their ReazonSpeech models
- Offline CTC recognizer builder now calls the correct `from_wenet_ctc` / `from_nemo_ctc` methods

## [0.2.0] - 2026-05-21

### Added
- Version number (sherox --version)
- CHANGELOG.md file

### Fixed
- German default model for ASR (--lang de)
