# Supported Segmentation Models

`sherox.segment` performs VAD-based speech segmentation. It currently supports two VAD families:

- Silero VAD
- Ten-VAD

Both expect 16 kHz audio by default and are used to split audio into timestamped speech regions.

## Available Models

| `--vad-model` | Variant | Local Path | Source | Notes |
|--------------|---------|------------|--------|-------|
| `silero` | `silero_vad.onnx` | `models/silero_vad.onnx` | `asr-models/silero_vad.onnx` | Default |
| `ten-vad` | `ten-vad.int8.onnx` | `models/ten-vad.int8.onnx` | `asr-models/ten-vad.int8.onnx` | Default Ten-VAD variant |
| `ten-vad` | `ten-vad.onnx` | `models/ten-vad.onnx` | `asr-models/ten-vad.onnx` | Full-precision Ten-VAD variant |

## Examples

Default Silero:

```bash
sherox.segment --mic
```

Ten-VAD:

```bash
sherox.segment --mic --vad-model ten-vad
```

Explicit Ten-VAD variant:

```bash
sherox.segment --wav audio.wav --vad-model ten-vad --ten-vad-model ten-vad.onnx
```

## One channel of a recording for `sherox.predict`

`--csv` writes the times of the segments together with the name of the *input* file, and
`sherox.predict --segments` opens that file again. It accepts only mono files at the sample
rate that its model was trained with, so select the channel and the rate *before*
segmentation. For the first speaker of a stereo interview and a 16 kHz bundle:

```bash
ffmpeg -i interview.wav -af 'pan=mono|c0=c0' -ar 16000 speaker1.wav
sherox.segment --wav speaker1.wav --csv segments.csv
sherox.predict --model-dir ./bundle --segments segments.csv
```

Use `c0=c1` for the second channel. The times are the same as in the interview.

`--channel 1` alone is not enough here: it only selects what `sherox.segment` listens to, and
the table still refers to the stereo file. The clips of `--output-dir` are mono. To predict on
them, use `sherox.predict --audio` instead of the table, whose times belong to the input file.

## Related Options

- `--channel CHANNEL`: what to use of a file with several channels: a number (`0` is the
  first), `mix` (default) or `strict`; see the [README](README.md#files-with-several-channels)
- `--vad-model {silero,ten-vad}`
- `--ten-vad-model {ten-vad.onnx,ten-vad.int8.onnx}`
- `--threshold`
- `--min-silence`
- `--min-speech`
- `--sample-rate`
- `--capture-rate`
- `--output-dir`: save each segment as a WAV file
- `--csv`: with `--wav`, write the segments as a table with the columns `file`, `start` and
  `end` (seconds), and `segment_file` with `--output-dir`. `sherox.predict --segments` reads it.
