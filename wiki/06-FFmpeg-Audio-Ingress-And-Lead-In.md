# 06. FFmpeg Audio Ingress & Lead-In Detection

> Deterministic media probing, 44.1 kHz mono PCM decoding, silence lead-in trimming, and lossless slicing via `FFmpegLoader.py`.

## Media Ingress Pipeline

`engine/ingress/FFmpegLoader.py` abstracts all container formats (`.mp4`, `.m4a`, `.webm`, `.ogg`, `.mp3`, `.wav`, `.flac`) into normalized `float32` mono PCM at `44,100 Hz` (`CQTConfig.sampleRate`).

### Key Operations

1. **`probeAudio`**: Invokes `ffprobe -v error -print_format json -show_format -show_streams` to populate `AudioMetadata` (`durationSec`, `sampleRate`, `channels`, `codec`, `bitRate`). Falls back cleanly to `soundfile.info` when probing local WAV/FLAC without `ffprobe`.
2. **`decodeAudio`**: Executes headless `ffmpeg -nostdin -i <input> -vn -ac 1 -ar 44100 -f f32le pipe:1` directly into a NumPy `float32` buffer with zero temporary WAV files on disk.
3. **`exportAudioSlice`**: Extracts exact `[startSec, endSec]` segments for dirty-slice acoustic comparison and debugging.
4. **`detectAudioLeadInSec`**: Measures initial studio silence or concert-hall audience room noise before the first musical attack so Bar 1 Beat 1 aligns cleanly without accumulating phantom leading rests in MusicXML.

## Lead-In & Applause Guard Interaction

Accurate `leadInSec` estimation feeds into both `StructureMap.leadInSec` and MusicXML metadata (`<miscellaneous-field name="savemymusic:lead-in-sec">`), enabling `evaluateDryWavEnvelopeMetrics` to align MuseScore 4 dry playback against live concert recordings down to 20 ms resolution.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/ingress/FFmpegLoader.py` | `engine.ingress.FFmpegLoader` | 283 | 11 | 0 | 9 |
| `engine/ingress/__init__.py` | `engine.ingress` | 37 | 0 | 0 | 0 |

### `engine/ingress/FFmpegLoader.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `detectAudioLeadInSec` | `(audio, sampleRate, maxScanSec)` -> `float` | 8 | F01 Ingress Lead-In Detector: |
| `alignAudioToLeadIn` | `(audio, sampleRate, leadInSec)` -> `np.ndarray` | 5 | Trim exact `lead_in_sec` leading silence so sample 0 aligns with Measure 1 Beat 1. |
| `probeAudio` | `(sourcePath, ffmpegPath)` -> `AudioMetadata` | 11 | Internal pipeline helper. |
| `decodeAudio` | `(sourcePath, sampleRate, ffmpegPath)` -> `tuple[np.ndarray, int]` | 6 | Decode MP4/WAV/MP3/FLAC into 44.1 kHz mono float32 PCM in [-1.0, 1.0]. |
| `exportSlice` | `(sourcePath, outWav, startSec, endSec, sampleRate, ffmpegPath)` -> `Path` | 3 | Slice an audio/video file cleanly to a 44.1 kHz mono WAV segment. |

### `engine/ingress/__init__.py`
---**Navigation:** [Wiki Home](Home.md) | Prev: [05. Schema & CamelModel IR](05-Schema-And-CamelModel-IR.md) | Next: [07. Hall Reverb & Concert Tuning](07-Hall-Reverb-And-Concert-Tuning.md)
