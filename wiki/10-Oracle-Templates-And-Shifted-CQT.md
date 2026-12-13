# 10. Oracle Templates & Shifted-CQT Interpolation

> Attack/sustain/release slicing, harmonic ratio H1..H10 measurement, and chromatic template interpolation in `OracleTemplates.py`.

## Probe Slicing & Acoustic Fingerprinting

Each MuseScore 4 calibration probe emits evenly spaced notes at `probeBpm = 60.0` (`2.0 s` sounding duration + `2.0 s` release rest = `4.0 s` stride per pitch). `engine/calibration/OracleTemplates.py` extracts four deterministic acoustic measurements per `(instrument, pitch, dynamic)`:

1. **Attack Window (`[0.00, 0.20] s`)**: Captures transient bow bite or piano hammer impact (`attackRms`).
2. **Sustain Window (`[0.25, 1.80] s`)**: Computes mean unit-L2 CQT spectral template `sustainCqt` (`252` bins at `36` bins/octave), raw `sustainCqtNorm`, `sustainRms`, `spectralCentroidHz`, and normalized harmonic peak ratios `H1..H10`.
3. **Release / De-Tail Window (`[2.05, 3.85] s`)**: Computes the decay spectral template `tailCqt` and exponential release time `tailDecaySec` (`-20 dB` drop time).
4. **Chromatic Shifted-CQT Interpolation (`interpolateMissingTemplates`)**: When `pitchStepSemitones > 1`, unprobed intermediate pitches are synthesized by shifting the nearest probed CQT templates along the log-frequency axis by exactly `3 * delta_semitones` bins (`36 bpo = 3 bins/semitone`) and blending smoothly.

## Verified MuseSounds 1-Note Fidelity

Across real MuseScore 4.7.8 MuseSounds Core renders (`tests/test_sprint8_tuning_detail_codec.py`), calibrated 3-dynamic piano templates achieve single-note CQT projection residuals **below `0.08`** across all three dynamics (`p`, `mf`, `f`) with strictly monotonic spectral brightness (`centroid(p) < centroid(mf) < centroid(f)` on C4).

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/calibration/OracleTemplates.py` | `engine.calibration.OracleTemplates` | 300 | 12 | 0 | 10 |

### `engine/calibration/OracleTemplates.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `midiToStepAlterOctave` | `(midi, keyFifths, keyMode, melodicDir)` -> `tuple[str, int, int]` | 10 | Convert MIDI pitch to MusicXML (step, alter, octave) with key-aware voice-leading spelling. |
| `computeCqtMagnitude` | `(audio, cqtCfg, tuning)` -> `np.ndarray` | 4 | Phase-invariant CQT magnitude spectrogram [n_bins, n_frames] with safe short-signal padding. |

---**Navigation:** [Wiki Home](Home.md) | Prev: [09. MuseScore 4 Batch Oracle](09-MuseScore4-Batch-Oracle.md) | Next: [11. DeTailStore & Multi-Dynamic Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md)
