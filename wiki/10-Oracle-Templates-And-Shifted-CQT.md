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

## Mathematical Formulations & Shifted-CQT Chromatic Interpolation

When `pitchStepSemitones > 1`, `OracleTemplates.py` synthesizes **unprobed semitone templates** `w_{p + delta}` by **exact logarithmic bin shifting** of the nearest rendered anchor template `w_p` along the `36`-bpo CQT axis (`3` bins per semitone):

$$
w_{p + \Delta p}[k] = \frac{w_p[k - 3\Delta p]}{\sum_{j=0}^{251} w_p[j - 3\Delta p] + \epsilon}
$$

- **Harmonic Ratios & Spectral Centroid**: From each probe's sustain window `V_sus`, `OracleTemplates.py` extracts **first-10 harmonic amplitudes** `H_1 .. H_10`, **spectral centroid** `C_s`, and **exponential release de-tail time** `tau_tail`:

$$
C_s = \frac{\sum_{k=0}^{251} f_k \, \bar{V}_k}{\sum_{k=0}^{251} \bar{V}_k + \epsilon}, \qquad R_h = \frac{\bar{V}(k(h f_0))}{\bar{V}(k(f_0)) + \epsilon} \quad (h = 1, \dots, 10)
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 1: Calibration & Oracle**
- **Owned Tree Nodes**: `1` module(s) (`OracleTemplates.py`)
- **Graphify Community Membership**: `Community 100`
- **Live AST Footprint**: `11` Graphify symbol nodes, `97` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_calibration_MuseScoreOracle_py["MuseScoreOracle.py (12)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_calibration_OracleTemplates_py["OracleTemplates.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Config_py["Config.py (14)"]
    DN_engine_Schema_py["Schema.py (9)"]
    DN_engine_ingress_CodecProfile_py["CodecProfile.py (7)"]
  end
  UP_engine_calibration_MuseScoreOracle_py --> OW_engine_calibration_OracleTemplates_py
  OW_engine_calibration_OracleTemplates_py --> DN_engine_Config_py
  OW_engine_calibration_OracleTemplates_py --> DN_engine_Schema_py
  OW_engine_calibration_OracleTemplates_py --> DN_engine_ingress_CodecProfile_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/calibration/MuseScoreOracle.py` | `12` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Config.py` | `14` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/Schema.py` | `9` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/ingress/CodecProfile.py` | `7` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |

### Verifying Test Suites (`tests/`)

- **Indirectly verified**: exercised via end-to-end pipeline suites (`test_export_roundtrip.py`, `test_stage3b_heatmap_and_ensemble.py`, `test_wp1_stateless_dual_sphere.py`).

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/calibration/OracleTemplates.py` | `engine.calibration.OracleTemplates` | `300` | `12` | `C100` | `97` | `6` | `0` | `2` / `8` |

### `engine/calibration/OracleTemplates.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_STEP_ALTER_SHARP` | `L14` | `[('C', 0), ('C', 1), ('D', 0), ('D', 1), ('E', 0), ('F', 0), ('F', 1), ('G', 0), ('G', 1), ('A', 0), ('A', 1), ('B', 0)]` |
| `_STEP_ALTER_FLAT` | `L18` | `[('C', 0), ('D', -1), ('D', 0), ('E', -1), ('E', 0), ('F', 0), ('G', -1), ('G', 0), ('A', -1), ('A', 0), ('B', -1), ('B', 0)]` |
| `_STEP_ALTER_AMINOR` | `L22` | `[('C', 0), ('C', 1), ('D', 0), ('D', 1), ('E', 0), ('F', 0), ('F', 1), ('G', 0), ('G', 1), ('A', 0), ('B', -1), ('B', 0)]` |
| `_STEP_ALTER_1SHARP` | `L26` | `[('C', 0), ('C', 1), ('D', 0), ('D', 1), ('E', 0), ('F', 0), ('F', 1), ('G', 0), ('G', 1), ('A', 0), ('B', -1), ('B', 0)]` |
| `_SHARP_ORDER_PC` | `L30` | `(6, 1, 8, 3, 10, 5, 0)` |
| `_FLAT_ORDER_PC` | `L31` | `(10, 3, 8, 1, 6, 11, 4)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_keySignaturePcs` | internal | `L34` | `3` | `(keyFifths) -> set[int]` | - |
| `_flatKeySpelling` | internal | `L42` | `7` | `(pc, keyFifths, keyMode) -> tuple[str, int]` | - |
| `midiToStepAlterOctave` | **public** | `L50` | `10` | `(midi, keyFifths, keyMode, melodicDir) -> tuple[str, int, int]` | Convert MIDI pitch to MusicXML (step, alter, octave) with key-aware voice-leading spelling. |
| `computeCqtMagnitude` | **public** | `L75` | `4` | `(audio, cqtCfg, tuning) -> np.ndarray` | Phase-invariant CQT magnitude spectrogram [nBins, nFrames] with safe short-signal padding. |
| `_extractHarmonicRatios` | internal | `L101` | `6` | `(cqtVec, midiPitch, cqtCfg, maxHarmonics) -> list[float]` | - |
| `_shiftCqtVector` | internal | `L120` | `7` | `(vec, deltaSemitones, binsPerOctave) -> np.ndarray` | - |
| `_estimateTailDecaySec` | internal | `L134` | `5` | `(tailAudio, sr) -> float` | - |
| `_sliceProbeAudioIntoTemplates` | internal | `L154` | `5` | `(instrument, pitches, audio, sr, cqtCfg, calCfg, dynKey, probeTuningBins) -> dict[int, tuple...` | - |
| `_mergeMultiChannelTemplates` | internal | `L225` | `12` | `(instrument, pitches, chNames, perChResults, cqtCfg, dynKey) -> tuple[dict[int, tuple[DeTail...` | - |
| `_sliceProbeWavIntoTemplates` | internal | `L266` | `3` | `(instrument, pitches, wavPath, cqtCfg, calCfg, ffmpegPath, probeTuningBins) -> tuple[dict[in...` | Slice a rendered calibration probe WAV into templates across codecs. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [09. MuseScore 4 Batch Oracle](09-MuseScore4-Batch-Oracle.md) | Next: [11. DeTailStore & Multi-Dynamic Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md)
