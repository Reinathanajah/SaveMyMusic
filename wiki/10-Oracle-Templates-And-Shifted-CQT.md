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
- **Graphify Community Membership**: `Community 45`, `Community 50`, `Community 148`
- **Live AST Footprint**: `15` Graphify symbol nodes, `153` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_calibration_MuseScoreOracle_py["MuseScoreOracle.py (7)"]
    UP_engine_calibration_OracleProbeXml_py["OracleProbeXml.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_calibration_OracleTemplates_py["OracleTemplates.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Config_py["Config.py (18)"]
    DN_engine_Schema_py["Schema.py (12)"]
    DN_engine_ingress_CodecProfile_py["CodecProfile.py (7)"]
  end
  UP_engine_calibration_MuseScoreOracle_py --> OW_engine_calibration_OracleTemplates_py
  UP_engine_calibration_OracleProbeXml_py --> OW_engine_calibration_OracleTemplates_py
  OW_engine_calibration_OracleTemplates_py --> DN_engine_Config_py
  OW_engine_calibration_OracleTemplates_py --> DN_engine_Schema_py
  OW_engine_calibration_OracleTemplates_py --> DN_engine_ingress_CodecProfile_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/calibration/MuseScoreOracle.py` | `7` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/calibration/OracleProbeXml.py` | `3` | [01-Architecture-Overview](01-Architecture-Overview.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Config.py` | `18` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/Schema.py` | `12` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/ingress/CodecProfile.py` | `7` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_oracle_templates.py` | `17` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/calibration/OracleTemplates.py` | `engine.calibration.OracleTemplates` | `432` | `15` | `C45` | `153` | `8` | `0` | `2` / `12` |

### `engine/calibration/OracleTemplates.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LOGGER` | `L19` | `logging.getLogger(__name__)` |
| `_STEP_NAT_PC` | `L21` | `{'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}` |
| `_STEP_ALTER_SHARP` | `L22` | `[('C', 0), ('C', 1), ('D', 0), ('D', 1), ('E', 0), ('F', 0), ('F', 1), ('G', 0), ('G', 1), ('A', 0), ('A', 1), ('B', 0)]` |
| `_STEP_ALTER_FLAT` | `L26` | `[('C', 0), ('D', -1), ('D', 0), ('E', -1), ('E', 0), ('F', 0), ('G', -1), ('G', 0), ('A', -1), ('A', 0), ('B', -1), ('B', 0)]` |
| `_STEP_ALTER_AMINOR` | `L30` | `[('C', 0), ('C', 1), ('D', 0), ('D', 1), ('E', 0), ('F', 0), ('F', 1), ('G', 0), ('G', 1), ('A', 0), ('B', -1), ('B', 0)]` |
| `_SHARP_LETTERS` | `L34` | `('F', 'C', 'G', 'D', 'A', 'E', 'B')` |
| `_FLAT_LETTERS` | `L35` | `('B', 'E', 'A', 'D', 'G', 'C', 'F')` |
| `_MINOR_SUBTONIC_BY_FIFTHS_MOD7` | `L36` | `('G', 'D', 'A', 'E', 'B', 'F', 'C')` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_keyDiatonicAndLeadingMaps` | internal | `L39` | `8` | `(keyFifths, keyMode) -> tuple[dict[int, tuple[str, int]], tuple[int, tuple[str, int]] \| None]` | - |
| `_validateSpellingInputs` | internal | `L59` | `10` | `(midi, keyFifths, keyMode, melodicDir) -> tuple[int, int, int]` | - |
| `midiToStepAlterOctave` | **public** | `L73` | `8` | `(midi, keyFifths, keyMode, melodicDir) -> tuple[str, int, int]` | Convert MIDI pitch to MusicXML (step, alter, octave) with key-aware voice-leading spelling. |
| `computeCqtMagnitude` | **public** | `L102` | `10` | `(audio, cqtCfg, tuning) -> np.ndarray` | Phase-invariant CQT magnitude spectrogram [nBins, nFrames] with safe short-signal padding. |
| `_extractHarmonicRatios` | internal | `L140` | `7` | `(cqtVec, midiPitch, cqtCfg, maxHarmonics) -> list[float]` | - |
| `_shiftCqtVector` | internal | `L160` | `7` | `(vec, deltaSemitones, binsPerOctave) -> np.ndarray` | - |
| `_safeRms` | internal | `L174` | `3` | `(seg) -> float` | - |
| `_noiseFloorStopIndex` | internal | `L181` | `5` | `(postRms, peak) -> int` | Find first frame index where postRms reaches the flat noise floor plateau (prevents +317% bias). |
| `_estimateTailDecaySec` | internal | `L194` | `11` | `(tailAudio, sr) -> float` | Estimate t_10% (-20 dB amplitude decay time = tau * ln(10)) via vectorized NumPy RMS. |
| `_sliceSinglePitchTemplate` | internal | `L233` | `9` | `(instrument, midiPitch, idx, audio, V, cqtFreqs, sr, cqtCfg, measureSec, noteSec, dynKey) ->...` | - |
| `_sliceProbeAudioIntoTemplates` | internal | `L299` | `8` | `(instrument, pitches, audio, sr, cqtCfg, calCfg, dynKey, probeTuningBins) -> dict[int, tuple...` | - |
| `_averageChannelRecords` | internal | `L344` | `15` | `(instrumentId, midiPitch, dynKey, cqtCfg, recs) -> DeTailRecord` | - |
| `_mergeMultiChannelTemplates` | internal | `L369` | `7` | `(instrument, pitches, chNames, perChResults, cqtCfg, dynKey) -> tuple[dict[int, tuple[DeTail...` | - |
| `_sliceProbeWavIntoTemplates` | internal | `L398` | `3` | `(instrument, pitches, wavPath, cqtCfg, calCfg, ffmpegPath, probeTuningBins) -> tuple[dict[in...` | Slice a rendered calibration probe WAV into templates across codecs. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [09. MuseScore 4 Batch Oracle](09-MuseScore4-Batch-Oracle.md) | Next: [11. DeTailStore & Multi-Dynamic Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md)
