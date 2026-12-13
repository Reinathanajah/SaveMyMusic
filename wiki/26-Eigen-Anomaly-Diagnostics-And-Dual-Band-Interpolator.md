# 26. Eigen-Anomaly Diagnostics & Dual-Band Pedal Interpolator

> Residual eigen-decomposition (`EigenNewton.py`, `EigenModels.py`) and dual-band per-note pedal demudding (`DualBandInterpolator.py`).

## Eigen-Anomaly Diagnostics (`EigenNewton.py` & `EigenModels.py`)

After Gauss-Newton continuous alignment, remaining high-residual bars contain discrete transcription errors (missing notes, spurious ghost notes, or +-1 semitone / octave pitch swaps). `engine/spectral/EigenNewton.py` analyzes the signed residual spectrogram $R = V_{\text{obs}} - \hat{V}$ and its principal spectral modes to produce strictly typed `EigenAnomalyReport` diagnostics (models extracted into `engine/spectral/EigenModels.py`):

- **`MissingNoteCandidate`**: Positive residual surplus (`surplusDb >= +4.5 dB`) backed by strong `HotSpectralDB.pitchPhaseCoherence` and local onset flux.
- **`SpuriousNoteCandidate`**: Negative residual deficit (`deficitDb <= -6.0 dB`) with weak fundamental `h1Support`.
- **`PairedSwapCandidate`**: Simultaneous nearby deficit on predicted pitch $p_{\text{from}}$ and surplus on pitch $p_{\text{to}}$ with positive `coherenceDelta`, pinpointing exact semitone/octave mis-assignments for DNA-verified or BYOK symbolic review.

## Dual-Band Per-Note Interpolation & Pedal Demudder (`DualBandInterpolator.py`)

Heavy concert-hall reverberation and sustain pedal (`CC64`) wash together sustained harmonic decay with crisp foreground note attacks. `engine/spectral/DualBandInterpolator.py` separates each note's acoustic evidence into:
- **Transient / Attack Band**: Drives sharp articulation and onset energy measurements.
- **Sustain / Decay Band**: Compensates for `hallRt60Sec` tail overlap and active sustain pedal de-mudding (`enablePedalDemudder`), refining per-note effective duration and dynamic energy without erasing genuine legato phrasing.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/spectral/EigenNewton.py` | `engine.spectral.EigenNewton` | 500 | 10 | 1 | 15 |
| `engine/spectral/EigenModels.py` | `engine.spectral.EigenModels` | 126 | 4 | 4 | 0 |
| `engine/spectral/DualBandInterpolator.py` | `engine.spectral.DualBandInterpolator` | 427 | 12 | 1 | 17 |

### `engine/spectral/EigenNewton.py`
#### Classes & Data Contracts

- **`_EigenContext`**: Shared read-only spectral state for one eigen-anomaly audit.
  - Fields: `hotDb`, `Vo`, `vPred`, `rSigned`, `nBins`, `T`, `wPitch`, `pitchHasCol`, `fsec`, `fluxMed`, `noiseFloor`, `bpo`, `fminHz`
  - Methods: `midiBin(p)`, `hzBin(fHz)`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `analyzeEigenAnomaliesAndGaussNewton` | `(graph, hotDb, preset, store, cqtCfg, codecProfile, ...)` -> `EigenAnomalyReport` | 8 | Unified Hot `float64` Reassigned-DFT Eigenmode + Inner Gauss-Newton Acoustic Analyzer: |

### `engine/spectral/EigenModels.py`
#### Classes & Data Contracts

- **`MissingNoteEigenCandidate(CamelModel)`**: Physical surplus eigenmode anomaly indicating a likely missed note.
  - Fields: `measureNumber`, `onsetSec`, `offsetSec`, `midiPitch`, `suggestedInstrumentId`, `surplusDb`, `harmonicCombScore`, `phaseCoherence`, `transientFluxRatio`, `confidence`
- **`SpuriousNoteEigenCandidate(CamelModel)`**: Physical deficit eigenmode anomaly indicating a likely false-positive ghost note.
  - Fields: `noteIndex`, `measureNumber`, `instrumentId`, `midiPitch`, `onsetSec`, `offsetSec`, `velocity`, `deficitDb`, `h1SupportRatio`, `phaseCoherence`, `confidence`
- **`PairedSwapEigenCandidate(CamelModel)`**: F28 Paired +-1 semitone or +-12 octave swap diagnostic (Zero-Audio-Egress safe).
  - Fields: `noteIndex`, `measureNumber`, `instrumentId`, `fromPitch`, `toPitch`, `swapKind`, `onsetSec`, `offsetSec`, `surplusDb`, `deficitDb`, `coherenceDelta`, `confidence`
- **`EigenAnomalyReport(CamelModel)`**: Compact symbolic eigen-anomaly summary (Zero-Audio-Egress safe for BYOK).
  - Fields: `gaussNewton`, `missingNoteCandidates`, `spuriousNoteCandidates`, `pairedSwapCandidates`, `barsAudited`
  - Methods: `toByokContext(maxMissing, maxSpurious, maxSwaps)`

### `engine/spectral/DualBandInterpolator.py`
#### Classes & Data Contracts

- **`DualBandInterpolationReport`**
  - Fields: `notesInterpolated`, `fakeStaccatosCleared`, `legatoSlursRestored`, `softStemsClarified`, `pedalsBefore`, `pedalsAfter`, `pedalCoverageBeforePct`, `pedalCoverageAfterPct`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `applyDualBandPerNoteInterpolation` | `(graph, hotDb, audio, sampleRate, cqtCfg, hallRt60Sec, ...)` | 9 | Dual-Band Per-Note Interpolator (Fast-Time 1024-pt Transient Band + High-Freq 4096-pt |

---**Navigation:** [Wiki Home](Home.md) | Prev: [25. Continuous Gauss-Newton Optimizer](25-Continuous-Gauss-Newton-Optimizer.md) | Next: [27. Grid Viterbi DP Quantizer](27-Grid-Viterbi-DP-Quantizer.md)
