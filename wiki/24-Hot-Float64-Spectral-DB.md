# 24. Hot Float64 Complex Spectral DB

> Tuning-shifted 64-bit complex CQT store and harmonic phase-coherence queries in `HotSpectralDB.py`.

## Motivation: Zero-Recomputation Acoustic Evidence

During Stage 2 refinement, multiple subsystems (Dual-Band Interpolator, Gauss-Newton Optimizer, Eigen-Anomaly Detector, and Dual-Clock Bus) need high-precision magnitude and phase queries at arbitrary `(midiPitch, frameRange)` slices. Computing `librosa.cqt` repeatedly would bottleneck CPU execution.

## Architecture of `HotSpectralDB`

`engine/spectral/HotSpectralDB.py` precomputes **once per recovery run**:

1. **Tuning-Shifted Complex CQT (`cqtComplex`, `cqtMag`)**: Computed in `complex128` / `float64` on a frequency grid shifted precisely by `hallProfile.tuningBins` so `cqtFreqsHz[0] = fmin_440 * 2^(tuningBins / binsPerOctave)`.
2. **Instantaneous Frequency & Phase Coherence (`pitchPhaseCoherence`)**: Measures temporal phase stability of a candidate pitch's fundamental bin across frames `[f0, f1]`:
   $$\text{Coh}(p, f_0, f_1) = \left|\frac{1}{f_1 - f_0} \sum_{t=f_0}^{f_1-1} \exp\!\left(j \left(\Delta\phi_p(t) - \bar{\omega}_p\right)\right)\right| \in [0, 1]$$
   Real struck/bowed notes exhibit crisp phase coherence (`>= 0.55`), whereas concert-hall diffuse noise or reverb tails exhibit low phase coherence (`< 0.35`).
3. **Bar-Slice Energy & Harmonic Support Queries**: Provides $O(1)$ NumPy slice lookups for fundamental `H1` support, surplus/deficit dB residuals, and spectral flux onset peaks.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/spectral/HotSpectralDB.py` | `engine.spectral.HotSpectralDB` | 166 | 6 | 1 | 1 |

### `engine/spectral/HotSpectralDB.py`
#### Classes & Data Contracts

- **`HotSpectralDB`**: Local-only highest-precision `float64` Multi-Resolution Spectral Database:
  - Fields: `sampleRate`, `hopLength`, `frameDurationSec`, `tuningBins`, `vCqt`, `cqtFreqsHz`, `stftHiMag`, `stftHiPhaseCoh`, `stftHiFreqsHz`, `transientFlux`, `tuningCents`, `referenceA4Hz`, `binsPerOctave`, `fminMidi`, `barCache`
  - Methods: `midiToCqtBin(midiPitch)`, `pitchPhaseCoherence(midiPitch, f0Idx, f1Idx)`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `buildHotSpectralDb` | `(audio, cqtCfg, hallProfile, vObsPrecomputed)` -> `HotSpectralDB` | 6 | Build the local-only `float64` Multi-Resolution Reassigned DFT + CQT Hot Database. |

---**Navigation:** [Wiki Home](Home.md) | Prev: [23. MIDI Seed Fusion](23-MIDI-Seed-Fusion.md) | Next: [25. Continuous Gauss-Newton Optimizer](25-Continuous-Gauss-Newton-Optimizer.md)
