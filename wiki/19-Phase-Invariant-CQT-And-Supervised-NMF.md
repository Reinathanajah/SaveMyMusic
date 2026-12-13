# 19. Phase-Invariant CQT & BLAS Supervised NMF

> 36-bpo 7-octave CQT, locked-basis KL-NMF, overtone peeling (+12/+19/+28), sustained-peak clamping, and bow-attack onset backtracking.

## Phase-Invariant Multi-Resolution CQT

`engine/spectral/CQTNMF.py` transforms mono 44.1 kHz audio into a non-negative, phase-invariant Constant-Q magnitude spectrogram $V \in \mathbb{R}_+^{252 \times T}$ (`fmin = C1 = 32.70 Hz`, `binsPerOctave = 36` = 3 bins/semitone, `nOctaves = 7`, `hopLength = 512` = `11.61 ms/frame`). Zero-padding guarantees `_MIN_CQT_SAMPLES = 131072` so lowest-octave windows never underflow on short clips.

## BLAS-Vectorized Locked-Basis Supervised NMF

Given calibrated instrument sustain basis $W_{\text{fixed}} \in \mathbb{R}_+^{252 \times K}$ from `DeTailStore` (each column L1-normalized) plus $K_{\text{noise}}$ free adaptive noise columns $W_{\text{noise}}$, `runSupervisedNmf` minimizes KL divergence with L1 sparsity $\lambda_1$ via pure BLAS `dgemm` multiplicative updates:

$$H \leftarrow H \odot \frac{W^\top (V / (WH + \epsilon))}{W^\top \mathbf{1} + \lambda_1 + \epsilon}$$

$W_{\text{fixed}}$ stays strictly locked while only $W_{\text{noise}}$ adapts (under stronger `2.5x` sparsity penalty so real pitched energy prefers calibrated instrument columns).

## Acoustic De-Ghosting & Slow-Attack Decoding

`decodeActivationsToNotes` converts continuous activations $H$ into clean `NoteEvent` objects through six physical stages:

1. **Bottom-Up Low-Register Anchoring**: Attenuates bass templates (`midi <= 55`) lacking local $f_0$ energy (`< 4%` of frame peak).
2. **Top-Down Harmonic Overtone Peeling (`_peelHarmonicOvertones`)**: Suppresses cross-instrument `+12/+19` overtones (`< 0.42x`), same-instrument `+12/+19` self-overtones (`< 0.58x`), and ultra-weak `+28` bass 5th-harmonic bleed (`< 0.09x`) by `0.10x`.
3. **7-Frame Median Smoothing + Cross-Instrument & Vibrato Sideband Pruning**: Removes transient jitter, same-pitch cross-instrument bleed (`< 58%`), and $\pm 1$ semitone vibrato sidebands (`< 50%`).
4. **Transient-Clamped Sustained Peaks (`_effectiveInstrumentPeaks`)**: Uses `minimum_filter1d` of width `minFrames` to cap single-frame boundary/click spikes at `2.0x` sustained peak so brief clicks cannot inflate thresholds and erase steady notes.
5. **Coherent Per-Instrument Thresholding**: Active instruments passing `instPeak >= instrumentActivityRatio * globalPeak` use `threshOn = max(absFloor, activationRelThreshold * instrumentActivityRatio * gpEff, activationRelThreshold * instPeak)` so loud bass instruments (e.g., MuseSounds Cello) never starve quieter upper melodies (Violin).
6. **Hysteresis (`0.40 * threshOn`) + Bow-Attack Onset Backtracking (`_backtrackAttackRamps`)**: Walks confirmed spans leftward down to `0.25 * threshOn` to recover true string/wind bow-touch onsets without introducing false positives.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/spectral/CQTNMF.py` | `engine.spectral.CQTNMF` | 515 | 13 | 0 | 18 |
| `engine/spectral/__init__.py` | `engine.spectral` | 16 | 0 | 0 | 0 |

### `engine/spectral/CQTNMF.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `tuningBinsToCents` | `(tuningBins, binsPerOctave)` -> `float` | 1 | Convert CQT tuning deviation (fractions of a bin at `bins_per_octave`) to cents. |
| `tuningBinsToA4Hz` | `(tuningBins, binsPerOctave)` -> `float` | 1 | Convert CQT tuning deviation to exact concert reference frequency A4 in Hz. |
| `estimateAudioTuningBins` | `(audio, cqtCfg)` -> `float` | 13 | F04 Multi-Window Unwrapped Concert-Pitch Tuning Estimator: |
| `computePhaseInvariantCqt` | `(audio, cqtCfg, tuning)` -> `np.ndarray` | 4 | Compute non-negative, phase-invariant CQT magnitude spectrogram V [n_bins, n_frames]. |
| `runSupervisedNmf` | `(V, wFixed, nmfCfg, seedPriorH)` -> `tuple[np.ndarray, float]` | 10 | BLAS-vectorized KL-divergence Supervised NMF (V ~= W_fixed @ H_notes + W_noise @ H_noise) |
| `decodeActivationsToNotes` | `(H, keys, cqtCfg, nmfCfg, durationSec)` -> `list[NoteEvent]` | 12 | Decode continuous NMF activations H [K, T] into pruned, hysteresis-gated NoteEvents. |
| `transcribeAudioNmf` | `(audio, structure, preset, store, cqtCfg, nmfCfg, ...)` -> `CandidateNoteGraph` | 10 | Full Stage 1 phase-invariant CQT + BLAS Supervised NMF transcription. |

### `engine/spectral/__init__.py`
---**Navigation:** [Wiki Home](Home.md) | Prev: [18. Key Viterbi HMM & Form Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) | Next: [20. Neural Piano (Transkun V2) Frontend](20-Neural-Piano-Transkun-Frontend.md)
