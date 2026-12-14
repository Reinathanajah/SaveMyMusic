# 15. Unbiased Tempogram & Motor Subdivision Clock

> Octave-unbiased Viterbi tempogram tracking and motor-rhythm subdivision clock inference in `TempogramViterbi.py`.

## Solving the Tempo Octave-Drift Problem

Standard librosa tempograms exhibit a well-known harmonic bias: during rapid continuous 16th-note or sextuplet motor passages, the highest autocorrelation peak shifts up by `1.5x` or `2.0x` (e.g., drifting from 128 BPM up to 170-187 BPM, inflating a 96-bar work into 112+ bars).

`engine/structure/TempogramViterbi.py` solves this via three coupled mechanisms:

1. **Octave-Unbiased Local Autocorrelation Tempogram**: Penalizes spurious harmonic over-multiples when strong sub-harmonic bar-level periodicity (4-beat or 3-beat bass anchors) is present.
2. **Motor Subdivision Clock Detection**: Analyzes the inter-onset interval (IOI) histogram of dense notes to identify the finest repeating motor pulse (e.g., 6 notes/beat for sextuplets or 4 notes/beat for 16ths) and maps it back to the true quarter-note tactus.
3. **Viterbi Continuous Tempo Trajectory**: Solves a dynamic-programming path across BPM states with smoothness transition costs broken cleanly at macro-regime cliffs (`Lento -> Allegro`), yielding a continuous per-second tempo trajectory immune to single-bar rubato spikes.

## Mathematical Formulations & Unbiased Fourier Tempogram

`TempogramViterbi.py` estimates **instantaneous tempo trajectories** without octave-doubling bias via the **short-time Fourier tempogram** `T(t, omega)` of `O_hyb[t]` decoded by a **Viterbi state sequence** over log-BPM bins `b_t`:

$$
T(t, \omega) = \left| \sum_{\tau=-L/2}^{L/2} w(\tau)\, O_{\text{hyb}}[t + \tau]\, e^{-j 2\pi \omega \tau} \right|
$$

$$
b_{1:N}^* = \arg\max_{b_{1:N}} \sum_{t=1}^{N} \Big[ \log P_{\text{emit}}(T_t \mid b_t) - \lambda_{\text{jump}} \big(\log_2 b_t - \log_2 b_{t-1}\big)^2 \Big]
$$

- **Subdivision Clock Coupling**: Resolves harmonic ambiguity (`BPM` vs `2 * BPM` vs `BPM / 2`) using **note IOI histograms** so virtuoso 16th/sextuplet runs never trick the tracker into double-tempo engraving.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 1.5: Structure & Meter**
- **Owned Tree Nodes**: `1` module(s) (`TempogramViterbi.py`)
- **Graphify Community Membership**: `Community 59`
- **Live AST Footprint**: `13` Graphify symbol nodes, `91` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_structure_BeatTracker_py["BeatTracker.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_structure_TempogramViterbi_py["TempogramViterbi.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (8)"]
    DN_engine_structure_OnsetEnvelopes_py["OnsetEnvelopes.py (5)"]
  end
  UP_engine_structure_BeatTracker_py --> OW_engine_structure_TempogramViterbi_py
  OW_engine_structure_TempogramViterbi_py --> DN_engine_Schema_py
  OW_engine_structure_TempogramViterbi_py --> DN_engine_structure_OnsetEnvelopes_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/structure/BeatTracker.py` | `3` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `8` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/structure/OnsetEnvelopes.py` | `5` | [14-Hybrid-Onset-Envelopes-And-Macro-Regimes](14-Hybrid-Onset-Envelopes-And-Macro-Regimes.md) |

### Verifying Test Suites (`tests/`)

- **Indirectly verified**: exercised via end-to-end pipeline suites (`test_export_roundtrip.py`, `test_stage3b_heatmap_and_ensemble.py`, `test_wp1_stateless_dual_sphere.py`).

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/structure/TempogramViterbi.py` | `engine.structure.TempogramViterbi` | `395` | `15` | `C59` | `91` | `0` | `0` | `0` / `12` |

### `engine/structure/TempogramViterbi.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_estimateSparseRegimeCurve` | internal | `L12` | `8` | `(clusters, regimeStartSec, regimeEndSec, clusterRateHz, i0, i1, nSeg, fps, bpmMin) -> np.nda...` | - |
| `_detectSustainedAccelerando` | internal | `L39` | `9` | `(clusters, regimeStartSec, regimeEndSec) -> bool` | - |
| `_estimateBassPriorAndAccelerando` | internal | `L56` | `13` | `(clusters, regimeStartSec, regimeEndSec) -> tuple[float, float, bool]` | - |
| `_scoreAcRow` | internal | `L87` | `15` | `(ac, W, bpms, lags, priorCenterBpm, hasSustainedAccelerando) -> np.ndarray` | - |
| `_computeUnbiasedTempogram` | internal | `L114` | `5` | `(useEnv, nSeg, nSteps, hopTg, winTg, bpms, lags, priorCenterBpm, hasSustainedAccelerando) ->...` | - |
| `_refineSteadyPriorCenter` | internal | `L147` | `7` | `(rawMat, bpms, priorCenterBpm) -> float` | - |
| `_collectWithinHandIois` | internal | `L163` | `8` | `(clusters, regimeStartSec, regimeEndSec) -> tuple[np.ndarray, np.ndarray] \| None` | - |
| `_sparseCadenceLocalBpm` | internal | `L186` | `7` | `(allCtReg, tC, refBeatSec, priorCenterBpm) -> float` | - |
| `_estimateMotorSubdivisionClock` | internal | `L206` | `15` | `(clusters, regimeStartSec, regimeEndSec, nSteps, hopTg, fps, priorCenterBpm) -> tuple[np.nda...` | Pillar A (Sprint 5): Self-calibrating within-hand motor subdivision clock. |
| `_buildTempogramScoreMatrix` | internal | `L266` | `9` | `(rawMat, bpms, logBpms, motorCenter, isSparseCadence, priorCenterBpm, priorSigmaOct, hasSust...` | - |
| `_viterbiTempoPath` | internal | `L307` | `11` | `(scoreMat, bpms, logBpms, isSparseCadence, hasSustainedAccelerando, hasMotorClock) -> np.nda...` | - |
| `_estimateRegimeTempoCurve` | internal | `L344` | `10` | `(envMain, envBass, regimeStartSec, regimeEndSec, clusterRateHz, clusters, fps, bpmMin, bpmMa...` | Estimate smooth time-varying BPM trajectory `bpm_curve[f]` across one macro-regime. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [14. Hybrid Onset Envelopes & Regimes](14-Hybrid-Onset-Envelopes-And-Macro-Regimes.md) | Next: [16. Bar-Phase DP Beat Tracker](16-Bar-Phase-DP-Beat-Tracker.md)
