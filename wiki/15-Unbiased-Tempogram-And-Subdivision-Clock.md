# 15. Unbiased Tempogram & Bilateral Motor Subdivision Clock

> Octave-unbiased Viterbi tempogram tracking (`TempogramViterbi.py`) and within-hand motor subdivision clock + 1D bilateral tempo smoothing (`MotorTempoClock.py`).

## Solving Tempo Octave-Drift & Preserving Macro Cliffs

Standard librosa tempograms shift up by `1.5x` or `2.0x` during continuous 16th-note or sextuplet motor runs. SaveMyMusic solves this via two specialized modules:

1. **`engine/structure/TempogramViterbi.py`**: Computes an octave-unbiased autocorrelation tempogram, refines halved asymmetric bass priors (`_refineHalvedAsymmetricBassPrior`), detects sustained accelerandi, and decodes a continuous log-BPM Viterbi trajectory broken cleanly at macro-regime cliffs (`Lento -> Allegro`).
2. **`engine/structure/MotorTempoClock.py`**: Extracts within-hand IOI cadence intervals (`_estimateMotorSubdivisionClock`) to recover the true quarter-note tactus from dense motor subdivisions and applies edge-preserving 1D bilateral smoothing (`bilateralSmoothTempo1d`) so intra-regime rubato smooths cleanly without blurring macro tempo jumps.

## Mathematical Formulations & Unbiased Fourier Tempogram + Bilateral Motor Clock

`TempogramViterbi.py` estimates **instantaneous tempo trajectories** without octave-doubling bias via the **short-time Fourier tempogram** `T(t, omega)` decoded by a **Viterbi log-BPM DP**:

$$
T(t, \omega) = \left| \sum_{\tau=-L/2}^{L/2} w(\tau)\, O_{\text{hyb}}[t + \tau]\, e^{-j 2\pi \omega \tau} \right|, \qquad b_{1:N}^* = \arg\max_{b_{1:N}} \sum_{t=1}^{N} \Big[ \log P_{\text{emit}}(T_t \mid b_t) - \lambda_{\text{jump}} \big(\log_2 b_t - \log_2 b_{t-1}\big)^2 \Big]
$$

- **1D Bilateral Tempo Smoother & Motor Subdivision Clock (`MotorTempoClock.py`)**: Preserves sharp macro tempo cliffs (`Lento -> Allegro`) while smoothing intra-regime rubato jitter via edge-preserving bilateral weights over within-hand IOI cadence intervals:

$$
\tilde{b}_i = \frac{\sum_{j} w_s(|i - j|) \, w_r(|\log_2 b_j - \log_2 b_i|) \, b_j}{\sum_{j} w_s(|i - j|) \, w_r(|\log_2 b_j - \log_2 b_i|)}, \qquad w_s(d) = e^{-d^2 / (2\sigma_s^2)}, \qquad w_r(\delta) = e^{-\delta^2 / (2\sigma_r^2)}
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 1.5: Structure & Meter**
- **Owned Tree Nodes**: `2` module(s) (`MotorTempoClock.py, TempogramViterbi.py`)
- **Graphify Community Membership**: `Community 186`
- **Live AST Footprint**: `33` Graphify symbol nodes, `287` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_structure_BeatTracker_py["BeatTracker.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_structure_MotorTempoClock_py["MotorTempoClock.py"]
    OW_engine_structure_TempogramViterbi_py["TempogramViterbi.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (15)"]
    DN_engine_structure_OnsetEnvelopes_py["OnsetEnvelopes.py (6)"]
  end
  OW_engine_structure_TempogramViterbi_py --> OW_engine_structure_MotorTempoClock_py
  OW_engine_structure_MotorTempoClock_py --> DN_engine_Schema_py
  OW_engine_structure_MotorTempoClock_py --> DN_engine_structure_OnsetEnvelopes_py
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
| `engine/Schema.py` | `15` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/structure/OnsetEnvelopes.py` | `6` | [14-Hybrid-Onset-Envelopes-And-Macro-Regimes](14-Hybrid-Onset-Envelopes-And-Macro-Regimes.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_tempogram_viterbi_unit.py` | `23` |
| `tests/test_t4_meter_tempo_stabilization.py` | `9` |
| `tests/test_wave1_t1_t4_bugfixes.py` | `5` |
| `tests/test_cp5_1_cpu_polish.py` | `3` |
| `tests/test_w4d_core_remediation.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/structure/MotorTempoClock.py` | `engine.structure.MotorTempoClock` | `181` | `15` | `C186` | `76` | `0` | `0` | `1` / `7` |
| `engine/structure/TempogramViterbi.py` | `engine.structure.TempogramViterbi` | `547` | `15` | `C186` | `211` | `0` | `0` | `0` / `23` |

### `engine/structure/MotorTempoClock.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `bilateralSmoothTempo1d` | **public** | `L11` | `4` | `(arr, sigmaTime, sigmaLogBpm, radius) -> np.ndarray` | Row-stochastic edge-preserving bilateral smoother in log-BPM space (\\|\\|W\\|\\|_inf = 1, zero overshoot). |
| `_nonRedNotes` | internal | `L37` | `3` | `(grp) -> list[NoteEvent]` | - |
| `_collectWithinHandIois` | internal | `L41` | `8` | `(clusters, regimeStartSec, regimeEndSec) -> tuple[np.ndarray, np.ndarray] \| None` | - |
| `_extractCadenceIntervals` | internal | `L64` | `7` | `(winCt, minGap) -> np.ndarray` | - |
| `_foldCadenceInterval` | internal | `L84` | `6` | `(dV, refBeatSec) -> float` | - |
| `_sparseCadenceLocalBpm` | internal | `L94` | `4` | `(allCtReg, tC, refBeatSec, priorCenterBpm) -> float` | - |
| `_isUnimodalMotorClock` | internal | `L111` | `2` | `(fastPd, medFast, rawM, bestM) -> bool` | - |
| `_estimateMotorSubdivisionClock` | internal | `L118` | `15` | `(clusters, regimeStartSec, regimeEndSec, nSteps, hopTg, fps, priorCenterBpm) -> tuple[np.nda...` | Pillar A (Sprint 5): Self-calibrating within-hand motor subdivision clock (O(S log N)). |

### `engine/structure/TempogramViterbi.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_estimateSparseRegimeCurve` | internal | `L19` | `9` | `(clusters, regimeStartSec, regimeEndSec, clusterRateHz, i0, i1, nSeg, fps, bpmMin, bpmMax) -...` | - |
| `_isContinuousRateRamp` | internal | `L45` | `7` | `(rates) -> bool` | Distinguish true continuous accelerando from piecewise-constant Theme & Variations subdivision jumps. |
| `_hasSteadyBassIoi` | internal | `L54` | `10` | `(clean) -> bool` | - |
| `_detectSustainedAccelerando` | internal | `L70` | `9` | `(clusters, regimeStartSec, regimeEndSec) -> bool` | - |
| `_extractBassOnsetTimes` | internal | `L85` | `9` | `(clusters, regimeStartSec, regimeEndSec) -> np.ndarray` | - |
| `_refineHalvedAsymmetricBassPrior` | internal | `L104` | `15` | `(medBBpm, validB, segClusterTimes, bpmMax) -> float` | - |
| `_extractDeepBassOnsetTimes` | internal | `L135` | `6` | `(clusters, regimeStartSec, regimeEndSec) -> np.ndarray` | - |
| `_selectBeatRangeBassIois` | internal | `L147` | `7` | `(clusters, regimeStartSec, regimeEndSec, ioiLo, ioiHi) -> tuple[np.ndarray, float]` | - |
| `_normalizeBassPriorBpm` | internal | `L163` | `9` | `(medBassIoi, medDeepIoi, validB, segTimes, clusterRateHz, bpmMin, bpmMax) -> float` | - |
| `_estimateBassPriorAndAccelerando` | internal | `L182` | `7` | `(clusters, regimeStartSec, regimeEndSec, bpmMin, bpmMax) -> tuple[float, float, bool]` | - |
| `_sampleAcMultiple` | internal | `L199` | `1` | `(ac, lags, mult, limit) -> np.ndarray` | - |
| `_scoreAcRow` | internal | `L205` | `3` | `(ac, W, bpms, lags, priorCenterBpm, hasSustainedAccelerando) -> np.ndarray` | - |
| `_suppressDottedSubharmonicAlias` | internal | `L245` | `1` | `(val, ac, c1, valid, bpms, lags, W, priorCenterBpm) -> np.ndarray` | - |
| `_buildTempoGrid` | internal | `L274` | `3` | `(bpmMin, bpmMax, fps, nBins) -> tuple[np.ndarray, np.ndarray]` | Build strictly increasing BPM bins with deduplicated integer lags (preserves <=220 BPM resolution). |
| `_computeUnbiasedTempogram` | internal | `L295` | `6` | `(useEnv, nSeg, nSteps, hopTg, winTg, bpms, lags, priorCenterBpm, hasSustainedAccelerando, fp...` | - |
| `_refineSteadyPriorCenter` | internal | `L332` | `7` | `(rawMat, bpms, priorCenterBpm) -> float` | - |
| `_detectAudioTempogramAccelerando` | internal | `L349` | `8` | `(rawMat, bpms) -> tuple[bool, float]` | Detect genuine sustained audio-only accelerando (e.g., Mountain King) from tempogram slices. |
| `_buildTempogramScoreMatrix` | internal | `L373` | `9` | `(rawMat, bpms, logBpms, motorCenter, isSparseCadence, priorCenterBpm, priorSigmaOct, hasSust...` | - |
| `_buildTempoTransitionPenalties` | internal | `L414` | `4` | `(logBpms, nBins, hasSustainedAccelerando) -> tuple[np.ndarray, np.ndarray]` | - |
| `_viterbiTempoPath` | internal | `L425` | `11` | `(scoreMat, bpms, logBpms, isSparseCadence, hasSustainedAccelerando, hasMotorClock) -> np.nda...` | - |
| `_validateRegimeArgs` | internal | `L461` | `10` | `(regimeStartSec, regimeEndSec, fps, bpmMin, bpmMax) -> int` | - |
| `_selectRegimeEnv` | internal | `L476` | `7` | `(envMain, envBass, envHarm, regimeStartSec, regimeEndSec, rateHz, fpsInt) -> tuple[np.ndarra...` | Sanitize envelopes and extract the safe active slice for [regimeStartSec, regimeEndSec). |
| `_estimateRegimeTempoCurve` | internal | `L501` | `13` | `(envMain, envBass, regimeStartSec, regimeEndSec, clusterRateHz, clusters, fps, bpmMin, bpmMa...` | Estimate smooth time-varying BPM trajectory `bpmCurve[f]` across one macro-regime. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [14. Hybrid Onset Envelopes & Regimes](14-Hybrid-Onset-Envelopes-And-Macro-Regimes.md) | Next: [16. Bar-Phase DP Beat Tracker](16-Bar-Phase-DP-Beat-Tracker.md)
