# 36. Phrase Timbre Dynamics & Regularized LSQ Mixer

> Top-down centroid/RMS phrase dynamics (`PhraseDynamics.py`) and SciPy bounded ridge LSQ mixer solver (`DynamicMixerSolver.py`).

## Timbre-First Dynamic Classification (`PhraseDynamics.py`)

Loudness in acoustic music changes both **amplitude (RMS)** and **spectral brightness (centroid)**. `engine/synthesis/PhraseDynamics.py` assigns phrase-level dynamics (`pp`, `p`, `mp`, `mf`, `f`, `ff`) by fusing:
- Global phrase RMS loudness (`72%`) and note velocity / spectral centroid contrast (`28%`),
- Multi-bar hysteresis (`2-3` bars) to prevent erratic note-by-note dynamic flickering,
- Explicit *subito* contrast guards so sudden *sfz* / *subito p* shifts are preserved instantaneously.

## Bounded Ridge LSQ Mixer Solver (`DynamicMixerSolver.py`)

When multi-instrument ensemble loudness balance cannot be explained by symbolic dynamics alone (e.g., close-mic'd Violin over distant Cello), `solveDynamicsAndMixer` constructs per-instrument predicted spectral matrices $X_i$ and solves a **bounded Tikhonov-regularized least-squares** problem via `scipy.optimize.lsq_linear`:

$$
\min_{g \in [0.25, 2.50]^M} \; \left\| \sum_{i=1}^M g_i X_i - Y_{\text{obs}} \right\|_2^2 + \lambda_{\text{ridge}} \|g - \mathbf{1}\|_2^2
$$

### Smart Mixer Bypass

If symbolic dynamics alone (`g = 1.0`) already match target ensemble loudness within `mixerBypassTolerance = 12%`, `DynamicMixerSolver` sets `mixerBypassed = True` and leaves all MusicXML `<volume>` sliders clean at unity (`1.0`).

## Mathematical Formulations & Centroid Timbre Dynamics + Regularized LSQ Mixer

`PhraseDynamics.py` and `DynamicMixerSolver.py` resolve **musical dynamic marks** (`pp .. ff`) from **harmonic-comb spectral centroid brightness** `C_s` BEFORE solving **global regularized least-squares mixer gains** `g in R_+^I`:

$$
\mathbf{g}^* = \arg\min_{\mathbf{g} > 0} \left\{ \left\| \sum_{i=1}^{I} g_i \mathbf{e}_i - \mathbf{e}_{\text{obs}} \right\|_2^2 + \lambda_{\text{reg}} \|\mathbf{g} - \mathbf{1}\|_2^2 \right\}
$$

- **Mixer Bypass Rule**: Whenever native dynamic markings already align total energy within tolerance `tolBypass` (or on solo piano per `RoutingPolicy`), `mixerBypassed = True` keeps the MuseScore 4 mixer neutral at `0 dB`.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 4: Synthesis & Dual-Clock Bus**
- **Owned Tree Nodes**: `2` module(s) (`DynamicMixerSolver.py, PhraseDynamics.py`)
- **Graphify Community Membership**: `Community 3`, `Community 17`, `Community 32`, `Community 107`, `Community 153`, `Community 168`, `Community 179`
- **Live AST Footprint**: `44` Graphify symbol nodes, `425` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_synthesis_DynamicMixerSolver_py["DynamicMixerSolver.py"]
    OW_engine_synthesis_PhraseDynamics_py["PhraseDynamics.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (36)"]
    DN_engine_Config_py["Config.py (16)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (9)"]
    DN_engine_structure_BarGridSSOT_py["BarGridSSOT.py (6)"]
    DN_engine_spectral_CQTNMF_py["CQTNMF.py (4)"]
    DN_engine_structure_BeatTracker_py["BeatTracker.py (4)"]
  end
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_synthesis_DynamicMixerSolver_py
  OW_engine_synthesis_DynamicMixerSolver_py --> DN_engine_Schema_py
  OW_engine_synthesis_DynamicMixerSolver_py --> DN_engine_Config_py
  OW_engine_synthesis_DynamicMixerSolver_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_synthesis_DynamicMixerSolver_py --> DN_engine_spectral_CQTNMF_py
  OW_engine_synthesis_DynamicMixerSolver_py --> OW_engine_synthesis_PhraseDynamics_py
  OW_engine_synthesis_PhraseDynamics_py --> DN_engine_Schema_py
  OW_engine_synthesis_PhraseDynamics_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_synthesis_PhraseDynamics_py --> DN_engine_structure_BeatTracker_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/coupled/CoupledGraphRunner.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `36` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `16` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/calibration/DeTailStore.py` | `9` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/structure/BarGridSSOT.py` | `6` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/spectral/CQTNMF.py` | `4` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/structure/BeatTracker.py` | `4` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_dynamic_mixer_unit.py` | `21` |
| `tests/test_phrase_dynamics_unit.py` | `17` |
| `tests/test_dynamic_mixer_solver.py` | `10` |
| `tests/test_detail_store_contracts.py` | `4` |
| `tests/test_bar_grid_ssot.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/synthesis/DynamicMixerSolver.py` | `engine.synthesis.DynamicMixerSolver` | `549` | `15` | `C107` | `273` | `3` | `0` | `2` / `21` |
| `engine/synthesis/PhraseDynamics.py` | `engine.synthesis.PhraseDynamics` | `339` | `14` | `C3` | `152` | `5` | `0` | `1` / `17` |

### `engine/synthesis/DynamicMixerSolver.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `DYNAMIC_GAIN_MAP` | `L17` | `{'ppp': 0.24, 'pp': 0.35, 'p': 0.52, 'mp': 0.74, 'mf': 1.0, 'f': 1.35, 'ff': 1.75, 'fff': 2.25}` |
| `_DEFAULT_CQT_PER_RMS_440` | `L29` | `62.54` |
| `_CENTROID_DYNAMIC_THRESHOLDS` | `L32` | `[(0.76, 'pp'), (0.86, 'p'), (0.95, 'mp'), (1.08, 'mf'), (1.22, 'f'), (float('inf'), 'ff')]` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_toMonoAudio` | internal | `L42` | `5` | `(audio) -> np.ndarray` | Fold 1D or stereo `(2, N)` / `(N, 2)` audio into 1D `float64`. |
| `_audioSampleCount` | internal | `L52` | `3` | `(audio) -> int` | Return temporal sample length for 1D or 2D stereo `(2, N)` / `(N, 2)` arrays. |
| `_classifyDynamicFromTimbreScore` | internal | `L60` | `4` | `(score) -> str` | - |
| `_harmonicCombCentroid` | internal | `L69` | `11` | `(spec, midiPitch, cqtCfg, cqtFreqs, avoidF0Bins, maxHarmonics) -> float \| None` | Harmonic-comb centroid (`k*f0`, `k=1..6`); requires >=2 unoccluded harmonics. |
| `_buildConcurrentFundamentalBinsMap` | internal | `L93` | `10` | `(notes, ccfg, fmin) -> list[set[int]]` | `O(N log N)` sweep-line map of concurrent other-pitch fundamental CQT bins per note. |
| `_concurrentFundamentalBins` | internal | `L119` | `1` | `(notes, idxN, ccfg, fmin) -> set[int]` | Fundamental CQT bins of other concurrently sounding notes (compatibility wrapper). |
| `_noteCentroidRatio` | internal | `L124` | `5` | `(n, colIdx, wSustain, segSpec, ccfg, cqtFreqs, avoidBins) -> float` | Observed / calibrated-ref harmonic-comb centroid ratio, clipped to `[0.55, 1.65]`. |
| `estimateTimbreDynamics` | **public** | `L138` | `15` | `(notes, audio, preset, store, cqtCfg, dynamicRef, vObsPrecomputed) -> tuple[list[NoteEvent],...` | Top-down timbre dynamic assignment (`pp..ff`) comparing harmonic-comb centroid + MIDI velocity. |
| `_bypassResult` | internal | `L182` | `3` | `(graph, dynNotes, unityGains, instDynamics, reason, errBefore, errAfter) -> tuple[CandidateN...` | Bypassed mixer solution preserving any calibrated upstream `graph.instrumentGains`. |
| `_resolveDynamics` | internal | `L197` | `6` | `(graph, audio, preset, store, ccfg, dynamicRef, vObsPrecomputed) -> tuple[list[NoteEvent], d...` | Gate 4 phrase dynamics for real pieces, per-note spectral centroid for short probes. |
| `_estimateCqtPerRms440` | internal | `L226` | `6` | `(recMap) -> float` | Calibrate CQT-L2 / RMS conversion at 440 Hz from records that have both metrics. |
| `_noteCqtScale` | internal | `L237` | `5` | `(rec, midiPitch, cqtPerRms440) -> float` | Calibrated native CQT L2 norm (fallback: `cqtPerRms440 * RMS / sqrt(f0 / 440)`). |
| `_blockAverageSpectrum` | internal | `L246` | `5` | `(vObs, stride) -> np.ndarray` | Anti-aliased non-overlapping block average of `[F, T]` CQT magnitude over `stride` frames. |
| `_accumulateBlockNote` | internal | `L260` | `6` | `(pInst, wScaled, f0, f1, T, tSub, stride) -> None` | Accumulate note span `[f0, f1)` into block-averaged `[F, tSub]` matrix with exact overlap fraction. |
| `_buildPredictedMatrix` | internal | `L285` | `9` | `(dynNotes, activeInsts, wSustain, keyToCol, recMap, F, tSub, T, stride, frameSec, dynamicRef...` | Per-instrument block-averaged predicted CQT matrix `A` `(F*tSub, nAct)` at unity mixer gain. |
| `_normalizeRelativeGainsSafe` | internal | `L323` | `3` | `(gSolved, colEnergies, gainMin, gainMax) -> np.ndarray` | Energy-weighted geometric-mean normalization over active positive columns that preserves pairwise ratios exactly inside `[gainMin, gainMa... |
| `_solveRelativeGains` | internal | `L355` | `5` | `(aScaled, b, bNorm, scfg) -> tuple[np.ndarray, float, float, float]` | Bounded per-instrument ridge LSQ around g=1; returns `(gRel, errBefore, errAfter, maxDev)`. |
| `_physicalPlayerKey` | internal | `L383` | `4` | `(instId) -> str` | - |
| `_groupColumnsByPhysicalPlayer` | internal | `L390` | `6` | `(A, activeInsts) -> tuple[np.ndarray, list[int]]` | - |
| `_isMixerSleeping` | internal | `L403` | `10` | `(enableLsqMixer, dynNotes, audio, store, preset, vObsPrecomputed) -> bool` | - |
| `_fitLsqMixerGains` | internal | `L422` | `15` | `(dynNotes, activeInsts, instIds, audio, preset, store, ccfg, scfg, dynamicRef, vObsPrecomput...` | Return `(gRel, errBefore, errAfter, maxDev)` or a bypass reason string. |
| `_finalizeMixerFit` | internal | `L470` | `6` | `(graph, dynNotes, unityGains, instDynamics, activeInsts, fitted, scfg, foreignInsts) -> tupl...` | Apply bypass gate or commit regularized relative mixer gains. |
| `solveDynamicsAndMixer` | **public** | `L503` | `14` | `(graph, audio, preset, store, cqtCfg, synthCfg, dynamicRef, enableLsqMixer, vObsPrecomputed)...` | Two-stage Dynamics + Mixer Balance Solver: |

### `engine/synthesis/PhraseDynamics.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_DYN_LEVELS` | `L13` | `DYNAMICS_ORDER_8` |
| `_MAX_RANK` | `L14` | `len(_DYN_LEVELS) - 1` |
| `_DEFAULT_RANK` | `L15` | `_DYN_LEVELS.index('mf')` |
| `_ACTIVE_RMS_FLOOR` | `L16` | `0.0005` |
| `_ABSOLUTE_REF_FLOOR_DB` | `L17` | `-14.0` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_roundHalfUp` | internal | `L20` | `1` | `(val) -> int` | Deterministic round-half-up quantization (avoids Python banker's rounding bias). |
| `_clampRank` | internal | `L25` | `1` | `(val) -> int` | - |
| `_rmsWindowAndHop` | internal | `L29` | `3` | `(sampleRate) -> tuple[int, int]` | Scale RMS window (~46.4 ms) and hop (~11.6 ms) linearly with `sampleRate`. |
| `_toMonoFiniteAudio` | internal | `L38` | `6` | `(audio) -> np.ndarray` | Fold 1D or stereo `(2, N)` / `(N, 2)` audio to finite 1D `float64`; fail-loud on NaN/Inf. |
| `_validateBeatTimes` | internal | `L50` | `7` | `(beatTimesSec) -> list[float]` | - |
| `_makeBarIndexFn` | internal | `L64` | `6` | `(beatTimesSec, tempoBpm, timeSigNum, timeSigDen) -> Callable[[float], int]` | Return `tSec -> 0-based bar index` using `BarGridSSOT` compound/odd meter stepping. |
| `_barTimeSpan` | internal | `L87` | `2` | `(bIdx, bts, tempoBpm, timeSigNum, timeSigDen) -> tuple[float, float]` | Compute canonical `[barStartSec, barEndSec]` for 0-based bar index `bIdx`. |
| `_globalRmsDb` | internal | `L105` | `5` | `(audio, sampleRate) -> tuple[bool, np.ndarray, float]` | Sample-rate-scaled mono RMS dB envelope (reflect-padded) plus active p95 reference. |
| `_collectActiveBarRmsFrames` | internal | `L126` | `7` | `(bNotes, rmsDb, sampleRate, hopLen, barStartSec, barEndSec) -> np.ndarray` | Collect RMS dB frames strictly inside `[barStartSec, barEndSec]` overlapping active notes. |
| `_barRawRank` | internal | `L150` | `14` | `(bNotes, rmsDb, refPeakDb, hasAudio, hasVelRange, sampleRate, barStartSec, barEndSec, isMult...` | Raw 8-level loudness rank `[0..7]` (`ppp..fff`) clipped to bar bounds & active note frames. |
| `_smoothOpeningBars` | internal | `L186` | `9` | `(activeBars, rawRanks) -> None` | Smooth true opening Bars 0 & 1 only when nearly flat (never crush opening crescendos or mid-piece entries). |
| `_nextBarSupports` | internal | `L202` | `3` | `(activeBars, rawRanks, pos, curRank, target) -> bool` | True only when the IMMEDIATELY contiguous next bar (`bIdx + 1`) moves in the same direction. |
| `_hysteresisRanks` | internal | `L210` | `13` | `(activeBars, rawRanks) -> dict[int, int]` | Phrase-level 8-level hysteresis smoothing: |
| `_groupVelRange` | internal | `L244` | `6` | `(barsDict) -> bool` | True when this instrument/group carries genuine per-note velocity variance. |
| `_solveGroupBarDynamics` | internal | `L257` | `2` | `(barsDict, rmsDb, refPeakDb, hasAudio, sampleRate, bts, tempoBpm, timeSigNum, timeSigDen, is...` | Compute hysteresis-smoothed 8-level bar ranks for one logical instrument group. |
| `_instrumentGroupKey` | internal | `L283` | `3` | `(instId, hasGrandPiano) -> str` | - |
| `_summarizeInstrumentDynamics` | internal | `L287` | `3` | `(instIds, instBarRanks) -> dict[str, str]` | - |
| `estimatePhraseDynamics` | **public** | `L295` | `13` | `(notes, audio, preset, sampleRate, tempoBpm, timeSigNum, timeSigDen, beatTimesSec) -> tuple[...` | Gate 4 Global Phrase-Level Dynamic Estimator (`ppp..fff`, SSOT `DYNAMICS_ORDER_8`): |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [35. Articulation FSM (Look-Ahead)](35-Articulation-FSM-Lookahead.md) | Next: [37. Sphere Emotional Manifold](37-Sphere-Emotional-Manifold.md)
