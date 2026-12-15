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

`PhraseDynamics.py` and `DynamicMixerSolver.py` resolve **musical dynamic marks** (`pp .. ff`) from **spectral centroid brightness** `C_s` BEFORE solving **global regularized least-squares mixer gains** `g in R^I`:

$$
\mathbf{g}^* = \arg\min_{\mathbf{g} > 0} \left\{ \left\| \sum_{i=1}^{I} g_i \mathbf{e}_i - \mathbf{e}_{\text{obs}} \right\|_2^2 + \lambda_{\text{reg}} \|\mathbf{g} - \mathbf{1}\|_2^2 \right\}
$$

- **Mixer Bypass Rule**: Whenever native dynamic markings already align total energy within tolerance `tolBypass`, `mixerBypassed = True` keeps the MuseScore 4 mixer clean at `0 dB` default gain.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 4: Synthesis & Dual-Clock Bus**
- **Owned Tree Nodes**: `2` module(s) (`DynamicMixerSolver.py, PhraseDynamics.py`)
- **Graphify Community Membership**: `Community 12`, `Community 86`, `Community 90`, `Community 100`
- **Live AST Footprint**: `24` Graphify symbol nodes, `223` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (3)"]
    UP_engine_synthesis___init___py["__init__.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_synthesis_DynamicMixerSolver_py["DynamicMixerSolver.py"]
    OW_engine_synthesis_PhraseDynamics_py["PhraseDynamics.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (29)"]
    DN_engine_Config_py["Config.py (14)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (9)"]
    DN_engine_spectral_CQTNMF_py["CQTNMF.py (4)"]
    DN_engine_structure_BeatTracker_py["BeatTracker.py (4)"]
  end
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_synthesis_DynamicMixerSolver_py
  UP_engine_synthesis___init___py --> OW_engine_synthesis_DynamicMixerSolver_py
  OW_engine_synthesis_DynamicMixerSolver_py --> DN_engine_Schema_py
  OW_engine_synthesis_DynamicMixerSolver_py --> DN_engine_Config_py
  OW_engine_synthesis_DynamicMixerSolver_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_synthesis_DynamicMixerSolver_py --> DN_engine_spectral_CQTNMF_py
  OW_engine_synthesis_DynamicMixerSolver_py --> OW_engine_synthesis_PhraseDynamics_py
  OW_engine_synthesis_PhraseDynamics_py --> DN_engine_Schema_py
  OW_engine_synthesis_PhraseDynamics_py --> DN_engine_structure_BeatTracker_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/coupled/CoupledGraphRunner.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/synthesis/__init__.py` | `3` | [35-Articulation-FSM-Lookahead](35-Articulation-FSM-Lookahead.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `29` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `14` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/calibration/DeTailStore.py` | `9` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/spectral/CQTNMF.py` | `4` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/structure/BeatTracker.py` | `4` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_dynamic_mixer_solver.py` | `5` |
| `tests/test_gate4_piano_e2e.py` | `3` |
| `tests/test_gate5_neural_orchestra.py` | `3` |
| `tests/test_sprint1_routing_and_raw_anchors.py` | `3` |
| `tests/test_unit1e_hybrid_ropetree_dna_loop.py` | `3` |
| `tests/test_unit1f_form_and_concert_engraving.py` | `3` |
| `tests/test_s12_coupled_graph_runner.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/synthesis/DynamicMixerSolver.py` | `engine.synthesis.DynamicMixerSolver` | `404` | `15` | `C100` | `165` | `2` | `0` | `2` / `11` |
| `engine/synthesis/PhraseDynamics.py` | `engine.synthesis.PhraseDynamics` | `180` | `15` | `C12` | `58` | `2` | `0` | `1` / `6` |

### `engine/synthesis/DynamicMixerSolver.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `DYNAMIC_GAIN_MAP` | `L14` | `{'pp': 0.35, 'p': 0.52, 'mp': 0.74, 'mf': 1.0, 'f': 1.35, 'ff': 1.75}` |
| `_CENTROID_DYNAMIC_THRESHOLDS` | `L24` | `[(0.76, 'pp'), (0.86, 'p'), (0.95, 'mp'), (1.08, 'mf'), (1.22, 'f'), (float('inf'), 'ff')]` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_classifyDynamicFromTimbreScore` | internal | `L34` | `3` | `(score) -> str` | - |
| `_harmonicCombCentroid` | internal | `L41` | `9` | `(spec, midiPitch, cqtCfg, cqtFreqs, avoidF0Bins, maxHarmonics) -> float \| None` | Compute spectral centroid strictly along the note's harmonic comb (k * f0, k=1..6), avoiding bins colliding with simultaneously sounding... |
| `_concurrentFundamentalBins` | internal | `L80` | `6` | `(notes, idxN, ccfg, fmin) -> set[int]` | Fundamental CQT bins of other concurrently sounding notes (to avoid harmonic bleed). |
| `_noteCentroidRatio` | internal | `L93` | `5` | `(n, colIdx, wSustain, segSpec, ccfg, cqtFreqs, avoidBins) -> float` | Observed / calibrated-mf harmonic-comb centroid ratio, clipped to [0.55, 1.65]. |
| `estimateTimbreDynamics` | **public** | `L112` | `9` | `(notes, audio, preset, store, cqtCfg, dynamicRef, vObsPrecomputed) -> tuple[list[NoteEvent],...` | Top-down timbre dynamic assignment (pp..ff): |
| `_bypassResult` | internal | `L167` | `1` | `(graph, dynNotes, unityGains, instDynamics, reason, errBefore, errAfter) -> tuple[CandidateN...` | Unity-gain (bypassed) mixer solution plus the dynamics-annotated graph. |
| `_resolveDynamics` | internal | `L189` | `6` | `(graph, audio, preset, store, ccfg, dynamicRef, vObsPrecomputed) -> tuple[list[NoteEvent], d...` | Gate 4 phrase dynamics for real pieces, per-note spectral centroid for short probes. |
| `_noteCqtScale` | internal | `L218` | `5` | `(rec, midiPitch) -> float` | Calibrated native CQT L2 norm (fallback: RMS scaled by sqrt(f0/440)). |
| `_buildPredictedMatrix` | internal | `L227` | `5` | `(dynNotes, activeInsts, wSustain, keyToCol, recMap, F, tSub, T, stride, frameSec) -> np.ndarray` | Per-instrument predicted CQT magnitude matrix A (F*T_sub x n_act) at unity mixer gain. |
| `_solveRelativeGains` | internal | `L262` | `1` | `(aScaled, b, bNorm, scfg) -> tuple[np.ndarray, float, float, float]` | Bounded ridge LSQ around g=1; returns (g_rel, err_before, err_after, max_dev). |
| `_isMixerSleeping` | internal | `L292` | `7` | `(enableLsqMixer, dynNotes, audio, store, preset) -> bool` | - |
| `_fitLsqMixerGains` | internal | `L303` | `7` | `(dynNotes, activeInsts, instIds, audio, preset, store, ccfg, scfg, dynamicRef, vObsPrecomput...` | Return `(g_rel, err_before, err_after, max_dev)` or a bypass reason string. |
| `solveDynamicsAndMixer` | **public** | `L340` | `15` | `(graph, audio, preset, store, cqtCfg, synthCfg, dynamicRef, enableLsqMixer, vObsPrecomputed)...` | Two-stage Dynamics + Mixer Balance Solver: |

### `engine/synthesis/PhraseDynamics.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_DYN_LEVELS` | `L9` | `('pp', 'p', 'mp', 'mf', 'f', 'ff')` |
| `_RMS_HOP` | `L10` | `512` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_makeBarIndexFn` | internal | `L13` | `3` | `(beatTimesSec, tempoBpm, timeSigNum, timeSigDen) -> Any` | Return `t_sec -> bar index` using dynamic beat times when available. |
| `_globalRmsDb` | internal | `L32` | `4` | `(audio) -> tuple[bool, np.ndarray, float]` | Global recording RMS dB envelope (2048 window, 512 hop) plus its p95 active reference. |
| `_barRawRank` | internal | `L46` | `7` | `(bNotes, rmsDb, refPeakDb, hasAudio, hasVelRange, sampleRate) -> float` | Raw loudness rank [0..5] of one bar from audio RMS blended with MIDI velocity. |
| `_smoothOpeningBars` | internal | `L76` | `4` | `(activeBars, rawRanks) -> None` | Smooth initial opening bar with Bar 2 if adjacent and similar loudness (prevents Bar 1->2 flicker). |
| `_nextBarSupports` | internal | `L85` | `2` | `(activeBars, rawRanks, pos, curRank, target) -> bool` | True when the next active bar also moves in the same direction as the proposed change. |
| `_hysteresisRanks` | internal | `L93` | `9` | `(activeBars, rawRanks) -> dict[int, int]` | Phrase-level hysteresis smoothing (no per-note or every-bar dynamic ping-pong!). |
| `estimatePhraseDynamics` | **public** | `L118` | `15` | `(notes, audio, preset, sampleRate, tempoBpm, timeSigNum, timeSigDen, beatTimesSec) -> tuple[...` | Gate 4 Global Phrase-Level Dynamic Estimator (pp..ff): |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [35. Articulation FSM (Look-Ahead)](35-Articulation-FSM-Lookahead.md) | Next: [37. Sphere Emotional Manifold](37-Sphere-Emotional-Manifold.md)
