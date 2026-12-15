# 35. Look-Ahead Articulation FSM

> 1-step look-ahead duty-cycle (`D_i / IOI`) finite state machine for staccato, legato, tenuto, accent, and appoggiatura in `ArticulationFSM.py`.

## Duty-Cycle Finite State Machine

Note articulation cannot be judged from absolute duration alone: a `120 ms` note is *legato* in a fast 16th-note run (`IOI = 125 ms`) but *staccato* in a slow Adagio (`IOI = 600 ms`). `engine/synthesis/ArticulationFSM.py` runs a 1-step look-ahead FSM over each instrument's voice-sorted note sequence using the dimensionless ratio $r_i = D_i / \text{IOI}_i$:

```mermaid
stateDiagram-v2
  [*] --> EvaluateNote
  EvaluateNote --> Appoggiatura: rawDurationSec <= 0.080s and next interval <= 2st
  EvaluateNote --> Staccato: D_i / IOI <= 0.50 (fast-run guarded)
  EvaluateNote --> Legato: 0.88 <= D_i / IOI <= 1.18
  EvaluateNote --> Tenuto: 0.72 <= D_i / IOI < 0.88
  EvaluateNote --> Accent: velocity >= accentVelocityMin (105)
  EvaluateNote --> Neutral: otherwise
```

### Fast-Run & Sustain-Pedal Guards

- **Raw Anchor Usage**: Evaluates `rawDurationSec` and `rawVelocity` rather than post-quantized slot durations so rhythmic snapping never erases true staccato detachments.
- **Fast-Run Staccato Guard**: Prevents rapid virtuoso 16th/sextuplet runs from receiving wall-to-wall staccato dots when short physical key-release gaps are merely mechanical finger transitions.
- **Voice Assignment Integration**: Automatically invokes `assignDuplicateTailVoices` when needed so slurs track coherent single-voice lines cleanly.

## Mathematical Formulations & 1-Step Look-Ahead Articulation FSM

`ArticulationFSM.py` classifies each note `n_i` (`duration = D_i`) relative to its **inter-onset interval** `IOI_i = onset_{i+1} - onset_i` using a **deterministic 1-step look-ahead finite-state machine**:

$$
\rho_i = \frac{D_i}{\text{IOI}_i + \epsilon}, \qquad \text{art}(n_i) = \begin{cases} \texttt{appoggiatura} & D_i \le 0.080\,\text{s} \land \text{IOI}_i \le 0.095\,\text{s} \\ \texttt{staccato} & \rho_i \le 0.50 \\ \texttt{legato\_slur} & \rho_i \ge 0.92 \\ \texttt{normal} & \text{otherwise} \end{cases}
$$

- **Accent Promotion & `R8` RT60 / Sustain-Pedal Awareness (`S08 / WP-N3`)**: Notes whose **velocity excess** above the local phrase median exceeds `deltaVelAccent` receive explicit `<accent/>` markings. When `hallRt60Sec >= 0.8 s`, unpedaled cluster durations subtract causal hall smear `hallPad = min(0.085, 0.045 * (hallRt60Sec - 0.6))` strictly for ratio classification (never mutating `NoteEvent.offsetSec`), while active `CC64` sustain spans suppress spurious slow-note `staccato` marks on pedaled legatissimo unless sharp martellato (`cDur <= 0.10 s`).

## Graphify Tree Observability

- **Architectural Layer**: **Layer 4: Synthesis & Dual-Clock Bus**
- **Owned Tree Nodes**: `2` module(s) (`ArticulationFSM.py, __init__.py`)
- **Graphify Community Membership**: `Community 4`, `Community 75`, `Community 86`
- **Live AST Footprint**: `17` Graphify symbol nodes, `141` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (3)"]
    UP_engine_coupled_UrtextTrackBuilder_py["UrtextTrackBuilder.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_synthesis_ArticulationFSM_py["ArticulationFSM.py"]
    OW_engine_synthesis___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (14)"]
    DN_engine_Config_py["Config.py (8)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (3)"]
    DN_engine_synthesis_DynamicMixerSolver_py["DynamicMixerSolver.py (3)"]
    DN_engine_synthesis_ResidualEvaluator_py["ResidualEvaluator.py (3)"]
  end
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_synthesis_ArticulationFSM_py
  UP_engine_coupled_UrtextTrackBuilder_py --> OW_engine_synthesis_ArticulationFSM_py
  OW_engine_synthesis___init___py --> OW_engine_synthesis_ArticulationFSM_py
  OW_engine_synthesis_ArticulationFSM_py --> DN_engine_Schema_py
  OW_engine_synthesis_ArticulationFSM_py --> DN_engine_Config_py
  OW_engine_synthesis_ArticulationFSM_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_synthesis___init___py --> DN_engine_synthesis_DynamicMixerSolver_py
  OW_engine_synthesis___init___py --> DN_engine_synthesis_ResidualEvaluator_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/coupled/CoupledGraphRunner.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `14` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `8` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/calibration/DeTailStore.py` | `3` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/synthesis/DynamicMixerSolver.py` | `3` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/synthesis/ResidualEvaluator.py` | `3` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_articulation_fsm.py` | `6` |
| `tests/test_all_features_and_byok_isolated.py` | `3` |
| `tests/test_gate4_piano_e2e.py` | `3` |
| `tests/test_gate5_neural_orchestra.py` | `3` |
| `tests/test_s08_t5_stitching_r8.py` | `3` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `3` |
| `tests/test_sprint1_routing_and_raw_anchors.py` | `3` |
| `tests/test_sprint7_hand_articulation_populis_key.py` | `3` |
| `tests/test_unit1e_hybrid_ropetree_dna_loop.py` | `3` |
| `tests/test_unit1f_form_and_concert_engraving.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/synthesis/ArticulationFSM.py` | `engine.synthesis.ArticulationFSM` | `290` | `12` | `C75` | `132` | `0` | `0` | `2` / `13` |
| `engine/synthesis/__init__.py` | `engine.synthesis` | `20` | `0` | `C4` | `9` | `0` | `0` | `0` / `0` |

### `engine/synthesis/ArticulationFSM.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_isReleaseUnderSustain` | internal | `L8` | `4` | `(cOnset, cDur, sustainSpans) -> bool` | Return True when active `CC64` sustain pedal bridges the cluster's release. |
| `_rawDuration` | internal | `L19` | `2` | `(n) -> float` | - |
| `_rawVelocity` | internal | `L23` | `2` | `(n) -> int` | - |
| `_clusterStream` | internal | `L27` | `3` | `(seq) -> list[list[NoteEvent]]` | Collapse simultaneous chord attacks (<= 42 ms) so IOI is measured between chords, not unison notes. |
| `_isGraceAppoggiatura` | internal | `L41` | `7` | `(lead, nxtGrp, cDur, ioi, nxtDur, cfg) -> bool` | Ultra-short (<= 65 ms) grace stepping 1-2 semitones into a clearly longer target note. |
| `_isPedalSuppressedStaccato` | internal | `L59` | `4` | `(cDur, cVel, ioi, effAccentVel, underSustain) -> bool` | Suppress spurious staccato on slow pedaled legatissimo unless sharp martellato. |
| `_classifyMeasuredIoi` | internal | `L66` | `12` | `(cDur, cVel, prevVel, ioi, effAccentVel, cfg, underSustain) -> str` | - |
| `_classifyUnmeasuredIoi` | internal | `L87` | `5` | `(cDur, cVel, prevVel, effAccentVel, secPerBeat) -> str` | - |
| `_classifyClusterArticulation` | internal | `L101` | `9` | `(lead, nxtGrp, cDur, cVel, prevVel, ioi, nxtDur, effAccentVel, secPerBeat, maxPhraseIoi, cfg...` | - |
| `_effectiveClusterDuration` | internal | `L127` | `5` | `(cOnset, cDurRaw, hallPad, spans) -> tuple[float, bool]` | Compensate unpedaled raw duration for hall reverb tail smear without mutating note offsets. |
| `_articulateCluster` | internal | `L140` | `11` | `(grp, nxtGrp, prevVel, hallPad, spans, effAccentVel, secPerBeat, maxPhraseIoi, cfg) -> tuple...` | - |
| `_articulateStream` | internal | `L168` | `5` | `(seq, effAccentVel, secPerBeat, maxPhraseIoi, cfg, hallRt60Sec, sustainSpans) -> list[NoteEv...` | - |
| `applyArticulationFsm` | **public** | `L193` | `10` | `(notes, tempoBpm, synthCfg, store, presetName, hallRt60Sec, pedals) -> list[NoteEvent]` | Two-step Articulation & Voice Assignment FSM: |
| `_extractStreamSlurGroups` | internal | `L249` | `10` | `(seq, maxGapSec) -> list[tuple[int, int]]` | - |
| `extractLegatoSlurGroups` | **public** | `L271` | `4` | `(notes, maxGapSec) -> dict[tuple[str, int], list[tuple[int, int]]]` | Identify contiguous runs of 'legato' notes within each (instrumentId, voice) stream (including the resolving target note when within `max... |

### `engine/synthesis/__init__.py`

**Package Re-Exports**:

- From `engine.synthesis.ArticulationFSM`: `applyArticulationFsm`, `extractLegatoSlurGroups`
- From `engine.synthesis.DynamicMixerSolver`: `DYNAMIC_GAIN_MAP`, `estimateTimbreDynamics`, `solveDynamicsAndMixer`
- From `engine.synthesis.ResidualEvaluator`: `computeGainInvariantCqtResidual`, `evaluateDirtySlicesMusescore`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [34. Populis Consensus & RMS Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) | Next: [36. Phrase Dynamics & SciPy LSQ Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md)
