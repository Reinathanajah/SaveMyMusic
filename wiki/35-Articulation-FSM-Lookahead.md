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

- **Accent Promotion**: Notes whose **velocity excess** above the local phrase median exceeds `deltaVelAccent` receive explicit `<accent/>` markings.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 4: Synthesis & Dual-Clock Bus**
- **Owned Tree Nodes**: `2` module(s) (`ArticulationFSM.py, __init__.py`)
- **Graphify Community Membership**: `Community 34`, `Community 74`, `Community 90`
- **Live AST Footprint**: `12` Graphify symbol nodes, `104` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_Pipeline_py["Pipeline.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_synthesis_ArticulationFSM_py["ArticulationFSM.py"]
    OW_engine_synthesis___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (10)"]
    DN_engine_Config_py["Config.py (7)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (3)"]
    DN_engine_synthesis_DynamicMixerSolver_py["DynamicMixerSolver.py (3)"]
    DN_engine_synthesis_ResidualEvaluator_py["ResidualEvaluator.py (3)"]
  end
  UP_engine_Pipeline_py --> OW_engine_synthesis_ArticulationFSM_py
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
| `engine/Pipeline.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `10` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `7` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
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
| `tests/test_sprint1_routing_and_raw_anchors.py` | `3` |
| `tests/test_sprint7_hand_articulation_populis_key.py` | `3` |
| `tests/test_unit1e_hybrid_ropetree_dna_loop.py` | `3` |
| `tests/test_unit1f_form_and_concert_engraving.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/synthesis/ArticulationFSM.py` | `engine.synthesis.ArticulationFSM` | `214` | `13` | `C90` | `95` | `0` | `0` | `2` / `8` |
| `engine/synthesis/__init__.py` | `engine.synthesis` | `20` | `0` | `C74` | `9` | `0` | `0` | `0` / `0` |

### `engine/synthesis/ArticulationFSM.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_rawDuration` | internal | `L8` | `2` | `(n) -> float` | - |
| `_rawVelocity` | internal | `L12` | `2` | `(n) -> int` | - |
| `_clusterStream` | internal | `L16` | `3` | `(seq) -> list[list[NoteEvent]]` | Collapse simultaneous chord attacks (<= 42 ms) so IOI is measured between chords, not unison notes. |
| `_isGraceAppoggiatura` | internal | `L30` | `7` | `(lead, nxtGrp, cDur, ioi, nxtDur, cfg) -> bool` | Ultra-short (<= 65 ms) grace stepping 1-2 semitones into a clearly longer target note. |
| `_classifyMeasuredIoi` | internal | `L48` | `11` | `(cDur, cVel, prevVel, ioi, effAccentVel, cfg) -> str` | - |
| `_classifyUnmeasuredIoi` | internal | `L68` | `5` | `(cDur, cVel, prevVel, effAccentVel, secPerBeat) -> str` | - |
| `_classifyClusterArticulation` | internal | `L82` | `9` | `(lead, nxtGrp, cDur, cVel, prevVel, ioi, nxtDur, effAccentVel, secPerBeat, maxPhraseIoi, cfg...` | - |
| `_articulateStream` | internal | `L107` | `13` | `(seq, effAccentVel, secPerBeat, maxPhraseIoi, cfg) -> list[NoteEvent]` | - |
| `applyArticulationFsm` | **public** | `L141` | `7` | `(notes, tempoBpm, synthCfg, store, presetName) -> list[NoteEvent]` | Two-step Articulation & Voice Assignment FSM: |
| `extractLegatoSlurGroups` | **public** | `L186` | `9` | `(notes) -> dict[tuple[str, int], list[tuple[int, int]]]` | Identify contiguous runs of 'legato' notes within each (instrumentId, voice) stream (including the resolving target note immediately foll... |

### `engine/synthesis/__init__.py`

**Package Re-Exports**:

- From `engine.synthesis.ArticulationFSM`: `applyArticulationFsm`, `extractLegatoSlurGroups`
- From `engine.synthesis.DynamicMixerSolver`: `DYNAMIC_GAIN_MAP`, `estimateTimbreDynamics`, `solveDynamicsAndMixer`
- From `engine.synthesis.ResidualEvaluator`: `computeGainInvariantCqtResidual`, `evaluateDirtySlicesMusescore`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [34. Populis Consensus & RMS Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) | Next: [36. Phrase Dynamics & SciPy LSQ Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md)
