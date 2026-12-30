# 35. Beat-Relative Look-Ahead Articulation FSM

> Local-SPB duty-cycle (`D_i / IOI`), local velocity z-score accents, fast-run micro-slur suppression, and `R8` RT60/sustain awareness in `ArticulationFSM.py`.

## Duty-Cycle Finite State Machine

`engine/synthesis/ArticulationFSM.py` evaluates immutable `rawDurationSec` and `rawVelocity` against `localSpb` (from `beatTimesSec`) and inter-onset interval `IOI_i` *(legacy corrupt `appoggiatura` branch was purged in `CP4D-1 / P4D-02`; single writer for graces is `OrnamentPromoter -> leadingGraces -> OrnamentXMLBuilder`)*:

```mermaid
stateDiagram-v2
  [*] --> EvaluateCluster
  EvaluateCluster --> Staccato: D_eff / IOI <= 0.50 (pedaled & fast-run guarded)
  EvaluateCluster --> Tenuto: 0.72 <= D_eff / IOI < 0.88
  EvaluateCluster --> Legato: D_eff / IOI >= 0.88 (1-note fast-island suppressed)
  EvaluateCluster --> Accent: local sliding-window velocity z-score >= threshold
  EvaluateCluster --> Neutral: otherwise
```

### Physical & Expressive Guards (`P4D-20`, `R8`)

- **Local Velocity Z-Score Accents**: Replaces static absolute velocity cutoffs with sliding-window local z-scores so quiet lyrical accents and loud *ff* passages both calibrate naturally.
- **1-Note Fast-Run Legato Island Suppression**: Eliminates spurious micro-slurs inside rapid 16th/sextuplet runs.
- **Hall RT60 & `CC64` Sustain Awareness**: Subtracts causal hall smear strictly for ratio classification when `hallRt60Sec >= 0.8 s` and prevents false staccatos under active sustain pedals.

## Mathematical Formulations & Beat-Relative Look-Ahead Articulation FSM

`ArticulationFSM.py` classifies each note/chord cluster (`rawDuration = D_i`, `rawVelocity = v_i`) relative to **local beat period `localSpb`** and **inter-onset interval** `IOI_i = onset_{i+1} - onset_i` *(legacy corrupt `appoggiatura` branch was purged in `CP4D-1 / P4D-02`; single writer for graces is `OrnamentPromoter -> leadingGraces -> OrnamentXMLBuilder`)*:

$$
\rho_i = \frac{D_i^{\text{eff}}}{\text{IOI}_i + \epsilon}, \qquad \text{art}(n_i) = \begin{cases} \texttt{staccato} & \rho_i \le 0.50 \;\land\; \neg\text{pedaledSlow}(i) \;\land\; \neg\text{fastRunGuard}(i) \\ \texttt{tenuto} & 0.72 \le \rho_i < 0.88 \\ \texttt{legato\_slur} & \rho_i \ge 0.88 \;\land\; \neg\text{isolatedFastIsland}(i) \\ \texttt{normal} & \text{otherwise} \end{cases}
$$

- **Local Sliding-Window Velocity Z-Score Accents & Fast-Run Island Suppression (`P4D-20`)**: Computes accents strictly relative to the local phrase velocity distribution (never a static global velocity threshold!) and suppresses 1-note isolated `"legato"` islands inside rapid runs so micro-slur clutter cannot form:

$$
z_{\text{vel}}(i) = \frac{v_i - \mu_{\text{win}}(i)}{\sigma_{\text{win}}(i) + \epsilon} \ge \tau_{\text{accent}} \implies \text{emit } \texttt{<accent/>}
$$

- **`R8` Hall RT60 & Sustain-Pedal Compensation (`S08 / WP-N3`)**: When `hallRt60Sec >= 0.8 s`, unpedaled cluster durations subtract causal hall smear `hallPad = min(0.085, 0.045 * (hallRt60Sec - 0.6))` strictly for ratio classification (preserving immutable `NoteEvent.offsetSec`), while active `CC64` sustain spans prevent false staccato dots on pedaled legatissimo unless sharp martellato (`cDur <= 0.10 s`).

## Graphify Tree Observability

- **Architectural Layer**: **Layer 4: Synthesis & Dual-Clock Bus**
- **Owned Tree Nodes**: `2` module(s) (`ArticulationFSM.py, __init__.py`)
- **Graphify Community Membership**: `Community 26`, `Community 122`
- **Live AST Footprint**: `37` Graphify symbol nodes, `301` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (4)"]
    UP_engine_coupled_UrtextTrackBuilder_py["UrtextTrackBuilder.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_synthesis_ArticulationFSM_py["ArticulationFSM.py"]
    OW_engine_synthesis___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (20)"]
    DN_engine_Config_py["Config.py (9)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (3)"]
    DN_engine_calibration_VoiceAllocator_py["VoiceAllocator.py (3)"]
    DN_engine_conductor_ChordClusterSSOT_py["ChordClusterSSOT.py (3)"]
  end
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_synthesis_ArticulationFSM_py
  UP_engine_coupled_UrtextTrackBuilder_py --> OW_engine_synthesis_ArticulationFSM_py
  OW_engine_synthesis_ArticulationFSM_py --> DN_engine_Schema_py
  OW_engine_synthesis_ArticulationFSM_py --> DN_engine_Config_py
  OW_engine_synthesis_ArticulationFSM_py --> DN_engine_calibration_VoiceAllocator_py
  OW_engine_synthesis_ArticulationFSM_py --> DN_engine_conductor_ChordClusterSSOT_py
  OW_engine_synthesis_ArticulationFSM_py --> DN_engine_calibration_DeTailStore_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/coupled/CoupledGraphRunner.py` | `4` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `20` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `9` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/calibration/DeTailStore.py` | `3` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/calibration/VoiceAllocator.py` | `3` | [12-Voice-Allocator-And-Counterpoint-Splitting](12-Voice-Allocator-And-Counterpoint-Splitting.md) |
| `engine/conductor/ChordClusterSSOT.py` | `3` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_articulation_fsm_hardening.py` | `24` |
| `tests/test_articulation_fsm.py` | `12` |
| `tests/test_cp4d_6_5a_layout_accents_wiring.py` | `3` |
| `tests/test_cp4d_w5_harmony_engraving_biomechanics.py` | `3` |
| `tests/test_ornament_promoter_unit.py` | `3` |
| `tests/test_pre_t5b_blok1_blok2.py` | `3` |
| `tests/test_s08_t5_stitching_r8.py` | `3` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `3` |
| `tests/test_sprint7_hand_articulation_populis_key.py` | `3` |
| `tests/test_w2_chord_ssot_and_grid_cascade.py` | `3` |
| `tests/test_w4d2_07_spectral_and_articulation.py` | `3` |
| `tests/test_cp4d_w1_p0_safety_and_tuning.py` | `2` |
| `tests/test_residual_evaluator_unit.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/synthesis/ArticulationFSM.py` | `engine.synthesis.ArticulationFSM` | `527` | `15` | `C122` | `293` | `3` | `0` | `2` / `30` |
| `engine/synthesis/__init__.py` | `engine.synthesis` | `45` | `2` | `C26` | `8` | `1` | `0` | `0` / `2` |

### `engine/synthesis/ArticulationFSM.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_PEDALED_INST_TOKENS` | `L11` | `('piano', 'pno', 'keyboard', 'harp', 'celesta', 'harpsichord', 'organ')` |
| `_CHORD_CLUSTER_SEC` | `L14` | `0.042` |
| `_MIN_MEASURED_IOI_SEC` | `L15` | `0.045` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_isPedaledInstrument` | internal | `L18` | `2` | `(instrumentId) -> bool` | Return True only for keyboard/harp instruments physically affected by CC64 sustain. |
| `_isReleaseUnderSustain` | internal | `L24` | `9` | `(cOnset, cDur, sustainSpans) -> bool` | Return True when an active causal `CC64` sustain pedal bridges the note's release `tRel`. |
| `_rawDuration` | internal | `L43` | `4` | `(n) -> float` | - |
| `_rawVelocity` | internal | `L48` | `2` | `(n) -> int` | - |
| `_clusterStream` | internal | `L52` | `1` | `(seq) -> list[list[NoteEvent]]` | Collapse simultaneous chord attacks (`<= 42 ms`) via `ChordClusterSSOT`. |
| `_isPedalSuppressedStaccato` | internal | `L59` | `6` | `(cDur, cVel, ioi, effAccentVel, underSustain, secPerBeat) -> bool` | Suppress spurious staccato on pedaled legatissimo unless sharp martellato or crisp detached attack. |
| `_localSpbAt` | internal | `L69` | `5` | `(tSec, beatTimesSec, fallbackSpb) -> float` | - |
| `_isAccentVelocity` | internal | `L78` | `10` | `(cVel, prevVel, localMedVel, effAccentVel, deltaPrev, deltaMed, localMadVel) -> bool` | - |
| `_staccatoKind` | internal | `L93` | `5` | `(cDur, cVel, ratio, effAccentVel, secPerBeat, underSustain) -> ArticulationType` | - |
| `_isCrossHandMelodicAccent` | internal | `L101` | `8` | `(cVel, ioi, cDur, secPerBeat, crossRef) -> bool` | - |
| `_classifyMeasuredIoi` | internal | `L115` | `15` | `(cDur, cVel, prevVel, ioi, effAccentVel, secPerBeat, cfg, underSustain, localMedVel, localMa...` | - |
| `_classifyUnmeasuredIoi` | internal | `L140` | `6` | `(cDur, cVel, prevVel, effAccentVel, secPerBeat, underSustain, localMedVel, localMadVel, cros...` | - |
| `_classifyClusterArticulation` | internal | `L156` | `6` | `(cDur, cVel, prevVel, ioi, effAccentVel, secPerBeat, maxPhraseIoi, cfg, underSustain, localM...` | - |
| `_effectiveClusterDuration` | internal | `L176` | `5` | `(cOnset, cDurRaw, hallPad, spans) -> tuple[float, bool]` | Smoothly compensate unpedaled raw duration for hall reverb tail smear (no 0.12s cliff). |
| `_leadIndex` | internal | `L190` | `1` | `(grp) -> int` | Select cluster lead deterministically by highest pitch (immune to upward chord rolls). |
| `_clusterRawOnsetAndDur` | internal | `L195` | `9` | `(grp, lead, acousticOffByKey) -> tuple[float, float]` | - |
| `_articulateCluster` | internal | `L213` | `11` | `(grp, nxtGrp, prevVel, hallPad, spans, effAccentVel, secPerBeat, maxPhraseIoi, cfg, localMed...` | - |
| `_medianOfSorted` | internal | `L244` | `2` | `(vals) -> float` | - |
| `_localVelocityStats` | internal | `L249` | `5` | `(clusterVels, idx) -> tuple[float \| None, float \| None]` | - |
| `_suppressIsolatedLegatoIslands` | internal | `L259` | `15` | `(artClusters, origArts, clusterOnsets, localSpbs) -> None` | - |
| `_extractClusterStats` | internal | `L283` | `7` | `(clusters) -> tuple[list[int], list[float], list[list[str]]]` | - |
| `_buildOtherStaffVelIndex` | internal | `L290` | `12` | `(voiced) -> tuple[dict[str, tuple[list[float], list[int]]], float]` | - |
| `_crossHandVelocityRef` | internal | `L309` | `5` | `(tSec, localSpb, otherIdx, pieceP75) -> tuple[float, float, int, float] \| None` | - |
| `_articulateStream` | internal | `L325` | `10` | `(seq, effAccentVel, secPerBeat, maxPhraseIoi, cfg, hallRt60Sec, sustainSpans, beatTimesSec,...` | - |
| `_physicalInstrumentKey` | internal | `L361` | `3` | `(instrumentId) -> str` | - |
| `_calibrateVelocityThreshold` | internal | `L369` | `4` | `(vels, cfg, pct) -> int` | - |
| `_perInstrumentAccentThresholds` | internal | `L378` | `5` | `(voiced, cfg) -> dict[str, int]` | Calibrate per-staff accent threshold when staff has >= 12 notes (prevents loud RH blinding LH accents). |
| `_extractValidSustainSpans` | internal | `L397` | `7` | `(pedals) -> list[tuple[float, float]]` | - |
| `applyArticulationFsm` | **public** | `L409` | `15` | `(notes, tempoBpm, synthCfg, store, presetName, hallRt60Sec, pedals, beatTimesSec, beatsPerBa...` | Two-step Articulation & Voice Assignment FSM with continuous duty-ratio IOI >= 45ms and optional T5 acoustic offsets. |
| `_clusterSeqWithLeadIndices` | internal | `L469` | `6` | `(seq) -> list[tuple[int, float, float, str]]` | Group sorted `seq` into chord clusters returning `(leadSeqIdx, minOnset, maxOffset, leadArt)`. |
| `_extractStreamSlurGroups` | internal | `L482` | `9` | `(seq, maxGapSec) -> list[tuple[int, int]]` | Link contiguous legato clusters by lead index (zero intra-chord vertical slurs). |
| `extractLegatoSlurGroups` | **public** | `L508` | `4` | `(notes, maxGapSec) -> dict[tuple[str, int], list[tuple[int, int]]]` | Identify contiguous cluster-level runs of `'legato'` notes within each `(instrumentId, voice)` stream (linking cluster leads across chord... |

### `engine/synthesis/__init__.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LAZY_EXPORTS` | `L6` | `{'BUS_NOTE_FEAT_DIM': ('engine.synthesis.BusModels', 'BUS_NOTE_FEAT_DIM'), 'BUS_NOTE_FEAT_NAMES': ('engine.synthesis.BusModels', 'BUS_NOTE_FEAT_NAMES'), 'BusBarTrace': ('engine.synthesis.BusModels', 'BusBarTrace'), 'D...` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__getattr__` | internal | `L34` | `2` | `(name) -> Any` | - |
| `__dir__` | internal | `L44` | `1` | `() -> list[str]` | - |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [34. Populis Consensus & RMS Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) | Next: [36. Phrase Dynamics & SciPy LSQ Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md)
