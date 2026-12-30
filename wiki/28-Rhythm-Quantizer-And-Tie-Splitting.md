# 28. Rhythm Quantizer, Ornament Promotion & Tie Splitting

> Beat-relative zero-loss quantization & leading-grace attachment (`RhythmQuantizer.py`) paired with higher-order grace, arpeggiate, and cadenza promotion (`OrnamentPromoter.py`).

## Two-Module Rhythmic & Ornament Pipeline

1. **`engine/conductor/OrnamentPromoter.py`**: Promotes structural leading graces (`ornamentId`), wide rolled arpeggiates (`span >= 14 st`, beat-relative `maxTotal = min(0.22, 0.39 * spb)`, `P4D-16`), and free cadenza bars (`_detectCadenzaBars`, populating `graph.ornamentProtectedBars`).
2. **`engine/conductor/RhythmQuantizer.py`**: Converts continuous timestamps onto exact integer divisions (`24` divs/quarter) via `mapTimeToFractionalBeat`, attaches leading graces (`_attachLeadingGraces`, allowing Bar-1 Beat-1 `startDiv >= 0`, tempo-scaled `dt <= min(0.38, 0.72 * localSpb)`, zero silent deletion, `P4D-02`), packs cadenza slots (`_packCadenzaOrnamentSlots`), and enforces zero-note-drop barline tie splitting (`len(quantizedSlots) == len(notes)`).

## Mathematical Formulations & Beat-Relative Ornaments (`W3-02..W3-04`) + Zero-Loss Barline Tie Splitting

`RhythmQuantizer.py`, `OrnamentPromoter.py`, and `CadenzaAndGraceHelpers.py` map continuous note spans onto exact integer divisions (`24` divs/quarter) while promoting structural graces, flourishes, 3-stage arpeggiates, and direction-independent free cadenzas without ever mutating `NoteEvent.onsetSec` or dropping notes:

- **Zero-Loss Barline Interval Partitioning**: Every note span `[s_i, e_i]` splits across bar boundaries `M_k = [k D_bar, (k+1) D_bar)` conserving exact total duration (`sum(d_j) == e_i - s_i`) with paired `<tie type="start"/>` / `<tie type="stop"/>`:

$$
[s_i, e_i] = \bigsqcup_{k=k_0}^{k_1} \Big( [s_i, e_i] \cap [k D_{\text{bar}}, (k+1) D_{\text{bar}}) \Big), \qquad \sum_{j} d_j = e_i - s_i
$$

- **`dt`-Based Pedaled Acciaccatura Promotion (`CadenzaAndGraceHelpers.matchDtAcciaccatura`, `W3-02 / RC-D1`)**: Clusters grace candidates at `GRACE_STAGE_GAP_SEC = 0.012 s` and gates stepwise acciaccaturas (`1 <= |p_h - p_g| <= 2`) on **inter-onset interval `dt = t_h - t_g`** rather than pedaled release duration `gDur`, paired with anti-ghost velocity bounds, Prestissimo `spb < 0.36` scaling, and a uniform `>= 4`-note fast-run veto (while preserving isolated low bass-octave graces like Kissin `B59`):

$$
0.014\,\text{s} \le \Delta t \le \begin{cases} \min(0.068,\, 0.145\,\text{spb}) & \text{spb} < 0.36 \\ \min(0.085,\, 0.24\,\text{spb}) & \text{spb} \ge 0.36 \end{cases}, \qquad \max(24,\, 0.48\,v_h) \le v_g \le v_h + 12
$$

- **Non-Monotone & Alternating-Hand Free Cadenzas + 1-Beat Isolated Flourishes (`CadenzaAndGraceHelpers.detectFreeCadenzaRuns`, `detectIsolatedFlourishes`, `W3-03 / RC-C2 + RC-D2`)**: Complements legacy monotone scales with direction-independent detection combining density surge (`>= 2.1x..2.2x` staff median or `>= 10` attacks/beat), bass periodicity loss (`bass48 == 0` or `lhMin >= 55`), partner harmonic stagnation (`<= 4` PCs), single-chord companion retention (`len(oCls) == 1`), and isolated 1-beat `6..14`-note rapid flourishes (`span >= 10 st`, `turnRatio <= 0.25`, `0` companion attacks).
- **3-Stage Minimum Vertical Arpeggio Guard (`OrnamentPromoter._passesArpSpanShape`, `W3-04 / RC-D3`)**: Enforces **`nStages >= 3`** unconditionally (`span <= 22 st`), eliminating false 2-stage vertical `<arpeggiate/>` marks on staggered wide chords while preserving genuine `>= 3`-stage rolls (`maxTotal = min(0.22, 0.39 * spb)`, `maxStep = min(0.14, 0.26 * spb)`).
- **Domain-2 `E-H4` `OrnamentAndCadenzaHead` Folded-BN Dilated-TCN (`NeuralOrnamentPrior.py`, `W4A-02`, `20,440` params, `76.4 KB` `.npz`, `99.25%` Val)**: Extracts `[S, 20]` strictly pedal-duration-invariant inter-onset features (`offsetSec` never read!) across `6` dilated blocks `d in (1, 2, 4, 8, 16, 32)` (`< 3.2 ms` pure NumPy) predicting `(normal, acciaccatura, arp_roll, free_cadenza)` (`grace_F1 = 0.712, arp_F1 = 0.903, cad_F1 = 0.967`), wired into `OrnamentPromoter.py` as bounded log-odds unary bias `b_c in [-0.35, +0.35]` (bass-octave grace immunity, `nStages >= 3` inviolable, exact fallback when absent):

$$
b_c(k) = \operatorname{clip}\!\left(0.12 \ln \frac{\operatorname{clip}(P(y_k = c),\, 0.01,\, 0.99)}{\operatorname{clip}(P(y_k = 0),\, 0.01,\, 0.99)},\; -0.35,\; +0.35\right)
$$

- **Beat-Relative Leading-Grace Attachment (`RhythmQuantizer._attachLeadingGraces`, `P4D-02`)**: Allows `sl.startDiv >= 0`, scales attachment tolerance to local tempo `dt <= min(0.38, 0.72 * localSpb)`, supports multi-note flourish groups, and **never deletes** unattached grace notes.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 3: Conductor & Engraving**
- **Owned Tree Nodes**: `4` module(s) (`CadenzaAndGraceHelpers.py, NeuralOrnamentPrior.py, OrnamentPromoter.py, RhythmQuantizer.py`)
- **Graphify Community Membership**: `Community 40`, `Community 59`, `Community 98`, `Community 110`, `Community 122`, `Community 155`, `Community 156`, `Community 171`
- **Live AST Footprint**: `110` Graphify symbol nodes, `901` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (5)"]
    UP_engine_conductor___init___py["__init__.py (4)"]
    UP_engine_coupled_UrtextTrackBuilder_py["UrtextTrackBuilder.py (4)"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (3)"]
    UP_engine_coupled_RedNoteSlotOverlay_py["RedNoteSlotOverlay.py (3)"]
    UP_engine_export_ScoreMapBuilder_py["ScoreMapBuilder.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_conductor_CadenzaAndGraceHelpers_py["CadenzaAndGraceHelpers.py"]
    OW_engine_conductor_NeuralOrnamentPrior_py["NeuralOrnamentPrior.py"]
    OW_engine_conductor_OrnamentPromoter_py["OrnamentPromoter.py"]
    OW_engine_conductor_RhythmQuantizer_py["RhythmQuantizer.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (88)"]
    DN_engine_SchemaBase_py["SchemaBase.py (16)"]
    DN_engine_conductor_GridViterbiDP_py["GridViterbiDP.py (11)"]
    DN_engine_coupled_DomainFusionContract_py["DomainFusionContract.py (9)"]
    DN_engine_structure_BarGridSSOT_py["BarGridSSOT.py (8)"]
    DN_engine_Config_py["Config.py (7)"]
  end
  OW_engine_conductor_OrnamentPromoter_py --> OW_engine_conductor_CadenzaAndGraceHelpers_py
  OW_engine_conductor_CadenzaAndGraceHelpers_py --> DN_engine_Schema_py
  OW_engine_conductor_CadenzaAndGraceHelpers_py --> DN_engine_SchemaBase_py
  OW_engine_conductor_OrnamentPromoter_py --> OW_engine_conductor_NeuralOrnamentPrior_py
  OW_engine_conductor_NeuralOrnamentPrior_py --> DN_engine_Schema_py
  OW_engine_conductor_NeuralOrnamentPrior_py --> DN_engine_coupled_DomainFusionContract_py
  OW_engine_conductor_NeuralOrnamentPrior_py --> DN_engine_Config_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_conductor_OrnamentPromoter_py
  OW_engine_conductor_OrnamentPromoter_py --> DN_engine_Schema_py
  OW_engine_conductor_OrnamentPromoter_py --> DN_engine_SchemaBase_py
  OW_engine_conductor_OrnamentPromoter_py --> DN_engine_coupled_DomainFusionContract_py
  OW_engine_conductor_OrnamentPromoter_py --> DN_engine_structure_BarGridSSOT_py
  UP_engine_coupled_UrtextTrackBuilder_py --> OW_engine_conductor_RhythmQuantizer_py
  UP_engine_conductor___init___py --> OW_engine_conductor_RhythmQuantizer_py
  UP_engine_coupled_RedNoteSlotOverlay_py --> OW_engine_conductor_RhythmQuantizer_py
  UP_engine_export_ScoreMapBuilder_py --> OW_engine_conductor_RhythmQuantizer_py
  UP_engine_PipelineRMSExport_py --> OW_engine_conductor_RhythmQuantizer_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_conductor_RhythmQuantizer_py
  OW_engine_conductor_RhythmQuantizer_py --> DN_engine_Schema_py
  OW_engine_conductor_RhythmQuantizer_py --> DN_engine_conductor_GridViterbiDP_py
  OW_engine_conductor_RhythmQuantizer_py --> DN_engine_Config_py
  OW_engine_conductor_RhythmQuantizer_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_conductor_RhythmQuantizer_py --> DN_engine_SchemaBase_py
  OW_engine_conductor_RhythmQuantizer_py --> DN_engine_coupled_DomainFusionContract_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/coupled/CoupledGraphRunner.py` | `5` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/conductor/__init__.py` | `4` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `4` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/PipelineRMSExport.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/RedNoteSlotOverlay.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/export/ScoreMapBuilder.py` | `3` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `88` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/SchemaBase.py` | `16` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/conductor/GridViterbiDP.py` | `11` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |
| `engine/coupled/DomainFusionContract.py` | `9` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/structure/BarGridSSOT.py` | `8` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/Config.py` | `7` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/structure/BeatTracker.py` | `5` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/conductor/VoiceSlotCleaner.py` | `4` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/GridGateRules.py` | `3` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_w4d2_09_edge_heads_and_cadenza.py` | `15` |
| `tests/test_rhythm_quantizer_hardening.py` | `14` |
| `tests/test_ornament_promoter_unit.py` | `10` |
| `tests/test_w4a_domain2_cpu_edge_heads.py` | `9` |
| `tests/test_w4d_core_remediation.py` | `9` |
| `tests/test_rhythm_quantizer.py` | `8` |
| `tests/test_w3_pickup_cadenza_and_ornaments.py` | `8` |
| `tests/test_cp4d_w7a_rhythm_cadenza_unchord.py` | `7` |
| `tests/test_urtext_track_builder_unit.py` | `7` |
| `tests/test_cp4d_w1_p0_safety_and_tuning.py` | `6` |
| `tests/test_cp4d_w4_rhythm_quantization_flow.py` | `6` |
| `tests/test_s09_5a_forensic_repairs.py` | `4` |
| `tests/test_s09_urtext_dual_output.py` | `4` |
| `tests/test_sprint6_zero_loss_quantizer.py` | `4` |
| `tests/test_w4d2_08_chord_ssot_and_grid_budget.py` | `4` |
| `tests/test_cp4d_6_5a_layout_accents_wiring.py` | `3` |
| `tests/test_cp5_1_cpu_polish.py` | `3` |
| `tests/test_w2_chord_ssot_and_grid_cascade.py` | `3` |
| `tests/test_w4b_domain3_dna_matrix_and_kmgat.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/conductor/CadenzaAndGraceHelpers.py` | `engine.conductor.CadenzaAndGraceHelpers` | `447` | `14` | `C59` | `162` | `2` | `0` | `3` / `25` |
| `engine/conductor/NeuralOrnamentPrior.py` | `engine.conductor.NeuralOrnamentPrior` | `321` | `13` | `C155` | `151` | `7` | `2` | `7` / `8` |
| `engine/conductor/OrnamentPromoter.py` | `engine.conductor.OrnamentPromoter` | `547` | `14` | `C110` | `281` | `2` | `0` | `1` / `36` |
| `engine/conductor/RhythmQuantizer.py` | `engine.conductor.RhythmQuantizer` | `537` | `14` | `C40` | `307` | `1` | `1` | `2` / `21` |

### `engine/conductor/CadenzaAndGraceHelpers.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `GRACE_STAGE_GAP_SEC` | `L7` | `0.012` |
| `_CADENZA_CLUSTER_GAP_SEC` | `L8` | `0.025` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_isCrushedStepwiseGracePair` | internal | `L11` | `7` | `(prevNote, curNote, dt) -> bool` | - |
| `_clusterGraceStageIndices` | internal | `L24` | `6` | `(notes, indices, gapSec) -> list[list[int]]` | - |
| `_clusterOrderedIndices` | internal | `L38` | `4` | `(notes, indices, gapSec) -> list[list[int]]` | - |
| `_barForOnset` | internal | `L51` | `4` | `(tSec, bounds) -> int` | - |
| `_localSpbAt` | internal | `L58` | `3` | `(tSec, beatTimes, fallbackSpb) -> float` | - |
| `_collectBarDensityMetrics` | internal | `L66` | `14` | `(notes, byStaff, bounds, beatsPerBar) -> tuple[dict[int, tuple[list[int], list[list[int]], i...` | - |
| `_splitContiguousBarRuns` | internal | `L90` | `4` | `(bars) -> list[list[int]]` | - |
| `_runPitchSpanAndDirection` | internal | `L100` | `4` | `(notes, idxs) -> tuple[int, str]` | - |
| `_isSoloBarCandidate` | internal | `L108` | `8` | `(iid, bNum, byStaff, barAll, barStaff, medDens, bpbSafe, minCl) -> bool` | - |
| `_attachSoloCompanionChord` | internal | `L126` | `5` | `(hits, byStaff, barStaff, iid, bn, direction) -> None` | - |
| `_detectSoloFreeCadenzaHits` | internal | `L142` | `13` | `(notes, byStaff, bounds, barAll, barStaff, medStaff, beatsPerBar, legacyKeptBars) -> dict[tu...` | - |
| `_handSurges` | internal | `L168` | `3` | `(nCls, dens, medDens) -> bool` | - |
| `_uniquePcCount` | internal | `L172` | `2` | `(notes, idxs) -> int` | - |
| `_minStaffPitch` | internal | `L176` | `2` | `(notes, idxs) -> int` | - |
| `_resolveUpperLowerStaffIds` | internal | `L180` | `8` | `(notes, byStaff) -> tuple[str, str] \| None` | - |
| `_altHandBarFlags` | internal | `L196` | `13` | `(notes, bNum, barAll, barStaff, medStaff, beatsPerBar, upperId, lowerId) -> tuple[bool, bool...` | - |
| `_expandAltHandBars` | internal | `L220` | `5` | `(anchors, conts) -> list[int]` | - |
| `_detectAltHandCadenzaHits` | internal | `L228` | `14` | `(notes, byStaff, bounds, barAll, barStaff, medStaff, beatsPerBar, legacyKeptBars) -> dict[tu...` | - |
| `detectFreeCadenzaRuns` | **public** | `L263` | `1` | `(notes, byStaff, bounds, beatsPerBar, legacyKeptBars) -> dict[tuple[str, int], tuple[list[in...` | Detect direction-independent solo and alternating-hand free cadenzas via density surge, bass loss, and harmony. |
| `_passesFlourishShape` | internal | `L274` | `10` | `(notes, burstCls) -> tuple[bool, str]` | - |
| `_validateFlourishBurst` | internal | `L284` | `11` | `(notes, ts, otherArr, k, e, spb) -> tuple[bool, str]` | - |
| `_buildFlourishOrnament` | internal | `L304` | `6` | `(graph, instId, k, e, direction, bounds, seq) -> OrnamentEvent` | - |
| `detectIsolatedFlourishes` | **public** | `L323` | `10` | `(graph, byStaff, bounds, fallbackSpb, seqStart) -> tuple[list[OrnamentEvent], set[int], int]` | Promote isolated 1-beat rapid monophonic flourishes (>=6 notes) into multi-note leading appoggiatura groups. |
| `_isInsideUniformFastRun` | internal | `L356` | `9` | `(stageOnsets, idx, spb) -> bool` | - |
| `_passesStepwiseGraceGates` | internal | `L373` | `10` | `(gVel, hVel, dt, gap, dwell, prevIoi, nextIoi, spb, barMedIoi) -> bool` | - |
| `_isBassOctaveGrace` | internal | `L389` | `6` | `(gP, hostPitches, dt, prevIoi, hDur, nextIoi, spb) -> bool` | - |
| `_matchStepwiseAcciaccatura` | internal | `L399` | `13` | `(graceNote, hostStage, hostPitches, stageOnsets, idx, dt, hOn, hDur, prevIoi, nextIoi, spb,...` | - |
| `matchDtAcciaccatura` | **public** | `L425` | `10` | `(graceNote, hostStage, stageOnsets, idx, spb, barMedIoi) -> tuple[str, bool, int] \| None` | Classify a single leading grace via inter-onset interval dt (pedal-duration invariant) with fast-run guard. |

### `engine/conductor/NeuralOrnamentPrior.py`

> Pure-NumPy zero-alloc folded-BN Dilated-TCN ornament & cadenza prior (`E-H4`).

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `DEFAULT_ORNAMENT_PRIOR_MODEL_PATH` | `L16` | `DATA_DIR / 'models' / 'edge_heads' / 'ornament_cadenza_tcn_v1.npz'` |
| `ORNAMENT_PRIOR_FEATURE_DIM` | `L17` | `20` |
| `ORNAMENT_PRIOR_DILATIONS` | `L18` | `(1, 2, 4, 8, 16, 32)` |
| `ORNAMENT_PRIOR_CLASSES` | `L19` | `('normal', 'acciaccatura', 'arp_roll', 'free_cadenza')` |
| `_ORNAMENT_NUM_CLASSES` | `L20` | `4` |
| `_DEFAULT_ORNAMENT_LOG_PRIORS` | `L21` | `(math.log(0.99), math.log(0.004), math.log(0.002), math.log(0.004))` |
| `_ORNAMENT_WEIGHT_CACHE` | `L48` | `{}` |

#### Classes & Complete Data Contracts

##### `OrnamentTcnBlockWeights` (`L27`)

| Field | Type | Default |
|---|---|---|
| `dilation` | `int` | `-` |
| `dwW0` | `np.ndarray` | `-` |
| `dwW1` | `np.ndarray` | `-` |
| `dwW2` | `np.ndarray` | `-` |
| `dwBias` | `np.ndarray` | `-` |
| `pwWeightT` | `np.ndarray` | `-` |
| `pwBias` | `np.ndarray` | `-` |

##### `DilatedTcnOrnamentWeights` (`L38`)

| Field | Type | Default |
|---|---|---|
| `stemWeightT` | `np.ndarray` | `-` |
| `stemBias` | `np.ndarray` | `-` |
| `blocks` | `tuple[OrnamentTcnBlockWeights, ...]` | `-` |
| `headWeightT` | `np.ndarray` | `-` |
| `headBias` | `np.ndarray` | `-` |
| `temperature` | `float` | `-` |
| `logClassPriors` | `tuple[float, ...] \| None` | `None` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_stageBasicArrays` | internal | `L51` | `11` | `(notes, stages) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndar...` | - |
| `_localSpbVector` | internal | `L78` | `2` | `(onsets, beatTimesSec, fallbackSpb) -> np.ndarray` | - |
| `_barDensityArrays` | internal | `L88` | `7` | `(onsets, spbs, bounds) -> tuple[np.ndarray, np.ndarray]` | - |
| `_windowContourAndIoi` | internal | `L108` | `3` | `(pMax, dtNext) -> tuple[np.ndarray, np.ndarray, np.ndarray]` | - |
| `extractOrnamentStageFeatures` | **public** | `L130` | `4` | `(notes, stages, beatTimesSec, bounds, fallbackSpb) -> np.ndarray` | Extract 20 pedal-duration-invariant inter-onset features `[S, 20]` (float32) over ordered onset stages. |
| `_forwardOrnamentTcn` | internal | `L164` | `3` | `(feats, w) -> np.ndarray` | - |
| `_requireTensor` | internal | `L186` | `4` | `(archive, key, expectedNdim) -> np.ndarray` | - |
| `_loadOrnamentBlocks` | internal | `L195` | `2` | `(archive, dilations) -> tuple[OrnamentTcnBlockWeights, ...]` | - |
| `_readPositiveTemp` | internal | `L208` | `4` | `(archive) -> float` | - |
| `loadNeuralOrnamentPrior` | **public** | `L215` | `13` | `(modelPath) -> DilatedTcnOrnamentWeights \| None` | Load cached folded-BN Ornament & Cadenza TCN `.npz` weights; return None if absent, fail loud on corruption. |
| `predictOrnamentPosteriors` | **public** | `L249` | `4` | `(notes, stages, beatTimesSec, bounds, fallbackSpb, *, weights, modelPath) -> np.ndarray \| None` | Return calibrated `[S, 4]` probabilities over `(normal, acciaccatura, arp_roll, free_cadenza)` or None. |
| `resolveOrnamentLogPriors` | **public** | `L264` | `3` | `(modelPath) -> tuple[float, ...]` | - |
| `ornamentStageUnaryBias` | **public** | `L271` | `6` | `(probs, stageIdx, classIdx, *, logClassPriors) -> float` | Bounded pure Bayes-factor unary adjustment in `[-0.35, +0.35]` (exact 0.0 when probs is None). |
| `isRegularMetronomicRun` | **public** | `L285` | `10` | `(stageOnsets, idx, spb) -> bool` | Regularity guard: veto acciaccatura inside >=4-note uniform rhythmic runs (`CV(IOI) < 0.18`). |
| `fuseCadenzaPriorBudget` | **public** | `L306` | `4` | `(eh4Prob, bh2Prob, barNodeBias) -> float` | Unify B-H2 + E-H4 into one Domain-2 cadenza slot (`<= B2`) plus positive-only Domain-3 slot (`<= B3Pos`). |

### `engine/conductor/OrnamentPromoter.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_ARP_STAGE_GAP_SEC` | `L20` | `0.018` |
| `_CADENZA_CLUSTER_GAP_SEC` | `L21` | `0.025` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_resolveBarBounds` | internal | `L24` | `3` | `(graph, barBounds) -> list[tuple[int, float, float]]` | - |
| `_barForTime` | internal | `L35` | `4` | `(tSec, bounds) -> int` | - |
| `_localSpb` | internal | `L39` | `3` | `(tSec, beatTimes, fallbackSpb) -> float` | - |
| `_nearestBeatAnchor` | internal | `L47` | `3` | `(tFirst, tLast, beatTimes) -> float` | - |
| `_sustainSpans` | internal | `L54` | `4` | `(graph) -> list[tuple[float, float]]` | - |
| `_effectiveSoundingOffset` | internal | `L58` | `4` | `(note, sustainSpans, nextSamePitchOnset) -> float` | - |
| `_contourTurnRatioAndSpan` | internal | `L66` | `10` | `(notes, clusters) -> tuple[float, int, str]` | - |
| `_scanCadenzaCandidates` | internal | `L77` | `11` | `(notes, byStaff, bounds, capClusters, companionMin) -> tuple[dict[tuple[str, int], tuple[lis...` | - |
| `_filterYoungGenPersistence` | internal | `L97` | `10` | `(staffIds, rawHits) -> tuple[dict[tuple[str, int], tuple[list[int], str]], set[int]]` | - |
| `_detectCadenzaBars` | internal | `L117` | `14` | `(graph, bounds) -> tuple[list[OrnamentEvent], set[int]]` | - |
| `_barMedianClusterIoi` | internal | `L151` | `5` | `(notes, stages, bounds) -> dict[int, float]` | - |
| `_stagePitchBounds` | internal | `L166` | `2` | `(notes, stage) -> tuple[int, int]` | - |
| `_nextSamePitchLookup` | internal | `L171` | `5` | `(notes, staffIndices) -> dict[int, float \| None]` | - |
| `_arpTimeCaps` | internal | `L178` | `4` | `(nPitches, span, spb) -> tuple[float, float]` | - |
| `_passesArpSpanShape` | internal | `L184` | `7` | `(nStages, nPitches, span, direction, tRoll, minDelta, spb) -> bool` | - |
| `_hasIsolatedHighLeak` | internal | `L193` | `9` | `(notes, chainStages, stageOnsets) -> bool` | - |
| `_passesArpStreamRate` | internal | `L207` | `8` | `(medDelta, barMedIoi, span, direction, spb) -> bool` | - |
| `_checkArpTimingAndIsolation` | internal | `L221` | `10` | `(stageOnsets, nPitches, span, direction, nextStageOnset, barMedIoi, spb) -> tuple[bool, float]` | - |
| `_passesArpHoldContinuity` | internal | `L245` | `5` | `(span, tRoll, stageOnsets, stageOffs, minOn, maxOn, minEffOff, maxEffOff, spb) -> bool` | - |
| `_validateArpeggiateCandidate` | internal | `L256` | `14` | `(notes, chainStages, direction, nextStageOnset, barMedIoi, sustainSpans, nxtSamePitch, spb)...` | - |
| `_canAppendArpStage` | internal | `L278` | `8` | `(notes, prevStage, nxtStage, seenPitches, t0, direction, spb) -> tuple[bool, set[int]]` | - |
| `_extendMonotonicRoll` | internal | `L294` | `6` | `(notes, stages, startIdx, direction, spb) -> int` | - |
| `_barNodeOrnamentBias` | internal | `L309` | `4` | `(graph, barNum, kind) -> float` | - |
| `_buildArpOrnamentEvent` | internal | `L315` | `5` | `(graph, instId, chain, direction, minOn, maxEffOff, bNum, arpSeq) -> OrnamentEvent` | - |
| `_arpRejectedByPriors` | internal | `L330` | `5` | `(graph, bNum, bIoi, stageProbs, k, endK, logPriors) -> bool` | - |
| `_tryMatchArpAtStage` | internal | `L341` | `8` | `(graph, instId, stages, k, bounds, barMedIoi, sustainSpans, nxtSame, fallbackSpb, arpSeq, st...` | - |
| `_detectStaffArpeggiates` | internal | `L363` | `7` | `(graph, instId, idxs, bounds, sustainSpans, fallbackSpb, seqStart, ornamentPriorPath) -> tup...` | - |
| `_detectArpeggiates` | internal | `L388` | `5` | `(graph, bounds, claimed, sustainSpans, ornamentPriorPath) -> tuple[list[OrnamentEvent], set[...` | - |
| `_passesBoundedGraceTiming` | internal | `L405` | `9` | `(gNote, hNotes, stageOnsets, idx, hOn, dt, spb, gBias) -> bool` | - |
| `_tryBoundedGraceRescue` | internal | `L419` | `12` | `(gNote, hNotes, stageOnsets, idx, spb, gBias) -> tuple[str, bool, int] \| None` | - |
| `_graceCircuitTripped` | internal | `L436` | `2` | `(bNum, barGraceCount, barStageCount) -> bool` | - |
| `_buildGraceEvent` | internal | `L444` | `1` | `(gNote, gIdx, instId, oType, slash, hostPitch, hOn, bNum, gSeq) -> OrnamentEvent` | - |
| `_evalGraceCandidate` | internal | `L453` | `5` | `(graph, gIdx, hNotes, stageOnsets, k, bNum, spb, barMedIoi, stageProbs, logPriors) -> tuple[...` | - |
| `_countStagesPerBar` | internal | `L465` | `2` | `(stageOnsets, bounds) -> dict[int, int]` | - |
| `_detectStaffGraces` | internal | `L473` | `14` | `(graph, instId, idxs, bounds, firstBarStart, fallbackSpb, seqStart, ornamentPriorPath) -> tu...` | - |
| `_detectGraces` | internal | `L506` | `8` | `(graph, bounds, claimed, ornamentPriorPath) -> tuple[list[OrnamentEvent], set[int]]` | - |
| `promoteHigherOrderOrnaments` | **public** | `L527` | `12` | `(graph, *, barBounds, stateTensor, ornamentPriorPath) -> tuple[CandidateNoteGraph, list[Orna...` | Wave-4 SSA Higher-Order Ornament Promoter (`localSpb`-scaled arpeggiate, grace, cadenza; 0 onsetSec mutation). |

### `engine/conductor/RhythmQuantizer.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_PEDALED_INST_TOKENS` | `L43` | `('piano', 'pno', 'keyboard', 'harp', 'celesta', 'harpsichord', 'organ')` |

#### Classes & Complete Data Contracts

##### `BarlineSegment` (`L49`)

| Field | Type | Default |
|---|---|---|
| `measureIndex` | `int` | `-` |
| `startDiv` | `int` | `-` |
| `endDiv` | `int` | `-` |
| `midiPitch` | `int` | `-` |
| `tiedFromPrev` | `bool` | `-` |
| `tiedToNext` | `bool` | `-` |
| `dynamic` | `str` | `-` |
| `articulation` | `str` | `-` |
| `gridName` | `GridName` | `-` |
| `velocity` | `int` | `80` |
| `isAdvisoryRedNote` | `bool` | `False` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_isPedaledInstrument` | internal | `L63` | `2` | `(instrumentId) -> bool` | Return True only for keyboard/harp instruments physically affected by CC64 sustain. |
| `_validateQuantizeInputs` | internal | `L69` | `11` | `(graph, divisionsPerQuarter) -> tuple[float, list[float]]` | Fail-loud validation for meter, tempo, `divisionsPerQuarter`, and monotonic `beatTimesSec`. |
| `_normalizeBeatGridToQuarters` | internal | `L86` | `7` | `(bts, timeSigNum, timeSigDen, secPerBeat, downbeatBeatIndices) -> tuple[list[float], float,...` | Convert compound-meter beat grids (e.g., `6/8` dotted-quarter beats) into quarter-note beat timestamps preserving rubato so `measureDivs... |
| `_computeTotalBeats` | internal | `L112` | `5` | `(graph, useDynamic, secPerBeat, quarterBeatTimes) -> int` | Compute full piece beat span including trailing notes past `beatTimesSec[-1]`. |
| `_packCadenzaOrnamentSlots` | internal | `L131` | `4` | `(cadNotes, orn, measureDivs) -> list[tuple[QuantizedSlot, float]]` | - |
| `_localSpbAt` | internal | `L161` | `4` | `(tSec, quarterBts, fallbackSpb) -> float` | - |
| `_findGraceHostIndex` | internal | `L169` | `9` | `(updated, gNote, orn, maxDt) -> int` | - |
| `_fallbackGraceSlot` | internal | `L184` | `4` | `(gNote, secPerBeat, quarterBts, beatGrids, beatsPerMeasure, tempoBpm, useDynamic) -> tuple[Q...` | - |
| `_attachLeadingGraces` | internal | `L203` | `5` | `(slotPairs, graceEntries, secPerBeat, quarterBts, beatGrids, beatsPerMeasure, tempoBpm, useD...` | - |
| `_partitionStaffOrnamentNotes` | internal | `L227` | `9` | `(instNotes, ornById) -> tuple[list[NoteEvent], dict[tuple[str, int, int, float], OrnamentEve...` | - |
| `_stampCleanedSlotMetadata` | internal | `L251` | `5` | `(cleaned, redNoteKeys, arpMetaByKey) -> list[tuple[QuantizedSlot, float]]` | - |
| `_quantizeInstrumentStaff` | internal | `L271` | `13` | `(instNotes, graph, quarterBts, totalBeats, measureDivs, beatsPerMeasure, secPerBeat, useDyna...` | - |
| `_pianoHandPriority` | internal | `L319` | `2` | `(sl, splitPitch) -> int` | - |
| `_dedupPianoCrossHandSlots` | internal | `L324` | `9` | `(allSlotPairs, splitPitch) -> list[QuantizedSlot]` | Drop ONLY true simultaneous CROSS-HAND duplicate triggers (`<= 25 ms` apart between `piano_rh` and `piano_lh`), while preserving valid sa... |
| `_fixOneBarBoundaryDynamics` | internal | `L355` | `14` | `(orig, out, idxs, prevIdxs, nextIdxs, measureDivs, earlyLim) -> None` | - |
| `_alignBarBoundarySlotDynamics` | internal | `L381` | `6` | `(slots, measureDivs) -> list[QuantizedSlot]` | Snap ONLY tight quantization boundary-spill slots (`<= 4` divs from barline carrying an adjacent bar's dynamic) using chronological bar o... |
| `_scaleSlotsToDivisions` | internal | `L408` | `3` | `(slots, divisionsPerQuarter) -> list[QuantizedSlot]` | - |
| `_extractSustainSpans` | internal | `L420` | `6` | `(pedals) -> list[tuple[float, float]]` | - |
| `_extractBarNodePriors` | internal | `L428` | `4` | `(graph) -> tuple[dict[int, dict[str, float]] \| None, dict[int, float] \| None]` | - |
| `_buildPrePartnerGrids` | internal | `L433` | `9` | `(byInst, runInsts, pairMap, graph, quarterBts, scaledDownbeats, totalBeats, beatsPerMeasure,...` | - |
| `_quantizeAllStaves` | internal | `L453` | `11` | `(graph, quarterBts, scaledDownbeats, totalBeats, internalMeasureDivs, beatsPerMeasure, secPe...` | - |
| `quantizeGraphDp` | **public** | `L489` | `4` | `(graph, cfg, divisionsPerQuarter, targetInstIds, bh1PairProbs) -> tuple[CandidateNoteGraph,...` | Sprint 6 Zero-Loss Beat-Relative Per-Staff DP Rhythm Quantizer. |
| `splitSlotAcrossBarlines` | **public** | `L515` | `6` | `(slot, measureDivs, totalMeasures) -> list[BarlineSegment]` | Deterministically split any quantized note slot crossing barlines with exact tie flags. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [27. Grid Viterbi DP Quantizer](27-Grid-Viterbi-DP-Quantizer.md) | Next: [29. Voice Slot Cleaner & Chord Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md)
