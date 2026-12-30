# 12. Voice Allocator & Counterpoint Splitting

> Chord-preserving Voice 1 grouping vs true polyphonic Voice 2 and sustained lower pedal separation in `VoiceAllocator.py`.

## Engraving Problem: Chord Fragmentation vs True Counterpoint

Naive overlap-based voice splitters push every simultaneous chord tone or legato overlap onto Voice 2, flooding MusicXML measures with colliding stems and redundant Voice 2 rests. Conversely, collapsing everything into Voice 1 destroys polyphonic passages where a sustained pedal or held soprano melody sounds over moving inner voices.

## Two-Rule Splitting Algorithm (`assignDuplicateTailVoices`)

`engine/calibration/VoiceAllocator.py` processes each instrument's sorted notes by clustering near-simultaneous onsets within `chordWindowSec = 0.045 s`:

1. **Simultaneous Pedal Split (`_splitClusterPedalNotes`)**: Within one onset cluster of `>= 2` notes, any lower note whose duration exceeds the top note by **both** `>= 0.50 s` AND `>= 2.5x` ratio is routed to **Voice 2**, while equal-duration simultaneous notes remain together in **Voice 1** so MusicXML emits crisp `<chord/>` stacks.
2. **Mid-Sustain Counterpoint Entry (`_isTrueCounterpointEntry`)**: A subsequent cluster entering while Voice 1 is still sounding is routed to **Voice 2** strictly when:
   - Voice 1 has total duration `>= 0.65 s` and remaining sustain `>= 0.38 s`,
   - Entry occurs at least `0.12 s` after Voice 1 onset,
   - The moving line sits strictly below Voice 1 (`cMaxPitch < v1MinPitch - 2`),
   - The inner entry finishes within `0.10 s` of Voice 1's release.

Legato overlaps and normal chord stacks stay cleanly in Voice 1 with zero rest clutter.

## Mathematical Formulations & Symmetrical Counterpoint + Pedal-Bass Allocation

`VoiceAllocator.py` separates **true polyphonic counterpoint** into `voice = 2` while preventing false V2 collisions on homophonic chords and moving single-voice melodies. Bar boundaries strictly consume **`BarGridSSOT.canonicalBarBoundsFromGraph` (`P4D-08`)**.

- **Homophonic Chord vs Contrapuntal Split**: Simultaneous notes share Voice 1 when onsets and offsets match within tolerance `tau`, while a mid-sustain entry or sustained pedal bass under a moving upper line promotes cleanly to Voice 2:

$$
\text{sameChord}(i, j) \iff |t_{\text{on}}^{(i)} - t_{\text{on}}^{(j)}| \le \tau \;\land\; |t_{\text{off}}^{(i)} - t_{\text{off}}^{(j)}| \le \tau
$$

- **Symmetrical Moving-Upper + Restrike Veto & Beat-Relative LH Pedal Polyphony (`P4D-19`)**: Suppresses false RH Voice-2 collisions when an upper line moves cleanly against a restrike, while enabling genuine polyphonic LH pedal basses when duration and pitch separation satisfy beat-relative bounds:

$$
d_{\text{ped}} \ge \max(0.70\,\text{s},\; 1.75 \cdot \text{spb}), \qquad \Delta p_{\text{gap}} \ge 5\text{ semitones}
$$

- **Domain-2 `E-H5` `VoiceAllocationHead` Folded-BN Dual-Head Dilated-TCN (`NeuralVoicePrior.py`, `W4A-03`, `20,334` params, `76.8 KB` `.npz`)**: Processes `[N, 20]` vectorized overlap, restrike, register, cluster duration-ratio, and melodic-continuity features across `6` dilated blocks `d in (1, 2, 4, 8, 16, 32)` (`~3.1 ms` pure NumPy) to output calibrated `(P_split, P_v2)` (`split_F1 = 0.884`, `v2_F1 = 0.790`), modulating simultaneous duration-tier splits (`resolveNeuralSplitTier`), staggered counterpoint (`resolveNeuralCounterpointFlags`), and held-V1 tail continuation (`_isNeuralTailCont`) with exact bit-for-bit fallback when `.npz` is absent:

$$
\big(P_{\text{split}},\, P_{v2}\big) = \left(\sigma\!\left(\frac{z_{\text{split}}}{T_s}\right),\; \sigma\!\left(\frac{z_{v2}}{T_v}\right)\right), \qquad d_{\text{tail}} = t_{\text{off}}^{(v1)} - t_{\text{on}} \ge \max(0.08\,\text{s},\; 0.25\,\text{spb})
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 1: Calibration & Oracle**
- **Owned Tree Nodes**: `2` module(s) (`NeuralVoicePrior.py, VoiceAllocator.py`)
- **Graphify Community Membership**: `Community 54`, `Community 77`, `Community 92`, `Community 152`
- **Live AST Footprint**: `48` Graphify symbol nodes, `396` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_ropetree_RopeCoordinator_py["RopeCoordinator.py (4)"]
    UP_engine_synthesis_ArticulationFSM_py["ArticulationFSM.py (3)"]
    UP_engine_calibration_DeTailStore_py["DeTailStore.py (2)"]
    UP_engine_calibration___init___py["__init__.py (2)"]
    UP_engine_spectral_CQTNMF_py["CQTNMF.py (2)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_calibration_NeuralVoicePrior_py["NeuralVoicePrior.py"]
    OW_engine_calibration_VoiceAllocator_py["VoiceAllocator.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (31)"]
    DN_engine_structure_BarGridSSOT_py["BarGridSSOT.py (5)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (2)"]
    DN_engine_conductor_ChordClusterSSOT_py["ChordClusterSSOT.py (2)"]
    DN_engine_Config_py["Config.py (1)"]
  end
  OW_engine_calibration_VoiceAllocator_py --> OW_engine_calibration_NeuralVoicePrior_py
  OW_engine_calibration_NeuralVoicePrior_py --> DN_engine_Schema_py
  OW_engine_calibration_NeuralVoicePrior_py --> DN_engine_Config_py
  UP_engine_ropetree_RopeCoordinator_py --> OW_engine_calibration_VoiceAllocator_py
  UP_engine_synthesis_ArticulationFSM_py --> OW_engine_calibration_VoiceAllocator_py
  UP_engine_spectral_CQTNMF_py --> OW_engine_calibration_VoiceAllocator_py
  UP_engine_calibration___init___py --> OW_engine_calibration_VoiceAllocator_py
  UP_engine_calibration_DeTailStore_py --> OW_engine_calibration_VoiceAllocator_py
  OW_engine_calibration_VoiceAllocator_py --> DN_engine_Schema_py
  OW_engine_calibration_VoiceAllocator_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_calibration_VoiceAllocator_py --> DN_engine_conductor_ChordClusterSSOT_py
  OW_engine_calibration_VoiceAllocator_py --> DN_engine_calibration_DeTailStore_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/ropetree/RopeCoordinator.py` | `4` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/synthesis/ArticulationFSM.py` | `3` | [35-Articulation-FSM-Lookahead](35-Articulation-FSM-Lookahead.md) |
| `engine/calibration/DeTailStore.py` | `2` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/calibration/__init__.py` | `2` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/spectral/CQTNMF.py` | `2` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `31` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/structure/BarGridSSOT.py` | `5` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/calibration/DeTailStore.py` | `2` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/conductor/ChordClusterSSOT.py` | `2` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/Config.py` | `1` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_voice_allocator.py` | `19` |
| `tests/test_w4a_domain2_cpu_edge_heads.py` | `9` |
| `tests/test_cp4c_multivoice_l3_unit.py` | `5` |
| `tests/test_cp4d_w1_p0_safety_and_tuning.py` | `3` |
| `tests/test_cp4d_w2_rhythm_structure.py` | `3` |
| `tests/test_cp4d_w5_harmony_engraving_biomechanics.py` | `3` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |
| `tests/test_w2_chord_ssot_and_grid_cascade.py` | `3` |
| `tests/test_w4d_core_remediation.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/calibration/NeuralVoicePrior.py` | `engine.calibration.NeuralVoicePrior` | `279` | `9` | `C152` | `121` | `5` | `2` | `6` / `6` |
| `engine/calibration/VoiceAllocator.py` | `engine.calibration.VoiceAllocator` | `544` | `13` | `C92` | `275` | `1` | `0` | `1` / `31` |

### `engine/calibration/NeuralVoicePrior.py`

> Pure-NumPy zero-alloc folded-BN Dilated-TCN voice-allocation prior (`E-H5`).

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `DEFAULT_VOICE_PRIOR_MODEL_PATH` | `L15` | `DATA_DIR / 'models' / 'edge_heads' / 'voice_alloc_tcn_v1.npz'` |
| `VOICE_PRIOR_FEATURE_DIM` | `L16` | `20` |
| `VOICE_PRIOR_DILATIONS` | `L17` | `(1, 2, 4, 8, 16, 32)` |
| `_MAX_OVERLAP_LOOK` | `L18` | `24` |
| `_VOICE_WEIGHT_CACHE` | `L45` | `{}` |

#### Classes & Complete Data Contracts

##### `VoiceTcnBlockWeights` (`L22`)

| Field | Type | Default |
|---|---|---|
| `dilation` | `int` | `-` |
| `dwW0` | `np.ndarray` | `-` |
| `dwW1` | `np.ndarray` | `-` |
| `dwW2` | `np.ndarray` | `-` |
| `dwBias` | `np.ndarray` | `-` |
| `pwWeightT` | `np.ndarray` | `-` |
| `pwBias` | `np.ndarray` | `-` |

##### `DilatedTcnVoiceWeights` (`L33`)

| Field | Type | Default |
|---|---|---|
| `stemWeightT` | `np.ndarray` | `-` |
| `stemBias` | `np.ndarray` | `-` |
| `blocks` | `tuple[VoiceTcnBlockWeights, ...]` | `-` |
| `splitHeadWeightT` | `np.ndarray` | `-` |
| `splitHeadBias` | `np.ndarray` | `-` |
| `v2HeadWeightT` | `np.ndarray` | `-` |
| `v2HeadBias` | `np.ndarray` | `-` |
| `splitTemperature` | `float` | `-` |
| `v2Temperature` | `float` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_overlapAndRestrikeFeatures` | internal | `L48` | `3` | `(p, on, off, spbArr) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np...` | - |
| `_clusterNoteStats` | internal | `L75` | `5` | `(p, on, dur, effChordWindow) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.nda...` | - |
| `computeNoteLocalSpbs` | **public** | `L101` | `8` | `(notes, beatTimesSec, tempoBpm) -> np.ndarray` | - |
| `extractVoiceNoteFeatures` | **public** | `L116` | `8` | `(notes, effChordWindow, localSpb, localSpbs) -> np.ndarray` | Extract 20 overlap, register, duration-ratio, and melodic-continuity features `[N, 20]` (float32). |
| `_forwardVoiceTcn` | internal | `L152` | `3` | `(feats, w) -> tuple[np.ndarray, np.ndarray]` | - |
| `_requireTensor` | internal | `L177` | `4` | `(archive, key, expectedNdim) -> np.ndarray` | - |
| `_loadVoiceBlocks` | internal | `L186` | `2` | `(archive, dilations) -> tuple[VoiceTcnBlockWeights, ...]` | - |
| `_readPosScalar` | internal | `L199` | `4` | `(archive, key, defaultVal) -> float` | - |
| `loadNeuralVoicePrior` | **public** | `L206` | `8` | `(modelPath) -> DilatedTcnVoiceWeights \| None` | Load cached folded-BN Voice Allocation TCN `.npz` weights; return None if absent, fail loud on corruption. |
| `predictVoiceAllocationProbs` | **public** | `L237` | `4` | `(notes, effChordWindow, localSpb, *, weights, modelPath, localSpbs) -> tuple[np.ndarray, np....` | Return calibrated `(P(split_v1_v2)[N], P(voice_2_member)[N])` in `[0, 1]` or None when absent. |
| `resolveNeuralSplitTier` | **public** | `L255` | `9` | `(voicePriors, startIdx, clLen, localSpb) -> tuple[float, float]` | Return bounded `(minDiff, minRatio)` duration split thresholds modulated by `E-H5` (default `(0.50, 2.5)`). |
| `resolveNeuralCounterpointFlags` | **public** | `L271` | `5` | `(voicePriors, startIdx, clLen) -> tuple[bool, bool]` | Return bounded `(boostLhCounterpoint, vetoFalseCounterpoint)` flags from `E-H5`. |

### `engine/calibration/VoiceAllocator.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LH_TOKEN_RE` | `L23` | `re.compile('[^a-z0-9]+')` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_clusterChordOnsets` | internal | `L26` | `1` | `(instNotes, chordWindowSec) -> list[list[NoteEvent]]` | Group simultaneous or near-simultaneous onsets into chord clusters via `ChordClusterSSOT`. |
| `_partitionCluster` | internal | `L36` | `3` | `(cluster, primaryIdx) -> tuple[list[NoteEvent], list[NoteEvent]]` | - |
| `_collectContiguousSustainedIndices` | internal | `L44` | `4` | `(cluster, orderedIndices, refDur, minDiff, minRatio) -> set[int]` | Collect a contiguous prefix of indices whose duration exceeds `refDur` by >= `minDiff` and >= `minRatio`x. |
| `_clusterOrnamentIds` | internal | `L58` | `3` | `(cluster) -> set[str]` | - |
| `_splitClusterPedalNotes` | internal | `L62` | `10` | `(cluster, minDiff, minRatio) -> tuple[list[NoteEvent], list[NoteEvent]] \| None` | Detect a simultaneous/rolled cluster mixing two distinct duration tiers without splitting shared ornaments. |
| `_localSpbAt` | internal | `L88` | `6` | `(tSec, beatTimesSec, tempoBpm) -> float \| None` | - |
| `_isTrueCounterpointEntry` | internal | `L102` | `5` | `(cOnset, cMaxPitch, v1Onset, v1Offset, v1MinPitch, localSpb) -> bool` | Return True when Voice 1 holds a genuinely long sustained note while an independent inner/bass voice moves. |
| `_isLeftHandStaff` | internal | `L130` | `10` | `(instrumentId) -> bool` | - |
| `_resolveEffectiveChordWindow` | internal | `L139` | `6` | `(chordWindowSec, tempoBpm) -> float` | - |
| `_pianoLhPedalHasMovingUpperVoice` | internal | `L150` | `12` | `(clusters, cIdx, pedalNotes, tempoBpm) -> bool` | Split a left-hand pedal into Voice 2 when it holds under >= 2 moving upper attacks (Waltz 3/4 & 4/4). |
| `_pianoLhUpperHasMovingLowerVoice` | internal | `L178` | `13` | `(clusters, cIdx, upperNotes, tempoBpm) -> bool` | Split a left-hand upper held note only when >= 2 independent lower attacks move beneath it. |
| `_appendClusterVoice` | internal | `L204` | `2` | `(assigned, notes, voice) -> None` | - |
| `_updateV1State` | internal | `L209` | `3` | `(cOnset, cOffset, cMinPitch, v1Onset, v1Offset, v1MinPitch) -> tuple[float, float, int]` | Update Voice 1 envelope without letting a shorter overlapping note clobber a held v1Offset. |
| `_clusterBounds` | internal | `L226` | `5` | `(notes) -> tuple[float, float, int, int]` | Return (meanOnset, maxOffset >= meanOnset+0.03, minPitch, maxPitch) for a non-empty note group. |
| `_validateTimingParams` | internal | `L235` | `5` | `(chordWindowSec, overlapToleranceSec) -> None` | - |
| `_hasPitchRestrikeBeforeEnd` | internal | `L242` | `7` | `(clusters, cIdx, heldNotes) -> bool` | - |
| `_rhPedalHasMovingUpperVoice` | internal | `L256` | `7` | `(clusters, cIdx, lowerCand) -> bool` | - |
| `_canSplitRhCluster` | internal | `L273` | `9` | `(clusters, cIdx, upperCand, lowerCand, maxUpperDur, maxLowerDur, tempoBpm) -> bool` | - |
| `_canSplitCluster` | internal | `L288` | `11` | `(clusters, cIdx, pedalSplit, instrumentId, v2Offset, overlapToleranceSec, tempoBpm) -> tuple...` | - |
| `_partitionAdvisoryNotes` | internal | `L313` | `5` | `(instNotes) -> tuple[list[NoteEvent], list[NoteEvent]]` | - |
| `_buildBarSpansFromBeats` | internal | `L326` | `11` | `(beatTimesSec, beatsPerBar, barBounds, tempoBpm) -> list[tuple[float, float]]` | - |
| `_barHasPrimaryVoice` | internal | `L350` | `5` | `(assigned, b0, b1) -> bool` | - |
| `_collectBarV2PromotionIndices` | internal | `L354` | `5` | `(assigned, b0, b1) -> set[int]` | - |
| `_promoteVoicesToPrimary` | internal | `L358` | `6` | `(assigned, indices) -> list[NoteEvent]` | - |
| `_ensureNonEmptyPrimaryVoice` | internal | `L364` | `11` | `(assigned, beatTimesSec, beatsPerBar, barBounds, tempoBpm) -> list[NoteEvent]` | - |
| `_resolveLockedOrnamentVoice` | internal | `L381` | `3` | `(cluster, ornamentVoice) -> int \| None` | - |
| `_recordOrnamentVoices` | internal | `L388` | `4` | `(ornamentVoice, notes, voice, overwrite) -> None` | - |
| `_isNeuralTailCont` | internal | `L394` | `5` | `(cOnset, cMaxPitch, v1Onset, v1Offset, v1MinPitch, v2OpenedForV1, localSpb) -> bool` | - |
| `_selectUnsplitClusterVoice` | internal | `L404` | `13` | `(clusters, cIdx, cluster, cOnset, cMaxPitch, lockedVoice, isLhStaff, v2Offset, overlapTolera...` | - |
| `_assignValidatedInstrumentVoices` | internal | `L425` | `12` | `(instNotes, effChordWindow, instrumentId, overlapToleranceSec, tempoBpm, beatTimesSec, beats...` | Core single-instrument voice allocator assuming timing params are pre-validated. |
| `_assignInstrumentVoices` | internal | `L503` | `1` | `(instNotes, chordWindowSec, instrumentId, overlapToleranceSec, tempoBpm, beatTimesSec, beats...` | Assign Voice 1 / Voice 2 across sorted clusters of a single instrument without in-place mutation. |
| `assignDuplicateTailVoices` | **public** | `L518` | `6` | `(notes, store, presetName, overlapToleranceSec, chordWindowSec, tempoBpm, beatTimesSec, beat...` | Tempo-aware, chord-preserving Voice 1 / Voice 2 splitter returning notes in chronological order. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [11. DeTailStore & Multi-Dynamic Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) | Next: [13. Silence Segmentation & Meter Tempo](13-Silence-Segmentation-And-Meter-Tempo.md)
