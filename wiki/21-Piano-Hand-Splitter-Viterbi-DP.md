# 21. Piano Hand Splitter (Beam-Viterbi DP)

> Anatomical two-hand separation for 88-key solo piano in `PianoHandSplitter.py`.

## Ergonomic Hand Separation Problem

A fixed split point (such as Middle C `MIDI 60`) fails catastrophically on virtuoso piano repertoire where the right hand descends into the bass clef or the left hand crosses over into treble arpeggios. `engine/spectral/PianoHandSplitter.py` solves RH/LH assignment as a **Beam-Viterbi Dynamic Program** over simultaneous onset clusters.

## Cost Model (`_handPartitionCost`)

At each onset cluster $C_t$, candidate partitions $(R_t, L_t)$ are scored against previous hand states $(R_{t-1}, L_{t-1})$ using four ergonomic and musical terms:

1. **Anatomical Span Cost**: Strongly penalizes any single hand span exceeding a comfortable 10th (`16` semitones) and forbids impossible chords exceeding `19` semitones unless forced.
2. **Voice-Leading Continuity**: Rewards smooth hand-centroid motion from $t-1 \to t$, keeping rapid arpeggio cascades (such as *Winter Wind* right-hand chromatic sextuplets) locked to one hand even when sweeping below C4.
3. **Hand-Crossing & Register Prior**: Mildly prefers `mean(R_t) >= mean(L_t)` and anchors bass octaves (`<= MIDI 48`) to `piano_lh` and high treble (`>= MIDI 76`) to `piano_rh`.
4. **Velocity & Dynamic Seeding (`_velocityToInitialDynamic`)**: Initializes per-note dynamic marks cleanly from raw Transkun velocities before GlobalController phrase shaping.

Verified in `tests/test_sprint7_hand_articulation_populis_key.py` on both synthetic RH/LH crossover cascades and real Chopin *Winter Wind* (`hand_split_accuracy > 96%`).

## Mathematical Formulations & Two-Hand Biomechanical Viterbi DP

`PianoHandSplitter.py` assigns every piano note `n_i` (`midiPitch = p_i`, `onsetSec = t_i`) to `hand in {LH, RH}` by minimizing **biomechanical stretch cost**, **register crossover penalty**, and **voice-continuity jumps** via **Viterbi dynamic programming**:

$$
J(h_{1:N}) = \sum_{i=1}^{N} \Big[ C_{\text{reg}}(p_i, h_i) + C_{\text{span}}(p_i, \mathcal{A}_{h_i}(t_i)) + \lambda_{\text{jump}} |p_i - p_{\text{prev}}(h_i)| \cdot e^{-\Delta t_i / \tau_h} \Big]
$$

- **Hand-Span Invariant**: Simultaneous notes assigned to the same hand incur steep **octave-plus stretch penalty** when `max(p) - min(p) > 14` semitones (`> 9th`), cleanly routing wide arpeggios and bass octaves to `piano_lh` and melodic figurations to `piano_rh`.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 2: Spectral & Neural**
- **Owned Tree Nodes**: `3` module(s) (`HandAnatomyCosts.py, NeuralHandPrior.py, PianoHandSplitter.py`)
- **Graphify Community Membership**: `Community 7`, `Community 44`, `Community 82`, `Community 121`
- **Live AST Footprint**: `65` Graphify symbol nodes, `498` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_coupled_UrtextTrackBuilder_py["UrtextTrackBuilder.py (3)"]
    UP_engine_ropetree_SliceCandidateProposer_py["SliceCandidateProposer.py (3)"]
    UP_engine_spectral_NeuralPiano_py["NeuralPiano.py (3)"]
    UP_engine_spectral_MIDISeed_py["MIDISeed.py (1)"]
    UP_engine_spectral_NeuralOrchestraRouting_py["NeuralOrchestraRouting.py (1)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_spectral_HandAnatomyCosts_py["HandAnatomyCosts.py"]
    OW_engine_spectral_NeuralHandPrior_py["NeuralHandPrior.py"]
    OW_engine_spectral_PianoHandSplitter_py["PianoHandSplitter.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (5)"]
    DN_engine_ropetree_OrchestrationPrior_py["OrchestrationPrior.py (4)"]
    DN_engine_spectral_NeuralPiano_py["NeuralPiano.py (2)"]
    DN_engine_Config_py["Config.py (1)"]
  end
  OW_engine_spectral_PianoHandSplitter_py --> OW_engine_spectral_HandAnatomyCosts_py
  OW_engine_spectral_HandAnatomyCosts_py --> DN_engine_ropetree_OrchestrationPrior_py
  OW_engine_spectral_PianoHandSplitter_py --> OW_engine_spectral_NeuralHandPrior_py
  OW_engine_spectral_NeuralHandPrior_py --> DN_engine_Config_py
  UP_engine_coupled_UrtextTrackBuilder_py --> OW_engine_spectral_PianoHandSplitter_py
  UP_engine_ropetree_SliceCandidateProposer_py --> OW_engine_spectral_PianoHandSplitter_py
  UP_engine_spectral_NeuralPiano_py --> OW_engine_spectral_PianoHandSplitter_py
  UP_engine_spectral_MIDISeed_py --> OW_engine_spectral_PianoHandSplitter_py
  UP_engine_spectral_NeuralOrchestraRouting_py --> OW_engine_spectral_PianoHandSplitter_py
  OW_engine_spectral_PianoHandSplitter_py --> DN_engine_Schema_py
  OW_engine_spectral_PianoHandSplitter_py --> DN_engine_ropetree_OrchestrationPrior_py
  OW_engine_spectral_PianoHandSplitter_py --> DN_engine_spectral_NeuralPiano_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/coupled/UrtextTrackBuilder.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/ropetree/SliceCandidateProposer.py` | `3` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/spectral/NeuralPiano.py` | `3` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |
| `engine/spectral/MIDISeed.py` | `1` | [23-MIDI-Seed-Fusion](23-MIDI-Seed-Fusion.md) |
| `engine/spectral/NeuralOrchestraRouting.py` | `1` | [22-Neural-Orchestra-YourMT3-Frontend](22-Neural-Orchestra-YourMT3-Frontend.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `5` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/ropetree/OrchestrationPrior.py` | `4` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/spectral/NeuralPiano.py` | `2` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |
| `engine/Config.py` | `1` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_piano_hand_splitter_unit.py` | `24` |
| `tests/test_t3_neural_hand_prior.py` | `21` |
| `tests/test_blok3_edge_neural_heads.py` | `17` |
| `tests/test_wave2_t2_t3_t5a_bugfixes.py` | `9` |
| `tests/test_cp4d_w5_harmony_engraving_biomechanics.py` | `7` |
| `tests/test_cp5_1_cpu_polish.py` | `4` |
| `tests/test_cpu_trainer_bugfixes.py` | `4` |
| `tests/test_cp4d_6_5b_rhythm_anatomy_downbeat.py` | `3` |
| `tests/test_cp4d_w7b_dynamics_spelling_clefs_hand.py` | `3` |
| `tests/test_s09_5a_forensic_repairs.py` | `3` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/spectral/HandAnatomyCosts.py` | `engine.spectral.HandAnatomyCosts` | `275` | `15` | `C44` | `131` | `0` | `0` | `0` / `19` |
| `engine/spectral/NeuralHandPrior.py` | `engine.spectral.NeuralHandPrior` | `376` | `12` | `C82` | `125` | `13` | `2` | `4` / `8` |
| `engine/spectral/PianoHandSplitter.py` | `engine.spectral.PianoHandSplitter` | `547` | `14` | `C121` | `242` | `0` | `0` | `2` / `27` |

### `engine/spectral/HandAnatomyCosts.py`

> Biomechanical piano hand anatomy & stream-continuity cost helpers for `PianoHandSplitter`.

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_velocityToInitialDynamic` | internal | `L11` | `3` | `(vel) -> str` | - |
| `_handAnatomyCost` | internal | `L18` | `7` | `(pitches) -> float` | Physical hand span limits (playable <=10th stretch, extreme >10th) and finger limits (<= 5). |
| `_leapMotionCost` | internal | `L36` | `2` | `(center, effPrev, dt, streaming) -> float` | - |
| `_leftHandCost` | internal | `L41` | `13` | `(lhPitches, hasRh, prevLh, dtLh, lhStreaming, isFastParallelOctave, rhDominantFast) -> float` | Left hand anatomy & stream-modulated register prior (resting center ~ 48 = C3). |
| `_rightHandCost` | internal | `L63` | `12` | `(rhPitches, hasLh, prevRh, dtRh, rhStreaming, isFastParallelOctave, lhDominantFast) -> float` | Right hand anatomy & stream-modulated register prior (resting center ~ 68 = G#4). |
| `_dominantStreamCost` | internal | `L86` | `6` | `(own, allPitches, prev, m, edge) -> float` | Protects an active fast motor stream: `edge` is -1 for the right hand, 0 for the left hand. |
| `_fastStreamChordPenalty` | internal | `L95` | `11` | `(lhPitches, rhPitches, lhStreaming, lhDominantFast) -> float` | - |
| `_fastRhStreamChordPenalty` | internal | `L107` | `9` | `(lhPitches, rhPitches, prevRh, rhDominantFast) -> float` | - |
| `_isOppositeStreamCloser` | internal | `L120` | `3` | `(p, ownPrev, otherPrev, otherStreaming) -> bool` | - |
| `_isSingleHandBassOctave` | internal | `L127` | `4` | `(allP, isFastParallelOctave) -> bool` | - |
| `_fastLhStreamAbsorptionPenalty` | internal | `L131` | `9` | `(lhPitches, rhPitches, prevRh, lhDominantFast) -> float` | - |
| `_isCompactSingleHandUnderDistantOpp` | internal | `L144` | `6` | `(allP, prevLh, prevRh, isFastParallelOctave) -> bool` | - |
| `_isCompactSingleHandDyad` | internal | `L156` | `12` | `(allP, prevLh, prevRh, isFastParallelOctave) -> bool` | - |
| `_streamContinuityCost` | internal | `L171` | `15` | `(lhPitches, rhPitches, prevLh, prevRh, flags, isFastParallelOctave) -> float` | Voice-Stream Continuity (protects active fast motor streams without tearing compact <=12-semitone chords). |
| `_handCrossingCost` | internal | `L200` | `9` | `(lhPitches, rhPitches, prevLh, prevRh, dtLh, dtRh) -> float` | - |
| `_dualVoiceTiebreakCost` | internal | `L211` | `11` | `(lhPitches, rhPitches, isFastParallelOctave, lhStreaming, rhStreaming) -> float` | Rapid two-hand dual-voice split vs compact single-hand chord/6th/octave tie-breaker. |
| `_safeNegLogProb` | internal | `L228` | `2` | `(val) -> float` | - |
| `_priorCost` | internal | `L233` | `9` | `(prior, priorWeight, lhPitches, rhPitches, prevLh, prevRh, dtLh, dtRh, lhId, rhId) -> float` | Empirical Bayesian OrchestrationPrior voice-leading & RH\\|LH harmonic co-occurrence. |
| `_handPartitionCost` | internal | `L253` | `4` | `(lhPitches, rhPitches, prevLh, prevRh, dtLh, dtRh, prior, priorWeight, isFastParallelOctave,...` | Voice-Stream Continuity & Ergonomic Piano Hand-Assignment Cost. |

### `engine/spectral/NeuralHandPrior.py`

> Pure-NumPy zero-alloc folded-BN Dilated-TCN piano hand-split prior inference.

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `DEFAULT_HAND_PRIOR_MODEL_PATH` | `L13` | `DATA_DIR / 'models' / 'hand_split' / 'piano_tcn_v1.safetensors'` |
| `HAND_PRIOR_FEATURE_DIM` | `L14` | `24` |
| `HAND_PRIOR_DILATIONS` | `L15` | `(1, 2, 4, 8, 16, 32, 64)` |
| `HAND_PRIOR_PROB_MIN` | `L16` | `0.02` |
| `HAND_PRIOR_PROB_MAX` | `L17` | `0.98` |
| `_CLUSTER_WIN_SEC` | `L18` | `0.035` |
| `_CONTEXT_HALF_WIN_SEC` | `L19` | `0.75` |
| `_PHRASE_HALF_WIN_SEC` | `L20` | `3.0` |
| `_RHYTHM_HALF_WIN_SEC` | `L21` | `1.5` |
| `_MAX_CLUSTER_SPAN` | `L22` | `24` |
| `_MAX_POLY_LOOKBACK` | `L23` | `40` |
| `_JEFFREYS_LOG_BF_MIN` | `L24` | `math.log(3.0)` |
| `_WEIGHT_CACHE` | `L50` | `{}` |

#### Classes & Complete Data Contracts

##### `TcnBlockWeights` (`L28`)

| Field | Type | Default |
|---|---|---|
| `dilation` | `int` | `-` |
| `dwW0` | `np.ndarray` | `-` |
| `dwW1` | `np.ndarray` | `-` |
| `dwW2` | `np.ndarray` | `-` |
| `dwBias` | `np.ndarray` | `-` |
| `pwWeightT` | `np.ndarray` | `-` |
| `pwBias` | `np.ndarray` | `-` |

##### `DilatedTcnHandWeights` (`L39`)

| Field | Type | Default |
|---|---|---|
| `stemWeightT` | `np.ndarray` | `-` |
| `stemBias` | `np.ndarray` | `-` |
| `blocks` | `tuple[TcnBlockWeights, ...]` | `-` |
| `headWeightT` | `np.ndarray` | `-` |
| `headBias` | `np.ndarray` | `-` |
| `temperature` | `float` | `-` |
| `defaultLambda` | `float` | `-` |
| `featureVersion` | `int` | `1` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_computeClusterFeatures` | internal | `L53` | `3` | `(pitches, onsets, clusterWindowSec) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,...` | - |
| `_computeActivePolyphonyFeatures` | internal | `L85` | `4` | `(pitches, onsets, offsets) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]` | - |
| `_computePhraseContextFeatures` | internal | `L120` | `1` | `(p, on, dur, dtPrev, csP, csP2) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]` | - |
| `_computeSmoothRegisterFeatures` | internal | `L149` | `1` | `(p, on, csP, csP2) -> tuple[np.ndarray, np.ndarray]` | - |
| `extractNoteHandFeatures` | **public** | `L163` | `12` | `(pitches, onsets, offsets, clusterWindowSec, featureVersion) -> np.ndarray` | Extract 24 tempo- and key-invariant float32 features `[N, 24]` for notes sorted by `(onset, pitch)`. |
| `_forwardDilatedTcnLogits` | internal | `L229` | `3` | `(feats, weights) -> np.ndarray` | - |
| `_requireTensor` | internal | `L253` | `3` | `(reader, key, expectedNdim) -> np.ndarray` | - |
| `_loadTcnBlocks` | internal | `L260` | `2` | `(reader, dilations) -> tuple[TcnBlockWeights, ...]` | - |
| `_parsePositiveMeta` | internal | `L281` | `3` | `(meta, key, defaultVal, minVal) -> float` | - |
| `loadNeuralHandPrior` | **public** | `L288` | `9` | `(modelPath) -> DilatedTcnHandWeights \| None` | Load cached calibrated folded-BN Dilated-TCN weights; return None if absent, fail loud on corruption. |
| `predictRightHandProbs` | **public** | `L326` | `4` | `(pitches, onsets, offsets, *, weights, modelPath, clusterWindowSec) -> tuple[np.ndarray, flo...` | Return calibrated `(P(RH \\| ctx) in [0.02, 0.98], defaultLambda)` or None when model file is absent. |
| `clusterNeuralPriorCosts` | **public** | `L349` | `3` | `(clusterProbs, lam) -> np.ndarray` | Compute `[m + 1]` Jeffreys log-Bayes-factor soft-thresholded split costs `k in 0..m` in O(m) time. |

### `engine/spectral/PianoHandSplitter.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_canJoinCluster` | internal | `L33` | `12` | `(cur, n, curT0, prevT0, clusterWindowSec) -> bool` | - |
| `_clusterPianoOnsets` | internal | `L48` | `6` | `(ordered, clusterWindowSec) -> list[list['RawPianoNote']]` | Pitch-motion-aware onset clustering. |
| `_hasConcurrentOppositeTreble` | internal | `L72` | `4` | `(clusters, runIdx, clTimes, hiMax) -> bool` | - |
| `_summarizeTwoHandRunGeometry` | internal | `L84` | `3` | `(clusters, spans, runIdx) -> tuple[int, int, int, int, int, int, bool]` | - |
| `_isTrueTwoHandRun` | internal | `L101` | `14` | `(clusters, spans, runIdx, clTimes) -> bool` | Distinguish genuine two-hand wide/parallel-octave runs from single-hand triads, 6ths, and bass octaves. |
| `_nextTwoHandRunIdx` | internal | `L124` | `10` | `(clusters, cand, clTimes, j) -> int \| None` | - |
| `_isIsolatedBassOctaveUnderTreble` | internal | `L142` | `7` | `(clusters, spans, clTimes, r) -> bool` | - |
| `_fastDualVoiceMask` | internal | `L158` | `11` | `(clusters, clTimes) -> list[bool]` | True fast two-hand dual-voice run mask (wide >1-octave spans OR moving parallel-octave runs). |
| `_advanceHandState` | internal | `L182` | `7` | `(handPitches, pCenter, tLast, run, ioi, dt, tNow) -> tuple[float, float, int, float]` | Update one hand's `(center, lastT, run, ioi)` after a candidate partition. |
| `_streamFlags` | internal | `L196` | `9` | `(rLh, rRh, dtLh, dtRh, ioiLh, ioiRh) -> tuple[bool, bool, bool, bool]` | Returns `(lh_streaming, rh_streaming, lh_dominant_fast, rh_dominant_fast)`. |
| `_activeHeldBounds` | internal | `L209` | `10` | `(held, tNow) -> tuple[int, int] \| None` | - |
| `_heldSpanConflict` | internal | `L218` | `5` | `(handPitches, held, tNow) -> float` | Biomechanical held-finger stretch cost (smooth tension 7..12st, hard veto > 12st). |
| `_intraChordReleaseDivCost` | internal | `L231` | `8` | `(handPitches, handOffsets, tNow, minSpan) -> float` | Penalize sustaining an upper melody note above an early-released lower note (not octaves or bass tails). |
| `_updateHeldSpan` | internal | `L247` | `8` | `(handPitches, handOffsets, prevHeld, tNow, isPedaled) -> _HeldNotes` | - |
| `_isFreeHandCrossing` | internal | `L261` | `4` | `(own, other, oppHeld, ownPen, tNow) -> bool` | - |
| `_heldAndReleaseCost` | internal | `L265` | `3` | `(lhP, rhP, lhOffs, rhOffs, hLh, hRh, tNow, isPedaled, lhStreaming) -> tuple[float, bool, bool]` | - |
| `_shouldWaiveRhDom` | internal | `L279` | `5` | `(waiveRhDomLhEntry, rhDomFast, m, k, pRh, p0) -> bool` | - |
| `_expandBeam` | internal | `L283` | `12` | `(prevBeam, pitches, tNow, fDual, prior, offsets, prevHeld, outHeld, lhId, rhId, neuralCosts,...` | - |
| `_ioiRegime` | internal | `L327` | `3` | `(ioi) -> int` | - |
| `_heldSpanBucket` | internal | `L331` | `6` | `(held) -> int` | - |
| `_pruneBeam` | internal | `L338` | `10` | `(candidates, beamWidth, heldMap) -> list[BeamState]` | Deduplicate states by centers, runs, IOI regimes, and held-finger span buckets before pruning. |
| `_backtrackSplits` | internal | `L371` | `2` | `(trellis, nCl) -> list[int]` | - |
| `_emitSplitEvents` | internal | `L381` | `9` | `(clusters, splits, lhId, rhId, durationSec) -> list[NoteEvent]` | Emit NoteEvents cleanly (1-to-1 bijection with valid raw_notes, clamped to `durationSec`). |
| `_sustainedNeuralLhEntryMask` | internal | `L416` | `8` | `(clusters, clTimes, clProbs) -> list[bool]` | - |
| `_computeClusterNeuralPriors` | internal | `L431` | `14` | `(ordered, clusters, clTimes, clusterWindowSec, neuralPriorWeight) -> tuple[list[np.ndarray]...` | - |
| `_isSustainPedalDown` | internal | `L457` | `3` | `(tNow, pedalIntervals) -> bool` | - |
| `_solveHandSplits` | internal | `L463` | `8` | `(ordered, clusterWindowSec, beamWidth, prior, lhId, rhId, neuralPriorWeight, pedalIntervals)...` | - |
| `reassignPianoHandsOnNotes` | **public** | `L499` | `11` | `(notes, rhId, lhId, clusterWindowSec, beamWidth, prior, neuralPriorWeight, pedalIntervals) -...` | Metadata-preserving Beam-Viterbi hand split on Track-A NoteEvents (isolates Track-B red notes & resets voice). |
| `splitPianoHandsDp` | **public** | `L528` | `2` | `(rawNotes, rhId, lhId, clusterWindowSec, beamWidth, prior, durationSec, neuralPriorWeight, p...` | Voice-Stream Continuity Beam-Viterbi Ergonomic Piano Hand Splitter. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [20. Neural Piano (Transkun V2) Frontend](20-Neural-Piano-Transkun-Frontend.md) | Next: [22. Neural Orchestra (YourMT3+ MoE)](22-Neural-Orchestra-YourMT3-Frontend.md)
