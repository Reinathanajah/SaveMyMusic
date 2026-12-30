# 21. Piano Hand Splitter (Beam-Viterbi DP + `PianoHandPrior v2.1`)

> Anatomical two-hand separation combining exact biomechanical Viterbi DP (`PianoHandSplitter.py`, `HandAnatomyCosts.py`) with the pure-NumPy dilated-TCN `PianoHandPrior v2.1` edge head (`NeuralHandPrior.py`).

## Three-Module Ergonomic + Neural Architecture

1. **`engine/spectral/HandAnatomyCosts.py`**: Evaluates exact ergonomic hand-span costs, voice-leading leaps, register crossover penalties, two-hand middle-register streaming parity (`P4D-19`), and initial velocity-to-dynamic mapping.
2. **`engine/spectral/NeuralHandPrior.py` (Track-2 `T2` Edge Head)**: Runs pure-NumPy folded-BN Dilated-TCN `PianoHandPrior v2.1` (`34,497` params, `130 KB`, `24D` cluster/polyphony/phrase/register features, `dilations=(1,2,4,8,16,32,64)`, `94.86%` Aug/Duet Val) gated by Jeffreys Bayes Factor (`ln 3`) and clamped to `[0.02, 0.98]`.
3. **`engine/spectral/PianoHandSplitter.py`**: Runs Beam-Viterbi DP fusing `HandAnatomyCosts`, `NeuralHandPrior` unary log-priors, `OrchestrationPrior` (`R3`), `_intraChordReleaseDivCost`, and `_sustainedNeuralLhEntryMask` (curing empty-LH high-treble codas without introducing single-note dip swaps).

## Mathematical Formulations & Biomechanical Viterbi DP + Track-2 `T2` `PianoHandPrior v2.1`

`PianoHandSplitter.py` and `HandAnatomyCosts.py` assign every piano note `n_i` (`midiPitch = p_i`, `onsetSec = t_i`) to `hand in {LH, RH}` by minimizing **biomechanical stretch**, **register crossover**, **streaming parity**, and **calibrated neural log-prior costs** via Beam-Viterbi DP:

$$
J(h_{1:N}) = \sum_{i=1}^{N} \Big[ C_{\text{reg}}(p_i, h_i) + C_{\text{span}}(p_i, \mathcal{A}_{h_i}(t_i)) + C_{\text{stream}}(h_i, h_{i-1}) + \lambda_{\text{jump}} |p_i - p_{\text{prev}}(h_i)| \, e^{-\Delta t_i / \tau_h} - \lambda_{\text{NN}} \ln \tilde{p}_{\text{TCN}}(h_i \mid X) \Big]
$$

- **Two-Hand Streaming Parity Conservation (`HandAnatomyCosts.py`, `P4D-19`)**: When `rhStreaming and lhStreaming` on a 2-note cluster (`m == 2`), removes arbitrary `allP[-1] > 60` register gating so middle-register two-hand passages (`C4..G5`) stay balanced 1 note per hand; enforces `regScale >= 0.50` for `p <= 48` non-parallel octaves and removes `not rhPitches` bypass in `_fastStreamChordPenalty`.
- **Track-2 `T2` `PianoHandPrior v2.1` Folded-BN Dilated-TCN (`NeuralHandPrior.py`, `34.5K` params, `94.86%` Val)**: Processes `[N, 24]` cluster, active-polyphony, phrase-context (`+-3.0 s`), and smooth-register features across `7` dilated blocks `d in (1, 2, 4, 8, 16, 32, 64)` (`receptive field = 255` notes), clamped strictly to `[0.02, 0.98]` and gated by Jeffreys Bayes Factor `|log(p / (1 - p))| >= ln 3`:

$$
\tilde{p}_{\text{RH}}(i) = \operatorname{clip}\!\left(\sigma\!\left(\frac{\ell_i}{T_{\text{hand}}}\right),\; 0.02,\; 0.98\right), \qquad \text{active}(i) \iff \left|\ln \frac{\tilde{p}_{\text{RH}}(i)}{1 - \tilde{p}_{\text{RH}}(i)}\right| \ge \ln 3
$$

- **Sustained Neural LH-Entry Waiver (`_sustainedNeuralLhEntryMask`)**: When `>= 3` strong-LH clusters (`pRh <= 0.30`) cluster within `0.70 s` (or `8` clusters), waives the right-hand-dominant fast-stream penalty on single-note high-treble bass entries (`pRh - p >= 8`), curing empty-LH codas without causing single-note dip swaps.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 2: Spectral & Neural**
- **Owned Tree Nodes**: `3` module(s) (`HandAnatomyCosts.py, NeuralHandPrior.py, PianoHandSplitter.py`)
- **Graphify Community Membership**: `Community 38`, `Community 44`, `Community 82`, `Community 156`, `Community 196`
- **Live AST Footprint**: `69` Graphify symbol nodes, `544` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (3)"]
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
    DN_engine_conductor_ChordClusterSSOT_py["ChordClusterSSOT.py (2)"]
    DN_engine_Config_py["Config.py (1)"]
    DN_engine_coupled_DomainFusionContract_py["DomainFusionContract.py (1)"]
    DN_engine_spectral_NeuralPiano_py["NeuralPiano.py (1)"]
  end
  OW_engine_spectral_PianoHandSplitter_py --> OW_engine_spectral_HandAnatomyCosts_py
  OW_engine_spectral_HandAnatomyCosts_py --> DN_engine_ropetree_OrchestrationPrior_py
  OW_engine_spectral_PianoHandSplitter_py --> OW_engine_spectral_NeuralHandPrior_py
  OW_engine_spectral_NeuralHandPrior_py --> DN_engine_Config_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_spectral_PianoHandSplitter_py
  UP_engine_coupled_UrtextTrackBuilder_py --> OW_engine_spectral_PianoHandSplitter_py
  UP_engine_ropetree_SliceCandidateProposer_py --> OW_engine_spectral_PianoHandSplitter_py
  UP_engine_spectral_NeuralPiano_py --> OW_engine_spectral_PianoHandSplitter_py
  UP_engine_spectral_MIDISeed_py --> OW_engine_spectral_PianoHandSplitter_py
  UP_engine_spectral_NeuralOrchestraRouting_py --> OW_engine_spectral_PianoHandSplitter_py
  OW_engine_spectral_PianoHandSplitter_py --> DN_engine_Schema_py
  OW_engine_spectral_PianoHandSplitter_py --> DN_engine_conductor_ChordClusterSSOT_py
  OW_engine_spectral_PianoHandSplitter_py --> DN_engine_ropetree_OrchestrationPrior_py
  OW_engine_spectral_PianoHandSplitter_py --> DN_engine_spectral_NeuralPiano_py
  OW_engine_spectral_PianoHandSplitter_py --> DN_engine_coupled_DomainFusionContract_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/coupled/CoupledGraphRunner.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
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
| `engine/conductor/ChordClusterSSOT.py` | `2` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/Config.py` | `1` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/coupled/DomainFusionContract.py` | `1` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/spectral/NeuralPiano.py` | `1` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_piano_hand_splitter_unit.py` | `24` |
| `tests/test_t3_neural_hand_prior.py` | `21` |
| `tests/test_blok3_edge_neural_heads.py` | `17` |
| `tests/test_wave2_t2_t3_t5a_bugfixes.py` | `9` |
| `tests/test_w4d2_09_edge_heads_and_cadenza.py` | `8` |
| `tests/test_cp4d_w5_harmony_engraving_biomechanics.py` | `7` |
| `tests/test_cp5_1_cpu_polish.py` | `4` |
| `tests/test_cpu_trainer_bugfixes.py` | `4` |
| `tests/test_cp4d_6_5b_rhythm_anatomy_downbeat.py` | `3` |
| `tests/test_cp4d_w7b_dynamics_spelling_clefs_hand.py` | `3` |
| `tests/test_s09_5a_forensic_repairs.py` | `3` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |
| `tests/test_w2_chord_ssot_and_grid_cascade.py` | `3` |
| `tests/test_w4b_domain3_dna_matrix_and_kmgat.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/spectral/HandAnatomyCosts.py` | `engine.spectral.HandAnatomyCosts` | `275` | `15` | `C38` | `131` | `0` | `0` | `0` / `19` |
| `engine/spectral/NeuralHandPrior.py` | `engine.spectral.NeuralHandPrior` | `425` | `13` | `C82` | `137` | `13` | `2` | `4` / `9` |
| `engine/spectral/PianoHandSplitter.py` | `engine.spectral.PianoHandSplitter` | `542` | `15` | `C44` | `276` | `0` | `0` | `2` / `30` |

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
| `DEFAULT_HAND_PRIOR_MODEL_PATH` | `L14` | `DATA_DIR / 'models' / 'hand_split' / 'piano_tcn_v1.safetensors'` |
| `HAND_PRIOR_FEATURE_DIM` | `L15` | `24` |
| `HAND_PRIOR_DILATIONS` | `L16` | `(1, 2, 4, 8, 16, 32, 64)` |
| `HAND_PRIOR_PROB_MIN` | `L17` | `0.02` |
| `HAND_PRIOR_PROB_MAX` | `L18` | `0.98` |
| `_CLUSTER_WIN_SEC` | `L19` | `0.035` |
| `_CONTEXT_HALF_WIN_SEC` | `L20` | `0.75` |
| `_PHRASE_HALF_WIN_SEC` | `L21` | `3.0` |
| `_RHYTHM_HALF_WIN_SEC` | `L22` | `1.5` |
| `_MAX_CLUSTER_SPAN` | `L23` | `24` |
| `_MAX_POLY_LOOKBACK` | `L24` | `40` |
| `_JEFFREYS_LOG_BF_MIN` | `L25` | `math.log(3.0)` |
| `_WEIGHT_CACHE` | `L51` | `{}` |

#### Classes & Complete Data Contracts

##### `TcnBlockWeights` (`L29`)

| Field | Type | Default |
|---|---|---|
| `dilation` | `int` | `-` |
| `dwW0` | `np.ndarray` | `-` |
| `dwW1` | `np.ndarray` | `-` |
| `dwW2` | `np.ndarray` | `-` |
| `dwBias` | `np.ndarray` | `-` |
| `pwWeightT` | `np.ndarray` | `-` |
| `pwBias` | `np.ndarray` | `-` |

##### `DilatedTcnHandWeights` (`L40`)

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
| `_computeClusterFeaturesByIds` | internal | `L54` | `5` | `(p32, clusterIds) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]` | - |
| `_computeClusterFeatures` | internal | `L86` | `6` | `(pitches, onsets, clusterWindowSec, chordClusterIds) -> tuple[np.ndarray, np.ndarray, np.nda...` | - |
| `_computeActivePolyphonyFeatures` | internal | `L121` | `12` | `(pitches, onsets, offsets) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]` | Exact O(N log K) active-interval sweep tracking arbitrarily long bass pedal-points without lookback truncation. |
| `_computePhraseContextFeatures` | internal | `L163` | `1` | `(p, on, dur, dtPrev, csP, csP2) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]` | - |
| `_computeSmoothRegisterFeatures` | internal | `L192` | `1` | `(p, on, csP, csP2) -> tuple[np.ndarray, np.ndarray]` | - |
| `extractNoteHandFeatures` | **public** | `L206` | `13` | `(pitches, onsets, offsets, clusterWindowSec, featureVersion, chordClusterIds, localSpb) -> n...` | Extract 24 tempo- and key-invariant float32 features `[N, 24]` for notes sorted by `(onset, pitch)`. |
| `_forwardDilatedTcnLogits` | internal | `L275` | `3` | `(feats, weights) -> np.ndarray` | - |
| `_requireTensor` | internal | `L299` | `3` | `(reader, key, expectedNdim) -> np.ndarray` | - |
| `_loadTcnBlocks` | internal | `L306` | `2` | `(reader, dilations) -> tuple[TcnBlockWeights, ...]` | - |
| `_parsePositiveMeta` | internal | `L327` | `3` | `(meta, key, defaultVal, minVal) -> float` | - |
| `loadNeuralHandPrior` | **public** | `L334` | `9` | `(modelPath) -> DilatedTcnHandWeights \| None` | Load cached calibrated folded-BN Dilated-TCN weights; return None if absent, fail loud on corruption. |
| `predictRightHandProbs` | **public** | `L372` | `4` | `(pitches, onsets, offsets, *, weights, modelPath, clusterWindowSec, chordClusterIds, localSp...` | Return calibrated `(P(RH \\| ctx) in [0.02, 0.98], defaultLambda)` or None when model file is absent. |
| `clusterNeuralPriorCosts` | **public** | `L398` | `3` | `(clusterProbs, lam) -> np.ndarray` | Compute `[m + 1]` Jeffreys log-Bayes-factor soft-thresholded split costs `k in 0..m` in O(m) time. |

### `engine/spectral/PianoHandSplitter.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_canJoinCluster` | internal | `L35` | `12` | `(cur, n, curT0, prevT0, clusterWindowSec) -> bool` | - |
| `_clusterPianoOnsets` | internal | `L50` | `2` | `(ordered, clusterWindowSec) -> list[list['RawPianoNote']]` | Pitch-motion-aware onset clustering delegated to `ChordClusterSSOT`. |
| `_hasConcurrentOppositeTreble` | internal | `L64` | `4` | `(clusters, runIdx, clTimes, hiMax) -> bool` | - |
| `_summarizeTwoHandRunGeometry` | internal | `L76` | `3` | `(clusters, spans, runIdx) -> tuple[int, int, int, int, int, int, bool]` | - |
| `_isTrueTwoHandRun` | internal | `L93` | `14` | `(clusters, spans, runIdx, clTimes) -> bool` | Distinguish genuine two-hand wide/parallel-octave runs from single-hand triads, 6ths, and bass octaves. |
| `_nextTwoHandRunIdx` | internal | `L116` | `10` | `(clusters, cand, clTimes, j) -> int \| None` | - |
| `_isIsolatedBassOctaveUnderTreble` | internal | `L134` | `7` | `(clusters, spans, clTimes, r) -> bool` | - |
| `_fastDualVoiceMask` | internal | `L150` | `11` | `(clusters, clTimes) -> list[bool]` | True fast two-hand dual-voice run mask (wide >1-octave spans OR moving parallel-octave runs). |
| `_advanceHandState` | internal | `L174` | `7` | `(handPitches, pCenter, tLast, run, ioi, dt, tNow) -> tuple[float, float, int, float]` | Update one hand's `(center, lastT, run, ioi)` after a candidate partition. |
| `_streamFlags` | internal | `L188` | `9` | `(rLh, rRh, dtLh, dtRh, ioiLh, ioiRh) -> tuple[bool, bool, bool, bool]` | Returns `(lh_streaming, rh_streaming, lh_dominant_fast, rh_dominant_fast)`. |
| `_activeHeldBounds` | internal | `L201` | `10` | `(held, tNow) -> tuple[int, int] \| None` | - |
| `_heldSpanConflict` | internal | `L210` | `5` | `(handPitches, held, tNow) -> float` | Biomechanical held-finger stretch cost (smooth tension 7..12st, hard veto > 12st). |
| `_intraChordReleaseDivCost` | internal | `L223` | `8` | `(handPitches, handOffsets, tNow, minSpan) -> float` | Penalize sustaining an upper melody note above an early-released lower note (not octaves or bass tails). |
| `_updateHeldSpan` | internal | `L239` | `8` | `(handPitches, handOffsets, prevHeld, tNow, isPedaled) -> _HeldNotes` | - |
| `_isFreeHandCrossing` | internal | `L253` | `4` | `(own, other, oppHeld, ownPen, tNow) -> bool` | - |
| `_heldAndReleaseCost` | internal | `L257` | `3` | `(lhP, rhP, lhOffs, rhOffs, hLh, hRh, tNow, isPedaled, lhStreaming) -> tuple[float, bool, bool]` | - |
| `_shouldWaiveRhDom` | internal | `L271` | `5` | `(waiveRhDomLhEntry, rhDomFast, m, k, pRh, p0) -> bool` | - |
| `_barNodeHandPriorCosts` | internal | `L275` | `11` | `(pitches, tNow, barBounds, barNodeHandPriors) -> list[float] \| None` | - |
| `_expandBeam` | internal | `L299` | `15` | `(prevBeam, pitches, tNow, fDual, prior, offsets, prevHeld, outHeld, lhId, rhId, neuralCosts,...` | - |
| `_ioiRegime` | internal | `L338` | `3` | `(ioi) -> int` | - |
| `_heldSpanBucket` | internal | `L342` | `6` | `(held) -> int` | - |
| `_pruneBeam` | internal | `L349` | `10` | `(candidates, beamWidth, heldMap) -> list[BeamState]` | Deduplicate states by centers, runs, IOI regimes, and held-finger span buckets before pruning. |
| `_backtrackSplits` | internal | `L375` | `2` | `(trellis, nCl) -> list[int]` | - |
| `_emitSplitEvents` | internal | `L385` | `9` | `(clusters, splits, lhId, rhId, durationSec) -> list[NoteEvent]` | Emit NoteEvents cleanly (1-to-1 bijection with valid raw_notes, clamped to `durationSec`). |
| `_sustainedNeuralLhEntryMask` | internal | `L410` | `8` | `(clusters, clTimes, clProbs) -> list[bool]` | - |
| `_boundNeuralClusterCosts` | internal | `L425` | `2` | `(rawCosts, chordSize) -> np.ndarray` | - |
| `_predictOrderedRhProbs` | internal | `L432` | `7` | `(ordered, clusterWindowSec) -> tuple[np.ndarray, float] \| None` | - |
| `_computeClusterNeuralPriors` | internal | `L443` | `11` | `(ordered, clusters, clTimes, clusterWindowSec, neuralPriorWeight) -> tuple[list[np.ndarray]...` | - |
| `_isSustainPedalDown` | internal | `L461` | `3` | `(tNow, pedalIntervals) -> bool` | - |
| `_solveHandSplits` | internal | `L467` | `8` | `(ordered, clusterWindowSec, beamWidth, prior, lhId, rhId, neuralPriorWeight, pedalIntervals,...` | - |
| `reassignPianoHandsOnNotes` | **public** | `L498` | `11` | `(notes, rhId, lhId, clusterWindowSec, beamWidth, prior, neuralPriorWeight, pedalIntervals, b...` | Metadata-preserving Beam-Viterbi hand split on Track-A NoteEvents (isolates Track-B red notes & resets voice). |
| `splitPianoHandsDp` | **public** | `L525` | `2` | `(rawNotes, rhId, lhId, clusterWindowSec, beamWidth, prior, durationSec, neuralPriorWeight, p...` | Voice-Stream Continuity Beam-Viterbi Ergonomic Piano Hand Splitter. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [20. Neural Piano (Transkun V2) Frontend](20-Neural-Piano-Transkun-Frontend.md) | Next: [22. Neural Orchestra (YourMT3+ MoE)](22-Neural-Orchestra-YourMT3-Frontend.md)
