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
- **Owned Tree Nodes**: `1` module(s) (`PianoHandSplitter.py`)
- **Graphify Community Membership**: `Community 1`, `Community 21`
- **Live AST Footprint**: `23` Graphify symbol nodes, `139` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_spectral_NeuralPiano_py["NeuralPiano.py (6)"]
    UP_engine_spectral_NeuralOrchestraRouting_py["NeuralOrchestraRouting.py (4)"]
    UP_engine_coupled_UrtextTrackBuilder_py["UrtextTrackBuilder.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_spectral_PianoHandSplitter_py["PianoHandSplitter.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (5)"]
    DN_engine_ropetree_OrchestrationPrior_py["OrchestrationPrior.py (2)"]
    DN_engine_spectral_NeuralPiano_py["NeuralPiano.py (2)"]
  end
  UP_engine_spectral_NeuralPiano_py --> OW_engine_spectral_PianoHandSplitter_py
  UP_engine_spectral_NeuralOrchestraRouting_py --> OW_engine_spectral_PianoHandSplitter_py
  UP_engine_coupled_UrtextTrackBuilder_py --> OW_engine_spectral_PianoHandSplitter_py
  OW_engine_spectral_PianoHandSplitter_py --> DN_engine_Schema_py
  OW_engine_spectral_PianoHandSplitter_py --> DN_engine_ropetree_OrchestrationPrior_py
  OW_engine_spectral_PianoHandSplitter_py --> DN_engine_spectral_NeuralPiano_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/spectral/NeuralPiano.py` | `6` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |
| `engine/spectral/NeuralOrchestraRouting.py` | `4` | [22-Neural-Orchestra-YourMT3-Frontend](22-Neural-Orchestra-YourMT3-Frontend.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `5` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/ropetree/OrchestrationPrior.py` | `2` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/spectral/NeuralPiano.py` | `2` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_s09_5a_forensic_repairs.py` | `3` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/spectral/PianoHandSplitter.py` | `engine.spectral.PianoHandSplitter` | `488` | `13` | `C21` | `139` | `0` | `0` | `2` / `20` |

### `engine/spectral/PianoHandSplitter.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_velocityToInitialDynamic` | internal | `L17` | `6` | `(vel) -> str` | - |
| `_handAnatomyCost` | internal | `L31` | `5` | `(pitches) -> float` | Physical hand span limits (<= 12th) and finger limits (<= 5). |
| `_leftHandCost` | internal | `L46` | `13` | `(lhPitches, hasRh, prevLh, dtLh, lhStreaming, isFastParallelOctave, rhDominantFast) -> float` | Left hand anatomy & stream-modulated register prior (resting center ~ 48 = C3). |
| `_rightHandCost` | internal | `L73` | `11` | `(rhPitches, hasLh, prevRh, dtRh, rhStreaming, isFastParallelOctave, lhDominantFast) -> float` | Right hand anatomy & stream-modulated register prior (resting center ~ 68 = G#4). |
| `_dominantStreamCost` | internal | `L100` | `6` | `(own, allPitches, prev, m, edge) -> float` | Protects an active fast motor stream: `edge` is -1 for the right hand, 0 for the left hand. |
| `_fastStreamChordPenalty` | internal | `L109` | `9` | `(lhPitches, rhPitches, lhStreaming, lhDominantFast) -> float` | - |
| `_streamContinuityCost` | internal | `L124` | `8` | `(lhPitches, rhPitches, prevLh, prevRh, flags) -> float` | Voice-Stream Continuity (protects active fast motor streams on BOTH m == 1 and m >= 2!). |
| `_handCrossingCost` | internal | `L145` | `9` | `(lhPitches, rhPitches, prevLh, prevRh, dtLh, dtRh) -> float` | - |
| `_dualVoiceTiebreakCost` | internal | `L161` | `11` | `(lhPitches, rhPitches, isFastParallelOctave, lhStreaming, rhStreaming) -> float` | Rapid dual-voice run split vs compact single-hand chord tie-breaker. |
| `_priorCost` | internal | `L182` | `9` | `(prior, priorWeight, lhPitches, rhPitches, prevLh, prevRh, dtLh, dtRh) -> float` | Empirical 399-score Bayesian OrchestrationPrior voice-leading & RH\\|LH harmonic co-occurrence. |
| `_handPartitionCost` | internal | `L208` | `4` | `(lhPitches, rhPitches, prevLh, prevRh, dtLh, dtRh, prior, priorWeight, isFastParallelOctave,...` | Sprint 7 (`F15`) Voice-Stream Continuity & Ergonomic Piano Hand-Assignment Cost: |
| `_clusterPianoOnsets` | internal | `L254` | `12` | `(ordered, clusterWindowSec) -> list[list['RawPianoNote']]` | Pitch-motion-aware onset clustering. |
| `_fastDualVoiceMask` | internal | `L280` | `12` | `(clusters, clTimes) -> list[bool]` | Fast dual-voice run mask (parallel octaves/double-octaves/6ths/10ths & contrary cascades). |
| `_advanceHandState` | internal | `L298` | `7` | `(handPitches, pCenter, tLast, run, ioi, dt, tNow) -> tuple[float, float, int, float]` | Update one hand's `(center, last_t, run, ioi)` after a candidate partition. |
| `_streamFlags` | internal | `L319` | `9` | `(rLh, rRh, dtLh, dtRh, ioiLh, ioiRh) -> tuple[bool, bool, bool, bool]` | Returns `(lh_streaming, rh_streaming, lh_dominant_fast, rh_dominant_fast)`. |
| `_expandBeam` | internal | `L332` | `3` | `(prevBeam, pitches, tNow, fDual, prior) -> list[BeamState]` | - |
| `_pruneBeam` | internal | `L364` | `4` | `(candidates, beamWidth) -> list[BeamState]` | Deduplicate states by (lh_center, rh_center, stream_regime) before pruning beam. |
| `_backtrackSplits` | internal | `L380` | `2` | `(trellis, nCl) -> list[int]` | - |
| `_emitSplitEvents` | internal | `L390` | `5` | `(clusters, splits, lhId, rhId) -> list[NoteEvent]` | Emit NoteEvents cleanly (1-to-1 bijection with raw_notes, zero duplication!). |
| `_solveHandSplits` | internal | `L423` | `5` | `(ordered, clusterWindowSec, beamWidth, prior) -> tuple[list[list], list[int]]` | - |
| `reassignPianoHandsOnNotes` | **public** | `L444` | `6` | `(notes, rhId, lhId, clusterWindowSec, beamWidth, prior) -> list[NoteEvent]` | Metadata-preserving Beam-Viterbi hand split on NoteEvents (never wipes P_onset/confidence/source). |
| `splitPianoHandsDp` | **public** | `L466` | `2` | `(rawNotes, rhId, lhId, clusterWindowSec, beamWidth, prior) -> list[NoteEvent]` | Sprint 7 (`F15`) Voice-Stream Continuity Beam-Viterbi Ergonomic Piano Hand Splitter: |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [20. Neural Piano (Transkun V2) Frontend](20-Neural-Piano-Transkun-Frontend.md) | Next: [22. Neural Orchestra (YourMT3+ MoE)](22-Neural-Orchestra-YourMT3-Frontend.md)
