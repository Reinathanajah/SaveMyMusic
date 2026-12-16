# 18. 24-State Key Viterbi HMM & Structural Form Analyzer

> Overtone-debiased key detection, per-bar modulation tracking (`KeyDetector.py`), and concert barlines/8va/fermata (`FormAnalyzer.py`).

## Global Key & Local 24-State Modulation HMM (`KeyDetector.py`)

Acoustic chromagrams often misclassify minor keys as their dominant or relative major due to strong 3rd-harmonic overtones (`+7` semitones). `engine/structure/KeyDetector.py` provides three complementary estimators:

1. **`detectKey`**: Audio-domain Krumhansl-Schmuckler chromagram correlation for Stage 1 audio-only segmentation.
2. **`detectKeyFromNotes`**: Symbolic key estimation weighted by note duration, bass-register prominence (`midiPitch <= 55`), and final-cadence tonic weighting (accurately identifying A minor on Chopin *Winter Wind* and B minor on Grieg *Hall of the Mountain King*).
3. **`detectLocalBarKeysViterbi`**: 24-state Hidden Markov Model (`12 major + 12 minor` keys) across measures with Circle-of-Fifths transition probabilities. Local per-bar key signatures drive key-aware enharmonic accidental spelling in `NoteXMLBuilder.py` (preventing spurious `D#` vs `Eb` enharmonic clashes during Romantic modulations).

## Structural Form & Octave Shift Engraving (`FormAnalyzer.py`)

`engine/structure/FormAnalyzer.py` scans the assembled `CandidateNoteGraph` to emit concert-grade urtext engraving markers:
- **Double Barlines & Final Barline**: Placed at major tempo/key/section boundaries and the closing cadence.
- **Fermatas**: Detected on sustained held cadence notes preceding tempo cliffs or piece endings.
- **Auto `8va` / `8vb` Octave Shifts (`detectOctaveShifts`)**: Identifies sustained extreme-register runs (`>= 5` consecutive notes above `C6` for treble `8va` or below `E2` for bass `8vb`) to keep ledger lines readable without altering sounding MIDI pitch.

## Mathematical Formulations & Viterbi Key HMM + Formal Self-Similarity

`KeyDetector.py` extracts **12-bin pitch-class profiles** `x_m` per measure and computes **Krumhansl-Schmuckler Pearson correlations** against all `24` major/minor key templates `mu_k`, decoded through a **Viterbi Hidden Markov Model** penalizing modulations by **circle-of-fifths distance** `d_5(k_{m-1}, k_m)`:

$$
\rho(x_m, \mu_k) = \frac{(x_m - \bar{x}_m)^\top (\mu_k - \bar{\mu}_k)}{\|x_m - \bar{x}_m\|_2 \, \|\mu_k - \bar{\mu}_k\|_2}, \qquad \log A(k_{m-1} \to k_m) = -\lambda_{\text{mod}} \cdot d_5(k_{m-1}, k_m)
$$

- **Self-Similarity Form Matrix (`FormAnalyzer.py`, `R13`)**: Cosine similarity `S_{i,j}` across bar-level 16D chroma/rhythm descriptors reveals **binary/ternary/sonata phrase boundaries** (`A`, `B`, `A'`, `Coda`) and is persisted (`float32` `barFeats16` + `ssm`) into `StateTensor.motifLedger` under single-writer `"FormAnalyzer"` (`commitSlot("motifLedger", "FormAnalyzer", ledger)`) for downstream motif/Urtext consumers:

$$
S_{i,j} = \frac{f_i^\top f_j}{\|f_i\|_2 \, \|f_j\|_2 + \epsilon}
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 1.5: Structure & Meter**
- **Owned Tree Nodes**: `2` module(s) (`FormAnalyzer.py, KeyDetector.py`)
- **Graphify Community Membership**: `Community 9`, `Community 31`, `Community 40`, `Community 86`
- **Live AST Footprint**: `33` Graphify symbol nodes, `286` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_structure___init___py["__init__.py (8)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (4)"]
    UP_engine_coupled_UrtextTrackBuilder_py["UrtextTrackBuilder.py (3)"]
    UP_engine_dna_ScoreParsers_py["ScoreParsers.py (3)"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (2)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_structure_FormAnalyzer_py["FormAnalyzer.py"]
    OW_engine_structure_KeyDetector_py["KeyDetector.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (37)"]
    DN_engine_structure_BeatTracker_py["BeatTracker.py (8)"]
    DN_engine_coupled_StateTensor_py["StateTensor.py (6)"]
  end
  UP_engine_coupled_UrtextTrackBuilder_py --> OW_engine_structure_FormAnalyzer_py
  UP_engine_structure___init___py --> OW_engine_structure_FormAnalyzer_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_structure_FormAnalyzer_py
  OW_engine_structure_FormAnalyzer_py --> DN_engine_Schema_py
  OW_engine_structure_FormAnalyzer_py --> DN_engine_coupled_StateTensor_py
  OW_engine_structure_FormAnalyzer_py --> DN_engine_structure_BeatTracker_py
  UP_engine_structure___init___py --> OW_engine_structure_KeyDetector_py
  UP_engine_PipelineFrontend_py --> OW_engine_structure_KeyDetector_py
  UP_engine_dna_ScoreParsers_py --> OW_engine_structure_KeyDetector_py
  OW_engine_structure_KeyDetector_py --> DN_engine_Schema_py
  OW_engine_structure_KeyDetector_py --> DN_engine_structure_BeatTracker_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/structure/__init__.py` | `8` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |
| `engine/PipelineFrontend.py` | `4` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/dna/ScoreParsers.py` | `3` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/coupled/CoupledGraphRunner.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `37` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/structure/BeatTracker.py` | `8` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/coupled/StateTensor.py` | `6` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_unit1f_form_and_concert_engraving.py` | `6` |
| `tests/test_all_features_and_byok_isolated.py` | `4` |
| `tests/test_s12_coupled_graph_runner.py` | `4` |
| `tests/test_transition_step3_sphere_and_musescore_adapter.py` | `4` |
| `tests/test_gate4_piano_e2e.py` | `3` |
| `tests/test_s07_taxonomy_motif_graph_populis.py` | `3` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `3` |
| `tests/test_s09_urtext_dual_output.py` | `3` |
| `tests/test_sprint7_hand_articulation_populis_key.py` | `3` |
| `tests/test_structure.py` | `3` |
| `tests/test_unit1e_hybrid_ropetree_dna_loop.py` | `3` |
| `tests/test_gate5_neural_orchestra.py` | `2` |
| `tests/test_transition_step2_forensic_fixes.py` | `2` |
| `tests/test_transition_step4_eigen_newton_byok.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/structure/FormAnalyzer.py` | `engine.structure.FormAnalyzer` | `531` | `12` | `C40` | `190` | `0` | `0` | `2` / `21` |
| `engine/structure/KeyDetector.py` | `engine.structure.KeyDetector` | `329` | `13` | `C9` | `96` | `8` | `0` | `3` / `5` |

### `engine/structure/FormAnalyzer.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_estimateTotalMeasures` | internal | `L16` | `4` | `(graph) -> int` | - |
| `_measureIndexForSec` | internal | `L28` | `2` | `(timeSec, graph, totalMeasures) -> int` | - |
| `_buildBarChromaRhythmFeatures` | internal | `L38` | `10` | `(graph, totalMeasures) -> np.ndarray` | Build L2-normalized 16D feature vector per measure: 12D pitch-class chroma + 4D density/register. |
| `_beatSpan` | internal | `L74` | `2` | `(t0, t1, graph, spb) -> float` | - |
| `_clusterInstrumentNotes` | internal | `L82` | `7` | `(notes) -> list[tuple[float, float, int, int]]` | - |
| `_beatToSec` | internal | `L104` | `4` | `(beatIdx, graph, spb) -> float` | - |
| `_snapOctaveEndpoints` | internal | `L118` | `8` | `(sT, eT, lastPeakT, graph, spb) -> tuple[float, float]` | FIX-11: Snap 8va/8vb start & end cleanly to beat/barline boundaries (never cut mid-tuplet!). |
| `_isClusterUnsafe` | internal | `L140` | `2` | `(c, isHigh, minSafeHigh, maxSafeLow) -> bool` | - |
| `_secToBeat` | internal | `L144` | `2` | `(tSec, graph, spb) -> float` | - |
| `_clustersInWindow` | internal | `L148` | `3` | `(clusters, sT, eT) -> list[tuple[float, float, int, int]]` | - |
| `_safeInnerRange` | internal | `L156` | `7` | `(badMask) -> tuple[int, int] \| None` | - |
| `_trimUnsafeOctaveEndpoints` | internal | `L167` | `12` | `(clusters, sT, eT, isHigh, graph, spb, minSafeHigh, maxSafeLow) -> tuple[float, float] \| None` | Enforce safe pitch bounds inside snapped 8va (`minPitch >= 67`) / 8vb (`maxPitch <= 45`) spans. |
| `_flushOctaveRun` | internal | `L202` | `6` | `(shifts, clusters, runStart, endIdx, runHasPeak, runCount, lastPeakIdx, instId, shiftType, m...` | - |
| `_scanOctaveShiftRuns` | internal | `L241` | `9` | `(clusters, instId, shiftType, triggerMidi, sustainMidi, isHigh, minNotes, minBeats, graph, s...` | - |
| `_gapIsSafeForOctaveMerge` | internal | `L285` | `7` | `(clusters, t0, t1, isHigh, minSafeHigh, maxSafeLow) -> bool` | - |
| `_mergeOctaveShifts` | internal | `L302` | `8` | `(shifts, graph, spb, clustersByInst) -> list[OctaveShiftEvent]` | - |
| `detectOctaveShifts` | **public** | `L328` | `10` | `(graph, preset, highTriggerMidi, highSustainMidi, lowTriggerMidi, lowSustainMidi, minNotes,...` | Detect clean, publication-grade `8va` (treble) and `8vb` (bass) octave-shift spans so extreme virtuoso passages (e.g., Chopin Winter Wind... |
| `_addFormMarker` | internal | `L376` | `2` | `(markers, seenKeys, totalMeasures, mNum, mType, label, placement) -> None` | - |
| `_hasPreTransitionFermata` | internal | `L400` | `6` | `(graph, prevM, beatsPerBar) -> bool` | - |
| `_detectTempoBoundaryMarkers` | internal | `L418` | `6` | `(graph, markers, seenKeys, totalMeasures) -> None` | - |
| `_detectSsmRepeatMarkers` | internal | `L443` | `8` | `(ssm, totalMeasures, markers, seenKeys) -> None` | - |
| `_detectOrchestralRehearsalMarkers` | internal | `L467` | `8` | `(ssm, totalMeasures, markers, seenKeys) -> None` | - |
| `analyzeMusicalForm` | **public** | `L494` | `8` | `(graph, preset, stateTensor) -> tuple[list[FormMarkerEvent], list[OctaveShiftEvent]]` | Unit 1F Musical Form & Structural Notation Analyzer: |

### `engine/structure/KeyDetector.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LOGGER` | `L11` | `logging.getLogger(__name__)` |
| `_KS_MAJOR` | `L15` | `np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)` |
| `_KS_MINOR` | `L19` | `np.array([6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.45], dtype=np.float64)` |
| `_MAJOR_NAMES` | `L24` | `['C', 'Db', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']` |
| `_MINOR_NAMES` | `L25` | `['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'G#', 'A', 'Bb', 'B']` |
| `_MAJOR_FIFTHS` | `L28` | `[0, -5, 2, -3, 4, -1, 6, 1, -4, 3, -2, 5]` |
| `_MINOR_FIFTHS` | `L29` | `[-3, 4, -1, -6, 1, -4, 3, -2, 5, 0, -5, 2]` |
| `_BASS_INSTRUMENT_IDS` | `L173` | `{'piano_lh', 'cello', 'contrabass', 'bassoon', 'tuba'}` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_pearson` | internal | `L32` | `2` | `(a, b) -> float` | - |
| `_scorePitchClassProfile` | internal | `L41` | `10` | `(profile, bassProfile, cadencePcs) -> tuple[str, Literal['major', 'minor'], int, float]` | - |
| `detectKeyFromNotes` | **public** | `L89` | `11` | `(notes) -> tuple[str, Literal['major', 'minor'], int, float]` | Gate 4 Symbolic Key Detector (100% immune to acoustic 3rd-harmonic overtone fifth-shift!). |
| `detectKey` | **public** | `L123` | `7` | `(audio, sampleRate, hopLength) -> tuple[str, Literal['major', 'minor'], int, float]` | Estimate musical key via overtone-debiased CQT chromagram + low-register bass anchor. |
| `_buildBarChromaAndBass` | internal | `L176` | `8` | `(notes, bts, useDyn, tempoBpm, spb, bpb, nBars) -> tuple[np.ndarray, np.ndarray]` | - |
| `_computeBarKeyEmissions` | internal | `L207` | `11` | `(barChroma, barBass, mI, nBars, states, templates, globalIdx, globalKeyPrior) -> np.ndarray` | - |
| `_viterbiDecodeBarKeys` | internal | `L245` | `5` | `(barChroma, barBass, nBars, states, templates, globalIdx, switchPenalty, globalKeyPrior) ->...` | - |
| `detectLocalBarKeysViterbi` | **public** | `L280` | `13` | `(notes, beatTimesSec, tempoBpm, beatsPerMeasure, globalFifths, globalMode, switchPenalty, gl...` | Sprint 7 (`F11`) Conservative 24-State Local Key / Modulation Viterbi HMM: |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [17. Meter, Downbeat & Cadence Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) | Next: [19. Phase-Invariant CQT & Supervised NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md)
