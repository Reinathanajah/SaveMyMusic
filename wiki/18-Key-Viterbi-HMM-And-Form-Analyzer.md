# 18. 24-State Key Viterbi HMM & Structural Form Analyzer

> Overtone-debiased key detection, per-bar modulation tracking (`KeyDetector.py`), and concert barlines/8va/fermata (`FormAnalyzer.py`).

## Global Key & Local 24-State Modulation HMM (`KeyDetector.py`)

Acoustic chromagrams often misclassify minor keys as their dominant or relative major due to strong 3rd-harmonic overtones (`+7` semitones). `engine/structure/KeyDetector.py` provides three complementary estimators:

1. **`detectKey`**: Audio-domain Krumhansl-Schmuckler chromagram correlation for Stage 1 audio-only segmentation.
2. **`detectKeyFromNotes`**: Symbolic key estimation weighted by note duration, bass-register prominence (`midiPitch <= 55`), and final-cadence tonic weighting (accurately identifying A minor on Chopin *Winter Wind* and B minor on Grieg *Hall of the Mountain King*).
3. **`detectLocalBarKeysViterbi`**: 24-state Hidden Markov Model (`12 major + 12 minor` keys) across measures with Circle-of-Fifths transition probabilities, fused with the pure-NumPy **`NeuralKeyPrior` Edge Head** (`engine/structure/NeuralKeyPrior.py`, `data/models/edge_heads/key_mod_tcn_v1.safetensors`, `108.1 KB`, `28,505` params, `hid=64`, `dilations=(1, 2, 4, 8, 16)`) providing per-bar key posteriors `keyProbs[M, 24]` and modulation boundary probabilities `modProbs[M]` (`[M, 52]` bar chroma/bass/shift + 24D Temperley/KS template features), gated by normalized **Shannon confidence** $c_t = \operatorname{clip}(1 - H(p_t)/\ln 24, 0, 1)$ (`_neuralPosteriorConfidence`). Local per-bar key signatures drive key-aware enharmonic accidental spelling in `NoteXMLBuilder.py` & `HarmonicPitchSpeller.py`.

## Structural Form & Octave Shift Engraving (`FormAnalyzer.py`)

`engine/structure/FormAnalyzer.py` scans the assembled `CandidateNoteGraph` to emit concert-grade urtext engraving markers:
- **Double Barlines & Final Barline**: Placed at major tempo/key/section boundaries and the closing cadence.
- **Fermatas**: Detected on sustained held cadence notes preceding tempo cliffs or piece endings.
- **Auto `8va` / `8vb` Octave Shifts (`detectOctaveShifts`)**: Identifies sustained extreme-register runs (`>= 5` consecutive notes above `C6` for treble `8va` or below `E2` for bass `8vb`) to keep ledger lines readable without altering sounding MIDI pitch.

## Mathematical Formulations & Key Viterbi HMM + Track-2 `T3` `KeyModPrior v2` + Form Analysis

`KeyDetector.py` extracts **12-bin pitch-class profiles** `x_m` per measure and computes **Temperley / Krumhansl-Schmuckler Pearson correlations** against all `24` major/minor templates `mu_k`, decoded through a **24-state Viterbi HMM** penalizing modulations by circle-of-fifths distance `d_5(k_{m-1}, k_m)`:

$$
\rho(x_m, \mu_k) = \frac{(x_m - \bar{x}_m)^\top (\mu_k - \bar{\mu}_k)}{\|x_m - \bar{x}_m\|_2 \, \|\mu_k - \bar{\mu}_k\|_2}, \qquad \log A(k_{m-1} \to k_m) = -\lambda_{\text{mod}} \cdot d_5(k_{m-1}, k_m)
$$

- **Track-2 `T3` `KeyModPrior v2` Folded-BN Dilated-TCN (`NeuralKeyPrior.py`, `28,505` params, `77.21%` Val)**: Processes `[M, 52]` per-bar features (`12` chroma + `12` bass + active mask + Shannon entropy + `2` adjacent cosine changes + `24` KS template correlations) across `5` depthwise-separable dilated blocks `d in (1, 2, 4, 8, 16)` in zero-alloc pure NumPy, producing temperature-scaled key & modulation posteriors gated by normalized Shannon confidence `c_t`:

$$
z^{(l)}_t = \operatorname{ReLU}\!\big(w_0^{(l)} \odot h^{(l-1)}_{t-d_l} + w_1^{(l)} \odot h^{(l-1)}_t + w_2^{(l)} \odot h^{(l-1)}_{t+d_l} + b_{\text{dw}}^{(l)}\big), \qquad h^{(l)} = h^{(l-1)} + z^{(l)} W_{\text{pw}}^{(l)\top} + b_{\text{pw}}^{(l)}
$$

$$
p_t = \operatorname{softmax}\!\left(\frac{\ell_t}{T_{\text{key}}}\right), \qquad c_t = \operatorname{clip}\!\left(1 - \frac{H(p_t)}{\ln 24},\, 0,\, 1\right), \qquad \Delta\psi_{\text{NN}}(t, k) = \operatorname{clip}\!\big(c_t \cdot \lambda_{\text{loc}} \ln p_{t,k},\; -1.2,\; +2.4\big)
$$

- **Relative Fermata Ratio & Self-Similarity Form Matrix (`FormAnalyzer.py`, `P4D-18`, `R13`)**: Replaces static `1.20 s` thresholds with tempo-invariant relative elongation `lastDt / localMedDt >= 1.65`, and persists `float32` `barFeats16` + cosine SSM `S_{i,j} = f_i^T f_j / (||f_i|| ||f_j|| + eps)` to `StateTensor.motifLedger`.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 1.5: Structure & Meter**
- **Owned Tree Nodes**: `3` module(s) (`FormAnalyzer.py, KeyDetector.py, NeuralKeyPrior.py`)
- **Graphify Community Membership**: `Community 75`, `Community 109`, `Community 138`
- **Live AST Footprint**: `66` Graphify symbol nodes, `630` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_structure___init___py["__init__.py (8)"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (6)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (4)"]
    UP_engine_coupled_UrtextTrackBuilder_py["UrtextTrackBuilder.py (3)"]
    UP_engine_dna_ScoreParsers_py["ScoreParsers.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_structure_FormAnalyzer_py["FormAnalyzer.py"]
    OW_engine_structure_KeyDetector_py["KeyDetector.py"]
    OW_engine_structure_NeuralKeyPrior_py["NeuralKeyPrior.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (52)"]
    DN_engine_structure_BarGridSSOT_py["BarGridSSOT.py (12)"]
    DN_engine_structure_BeatTracker_py["BeatTracker.py (7)"]
    DN_engine_coupled_StateTensor_py["StateTensor.py (6)"]
    DN_engine_conductor_ChordClusterSSOT_py["ChordClusterSSOT.py (3)"]
    DN_engine_structure_MeterTempo_py["MeterTempo.py (3)"]
  end
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_structure_FormAnalyzer_py
  UP_engine_coupled_UrtextTrackBuilder_py --> OW_engine_structure_FormAnalyzer_py
  UP_engine_structure___init___py --> OW_engine_structure_FormAnalyzer_py
  OW_engine_structure_FormAnalyzer_py --> DN_engine_Schema_py
  OW_engine_structure_FormAnalyzer_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_structure_FormAnalyzer_py --> DN_engine_coupled_StateTensor_py
  OW_engine_structure_FormAnalyzer_py --> DN_engine_structure_BeatTracker_py
  OW_engine_structure_FormAnalyzer_py --> DN_engine_conductor_ChordClusterSSOT_py
  UP_engine_structure___init___py --> OW_engine_structure_KeyDetector_py
  UP_engine_PipelineFrontend_py --> OW_engine_structure_KeyDetector_py
  UP_engine_dna_ScoreParsers_py --> OW_engine_structure_KeyDetector_py
  OW_engine_structure_KeyDetector_py --> DN_engine_Schema_py
  OW_engine_structure_KeyDetector_py --> DN_engine_structure_MeterTempo_py
  OW_engine_structure_KeyDetector_py --> DN_engine_structure_BeatTracker_py
  OW_engine_structure_KeyDetector_py --> OW_engine_structure_NeuralKeyPrior_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/structure/__init__.py` | `8` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |
| `engine/coupled/CoupledGraphRunner.py` | `6` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/PipelineFrontend.py` | `4` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/dna/ScoreParsers.py` | `3` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `52` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/structure/BarGridSSOT.py` | `12` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/structure/BeatTracker.py` | `7` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/coupled/StateTensor.py` | `6` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/conductor/ChordClusterSSOT.py` | `3` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/structure/MeterTempo.py` | `3` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |
| `engine/Config.py` | `1` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_form_analyzer_unit.py` | `24` |
| `tests/test_key_detector_unit.py` | `13` |
| `tests/test_blok3_edge_neural_heads.py` | `12` |
| `tests/test_cp4d_w5_harmony_engraving_biomechanics.py` | `5` |
| `tests/test_cpu_trainer_bugfixes.py` | `5` |
| `tests/test_w4d2_03_bargrid_structure_and_frontend.py` | `4` |
| `tests/test_cp5_1_cpu_polish.py` | `3` |
| `tests/test_pre_t5b_blok1_blok2.py` | `3` |
| `tests/test_s07_taxonomy_motif_graph_populis.py` | `3` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `3` |
| `tests/test_s09_urtext_dual_output.py` | `3` |
| `tests/test_s12_coupled_graph_runner.py` | `3` |
| `tests/test_sprint7_hand_articulation_populis_key.py` | `3` |
| `tests/test_structure.py` | `3` |
| `tests/test_w4d_core_remediation.py` | `3` |
| `tests/test_wave1_t1_t4_bugfixes.py` | `3` |
| `tests/test_bar_grid_ssot.py` | `2` |
| `tests/test_meter_tempo_map_unit.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/structure/FormAnalyzer.py` | `engine.structure.FormAnalyzer` | `520` | `15` | `C75` | `326` | `6` | `0` | `2` / `31` |
| `engine/structure/KeyDetector.py` | `engine.structure.KeyDetector` | `513` | `15` | `C109` | `208` | `8` | `0` | `3` / `16` |
| `engine/structure/NeuralKeyPrior.py` | `engine.structure.NeuralKeyPrior` | `281` | `12` | `C138` | `96` | `12` | `2` | `3` / `6` |

### `engine/structure/FormAnalyzer.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_OCTAVE_DOWN_BASS_IDS` | `L13` | `frozenset({'contrabass', 'double_bass', 'contrabassoon'})` |
| `_EXTREME_8VA_TRIGGER_MIDI` | `L14` | `95` |
| `_SUPER_EXTREME_8VA_MIDI` | `L15` | `96` |
| `_EXTREME_8VB_TRIGGER_MIDI` | `L16` | `27` |
| `_FERMATA_REL_RATIO` | `L17` | `1.65` |
| `_CLUSTER_ONSET` | `L143` | `itemgetter(0)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_safeMeterAndTempo` | internal | `L20` | `7` | `(graph) -> tuple[int, int, float]` | - |
| `_estimateTotalMeasures` | internal | `L27` | `10` | `(graph) -> int` | - |
| `_measureIndexForSec` | internal | `L42` | `6` | `(timeSec, graph, totalMeasures) -> int` | - |
| `_buildBarChromaRhythmFeatures` | internal | `L53` | `15` | `(graph, totalMeasures) -> np.ndarray` | Build L2-normalized 16D feature vector per measure: 12D pitch-class chroma + balanced 4D density/register. |
| `_secToBeat` | internal | `L89` | `2` | `(tSec, graph, spb) -> float` | - |
| `_beatSpan` | internal | `L93` | `2` | `(t0, t1, graph, spb) -> float` | - |
| `_clusterInstrumentNotes` | internal | `L99` | `5` | `(notes, localSpb) -> list[tuple[float, float, int, int]]` | - |
| `_beatToSec` | internal | `L109` | `12` | `(beatIdx, graph, spb) -> float` | - |
| `_snapOctaveEndpoints` | internal | `L128` | `5` | `(sT, eT, lastPeakT, graph, spb) -> tuple[float, float]` | - |
| `_isClusterUnsafe` | internal | `L139` | `2` | `(c, isHigh, minSafeHigh, maxSafeLow) -> bool` | - |
| `_clustersInWindow` | internal | `L146` | `1` | `(clusters, sT, eT) -> list[tuple[float, float, int, int]]` | - |
| `_safeInnerRange` | internal | `L152` | `7` | `(badMask) -> tuple[int, int] \| None` | - |
| `_trimUnsafeOctaveEndpoints` | internal | `L161` | `12` | `(clusters, sT, eT, isHigh, graph, spb, minSafeHigh, maxSafeLow) -> tuple[float, float] \| None` | - |
| `_flushOctaveRun` | internal | `L189` | `11` | `(shifts, clusters, runStart, endIdx, runHasPeak, runCount, lastPeakIdx, instId, shiftType, t...` | - |
| `_scanOctaveShiftRuns` | internal | `L212` | `9` | `(clusters, instId, shiftType, triggerMidi, sustainMidi, isHigh, minNotes, minBeats, graph, s...` | - |
| `_gapIsSafeForOctaveMerge` | internal | `L236` | `7` | `(clusters, t0, t1, isHigh, minSafeHigh, maxSafeLow) -> bool` | - |
| `_mergeOctaveShifts` | internal | `L247` | `8` | `(shifts, graph, spb, clustersByInst, minSafeHigh, maxSafeLow) -> list[OctaveShiftEvent]` | - |
| `_resolveOctaveStaffIds` | internal | `L268` | `7` | `(preset) -> tuple[set[str], set[str]]` | - |
| `_groupRealNotesByInstrument` | internal | `L274` | `4` | `(notes) -> dict[str, list]` | - |
| `_beatWindowsForGraph` | internal | `L282` | `7` | `(graph, spb, clusters) -> list[tuple[float, float]]` | - |
| `_hasCoveringOctaveShift` | internal | `L293` | `5` | `(existing, instId, shiftType, bS, bE) -> bool` | - |
| `_scanExtremeSingleBeat8va` | internal | `L302` | `11` | `(clusters, instId, existing, graph, spb, effMinSafeHigh) -> list[OctaveShiftEvent]` | - |
| `_scanExtremeSingleBeat8vb` | internal | `L323` | `9` | `(clusters, instId, existing, graph, spb, effMaxSafeLow) -> list[OctaveShiftEvent]` | - |
| `detectOctaveShifts` | **public** | `L340` | `7` | `(graph, preset, highTriggerMidi, highSustainMidi, lowTriggerMidi, lowSustainMidi, minNotes,...` | Detect publication-grade 8va/8vb spans plus 1-beat extreme-ledger (>=95 / <=27) tiers. |
| `_addFormMarker` | internal | `L369` | `2` | `(markers, seenKeys, totalMeasures, mNum, mType, label, placement) -> None` | - |
| `_localPrevBeatMedian` | internal | `L380` | `6` | `(bts, bStart, bEnd, excludePenultimate) -> float \| None` | - |
| `_hasPreTransitionFermata` | internal | `L387` | `6` | `(graph, prevM, beatsPerBar) -> bool` | - |
| `_countBarAttackClusters` | internal | `L401` | `3` | `(realOnsets, t0, t1, localSpb) -> int` | - |
| `_detectInteriorPhraseFermatas` | internal | `L408` | `13` | `(graph, beatsPerBar, markers, seenKeys, totalMeasures) -> None` | - |
| `_detectTempoBoundaryMarkers` | internal | `L432` | `6` | `(graph, markers, seenKeys, totalMeasures) -> None` | - |
| `_detectSsmRepeatMarkers` | internal | `L448` | `9` | `(ssm, totalMeasures, markers, seenKeys) -> None` | - |
| `_detectOrchestralRehearsalMarkers` | internal | `L471` | `11` | `(ssm, totalMeasures, markers, seenKeys) -> None` | - |
| `analyzeMusicalForm` | **public** | `L494` | `9` | `(graph, preset, stateTensor, emitPlaybackRepeats) -> tuple[list[FormMarkerEvent], list[Octav...` | Unit 1F Form Analyzer: double/final barlines, relative fermatas, optional SSM repeats, rehearsal marks, and 8va/8vb. |

### `engine/structure/KeyDetector.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LOGGER` | `L14` | `logging.getLogger(__name__)` |
| `_KS_MAJOR` | `L18` | `np.array([5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0], dtype=np.float64)` |
| `_KS_MINOR` | `L22` | `np.array([5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0], dtype=np.float64)` |
| `_MAJOR_NAMES` | `L27` | `['C', 'Db', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']` |
| `_MINOR_NAMES` | `L28` | `['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'G#', 'A', 'Bb', 'B']` |
| `_MAJOR_FIFTHS` | `L31` | `[0, -5, 2, -3, 4, -1, 6, 1, -4, 3, -2, 5]` |
| `_MINOR_FIFTHS` | `L32` | `[-3, 4, -1, -6, 1, -4, 3, -2, 5, 0, -5, 2]` |
| `_BASS_INSTRUMENT_IDS` | `L96` | `frozenset({'piano_lh', 'cello', 'contrabass', 'double_bass', 'bassoon', 'contrabassoon', 'bass_clarinet', 'trombone', 'bass_trombone', 'tuba', 'euphonium', 'timpani'})` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_pearson` | internal | `L35` | `2` | `(a, b) -> float` | - |
| `_scorePitchClassProfile` | internal | `L44` | `12` | `(profile, bassProfile, cadencePcs, neuralStateBonus) -> tuple[str, Literal['major', 'minor']...` | - |
| `_validatePositiveInt` | internal | `L114` | `4` | `(val, name) -> int` | - |
| `_noteKeyWeight` | internal | `L120` | `7` | `(n) -> tuple[float, float]` | - |
| `_collectFinalChordPool` | internal | `L130` | `9` | `(realNotes, maxT) -> list[NoteEvent]` | - |
| `_extractFinalCadencePcs` | internal | `L140` | `9` | `(realNotes) -> list[int]` | Identify closing cadential bass pitch class by energy-weighted final chord (immune to 18s/ghost hijacks). |
| `_computeGlobalNeuralKeyBonus` | internal | `L157` | `10` | `(realNotes) -> np.ndarray \| None` | - |
| `detectKeyFromNotes` | **public** | `L185` | `9` | `(notes) -> tuple[str, Literal['major', 'minor'], int, float]` | Gate 4 Symbolic Key Detector (100% immune to acoustic 3rd-harmonic overtone fifth-shift!). |
| `_extractBassKeyFeatures` | internal | `L218` | `7` | `(mono, srInt, hopInt) -> tuple[np.ndarray \| None, list[int]]` | - |
| `detectKey` | **public** | `L254` | `7` | `(audio, sampleRate, hopLength) -> tuple[str, Literal['major', 'minor'], int, float]` | Estimate musical key via energy-weighted overtone-debiased CQT chromagram + low-register bass anchor. |
| `_buildBarChromaAndBass` | internal | `L288` | `15` | `(notes, bts, useDyn, tempoBpm, spb, bpb, nBars, downbeatBeatIndices) -> tuple[np.ndarray, np...` | - |
| `_normBarVec` | internal | `L327` | `2` | `(vec) -> np.ndarray` | - |
| `_resolveGlobalStateIdx` | internal | `L332` | `3` | `(globalFifths, globalMode) -> int` | Map any fifths value (including enharmonic +-6/+-7 Gb/Cb/C#/D#m/A#m/Abm) to exact 24-state index. |
| `_buildCircleOfFifthsTransMat` | internal | `L339` | `10` | `(states, switchPenalty) -> np.ndarray` | Build 24x24 Circle-of-Fifths transition log-penalty matrix (favors relative/parallel/5th-adjacent keys). |
| `_computeBarKeyEmissions` | internal | `L364` | `11` | `(barChroma, barBass, mI, nBars, states, templates, globalIdx, globalKeyPrior) -> np.ndarray` | - |
| `_neuralPosteriorConfidence` | internal | `L407` | `1` | `(probs) -> float` | - |
| `_viterbiDecodeBarKeys` | internal | `L413` | `14` | `(barChroma, barBass, nBars, states, templates, globalIdx, switchPenalty, globalKeyPrior) ->...` | - |
| `_resolveViterbiBarCount` | internal | `L458` | `6` | `(notes, bts, useDyn, spb, bpb, dbs) -> int` | - |
| `detectLocalBarKeysViterbi` | **public** | `L470` | `14` | `(notes, beatTimesSec, tempoBpm, beatsPerMeasure, globalFifths, globalMode, switchPenalty, gl...` | Sprint 7 (`F11`) Conservative 24-State Local Key / Modulation Viterbi HMM: |

### `engine/structure/NeuralKeyPrior.py`

> Pure-NumPy zero-alloc folded-BN Dilated-TCN bar-level key & modulation prior.

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `DEFAULT_KEY_PRIOR_MODEL_PATH` | `L13` | `DATA_DIR / 'models' / 'edge_heads' / 'key_mod_tcn_v1.safetensors'` |
| `KEY_PRIOR_FEATURE_DIM` | `L14` | `52` |
| `KEY_PRIOR_DILATIONS` | `L15` | `(1, 2, 4, 8, 16)` |
| `KEY_PRIOR_NUM_STATES` | `L16` | `24` |
| `_LOG12` | `L17` | `math.log(12.0)` |
| `_TEMPERLEY_MAJOR` | `L18` | `np.array([5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0], dtype=np.float64)` |
| `_TEMPERLEY_MINOR` | `L22` | `np.array([5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0], dtype=np.float64)` |
| `_LEGACY_KS1982_MAJOR` | `L26` | `np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)` |
| `_LEGACY_KS1982_MINOR` | `L30` | `np.array([6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)` |
| `_KS_TEMPLATES_24_T` | `L46` | `_buildKsTemplateMatrixT(_TEMPERLEY_MAJOR, _TEMPERLEY_MINOR)` |
| `_LEGACY_KS_TEMPLATES_24_T` | `L47` | `_buildKsTemplateMatrixT(_LEGACY_KS1982_MAJOR, _LEGACY_KS1982_MINOR)` |
| `_KEY_WEIGHT_CACHE` | `L77` | `{}` |

#### Classes & Complete Data Contracts

##### `KeyTcnBlockWeights` (`L51`)

| Field | Type | Default |
|---|---|---|
| `dilation` | `int` | `-` |
| `dwW0` | `np.ndarray` | `-` |
| `dwW1` | `np.ndarray` | `-` |
| `dwW2` | `np.ndarray` | `-` |
| `dwBias` | `np.ndarray` | `-` |
| `pwWeightT` | `np.ndarray` | `-` |
| `pwBias` | `np.ndarray` | `-` |

##### `DilatedTcnKeyWeights` (`L62`)

| Field | Type | Default |
|---|---|---|
| `stemWeightT` | `np.ndarray` | `-` |
| `stemBias` | `np.ndarray` | `-` |
| `blocks` | `tuple[KeyTcnBlockWeights, ...]` | `-` |
| `keyHeadWeightT` | `np.ndarray` | `-` |
| `keyHeadBias` | `np.ndarray` | `-` |
| `modHeadWeightT` | `np.ndarray` | `-` |
| `modHeadBias` | `np.ndarray` | `-` |
| `keyTemperature` | `float` | `-` |
| `modTemperature` | `float` | `-` |
| `defaultLocalLambda` | `float` | `-` |
| `defaultGlobalLambda` | `float` | `-` |
| `profileVersion` | `str` | `'ks1982'` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_buildKsTemplateMatrixT` | internal | `L36` | `3` | `(majProf, minProf) -> np.ndarray` | - |
| `_l1NormRows` | internal | `L80` | `1` | `(mat) -> tuple[np.ndarray, np.ndarray]` | - |
| `extractBarKeyFeatures` | **public** | `L89` | `8` | `(barChroma, barBass, *, profileVersion) -> np.ndarray` | Extract 52-D key/modulation features `[M, 52]` from per-bar 12-PC chroma & bass matrices. |
| `_forwardKeyTcn` | internal | `L133` | `3` | `(feats, w) -> tuple[np.ndarray, np.ndarray]` | - |
| `_requireTensor` | internal | `L159` | `3` | `(reader, key, expectedNdim) -> np.ndarray` | - |
| `_parsePosMeta` | internal | `L166` | `3` | `(meta, key, defaultVal, minVal) -> float` | - |
| `_loadKeyBlocks` | internal | `L173` | `2` | `(reader, dilations) -> tuple[KeyTcnBlockWeights, ...]` | - |
| `loadNeuralKeyPrior` | **public** | `L194` | `12` | `(modelPath) -> DilatedTcnKeyWeights \| None` | Load cached folded-BN Key/Modulation TCN weights; return None if absent, fail loud on corruption. |
| `predictBarKeyPosteriors` | **public** | `L242` | `4` | `(barChroma, barBass, *, weights, modelPath) -> tuple[np.ndarray, np.ndarray, float, float] \...` | Return `(keyProbs[M, 24], modProbs[M], localLambda, globalLambda)` or None if weights absent. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [17. Meter, Downbeat & Cadence Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) | Next: [19. Phase-Invariant CQT & Supervised NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md)
