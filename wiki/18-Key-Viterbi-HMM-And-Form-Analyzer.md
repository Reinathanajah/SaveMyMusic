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
- **Graphify Community Membership**: `Community 23`, `Community 50`, `Community 52`, `Community 75`
- **Live AST Footprint**: `51` Graphify symbol nodes, `483` incident edges, **`0` circular imports**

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
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (50)"]
    DN_engine_structure_BarGridSSOT_py["BarGridSSOT.py (9)"]
    DN_engine_structure_BeatTracker_py["BeatTracker.py (7)"]
    DN_engine_coupled_StateTensor_py["StateTensor.py (6)"]
    DN_engine_structure_MeterTempo_py["MeterTempo.py (3)"]
  end
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_structure_FormAnalyzer_py
  UP_engine_coupled_UrtextTrackBuilder_py --> OW_engine_structure_FormAnalyzer_py
  UP_engine_structure___init___py --> OW_engine_structure_FormAnalyzer_py
  OW_engine_structure_FormAnalyzer_py --> DN_engine_Schema_py
  OW_engine_structure_FormAnalyzer_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_structure_FormAnalyzer_py --> DN_engine_coupled_StateTensor_py
  OW_engine_structure_FormAnalyzer_py --> DN_engine_structure_BeatTracker_py
  UP_engine_structure___init___py --> OW_engine_structure_KeyDetector_py
  UP_engine_PipelineFrontend_py --> OW_engine_structure_KeyDetector_py
  UP_engine_dna_ScoreParsers_py --> OW_engine_structure_KeyDetector_py
  OW_engine_structure_KeyDetector_py --> DN_engine_Schema_py
  OW_engine_structure_KeyDetector_py --> DN_engine_structure_MeterTempo_py
  OW_engine_structure_KeyDetector_py --> DN_engine_structure_BeatTracker_py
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
| `engine/Schema.py` | `50` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/structure/BarGridSSOT.py` | `9` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/structure/BeatTracker.py` | `7` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/coupled/StateTensor.py` | `6` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/structure/MeterTempo.py` | `3` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_form_analyzer_unit.py` | `24` |
| `tests/test_key_detector_unit.py` | `13` |
| `tests/test_cp4d_w5_harmony_engraving_biomechanics.py` | `5` |
| `tests/test_cp5_1_cpu_polish.py` | `3` |
| `tests/test_s07_taxonomy_motif_graph_populis.py` | `3` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `3` |
| `tests/test_s09_urtext_dual_output.py` | `3` |
| `tests/test_s12_coupled_graph_runner.py` | `3` |
| `tests/test_sprint7_hand_articulation_populis_key.py` | `3` |
| `tests/test_structure.py` | `3` |
| `tests/test_wave1_t1_t4_bugfixes.py` | `3` |
| `tests/test_bar_grid_ssot.py` | `2` |
| `tests/test_meter_tempo_map_unit.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/structure/FormAnalyzer.py` | `engine.structure.FormAnalyzer` | `513` | `15` | `C75` | `317` | `5` | `0` | `2` / `31` |
| `engine/structure/KeyDetector.py` | `engine.structure.KeyDetector` | `500` | `14` | `C23` | `176` | `8` | `0` | `3` / `16` |
| `engine/structure/NeuralKeyPrior.py` | `engine.structure.NeuralKeyPrior` | `263` | `10` | `C173` | `90` | `8` | `2` | `3` / `6` |

### `engine/structure/FormAnalyzer.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_OCTAVE_DOWN_BASS_IDS` | `L13` | `frozenset({'contrabass', 'double_bass', 'contrabassoon'})` |
| `_EXTREME_8VA_TRIGGER_MIDI` | `L14` | `95` |
| `_EXTREME_8VB_TRIGGER_MIDI` | `L15` | `26` |
| `_FERMATA_REL_RATIO` | `L16` | `1.65` |
| `_CLUSTER_ONSET` | `L147` | `itemgetter(0)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_safeMeterAndTempo` | internal | `L19` | `7` | `(graph) -> tuple[int, int, float]` | - |
| `_estimateTotalMeasures` | internal | `L26` | `10` | `(graph) -> int` | - |
| `_measureIndexForSec` | internal | `L41` | `6` | `(timeSec, graph, totalMeasures) -> int` | - |
| `_buildBarChromaRhythmFeatures` | internal | `L52` | `15` | `(graph, totalMeasures) -> np.ndarray` | Build L2-normalized 16D feature vector per measure: 12D pitch-class chroma + balanced 4D density/register. |
| `_secToBeat` | internal | `L88` | `2` | `(tSec, graph, spb) -> float` | - |
| `_beatSpan` | internal | `L92` | `2` | `(t0, t1, graph, spb) -> float` | - |
| `_clusterInstrumentNotes` | internal | `L98` | `7` | `(notes) -> list[tuple[float, float, int, int]]` | - |
| `_beatToSec` | internal | `L113` | `12` | `(beatIdx, graph, spb) -> float` | - |
| `_snapOctaveEndpoints` | internal | `L132` | `5` | `(sT, eT, lastPeakT, graph, spb) -> tuple[float, float]` | - |
| `_isClusterUnsafe` | internal | `L143` | `2` | `(c, isHigh, minSafeHigh, maxSafeLow) -> bool` | - |
| `_clustersInWindow` | internal | `L150` | `1` | `(clusters, sT, eT) -> list[tuple[float, float, int, int]]` | - |
| `_safeInnerRange` | internal | `L156` | `7` | `(badMask) -> tuple[int, int] \| None` | - |
| `_trimUnsafeOctaveEndpoints` | internal | `L165` | `12` | `(clusters, sT, eT, isHigh, graph, spb, minSafeHigh, maxSafeLow) -> tuple[float, float] \| None` | - |
| `_flushOctaveRun` | internal | `L193` | `11` | `(shifts, clusters, runStart, endIdx, runHasPeak, runCount, lastPeakIdx, instId, shiftType, t...` | - |
| `_scanOctaveShiftRuns` | internal | `L216` | `9` | `(clusters, instId, shiftType, triggerMidi, sustainMidi, isHigh, minNotes, minBeats, graph, s...` | - |
| `_gapIsSafeForOctaveMerge` | internal | `L240` | `7` | `(clusters, t0, t1, isHigh, minSafeHigh, maxSafeLow) -> bool` | - |
| `_mergeOctaveShifts` | internal | `L251` | `8` | `(shifts, graph, spb, clustersByInst, minSafeHigh, maxSafeLow) -> list[OctaveShiftEvent]` | - |
| `_resolveOctaveStaffIds` | internal | `L272` | `7` | `(preset) -> tuple[set[str], set[str]]` | - |
| `_groupRealNotesByInstrument` | internal | `L278` | `4` | `(notes) -> dict[str, list]` | - |
| `_beatWindowsForGraph` | internal | `L286` | `7` | `(graph, spb, clusters) -> list[tuple[float, float]]` | - |
| `_hasCoveringOctaveShift` | internal | `L297` | `5` | `(existing, instId, shiftType, bS, bE) -> bool` | - |
| `_scanExtremeSingleBeat8va` | internal | `L306` | `9` | `(clusters, instId, existing, graph, spb, effMinSafeHigh) -> list[OctaveShiftEvent]` | - |
| `_scanExtremeSingleBeat8vb` | internal | `L323` | `12` | `(clusters, instId, existing, graph, spb, effMaxSafeLow) -> list[OctaveShiftEvent]` | - |
| `detectOctaveShifts` | **public** | `L342` | `7` | `(graph, preset, highTriggerMidi, highSustainMidi, lowTriggerMidi, lowSustainMidi, minNotes,...` | Detect publication-grade 8va/8vb spans plus 1-beat extreme-ledger (>=95 / <=27) tiers. |
| `_addFormMarker` | internal | `L371` | `2` | `(markers, seenKeys, totalMeasures, mNum, mType, label, placement) -> None` | - |
| `_localPrevBeatMedian` | internal | `L382` | `6` | `(bts, bStart, bEnd, excludePenultimate) -> float \| None` | - |
| `_hasPreTransitionFermata` | internal | `L389` | `4` | `(graph, prevM, beatsPerBar) -> bool` | - |
| `_countBarAttackClusters` | internal | `L398` | `6` | `(realOnsets, t0, t1) -> int` | - |
| `_detectInteriorPhraseFermatas` | internal | `L403` | `12` | `(graph, beatsPerBar, markers, seenKeys, totalMeasures) -> None` | - |
| `_detectTempoBoundaryMarkers` | internal | `L425` | `6` | `(graph, markers, seenKeys, totalMeasures) -> None` | - |
| `_detectSsmRepeatMarkers` | internal | `L441` | `9` | `(ssm, totalMeasures, markers, seenKeys) -> None` | - |
| `_detectOrchestralRehearsalMarkers` | internal | `L464` | `11` | `(ssm, totalMeasures, markers, seenKeys) -> None` | - |
| `analyzeMusicalForm` | **public** | `L487` | `9` | `(graph, preset, stateTensor, emitPlaybackRepeats) -> tuple[list[FormMarkerEvent], list[Octav...` | Unit 1F Form Analyzer: double/final barlines, relative fermatas, optional SSM repeats, rehearsal marks, and 8va/8vb. |

### `engine/structure/KeyDetector.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LOGGER` | `L13` | `logging.getLogger(__name__)` |
| `_KS_MAJOR` | `L17` | `np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)` |
| `_KS_MINOR` | `L21` | `np.array([6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.45], dtype=np.float64)` |
| `_MAJOR_NAMES` | `L26` | `['C', 'Db', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']` |
| `_MINOR_NAMES` | `L27` | `['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'G#', 'A', 'Bb', 'B']` |
| `_MAJOR_FIFTHS` | `L30` | `[0, -5, 2, -3, 4, -1, 6, 1, -4, 3, -2, 5]` |
| `_MINOR_FIFTHS` | `L31` | `[-3, 4, -1, -6, 1, -4, 3, -2, 5, 0, -5, 2]` |
| `_BASS_INSTRUMENT_IDS` | `L92` | `frozenset({'piano_lh', 'cello', 'contrabass', 'double_bass', 'bassoon', 'contrabassoon', 'bass_clarinet', 'trombone', 'bass_trombone', 'tuba', 'euphonium', 'timpani'})` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_pearson` | internal | `L34` | `2` | `(a, b) -> float` | - |
| `_scorePitchClassProfile` | internal | `L43` | `11` | `(profile, bassProfile, cadencePcs) -> tuple[str, Literal['major', 'minor'], int, float]` | - |
| `_validatePositiveInt` | internal | `L110` | `4` | `(val, name) -> int` | - |
| `_noteKeyWeight` | internal | `L116` | `7` | `(n) -> tuple[float, float]` | - |
| `_collectFinalChordPool` | internal | `L126` | `9` | `(realNotes, maxT) -> list[NoteEvent]` | - |
| `_extractFinalCadencePcs` | internal | `L136` | `9` | `(realNotes) -> list[int]` | Identify closing cadential bass pitch class by energy-weighted final chord (immune to 18s/ghost hijacks). |
| `detectKeyFromNotes` | **public** | `L153` | `9` | `(notes) -> tuple[str, Literal['major', 'minor'], int, float]` | Gate 4 Symbolic Key Detector (100% immune to acoustic 3rd-harmonic overtone fifth-shift!). |
| `_extractBassKeyFeatures` | internal | `L185` | `7` | `(mono, srInt, hopInt) -> tuple[np.ndarray \| None, list[int]]` | - |
| `detectKey` | **public** | `L221` | `7` | `(audio, sampleRate, hopLength) -> tuple[str, Literal['major', 'minor'], int, float]` | Estimate musical key via energy-weighted overtone-debiased CQT chromagram + low-register bass anchor. |
| `_buildBarChromaAndBass` | internal | `L255` | `11` | `(notes, bts, useDyn, tempoBpm, spb, bpb, nBars) -> tuple[np.ndarray, np.ndarray]` | - |
| `_normBarVec` | internal | `L287` | `2` | `(vec) -> np.ndarray` | - |
| `_resolveGlobalStateIdx` | internal | `L292` | `3` | `(globalFifths, globalMode) -> int` | Map any fifths value (including enharmonic +-6/+-7 Gb/Cb/C#/D#m/A#m/Abm) to exact 24-state index. |
| `_buildCircleOfFifthsTransMat` | internal | `L299` | `10` | `(states, switchPenalty) -> np.ndarray` | Build 24x24 Circle-of-Fifths transition log-penalty matrix (favors relative/parallel/5th-adjacent keys). |
| `_computeBarKeyEmissions` | internal | `L324` | `11` | `(barChroma, barBass, mI, nBars, states, templates, globalIdx, globalKeyPrior) -> np.ndarray` | - |
| `_computeGlobalNeuralKeyBonus` | internal | `L158` | `9` | `(realNotes) -> np.ndarray \| None` | Compute global 24-state neural key prior bonus over 2s windows (`len >= 48, span >= 8s`). |
| `_neuralPosteriorConfidence` | internal | `L400` | `1` | `(probs) -> float` | Normalized Shannon confidence $1 - H(p)/\ln 24 \in [0, 1]$ gating local neural key emissions & transition discount. |
| `_viterbiDecodeBarKeys` | internal | `L406` | `14` | `(barChroma, barBass, nBars, states, templates, globalIdx, switchPenalty, globalKeyPrior) -> list[int]` | Shannon-entropy-gated 24-state Viterbi key decoder fusing KS emissions with `NeuralKeyPrior`. |
| `detectLocalBarKeysViterbi` | **public** | `L444` | `15` | `(notes, beatTimesSec, tempoBpm, beatsPerMeasure, globalFifths, globalMode, switchPenalty, gl...` | Sprint 7 (`F11`) Conservative 24-State Local Key / Modulation Viterbi HMM with `NeuralKeyPrior` Edge Head fusion. |

### `engine/structure/NeuralKeyPrior.py`

> Pure-NumPy zero-alloc folded-BN Dilated-TCN bar-level key & modulation boundary prior (`[M, 52] -> (keyProbs[M, 24], modProbs[M])`, `val_acc = 77.21%`, `17` holdouts excluded).

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `DEFAULT_KEY_PRIOR_MODEL_PATH` | `L13` | `DATA_DIR / 'models' / 'edge_heads' / 'key_mod_tcn_v1.safetensors'` |
| `KEY_PRIOR_FEATURE_DIM` | `L14` | `52` |
| `KEY_PRIOR_DILATIONS` | `L15` | `(1, 2, 4, 8, 16)` |
| `KEY_PRIOR_NUM_STATES` | `L16` | `24` |
| `_LOG12` | `L17` | `math.log(12.0)` |
| `_KEY_WEIGHT_CACHE` | `L46` | `{}` |

#### Classes & Complete Data Contracts

##### `KeyTcnBlockWeights` (`L21`)

| Field | Type | Default |
|---|---|---|
| `dilation` | `int` | `-` |
| `dwW0` | `np.ndarray` | `-` |
| `dwW1` | `np.ndarray` | `-` |
| `dwW2` | `np.ndarray` | `-` |
| `dwBias` | `np.ndarray` | `-` |
| `pwWeightT` | `np.ndarray` | `-` |
| `pwBias` | `np.ndarray` | `-` |

##### `DilatedTcnKeyWeights` (`L32`)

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

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_l1NormRows` | internal | `L49` | `1` | `(mat) -> tuple[np.ndarray, np.ndarray]` | Row-wise L1 normalization returning `(normRows, rawRowSums)`. |
| `extractBarKeyFeatures` | **public** | `L58` | `7` | `(barChroma, barBass) -> np.ndarray` | Extract `[M, 28]` float32 bar-level chroma, bass, entropy, and delta features. |
| `_forwardKeyTcn` | internal | `L90` | `3` | `(feats, w) -> tuple[np.ndarray, np.ndarray]` | Folded-BN Dilated-TCN forward pass producing `(keyLogits[M, 24], modLogits[M])`. |
| `_requireTensor` | internal | `L116` | `3` | `(reader, key, expectedNdim) -> np.ndarray` | Fail-loud finite float32 tensor loader. |
| `_parsePosMeta` | internal | `L123` | `3` | `(meta, key, defaultVal, minVal) -> float` | Fail-loud positive metadata parser. |
| `_loadKeyBlocks` | internal | `L130` | `2` | `(reader, dilations) -> tuple[KeyTcnBlockWeights, ...]` | Load all folded depthwise/pointwise TCN blocks. |
| `loadNeuralKeyPrior` | **public** | `L151` | `11` | `(modelPath) -> DilatedTcnKeyWeights \| None` | Cached fail-loud loader for `key_mod_tcn_v1.safetensors` (`None` only if absent). |
| `predictBarKeyPosteriors` | **public** | `L197` | `4` | `(barChroma, barBass, *, weights, modelPath) -> tuple[np.ndarray, np.ndarray, float, float] \| None` | Predict calibrated `(keyProbs[M, 24], modProbs[M], localLam, globalLam)`. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [17. Meter, Downbeat & Cadence Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) | Next: [19. Phase-Invariant CQT & Supervised NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md)
