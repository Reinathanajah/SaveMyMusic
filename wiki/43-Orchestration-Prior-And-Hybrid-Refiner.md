# 43. Empirical Orchestration Prior & Hybrid RopeTree-DNA Loop

> Bayesian co-occurrence/voice-leading prior (`OrchestrationPrior.py`) and neural-mode hybrid RopeTree-DNA loop (`HybridRefiner.py`).

## Empirical Bayesian Orchestration Prior (`OrchestrationPrior.py`)

Acoustic NMF or neural beam search often faces ambiguous overtone ties (e.g., whether an upper partial belongs to Flute or Violin, or whether an inner chromatic tone is a genuine passing note or ghost). `OrchestrationPrior` learns lightweight Laplace-smoothed log-probability tables directly from open-source `.mid`, `.musicxml`, and `.mxl` reference scores (automatically honoring `isHeldOutPath` so blind benchmark pieces never leak into prior training):

- **Pitch Co-Occurrence Log-Prior**: Vertical harmonic interval plausibility across simultaneous voices.
- **Voice-Leading Transition Prior**: Melodic step-vs-leap log-probabilities per instrument.
- **Family Co-Occurrence Prior**: Ensemble doubling habits across `strings`, `woodwinds`, `brass`, `percussion`, `keyboard`.
- **SQLite Persistence**: Cached per `presetName` in `calibration.sqlite` (`orchestration_priors` table).

## Hybrid RopeTree-DNA Loop (`HybridRefiner.py`)

In neural modes (`solo_piano` / `neural_orchestra`), `runHybridRopetreeDnaLoop` integrates the DNA-adapted `OrchestrationPrior`, `RopeTree`, and batched MuseScore 4 / MuseSounds Core dirty-slice rendering:
1. Evaluates all bars against real audio (with Hall RT60 and unwrapped concert tuning compensation) to record 100% bar coverage in `residual_bars` and `slice_residuals`.
2. Refines only flagged dirty slices while keeping clean bars frozen, verifying monotonic CQT residual improvement via real MuseSounds Core renders.

## Mathematical Formulations & Empirical Bayesian Orchestration Prior

`OrchestrationPrior.py` and `HybridRefiner.py` score candidate polyphonic configurations using **Laplace-smoothed co-occurrence** `P(i_a, i_b)` and **voice-leading interval transition log-probabilities** learned from open MIDI/MusicXML reference scores, paired with lag-aligned Hall CQT verification (`outMs4Spectrograms`):

$$
\log P_{\text{prior}}(G) = \sum_{t} \sum_{(a,b) \in \text{sim}(t)} \log \frac{c(i_a, i_b) + \alpha}{N_{\text{pairs}} + \alpha |\mathcal{I}|^2} + \sum_{i, k} \log P_{\text{VL}}(\Delta p_{i,k})
$$

- **Acoustic & DNA Anchoring**: Prior log-probabilities act strictly as a bounded tie-breaker modulated by DNA `effectiveChromaticTolerance` (`adaptPriorToDna`) so intentional chromaticism is never overcorrected.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 5A: Adaptive RopeTree**
- **Owned Tree Nodes**: `2` module(s) (`HybridRefiner.py, OrchestrationPrior.py`)
- **Graphify Community Membership**: `Community 8`, `Community 19`, `Community 98`, `Community 117`
- **Live AST Footprint**: `64` Graphify symbol nodes, `687` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (9)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (8)"]
    UP_engine_spectral_EigenNewton_py["EigenNewton.py (8)"]
    UP_engine_PipelineRefinement_py["PipelineRefinement.py (6)"]
    UP_engine_Pipeline_py["Pipeline.py (5)"]
    UP_engine_ropetree_RopeCoordinator_py["RopeCoordinator.py (5)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_ropetree_HybridRefiner_py["HybridRefiner.py"]
    OW_engine_ropetree_OrchestrationPrior_py["OrchestrationPrior.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (56)"]
    DN_engine_Config_py["Config.py (19)"]
    DN_engine_ingress_HallReverb_py["HallReverb.py (15)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (14)"]
    DN_engine_ropetree_RopeTree_py["RopeTree.py (12)"]
    DN_engine_dna_ScorePartRouting_py["ScorePartRouting.py (9)"]
  end
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_ropetree_HybridRefiner_py
  OW_engine_ropetree_HybridRefiner_py --> DN_engine_Schema_py
  OW_engine_ropetree_HybridRefiner_py --> DN_engine_Config_py
  OW_engine_ropetree_HybridRefiner_py --> DN_engine_ingress_HallReverb_py
  OW_engine_ropetree_HybridRefiner_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_ropetree_HybridRefiner_py --> DN_engine_ropetree_RopeTree_py
  UP_engine_PipelineFrontend_py --> OW_engine_ropetree_OrchestrationPrior_py
  UP_engine_spectral_EigenNewton_py --> OW_engine_ropetree_OrchestrationPrior_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_ropetree_OrchestrationPrior_py
  UP_engine_PipelineRefinement_py --> OW_engine_ropetree_OrchestrationPrior_py
  UP_engine_Pipeline_py --> OW_engine_ropetree_OrchestrationPrior_py
  OW_engine_ropetree_HybridRefiner_py --> OW_engine_ropetree_OrchestrationPrior_py
  UP_engine_ropetree_RopeCoordinator_py --> OW_engine_ropetree_OrchestrationPrior_py
  OW_engine_ropetree_OrchestrationPrior_py --> DN_engine_Schema_py
  OW_engine_ropetree_OrchestrationPrior_py --> DN_engine_dna_ScorePartRouting_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/coupled/CoupledGraphRunner.py` | `9` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/PipelineFrontend.py` | `8` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/spectral/EigenNewton.py` | `8` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/PipelineRefinement.py` | `6` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/Pipeline.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/ropetree/RopeCoordinator.py` | `5` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/ropetree/SliceCandidateProposer.py` | `4` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/dna/DNABridge.py` | `3` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/PipelineRMSExport.py` | `2` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/ropetree/__init__.py` | `2` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/spectral/HandAnatomyCosts.py` | `2` | [21-Piano-Hand-Splitter-Viterbi-DP](21-Piano-Hand-Splitter-Viterbi-DP.md) |
| `engine/spectral/NeuralPiano.py` | `2` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |
| `engine/spectral/PianoHandSplitter.py` | `2` | [21-Piano-Hand-Splitter-Viterbi-DP](21-Piano-Hand-Splitter-Viterbi-DP.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `56` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `19` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/ingress/HallReverb.py` | `15` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/calibration/DeTailStore.py` | `14` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/ropetree/RopeTree.py` | `12` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/dna/ScorePartRouting.py` | `9` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/ingress/CodecProfile.py` | `7` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/ropetree/RopeCoordinator.py` | `6` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/export/MusicXMLWriter.py` | `5` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/spectral/CQTNMF.py` | `5` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/structure/BarGridSSOT.py` | `5` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/calibration/MuseScoreOracle.py` | `4` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/spectral/HotSpectralDB.py` | `4` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/ropetree/SliceCandidateProposer.py` | `3` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/dna/CorpusCatalog.py` | `2` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_orchestration_prior_unit.py` | `27` |
| `tests/test_hybrid_refiner_unit.py` | `26` |
| `tests/test_rope_coordinator_unit.py` | `5` |
| `tests/test_rope_tree.py` | `5` |
| `tests/test_slice_candidate_proposer_unit.py` | `4` |
| `tests/test_dna_part_d.py` | `3` |
| `tests/test_s04_statetensor_transkun_rob.py` | `3` |
| `tests/test_s09_5a_forensic_repairs.py` | `3` |
| `tests/test_s13_wp_n5b_fixes_and_hygiene.py` | `3` |
| `tests/test_w4b_domain3_dna_matrix_and_kmgat.py` | `3` |
| `tests/test_bar_grid_ssot.py` | `2` |
| `tests/test_detail_store_contracts.py` | `2` |
| `tests/test_dna_bridge_unit.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/ropetree/HybridRefiner.py` | `engine.ropetree.HybridRefiner` | `522` | `13` | `C19` | `334` | `2` | `1` | `2` / `22` |
| `engine/ropetree/OrchestrationPrior.py` | `engine.ropetree.OrchestrationPrior` | `540` | `15` | `C8` | `353` | `7` | `1` | `0` / `9` |

### `engine/ropetree/HybridRefiner.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_SMOOTH_KERNEL` | `L33` | `np.array([0.25, 0.5, 0.25], dtype=np.float64)` |
| `_MIN_CODEC_WEIGHT` | `L34` | `0.1` |

#### Classes & Complete Data Contracts

##### `HybridRopeLoopReport` (`L38`)

| Field | Type | Default |
|---|---|---|
| `totalMeasures` | `int` | `-` |
| `totalSlices` | `int` | `-` |
| `dirtySlicesInitial` | `int` | `-` |
| `dirtySlicesInspected` | `int` | `-` |
| `slicesImproved` | `int` | `-` |
| `slicesKeptMonotonic` | `int` | `-` |
| `meanBarResidualBefore` | `float` | `-` |
| `meanBarResidualAfter` | `float` | `-` |
| `meanSliceResidualBefore` | `float` | `-` |
| `meanSliceResidualAfter` | `float` | `-` |
| `musesoundsRendersExecuted` | `int` | `-` |
| `dnaAdaptedPriorChromaticTolerance` | `float` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_smoothCqtTemporal` | internal | `L53` | `1` | `(mat) -> np.ndarray` | Zero-phase edge-padded 3-tap temporal smoothing via vectorized `scipy.signal.lfilter`. |
| `_shiftFramesZeroPad` | internal | `L58` | `3` | `(mat, lag) -> np.ndarray` | - |
| `_findBestEnergyLag` | internal | `L69` | `6` | `(obsSm, drySm, maxLagFrames) -> int` | - |
| `_validateResidualInputs` | internal | `L83` | `8` | `(vObs, vDry, vWet, weights) -> tuple[np.ndarray, int]` | - |
| `_lagAlignedHallResidual` | internal | `L92` | `7` | `(vObs, vDry, vWet, weights, maxLagFrames) -> float` | Compute vectorized, lag-tolerant, linear-weighted Hall-matched NNLS CQT residual per measure. |
| `_barTimeBoundsFromGraph` | internal | `L121` | `1` | `(graph) -> list[tuple[int, float, float]]` | - |
| `_cqtToChromaDs` | internal | `L125` | `5` | `(V, binsPerOctave, stride) -> np.ndarray` | - |
| `_computeDtwFrameMapping` | internal | `L140` | `7` | `(vObsEval, vDry, binsPerOctave, stride) -> tuple[np.ndarray, np.ndarray]` | - |
| `_warpMs4SpectrogramToObs` | internal | `L160` | `7` | `(vSrc, obsPts, synPts, totalObsFrames, leadInFrames) -> np.ndarray` | R4: DTW-warp real MS4 CQT spectrogram onto observed HotSpectralDB frame axis (empty/OOB safe). |
| `_scoreAlignedBarResiduals` | internal | `L178` | `8` | `(barBounds, vObsEval, vDry, vWet, obsPts, synPts, weights, leadInSec, fsec, dirtyThreshold,...` | - |
| `evaluateFullGraphMusesoundsResiduals` | **public** | `L207` | `11` | `(graph, fullAudio, sampleRate, preset, hall, cqtCfg, exportCfg, store, runId, musescorePath,...` | Render full graph via MuseScore 4 + Hall RIR once and score every measure via Sakoe-Chiba DTW NNLS. |
| `_selectDirtySliceProposals` | internal | `L243` | `9` | `(tree, preset, adaptedPrior, vObsFull, ccfg, maxDirtySlicesToRefine, hotDb) -> tuple[list[Ro...` | Select dirty-slice proposals prioritizing acoustic H1 swaps ahead of symbolic-only prior scores. |
| `_clipTimeSpans` | internal | `L275` | `5` | `(items, startSec, localDur) -> list` | - |
| `_sliceContextEvents` | internal | `L286` | `8` | `(graph, startSec, localDur) -> tuple[list, list, list[float], list[float], list[str]]` | - |
| `_writeSliceXmlPair` | internal | `L297` | `7` | `(s, cnotes, graph, preset, exportCfg, tmp) -> tuple[Path, Path, Path, Path]` | - |
| `_patchMs4SpectrogramSlice` | internal | `L334` | `12` | `(outMs4Spectrograms, s, candSyn, sampleRate, hallProf, ccfg, synTuning) -> None` | - |
| `_shouldAcceptProposal` | internal | `L358` | `5` | `(cname, rBase, rCand) -> bool` | - |
| `_applyAcceptedSliceResiduals` | internal | `L364` | `5` | `(s, deltaR, residualBars, dirtyThreshold, store, runId) -> None` | - |
| `_verifyProposalsMonotonic` | internal | `L377` | `8` | `(tree, modifiedProposals, graph, fullAudio, sampleRate, preset, hallProf, ccfg, exportCfg, m...` | - |
| `_propagateBarResidualsToTree` | internal | `L423` | `9` | `(tree, allSlices, barResMap, dirtyThreshold, allowFallbackDirty) -> tuple[float, int]` | - |
| `_buildHybridUpdatedGraph` | internal | `L436` | `4` | `(graph, preset, finalNotes, residualBars, hallProf, invalidateSlots) -> CandidateNoteGraph` | - |
| `_meanBarResidual` | internal | `L449` | `3` | `(residualBars) -> float` | - |
| `_initHybridLoopResiduals` | internal | `L453` | `4` | `(graph, fullAudio, sampleRate, preset, hallProf, ccfg, exportCfg, store, runId, musescorePat...` | - |
| `runHybridRopetreeDnaLoop` | **public** | `L472` | `13` | `(graph, fullAudio, sampleRate, preset, store, adaptedPrior, hall, cqtCfg, ropeCfg, exportCfg...` | Closed-Loop Adaptive Rope-Tree + DNA-Adapted Prior + MuseSounds Core + Hall RT60. |

### `engine/ropetree/OrchestrationPrior.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LOGGER` | `L16` | `logging.getLogger(__name__)` |
| `_CHORD_CLUSTER_TOL` | `L17` | `0.025` |
| `_PRIOR_SCHEMA_SQL` | `L18` | `'CREATE TABLE IF NOT EXISTS orchestration_priors (preset_name TEXT PRIMARY KEY, scores_parsed INTEGER NOT NULL, cooccurrence_json TEXT NOT NULL, voice_leading_json TEXT NOT NULL, family_cooccurrence_json TEXT NOT NULL...` |
| `_UPSERT_SQL` | `L25` | `'INSERT INTO orchestration_priors (preset_name, scores_parsed, cooccurrence_json, voice_leading_json, family_cooccurrence_json, smoothing_alpha, chromatic_tolerance) VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(preset_nam...` |
| `_DEFAULT_INTERVAL_WEIGHTS` | `L33` | `{0: 4.5, 1: 0.6, 2: 1.4, 3: 3.4, 4: 3.6, 5: 3.0, 6: 0.9, 7: 4.2, 8: 3.0, 9: 3.2, 10: 1.5, 11: 0.8}` |
| `_DEFAULT_VL_WEIGHTS` | `L37` | `{0: 3.5, 1: 4.5, 2: 5.0, 3: 3.2, 4: 2.8, 5: 2.5, 6: 0.8, 7: 2.6, 8: 1.4, 9: 1.2, 10: 0.9, 11: 0.6, 12: 2.0}` |
| `_STEP_TO_PC` | `L41` | `{'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}` |

#### Classes & Complete Data Contracts

##### `OrchestrationPrior` (`L113`) — Empirical Bayesian co-occurrence & chord-grouped voice-leading prior persisted atomically in SQLite.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L116` | `9` | `(presetName, cooccurrence, voiceLeading, familyCooccurrence, scoresParsed, smoothingAlp...` | - |
| `_pairKey` | internal | `L141` | `2` | `(a, b) -> str` | - |
| `_loadMusicxmlRoot` | internal | `L145` | `12` | `(path) -> ET.Element` | - |
| `_mapProgram` | internal | `L165` | `13` | `(prog1based, pitch, preset, splitPitch) -> str \| None` | - |
| `_applyMidiChannelMsg` | internal | `L177` | `12` | `(msg, ch, beat, chProg, trackHandHint, preset, active, events) -> None` | - |
| `_extractMidiTrackEvents` | internal | `L194` | `10` | `(track, tpb, preset, hasPerc, isSoloPianoOnly) -> list[tuple[str, int, float, float]]` | - |
| `_extractEventsFromMidi` | internal | `L212` | `6` | `(midiPath, preset) -> list[tuple[str, int, float, float]]` | - |
| `_safeFloatInt` | internal | `L223` | `4` | `(text, default) -> int` | - |
| `_matchScorePart` | internal | `L233` | `12` | `(sp, preset) -> tuple[bool, str \| None]` | - |
| `_resolveXmlNoteInst` | internal | `L246` | `7` | `(child, midi, pid, hasPianoPair, isPianoPart, partToInst) -> str \| None` | - |
| `_applyMeasureAttributes` | internal | `L255` | `6` | `(attrEl, divisions, measureBeats, transposeSemi) -> tuple[int, float, int]` | - |
| `_isTieStop` | internal | `L273` | `2` | `(child) -> bool` | - |
| `_parseXmlNoteChild` | internal | `L276` | `13` | `(child, vCur, lastAnchor, divisions, measureBeats, transposeSemi, pid, hasPianoPair, is...` | - |
| `_extractSinglePartEvents` | internal | `L296` | `13` | `(part, hasPianoPair, isPnoPart, partToInst) -> list[tuple[str, int, float, float]]` | - |
| `_extractEventsFromMusicxml` | internal | `L323` | `8` | `(xmlPath, preset) -> list[tuple[str, int, float, float]]` | - |
| `_accumulateCooccurrence` | internal | `L342` | `7` | `(eventsSorted, famMap, cooccurWindow) -> None` | - |
| `fitFromEvents` | **public** | `L362` | `12` | `(events, preset, cooccurWindow) -> None` | Accumulate chord-grouped voice-leading & sustain-aware co-occurrence counts (no limitJ cutoff). |
| `fitFromDirectory` | **public** | `L390` | `11` | `(scoresDir, preset, enforceHoldout) -> int` | Parse all .mid/.midi/.musicxml/.xml/.mxl files in `scoresDir` and update empirical counts. |
| `_effectiveVlWeight` | internal | `L420` | `3` | `(d) -> float` | - |
| `_effectiveIntervalWeight` | internal | `L424` | `3` | `(ic) -> float` | - |
| `logProbVoiceLeading` | **public** | `L430` | `7` | `(instrumentId, deltaSemitones) -> float` | - |
| `logProbCooccurrence` | **public** | `L446` | `4` | `(instA, instB, intervalSemitones) -> float` | - |
| `scoreNotes` | **public** | `L457` | `15` | `(notes, overlapTolSec, tempoBpm) -> float` | Compute normalized mean Bayesian log-probability over beat-normalized chord-grouped VL + overlapping co-occurrence. |
| `_ensurePriorSchema` | internal | `L486` | `4` | `(conn) -> None` | - |
| `saveToSqlite` | **public** | `L494` | `3` | `(dbPath) -> None` | Atomically persist prior tables and hyperparameters to SQLite via BEGIN IMMEDIATE. |
| `loadFromSqlite` | **public** | `L516` | `9` | `(dbPath, presetName) -> 'OrchestrationPrior'` | Load prior in strict read-only mode (never mutates journal_mode or schema). |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_isPianoDescriptor` | internal | `L44` | `4` | `(combined, sound, prog) -> bool` | - |
| `_stripXmlNamespaces` | internal | `L48` | `4` | `(root) -> ET.Element` | - |
| `_validateFiniteNonNegFlat` | internal | `L55` | `5` | `(data, label) -> dict[str, float]` | - |
| `_validateFiniteNonNegNested` | internal | `L67` | `3` | `(data, label) -> dict[str, dict[str, float]]` | - |
| `_groupSimultaneousClusters` | internal | `L73` | `4` | `(items, tol) -> list[list[int]]` | - |
| `_iterClusterVoiceLeadingDeltas` | internal | `L88` | `3` | `(clusters) -> list[int]` | - |
| `_pickFamilyFallback` | internal | `L92` | `8` | `(prog1based, pitch, preset) -> str \| None` | - |
| `_matchSoundOrProg` | internal | `L102` | `8` | `(sound, prog, preset) -> str \| None` | - |
| `_copyNestedDict` | internal | `L109` | `4` | `(src) -> dict[str, dict[str, float]]` | - |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [42. RopeTree Structure & Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) | Next: [44. Sparse vEB Tree & Morton Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md)
