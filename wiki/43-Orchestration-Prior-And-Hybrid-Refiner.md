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

`OrchestrationPrior.py` and `HybridRefiner.py` score candidate polyphonic configurations using **Laplace-smoothed co-occurrence** `P(i_a, i_b)` and **voice-leading interval transition log-probabilities** learned from open MIDI/MusicXML reference scores:

$$
\log P_{\text{prior}}(G) = \sum_{t} \sum_{(a,b) \in \text{sim}(t)} \log \frac{c(i_a, i_b) + \alpha}{N_{\text{pairs}} + \alpha |\mathcal{I}|^2} + \sum_{i, k} \log P_{\text{VL}}(\Delta p_{i,k})
$$

- **Acoustic Anchoring**: Prior log-probabilities act strictly as a **bounded tie-breaker** (`lambda_prior`) so impossible doublings are discouraged without overriding strong acoustic evidence.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 5A: Adaptive RopeTree**
- **Owned Tree Nodes**: `2` module(s) (`HybridRefiner.py, OrchestrationPrior.py`)
- **Graphify Community Membership**: `Community 8`, `Community 15`, `Community 28`, `Community 35`, `Community 69`, `Community 82`, `Community 86`
- **Live AST Footprint**: `41` Graphify symbol nodes, `459` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_PipelineRefinement_py["PipelineRefinement.py (8)"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (8)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (7)"]
    UP_engine_spectral_EigenNewton_py["EigenNewton.py (7)"]
    UP_engine_Pipeline_py["Pipeline.py (5)"]
    UP_engine_ropetree_RopeCoordinator_py["RopeCoordinator.py (5)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_ropetree_HybridRefiner_py["HybridRefiner.py"]
    OW_engine_ropetree_OrchestrationPrior_py["OrchestrationPrior.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (48)"]
    DN_engine_Config_py["Config.py (15)"]
    DN_engine_ingress_HallReverb_py["HallReverb.py (12)"]
    DN_engine_ropetree_RopeTree_py["RopeTree.py (12)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (10)"]
    DN_engine_ingress_CodecProfile_py["CodecProfile.py (7)"]
  end
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_ropetree_HybridRefiner_py
  OW_engine_ropetree_HybridRefiner_py --> DN_engine_Schema_py
  OW_engine_ropetree_HybridRefiner_py --> DN_engine_Config_py
  OW_engine_ropetree_HybridRefiner_py --> DN_engine_ingress_HallReverb_py
  OW_engine_ropetree_HybridRefiner_py --> DN_engine_ropetree_RopeTree_py
  OW_engine_ropetree_HybridRefiner_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_ropetree_HybridRefiner_py --> DN_engine_ingress_CodecProfile_py
  UP_engine_PipelineRefinement_py --> OW_engine_ropetree_OrchestrationPrior_py
  UP_engine_PipelineFrontend_py --> OW_engine_ropetree_OrchestrationPrior_py
  UP_engine_spectral_EigenNewton_py --> OW_engine_ropetree_OrchestrationPrior_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_ropetree_OrchestrationPrior_py
  UP_engine_Pipeline_py --> OW_engine_ropetree_OrchestrationPrior_py
  OW_engine_ropetree_HybridRefiner_py --> OW_engine_ropetree_OrchestrationPrior_py
  UP_engine_ropetree_RopeCoordinator_py --> OW_engine_ropetree_OrchestrationPrior_py
  OW_engine_ropetree_OrchestrationPrior_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/PipelineRefinement.py` | `8` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/CoupledGraphRunner.py` | `8` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/PipelineFrontend.py` | `7` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/spectral/EigenNewton.py` | `7` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/Pipeline.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/ropetree/RopeCoordinator.py` | `5` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/ropetree/SliceCandidateProposer.py` | `4` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/dna/DNABridge.py` | `3` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/PipelineRMSExport.py` | `2` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/ropetree/__init__.py` | `2` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/spectral/NeuralPiano.py` | `2` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |
| `engine/spectral/PianoHandSplitter.py` | `2` | [21-Piano-Hand-Splitter-Viterbi-DP](21-Piano-Hand-Splitter-Viterbi-DP.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `48` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `15` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/ingress/HallReverb.py` | `12` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/ropetree/RopeTree.py` | `12` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/calibration/DeTailStore.py` | `10` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/ingress/CodecProfile.py` | `7` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/export/MusicXMLWriter.py` | `5` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/calibration/MuseScoreOracle.py` | `4` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/spectral/CQTNMF.py` | `4` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/ropetree/RopeCoordinator.py` | `3` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/ropetree/SliceCandidateProposer.py` | `3` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/spectral/HotSpectralDB.py` | `2` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/dna/CorpusCatalog.py` | `1` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/spectral/EigenNewton.py` | `1` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_unit1b_musesounds_cal_and_prior.py` | `9` |
| `tests/test_unit1e_hybrid_ropetree_dna_loop.py` | `7` |
| `tests/test_rope_tree.py` | `5` |
| `tests/test_all_features_and_byok_isolated.py` | `4` |
| `tests/test_transition_step2_forensic_fixes.py` | `4` |
| `tests/test_transition_step3_sphere_and_musescore_adapter.py` | `4` |
| `tests/test_transition_step4_eigen_newton_byok.py` | `4` |
| `tests/test_unit1f_form_and_concert_engraving.py` | `4` |
| `tests/test_dna_part_d.py` | `3` |
| `tests/test_s04_statetensor_transkun_rob.py` | `3` |
| `tests/test_s09_5a_forensic_repairs.py` | `3` |
| `tests/test_s13_wp_n5b_fixes_and_hygiene.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/ropetree/HybridRefiner.py` | `engine.ropetree.HybridRefiner` | `496` | `12` | `C69` | `225` | `0` | `1` | `2` / `12` |
| `engine/ropetree/OrchestrationPrior.py` | `engine.ropetree.OrchestrationPrior` | `501` | `13` | `C28` | `234` | `5` | `1` | `0` / `1` |

### `engine/ropetree/HybridRefiner.py`

#### Classes & Complete Data Contracts

##### `HybridRopeLoopReport` (`L37`)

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
| `_lagAlignedHallResidual` | internal | `L52` | `12` | `(vObs, vDry, vWet, weights, maxLagFrames) -> float` | Compute lag-tolerant Hall-matched NNLS CQT residual per measure. |
| `_barTimeBoundsFromGraph` | internal | `L99` | `11` | `(graph) -> list[tuple[int, float, float]]` | - |
| `_cqtToChromaDs` | internal | `L124` | `2` | `(V, binsPerOctave, stride) -> np.ndarray` | - |
| `_computeDtwFrameMapping` | internal | `L135` | `4` | `(vObsEval, vDry, binsPerOctave, stride) -> tuple[np.ndarray, np.ndarray]` | - |
| `_warpMs4SpectrogramToObs` | internal | `L154` | `1` | `(vSrc, obsPts, synPts, totalObsFrames, leadInFrames) -> np.ndarray` | R4: DTW-warp real MS4 CQT spectrogram onto observed HotSpectralDB frame axis. |
| `_scoreAlignedBarResiduals` | internal | `L173` | `6` | `(barBounds, vObsEval, vDry, vWet, obsPts, synPts, weights, leadInSec, fsec, dirtyThreshold,...` | - |
| `evaluateFullGraphMusesoundsResiduals` | **public** | `L209` | `11` | `(graph, fullAudio, sampleRate, preset, hall, cqtCfg, exportCfg, store, runId, musescorePath,...` | Render full graph via MuseScore 4.7.8 + Hall RIR once and score every measure via DTW NNLS. |
| `_selectDirtySliceProposals` | internal | `L263` | `6` | `(tree, preset, adaptedPrior, vObsFull, ccfg, maxDirtySlicesToRefine, hotDb) -> tuple[list[Ro...` | - |
| `_writeSliceXmlPair` | internal | `L298` | `5` | `(s, cnotes, graph, preset, exportCfg, tmp) -> tuple[Path, Path, Path, Path]` | - |
| `_verifyProposalsMonotonic` | internal | `L338` | `12` | `(tree, modifiedProposals, graph, fullAudio, sampleRate, preset, hallProf, ccfg, exportCfg, m...` | - |
| `_propagateBarResidualsToTree` | internal | `L395` | `7` | `(tree, allSlices, barResMap) -> tuple[float, int]` | - |
| `_buildHybridUpdatedGraph` | internal | `L409` | `3` | `(graph, preset, finalNotes, residualBars, hallProf) -> CandidateNoteGraph` | - |
| `_meanBarResidual` | internal | `L429` | `3` | `(residualBars) -> float` | - |
| `runHybridRopetreeDnaLoop` | **public** | `L433` | `12` | `(graph, fullAudio, sampleRate, preset, store, adaptedPrior, hall, cqtCfg, ropeCfg, exportCfg...` | Closed-Loop Adaptive Rope-Tree + DNA-Adapted Prior + MuseSounds Core + Hall RT60. |

### `engine/ropetree/OrchestrationPrior.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LOGGER` | `L18` | `logging.getLogger(__name__)` |
| `_PRIOR_SCHEMA_SQL` | `L27` | `'\nCREATE TABLE IF NOT EXISTS orchestration_priors (\n    preset_name TEXT PRIMARY KEY,\n    scores_parsed INTEGER NOT NULL,\n    cooccurrence_json TEXT NOT NULL,\n    voice_leading_json TEXT NOT NULL,\n    family_coo...` |
| `_DEFAULT_INTERVAL_WEIGHTS` | `L38` | `{0: 4.5, 1: 0.6, 2: 1.4, 3: 3.4, 4: 3.6, 5: 3.0, 6: 0.9, 7: 4.2, 8: 3.0, 9: 3.2, 10: 1.5, 11: 0.8}` |
| `_DEFAULT_VL_WEIGHTS` | `L54` | `{0: 3.5, 1: 4.5, 2: 5.0, 3: 3.2, 4: 2.8, 5: 2.5, 6: 0.8, 7: 2.6, 8: 1.4, 9: 1.2, 10: 0.9, 11: 0.6, 12: 2.0}` |
| `_STEP_TO_PC` | `L70` | `{'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}` |

#### Classes & Complete Data Contracts

##### `OrchestrationPrior` (`L73`) — Lightweight empirical Bayesian co-occurrence & voice-leading prior over orchestral scores.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L80` | `4` | `(presetName, cooccurrence, voiceLeading, familyCooccurrence, scoresParsed, smoothingAlp...` | - |
| `_pairKey` | internal | `L102` | `2` | `(a, b) -> str` | - |
| `_loadMusicxmlRoot` | internal | `L106` | `11` | `(path) -> ET.Element` | - |
| `_mapProgram` | internal | `L129` | `13` | `(prog1based, pitch, preset) -> str` | - |
| `_extractEventsFromMidi` | internal | `L142` | `7` | `(midiPath, preset) -> list[tuple[str, int, float]]` | - |
| `_safeFloatInt` | internal | `L161` | `3` | `(text, default) -> int` | - |
| `_matchScorePart` | internal | `L168` | `13` | `(sp, preset) -> tuple[bool, str \| None]` | - |
| `_resolveXmlNoteInst` | internal | `L187` | `8` | `(child, midi, pid, hasPianoPair, isPianoPart, partToInst, preset) -> str` | - |
| `_extractPartNoteEvent` | internal | `L199` | `7` | `(child, vCur, mStart, divisions, pid, hasPianoPair, isPianoPart, partToInst, preset) ->...` | - |
| `_extractSinglePartEvents` | internal | `L219` | `9` | `(part, preset, hasPianoPair, isPnoPart, partToInst) -> list[tuple[str, int, float]]` | - |
| `_extractEventsFromMusicxml` | internal | `L247` | `8` | `(xmlPath, preset) -> list[tuple[str, int, float]]` | - |
| `fitFromEvents` | **public** | `L270` | `9` | `(events, preset, cooccurWindow) -> None` | Accumulate empirical co-occurrence & voice-leading counts from (inst, midi, time) events. |
| `fitFromDirectory` | **public** | `L309` | `11` | `(scoresDir, preset, enforceHoldout) -> int` | Parse all .mid/.midi/.musicxml/.xml/.mxl files in `scores_dir` and update empirical counts. |
| `_effectiveVlWeight` | internal | `L347` | `3` | `(d) -> float` | - |
| `_effectiveIntervalWeight` | internal | `L356` | `4` | `(ic) -> float` | - |
| `logProbVoiceLeading` | **public** | `L367` | `5` | `(instrumentId, deltaSemitones) -> float` | - |
| `logProbCooccurrence` | **public** | `L389` | `2` | `(instA, instB, intervalSemitones) -> float` | - |
| `scoreNotes` | **public** | `L401` | `10` | `(notes, overlapTolSec) -> float` | Compute normalized mean Bayesian log-probability (voice-leading + harmonic co-occurrence) for a candidate set of NoteEvents. Higher (less... |
| `_connect` | internal | `L441` | `2` | `(dbPath) -> Iterator[sqlite3.Connection]` | - |
| `saveToSqlite` | **public** | `L456` | `1` | `(dbPath) -> None` | - |
| `loadFromSqlite` | **public** | `L481` | `3` | `(dbPath, presetName) -> 'OrchestrationPrior'` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_isPianoDescriptor` | internal | `L21` | `4` | `(combined, sound, prog) -> bool` | - |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [42. RopeTree Structure & Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) | Next: [44. Sparse vEB Tree & Morton Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md)
