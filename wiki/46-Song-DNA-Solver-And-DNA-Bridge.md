# 46. Dynamic Song DNA Solver & Bidirectional DNA Bridge

> Bidirectional Dijkstra confidence trajectory (`DNASolver.py`) and overcorrection guardrails / prior adaptation (`DNABridge.py`).

## Bidirectional Dijkstra Song DNA Solver (`DNASolver.py`)

Identifying a piece's musical idiom bar-by-bar in isolation suffers from single-bar noise (e.g., one diatonic cadence bar inside a chromatic Chopin Etude). `solveSongDna` solves a **bidirectional Dijkstra shortest-path style trajectory** across the piece's bars using inverse-frequency class balancing against `DNAUniverseStore`:
- Produces a deterministic `SongDNAProfile` containing `dominantStyle`, `isHybrid`, compact `songDnaHex` fingerprint, normalized `composerAffinity` distribution, continuous `chromaticTolerance`, and `dissonanceProtectedBars`.
- Smooths isolated single-bar glitches while cleanly detecting genuine multi-section style hybrids (e.g., Baroque exposition transitioning into Extended-Modern development in `tests/test_dna_part_c.py`).

## Bidirectional DNA Bridge (`DNABridge.py`)

`DNABridge.py` wires `SongDNAProfile` back into four downstream subsystems:
1. **Prior Adaptation (`adaptPriorToDna`)**: Modulates `OrchestrationPrior` chromatic tolerance so Chopin/Liszt/Debussy chromaticism is not penalized like diatonic Mozart.
2. **Hard Anti-Overcorrection Guard (`isProtectedNoteOvercorrection`)**: Protects chromatic passing tones and intentional polychords in `dissonanceProtectedBars` from being "corrected" into bland diatonic triads by downstream refiners.
3. **Conductor Expression Reinforcement (`applyDnaConductorReinforcement`)**: Injects idiomatic section expression markings (`espressivo`, `con fuoco`, `grazioso`, `molto colorato`).
4. **Deterministic Eigen-DNA Judge**: Cross-validates `EigenNewton` anomalies against Populis anchor bars and harmonic DNA context before handing compact summaries to optional BYOK refinement.

## Mathematical Formulations & Vectorized Viterbi Song DNA Solver & Guardrail Bridge

`DNASolver.py`, `DNABridge.py`, and `Benchmark.py` aggregate **single-GEMM batch kernel votes** (`wComplex = 0.0`, audio-free `MASK_ALL` + `MASK_BASIS1`) with **exact vectorized NumPy forward-backward min-sum Viterbi DP** (`viterbiStyleTrajectory`, `0.0e+00` diff vs layered Dijkstra):

$$
S_{\text{DNA}}(b, c) = \sum_{r \in \operatorname{topK}(b)} \mathbb{1}[\text{class}(r) = c] \cdot \exp\!\left(-\frac{d_{M}(q_b, r)^2}{2 \tau^2}\right), \qquad \delta_t(j) = o_t(j) + \min_{i} \big(\delta_{t-1}(i) + T_{i,j}\big)
$$

- **Information Weighting & Virtuoso Guard**: Bars are weighted by note count and harmonic richness `w_info = (0.25 + log1p(max(0, N_b - 1))) * (1 + 0.55*(chrom + tens + sync))`, and fast passages (`nps > 10` or `bpm > 135`) emit `"con fuoco"` instead of slow lyrical markings.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 5B: Stage 3++ vEB DNA**
- **Owned Tree Nodes**: `3` module(s) (`Benchmark.py, DNABridge.py, DNASolver.py`)
- **Graphify Community Membership**: `Community 7`, `Community 20`, `Community 33`, `Community 45`, `Community 86`, `Community 89`, `Community 114`
- **Live AST Footprint**: `60` Graphify symbol nodes, `610` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_dna___init___py["__init__.py (16)"]
    UP_engine_PipelineRefinement_py["PipelineRefinement.py (15)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (10)"]
    UP_engine_refiner_PatchApplier_py["PatchApplier.py (7)"]
    UP_engine_refiner_Prompts_py["Prompts.py (6)"]
    UP_engine_Pipeline_py["Pipeline.py (5)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_dna_Benchmark_py["Benchmark.py"]
    OW_engine_dna_DNABridge_py["DNABridge.py"]
    OW_engine_dna_DNASolver_py["DNASolver.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (47)"]
    DN_engine_dna_VEBUniverse_py["VEBUniverse.py (18)"]
    DN_engine_Config_py["Config.py (11)"]
    DN_engine_dna_Schema_py["Schema.py (9)"]
    DN_engine_refiner_Prompts_py["Prompts.py (5)"]
    DN_engine_calibration_MuseScoreOracle_py["MuseScoreOracle.py (4)"]
  end
  UP_engine_dna___init___py --> OW_engine_dna_Benchmark_py
  OW_engine_dna_Benchmark_py --> DN_engine_Schema_py
  OW_engine_dna_Benchmark_py --> DN_engine_Config_py
  OW_engine_dna_Benchmark_py --> DN_engine_dna_VEBUniverse_py
  OW_engine_dna_Benchmark_py --> DN_engine_refiner_Prompts_py
  OW_engine_dna_Benchmark_py --> DN_engine_calibration_MuseScoreOracle_py
  UP_engine_PipelineRefinement_py --> OW_engine_dna_DNABridge_py
  UP_engine_PipelineFrontend_py --> OW_engine_dna_DNABridge_py
  UP_engine_dna___init___py --> OW_engine_dna_DNABridge_py
  UP_engine_refiner_PatchApplier_py --> OW_engine_dna_DNABridge_py
  UP_engine_refiner_Prompts_py --> OW_engine_dna_DNABridge_py
  OW_engine_dna_DNABridge_py --> DN_engine_Schema_py
  UP_engine_PipelineRefinement_py --> OW_engine_dna_DNASolver_py
  OW_engine_dna_DNABridge_py --> OW_engine_dna_DNASolver_py
  UP_engine_dna___init___py --> OW_engine_dna_DNASolver_py
  UP_engine_Pipeline_py --> OW_engine_dna_DNASolver_py
  UP_engine_PipelineFrontend_py --> OW_engine_dna_DNASolver_py
  UP_engine_refiner_PatchApplier_py --> OW_engine_dna_DNASolver_py
  UP_engine_refiner_Prompts_py --> OW_engine_dna_DNASolver_py
  OW_engine_dna_Benchmark_py --> OW_engine_dna_DNASolver_py
  OW_engine_dna_DNASolver_py --> DN_engine_dna_VEBUniverse_py
  OW_engine_dna_DNASolver_py --> DN_engine_Schema_py
  OW_engine_dna_DNASolver_py --> DN_engine_dna_Schema_py
  OW_engine_dna_DNASolver_py --> DN_engine_Config_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/dna/__init__.py` | `16` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/PipelineRefinement.py` | `15` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineFrontend.py` | `10` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/refiner/PatchApplier.py` | `7` | [49-BYOK-Symbolic-Patch-Applier-And-Guardrails](49-BYOK-Symbolic-Patch-Applier-And-Guardrails.md) |
| `engine/refiner/Prompts.py` | `6` | [48-BYOK-Zero-Audio-Egress-Contract](48-BYOK-Zero-Audio-Egress-Contract.md) |
| `engine/Pipeline.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRMSExport.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/refiner/LLMClient.py` | `3` | [48-BYOK-Zero-Audio-Egress-Contract](48-BYOK-Zero-Audio-Egress-Contract.md) |
| `engine/coupled/UrtextArbitrator.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `47` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/dna/VEBUniverse.py` | `18` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/Config.py` | `11` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/dna/Schema.py` | `9` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/refiner/Prompts.py` | `5` | [48-BYOK-Zero-Audio-Egress-Contract](48-BYOK-Zero-Audio-Egress-Contract.md) |
| `engine/calibration/MuseScoreOracle.py` | `4` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/calibration/DeTailStore.py` | `3` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/dna/BarPacker.py` | `3` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/CSRIndex.py` | `3` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/export/MusicXMLWriter.py` | `3` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/ingress/CodecProfile.py` | `3` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/ingress/FFmpegLoader.py` | `3` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/refiner/LLMClient.py` | `3` | [48-BYOK-Zero-Audio-Egress-Contract](48-BYOK-Zero-Audio-Egress-Contract.md) |
| `engine/ropetree/OrchestrationPrior.py` | `3` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/structure/BeatTracker.py` | `3` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/synthesis/ResidualEvaluator.py` | `3` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/Pipeline.py` | `2` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/dna/BitstringCodec.py` | `1` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/dna/CorpusBuilder.py` | `1` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `10` |
| `tests/test_sprint10_dna_byok_closedloop_rms.py` | `10` |
| `tests/test_unit1e_hybrid_ropetree_dna_loop.py` | `8` |
| `tests/test_dna_part_d.py` | `7` |
| `tests/test_all_features_and_byok_isolated.py` | `6` |
| `tests/test_dna_part_c.py` | `6` |
| `tests/test_unit1f_form_and_concert_engraving.py` | `6` |
| `tests/test_s09_5a_forensic_repairs.py` | `5` |
| `tests/test_dna_part_e_benchmark.py` | `4` |
| `tests/test_gate6_dna_scale.py` | `3` |
| `tests/test_s06_dna_csr_parsers_packer.py` | `3` |
| `tests/test_s12_coupled_graph_runner.py` | `3` |
| `tests/test_s13_wp_n5b_fixes_and_hygiene.py` | `3` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |
| `tests/test_real_world_blind_benchmarks.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/dna/Benchmark.py` | `engine.dna.Benchmark` | `456` | `9` | `C114` | `149` | `0` | `2` | `2` / `10` |
| `engine/dna/DNABridge.py` | `engine.dna.DNABridge` | `543` | `14` | `C33` | `212` | `0` | `1` | `6` / `17` |
| `engine/dna/DNASolver.py` | `engine.dna.DNASolver` | `463` | `15` | `C89` | `249` | `2` | `4` | `1` / `14` |

### `engine/dna/Benchmark.py`

#### Classes & Complete Data Contracts

##### `StyleBenchmarkRow(CamelModel)` (`L23`)

| Field | Type | Default |
|---|---|---|
| `caseName` | `str` | `-` |
| `expectedStyles` | `list[str]` | `-` |
| `gtDnaStyle` | `str` | `-` |
| `gtDnaCorrect` | `bool` | `-` |
| `gtChromaticTolerance` | `float` | `-` |
| `gtProtectedBars` | `list[int]` | `-` |
| `noDnaNotes` | `int` | `-` |
| `withDnaNotes` | `int` | `-` |
| `noDnaCqtResidual` | `float` | `-` |
| `withDnaCqtResidual` | `float` | `-` |
| `noDnaExpressions` | `int` | `-` |
| `withDnaExpressions` | `int` | `-` |
| `recoveredDnaStyle` | `str \| None` | `None` |
| `recoveredDnaHex` | `str \| None` | `None` |
| `recoveredDnaNormBefore` | `float \| None` | `None` |
| `recoveredDnaNormAfter` | `float \| None` | `None` |
| `noDnaByokPatches` | `int` | `0` |
| `withDnaByokPatches` | `int` | `0` |
| `overcorrectionsLeakedNoDna` | `int` | `0` |
| `overcorrectionsBlockedWithDna` | `int` | `0` |
| `legitRangeFixesWithDna` | `int` | `0` |
| `msczRerenderOk` | `bool` | `False` |

##### `Stage3ppBenchmarkReport(CamelModel)` (`L50`)

| Field | Type | Default |
|---|---|---|
| `universeDb` | `str` | `-` |
| `universeDigest` | `str` | `-` |
| `universeNodes` | `int` | `-` |
| `codecProfile` | `str` | `-` |
| `byokEnabled` | `bool` | `-` |
| `gtStyleAccuracy` | `float` | `Field(ge=0.0, le=1.0)` |
| `totalOvercorrectionsLeakedNoDna` | `int` | `0` |
| `totalOvercorrectionsBlockedWithDna` | `int` | `0` |
| `meanCqtResidualNoDna` | `float` | `0.0` |
| `meanCqtResidualWithDna` | `float` | `0.0` |
| `totalExpressionsNoDna` | `int` | `0` |
| `totalExpressionsWithDna` | `int` | `0` |
| `elapsedSec` | `float` | `0.0` |
| `rows` | `list[StyleBenchmarkRow]` | `Field(default_factory=list)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_countMusicxmlExpressions` | internal | `L67` | `4` | `(xmlPath) -> int` | - |
| `_buildUnseenBaroquePiece` | internal | `L72` | `6` | `(presetName) -> CandidateNoteGraph` | - |
| `_buildUnseenRomanticPiece` | internal | `L101` | `3` | `(presetName) -> CandidateNoteGraph` | - |
| `_buildUnseenModernPiece` | internal | `L132` | `9` | `(presetName) -> CandidateNoteGraph` | - |
| `buildUnseenBenchmarkPieces` | **public** | `L166` | `1` | `(presetName) -> list[tuple[str, list[str], CandidateNoteGraph]]` | Build 3 completely unseen, contrasting 4-bar 4-instrument compositions (never in the compiled corpus) covering Baroque counterpoint, Late... |
| `_runOvercorrectionAbProbe` | internal | `L179` | `8` | `(gtGraph, preset, gtDna) -> tuple[int, int, int]` | Controlled A/B over-correction test on the exact same hostile patch set: |
| `_renderUnseenGroundTruths` | internal | `L230` | `2` | `(pieces, preset, root, musescorePath) -> dict[str, Path]` | - |
| `_encodeOpus128k` | internal | `L247` | `4` | `(wavP, webmP, ffmpegPath, caseName) -> None` | - |
| `_buildStageConfig` | internal | `L258` | `2` | `(presetName, calibrationDbPath, universeDbPath, musescorePath, ffmpegPath, enableDna, useByo...` | - |
| `_evaluateBenchmarkCase` | internal | `L279` | `4` | `(caseName, expectedStyles, gtGraph, wavP, root, preset, universe, universeDbPath, calibratio...` | - |
| `_aggregateBenchmarkReport` | internal | `L358` | `3` | `(universeDbPath, manifest, useByok, rows, elapsedSec) -> Stage3ppBenchmarkReport` | - |
| `runStage3ppLiveBenchmark` | **public** | `L397` | `5` | `(universeDbPath, calibrationDbPath, workDir, presetName, musescorePath, ffmpegPath, enableLi...` | Stage 3++ Part E Full End-to-End Live Multi-Style Benchmark: |

### `engine/dna/DNABridge.py`

#### Classes & Complete Data Contracts

##### `DNAHarmonicJudgment(CamelModel)` (`L193`) — Sprint 10 (`F29`) DNA + Populis Motif-Anchor Harmonic Verdict for a single acoustic anomaly.

| Field | Type | Default |
|---|---|---|
| `anomalyType` | `str` | `-` |
| `measureNumber` | `int` | `Field(ge=1)` |
| `noteIndex` | `int \| None` | `None` |
| `midiPitch` | `int` | `Field(ge=21, le=108)` |
| `targetMidiPitch` | `int \| None` | `None` |
| `verdict` | `str` | `-` |
| `motifAnchorBar` | `int \| None` | `None` |
| `motifTranspositionSemitones` | `int \| None` | `None` |
| `inLocalScale` | `bool` | `True` |
| `anchorSupportsAction` | `bool` | `False` |
| `reason` | `str` | `''` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `buildDnaPromptContext` | **public** | `L12` | `6` | `(dna, flaggedMeasures) -> dict[str, Any]` | Serialize compact, strictly symbolic Song DNA + Viterbi-Lattice + Corpus Neighbor context for the non-destructive BYOK musicologist refiner. |
| `adaptPriorToDna` | **public** | `L71` | `3` | `(prior, dna) -> OrchestrationPrior` | Create a non-destructive copy of `OrchestrationPrior` whose harmonic interval and voice-leading smoothness weights adapt to the song's Dy... |
| `_selectCandidateExpression` | internal | `L93` | `14` | `(mNum, exprWord, barByM, dna, leadInstId, minConf, effectiveGap, lastAddedBar, lastAddedWord...` | - |
| `applyDnaConductorReinforcement` | **public** | `L121` | `13` | `(graph, preset, dna, minRecursiveConfidence, minBarGap, maxExpressions) -> tuple[CandidateNo...` | Reinforce Stage 3A engraving with idiom-authentic MusicXML expression markings. |
| `isProtectedNoteOvercorrection` | **public** | `L160` | `6` | `(noteOnsetSec, oldMidiPitch, allowedMin, allowedMax, tempoBpm, timeSigNum, timeSigDen, dna,...` | Hard anti-over-correction guardrail for Stage 3++ Part D: |
| `_localKeyScalePcs` | internal | `L215` | `4` | `(fifths, mode) -> set[int]` | Return allowed diatonic + harmonic/melodic-minor pitch classes for `(fifths, mode)`. |
| `_barPitchClasses` | internal | `L225` | `3` | `(graph) -> tuple[dict[int, dict[int, int]], dict[int, set[int]]]` | Bucket note pitch counts & pitch classes per 1-based measure using dynamic beats. |
| `_bestTranspositionShift` | internal | `L248` | `8` | `(curPcs, anchorPcs) -> tuple[int, float]` | Find cyclic pitch-class transposition `sh` in 0..11 maximizing overlap with anchor bar. |
| `_resolveAnchorInfo` | internal | `L266` | `7` | `(mNum, anchors, barPcs, barMidis) -> tuple[int \| None, int, set[int], set[int]]` | - |
| `_swapAcousticStrong` | internal | `L282` | `3` | `(sw) -> bool` | - |
| `_swapVerdictAndReason` | internal | `L290` | `12` | `(sw, mNum, pFrom, pTo, keyLabel, inScale, anchor, protected) -> tuple[str, str]` | - |
| `_judgePairedSwap` | internal | `L316` | `5` | `(sw, graph, protectedBars, anchors, barPcs, barMidis) -> DNAHarmonicJudgment` | - |
| `_judgeMissingNote` | internal | `L343` | `9` | `(mc, graph, anchors, barPcs, barMidis) -> DNAHarmonicJudgment` | - |
| `_spuriousVerdictAndReason` | internal | `L368` | `8` | `(sc, mNum, p, inSc, anc, ancAbsent, isProt) -> tuple[str, str]` | - |
| `_judgeSpuriousNote` | internal | `L387` | `7` | `(sc, graph, protectedBars, chromTol, anchors, barPcs, barMidis) -> DNAHarmonicJudgment` | - |
| `judgeAnomaliesWithDnaAndPopulis` | **public** | `L411` | `13` | `(graph, eigenByokCtx, songDna, flaggedMeasures) -> tuple[list[DNAHarmonicJudgment], list[dic...` | Sprint 10 DNA Harmonic Judge + Populis Motif-Anchor Verifier. |
| `_buildMotifComparisons` | internal | `L437` | `4` | `(targetBars, anchors, barPcs, barMidis) -> list[dict[str, Any]]` | - |
| `_canApplyTripleSwap` | internal | `L459` | `9` | `(j, n, sw, spec) -> bool` | - |
| `_canApplyTripleDelete` | internal | `L472` | `12` | `(j, n, sc) -> bool` | - |
| `_indexCandidatesByNote` | internal | `L484` | `4` | `(ctx, key) -> dict[int, dict[str, Any]]` | - |
| `applyDnaHarmonicPruning` | **public** | `L488` | `8` | `(graph, preset, judgments, eigenByokCtx) -> tuple[CandidateNoteGraph, int, int]` | Deterministic Triple-Judge Harmonic Repair (0 LLM tokens, ultra-conservative). |
| `_applyJudgmentsToNotes` | internal | `L508` | `10` | `(judgments, notes, swapByIdx, spuriousByIdx, instMap) -> tuple[int, set[int]]` | - |
| `_rebuildPrunedGraph` | internal | `L531` | `6` | `(graph, preset, notes, deleteIndices) -> CandidateNoteGraph` | - |

### `engine/dna/DNASolver.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_STYLE_EXPRESSION_WORD` | `L19` | `{'bach': 'semplice', 'mozart': 'grazioso', 'chopin': 'cantabile', 'liszt': 'con fuoco', 'mahler': 'espressivo', 'extended_modern': 'molto colorato'}` |
| `_STYLE_CHROMATIC_BASE_TOLERANCE` | `L28` | `{'bach': 0.18, 'mozart': 0.2, 'chopin': 0.52, 'liszt': 0.72, 'mahler': 0.68, 'extended_modern': 0.95}` |

#### Classes & Complete Data Contracts

##### `BarPairMatch(CamelModel)` (`L38`) — Single (bar, instrument) pairing against the invariant vEB blackbox universe.

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `Field(ge=1)` |
| `instrumentId` | `str` | `-` |
| `targetBitstringU64` | `int` | `Field(ge=0)` |
| `targetMortonU24` | `int` | `Field(ge=0)` |
| `matchedNodeId` | `int` | `-` |
| `matchedStyle` | `str` | `-` |
| `matchedBitstringU64` | `int` | `Field(ge=0)` |
| `internalNorm` | `float` | `Field(ge=0.0, le=1.0)` |
| `maskedHamming` | `float` | `Field(ge=0.0, le=1.0)` |
| `pairConfidence` | `float` | `Field(ge=0.0, le=1.0)` |
| `exemplarHint` | `str` | `-` |

##### `StyleTransition(CamelModel)` (`L54`)

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `Field(ge=1)` |
| `fromStyle` | `str` | `-` |
| `toStyle` | `str` | `-` |
| `confidence` | `float` | `Field(ge=0.0, le=1.0)` |

##### `BarDNAResult(CamelModel)` (`L61`) — Dijkstra-smoothed stylistic DNA assignment for one measure of the target song.

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `Field(ge=1)` |
| `dominantStyle` | `str` | `-` |
| `eraGroup` | `str` | `-` |
| `localConfidence` | `float` | `Field(ge=0.0, le=1.0)` |
| `recursiveConfidence` | `float` | `Field(ge=0.0, le=1.0)` |
| `meanInternalNorm` | `float` | `Field(ge=0.0, le=1.0)` |
| `stylePosteriors` | `dict[str, float]` | `Field(default_factory=dict)` |
| `recommendedExpression` | `str` | `'espressivo'` |
| `protectChromaticHarmony` | `bool` | `False` |
| `barDnaU64` | `int` | `Field(ge=0)` |
| `pairMatches` | `list[BarPairMatch]` | `Field(default_factory=list)` |

##### `SongDNAProfile(CamelModel)` (`L77`) — Dynamic, song-specific Music DNA synthesized by summing all piecewise complex data tree pairings across the invariant Van Emde Boas universe via Dijkstra trajectory optimization.

| Field | Type | Default |
|---|---|---|
| `pieceId` | `str` | `'target'` |
| `universeDigest` | `str` | `''` |
| `totalBarsAnalyzed` | `int` | `Field(default=0, ge=0)` |
| `totalBarInstrumentPairs` | `int` | `Field(default=0, ge=0)` |
| `dominantStyle` | `str` | `'unknown'` |
| `isHybridStyle` | `bool` | `False` |
| `composerAffinity` | `dict[str, float]` | `Field(default_factory=dict)` |
| `styleTransitions` | `list[StyleTransition]` | `Field(default_factory=list)` |
| `barDna` | `list[BarDNAResult]` | `Field(default_factory=list)` |
| `songDnaU64` | `int` | `Field(default=0, ge=0)` |
| `songDnaHex` | `str` | `'0000000000000000'` |
| `dnaBitCertainty` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `meanInternalNorm` | `float` | `Field(default=1.0, ge=0.0, le=1.0)` |
| `meanRecursiveConfidence` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `dijkstraTotalCost` | `float` | `Field(default=0.0, ge=0.0)` |
| `chromaticTolerance` | `float` | `Field(default=0.35, ge=0.0, le=1.0)` |
| `dissonanceProtectionBars` | `list[int]` | `Field(default_factory=list)` |
| `recommendedExpressions` | `list[tuple[int, str]]` | `Field(default_factory=list)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_styleEra` | internal | `L103` | `2` | `(styleLabel) -> str` | - |
| `_similarityKernel` | internal | `L109` | `1` | `(internalNorm, tau) -> float` | - |
| `_accumulatePiecewiseBitstring` | internal | `L113` | `8` | `(weightedPairs) -> tuple[int, float]` | Sum piecewise bipolar bit-votes across all paired (target_u64, matched_u64, weight) nodes to produce a single measurable 64-bit DNA bitst... |
| `_dijkstraStyleTrajectory` | internal | `L140` | `10` | `(barPosteriors, styles, switchPenalty, crossEraBonus) -> tuple[list[str], list[float], float]` | Exact min-cost style trajectory across bars using vectorized forward+backward NumPy Viterbi. |
| `_blendTop2AndKde` | internal | `L177` | `1` | `(perTop2, perKde, priorVec) -> np.ndarray` | Blend peak-confidence-weighted sharpened per-idiom top-2 (`tau/2`) with prior-corrected local KDE. |
| `_accumulateUniverseVotes` | internal | `L188` | `7` | `(orderedNodes, universeStore, availableStyles, stylePriorWeight, effTopKAll, effTopKB1, effV...` | - |
| `_buildBarPosteriors` | internal | `L250` | `3` | `(measureNumbers, votesByBar, availableStyles) -> list[dict[str, float]]` | - |
| `_barProtectsChromaticHarmony` | internal | `L265` | `6` | `(st, barNodes) -> bool` | - |
| `_barRateStats` | internal | `L272` | `3` | `(barNodes) -> tuple[int, float, float]` | - |
| `_resolveLoudCodaExpr` | internal | `L278` | `5` | `(expr, barNodes, tempoBpm) -> str` | - |
| `_resolveBarExpression` | internal | `L287` | `15` | `(st, barNodes, tempoBpm, keyMode) -> str` | - |
| `_assemblePiecewiseDnaBars` | internal | `L309` | `13` | `(measureNumbers, chosenStyles, recursiveConfs, barPosteriors, matchesByBar, nodesByBar, avai...` | - |
| `_universeSearchParams` | internal | `L362` | `6` | `(manifest, availableStyles, topK, vebKeyRadius) -> tuple[dict[str, float], int, int, int]` | - |
| `_summarizeSongProfile` | internal | `L380` | `9` | `(pieceId, digest, chosenStyles, recursiveConfs, totalDijkstraCost, assembled) -> SongDNAProfile` | - |
| `solveSongDna` | **public** | `L409` | `9` | `(graph, preset, universeStore, audio, sampleRate, calibrationStore, dynamicKey, cqtCfg, piec...` | Stage 3++ Part C: Dynamic Per-Song Queue + Masked Joint Universe Lookup + Dijkstra. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [45. DNA Universe Store & Laplace Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) | Next: [47. External Corpus Builder & Parsers](47-External-Corpus-Builder-And-Score-Parsers.md)
