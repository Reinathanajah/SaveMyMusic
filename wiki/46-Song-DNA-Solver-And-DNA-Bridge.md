# 46. Dynamic Song DNA Solver, Soft Governor 1R Bridge & DNA Benchmark

> Vectorized Viterbi style trajectory solver (`DNASolver.py`), Soft DNA Governor 1R & anti-overcorrection bridge (`DNABridge.py`), and DNA retrieval benchmark (`Benchmark.py`).

## Three-Module Song DNA Reasoning Stack

1. **`engine/dna/DNASolver.py`**: Aggregates single-GEMM `CSRIndex` kernel votes with exact vectorized min-sum Viterbi DP (`viterbiStyleTrajectory`) to emit `SongDNAProfile` and `SoftDnaSummary` (`alphaBar`, `styleAffinities`, `chromaticTolerance`, `dissonanceProtectionBars`).
2. **`engine/dna/DNABridge.py`**: Implements **Soft DNA Governor 1R** (`effectiveChromaticTolerance`, `adaptPriorToDna`, `isProtectedNoteOvercorrection`, `judgeAnomaliesWithDnaAndPopulis` respecting `ornamentProtectedBars`), feeding live bounded priors to `EngravingLayoutPass` (key hysteresis), `SphereHairpinBuilder` (Baroque terraced hairpins), `VoiceSlotCleaner`/`ExportDirectionMaps` (Baroque pedal fill), and `HarmonicPitchSpeller` (10% double-accidental prior) — with **strict OOD neutrality (`alphaBar < 0.15 -> 0.0`)**. *(Deleted legacy `applyDnaConductorReinforcement` was purged; `BUG-2` tracks removing its stale export from `engine/dna/__init__.py`.)*
3. **`engine/dna/Benchmark.py`**: Evaluates live Stage 3++ DNA retrieval accuracy, MusicXML expression parity, and latency.

## Mathematical Formulations & Song DNA Viterbi Solver, Soft DNA Governor 1R & Canonical Exemplar Anchors

`DNASolver.py`, `DNABridge.py`, and `Benchmark.py` aggregate **single-GEMM batch kernel votes** (`wComplex = 0.0`, audio-free `MASK_ALL` + `MASK_BASIS1`) with **exact vectorized min-sum Viterbi DP** (`viterbiStyleTrajectory`, `0.0e+00` diff vs layered Dijkstra):

$$
S_{\text{DNA}}(b, c) = \sum_{r \in \operatorname{topK}(b)} \mathbb{1}[\text{class}(r) = c] \cdot \exp\!\left(-\frac{d_{M}(q_b, r)^2}{2 \tau^2}\right), \qquad \delta_t(j) = o_t(j) + \min_{i} \big(\delta_{t-1}(i) + T_{i,j}\big)
$$

- **Information-Weighted Bar Saliency**: Weights each bar by note density and harmonic richness `w_info = (0.25 + log1p(max(0, N_b - 1))) * (1 + 0.55 * (chrom + tens + sync))`. *(Legacy hardcoded `nps > 10 -> "con fuoco"` and deleted `applyDnaConductorReinforcement` were purged; expressive words now come from `SymbolicLexicon.py` `P4D-12`.)*

### Soft DNA Governor 1R & Strict OOD Neutrality Constraint (`P4D-21`, `P4D-22`)

`SoftDnaSummary` (`alphaBar`, `styleAffinities`, `chromaticTolerance`) governs **5 live downstream subsystems** under an **unconditional Out-of-Distribution (OOD) Abstention Law** guaranteeing **byte-exact zero distortion (`w_DNA == 0.0`)** on Jazz, Pop, or unfamiliar modern idioms:

$$
w_{\text{DNA}}(\alpha_{\text{bar}}) = \begin{cases} 0.0 & \alpha_{\text{bar}} < 0.15 \quad (\text{Strict OOD Neutrality / Arm-A Parity}) \\ \min(1.0,\; \alpha_{\text{bar}}) & \alpha_{\text{bar}} \ge 0.15 \end{cases}
$$

1. **Key-Change Hysteresis (`EngravingLayoutPass.computePrintedKeyChanges`)**: Scales printed key-change persistence by `effectiveChromaticTolerance` (`DNABridge.py`), preventing spurious transient key signatures in chromatic Romantic works.
2. **Baroque Terraced Hairpins (`SphereHairpinBuilder`) & Pedal-Fill Suppression (`VoiceSlotCleaner`, `ExportDirectionMaps`)**: Weighted by `w_baroque = w_DNA(alphaBar) * sum_{k in Baroque} a_k`.
3. **10% Orthographic Double-Accidental Prior (`HarmonicPitchSpeller`)**: `b_DNA = 0.10 * w_DNA(alphaBar) * clShare` (disables `##`/`bb` when `alphaBar < 0.15`).
4. **Ornament-Protected Bars (`DNABridge.judgeAnomaliesWithDnaAndPopulis`)**: Respects `graph.ornamentProtectedBars` so cadenzas and trills are never pruned as anomalies.

### Domain-3 Canonical Exemplar Election & KM-Damped GAT Contraction (`DNA-H3`, `PRE_GPU_B.md`)

Inside each section equivalence class $\mathcal{C}_g$ of the rooted Bar-Node matrix $A^{(0)} / A^{(1)}$, elects the **cleanest canonical writing anchor bar** $m^* = \arg\max_{m \in \mathcal{C}_g} w_{\text{anchor}}(m)$ and diffuses strictly bounded soft priors (`Grid +-0.045`, `Hand +-2.5`, `ChordCardinality`, `Ornament`) + targeted dirty-bar probes to Domain-1 Bus Pass-2 under Banach contraction ($L \le 0.75 < 1$ via `DampedBeliefReinforcement`):

$$
w_{\text{anchor}}(m) = \underbrace{\exp\!\big(-d_{\text{DNA}}(m)/\tau_{\text{DNA}}\big)}_{\text{External DNA Cleanliness}} \cdot \underbrace{\bar{P}_{\text{onset}}(m)}_{\text{Transkun Confidence}} \cdot \underbrace{\exp\!\big(-r_{\text{CQT}}(m)/\tau_r\big)}_{\text{Bus Residual Cleanliness}} \cdot \underbrace{\frac{\sum_{k \in \mathcal{C}_g} A^{(0)}_{m,k}}{|\mathcal{C}_g|}}_{\text{Graph Centrality}}
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 5B: Stage 3++ vEB DNA**
- **Owned Tree Nodes**: `3` module(s) (`Benchmark.py, DNABridge.py, DNASolver.py`)
- **Graphify Community Membership**: `Community 0`, `Community 16`, `Community 33`, `Community 45`, `Community 68`, `Community 90`, `Community 168`
- **Live AST Footprint**: `77` Graphify symbol nodes, `798` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_dna___init___py["__init__.py (14)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (10)"]
    UP_engine_PipelineRefinement_py["PipelineRefinement.py (10)"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (7)"]
    UP_engine_Pipeline_py["Pipeline.py (5)"]
    UP_engine_coupled_UrtextArbitrator_py["UrtextArbitrator.py (2)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_dna_Benchmark_py["Benchmark.py"]
    OW_engine_dna_DNABridge_py["DNABridge.py"]
    OW_engine_dna_DNASolver_py["DNASolver.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (38)"]
    DN_engine_dna_VEBUniverse_py["VEBUniverse.py (22)"]
    DN_engine_Config_py["Config.py (14)"]
    DN_engine_SchemaBase_py["SchemaBase.py (14)"]
    DN_engine_dna_Schema_py["Schema.py (9)"]
    DN_engine_structure_BarGridSSOT_py["BarGridSSOT.py (8)"]
  end
  UP_engine_dna___init___py --> OW_engine_dna_Benchmark_py
  OW_engine_dna_Benchmark_py --> DN_engine_Schema_py
  OW_engine_dna_Benchmark_py --> DN_engine_Config_py
  OW_engine_dna_Benchmark_py --> DN_engine_dna_VEBUniverse_py
  OW_engine_dna_Benchmark_py --> DN_engine_SchemaBase_py
  UP_engine_PipelineRefinement_py --> OW_engine_dna_DNABridge_py
  UP_engine_PipelineFrontend_py --> OW_engine_dna_DNABridge_py
  UP_engine_dna___init___py --> OW_engine_dna_DNABridge_py
  OW_engine_dna_DNABridge_py --> DN_engine_Schema_py
  OW_engine_dna_DNABridge_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_dna_DNABridge_py --> DN_engine_SchemaBase_py
  UP_engine_PipelineFrontend_py --> OW_engine_dna_DNASolver_py
  UP_engine_PipelineRMSExport_py --> OW_engine_dna_DNASolver_py
  UP_engine_dna___init___py --> OW_engine_dna_DNASolver_py
  OW_engine_dna_DNABridge_py --> OW_engine_dna_DNASolver_py
  UP_engine_Pipeline_py --> OW_engine_dna_DNASolver_py
  UP_engine_PipelineRefinement_py --> OW_engine_dna_DNASolver_py
  OW_engine_dna_Benchmark_py --> OW_engine_dna_DNASolver_py
  UP_engine_coupled_UrtextArbitrator_py --> OW_engine_dna_DNASolver_py
  OW_engine_dna_DNASolver_py --> DN_engine_dna_VEBUniverse_py
  OW_engine_dna_DNASolver_py --> DN_engine_dna_Schema_py
  OW_engine_dna_DNASolver_py --> DN_engine_SchemaBase_py
  OW_engine_dna_DNASolver_py --> DN_engine_Schema_py
  OW_engine_dna_DNASolver_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_dna_DNASolver_py --> DN_engine_Config_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/dna/__init__.py` | `14` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/PipelineFrontend.py` | `10` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRefinement.py` | `10` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRMSExport.py` | `7` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/Pipeline.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/UrtextArbitrator.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextIdiomPriors.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `38` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/dna/VEBUniverse.py` | `22` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/Config.py` | `14` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/SchemaBase.py` | `14` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/dna/Schema.py` | `9` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/structure/BarGridSSOT.py` | `8` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/calibration/DeTailStore.py` | `6` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/dna/CSRIndex.py` | `5` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/calibration/MuseScoreOracle.py` | `4` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/SymbolicCatalog.py` | `3` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/dna/BarPacker.py` | `3` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/ScoreParsers.py` | `3` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/evaluation/PolarEvaluator.py` | `3` | [55-Testing-Suite-And-Real-Oracle-Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) |
| `engine/export/MusicXMLWriter.py` | `3` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/ingress/CodecProfile.py` | `3` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/ingress/FFmpegLoader.py` | `3` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/ropetree/OrchestrationPrior.py` | `3` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/synthesis/ResidualEvaluator.py` | `3` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/Pipeline.py` | `2` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/dna/BitstringCodec.py` | `1` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/dna/CorpusBuilder.py` | `1` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_dna_solver_unit.py` | `28` |
| `tests/test_dna_bridge_unit.py` | `26` |
| `tests/test_sprint10_dna_byok_closedloop_rms.py` | `12` |
| `tests/test_dna_benchmark_unit.py` | `11` |
| `tests/test_dna_part_c.py` | `8` |
| `tests/test_cp4b_core_acoustics_unit.py` | `7` |
| `tests/test_bar_grid_ssot.py` | `6` |
| `tests/test_dna_part_e_benchmark.py` | `5` |
| `tests/test_s09_5a_forensic_repairs.py` | `5` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `5` |
| `tests/test_dna_part_d.py` | `4` |
| `tests/test_pipeline_refinement_contracts.py` | `4` |
| `tests/test_symbolic_lexicon_unit.py` | `4` |
| `tests/test_cp4d_w6_matrix_wiring_and_forensic_gate.py` | `3` |
| `tests/test_s06_dna_csr_parsers_packer.py` | `3` |
| `tests/test_s12_coupled_graph_runner.py` | `3` |
| `tests/test_s13_wp_n5b_fixes_and_hygiene.py` | `3` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |
| `tests/test_t2_dna_dim11_variance_switchbar.py` | `3` |
| `tests/test_wave2_t2_t3_t5a_bugfixes.py` | `3` |
| `tests/test_real_world_blind_benchmarks.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/dna/Benchmark.py` | `engine.dna.Benchmark` | `411` | `13` | `C45` | `211` | `2` | `2` | `2` / `17` |
| `engine/dna/DNABridge.py` | `engine.dna.DNABridge` | `434` | `14` | `C33` | `242` | `0` | `1` | `5` / `21` |
| `engine/dna/DNASolver.py` | `engine.dna.DNASolver` | `548` | `15` | `C90` | `345` | `5` | `4` | `2` / `20` |

### `engine/dna/Benchmark.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_TEMPO_OR_TECHNIQUE_RE` | `L25` | `re.compile('\\b(?:allegro\|adagio\|andante\|largo\|presto\|vivace\|moderato\|lento\|grave\|allegretto\|andantino\|larghetto\|prestissimo\|maestoso\|a\\s+tempo\|tempo\\s+i\|rit\\.?\|ritardando\|rall\\.?\|rallentando\|a...` |
| `_NON_EXPR_DIRECTION_TAGS` | `L32` | `frozenset(('metronome', 'pedal', 'octave-shift'))` |

#### Classes & Complete Data Contracts

##### `StyleBenchmarkRow(CamelModel)` (`L35`)

| Field | Type | Default |
|---|---|---|
| `caseName` | `str` | `-` |
| `expectedStyles` | `list[str]` | `-` |
| `gtDnaStyle` | `str` | `-` |
| `gtDnaCorrect` | `bool` | `-` |
| `gtChromaticTolerance` | `float` | `Field(ge=0.0, le=1.0)` |
| `gtProtectedBars` | `list[int]` | `-` |
| `noDnaNotes` | `int` | `Field(ge=0)` |
| `withDnaNotes` | `int` | `Field(ge=0)` |
| `noDnaCqtResidual` | `float` | `Field(ge=0.0)` |
| `withDnaCqtResidual` | `float` | `Field(ge=0.0)` |
| `noDnaNoteF1` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `withDnaNoteF1` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `noDnaDtwF1` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `withDnaDtwF1` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `noDnaExpressions` | `int` | `Field(ge=0)` |
| `withDnaExpressions` | `int` | `Field(ge=0)` |
| `recoveredDnaStyle` | `str \| None` | `None` |
| `recoveredDnaHex` | `str \| None` | `None` |
| `recoveredDnaNormBefore` | `float \| None` | `None` |
| `recoveredDnaNormAfter` | `float \| None` | `None` |
| `msczRerenderOk` | `bool` | `False` |

##### `Stage3ppBenchmarkReport(CamelModel)` (`L59`)

| Field | Type | Default |
|---|---|---|
| `universeDb` | `str` | `-` |
| `universeDigest` | `str` | `-` |
| `universeNodes` | `int` | `Field(ge=0)` |
| `codecProfile` | `str` | `-` |
| `gtStyleAccuracy` | `float` | `Field(ge=0.0, le=1.0)` |
| `meanCqtResidualNoDna` | `float` | `Field(default=0.0, ge=0.0)` |
| `meanCqtResidualWithDna` | `float` | `Field(default=0.0, ge=0.0)` |
| `meanNoteF1NoDna` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `meanNoteF1WithDna` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `totalExpressionsNoDna` | `int` | `Field(default=0, ge=0)` |
| `totalExpressionsWithDna` | `int` | `Field(default=0, ge=0)` |
| `elapsedSec` | `float` | `Field(default=0.0, ge=0.0)` |
| `rows` | `list[StyleBenchmarkRow]` | `Field(default_factory=list)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_localTag` | internal | `L75` | `2` | `(tag) -> str` | - |
| `_isMusicalExpressionWord` | internal | `L79` | `3` | `(text) -> bool` | - |
| `_countMusicxmlExpressions` | internal | `L86` | `13` | `(xmlPath) -> int` | Count musical expression `<words>` (namespace-safe; excludes tempo, metronome, pedal, and technique words). |
| `_foldPitchToBounds` | internal | `L103` | `5` | `(midi, lo, hi) -> int` | - |
| `_mapVoiceSlots` | internal | `L112` | `7` | `(presetName) -> tuple[tuple[str, int, int], ...]` | Map 4 contrapuntal voices (S, A, T, B) onto the active preset's real instruments. |
| `_finalizePieceGraph` | internal | `L126` | `3` | `(presetName, tempoBpm, keyMode, keyFifths, durationSec, notes, hairpins) -> CandidateNoteGraph` | - |
| `_addVoiceNote` | internal | `L146` | `1` | `(out, slot, midi, onset, offset, velocity, dynamic, articulation, voice) -> None` | - |
| `_buildUnseenBaroquePiece` | internal | `L159` | `9` | `(presetName) -> CandidateNoteGraph` | - |
| `_buildUnseenRomanticPiece` | internal | `L184` | `5` | `(presetName) -> CandidateNoteGraph` | - |
| `_buildUnseenModernPiece` | internal | `L210` | `10` | `(presetName) -> CandidateNoteGraph` | - |
| `buildUnseenBenchmarkPieces` | **public** | `L236` | `1` | `(presetName) -> list[tuple[str, list[str], CandidateNoteGraph]]` | Build 3 unseen 8-bar (>= 16s) compositions adapted dynamically to any InstrumentationPreset. |
| `_renderUnseenGroundTruths` | internal | `L245` | `2` | `(pieces, preset, root, musescorePath) -> dict[str, Path]` | - |
| `_encodeOpus128k` | internal | `L259` | `3` | `(wavP, webmP, ffmpegPath, caseName) -> None` | - |
| `_buildStageConfig` | internal | `L269` | `1` | `(presetName, calibrationDbPath, universeDbPath, musescorePath, ffmpegPath, enableDna, codecP...` | - |
| `_safeFiniteFloat` | internal | `L283` | `3` | `(val, default) -> float` | - |
| `_computeNoteF1FromMusicxml` | internal | `L288` | `4` | `(gtGraph, xmlPath, preset) -> tuple[float, float]` | Compute (mirEvalOnsetF1, dtw88KeyF1) between ground-truth graph and recovered MusicXML. |
| `_evaluateBenchmarkCase` | internal | `L299` | `5` | `(caseName, expectedStyles, gtGraph, wavP, root, preset, universe, universeDbPath, calibratio...` | - |
| `_aggregateBenchmarkReport` | internal | `L360` | `9` | `(universeDbPath, manifest, rows, elapsedSec) -> Stage3ppBenchmarkReport` | - |
| `runStage3ppLiveBenchmark` | **public** | `L380` | `5` | `(universeDbPath, calibrationDbPath, workDir, presetName, musescorePath, ffmpegPath) -> Stage...` | Stage 3++ Part E End-to-End Live Multi-Style Benchmark (8-bar >=16s, codec/Basis-3 parity, Polar F1). |

### `engine/dna/DNABridge.py`

#### Classes & Complete Data Contracts

##### `DNAHarmonicJudgment(CamelModel)` (`L58`) — Sprint 10 (`F29`) DNA + Populis Motif-Anchor Harmonic Verdict for a single acoustic anomaly.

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
| `effectiveChromaticTolerance` | **public** | `L15` | `1` | `(dna) -> float` | - |
| `adaptPriorToDna` | **public** | `L20` | `3` | `(prior, dna) -> OrchestrationPrior` | - |
| `isProtectedNoteOvercorrection` | **public** | `L32` | `7` | `(noteOnsetSec, oldMidiPitch, allowedMin, allowedMax, tempoBpm, timeSigNum, timeSigDen, dna,...` | True if editing an already-playable note in a DNA-protected bar (aligned via BarGridSSOT). |
| `_localKeyScalePcs` | internal | `L74` | `4` | `(fifths, mode) -> set[int]` | Return allowed diatonic + harmonic/melodic-minor pitch classes for `(fifths, mode)`. |
| `_barPitchClasses` | internal | `L83` | `5` | `(graph) -> tuple[dict[int, dict[int, int]], dict[int, set[int]]]` | Bucket note pitch counts & pitch classes per 1-based measure via BarGridSSOT. |
| `_bestTranspositionShift` | internal | `L106` | `8` | `(curPcs, anchorPcs) -> tuple[int, float]` | Find cyclic pitch-class transposition `sh` in 0..11 maximizing overlap with anchor bar. |
| `_pickBestOctaveTransposition` | internal | `L119` | `8` | `(sh, curMidis, ancMidis) -> int` | Choose signed semitone shift `sh + 12*k` maximizing exact MIDI overlap (supports +12 octave & +7 dominant). |
| `_resolveAnchorInfo` | internal | `L137` | `6` | `(mNum, anchors, barPcs, barMidis) -> tuple[int \| None, int, set[int], set[int]]` | - |
| `_swapAcousticStrong` | internal | `L151` | `3` | `(sw) -> bool` | - |
| `_swapVerdictAndReason` | internal | `L159` | `12` | `(sw, mNum, pFrom, pTo, keyLabel, inScale, anchor, protected) -> tuple[str, str]` | - |
| `_judgePairedSwap` | internal | `L181` | `5` | `(sw, graph, protectedBars, anchors, barPcs, barMidis) -> DNAHarmonicJudgment` | - |
| `_anchorMissingSupport` | internal | `L203` | `7` | `(anc, p, ancPcs, ancMidis, surplusDb, coh) -> tuple[bool, bool]` | - |
| `_judgeMissingNote` | internal | `L215` | `7` | `(mc, graph, anchors, barPcs, barMidis) -> DNAHarmonicJudgment` | - |
| `_spuriousVerdictAndReason` | internal | `L241` | `11` | `(sc, mNum, p, inSc, anc, ancAbsent, isProt) -> tuple[str, str]` | - |
| `_judgeSpuriousNote` | internal | `L256` | `8` | `(sc, graph, protectedBars, anchors, barPcs, barMidis, ornamentProtectedBars) -> DNAHarmonicJ...` | - |
| `judgeAnomaliesWithDnaAndPopulis` | **public** | `L277` | `14` | `(graph, eigenByokCtx, songDna, flaggedMeasures) -> tuple[list[DNAHarmonicJudgment], list[dic...` | - |
| `_buildMotifComparisons` | internal | `L302` | `4` | `(targetBars, anchors, barPcs, barMidis) -> list[dict[str, Any]]` | - |
| `_canApplyTripleSwap` | internal | `L322` | `9` | `(j, n, sw, spec) -> bool` | - |
| `_isB7LoudVacuumGhost` | internal | `L335` | `4` | `(deficit, h1, sc) -> bool` | - |
| `_canApplyTripleDelete` | internal | `L340` | `12` | `(j, n, sc, isProt) -> bool` | - |
| `_indexCandidatesByNote` | internal | `L352` | `5` | `(ctx, key) -> dict[int, dict[str, Any]]` | - |
| `_hasSimultaneousUnison` | internal | `L362` | `5` | `(notes, skipIdx, instId, targetPitch, onsetSec) -> bool` | - |
| `_applySwapJudgments` | internal | `L369` | `9` | `(judgments, notes, swapByIdx, instMap) -> set[int]` | - |
| `_applyDeleteJudgments` | internal | `L387` | `8` | `(judgments, notes, spuriousByIdx, swappedIndices) -> set[int]` | - |
| `applyDnaHarmonicPruning` | **public** | `L401` | `8` | `(graph, preset, judgments, eigenByokCtx) -> tuple[CandidateNoteGraph, int, int]` | Deterministic Triple-Judge Harmonic Repair (0 LLM tokens, ultra-conservative, swap-before-delete). |
| `_rebuildPrunedGraph` | internal | `L421` | `6` | `(graph, preset, notes, deleteIndices) -> CandidateNoteGraph` | - |

### `engine/dna/DNASolver.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LOGGER` | `L22` | `logging.getLogger(__name__)` |
| `_STYLE_CHROMATIC_BASE_TOLERANCE` | `L24` | `{'bach': 0.18, 'mozart': 0.2, 'chopin': 0.52, 'liszt': 0.72, 'mahler': 0.68, 'extended_modern': 0.95}` |
| `_BROAD_ERA_MAP` | `L28` | `{'baroque': 'baroque', 'classical': 'classical', 'romantic_lyric': 'romantic', 'romantic_virtuoso': 'romantic', 'late_romantic': 'romantic', 'modern_extended': 'modern'}` |
| `_CHROMATIC_STYLE_KEYWORDS` | `L33` | `('atonal', 'serial', 'dodecaphon', 'twelve_tone', 'bartok', 'scriabin', 'prokofiev', 'debussy', 'ravel', 'modern', 'expressionis', 'late_romantic', 'chromatic', 'jazz', 'bebop', 'fusion', 'prog')` |
| `_BIT_SHIFTS_U64` | `L38` | `np.arange(64, dtype=np.uint64)` |

#### Classes & Complete Data Contracts

##### `BarPairMatch(CamelModel)` (`L41`) — Single (bar, instrument) pairing against the invariant vEB blackbox universe.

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

##### `StyleTransition(CamelModel)` (`L57`)

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `Field(ge=1)` |
| `fromStyle` | `str` | `-` |
| `toStyle` | `str` | `-` |
| `confidence` | `float` | `Field(ge=0.0, le=1.0)` |

##### `BarDNAResult(CamelModel)` (`L64`) — Dijkstra-smoothed stylistic DNA assignment for one measure of the target song.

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
| `betaOod` | `float` | `Field(default=1.0, ge=0.0, le=1.0)` |
| `gammaCons` | `float` | `Field(default=1.0, ge=0.0, le=1.0)` |
| `softAlpha` | `float` | `Field(default=1.0, ge=0.0, le=1.0)` |

##### `SongDNAProfile(CamelModel)` (`L83`) — Dynamic, song-specific Music DNA synthesized across the invariant vEB universe via Dijkstra.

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
| `alphaBar` | `float` | `Field(default=1.0, ge=0.0, le=1.0)` |
| `barAlphas` | `dict[int, float]` | `Field(default_factory=dict)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_styleEra` | internal | `L108` | `2` | `(styleLabel) -> str` | - |
| `_styleBroadEra` | internal | `L112` | `4` | `(styleLabel) -> str` | Map style to broad historical era without collapsing unrelated external styles together. |
| `_styleChromaticTolerance` | internal | `L127` | `4` | `(styleLabel) -> float` | - |
| `_accumulatePiecewiseBitstring` | internal | `L134` | `6` | `(weightedPairs) -> tuple[int, float]` | Symmetric 50/50 bipolar bit-votes across (targetU64, matchedU64, weight); strict > 0 tie-break. |
| `_dijkstraStyleTrajectory` | internal | `L154` | `10` | `(barPosteriors, styles, switchPenalty, crossEraBonus) -> tuple[list[str], list[float], float]` | Exact min-cost style trajectory across bars using vectorized forward+backward NumPy Viterbi. |
| `_blendTop2AndKde` | internal | `L179` | `1` | `(perTop2, perKde, priorVec) -> np.ndarray` | Blend prior-corrected sharpened top-2 with prior-corrected KDE using log-sum-exp stabilization. |
| `_computeSingleStyleConsensus` | internal | `L199` | `4` | `(dIntB1, rawKde, availableStyles, restrictedSingleStyle) -> float` | - |
| `_computeBarSoftAlpha` | internal | `L210` | `5` | `(dIntB1, rawKde, availableStyles, timeSigNum, totalNodes, timeSigDen, restrictedSingleStyle)...` | - |
| `_computeAllBarSoftMetrics` | internal | `L235` | `5` | `(measureNumbers, b1NormsByBar, rawB1KdeByBar, availableStyles, timeSigNum, totalNodes, timeS...` | - |
| `_accumulateUniverseVotes` | internal | `L252` | `12` | `(orderedNodes, universeStore, availableStyles, stylePriorWeight, effTopKAll, effTopKB1, effV...` | - |
| `_buildBarPosteriors` | internal | `L303` | `4` | `(measureNumbers, votesByBar, availableStyles) -> list[dict[str, float]]` | - |
| `_barProtectsChromaticHarmony` | internal | `L318` | `8` | `(st, barNodes) -> bool` | - |
| `_barRateStats` | internal | `L327` | `3` | `(barNodes) -> tuple[int, float, float]` | - |
| `_barAcousticCharacterSymbol` | internal | `L334` | `4` | `(st, barNodes, tempoBpm, keyMode) -> str` | - |
| `_buildBarLocalContext` | internal | `L349` | `14` | `(graph, measureNumbers) -> tuple[dict[int, float], dict[int, str]]` | - |
| `_assemblePiecewiseDnaBars` | internal | `L373` | `15` | `(measureNumbers, chosenStyles, recursiveConfs, barPosteriors, matchesByBar, nodesByBar, avai...` | - |
| `_universeSearchParams` | internal | `L415` | `9` | `(manifest, availableStyles, topK, vebKeyRadius) -> tuple[dict[str, float], int, int, int]` | - |
| `_summarizeSongProfile` | internal | `L428` | `15` | `(pieceId, digest, chosenStyles, recursiveConfs, totalDijkstraCost, assembled, alphaBar) -> S...` | - |
| `_loadValidatedManifest` | internal | `L461` | `10` | `(universeStore, preset) -> tuple[UniverseManifest, list[str]]` | - |
| `_resolveEffectiveStyles` | internal | `L475` | `12` | `(universeStore, orderedNodes, availableStyles, allowedStyles) -> tuple[list[str], set[str] \...` | - |
| `solveSongDna` | **public** | `L490` | `7` | `(graph, preset, universeStore, audio, sampleRate, calibrationStore, dynamicKey, cqtCfg, piec...` | Stage 3++ Part C: Dynamic Per-Song Queue + Masked Joint Universe Lookup + Dijkstra. |
| `summarizeSoftDna` | **public** | `L538` | `4` | `(profile) -> SoftDnaSummary` | - |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [45. DNA Universe Store & Laplace Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) | Next: [47. External Corpus Builder & Parsers](47-External-Corpus-Builder-And-Score-Parsers.md)
