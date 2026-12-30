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

### Domain-3 Live Canonical Exemplar Election, Tight-Medoid Clustering & Track-A KM-Damped GAT (`W4B-01..04`)

`BarNodeMatrix.py` and `NeuralDnaHeads.py` partition bars into tight complete-linkage medoid equivalence classes $\mathcal{C}_g$ (preventing single-linkage transitive chaining), elect the **cleanest canonical writing anchor bar** $m^* = \arg\max_{m \in \mathcal{C}_g} w_{\text{anchor}}(m)$, emit targeted dirty-bar sibling conflict probes ($A_{m, m^*} \ge 0.78$) into `StateTensor.dnaSiblingConflictProbes` (for `W6-AB`), and diffuse strictly bounded 4-channel soft priors (`Grid +-0.045`, `ChordCardinality`, `HandSymmetry +-2.5`, `Ornament +-0.35`, **0 raw pitch mutation**) via `DampedBeliefReinforcement.runTrackABarNodeBeliefPropagation` (`BETA_SUM = 0.80`, `KM_LAMBDA = 0.5`, `K <= 3`, spectral-normed `DNA-H3` with $L \le 0.75 < 1$) across `CandidateNoteGraph.barNodePriors` (`0` circular imports):

$$
w_{\text{anchor}}(m) = \underbrace{\exp\!\big(-d_{\text{DNA}}(m)/\tau_{\text{DNA}}\big)}_{\text{External DNA Cleanliness}} \cdot \underbrace{\bar{P}_{\text{onset}}(m)}_{\text{Transkun Confidence}} \cdot \underbrace{\exp\!\big(-r_{\text{CQT}}(m)/\tau_r\big)}_{\text{Bus Residual Cleanliness}} \cdot \underbrace{\frac{\sum_{k \in \mathcal{C}_g} A^{(0)}_{m,k}}{|\mathcal{C}_g|}}_{\text{Graph Centrality}}
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 5B: Stage 3++ vEB DNA**
- **Owned Tree Nodes**: `5` module(s) (`BarNodeMatrix.py, Benchmark.py, DNABridge.py, DNASolver.py, NeuralDnaHeads.py`)
- **Graphify Community Membership**: `Community 0`, `Community 10`, `Community 16`, `Community 23`, `Community 45`, `Community 55`, `Community 185`
- **Live AST Footprint**: `133` Graphify symbol nodes, `1299` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_dna___init___py["__init__.py (14)"]
    UP_engine_PipelineRefinement_py["PipelineRefinement.py (12)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (10)"]
    UP_engine_PipelineRMSExport_py["PipelineRMSExport.py (7)"]
    UP_engine_Pipeline_py["Pipeline.py (5)"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (5)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_dna_BarNodeMatrix_py["BarNodeMatrix.py"]
    OW_engine_dna_Benchmark_py["Benchmark.py"]
    OW_engine_dna_DNABridge_py["DNABridge.py"]
    OW_engine_dna_DNASolver_py["DNASolver.py"]
    OW_engine_dna_NeuralDnaHeads_py["NeuralDnaHeads.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (69)"]
    DN_engine_dna_VEBUniverse_py["VEBUniverse.py (22)"]
    DN_engine_SchemaBase_py["SchemaBase.py (18)"]
    DN_engine_structure_BarGridSSOT_py["BarGridSSOT.py (15)"]
    DN_engine_Config_py["Config.py (14)"]
    DN_engine_dna_VEBTree_py["VEBTree.py (10)"]
  end
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_dna_BarNodeMatrix_py
  OW_engine_dna_BarNodeMatrix_py --> DN_engine_Schema_py
  OW_engine_dna_BarNodeMatrix_py --> DN_engine_dna_VEBTree_py
  OW_engine_dna_BarNodeMatrix_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_dna_BarNodeMatrix_py --> DN_engine_SchemaBase_py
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
  OW_engine_dna_DNABridge_py --> OW_engine_dna_DNASolver_py
  UP_engine_PipelineRMSExport_py --> OW_engine_dna_DNASolver_py
  UP_engine_PipelineRefinement_py --> OW_engine_dna_DNASolver_py
  UP_engine_dna___init___py --> OW_engine_dna_DNASolver_py
  UP_engine_Pipeline_py --> OW_engine_dna_DNASolver_py
  OW_engine_dna_BarNodeMatrix_py --> OW_engine_dna_DNASolver_py
  OW_engine_dna_Benchmark_py --> OW_engine_dna_DNASolver_py
  OW_engine_dna_DNASolver_py --> DN_engine_dna_VEBUniverse_py
  OW_engine_dna_DNASolver_py --> DN_engine_SchemaBase_py
  OW_engine_dna_DNASolver_py --> DN_engine_Schema_py
  OW_engine_dna_DNASolver_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_dna_DNASolver_py --> DN_engine_Config_py
  OW_engine_dna_BarNodeMatrix_py --> OW_engine_dna_NeuralDnaHeads_py
  OW_engine_dna_NeuralDnaHeads_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/dna/__init__.py` | `14` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/PipelineRefinement.py` | `12` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineFrontend.py` | `10` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRMSExport.py` | `7` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/Pipeline.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/CoupledGraphRunner.py` | `5` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextArbitrator.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextIdiomPriors.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `69` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/dna/VEBUniverse.py` | `22` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/SchemaBase.py` | `18` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/structure/BarGridSSOT.py` | `15` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/Config.py` | `14` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/dna/VEBTree.py` | `10` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/dna/Schema.py` | `9` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/calibration/DeTailStore.py` | `6` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/conductor/ChordClusterSSOT.py` | `6` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/coupled/DomainFusionContract.py` | `5` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/dna/CSRIndex.py` | `5` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/calibration/MuseScoreOracle.py` | `4` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/SymbolicCatalog.py` | `3` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/coupled/StateTensor.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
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
| `tests/test_w4b_domain3_dna_matrix_and_kmgat.py` | `40` |
| `tests/test_dna_solver_unit.py` | `28` |
| `tests/test_dna_bridge_unit.py` | `26` |
| `tests/test_w4d2_10_domain3_and_urtext.py` | `15` |
| `tests/test_sprint10_dna_byok_closedloop_rms.py` | `12` |
| `tests/test_w4d_core_remediation.py` | `12` |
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
| `engine/dna/BarNodeMatrix.py` | `engine.dna.BarNodeMatrix` | `530` | `12` | `C55` | `285` | `15` | `1` | `5` / `22` |
| `engine/dna/Benchmark.py` | `engine.dna.Benchmark` | `411` | `13` | `C45` | `211` | `2` | `2` | `2` / `17` |
| `engine/dna/DNABridge.py` | `engine.dna.DNABridge` | `459` | `13` | `C16` | `274` | `0` | `1` | `5` / `24` |
| `engine/dna/DNASolver.py` | `engine.dna.DNASolver` | `548` | `15` | `C0` | `367` | `5` | `4` | `2` / `20` |
| `engine/dna/NeuralDnaHeads.py` | `engine.dna.NeuralDnaHeads` | `267` | `9` | `C55` | `162` | `11` | `1` | `3` / `12` |

### `engine/dna/BarNodeMatrix.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `TAU_A_AFFINITY` | `L22` | `0.12` |
| `TAU_DNA_ANCHOR` | `L23` | `0.35` |
| `TAU_CQT_ANCHOR` | `L24` | `0.4` |
| `EQUIV_CLASS_THRESHOLD` | `L25` | `0.68` |
| `SIBLING_CONFLICT_MIN_AFFINITY` | `L26` | `0.78` |
| `TRACK_A_BETA_SUM` | `L27` | `0.65` |
| `TRACK_A_KM_LAMBDA` | `L28` | `0.5` |
| `TRACK_A_MAX_BP_ITERS` | `L29` | `3` |
| `_FAMILY_ORDER_5` | `L30` | `('strings', 'woodwind', 'brass', 'percussion', 'keyboard')` |
| `_WEIGHT_Z` | `L31` | `0.45` |
| `_WEIGHT_C` | `L32` | `0.35` |
| `_WEIGHT_R` | `L33` | `0.2` |
| `_H1_Z_SCALE` | `L34` | `math.sqrt(0.55)` |
| `_H4_Z_SCALE` | `L35` | `math.sqrt(0.45)` |
| `_GRID_ORDER_4` | `L36` | `('1/16', '1/12', '1/24', '1/32')` |

#### Classes & Complete Data Contracts

##### `BarNodeStructuralGraph` (`L40`) — Domain-3 Level-0 (2^k x 2^k) + Level-1 (N x N) Bar-Node Matrix and Rooted Bar-1 vEB Tree.

| Field | Type | Default |
|---|---|---|
| `totalBars` | `int` | `-` |
| `level0Dim` | `int` | `-` |
| `level1Dim` | `int` | `-` |
| `barBounds` | `tuple[tuple[int, float, float], ...]` | `-` |
| `level0Affinity` | `np.ndarray` | `-` |
| `level1Affinity` | `np.ndarray` | `-` |
| `fusedAffinity` | `np.ndarray` | `-` |
| `barEmbeddingsZ` | `np.ndarray` | `-` |
| `barFeaturesX0` | `np.ndarray` | `-` |
| `shelfLogits` | `np.ndarray` | `-` |
| `vebTree` | `RootedVebHierarchy` | `-` |
| `sectionRoots` | `tuple[int, ...]` | `-` |
| `equivalenceClasses` | `dict[int, tuple[int, ...]]` | `-` |
| `anchorWeights` | `dict[int, float]` | `-` |
| `exemplarBarByBar` | `dict[int, int]` | `-` |
| `repriseBridges` | `tuple[tuple[int, int, int, int, float], ...]` | `-` |
| `barStats` | `dict[int, dict[str, Any]]` | `-` |
| `dnaHeads` | `NeuralDnaHeads` | `-` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `decodeStructuralPriors` | **public** | `L62` | `1` | `(xFinal, extOodClamped, kmIters, maxCont, empLip) -> BarNodeStructuralPriors` | - |
| `extractSiblingConflictProbes` | **public** | `L65` | `1` | `(graph) -> list[dict[str, Any]]` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_l2Rows` | internal | `L69` | `1` | `(mat, eps) -> np.ndarray` | - |
| `_resolveBarBounds` | internal | `L74` | `5` | `(graph) -> list[tuple[int, float, float]]` | - |
| `_bucketNotesByBar` | internal | `L85` | `7` | `(notes, bounds) -> dict[int, list[NoteEvent]]` | - |
| `_clusterOnsetsForBar` | internal | `L97` | `1` | `(barNotes, gapSec, localSpb) -> list[list[NoteEvent]]` | - |
| `_familyOnehotFromPreset` | internal | `L102` | `7` | `(preset) -> np.ndarray` | - |
| `_estimateBarGridDist4` | internal | `L116` | `7` | `(clusters, barStart, barDur, beatsInBar) -> np.ndarray` | - |
| `_barHandAndSlotSummary` | internal | `L130` | `9` | `(barNotes, clusters, barStart, barDur) -> tuple[float, float, float, dict[int, set[int]]]` | - |
| `_fillChromaAndRhythm` | internal | `L151` | `2` | `(barNotes, barStart, barDur) -> tuple[np.ndarray, np.ndarray]` | - |
| `_extractOneBarVectors` | internal | `L159` | `11` | `(mNum, barNotes, barStart, barEnd, ornTypesByBar, beatsInBar, familyOnehot5) -> tuple[np.nda...` | - |
| `_computeAffinityMatrix` | internal | `L197` | `1` | `(zNorm, cNorm, rNorm, tauA) -> np.ndarray` | - |
| `_computeLevel1PhraseAffinity` | internal | `L203` | `2` | `(zNorm, cNorm, rNorm, tauA) -> np.ndarray` | - |
| `_buildFusedAffinity` | internal | `L211` | `3` | `(a0Core, a1, zH4, cNorm, rNorm, tauA) -> np.ndarray` | - |
| `_footeNoveltyPeaks` | internal | `L227` | `10` | `(a0Core, a1, formBars) -> list[int]` | - |
| `_clusterEquivalenceClasses` | internal | `L245` | `10` | `(fused, threshold) -> dict[int, tuple[int, ...]]` | - |
| `computeAnchorWeights` | **public** | `L269` | `10` | `(level0Affinity, totalBars, equivalenceClasses, barDnaNorm, barOnsetProb, barCqtResidual, ta...` | Compute canonical exemplar anchor weight w_anchor(m) = exp(-d_DNA/tau)*P_on*exp(-r_CQT/tau)*mean_k A0[m,k]. |
| `_updateOnsetProbsFromPosteriors` | internal | `L287` | `5` | `(pOn, barBounds, posteriors) -> None` | - |
| `_collectBarQualitySignals` | internal | `L299` | `11` | `(graph, barBounds, barStats, songDna, stateTensor) -> tuple[dict[int, float], dict[int, floa...` | - |
| `_buildRepriseBridges` | internal | `L314` | `8` | `(veb, fused, equivalenceClasses) -> tuple[tuple[int, int, int, int, float], ...]` | - |
| `extractSiblingConflictProbes` | **public** | `L335` | `9` | `(graph, barMatrix, *, minAffinity) -> list[dict[str, Any]]` | Detect dirty bars (A[m, m*] >= 0.78) missing attacks/chords present in exemplar m* (for W6-AB). |
| `buildBarNodeMatrix` | **public** | `L363` | `9` | `(graph, preset, *, songDna, stateTensor, dnaHeads, tauA) -> BarNodeStructuralGraph` | Build Domain-3 Level-0 (2^k x 2^k) + Level-1 (N x N) matrices, Rooted Bar-1 vEB tree, and anchor weights. |
| `_attachHighS0Pitches` | internal | `L421` | `10` | `(barStats, bounds, stateTensor) -> None` | - |
| `_quarantineCadenzaRows` | internal | `L435` | `4` | `(fused, ornByBar, totalBars) -> None` | - |
| `_isVariedReprise` | internal | `L441` | `5` | `(curSt, exSt) -> bool` | - |
| `_transposedSplitPitch` | internal | `L448` | `7` | `(curSt, exSt) -> float` | - |
| `_normalizedExemplarGridProbs` | internal | `L458` | `4` | `(xEx) -> list[float]` | - |
| `decodeBarNodeStructuralPriors` | **public** | `L464` | `12` | `(barMatrix, xFinal, extOodClamped, kmIters, maxCont, empLip) -> BarNodeStructuralPriors` | Decode bounded sign-consistent 4-channel soft priors from KM-propagated exemplar states (0 pitch mutation). |
| `runTrackABarNodeBeliefPropagation` | **public** | `L505` | `9` | `(graph, barMatrix, *, songDna, stateTensor, dnaHeads, nIters, dampingLambda) -> tuple[BarNod...` | Track-A APPNP-teleported KM-damped Banach GAT propagation (`A >= 0.72` pruned, `beta <= 0.65`, 0 pitch mutation). |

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

##### `DNAHarmonicJudgment(CamelModel)` (`L64`) — Sprint 10 (`F29`) DNA + Populis Motif-Anchor Harmonic Verdict for a single acoustic anomaly.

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
| `effectiveChromaticTolerance` | **public** | `L16` | `3` | `(dna) -> float` | - |
| `adaptPriorToDna` | **public** | `L25` | `3` | `(prior, dna) -> OrchestrationPrior` | - |
| `isProtectedNoteOvercorrection` | **public** | `L37` | `9` | `(noteOnsetSec, oldMidiPitch, allowedMin, allowedMax, tempoBpm, timeSigNum, timeSigDen, dna,...` | True if editing an already-playable note in a DNA-protected bar (aligned via BarGridSSOT). |
| `_localKeyScalePcs` | internal | `L80` | `4` | `(fifths, mode) -> set[int]` | Return allowed diatonic + harmonic/melodic-minor pitch classes for `(fifths, mode)`. |
| `_barPitchClasses` | internal | `L89` | `5` | `(graph) -> tuple[dict[int, dict[int, int]], dict[int, set[int]]]` | Bucket note pitch counts & pitch classes per 1-based measure via BarGridSSOT. |
| `_bestTranspositionShift` | internal | `L112` | `8` | `(curPcs, anchorPcs) -> tuple[int, float]` | Find cyclic pitch-class transposition `sh` in 0..11 maximizing overlap with anchor bar. |
| `_pickBestOctaveTransposition` | internal | `L125` | `8` | `(sh, curMidis, ancMidis) -> int` | Choose signed semitone shift `sh + 12*k` maximizing exact MIDI overlap (supports +12 octave & +7 dominant). |
| `_resolveAnchorInfo` | internal | `L143` | `6` | `(mNum, anchors, barPcs, barMidis) -> tuple[int \| None, int, set[int], set[int]]` | - |
| `_swapAcousticStrong` | internal | `L157` | `3` | `(sw) -> bool` | - |
| `_swapVerdictAndReason` | internal | `L165` | `12` | `(sw, mNum, pFrom, pTo, keyLabel, inScale, anchor, protected) -> tuple[str, str]` | - |
| `_judgePairedSwap` | internal | `L187` | `5` | `(sw, graph, protectedBars, anchors, barPcs, barMidis) -> DNAHarmonicJudgment` | - |
| `_anchorMissingSupport` | internal | `L209` | `7` | `(anc, p, ancPcs, ancMidis, surplusDb, coh) -> tuple[bool, bool]` | - |
| `_judgeMissingNote` | internal | `L221` | `7` | `(mc, graph, anchors, barPcs, barMidis) -> DNAHarmonicJudgment` | - |
| `_isHardAcousticVacuum` | internal | `L247` | `6` | `(sc) -> bool` | - |
| `_spuriousVerdictAndReason` | internal | `L254` | `9` | `(sc, mNum, p, inSc, anc, ancAbsent, isProt) -> tuple[str, str]` | - |
| `_judgeSpuriousNote` | internal | `L270` | `8` | `(sc, graph, protectedBars, anchors, barPcs, barMidis, ornamentProtectedBars) -> DNAHarmonicJ...` | - |
| `_externalDnaProtectedBars` | internal | `L291` | `3` | `(songDna) -> set[int]` | - |
| `judgeAnomaliesWithDnaAndPopulis` | **public** | `L297` | `13` | `(graph, eigenByokCtx, songDna, flaggedMeasures) -> tuple[list[DNAHarmonicJudgment], list[dic...` | - |
| `_buildMotifComparisons` | internal | `L322` | `4` | `(targetBars, anchors, barPcs, barMidis) -> list[dict[str, Any]]` | - |
| `_canApplyTripleSwap` | internal | `L342` | `9` | `(j, n, sw, spec) -> bool` | - |
| `_isB7LoudVacuumGhost` | internal | `L355` | `4` | `(deficit, h1, sc) -> bool` | - |
| `_hasStrongS0Veto` | internal | `L360` | `2` | `(sc) -> bool` | - |
| `_canApplyTripleDelete` | internal | `L365` | `13` | `(j, n, sc, isProt) -> bool` | - |
| `_indexCandidatesByNote` | internal | `L377` | `5` | `(ctx, key) -> dict[int, dict[str, Any]]` | - |
| `_hasSimultaneousUnison` | internal | `L387` | `5` | `(notes, skipIdx, instId, targetPitch, onsetSec) -> bool` | - |
| `_applySwapJudgments` | internal | `L394` | `9` | `(judgments, notes, swapByIdx, instMap) -> set[int]` | - |
| `_applyDeleteJudgments` | internal | `L412` | `8` | `(judgments, notes, spuriousByIdx, swappedIndices) -> set[int]` | - |
| `applyDnaHarmonicPruning` | **public** | `L426` | `8` | `(graph, preset, judgments, eigenByokCtx) -> tuple[CandidateNoteGraph, int, int]` | Deterministic Triple-Judge Harmonic Repair (0 LLM tokens, ultra-conservative, swap-before-delete). |
| `_rebuildPrunedGraph` | internal | `L446` | `6` | `(graph, preset, notes, deleteIndices) -> CandidateNoteGraph` | - |

### `engine/dna/DNASolver.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LOGGER` | `L23` | `logging.getLogger(__name__)` |
| `_STYLE_CHROMATIC_BASE_TOLERANCE` | `L25` | `{'bach': 0.18, 'mozart': 0.2, 'chopin': 0.52, 'liszt': 0.72, 'mahler': 0.68, 'extended_modern': 0.95}` |
| `_BROAD_ERA_MAP` | `L29` | `{'baroque': 'baroque', 'classical': 'classical', 'romantic_lyric': 'romantic', 'romantic_virtuoso': 'romantic', 'late_romantic': 'romantic', 'modern_extended': 'modern'}` |
| `_CHROMATIC_STYLE_KEYWORDS` | `L34` | `('atonal', 'serial', 'dodecaphon', 'twelve_tone', 'bartok', 'scriabin', 'prokofiev', 'debussy', 'ravel', 'modern', 'expressionis', 'late_romantic', 'chromatic', 'jazz', 'bebop', 'fusion', 'prog')` |
| `_BIT_SHIFTS_U64` | `L39` | `np.arange(64, dtype=np.uint64)` |

#### Classes & Complete Data Contracts

##### `BarPairMatch(CamelModel)` (`L42`) — Single (bar, instrument) pairing against the invariant vEB blackbox universe.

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

##### `StyleTransition(CamelModel)` (`L58`)

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `Field(ge=1)` |
| `fromStyle` | `str` | `-` |
| `toStyle` | `str` | `-` |
| `confidence` | `float` | `Field(ge=0.0, le=1.0)` |

##### `BarDNAResult(CamelModel)` (`L65`) — Dijkstra-smoothed stylistic DNA assignment for one measure of the target song.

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

##### `SongDNAProfile(CamelModel)` (`L84`) — Dynamic, song-specific Music DNA synthesized across the invariant vEB universe via Dijkstra.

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
| `_styleEra` | internal | `L109` | `2` | `(styleLabel) -> str` | - |
| `_styleBroadEra` | internal | `L113` | `4` | `(styleLabel) -> str` | Map style to broad historical era without collapsing unrelated external styles together. |
| `_styleChromaticTolerance` | internal | `L128` | `4` | `(styleLabel) -> float` | - |
| `_accumulatePiecewiseBitstring` | internal | `L135` | `6` | `(weightedPairs) -> tuple[int, float]` | Symmetric 50/50 bipolar bit-votes across (targetU64, matchedU64, weight); strict > 0 tie-break. |
| `_dijkstraStyleTrajectory` | internal | `L155` | `10` | `(barPosteriors, styles, switchPenalty, crossEraBonus) -> tuple[list[str], list[float], float]` | Exact min-cost style trajectory across bars using vectorized forward+backward NumPy Viterbi. |
| `_blendTop2AndKde` | internal | `L180` | `1` | `(perTop2, perKde, priorVec) -> np.ndarray` | Blend prior-corrected sharpened top-2 with prior-corrected KDE using log-sum-exp stabilization. |
| `_computeSingleStyleConsensus` | internal | `L200` | `4` | `(dIntB1, rawKde, availableStyles, restrictedSingleStyle) -> float` | - |
| `_computeBarSoftAlpha` | internal | `L211` | `5` | `(dIntB1, rawKde, availableStyles, timeSigNum, totalNodes, timeSigDen, restrictedSingleStyle)...` | - |
| `_computeAllBarSoftMetrics` | internal | `L236` | `5` | `(measureNumbers, b1NormsByBar, rawB1KdeByBar, availableStyles, timeSigNum, totalNodes, timeS...` | - |
| `_accumulateUniverseVotes` | internal | `L253` | `12` | `(orderedNodes, universeStore, availableStyles, stylePriorWeight, effTopKAll, effTopKB1, effV...` | - |
| `_buildBarPosteriors` | internal | `L304` | `4` | `(measureNumbers, votesByBar, availableStyles) -> list[dict[str, float]]` | - |
| `_barProtectsChromaticHarmony` | internal | `L319` | `8` | `(st, barNodes) -> bool` | - |
| `_barRateStats` | internal | `L328` | `3` | `(barNodes) -> tuple[int, float, float]` | - |
| `_barAcousticCharacterSymbol` | internal | `L335` | `4` | `(st, barNodes, tempoBpm, keyMode, beatsPerBar) -> str` | - |
| `_buildBarLocalContext` | internal | `L350` | `14` | `(graph, measureNumbers) -> tuple[dict[int, float], dict[int, str]]` | - |
| `_assemblePiecewiseDnaBars` | internal | `L374` | `13` | `(measureNumbers, chosenStyles, recursiveConfs, barPosteriors, matchesByBar, nodesByBar, avai...` | - |
| `_universeSearchParams` | internal | `L417` | `9` | `(manifest, availableStyles, topK, vebKeyRadius) -> tuple[dict[str, float], int, int, int]` | - |
| `_summarizeSongProfile` | internal | `L430` | `15` | `(pieceId, digest, chosenStyles, recursiveConfs, totalDijkstraCost, assembled, alphaBar) -> S...` | - |
| `_loadValidatedManifest` | internal | `L463` | `11` | `(universeStore, preset) -> tuple[UniverseManifest, list[str]]` | - |
| `_resolveEffectiveStyles` | internal | `L477` | `12` | `(universeStore, orderedNodes, availableStyles, allowedStyles) -> tuple[list[str], set[str] \...` | - |
| `solveSongDna` | **public** | `L492` | `7` | `(graph, preset, universeStore, audio, sampleRate, calibrationStore, dynamicKey, cqtCfg, piec...` | Stage 3++ Part C: Dynamic Per-Song Queue + Masked Joint Universe Lookup + Dijkstra. |
| `summarizeSoftDna` | **public** | `L539` | `5` | `(profile) -> SoftDnaSummary` | - |

### `engine/dna/NeuralDnaHeads.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `DEFAULT_DNA_HEADS_MODEL_PATH` | `L14` | `Path(__file__).resolve().parents[2] / 'data' / 'models' / 'dna_domain3_v2.npz'` |
| `DNA_H1_IN_DIM` | `L15` | `75` |
| `DNA_H1_OUT_DIM` | `L16` | `64` |
| `DNA_H1_NUM_SHELVES` | `L17` | `18` |
| `DNA_H4_IN_DIM` | `L18` | `24` |
| `DNA_H4_OUT_DIM` | `L19` | `32` |
| `DNA_H3_NODE_DIM` | `L20` | `16` |
| `DNA_H3_Z_DIM` | `L21` | `DNA_H1_OUT_DIM + DNA_H4_OUT_DIM` |
| `DNA_H3_LIPSCHITZ_CAP` | `L22` | `0.75` |
| `_IC_BUCKET` | `L23` | `{1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 3}` |
| `_REQUIRED_NPZ_KEYS` | `L24` | `('h1_w1', 'h1_b1', 'h1_ln1_w', 'h1_ln1_b', 'h1_w2', 'h1_b2', 'h1_ln2_w', 'h1_ln2_b', 'h1_w3', 'h1_b3', 'h1_shelf_w', 'h1_shelf_b', 'h3_wq', 'h3_wk', 'h3_wv', 'h3_bv', 'h3_wmid', 'h3_bmid', 'h3_wout', 'h3_bout', 'h4_w1...` |

#### Classes & Complete Data Contracts

##### `NeuralDnaHeads` (`L158`) — Pure-NumPy runtime for Domain-3 DNA-H1 (Switchbar), DNA-H3 (Spectral-Normed GAT), and DNA-H4 (Motif).

| Field | Type | Default |
|---|---|---|
| `weights` | `dict[str, np.ndarray] \| None` | `-` |
| `isTrained` | `bool` | `-` |
| `empiricalLipschitz` | `float` | `-` |
| `fallbackH1Proj` | `np.ndarray` | `-` |
| `fallbackH4Proj` | `np.ndarray` | `-` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `encodeSwitchbarH1` | **public** | `L167` | `5` | `(feats75) -> tuple[np.ndarray, np.ndarray]` | - |
| `encodeMotifH4` | **public** | `L182` | `5` | `(contour24) -> np.ndarray` | - |
| `computeAttentionMatrix` | **public** | `L194` | `3` | `(affinity, embZ) -> np.ndarray` | - |
| `propagateGatH3` | **public** | `L199` | `6` | `(nodeX, affinity, embZ, precomputedP) -> np.ndarray` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_gelu` | internal | `L32` | `1` | `(x) -> np.ndarray` | - |
| `_layerNorm` | internal | `L36` | `1` | `(x, weight, bias, eps) -> np.ndarray` | - |
| `_l2NormalizeRows` | internal | `L42` | `1` | `(x, eps) -> np.ndarray` | - |
| `_spectralNorm2` | internal | `L47` | `3` | `(mat) -> float` | - |
| `_clusterBarOnsetsSimple` | internal | `L54` | `1` | `(notes, gapSec, localSpb) -> list[list[NoteEvent]]` | - |
| `_fillMelodicStepContour` | internal | `L59` | `5` | `(out, clusters) -> None` | - |
| `_fillChordIntervalClasses` | internal | `L72` | `8` | `(out, clusters) -> int` | - |
| `_fillRhythmTexture` | internal | `L91` | `4` | `(out, clusters, nNotes, polyClusters, barStart, barEnd, beatsInBar) -> None` | - |
| `extractTranspositionInvariantContour24` | **public** | `L112` | `2` | `(barNotes, barStartSec, barEndSec, beatsInBar) -> np.ndarray` | Extract 24D strictly pitch-interval-invariant motif contour vector (exact under p -> p + dp). |
| `_orthogonalProjection` | internal | `L127` | `3` | `(inDim, outDim, seed) -> np.ndarray` | - |
| `_symmetricNormalizedAttention` | internal | `L133` | `4` | `(affinity, embZ, wq, wk) -> np.ndarray` | - |
| `verifyEmpiricalLipschitzBound` | **public** | `L211` | `6` | `(heads, affinity, embZ, *, nTrials, seed) -> float` | Empirically bound Lip_X(DNA-H3) over random perturbations against the fixed graph attention. |
| `_buildFallbackHeads` | internal | `L229` | `1` | `() -> NeuralDnaHeads` | - |
| `_validateTrainedWeights` | internal | `L237` | `9` | `(loaded) -> float` | - |
| `loadNeuralDnaHeads` | **public** | `L249` | `6` | `(modelPath) -> NeuralDnaHeads` | Load pure-NumPy Domain-3 DNA heads from `.npz` (fallback when default absent; fail-loud on corrupt file). |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [45. DNA Universe Store & Laplace Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) | Next: [47. External Corpus Builder & Parsers](47-External-Corpus-Builder-And-Score-Parsers.md)
