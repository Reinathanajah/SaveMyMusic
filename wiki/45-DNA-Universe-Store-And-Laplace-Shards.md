# 45. DNA Universe Store, CSR-IVF Index, 18-Instrument Taxonomy, BarPacker & Laplace Shards

> Seven-module Stage 3++ DNA storage & indexing core: `VEBUniverse.py`, `CSRIndex.py`, `CSRIndexIO.py`, `InstrumentTaxonomy.py`, `BarPacker.py`, `BarPackerFeatures.py`, and `LaplaceShard.py`.

## Seven-Module Stage 3++ DNA Storage & Feature Core

1. **`engine/dna/BarPacker.py` & `engine/dna/BarPackerFeatures.py`**: Pack every measure into audio-free 48D 3-Basis footprints with fractional downbeat interpolation, log-compressed density, onset-cluster polyphony, contour/interval histograms, and zero Basis-3 live-audio leakage.
2. **`engine/dna/LaplaceShard.py`**: Models top-8 partial amplitudes, exponential damping rates $\sigma_k < 0$, vibrato excursions $\Delta\omega_k$, and `onsetSharpness` in the complex Laplace plane.
3. **`engine/dna/VEBUniverse.py`**: Manages SHA-256 tamper-evident `.smmdna` SQLite stores (`dna_universe.smmdna` `37,614` rows; `dna_universe_piano.smmdna` `28,174` rows).
4. **`engine/dna/CSRIndex.py` & `engine/dna/CSRIndexIO.py`**: Compile and cache uncompressed binary CSR-sorted `float16` IVF indices (`< 10 ms` cold load, single-GEMM batch Euclidean distance, macro-family shelf selection `selectActiveStyleShelves`).
5. **`engine/dna/InstrumentTaxonomy.py`**: Defines `18` canonical physical instruments (`TOTAL_PROTOTYPE_BUDGET = 43,800`, `UNPITCHED_RHYTHMIC_MASK_48`), Tier-A Public Domain & `0%` holdout gating, Empirical-Bayes shrinkage, and `compileUniverseV2` (ready to wire live as Domain-3 `DNA-H1` Multi-Shelf Switchbar!).

## Mathematical Formulations & CSR-IVF `fp16` Single-GEMM Retrieval, 18-Instrument Taxonomy & Multi-Shelf Switchbar

`VEBUniverse.py`, `CSRIndex.py`, `CSRIndexIO.py`, `InstrumentTaxonomy.py`, `LaplaceShard.py`, `BarPacker.py`, and `BarPackerFeatures.py` pack measures into `48`-D audio-free planar footprints (`Basis1` 20D melody/rhythm + `Basis2` 12D ornament/dynamics + `Basis3` 16D family/timbre) indexed in a **CSR-sorted `float16` IVF matrix** `U_x` (`< 10 ms` cold load):

$$
D_{M}(Q, U_x)^2 = \frac{1}{W_M} \left( \|Q_M\|_2^2 + \|U_{x,M}\|_2^2 - 2\, Q_M U_{x,M}^\top \right), \qquad Q_M = \tilde{Q} \odot \sqrt{\mathbf{w}_M}
$$

- **Audio-Free Symbolic Feature Packing (`BarPacker.py` & `BarPackerFeatures.py`)**:
  - **Log-Compressed Note Density**: Prevents virtuoso passages from saturating at `1.0`:

$$
\rho_{\log}(m) = \operatorname{clip}\!\left(\frac{\log(1 + N_{\text{bar}})}{\log(1 + 32)},\; 0,\; 1\right)
$$

  - **Zero `Basis3` Live-Audio Leak**: Builds deterministic family-profile harmonics (`wComplex = 0.0` during style matching), eliminating `+73.4%` live-vs-MS4 distance drift; `LaplaceShard.py` extracts complex partial damping `s_k = sigma_k + j Delta_omega_k` separately for acoustic timbre diagnostics.
- **18-Instrument Branched Taxonomy & `CompiledUniverseV2` (`InstrumentTaxonomy.py`, `S07 / WP-E1`)**: Defines `18` canonical `uint8` physical instruments (`TOTAL_PROTOTYPE_BUDGET = 43,800 <= 50,000`, `UNPITCHED_RHYTHMIC_MASK_48` for `instId = 18`), enforces **Tier-A Global Public Domain** (`deathYear <= 1955` and `pubYear <= 1930`, or `CC0`), `0%` holdout leakage, `K >= 5` pioneer floor, `<= 250/composer` cap, and **Empirical-Bayes family shrinkage** when `N_inst < 400`:

$$
\alpha_{\text{inst}} = \frac{N_{\text{inst}}}{N_{\text{inst}} + 250}, \qquad S_{\text{EB}} = \alpha_{\text{inst}} \, S_{\text{inst}} + (1 - \alpha_{\text{inst}}) \, S_{\text{family}}
$$

- **Domain-3 Live Implementation (`W4B-02`, `NeuralDnaHeads.py` + `scripts/TrainDnaDomain3Heads.py`)**: Trains `DNA-H1` (`114.7K` params, 64D contrastive Switchbar + full 18-shelf hard-negative mining), `DNA-H3` (`82.4K` params, spectral-normed symmetric-attention KM-GAT with empirical Lipschitz $L \le 0.75 < 1$), and `DNA-H4` (`37.2K` params, 24D pitch-interval-invariant transposition-tolerant motif encoder) exported to pure-NumPy `data/models/dna_domain3_v2.npz` (`< 15 ms` CPU inference) and compiles `data/dna_universe_v2.smmdna` via `compileUniverseV2` (`0%` holdout leaks).

## Graphify Tree Observability

- **Architectural Layer**: **Layer 5B: Stage 3++ vEB DNA**
- **Owned Tree Nodes**: `7` module(s) (`BarPacker.py, BarPackerFeatures.py, CSRIndex.py, CSRIndexIO.py, InstrumentTaxonomy.py, LaplaceShard.py, VEBUniverse.py`)
- **Graphify Community Membership**: `Community 0`, `Community 5`, `Community 23`, `Community 26`, `Community 41`, `Community 46`, `Community 60`, `Community 83`, `Community 95`, `Community 171`, `Community 182`
- **Live AST Footprint**: `156` Graphify symbol nodes, `1546` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_dna___init___py["__init__.py (28)"]
    UP_engine_dna_DNASolver_py["DNASolver.py (22)"]
    UP_engine_dna_CorpusBuilder_py["CorpusBuilder.py (13)"]
    UP_engine_dna_Benchmark_py["Benchmark.py (8)"]
    UP_engine_Pipeline_py["Pipeline.py (5)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (4)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_dna_BarPacker_py["BarPacker.py"]
    OW_engine_dna_BarPackerFeatures_py["BarPackerFeatures.py"]
    OW_engine_dna_CSRIndex_py["CSRIndex.py"]
    OW_engine_dna_CSRIndexIO_py["CSRIndexIO.py"]
    OW_engine_dna_InstrumentTaxonomy_py["InstrumentTaxonomy.py"]
    OW_engine_dna_LaplaceShard_py["LaplaceShard.py"]
    OW_engine_dna_VEBUniverse_py["VEBUniverse.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (66)"]
    DN_engine_dna_Schema_py["Schema.py (31)"]
    DN_engine_Config_py["Config.py (20)"]
    DN_engine_structure_BarGridSSOT_py["BarGridSSOT.py (15)"]
    DN_engine_dna_BitstringCodec_py["BitstringCodec.py (12)"]
    DN_engine_conductor_ChordClusterSSOT_py["ChordClusterSSOT.py (6)"]
  end
  UP_engine_dna_CorpusBuilder_py --> OW_engine_dna_BarPacker_py
  UP_engine_dna_DNASolver_py --> OW_engine_dna_BarPacker_py
  UP_engine_dna___init___py --> OW_engine_dna_BarPacker_py
  OW_engine_dna_BarPacker_py --> DN_engine_Schema_py
  OW_engine_dna_BarPacker_py --> DN_engine_structure_BarGridSSOT_py
  OW_engine_dna_BarPacker_py --> DN_engine_Config_py
  OW_engine_dna_BarPacker_py --> DN_engine_dna_Schema_py
  OW_engine_dna_BarPacker_py --> DN_engine_dna_BitstringCodec_py
  OW_engine_dna_BarPacker_py --> DN_engine_conductor_ChordClusterSSOT_py
  OW_engine_dna_BarPacker_py --> OW_engine_dna_BarPackerFeatures_py
  UP_engine_dna___init___py --> OW_engine_dna_BarPackerFeatures_py
  OW_engine_dna_BarPackerFeatures_py --> DN_engine_Schema_py
  OW_engine_dna_BarPackerFeatures_py --> DN_engine_dna_Schema_py
  OW_engine_dna_BarPackerFeatures_py --> DN_engine_conductor_ChordClusterSSOT_py
  OW_engine_dna_VEBUniverse_py --> OW_engine_dna_CSRIndex_py
  OW_engine_dna_InstrumentTaxonomy_py --> OW_engine_dna_CSRIndex_py
  UP_engine_dna_DNASolver_py --> OW_engine_dna_CSRIndex_py
  UP_engine_dna___init___py --> OW_engine_dna_CSRIndex_py
  OW_engine_dna_CSRIndex_py --> DN_engine_dna_BitstringCodec_py
  OW_engine_dna_CSRIndex_py --> OW_engine_dna_CSRIndexIO_py
  UP_engine_dna___init___py --> OW_engine_dna_InstrumentTaxonomy_py
  OW_engine_dna_InstrumentTaxonomy_py --> DN_engine_dna_BitstringCodec_py
  OW_engine_dna_BarPacker_py --> OW_engine_dna_LaplaceShard_py
  UP_engine_dna___init___py --> OW_engine_dna_LaplaceShard_py
  OW_engine_dna_LaplaceShard_py --> DN_engine_Schema_py
  OW_engine_dna_LaplaceShard_py --> DN_engine_Config_py
  OW_engine_dna_LaplaceShard_py --> DN_engine_dna_Schema_py
  UP_engine_dna_DNASolver_py --> OW_engine_dna_VEBUniverse_py
  UP_engine_dna_Benchmark_py --> OW_engine_dna_VEBUniverse_py
  UP_engine_dna_CorpusBuilder_py --> OW_engine_dna_VEBUniverse_py
  UP_engine_Pipeline_py --> OW_engine_dna_VEBUniverse_py
  UP_engine_PipelineFrontend_py --> OW_engine_dna_VEBUniverse_py
  UP_engine_dna___init___py --> OW_engine_dna_VEBUniverse_py
  OW_engine_dna_VEBUniverse_py --> DN_engine_dna_Schema_py
  OW_engine_dna_VEBUniverse_py --> DN_engine_dna_BitstringCodec_py
  OW_engine_dna_VEBUniverse_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/dna/__init__.py` | `28` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/dna/DNASolver.py` | `22` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/CorpusBuilder.py` | `13` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/Benchmark.py` | `8` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/Pipeline.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineFrontend.py` | `4` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRefinement.py` | `2` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/dna/BitstringCodec.py` | `2` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `66` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/dna/Schema.py` | `31` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/Config.py` | `20` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/structure/BarGridSSOT.py` | `15` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/dna/BitstringCodec.py` | `12` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/conductor/ChordClusterSSOT.py` | `6` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/SchemaBase.py` | `5` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/calibration/DeTailStore.py` | `5` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/dna/VEBTree.py` | `5` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/spectral/CQTNMF.py` | `5` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/dna/CorpusCatalog.py` | `3` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_taxonomy_ssot.py` | `31` |
| `tests/test_laplace_shard_unit.py` | `26` |
| `tests/test_veb_universe_unit.py` | `26` |
| `tests/test_s06_dna_csr_parsers_packer.py` | `25` |
| `tests/test_bar_grid_ssot.py` | `24` |
| `tests/test_bar_packer_features_unit.py` | `21` |
| `tests/test_s07_taxonomy_motif_graph_populis.py` | `20` |
| `tests/test_t2_dna_dim11_variance_switchbar.py` | `19` |
| `tests/test_dna_solver_unit.py` | `16` |
| `tests/test_wave2_t2_t3_t5a_bugfixes.py` | `14` |
| `tests/test_csr_index_unit.py` | `11` |
| `tests/test_dna_part_b.py` | `9` |
| `tests/test_w4b_domain3_dna_matrix_and_kmgat.py` | `9` |
| `tests/test_dna_part_a.py` | `8` |
| `tests/test_dna_part_e_benchmark.py` | `5` |
| `tests/test_wave3_risk_cleansing.py` | `5` |
| `tests/test_dna_part_c.py` | `4` |
| `tests/test_real_world_blind_benchmarks.py` | `4` |
| `tests/test_s14b_rednote_and_belief_reinforcement.py` | `4` |
| `tests/test_dna_schema_contracts.py` | `3` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `3` |
| `tests/test_detail_store_contracts.py` | `2` |
| `tests/test_dna_part_d.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/dna/BarPacker.py` | `engine.dna.BarPacker` | `492` | `13` | `C171` | `252` | `3` | `0` | `2` / `16` |
| `engine/dna/BarPackerFeatures.py` | `engine.dna.BarPackerFeatures` | `511` | `13` | `C60` | `200` | `6` | `0` | `3` / `21` |
| `engine/dna/CSRIndex.py` | `engine.dna.CSRIndex` | `474` | `13` | `C95` | `261` | `7` | `1` | `5` / `4` |
| `engine/dna/CSRIndexIO.py` | `engine.dna.CSRIndexIO` | `222` | `14` | `C95` | `77` | `10` | `0` | `6` / `3` |
| `engine/dna/InstrumentTaxonomy.py` | `engine.dna.InstrumentTaxonomy` | `547` | `15` | `C26` | `227` | `16` | `3` | `7` / `11` |
| `engine/dna/LaplaceShard.py` | `engine.dna.LaplaceShard` | `547` | `14` | `C5` | `193` | `1` | `0` | `2` / `18` |
| `engine/dna/VEBUniverse.py` | `engine.dna.VEBUniverse` | `542` | `14` | `C0` | `336` | `5` | `3` | `0` / `7` |

### `engine/dna/BarPacker.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_TERNARY_LOG_RATIOS` | `L43` | `(math.log(1.0 / 12.0), math.log(1.0 / 6.0), math.log(1.0 / 3.0), math.log(2.0 / 3.0))` |
| `_BINARY_LOG_RATIOS` | `L49` | `(math.log(1.0 / 16.0), math.log(1.0 / 8.0), math.log(1.0 / 4.0), math.log(1.0 / 2.0), math.log(3.0 / 4.0), math.log(1.0), math.log(1.5), math.log(2.0))` |
| `_TERNARY_LOG_TOL` | `L59` | `0.105` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_isTernaryBeatRatio` | internal | `L62` | `4` | `(ratio) -> bool` | - |
| `estimateBarTripletRatioFromNotes` | **public** | `L69` | `11` | `(seq, secPerBeat) -> float` | Tempo-agnostic IOI-based ternary/tuplet subdivision fraction in [0.0, 1.0]. |
| `_loadDetailRecordMap` | internal | `L94` | `6` | `(store, presetName, dynamicKey, cqtCfg) -> dict[tuple[str, int], DeTailRecord]` | - |
| `_quarterScaleForBarWindows` | internal | `L118` | `4` | `(graph, beatsPerBar) -> float` | Convert `CanonicalBarWindow.actualBeatsInBar` (dotted-quarter/eighth/quarter step) to quarter-note units. |
| `_buildTripletCounts` | internal | `L126` | `7` | `(graph, beatsPerBar, barWindows, divisionsPerQuarter) -> dict[tuple[int, str], list[int]]` | - |
| `_interpBeatTime` | internal | `L160` | `1` | `(bts, beatPos, fallbackSpb) -> float` | Linearly interpolate wall-clock seconds at a fractional beat position (SSOT delegate). |
| `_resolveFractionalDownbeats` | internal | `L165` | `1` | `(graph, nBeats, beatsPerBar) -> list[float]` | - |
| `_buildDynamicBarWindows` | internal | `L173` | `2` | `(graph, beatsPerBar, secPerBeat, totalSec) -> list[CanonicalBarWindow]` | - |
| `_buildBarWindows` | internal | `L194` | `1` | `(graph, beatsPerBar, barSec, secPerBeat, totalSec, totalBars) -> list[CanonicalBarWindow]` | - |
| `_sliceBarNotes` | internal | `L206` | `10` | `(sortedNotes, noteStarts, t0, t1, *, maxNoteDurSec, onsetsOnly) -> list[NoteEvent]` | - |
| `_toMono1d` | internal | `L233` | `6` | `(arr) -> np.ndarray` | - |
| `_slicePrecomputedCqt` | internal | `L245` | `8` | `(vObsPrecomputed, t0, t1, ccfg) -> np.ndarray \| None` | - |
| `_extractAudioSegment` | internal | `L270` | `11` | `(mNum, t0, t1, audio, sampleRate, barAudioSlices) -> np.ndarray \| None` | - |
| `_extractBarAudioAndCqt` | internal | `L296` | `9` | `(mNum, t0, t1, audio, sampleRate, ccfg, barAudioSlices, vObsPrecomputed) -> tuple[np.ndarray...` | - |
| `_canonicalQuarterBasisMeter` | internal | `L320` | `5` | `(barSpb, timeSigNum, timeSigDen, beatsPerBar) -> tuple[float, float]` | - |
| `_packInstrumentBarNode` | internal | `L329` | `7` | `(spec, instNotes, allBarNotes, mNum, t0, t1, barSpb, beatsPerBar, diatonicPcs, tripletCounts...` | - |
| `_packBarWindowFootprints` | internal | `L398` | `12` | `(win, sortedNotes, noteStarts, maxNoteDurSec, globalDiatonicPcs, tripletCounts, graph, prese...` | - |
| `packGraphToBarFootprints` | **public** | `L446` | `13` | `(graph, preset, audio, sampleRate, store, dynamicKey, cqtCfg, pieceId, styleLabel, includeEm...` | Pack every active (measure, instrument) into a 3-Basis + Laplace BarFootprintNode. |

### `engine/dna/BarPackerFeatures.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_DYN_TO_NORM` | `L22` | `{'ppp': 0.0 / 7.0, 'pp': 1.0 / 7.0, 'p': 2.0 / 7.0, 'mp': 3.0 / 7.0, 'mf': 4.0 / 7.0, 'f': 5.0 / 7.0, 'ff': 6.0 / 7.0, 'fff': 7.0 / 7.0}` |
| `_FAMILY_INDEX` | `L33` | `{'strings': 0, 'woodwinds': 1, 'brass': 2, 'percussion': 3, 'keyboard': 4}` |
| `_FAMILY_HARMONIC_ROLLOFF` | `L41` | `{'strings': 0.8, 'woodwinds': 1.05, 'brass': 0.65, 'percussion': 1.2, 'keyboard': 0.9}` |
| `_FAMILY_FALLBACK_TAIL` | `L49` | `{'strings': 0.3, 'woodwinds': 0.18, 'brass': 0.3, 'percussion': 0.45, 'keyboard': 0.45}` |
| `_MAJOR_SCALE_PCS` | `L57` | `{0, 2, 4, 5, 7, 9, 11}` |
| `_MINOR_SCALE_PCS` | `L58` | `{0, 2, 3, 5, 7, 8, 9, 10, 11}` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_diatonicPcsForKey` | internal | `L61` | `3` | `(keyFifths, keyMode) -> set[int]` | - |
| `_intervalHistBucket` | internal | `L71` | `6` | `(ad) -> int` | - |
| `_clusterTopPitches` | internal | `L83` | `4` | `(notes, clusterWindowSec, localSpb) -> list[int]` | Collapse simultaneous chord attacks into chronological top-voice pitches via `ChordClusterSSOT`. |
| `_selectContourPitchStream` | internal | `L96` | `6` | `(seq, clusterWindowSec, localSpb) -> list[int]` | - |
| `_computeContourAndIntervals` | internal | `L113` | `8` | `(seq, clusterWindowSec, localSpb) -> tuple[float, float, float, float, float, list[float]]` | - |
| `_splitSeqAndOtherNotes` | internal | `L150` | `4` | `(seq, allBarNotes) -> list[NoteEvent]` | - |
| `_pairTensionStats` | internal | `L162` | `13` | `(notesA, notesB, upperTriOnly) -> tuple[int, float]` | - |
| `_computeHarmonicTension` | internal | `L187` | `4` | `(seq, allBarNotes) -> float` | Vectorized vertical dissonance ratio over unique unordered pairs (i < j intra-inst + cross-inst). |
| `_clusterAttackSpans` | internal | `L200` | `3` | `(notes, barStart, spb, clusterWin) -> list[tuple[float, float]]` | - |
| `_computeSyncopationRatio` | internal | `L208` | `12` | `(seq, barStart, secPerBeat) -> float` | True syncopation ratio: off-beat attacks sustaining across an unattacked integer beat boundary. |
| `_computePitchClassEntropy` | internal | `L228` | `4` | `(pitches) -> float` | - |
| `computeLogNoteDensity` | **public** | `L239` | `2` | `(noteCount, beatsPerBar) -> float` | Log-scaled note density in [0, 1] preserving separation above 4 notes/beat (up to 12+ notes/beat). |
| `_computeOverlapPolyphony` | internal | `L248` | `4` | `(ordered) -> float` | - |
| `computeOnsetClusterPolyphony` | **public** | `L262` | `7` | `(seq, clusterWindowSec, localSpb) -> float` | True polyphony ratio combining symmetric multi-voice balance, onset-cluster chords, and sustained overlaps. |
| `computeRelRegisterNorm` | **public** | `L280` | `5` | `(pitches, spec) -> float` | Instrument-relative register position (mean(p) - midiMin) / (midiMax - midiMin) in [0, 1]. |
| `_buildBasis1` | internal | `L291` | `5` | `(barNotes, allBarNotes, barStart, secPerBeat, beatsPerBar, diatonicPcs, tripletFraction) ->...` | - |
| `_detectBarHairpins` | internal | `L340` | `7` | `(hairpins, instId, barStart, barEnd) -> tuple[float, float]` | - |
| `_detectBarTempoNorm` | internal | `L359` | `5` | `(tempoCurves, barStart, barEnd) -> float` | - |
| `_computeArticulationRatios` | internal | `L375` | `3` | `(barNotes) -> tuple[float, float, float, float, float]` | - |
| `_intervalUnionSec` | internal | `L391` | `6` | `(barNotes, barStart, barEnd) -> float` | - |
| `_buildBasis2` | internal | `L410` | `6` | `(barNotes, barStart, barEnd, instId, hairpins, tempoCurves, mixerGain) -> Basis2OrnamentVector` | - |
| `_deterministicFamilyHarmonics` | internal | `L452` | `2` | `(family) -> list[float]` | Audio-invariant deterministic harmonic decay template (prevents Basis3 live-audio domain shift). |
| `_sanitizeHarmonicProfile` | internal | `L458` | `3` | `(rawRatios, fallbackH8) -> list[float]` | - |
| `_buildBasis3` | internal | `L466` | `12` | `(spec, barNotes, recMap) -> Basis3SoundVector` | - |

### `engine/dna/CSRIndex.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_W_NORM_48` | `L22` | `np.concatenate([_W_NORM_BASIS1, _W_NORM_BASIS2, _W_NORM_BASIS3]).astype(np.float32)` |
| `_SQRT_W_48` | `L23` | `np.sqrt(_W_NORM_48).astype(np.float32)` |
| `_WEIGHT_HASH_BYTES` | `L24` | `hashlib.sha256(_W_NORM_48.tobytes() + struct.pack('<II', _DIM_FULL, _DIM_IVF)).digest()[:16]` |
| `_POPCOUNT_LUT` | `L25` | `np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)` |
| `_CLASSICAL_ERA_NAMES` | `L26` | `frozenset({'baroque', 'classical', 'romantic_lyric', 'romantic_virtuoso', 'late_romantic', 'modern_extended', 'romantic', 'modern'})` |
| `_SWITCHBAR_MAX_FAMILY_DIST` | `L30` | `0.48` |
| `_SWITCHBAR_MIN_MARGIN` | `L31` | `0.05` |

#### Classes & Complete Data Contracts

##### `CSRHotIndex` (`L79`) — Contiguous float16 CSR-IVF index over variance-masked 48D bar footprint vectors.

| Field | Type | Default |
|---|---|---|
| `digest` | `str` | `-` |
| `styleNames` | `tuple[str, ...]` | `-` |
| `eraNames` | `tuple[str, ...]` | `-` |
| `uX` | `np.ndarray` | `-` |
| `nodeIds` | `np.ndarray` | `-` |
| `styleIdx` | `np.ndarray` | `-` |
| `mortonU24` | `np.ndarray` | `-` |
| `bitstringU64` | `np.ndarray` | `-` |
| `instFamily` | `np.ndarray` | `-` |
| `measureNumber` | `np.ndarray` | `-` |
| `noteCount` | `np.ndarray` | `-` |
| `normSqB1` | `np.ndarray` | `-` |
| `normSqB2` | `np.ndarray` | `-` |
| `normSqB3` | `np.ndarray` | `-` |
| `centroids` | `np.ndarray` | `-` |
| `indptr` | `np.ndarray` | `-` |
| `activeMaskInt` | `int` | `_FULL_ACTIVE_MASK` |
| `activeWeights48` | `np.ndarray` | `field(init=False)` |
| `sqrtActiveW48` | `np.ndarray` | `field(init=False)` |
| `wSumByBasis` | `tuple[float, float, float]` | `field(init=False)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__post_init__` | **public** | `L103` | `1` | `() -> None` | - |
| `nNodes` | **public** | `L109` | `1` | `() -> int` | - |
| `nStyles` | **public** | `L113` | `1` | `() -> int` | - |
| `activeDimCount` | **public** | `L117` | `1` | `() -> int` | - |
| `_maskSlicesAndWeightSum` | internal | `L120` | `5` | `(basisMask) -> tuple[np.ndarray, float, tuple[bool, bool, bool]]` | - |
| `_shouldUseIvf` | internal | `L138` | `5` | `(basisMask, nprobe) -> bool` | - |
| `_resolveAllowedPool` | internal | `L145` | `7` | `(allowedStyles) -> tuple[np.ndarray \| None, np.ndarray \| None]` | - |
| `_buildRowPool` | internal | `L160` | `13` | `(dRow, nonEmpty, kEff, minPoolSize) -> np.ndarray` | - |
| `_selectPerQueryPools` | internal | `L185` | `4` | `(qWeighted, nprobe, minPoolSize) -> list[np.ndarray]` | Select deterministic per-query candidate pools from non-empty clusters. |
| `_iterRowPoolsAndDists` | internal | `L201` | `12` | `(qRaw48, maskInt, nprobe, minPoolSize, allowMask, allowedPool) -> list[tuple[np.ndarray...` | - |
| `_computeMaskedDistMatrix` | internal | `L224` | `5` | `(qRaw48, basisMask, poolIdx) -> np.ndarray` | Single-GEMM Q @ U_x.T returning variance-masked symbolic internalNorm matrix [B, C] in [0, 1]. |
| `_maskedHammingBatch` | internal | `L243` | `1` | `(qU64, candU64, basisMask) -> np.ndarray` | - |
| `_rankRowTopK` | internal | `L250` | `2` | `(poolIdx, rowD, qU64Val, basisMask, kEff) -> tuple[np.ndarray, np.ndarray, np.ndarray]` | Exact deterministic tie-breaking by (roundedNorm, maskedHamming, nodeId). |
| `_scoreRowPerIdiom` | internal | `L263` | `5` | `(poolIdx, rowD, invDen, kReq, qU64Val, basisMask) -> np.ndarray` | - |
| `computeShelfCentroids` | **public** | `L284` | `3` | `() -> tuple[np.ndarray, np.ndarray]` | Return empirical per-style symbolic centroids [S, 32] (Basis1+Basis2) and node counts [S]. |
| `queryBatchTopK` | **public** | `L297` | `6` | `(qRaw48, qU64, basisMask, topK, nprobe, allowedStyles) -> tuple[np.ndarray, np.ndarray,...` | Return (csrIdx [B, K], symNorm [B, K], maskedHamming [B, K]) sorted by (norm, hamming, nodeId). |
| `queryBatchPerIdiom` | **public** | `L319` | `8` | `(qRaw48, qU64, basisMask, similarityTau, nprobe, topK, allowedStyles) -> tuple[np.ndarr...` | Deterministic per-idiom kernel scores [B, S] + uniform top-1 hit, optionally restricted to allowedStyles. |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateBasisMask` | internal | `L34` | `5` | `(basisMask) -> int` | - |
| `_validateTopK` | internal | `L43` | `6` | `(topK, *, allowNone) -> int \| None` | - |
| `_fitIvfCentroids` | internal | `L53` | `6` | `(xIvf, nClusters, nIters) -> tuple[np.ndarray, np.ndarray]` | Deterministic vectorized NumPy Lloyd k-means over [N, 32] float32 symbolic vectors. |
| `_groupStylesByMacroFamily` | internal | `L348` | `5` | `(index, counts) -> dict[str, list[int]]` | - |
| `selectActiveStyleShelves` | **public** | `L359` | `10` | `(index, qRaw48, explicitAllowed) -> set[str] \| None` | Data-driven multi-shelf Switchbar routing strictly by empirical shelf centroids. |
| `buildCsrIndex` | **public** | `L388` | `7` | `(digest, styleNames, eraNames, rawVec48, nodeIds, styleIdx, mortonU24, bitstringU64, instFam...` | Build variance-masked CSR-sorted float16 IVF index from raw [N, 48] float32 footprint matrix. |
| `saveCsrCache` | **public** | `L421` | `1` | `(index, cachePath) -> None` | Persist CSRHotIndex to a checksummed binary file with JSON metadata, active dim mask, and weight hash. |
| `loadCsrCache` | **public** | `L434` | `2` | `(cachePath, expectedDigest, expectedTotalNodes) -> CSRHotIndex \| None` | Load checksummed CSRHotIndex cache; returns None cleanly on any corruption or mismatch. |
| `viterbiStyleTrajectory` | **public** | `L446` | `5` | `(obsCost, trans) -> tuple[np.ndarray, list[int], float, np.ndarray]` | Exact vectorized NumPy forward+backward min-sum Viterbi DP. |

### `engine/dna/CSRIndexIO.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `CSR_CACHE_MAGIC` | `L13` | `b'SMMCSR02'` |
| `CSR_CACHE_VERSION` | `L14` | `5` |
| `DIM_FULL` | `L15` | `48` |
| `DIM_IVF` | `L16` | `32` |
| `FULL_ACTIVE_MASK` | `L17` | `(1 << DIM_FULL) - 1` |
| `HEADER_STRUCT` | `L18` | `struct.Struct('<8sI64s16s32sIIII')` |
| `_ACTIVE_VARIANCE_MIN_NODES` | `L19` | `64` |
| `_ACTIVE_STD_THRESHOLD` | `L20` | `0.0001` |
| `_BASIS_SLICES` | `L21` | `((0, 20), (20, 32), (32, 48))` |
| `_ARRAY_SPECS` | `L56` | `(('uX', np.dtype(np.float16), DIM_FULL), ('nodeIds', np.dtype(np.int32), 1), ('styleIdx', np.dtype(np.uint16), 1), ('mortonU24', np.dtype(np.uint32), 1), ('bitstringU64', np.dtype(np.uint64), 1), ('instFamily', np.dty...` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `computeActiveMaskInt` | **public** | `L24` | `6` | `(rawVec48) -> int` | - |
| `weightsFromActiveMask` | **public** | `L39` | `4` | `(activeMaskInt, baseWeights48) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]` | - |
| `resolveCsrCacheDir` | **public** | `L71` | `3` | `() -> Path` | Resolve persistent CSR-IVF binary cache directory on D:\ when available. |
| `csrCachePathForDigest` | **public** | `L84` | `4` | `(digest) -> Path` | - |
| `_sliceBuffer` | internal | `L89` | `2` | `(raw, pos, dtype, shape) -> tuple[np.ndarray, int] \| None` | - |
| `_parseCsrMetaJson` | internal | `L98` | `14` | `(metaBytes, nStyles) -> tuple[tuple[str, ...], tuple[str, ...], int] \| None` | - |
| `_unpackCsrArrays` | internal | `L117` | `14` | `(raw, pos, nNodes, nStyles, kc) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray] \| None` | - |
| `writeCsrBinaryPayload` | **public** | `L145` | `5` | `(cachePath, digest, weightHashBytes, styleNames, eraNames, activeMaskInt, arrays, nNodes, kc...` | Write checksummed binary CSR-IVF cache atomically via sibling temp file. |
| `readCsrBinaryPayload` | **public** | `L191` | `9` | `(cachePath, expectedDigest, expectedWeightHashBytes, expectedTotalNodes) -> tuple[str, tuple...` | Read and verify checksummed CSR-IVF cache; return None on corruption or mismatch. |

### `engine/dna/InstrumentTaxonomy.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `TIER_A_MAX_DEATH_YEAR` | `L23` | `1955` |
| `TIER_A_MAX_PUB_YEAR` | `L24` | `1930` |
| `MIN_PIONEER_COMPOSERS_FLOOR` | `L25` | `5` |
| `MIN_PIONEER_ERAS_FLOOR` | `L26` | `4` |
| `DEFAULT_PER_COMPOSER_CAP` | `L27` | `200` |
| `MAX_PER_COMPOSER_CAP` | `L28` | `250` |
| `EB_PRIOR_STRENGTH` | `L29` | `250.0` |
| `EB_SHRINK_THRESHOLD` | `L30` | `400` |
| `CANONICAL_INSTRUMENTS` | `L49` | `(CanonicalInstrumentSpec(1, 'piano', 'keyboard', 4, 6000, False, 21, 108), CanonicalInstrumentSpec(2, 'violin', 'strings', 0, 4000, False, 55, 103), CanonicalInstrumentSpec(3, 'viola', 'strings', 0, 2500, False, 48, 9...` |
| `INSTRUMENT_BY_ID` | `L70` | `{s.instId: s for s in CANONICAL_INSTRUMENTS}` |
| `INSTRUMENT_ID_BY_NAME` | `L71` | `{s.canonicalName: s.instId for s in CANONICAL_INSTRUMENTS}` |
| `TOTAL_PROTOTYPE_BUDGET` | `L72` | `sum((s.prototypeBudget for s in CANONICAL_INSTRUMENTS))` |
| `UNPITCHED_RHYTHMIC_MASK_48` | `L76` | `np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] + [1.0] * 12 + [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0] + [0.0] * 8, dtype=np.float32)` |
| `_ALIAS_KEYWORDS` | `L84` | `((('unpitched percussion', 'unpitched', 'drum kit', 'snare', 'bass drum', 'cymbal', 'tam tam', 'triangle', 'tambourine'), 18), (('pitched percussion', 'percussion pitched', 'celesta', 'glockenspiel', 'xylophone', 'mar...` |
| `_ALIAS_PATTERNS` | `L106` | `tuple(((re.compile('\|'.join((f'(?<![a-z]){re.escape(kw)}(?![a-z])' for kw in keywords)), flags=re.IGNORECASE), instId) for keywords, instId in _ALIAS_KEYWORDS))` |
| `_GM_DIRECT_MAP` | `L117` | `{41: 2, 42: 3, 43: 4, 44: 5, 45: 2, 46: 2, 47: 16, 48: 15, 49: 2, 50: 2, 57: 12, 58: 13, 59: 14, 60: 12, 61: 11, 62: 11, 63: 11, 64: 11, 69: 7, 70: 7, 71: 9, 72: 8}` |

#### Classes & Complete Data Contracts

##### `CanonicalInstrumentSpec` (`L34`)

| Field | Type | Default |
|---|---|---|
| `instId` | `int` | `-` |
| `canonicalName` | `str` | `-` |
| `family` | `str` | `-` |
| `familyIdx` | `int` | `-` |
| `prototypeBudget` | `int` | `-` |
| `rhythmicOnly` | `bool` | `-` |
| `midiMin` | `int` | `-` |
| `midiMax` | `int` | `-` |

##### `ProvenanceRecord` (`L225`)

| Field | Type | Default |
|---|---|---|
| `pieceId` | `str` | `-` |
| `sourcePath` | `str` | `-` |
| `composer` | `str` | `-` |
| `era` | `str` | `-` |
| `styleLabel` | `str` | `-` |
| `instId` | `int` | `-` |
| `deathYear` | `int \| None` | `None` |
| `pubYear` | `int \| None` | `None` |
| `isCc0` | `bool` | `False` |
| `measureNumber` | `int` | `1` |
| `noteCount` | `int` | `1` |

##### `CompiledUniverseV2` (`L240`) — Unified 3pp.v2 branched CSR-IVF float16 DNA index (~8.9 MB at 43.8k inst + 25k ensemble).

| Field | Type | Default |
|---|---|---|
| `csrIndex` | `CSRHotIndex` | `-` |
| `instIds` | `np.ndarray` | `-` |
| `instCounts` | `dict[int, int]` | `-` |
| `coverageAudit` | `dict[int, tuple[int, int, bool]]` | `-` |
| `rejectedHoldout` | `int` | `-` |
| `rejectedNonTierA` | `int` | `-` |
| `ensemblePrototypesFp16` | `np.ndarray \| None` | `None` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `ramBytes` | **public** | `L251` | `3` | `() -> int` | - |
| `queryBranchedPerIdiom` | **public** | `L264` | `15` | `(qRaw48, instId, basisMask, similarityTau, topK) -> np.ndarray` | Query 3pp.v2 with unpitched mask + continuous EB shrinkage (self excluded from famPool). |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_foldAccents` | internal | `L123` | `3` | `(text) -> str` | - |
| `_normalizeComposerKey` | internal | `L128` | `1` | `(value) -> str` | - |
| `_resolveFromGmProgram` | internal | `L132` | `9` | `(midiProgram) -> int` | Map 1-based GM program [1..128] (plus 0-based grand piano 0->1) to canonical uint8 ID (0 if unmapped). |
| `resolveCanonicalInstrumentId` | **public** | `L148` | `9` | `(nameOrId, midiProgram, isDrumChannel) -> int` | Resolve instrument name/id (with NFKD accent folding) or GM program to canonical ID in [1..18] (0 if unknown). |
| `applyInstrumentFeatureMask` | **public** | `L170` | `3` | `(vec48, instId) -> np.ndarray` | Apply rhythmic-only mask for unpitched_percussion (instId=18); copy-consistent for [1..17]. |
| `empiricalBayesAlpha` | **public** | `L178` | `1` | `(instPartitionCount, priorStrength) -> float` | Empirical-Bayes instrument shrinkage weight alpha = N / (N + 250) in [0, 1). |
| `shrinkToFamilySimilarity` | **public** | `L184` | `6` | `(instSim, familySim, instPartitionCount, priorStrength, shrinkThreshold) -> np.ndarray \| float` | Continuously shrink sparse instrument similarity toward family similarity on [0, shrinkThreshold]. |
| `isTierAGlobalPd` | **public** | `L209` | `12` | `(deathYear, pubYear, isCc0) -> bool` | Strict Tier-A Global Public Domain gate: CC0 OR (death <= 1955 AND pub <= 1930 when known, years > 0). |
| `_computeRhythmicMaskedDistMatrix` | internal | `L305` | `3` | `(idx, qRaw48, basisMask, poolIdx) -> np.ndarray` | - |
| `_scorePoolPerIdiom` | internal | `L324` | `6` | `(idx, qRaw48, poolIdx, basisMask, similarityTau, topK, rhythmicOnly) -> np.ndarray` | - |
| `_selectDiverseCap` | internal | `L353` | `6` | `(vecs48, indices, cap) -> np.ndarray` | Deterministic greedy farthest-point prototype subsampling capped at <= cap (NaN & cap<=0 safe). |
| `auditCoverageFloor` | **public** | `L381` | `9` | `(records) -> dict[int, tuple[int, int, bool]]` | Audit K>=5 pioneer composers across >=4 eras for all 18 canonical instruments (ignores empty metadata). |
| `_filterEligibleRows` | internal | `L401` | `6` | `(records) -> tuple[list[int], int, int]` | - |
| `_capByInstrumentAndComposer` | internal | `L418` | `8` | `(rawVec48, records, eligible, perComposerCap) -> np.ndarray` | - |
| `_extractRecordMetaArrays` | internal | `L447` | `6` | `(keptRecs) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np...` | - |
| `_buildV2CsrIndex` | internal | `L471` | `3` | `(rawVec48, bitstringsU64, mortonU24, selected, keptRecs, digest) -> tuple[CSRHotIndex, np.nd...` | - |
| `_validateCompileInputs` | internal | `L504` | `13` | `(rawVec48, bitstringsU64, mortonU24, nRec, ensemblePrototypesFp16) -> None` | - |
| `compileUniverseV2` | **public** | `L525` | `5` | `(rawVec48, bitstringsU64, mortonU24, records, perComposerCap, digest, ensemblePrototypesFp16...` | Compile branched 3pp.v2 CSR-IVF float16 universe: Tier-A PD only, 0% holdout, K>=5 floor, <=250/composer cap. |

### `engine/dna/LaplaceShard.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_NON_VIBRATO_TOKENS` | `L11` | `('piano', 'harpsichord', 'organ', 'harp', 'celesta', 'percussion', 'timpani', 'marimba', 'vibraphone', 'xylophone', 'glockenspiel', 'drum', 'clavinet', 'cymbal', 'snare', 'kick')` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_midiToHz` | internal | `L31` | `1` | `(midiPitch) -> float` | - |
| `_cqtFrequencies` | internal | `L35` | `1` | `(nBins, fmin, binsPerOctave) -> np.ndarray` | - |
| `_isNonVibratoInstrument` | internal | `L39` | `4` | `(instrumentId, barNotes) -> bool` | - |
| `_findFirstLocalPeak` | internal | `L45` | `11` | `(smooth, limit, thresh) -> int \| None` | - |
| `_findAttackPeakIdx` | internal | `L58` | `6` | `(smooth, peakVal, frameSec) -> int` | - |
| `_truncateDecaySegment` | internal | `L79` | `14` | `(seg, anchorVal, floor) -> np.ndarray` | Truncate at either: |
| `_estimateBandDampingSigma` | internal | `L111` | `9` | `(env, frameSec) -> float` | Estimate exponential decay damping rate sigma <= 0 (in 1/s) from a harmonic band's non-negative magnitude envelope env(t) [T] by fitting... |
| `_estimateBandVibratoDomega` | internal | `L157` | `10` | `(V, centerBin, binsPerOctave) -> float` | Phase-invariant instantaneous frequency modulation estimate (in semitones RMS) computed from symmetric +-1 bin local peak-centered CQT ce... |
| `_resolveCqtMatrix` | internal | `L198` | `8` | `(barAudio, ccfg, precomputedCqt) -> np.ndarray \| None` | - |
| `_inferBarWindow` | internal | `L213` | `12` | `(barNotes, V, ccfg, barStartSec, barEndSec) -> tuple[float, float]` | - |
| `_estimateLeadF0` | internal | `L233` | `5` | `(barNotes, V, ccfg, fmin, barStartSec, barEndSec) -> float` | - |
| `_extractHarmonicBands` | internal | `L256` | `4` | `(V, f0, ccfg, fmin, frameSec) -> tuple[list[float], list[float], list[float]]` | - |
| `_computeOnsetSharpness` | internal | `L291` | `7` | `(V) -> float` | Energy-normalized attack transient sharpness in [0, 1]. |
| `extractLaplaceShard` | **public** | `L325` | `10` | `(barAudio, sampleRate, barNotes, cqtCfg, precomputedCqt, recMap, instrumentId, barStartSec,...` | Extract a phase-invariant 3D Laplace s-plane acoustic shard across K=8 harmonic bands for one (bar, instrument) window. |
| `_collectCalibratedStats` | internal | `L382` | `12` | `(barNotes, recMap, instrumentId) -> tuple[list[list[float]], list[float]]` | - |
| `_computeFallbackMagnitudes` | internal | `L407` | `8` | `(calH, meanVel) -> list[float]` | - |
| `_computeNoteArticulationStats` | internal | `L416` | `5` | `(barNotes, barStartSec, barEndSec) -> tuple[float, float, float, float, float]` | - |
| `_applyHarmonicCeiling` | internal | `L438` | `6` | `(mags, sigmas, domegas, f0, ccfg) -> tuple[list[float], list[float], list[float]]` | - |
| `_symbolicFallbackShard` | internal | `L462` | `9` | `(barNotes, recMap, instrumentId, cqtCfg, barStartSec, barEndSec) -> LaplaceComplexShard` | Calibrated Laplace pole approximation when packing symbolic-only reference bars. |
| `complexShardDistance` | **public** | `L526` | `8` | `(a, b) -> float` | Normalized phase-invariant distance in complex Laplace pole space C^8 + onset sharpness, strictly bounded in [0.0, 1.0]. Rejects non-fini... |

### `engine/dna/VEBUniverse.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `BLACKBOX_SCHEMA_VERSION` | `L26` | `'3pp.v2'` |
| `_LEGACY_SCHEMA_VERSION` | `L27` | `'3pp.v1'` |
| `_SUPPORTED_SCHEMA_VERSIONS` | `L28` | `frozenset((_LEGACY_SCHEMA_VERSION, BLACKBOX_SCHEMA_VERSION))` |
| `_SQL_IN_CHUNK_SIZE` | `L29` | `500` |
| `_UNIVERSE_SCHEMA_SQL` | `L31` | `'\nCREATE TABLE IF NOT EXISTS universe_manifest (\n    id INTEGER PRIMARY KEY CHECK (id = 1),\n    schema_version TEXT NOT NULL,\n    compiled_at_utc TEXT NOT NULL,\n    preset_name TEXT NOT NULL,\n    codec_profile T...` |

#### Classes & Complete Data Contracts

##### `UniverseManifest(CamelModel)` (`L67`)

| Field | Type | Default |
|---|---|---|
| `schemaVersion` | `str` | `BLACKBOX_SCHEMA_VERSION` |
| `compiledAtUtc` | `str` | `-` |
| `presetName` | `str` | `-` |
| `codecProfile` | `str` | `-` |
| `totalNodes` | `int` | `Field(ge=0)` |
| `blackboxMode` | `bool` | `True` |
| `styleCounts` | `dict[str, int]` | `Field(default_factory=dict)` |
| `sha256Digest` | `str` | `-` |

##### `UniverseQueryHit(CamelModel)` (`L78`)

| Field | Type | Default |
|---|---|---|
| `nodeId` | `int` | `-` |
| `styleLabel` | `str` | `-` |
| `eraGroup` | `str` | `-` |
| `mortonU24` | `int` | `-` |
| `bitstringU64` | `int` | `-` |
| `maskedHamming` | `float` | `Field(ge=0.0, le=1.0)` |
| `internalNorm` | `float` | `Field(ge=0.0, le=1.0)` |
| `exemplarHint` | `str` | `-` |
| `node` | `BarFootprintNode` | `-` |

##### `DNAUniverseStore` (`L168`) — Invariant, pre-compiled hot local blackbox store for Stage 3++ Music DNA (3pp.v2 + CSR-IVF).

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L171` | `3` | `(dbPath) -> None` | - |
| `_fileSig` | internal | `L182` | `7` | `() -> tuple[int, int, int, int]` | - |
| `_connectRead` | internal | `L189` | `1` | `() -> Iterator[sqlite3.Connection]` | - |
| `_connect` | internal | `L198` | `2` | `() -> Iterator[sqlite3.Connection]` | - |
| `_prepareCompiledPayload` | internal | `L212` | `6` | `(nodesWithHints, styleCatalog) -> tuple[list[tuple[int, str, str, str]], list[tuple], d...` | - |
| `writeCompiledUniverse` | **public** | `L266` | `4` | `(nodesWithHints, styleCatalog, presetName, codecProfile) -> UniverseManifest` | Atomically replace SQLite blackbox and CSR cache (rolls back DB if cache write fails). |
| `readManifest` | **public** | `L309` | `2` | `() -> UniverseManifest \| None` | - |
| `_verifyLegacyV1` | internal | `L322` | `6` | `(conn, manifest) -> bool` | - |
| `_verifyFullV2` | internal | `L339` | `4` | `(conn, manifest) -> bool` | - |
| `verifyIntegrity` | **public** | `L351` | `7` | `() -> bool` | Recompute SHA-256 over manifest, style_catalog, and all node columns (cached per file sig). |
| `_buildCsrFromSqlite` | internal | `L365` | `12` | `(manifest) -> CSRHotIndex` | - |
| `loadHotIndex` | **public** | `L396` | `6` | `() -> int` | Load compiled binary blackbox into RAM as a compact float16 CSR-IVF index (always checks _fileSig). |
| `getHotIndex` | **public** | `L411` | `1` | `() -> CSRHotIndex \| None` | - |
| `_fetchHintsAndBlobs` | internal | `L415` | `6` | `(nodeIds) -> dict[int, tuple[str, bytes]]` | - |
| `_fetchHintsOnly` | internal | `L432` | `6` | `(nodeIds) -> dict[int, str]` | - |
| `queryBatchForSolver` | **public** | `L449` | `10` | `(nodes, basisMask, similarityTau, nprobe, topK, allowedStyles) -> tuple[np.ndarray, tup...` | Vectorized symbolic batch query (wComplex=0.0) for solveSongDna; auto-reloads on disk change. |
| `queryMaskedUniverse` | **public** | `L481` | `14` | `(queryNode, basisMask, topK, vebKeyRadius, wSym, wComplex) -> list[UniverseQueryHit]` | Masked Joint Universe Lookup via CSR-IVF + hybrid complex shortlist + lazy top-K hydration. |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_splitU64` | internal | `L90` | `1` | `(u64) -> tuple[int, int, int]` | - |
| `_joinU64` | internal | `L94` | `1` | `(b1, b2, b3) -> int` | - |
| `_simhashBatch` | internal | `L98` | `2` | `(x, h, c, w) -> np.ndarray` | - |
| `_extractU64Column` | internal | `L106` | `3` | `(rows, rawVec48, schemaVersion) -> np.ndarray` | - |
| `_updateLenBytes` | internal | `L115` | `1` | `(hasher, data) -> None` | - |
| `_computeFullDigest` | internal | `L120` | `6` | `(schemaVersion, presetName, codecProfile, totalNodes, blackboxMode, styleCountsJson, catalog...` | Compute tamper-evident SHA-256 over manifest, style_catalog, and ALL compiled_bar_nodes columns. |
| `_decodeNodeBlobs` | internal | `L148` | `5` | `(rows) -> np.ndarray` | Decompress and strictly validate every packed_blob against VEBTree._PACKED_STRUCT. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [44. Sparse vEB Tree & Morton Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) | Next: [46. Song DNA Solver & DNA Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md)
