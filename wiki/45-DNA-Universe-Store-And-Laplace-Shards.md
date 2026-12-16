# 45. DNA Universe Blackbox Store & Complex Laplace Shards

> SHA-256 verified binary `.smmdna` store (`VEBUniverse.py`), complex damping/vibrato shards (`LaplaceShard.py`), and DNA schemas (`dna/Schema.py`).

## Phase-Invariant 3D Laplace Complex Shards (`LaplaceShard.py`)

Fourier magnitudes discard temporal attack/decay physics. `extractLaplaceShard` models the top 8 partials of each bar in the complex Laplace plane $s_k = \sigma_k + j \Delta\omega_k$:
- **Magnitude ($|A_k|$)**: Normalized harmonic amplitude across partials `1..8`.
- **Damping Rate ($\sigma_k < 0$)**: Exponential decay slope distinguishing crisp *staccato* (`sigma ~ -6.7`) from sustained *legato* (`sigma ~ -4.6`) robustly even after YouTube Opus 128k compression (`tests/test_dna_part_a.py`).
- **Frequency Modulation ($\Delta\omega_k$)**: Instantaneous vibrato excursion in cents (`meanVibratoCents`) and `onsetSharpness`.

## Compact Binary `.smmdna` Blackbox (`VEBUniverse.py`)

`DNAUniverseStore` stores compiled external corpora purely as compressed `75-float` binary blobs (`packNodeBlob` / `unpackNodeBlob`) + integer Morton/SimHash indices with **zero raw MusicXML, MIDI, or audio leakage**:
- **Compact Storage**: ~`650 bytes/node` on disk (loads 100k+ nodes into RAM in milliseconds).
- **Tamper-Evident SHA-256 Manifest**: `verifyIntegrity()` hashes every `(morton_u24, b1, b2, b3, style_id, family, packed_blob)` in deterministic `node_id` order against `universe_manifest.sha256_digest`.
- **Masked Joint Retrieval (`queryMaskedUniverse`)**: Combines `SparseVEBTree.kNearestKeys` with vectorized NumPy `uint64` masked-XOR popcount LUT shortlisting and exact `computeInternalNorm` ranking.

## Mathematical Formulations & CSR-IVF `fp16` Single-GEMM Retrieval, BarPacker Features & Laplace Shards

`VEBUniverse.py`, `CSRIndex.py`, `LaplaceShard.py`, `BarPacker.py`, and `BarPackerFeatures.py` pack musical measures into `48`-D planar footprints (`3pp.v1` compatible) and index them in a **CSR-sorted `float16` IVF matrix** `U_x` backed by an uncompressed flat binary cache (`D:\SaveMyMusicCache\dna_csr\`) for `<10 ms` cold loads:

$$
D_{M}(Q, U_x)^2 = \frac{1}{W_M} \left( \|Q_M\|_2^2 + \|U_{x,M}\|_2^2 - 2\, Q_M U_{x,M}^\top \right), \qquad Q_M = \tilde{Q} \odot \sqrt{\mathbf{w}_M}
$$

- **Audio-Free Symbolic Feature Packing (`BarPacker.py` & `BarPackerFeatures.py`)**:
  - **Fractional Downbeat Windows**: Interpolates exact bar boundaries across odd meters (`7/8`, `13/16`, `5/8`) using `beatsPerBar = tsNum * (4 / tsDen)` over `beatTimesSec`.
  - **Log-Compressed Note Density**: Prevents virtuoso passages from saturating at `1.0`:

$$
\rho_{\log}(m) = \operatorname{clip}\!\left(\frac{\log(1 + N_{\text{bar}})}{\log(1 + 32)},\; 0,\; 1\right)
$$

  - **True Onset-Cluster Polyphony**: Computes simultaneous chordal + contrapuntal voices via `35 ms` onset clusters plus `distinctVoices >= 2` rather than assuming `voice=1` is monophonic.
  - **Zero `Basis3` Live-Audio Leak**: `BarPacker` builds deterministic family-profile harmonics without reading live `shard.magnitudes`, eliminating the `+73.4%` Basis3 live-vs-MS4 distance drift (`wComplex = 0.0` during style matching).
- **18-Instrument Branched Taxonomy & `3pp.v2` Compiler (`InstrumentTaxonomy.py`, `S07 / WP-E1`)**: Defines `18` canonical `uint8` physical instruments (`43,800 <= 50k` prototype budget, cleanly separating `17 pitched_percussion` from `18 unpitched_percussion` with rhythmic-only mask `UNPITCHED_RHYTHMIC_MASK_48` and preserving `10 saxophone`), enforces **Tier-A Global Public Domain** (`deathYear <= 1955` and `pubYear <= 1930`, or `CC0`), `0%` holdout leakage, **`K >= 5` cross-era pioneers as a FLOOR** (never a cap), per-`(instrument, composer)` cap `<= 150-250`, and **Empirical-Bayes family shrinkage** when `N_inst < 400` (`8.60 MB` RAM at `43.8k` inst + `25k` `64D` ensemble scale):

$$
\alpha_{\text{inst}} = \frac{N_{\text{inst}}}{N_{\text{inst}} + 250}, \qquad S_{\text{EB}} = \alpha_{\text{inst}} \, S_{\text{inst}} + (1 - \alpha_{\text{inst}}) \, S_{\text{family}}
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 5B: Stage 3++ vEB DNA**
- **Owned Tree Nodes**: `6` module(s) (`BarPacker.py, BarPackerFeatures.py, CSRIndex.py, InstrumentTaxonomy.py, LaplaceShard.py, VEBUniverse.py`)
- **Graphify Community Membership**: `Community 5`, `Community 14`, `Community 26`, `Community 35`, `Community 38`, `Community 45`, `Community 58`, `Community 76`, `Community 100`
- **Live AST Footprint**: `100` Graphify symbol nodes, `908` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_dna___init___py["__init__.py (28)"]
    UP_engine_dna_DNASolver_py["DNASolver.py (16)"]
    UP_engine_dna_CorpusBuilder_py["CorpusBuilder.py (13)"]
    UP_engine_dna_Benchmark_py["Benchmark.py (8)"]
    UP_engine_Pipeline_py["Pipeline.py (5)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (4)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_dna_BarPacker_py["BarPacker.py"]
    OW_engine_dna_BarPackerFeatures_py["BarPackerFeatures.py"]
    OW_engine_dna_CSRIndex_py["CSRIndex.py"]
    OW_engine_dna_InstrumentTaxonomy_py["InstrumentTaxonomy.py"]
    OW_engine_dna_LaplaceShard_py["LaplaceShard.py"]
    OW_engine_dna_VEBUniverse_py["VEBUniverse.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (54)"]
    DN_engine_dna_Schema_py["Schema.py (25)"]
    DN_engine_Config_py["Config.py (12)"]
    DN_engine_dna_BitstringCodec_py["BitstringCodec.py (12)"]
    DN_engine_dna_VEBTree_py["VEBTree.py (6)"]
    DN_engine_spectral_CQTNMF_py["CQTNMF.py (6)"]
  end
  UP_engine_dna_CorpusBuilder_py --> OW_engine_dna_BarPacker_py
  UP_engine_dna_DNASolver_py --> OW_engine_dna_BarPacker_py
  UP_engine_dna___init___py --> OW_engine_dna_BarPacker_py
  OW_engine_dna_BarPacker_py --> DN_engine_Schema_py
  OW_engine_dna_BarPacker_py --> DN_engine_Config_py
  OW_engine_dna_BarPacker_py --> DN_engine_dna_BitstringCodec_py
  OW_engine_dna_BarPacker_py --> DN_engine_dna_Schema_py
  OW_engine_dna_BarPacker_py --> DN_engine_spectral_CQTNMF_py
  OW_engine_dna_BarPacker_py --> OW_engine_dna_BarPackerFeatures_py
  UP_engine_dna___init___py --> OW_engine_dna_BarPackerFeatures_py
  OW_engine_dna_BarPackerFeatures_py --> DN_engine_Schema_py
  OW_engine_dna_BarPackerFeatures_py --> DN_engine_dna_Schema_py
  OW_engine_dna_VEBUniverse_py --> OW_engine_dna_CSRIndex_py
  OW_engine_dna_InstrumentTaxonomy_py --> OW_engine_dna_CSRIndex_py
  UP_engine_dna___init___py --> OW_engine_dna_CSRIndex_py
  UP_engine_dna_DNASolver_py --> OW_engine_dna_CSRIndex_py
  OW_engine_dna_CSRIndex_py --> DN_engine_dna_BitstringCodec_py
  UP_engine_dna___init___py --> OW_engine_dna_InstrumentTaxonomy_py
  OW_engine_dna_InstrumentTaxonomy_py --> DN_engine_dna_BitstringCodec_py
  OW_engine_dna_BarPacker_py --> OW_engine_dna_LaplaceShard_py
  UP_engine_dna___init___py --> OW_engine_dna_LaplaceShard_py
  OW_engine_dna_LaplaceShard_py --> DN_engine_Schema_py
  OW_engine_dna_LaplaceShard_py --> DN_engine_Config_py
  OW_engine_dna_LaplaceShard_py --> DN_engine_dna_Schema_py
  OW_engine_dna_LaplaceShard_py --> DN_engine_spectral_CQTNMF_py
  UP_engine_dna_DNASolver_py --> OW_engine_dna_VEBUniverse_py
  UP_engine_dna_Benchmark_py --> OW_engine_dna_VEBUniverse_py
  UP_engine_dna_CorpusBuilder_py --> OW_engine_dna_VEBUniverse_py
  UP_engine_Pipeline_py --> OW_engine_dna_VEBUniverse_py
  UP_engine_PipelineFrontend_py --> OW_engine_dna_VEBUniverse_py
  UP_engine_dna___init___py --> OW_engine_dna_VEBUniverse_py
  OW_engine_dna_VEBUniverse_py --> DN_engine_dna_Schema_py
  OW_engine_dna_VEBUniverse_py --> DN_engine_dna_VEBTree_py
  OW_engine_dna_VEBUniverse_py --> DN_engine_dna_BitstringCodec_py
  OW_engine_dna_VEBUniverse_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/dna/__init__.py` | `28` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/dna/DNASolver.py` | `16` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/CorpusBuilder.py` | `13` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/Benchmark.py` | `8` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/Pipeline.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineFrontend.py` | `4` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRefinement.py` | `4` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/dna/BitstringCodec.py` | `3` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `54` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/dna/Schema.py` | `25` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/Config.py` | `12` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/dna/BitstringCodec.py` | `12` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/dna/VEBTree.py` | `6` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/spectral/CQTNMF.py` | `6` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/calibration/DeTailStore.py` | `5` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/dna/CorpusCatalog.py` | `3` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_s06_dna_csr_parsers_packer.py` | `25` |
| `tests/test_s07_taxonomy_motif_graph_populis.py` | `21` |
| `tests/test_dna_part_b.py` | `9` |
| `tests/test_dna_part_a.py` | `7` |
| `tests/test_gate6_dna_scale.py` | `6` |
| `tests/test_dna_part_e_benchmark.py` | `5` |
| `tests/test_real_world_blind_benchmarks.py` | `5` |
| `tests/test_s14b_rednote_and_belief_reinforcement.py` | `4` |
| `tests/test_all_features_and_byok_isolated.py` | `3` |
| `tests/test_dna_part_c.py` | `3` |
| `tests/test_dna_part_d.py` | `3` |
| `tests/test_s09_5b_engraving_urtext_dynamics.py` | `3` |
| `tests/test_unit1e_hybrid_ropetree_dna_loop.py` | `3` |
| `tests/test_unit1f_form_and_concert_engraving.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/dna/BarPacker.py` | `engine.dna.BarPacker` | `290` | `14` | `C35` | `131` | `0` | `0` | `1` / `9` |
| `engine/dna/BarPackerFeatures.py` | `engine.dna.BarPackerFeatures` | `368` | `12` | `C38` | `121` | `5` | `0` | `3` / `13` |
| `engine/dna/CSRIndex.py` | `engine.dna.CSRIndex` | `406` | `11` | `C14` | `155` | `12` | `1` | `6` / `3` |
| `engine/dna/InstrumentTaxonomy.py` | `engine.dna.InstrumentTaxonomy` | `403` | `8` | `C26` | `149` | `14` | `3` | `7` / `7` |
| `engine/dna/LaplaceShard.py` | `engine.dna.LaplaceShard` | `331` | `8` | `C5` | `123` | `0` | `0` | `2` / `12` |
| `engine/dna/VEBUniverse.py` | `engine.dna.VEBUniverse` | `452` | `13` | `C45` | `229` | `2` | `3` | `0` / `2` |

### `engine/dna/BarPacker.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_loadDetailRecordMap` | internal | `L29` | `4` | `(store, presetName, dynamicKey) -> dict[tuple[str, int], DeTailRecord]` | - |
| `_buildTripletCounts` | internal | `L43` | `3` | `(graph, beatsPerBar) -> dict[tuple[int, str], list[int]]` | - |
| `_interpBeatTime` | internal | `L55` | `5` | `(bts, beatPos, fallbackSpb) -> float` | Linearly interpolate wall-clock seconds at a fractional beat position (eliminates 7/8 & 13/16 drift). |
| `_resolveFractionalDownbeats` | internal | `L70` | `7` | `(graph, nBeats, beatsPerBar) -> list[float]` | - |
| `_buildDynamicBarWindows` | internal | `L89` | `7` | `(graph, beatsPerBar, secPerBeat, totalSec) -> list[tuple[int, float, float, float]]` | - |
| `_buildBarWindows` | internal | `L122` | `3` | `(graph, beatsPerBar, barSec, secPerBeat, totalSec, totalBars) -> list[tuple[int, float, floa...` | - |
| `_sliceBarNotes` | internal | `L135` | `5` | `(sortedNotes, noteStarts, t0, t1) -> list[NoteEvent]` | - |
| `_extractBarAudioAndCqt` | internal | `L151` | `12` | `(mNum, t0, t1, audio, sampleRate, ccfg, barAudioSlices, vObsPrecomputed) -> tuple[np.ndarray...` | - |
| `_packInstrumentBarNode` | internal | `L183` | `5` | `(spec, instNotes, allBarNotes, mNum, t0, t1, barSpb, beatsPerBar, diatonicPcs, tripletCounts...` | - |
| `packGraphToBarFootprints` | **public** | `L239` | `14` | `(graph, preset, audio, sampleRate, store, dynamicKey, cqtCfg, pieceId, styleLabel, includeEm...` | Pack every active (measure, instrument) into a 3-Basis + Laplace BarFootprintNode. |

### `engine/dna/BarPackerFeatures.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_DYN_TO_NORM` | `L20` | `{'pp': 0.0, 'p': 0.2, 'mp': 0.4, 'mf': 0.6, 'f': 0.8, 'ff': 1.0}` |
| `_FAMILY_INDEX` | `L29` | `{'strings': 0, 'woodwinds': 1, 'brass': 2, 'percussion': 3, 'keyboard': 4}` |
| `_FAMILY_HARMONIC_ROLLOFF` | `L37` | `{'strings': 0.8, 'woodwinds': 1.05, 'brass': 0.65, 'percussion': 1.2, 'keyboard': 0.9}` |
| `_MAJOR_SCALE_PCS` | `L45` | `{0, 2, 4, 5, 7, 9, 11}` |
| `_MINOR_SCALE_PCS` | `L46` | `{0, 2, 3, 5, 7, 8, 10, 11}` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_diatonicPcsForKey` | internal | `L49` | `3` | `(keyFifths, keyMode) -> set[int]` | - |
| `_intervalHistBucket` | internal | `L59` | `6` | `(ad) -> int` | - |
| `_computeContourAndIntervals` | internal | `L71` | `11` | `(seq) -> tuple[float, float, float, float, float, list[float]]` | - |
| `_computeHarmonicTension` | internal | `L106` | `12` | `(seq, allBarNotes) -> float` | Vectorized vertical dissonance ratio (m2/tritone/M7 = 1.0, M2/m7 = 0.45) over simultaneous overlaps > 40 ms. |
| `_computeSyncopationRatio` | internal | `L133` | `3` | `(seq, barStart, secPerBeat) -> float` | - |
| `_computePitchClassEntropy` | internal | `L143` | `2` | `(pitches) -> float` | - |
| `computeLogNoteDensity` | **public** | `L151` | `1` | `(noteCount, beatsPerBar) -> float` | Log-scaled note density in [0, 1] preserving separation above 4 notes/beat (up to 12+ notes/beat). |
| `computeOnsetClusterPolyphony` | **public** | `L157` | `10` | `(seq, clusterWindowSec) -> float` | True polyphony ratio combining multi-voice fraction (>=2 distinct voices) and onset-cluster chords. |
| `computeRelRegisterNorm` | **public** | `L182` | `2` | `(pitches, spec) -> float` | Instrument-relative register position (mean(p) - midiMin) / (midiMax - midiMin) in [0, 1]. |
| `_buildBasis1` | internal | `L190` | `5` | `(barNotes, allBarNotes, barStart, secPerBeat, beatsPerBar, diatonicPcs, tripletFraction) ->...` | - |
| `_detectBarHairpins` | internal | `L239` | `6` | `(hairpins, instId, barStart, barEnd) -> tuple[float, float]` | - |
| `_detectBarTempoNorm` | internal | `L256` | `5` | `(tempoCurves, barStart, barEnd) -> float` | - |
| `_computeArticulationRatios` | internal | `L267` | `2` | `(barNotes) -> tuple[float, float, float, float, float]` | - |
| `_buildBasis2` | internal | `L281` | `4` | `(barNotes, barStart, barEnd, instId, hairpins, tempoCurves, mixerGain) -> Basis2OrnamentVector` | - |
| `_deterministicFamilyHarmonics` | internal | `L322` | `2` | `(family) -> list[float]` | Audio-invariant deterministic harmonic decay template (prevents Basis3 live-audio domain shift). |
| `_buildBasis3` | internal | `L328` | `9` | `(spec, barNotes, recMap) -> Basis3SoundVector` | - |

### `engine/dna/CSRIndex.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `CSR_CACHE_MAGIC` | `L21` | `b'SMMCSR01'` |
| `CSR_CACHE_VERSION` | `L22` | `1` |
| `_DIM_FULL` | `L23` | `48` |
| `_DIM_IVF` | `L24` | `32` |
| `_W_NORM_48` | `L26` | `np.concatenate([_W_NORM_BASIS1, _W_NORM_BASIS2, _W_NORM_BASIS3]).astype(np.float32)` |
| `_SQRT_W_48` | `L27` | `np.sqrt(_W_NORM_48).astype(np.float32)` |
| `_W_SUM_B1` | `L28` | `float(np.sum(_W_NORM_BASIS1))` |
| `_W_SUM_B2` | `L29` | `float(np.sum(_W_NORM_BASIS2))` |
| `_W_SUM_B3` | `L30` | `float(np.sum(_W_NORM_BASIS3))` |
| `_POPCOUNT_LUT` | `L31` | `np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)` |
| `_HEADER_STRUCT` | `L32` | `struct.Struct('<8sI64sIIII')` |
| `_ARRAY_SPECS` | `L322` | `(('uX', np.dtype(np.float16), _DIM_FULL), ('nodeIds', np.dtype(np.int32), 1), ('styleIdx', np.dtype(np.uint16), 1), ('mortonU24', np.dtype(np.uint32), 1), ('bitstringU64', np.dtype(np.uint64), 1), ('instFamily', np.dt...` |

#### Classes & Complete Data Contracts

##### `CSRHotIndex` (`L96`) — Contiguous float16 CSR-IVF index over 48D weighted bar footprint vectors.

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

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `nNodes` | **public** | `L117` | `1` | `() -> int` | - |
| `nStyles` | **public** | `L121` | `1` | `() -> int` | - |
| `_selectCandidatePool` | internal | `L124` | `7` | `(qWeighted, basisMask, nprobe) -> np.ndarray` | - |
| `_computeMaskedDistMatrix` | internal | `L139` | `6` | `(qRaw48, basisMask, poolIdx) -> np.ndarray` | Single-GEMM Q @ U_x.T returning exact symbolic internalNorm matrix [B, C] in [0, 1]. |
| `_maskedHammingBatch` | internal | `L163` | `2` | `(qU64, candU64, basisMask) -> np.ndarray` | - |
| `queryBatchTopK` | **public** | `L171` | `5` | `(qRaw48, qU64, basisMask, topK, nprobe) -> tuple[np.ndarray, np.ndarray, np.ndarray]` | Return (csrIdx [B, K], symNorm [B, K], maskedHamming [B, K]) sorted by (norm, hamming, nodeId). |
| `queryBatchPerIdiom` | **public** | `L203` | `11` | `(qRaw48, qU64, basisMask, similarityTau, nprobe, topK) -> tuple[np.ndarray, np.ndarray,...` | Single-GEMM batch query returning per-idiom kernel scores [B, S] (local top-K KDE or per-idiom top-2 mean) + top-1 hit. |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `resolveCsrCacheDir` | **public** | `L35` | `3` | `() -> Path` | Resolve persistent CSR-IVF binary cache directory strictly on D:\ (never C:\ when D:\ exists). |
| `csrCachePathForDigest` | **public** | `L48` | `4` | `(digest) -> Path` | - |
| `_maskSlicesAndWeightSum` | internal | `L53` | `5` | `(basisMask) -> tuple[np.ndarray, float, tuple[bool, bool, bool]]` | - |
| `_fitIvfCentroids` | internal | `L73` | `5` | `(xIvf, nClusters, nIters) -> tuple[np.ndarray, np.ndarray]` | Deterministic vectorized NumPy Lloyd k-means over [N, 32] float32 symbolic vectors. |
| `buildCsrIndex` | **public** | `L256` | `5` | `(digest, styleNames, eraNames, rawVec48, nodeIds, styleIdx, mortonU24, bitstringU64, instFam...` | Build CSR-sorted float16 IVF index from raw [N, 48] float32 footprint matrix. |
| `saveCsrCache` | **public** | `L301` | `3` | `(index, cachePath) -> None` | Persist CSRHotIndex to an uncompressed flat binary file for <8 ms cold reload. |
| `_sliceBuffer` | internal | `L337` | `1` | `(raw, pos, dtype, shape) -> tuple[np.ndarray, int]` | - |
| `loadCsrCache` | **public** | `L343` | `11` | `(cachePath, expectedDigest, expectedTotalNodes) -> CSRHotIndex \| None` | Load flat binary CSRHotIndex cache in <8 ms if magic, digest, and node count match. |
| `viterbiStyleTrajectory` | **public** | `L379` | `5` | `(obsCost, trans) -> tuple[np.ndarray, list[int], float, np.ndarray]` | Exact vectorized NumPy forward+backward min-sum Viterbi DP (0.0e+00 diff vs layered Dijkstra). |

### `engine/dna/InstrumentTaxonomy.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `TIER_A_MAX_DEATH_YEAR` | `L12` | `1955` |
| `TIER_A_MAX_PUB_YEAR` | `L13` | `1930` |
| `MIN_PIONEER_COMPOSERS_FLOOR` | `L14` | `5` |
| `MIN_PIONEER_ERAS_FLOOR` | `L15` | `4` |
| `DEFAULT_PER_COMPOSER_CAP` | `L16` | `200` |
| `MAX_PER_COMPOSER_CAP` | `L17` | `250` |
| `EB_PRIOR_STRENGTH` | `L18` | `250.0` |
| `EB_SHRINK_THRESHOLD` | `L19` | `400` |
| `CANONICAL_INSTRUMENTS` | `L36` | `(CanonicalInstrumentSpec(1, 'piano', 'keyboard', 4, 6000, False, 21, 108), CanonicalInstrumentSpec(2, 'violin', 'strings', 0, 4000, False, 55, 103), CanonicalInstrumentSpec(3, 'viola', 'strings', 0, 2500, False, 48, 9...` |
| `INSTRUMENT_BY_ID` | `L57` | `{s.instId: s for s in CANONICAL_INSTRUMENTS}` |
| `INSTRUMENT_ID_BY_NAME` | `L58` | `{s.canonicalName: s.instId for s in CANONICAL_INSTRUMENTS}` |
| `TOTAL_PROTOTYPE_BUDGET` | `L59` | `sum((s.prototypeBudget for s in CANONICAL_INSTRUMENTS))` |
| `UNPITCHED_RHYTHMIC_MASK_48` | `L63` | `np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] + [1.0] * 12 + [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0] + [0.0] * 8, dtype=np.float32)` |
| `_ALIAS_KEYWORDS` | `L71` | `((('unpitched_percussion', 'unpitched', 'drum_kit', 'drum kit', 'snare', 'bass_drum', 'bass drum', 'cymbal', 'tam-tam', 'triangle', 'tambourine'), 18), (('pitched_percussion', 'celesta', 'glockenspiel', 'xylophone', '...` |

#### Classes & Complete Data Contracts

##### `CanonicalInstrumentSpec` (`L23`)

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

##### `ProvenanceRecord` (`L165`)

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

##### `CompiledUniverseV2` (`L180`) — Unified 3pp.v2 branched CSR-IVF float16 DNA index (~8.9 MB at 43.8k inst + 25k ensemble).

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
| `ramBytes` | **public** | `L191` | `3` | `() -> int` | - |
| `queryBranchedPerIdiom` | **public** | `L204` | `6` | `(qRaw48, instId, basisMask, similarityTau, topK) -> np.ndarray` | Query 3pp.v2 with unpitched mask + Empirical-Bayes family shrinkage alpha=N/(N+250). |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_resolveFromGmProgram` | internal | `L94` | `6` | `(midiProgram) -> int` | Map 1-based GM program [1..128] to canonical uint8 instrument ID (0 if unmapped). |
| `resolveCanonicalInstrumentId` | **public** | `L109` | `8` | `(nameOrId, midiProgram, isDrumChannel) -> int` | Resolve instrument name/id or 1-based GM program to canonical uint8 ID in [1..18] (0 if unknown). |
| `applyInstrumentFeatureMask` | **public** | `L127` | `3` | `(vec48, instId) -> np.ndarray` | Apply rhythmic-only mask for unpitched_percussion (instId=18); identity for pitched instruments [1..17]. |
| `empiricalBayesAlpha` | **public** | `L135` | `1` | `(instPartitionCount, priorStrength) -> float` | Empirical-Bayes instrument shrinkage weight alpha = N / (N + 250) in [0, 1). |
| `shrinkToFamilySimilarity` | **public** | `L141` | `2` | `(instSim, familySim, instPartitionCount, priorStrength, shrinkThreshold) -> np.ndarray \| float` | Shrink sparse instrument partition similarity toward family similarity when N_inst < 400. |
| `isTierAGlobalPd` | **public** | `L155` | `5` | `(deathYear, pubYear, isCc0) -> bool` | Strict Tier-A Global Public Domain gate: CC0 OR (composer d. <= 1955 AND first pub <= 1930). |
| `_scorePoolPerIdiom` | internal | `L229` | `6` | `(idx, qRaw48, poolIdx, basisMask, similarityTau, topK) -> np.ndarray` | - |
| `_selectDiverseCap` | internal | `L253` | `3` | `(vecs48, indices, cap) -> np.ndarray` | Deterministic greedy farthest-point prototype subsampling capped at <= cap. |
| `auditCoverageFloor` | **public** | `L272` | `5` | `(records) -> dict[int, tuple[int, int, bool]]` | Audit K>=5 pioneer composers across >=4 eras as a MINIMUM FLOOR (never a hard cap). |
| `_filterEligibleRows` | internal | `L287` | `6` | `(records) -> tuple[list[int], int, int]` | - |
| `_capByInstrumentAndComposer` | internal | `L302` | `4` | `(rawVec48, records, eligible, perComposerCap) -> np.ndarray` | - |
| `_extractRecordMetaArrays` | internal | `L325` | `6` | `(keptRecs) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np...` | - |
| `_buildV2CsrIndex` | internal | `L347` | `3` | `(rawVec48, bitstringsU64, mortonU24, selected, keptRecs, digest) -> tuple[CSRHotIndex, np.nd...` | - |
| `compileUniverseV2` | **public** | `L380` | `8` | `(rawVec48, bitstringsU64, mortonU24, records, perComposerCap, digest, ensemblePrototypesFp16...` | Compile branched 3pp.v2 CSR-IVF float16 universe: Tier-A PD only, 0% holdout, K>=5 floor, <=250/composer cap. |

### `engine/dna/LaplaceShard.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_findAttackPeakIdx` | internal | `L14` | `5` | `(smooth, peakVal, frameSec) -> int` | - |
| `_truncateDecaySegment` | internal | `L27` | `6` | `(seg, anchorVal, floor) -> np.ndarray` | Truncate at either: |
| `_estimateBandDampingSigma` | internal | `L48` | `6` | `(env, frameSec) -> float` | Estimate exponential decay damping rate sigma <= 0 (in 1/s) from a harmonic band's non-negative magnitude envelope env(t) by fitting ln(e... |
| `_estimateBandVibratoDomega` | internal | `L90` | `5` | `(V, centerBin, binsPerOctave) -> float` | Phase-invariant instantaneous frequency modulation estimate (in semitones RMS) computed from local sub-semitone CQT centroid motion acros... |
| `_resolveCqtMatrix` | internal | `L121` | `7` | `(barAudio, ccfg, precomputedCqt) -> np.ndarray \| None` | - |
| `_estimateLeadF0` | internal | `L134` | `2` | `(barNotes, V, ccfg, fmin) -> float` | - |
| `_extractHarmonicBands` | internal | `L147` | `3` | `(V, f0, ccfg, fmin, frameSec) -> tuple[list[float], list[float], list[float]]` | - |
| `_computeOnsetSharpness` | internal | `L177` | `4` | `(V) -> float` | - |
| `extractLaplaceShard` | **public** | `L186` | `8` | `(barAudio, sampleRate, barNotes, cqtCfg, precomputedCqt, recMap, instrumentId) -> LaplaceCom...` | Extract a phase-invariant 3D Laplace s-plane acoustic shard across K=8 harmonic bands for one (bar, instrument) window. |
| `_collectCalibratedStats` | internal | `L230` | `6` | `(barNotes, recMap, instrumentId) -> tuple[list[list[float]], list[float]]` | - |
| `_computeFallbackMagnitudes` | internal | `L250` | `8` | `(calH, meanVel) -> list[float]` | - |
| `_computeNoteArticulationStats` | internal | `L260` | `2` | `(barNotes) -> tuple[float, float, float, float, float]` | - |
| `_symbolicFallbackShard` | internal | `L278` | `5` | `(barNotes, recMap, instrumentId) -> LaplaceComplexShard` | Calibrated Laplace pole approximation when packing symbolic-only reference bars. |
| `complexShardDistance` | **public** | `L319` | `2` | `(a, b) -> float` | Normalized phase-invariant distance in complex Laplace pole space C^8 + onset sharpness, strictly bounded in [0.0, 1.0]. |

### `engine/dna/VEBUniverse.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `BLACKBOX_SCHEMA_VERSION` | `L34` | `'3pp.v1'` |
| `_UNIVERSE_SCHEMA_SQL` | `L36` | `'\nCREATE TABLE IF NOT EXISTS universe_manifest (\n    id INTEGER PRIMARY KEY CHECK (id = 1),\n    schema_version TEXT NOT NULL,\n    compiled_at_utc TEXT NOT NULL,\n    preset_name TEXT NOT NULL,\n    codec_profile T...` |

#### Classes & Complete Data Contracts

##### `UniverseManifest(CamelModel)` (`L76`)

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

##### `UniverseQueryHit(CamelModel)` (`L87`)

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

##### `DNAUniverseStore` (`L107`) — Invariant, pre-compiled hot local blackbox store for Stage 3++ Music DNA (3pp.v1 + CSR-IVF).

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L110` | `3` | `(dbPath) -> None` | - |
| `_fileSig` | internal | `L121` | `7` | `() -> tuple[int, int, int, int]` | - |
| `_connectRead` | internal | `L133` | `1` | `() -> Iterator[sqlite3.Connection]` | - |
| `_connect` | internal | `L141` | `2` | `() -> Iterator[sqlite3.Connection]` | - |
| `writeCompiledUniverse` | **public** | `L154` | `5` | `(nodesWithHints, styleCatalog, presetName, codecProfile) -> UniverseManifest` | Atomically replace the blackbox store with freshly compiled bar footprints. |
| `readManifest` | **public** | `L248` | `2` | `() -> UniverseManifest \| None` | - |
| `verifyIntegrity` | **public** | `L261` | `6` | `() -> bool` | Recompute SHA-256 over all compiled binary nodes and verify against manifest (cached per file sig). |
| `_buildCsrFromSqlite` | internal | `L284` | `13` | `(manifest) -> CSRHotIndex` | - |
| `loadHotIndex` | **public** | `L318` | `6` | `() -> int` | Load compiled binary blackbox into RAM as a compact float16 CSR-IVF index (<8 ms cached). |
| `_fetchHintsAndBlobs` | internal | `L333` | `5` | `(nodeIds) -> dict[int, tuple[str, bytes]]` | - |
| `_fetchHintsOnly` | internal | `L345` | `5` | `(nodeIds) -> dict[int, str]` | - |
| `queryBatchForSolver` | **public** | `L357` | `11` | `(nodes, basisMask, similarityTau, nprobe, topK) -> tuple[np.ndarray, tuple[str, ...], l...` | Vectorized single-GEMM symbolic batch query (wComplex=0.0) for solveSongDna. |
| `queryMaskedUniverse` | **public** | `L388` | `11` | `(queryNode, basisMask, topK, vebKeyRadius, wSym, wComplex) -> list[UniverseQueryHit]` | Masked Joint Universe Lookup via CSR-IVF float16 single-GEMM + lazy top-K hydration. |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_splitU64` | internal | `L99` | `1` | `(u64) -> tuple[int, int, int]` | - |
| `_joinU64` | internal | `L103` | `1` | `(b1, b2, b3) -> int` | - |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [44. Sparse vEB Tree & Morton Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) | Next: [46. Song DNA Solver & DNA Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md)
