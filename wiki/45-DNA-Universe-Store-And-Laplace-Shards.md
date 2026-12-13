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

## Mathematical Formulations & Multi-Mask DNA Universe & Laplace Shards

`VEBUniverse.py`, `LaplaceShard.py`, and `BarPacker.py` index musical measures across **projected bitmask subspaces** (`MASK_ALL`, `MASK_BASIS1`, `MASK_RHYTHM`, `MASK_HARMONY`) stored in compact binary `.smmdna` shards:

$$
\mathcal{Q}(q, M) = \operatorname{topK}_{x \in \text{vEB}(M)} \Big\{ d_{\text{norm}}(q, x) \;\Big|\; x \in [\text{pred}_M(q \& M),\; \text{succ}_M(q \& M)] \Big\}
$$

- **Laplace Spectral Compression**: Encodes bar-level harmonic + rhythmic footprints compactly so hundreds of thousands of reference bars fit in CPU RAM with sub-millisecond retrieval.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 5B: Stage 3++ vEB DNA**
- **Owned Tree Nodes**: `3` module(s) (`BarPacker.py, LaplaceShard.py, VEBUniverse.py`)
- **Graphify Community Membership**: `Community 15`, `Community 19`, `Community 31`, `Community 32`, `Community 35`, `Community 36`, `Community 51`
- **Live AST Footprint**: `53` Graphify symbol nodes, `487` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_dna_DNASolver_py["DNASolver.py (14)"]
    UP_engine_dna_CorpusBuilder_py["CorpusBuilder.py (13)"]
    UP_engine_dna___init___py["__init__.py (9)"]
    UP_engine_dna_Benchmark_py["Benchmark.py (8)"]
    UP_engine_Pipeline_py["Pipeline.py (5)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (4)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_dna_BarPacker_py["BarPacker.py"]
    OW_engine_dna_LaplaceShard_py["LaplaceShard.py"]
    OW_engine_dna_VEBUniverse_py["VEBUniverse.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (47)"]
    DN_engine_dna_Schema_py["Schema.py (26)"]
    DN_engine_Config_py["Config.py (12)"]
    DN_engine_dna_BitstringCodec_py["BitstringCodec.py (10)"]
    DN_engine_dna_VEBTree_py["VEBTree.py (9)"]
    DN_engine_spectral_CQTNMF_py["CQTNMF.py (6)"]
  end
  UP_engine_dna_CorpusBuilder_py --> OW_engine_dna_BarPacker_py
  UP_engine_dna_DNASolver_py --> OW_engine_dna_BarPacker_py
  UP_engine_dna___init___py --> OW_engine_dna_BarPacker_py
  OW_engine_dna_BarPacker_py --> DN_engine_Schema_py
  OW_engine_dna_BarPacker_py --> DN_engine_dna_Schema_py
  OW_engine_dna_BarPacker_py --> DN_engine_Config_py
  OW_engine_dna_BarPacker_py --> DN_engine_dna_BitstringCodec_py
  OW_engine_dna_BarPacker_py --> DN_engine_spectral_CQTNMF_py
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
| `engine/dna/DNASolver.py` | `14` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/CorpusBuilder.py` | `13` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/__init__.py` | `9` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/dna/Benchmark.py` | `8` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/Pipeline.py` | `5` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineFrontend.py` | `4` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRefinement.py` | `4` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/dna/BitstringCodec.py` | `3` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `47` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/dna/Schema.py` | `26` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/Config.py` | `12` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/dna/BitstringCodec.py` | `10` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/dna/VEBTree.py` | `9` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/spectral/CQTNMF.py` | `6` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/calibration/DeTailStore.py` | `5` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_dna_part_b.py` | `9` |
| `tests/test_dna_part_a.py` | `7` |
| `tests/test_gate6_dna_scale.py` | `6` |
| `tests/test_dna_part_e_benchmark.py` | `5` |
| `tests/test_real_world_blind_benchmarks.py` | `5` |
| `tests/test_all_features_and_byok_isolated.py` | `3` |
| `tests/test_dna_part_c.py` | `3` |
| `tests/test_dna_part_d.py` | `3` |
| `tests/test_unit1e_hybrid_ropetree_dna_loop.py` | `3` |
| `tests/test_unit1f_form_and_concert_engraving.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/dna/BarPacker.py` | `engine.dna.BarPacker` | `549` | `13` | `C19` | `175` | `6` | `0` | `1` / `19` |
| `engine/dna/LaplaceShard.py` | `engine.dna.LaplaceShard` | `331` | `8` | `C36` | `123` | `0` | `0` | `2` / `12` |
| `engine/dna/VEBUniverse.py` | `engine.dna.VEBUniverse` | `314` | `9` | `C35` | `189` | `3` | `4` | `0` / `2` |

### `engine/dna/BarPacker.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_DYN_TO_NORM` | `L28` | `{'pp': 0.0, 'p': 0.2, 'mp': 0.4, 'mf': 0.6, 'f': 0.8, 'ff': 1.0}` |
| `_FAMILY_INDEX` | `L37` | `{'strings': 0, 'woodwinds': 1, 'brass': 2, 'percussion': 3, 'keyboard': 4}` |
| `_MAJOR_SCALE_PCS` | `L46` | `{0, 2, 4, 5, 7, 9, 11}` |
| `_MINOR_SCALE_PCS` | `L47` | `{0, 2, 3, 5, 7, 8, 10, 11}` |
| `_TENSION_INTERVALS` | `L50` | `{1, 6, 11}` |
| `_SOFT_TENSION_INTERVALS` | `L51` | `{2, 10}` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_diatonicPcsForKey` | internal | `L54` | `3` | `(keyFifths, keyMode) -> set[int]` | - |
| `_intervalHistBucket` | internal | `L64` | `6` | `(ad) -> int` | - |
| `_computeContourAndIntervals` | internal | `L76` | `11` | `(seq) -> tuple[float, float, float, float, float, list[float]]` | - |
| `_computeHarmonicTension` | internal | `L111` | `10` | `(seq, allBarNotes) -> float` | - |
| `_computeSyncopationRatio` | internal | `L129` | `3` | `(seq, barStart, secPerBeat) -> float` | - |
| `_computePitchClassEntropy` | internal | `L139` | `2` | `(pitches) -> float` | - |
| `_buildBasis1` | internal | `L147` | `7` | `(barNotes, allBarNotes, barStart, secPerBeat, beatsPerBar, diatonicPcs, tripletFraction) ->...` | - |
| `_detectBarHairpins` | internal | `L196` | `6` | `(hairpins, instId, barStart, barEnd) -> tuple[float, float]` | - |
| `_detectBarTempoNorm` | internal | `L213` | `5` | `(tempoCurves, barStart, barEnd) -> float` | - |
| `_computeArticulationRatios` | internal | `L224` | `2` | `(barNotes) -> tuple[float, float, float, float, float]` | - |
| `_buildBasis2` | internal | `L238` | `4` | `(barNotes, barStart, barEnd, instId, hairpins, tempoCurves, mixerGain) -> Basis2OrnamentVector` | - |
| `_buildBasis3` | internal | `L283` | `10` | `(spec, barNotes, recMap, shardMags) -> Basis3SoundVector` | - |
| `_loadDetailRecordMap` | internal | `L327` | `4` | `(store, presetName, dynamicKey) -> dict[tuple[str, int], DeTailRecord]` | - |
| `_buildTripletCounts` | internal | `L341` | `3` | `(graph, beatsPerBar) -> dict[tuple[int, str], list[int]]` | - |
| `_buildDynamicBarWindows` | internal | `L353` | `12` | `(graph, beatsPerBar, secPerBeat, totalSec) -> list[tuple[int, float, float, float]]` | - |
| `_buildBarWindows` | internal | `L394` | `3` | `(graph, beatsPerBar, barSec, secPerBeat, totalSec, totalBars) -> list[tuple[int, float, floa...` | - |
| `_sliceBarNotes` | internal | `L407` | `5` | `(sortedNotes, noteStarts, t0, t1) -> list[NoteEvent]` | - |
| `_extractBarAudioAndCqt` | internal | `L424` | `9` | `(mNum, t0, t1, audio, sampleRate, ccfg, barAudioSlices) -> tuple[np.ndarray \| None, np.ndar...` | - |
| `_packInstrumentBarNode` | internal | `L449` | `4` | `(spec, instNotes, allBarNotes, mNum, t0, t1, barSpb, beatsPerBar, diatonicPcs, tripletCounts...` | - |
| `packGraphToBarFootprints` | **public** | `L503` | `13` | `(graph, preset, audio, sampleRate, store, dynamicKey, cqtCfg, pieceId, styleLabel, includeEm...` | Pack every active (measure, instrument) into a 3-Basis + Laplace BarFootprintNode. |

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
| `BLACKBOX_SCHEMA_VERSION` | `L20` | `'3pp.v1'` |
| `_UNIVERSE_SCHEMA_SQL` | `L22` | `'\nCREATE TABLE IF NOT EXISTS universe_manifest (\n    id INTEGER PRIMARY KEY CHECK (id = 1),\n    schema_version TEXT NOT NULL,\n    compiled_at_utc TEXT NOT NULL,\n    preset_name TEXT NOT NULL,\n    codec_profile T...` |
| `_POPCOUNT_LUT` | `L61` | `np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)` |

#### Classes & Complete Data Contracts

##### `UniverseManifest(CamelModel)` (`L64`)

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

##### `UniverseQueryHit(CamelModel)` (`L75`)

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

##### `_HotEntry` (`L95`)

| Field | Type | Default |
|---|---|---|
| `__slots__` | `tuple` | `('nodeId', 'styleLabel', 'eraGroup', 'mortonU24', 'bitstringU64', 'exemplarHi...` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L101` | `1` | `(nodeId, styleLabel, eraGroup, mortonU24, bitstringU64, exemplarHint, node, *, instrume...` | - |
| `node` | **public** | `L120` | `2` | `() -> BarFootprintNode` | - |

##### `DNAUniverseStore` (`L130`) — Invariant, pre-compiled hot local blackbox store for Stage 3++ Music DNA.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L133` | `1` | `(dbPath) -> None` | - |
| `_connect` | internal | `L145` | `2` | `() -> Iterator[sqlite3.Connection]` | - |
| `writeCompiledUniverse` | **public** | `L158` | `4` | `(nodesWithHints, styleCatalog, presetName, codecProfile) -> UniverseManifest` | Atomically replace the blackbox store with freshly compiled bar footprints. |
| `readManifest` | **public** | `L214` | `2` | `() -> UniverseManifest \| None` | - |
| `verifyIntegrity` | **public** | `L227` | `4` | `() -> bool` | Recompute SHA-256 over all compiled binary nodes and verify against manifest. |
| `loadHotIndex` | **public** | `L244` | `4` | `() -> int` | Load compiled binary blackbox into RAM and construct the SparseVEBTree (U = 2^24). |
| `_collectCandidates` | internal | `L269` | `9` | `(queryNode, basisMask, topK, vebKeyRadius) -> dict[int, _HotEntry]` | - |
| `queryMaskedUniverse` | **public** | `L287` | `4` | `(queryNode, basisMask, topK, vebKeyRadius, wSym, wComplex) -> list[UniverseQueryHit]` | Masked Joint Universe Lookup via SparseVEBTree + masked Hamming + Internal Norm. |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_splitU64` | internal | `L87` | `1` | `(u64) -> tuple[int, int, int]` | - |
| `_joinU64` | internal | `L91` | `1` | `(b1, b2, b3) -> int` | - |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [44. Sparse vEB Tree & Morton Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) | Next: [46. Song DNA Solver & DNA Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md)
