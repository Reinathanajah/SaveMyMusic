# 44. DNA Schemas, 64-Bit Morton Bitstrings & Bar-Node Blob Codec

> DNA 3-Basis schemas (`dna/Schema.py`), 64-bit partitioned SimHash + 24-bit Morton Z-order + saliency norm (`BitstringCodec.py`), and deterministic `zlib` node blob packing (`VEBTree.py`).

## 3-Basis Planar Bar Representation (`dna/Schema.py`)

Every active `(measure, instrument)` bar packs **48 continuous features** across three orthogonal bases:
1. **Basis 1 (`Basis1MelodicVector`, 20D)**: Log-compressed note density, pitch center/span, contour, stepwise/leap ratios, `chromaticRatio`, `harmonicTension`, syncopation, triplet fraction, onset-cluster polyphony, pitch-class entropy, and 6-bucket interval histogram.
2. **Basis 2 (`Basis2OrnamentVector`, 12D)**: Dynamic level & variance, crescendo/diminuendo flags, staccato/legato/tenuto/accent/ornament ratios, tempo curve, mixer gain, and duty cycle.
3. **Basis 3 (`Basis3SoundVector`, 16D)**: 5D family one-hot, register norm, log spectral centroid, tail decay norm, and 8D harmonic profile (audio-free family profile during style matching; complex partial damping in `LaplaceComplexShard`).

## Partitioned 64-Bit SimHash, Morton Codec & `VEBTree.py` Reality

- **`engine/dna/BitstringCodec.py`**: Packs `24 + 20 + 20 = 64` SimHash bits (`encodeBitstringU64`), `24`-bit 3D Morton Z-order keys (`mortonU24`), and computes `computeInternalNorm` with `8.0x` harmonic saliency on `chromaticRatio` & `harmonicTension`.
- **`engine/dna/VEBTree.py` (Audited Reality)**: Currently provides deterministic `zlib` binary blob serialization (`packNodeBlob` / `unpackNodeBlob`) for `DNAUniverseStore`; fast retrieval is handled by `CSRIndex.py` (`fp16` GEMM), while true rooted multi-scale $2^k \times 2^k$ + $N \times N$ vEB bar-node structuring is specified as Domain-3 `DNA-H2` in [PRE_GPU_B.md](../PRE_GPU_B.md).

## Mathematical Formulations & 64-Bit Morton Codec + Domain-3 Rooted Multi-Scale Bar-Node Matrix (`DNA-H2`)

`engine/dna/Schema.py`, `BitstringCodec.py`, and `VEBTree.py` define the 3-Basis bar footprint representation and compact binary persistence:

- **Honest Implementation Status (`HEAD 7134099`)**: `VEBTree.py` (`70 LOC`) currently implements **only deterministic `zlib` binary blob serialization** (`packNodeBlob` / `unpackNodeBlob` over the `75`-float planar+Laplace node payload), while fast corpus retrieval is performed by `CSRIndex.py` (`fp16` single-GEMM IVF). *(Legacy doc claim of an active `O(log log 2^64)` integer vEB tree inside `VEBTree.py` was audited and pruned.)*
- **64-Bit Partitioned SimHash & Harmonic Saliency Norm (`BitstringCodec.py`)**: Interleaves Basis 1 (`24` bits) + Basis 2 (`20` bits) + Basis 3 (`20` bits) into `uint64`, plus `24`-bit 3D Morton Z-order keys `mortonU24`, with `8.0x` harmonic saliency weights on `chromaticRatio` and `harmonicTension`:

$$
d_{\text{norm}}(\mathbf{x}, \mathbf{y}) = \sqrt{\sum_{j=0}^{47} w_j \, (x_j - y_j)^2}, \qquad w_8 = w_9 = 8.0
$$

- **Domain-3 Live Implementation (`W4B-01`) — Rooted Bar-1 `O(log log U)` vEB Hierarchy (`RootedVebHierarchy` in `VEBTree.py`) & Multi-Scale Square Bar-Node Affinity Matrix (`BarNodeMatrix.py`, `DNA-H2`)**: Replaces isolated bar-by-bar quantization with two zero-padded square within-piece matrices rooted at Macro Root **Bar 1**:
  1. **Level 0 (`1`-Bar Power-of-2 Square Matrix $A^{(0)} \in \mathbb{R}^{N_{\text{sq}} \times N_{\text{sq}}}$, $N_{\text{sq}} = 2^{\lceil \log_2 M \rceil}$)**: Captures 1-bar repeats (`B22 == B24`, `B37–42`, `B148 == B154`), strictly zero-padded with `0` for $i, j > M$:

$$
A^{(0)}_{i,j} = \mathbb{1}[i, j \le M] \cdot \operatorname{ReLU}\!\Big(0.45\,\langle z_i, z_j \rangle + 0.35\,\cos(c_i, c_j) + 0.20\,\cos(r_i, r_j) - \tau_A\Big)
$$

  2. **Level 1 (Half-Length Zero-Padded Phrase-Pair Square Matrix $A^{(1)} \in \mathbb{R}^{N \times N}$, $N = \lceil M/2 \rceil$)**: Concatenates $(z_{2u-1}, z_{2u})$ per node to capture alternating odd/even 2-bar hyper-measures (`[B21,B22] == [B23,B24]`, `[B157,B158] == [B159,B160]`) without erasing odd/even parity, partitioned from Bar 1 into contiguous Variation/Section Sub-Roots via diagonal Foote checkerboard novelty + `FormAnalyzer` double barlines and recursive $O(\log\log N_{\text{sq}})$ `RootedVebHierarchy` (`insert`, `member`, `successor`, `predecessor`, `sectionForBar`) alongside backward-compatible `packNodeBlob` / `unpackNodeBlob`.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 5B: Stage 3++ vEB DNA**
- **Owned Tree Nodes**: `4` module(s) (`BitstringCodec.py, Schema.py, VEBTree.py, __init__.py`)
- **Graphify Community Membership**: `Community 26`, `Community 33`, `Community 55`, `Community 83`, `Community 121`, `Community 142`
- **Live AST Footprint**: `64` Graphify symbol nodes, `709` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_dna_VEBUniverse_py["VEBUniverse.py (19)"]
    UP_engine_dna_BarPacker_py["BarPacker.py (14)"]
    UP_engine_dna_BarNodeMatrix_py["BarNodeMatrix.py (10)"]
    UP_engine_dna_CorpusBuilder_py["CorpusBuilder.py (10)"]
    UP_engine_dna_DNASolver_py["DNASolver.py (10)"]
    UP_engine_dna_BarPackerFeatures_py["BarPackerFeatures.py (7)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_dna_BitstringCodec_py["BitstringCodec.py"]
    OW_engine_dna_Schema_py["Schema.py"]
    OW_engine_dna_VEBTree_py["VEBTree.py"]
    OW_engine_dna___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_dna_InstrumentTaxonomy_py["InstrumentTaxonomy.py (11)"]
    DN_engine_dna_DNASolver_py["DNASolver.py (6)"]
    DN_engine_SchemaBase_py["SchemaBase.py (5)"]
    DN_engine_dna_Benchmark_py["Benchmark.py (5)"]
    DN_engine_dna_ExternalFetcher_py["ExternalFetcher.py (5)"]
    DN_engine_dna_LaplaceShard_py["LaplaceShard.py (5)"]
  end
  OW_engine_dna___init___py --> OW_engine_dna_BitstringCodec_py
  UP_engine_dna_BarPacker_py --> OW_engine_dna_BitstringCodec_py
  UP_engine_dna_VEBUniverse_py --> OW_engine_dna_BitstringCodec_py
  UP_engine_dna_DNASolver_py --> OW_engine_dna_BitstringCodec_py
  OW_engine_dna_BitstringCodec_py --> DN_engine_dna_LaplaceShard_py
  OW_engine_dna_BitstringCodec_py --> OW_engine_dna_Schema_py
  OW_engine_dna_VEBTree_py --> OW_engine_dna_Schema_py
  UP_engine_dna_CorpusBuilder_py --> OW_engine_dna_Schema_py
  UP_engine_dna_BarPacker_py --> OW_engine_dna_Schema_py
  UP_engine_dna_VEBUniverse_py --> OW_engine_dna_Schema_py
  UP_engine_dna_DNASolver_py --> OW_engine_dna_Schema_py
  UP_engine_dna_BarPackerFeatures_py --> OW_engine_dna_Schema_py
  OW_engine_dna___init___py --> OW_engine_dna_Schema_py
  OW_engine_dna_Schema_py --> DN_engine_SchemaBase_py
  UP_engine_dna_BarNodeMatrix_py --> OW_engine_dna_VEBTree_py
  UP_engine_dna_VEBUniverse_py --> OW_engine_dna_VEBTree_py
  OW_engine_dna___init___py --> DN_engine_dna_InstrumentTaxonomy_py
  OW_engine_dna___init___py --> DN_engine_dna_DNASolver_py
  OW_engine_dna___init___py --> DN_engine_dna_Benchmark_py
  OW_engine_dna___init___py --> DN_engine_dna_ExternalFetcher_py
  OW_engine_dna___init___py --> DN_engine_dna_LaplaceShard_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/dna/VEBUniverse.py` | `19` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/BarPacker.py` | `14` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/BarNodeMatrix.py` | `10` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/CorpusBuilder.py` | `10` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/DNASolver.py` | `10` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/BarPackerFeatures.py` | `7` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/LaplaceShard.py` | `6` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/CSRIndex.py` | `1` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/InstrumentTaxonomy.py` | `1` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/dna/InstrumentTaxonomy.py` | `11` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/DNASolver.py` | `6` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/SchemaBase.py` | `5` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/dna/Benchmark.py` | `5` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/ExternalFetcher.py` | `5` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/LaplaceShard.py` | `5` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/BarPackerFeatures.py` | `4` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/CSRIndex.py` | `4` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/VEBUniverse.py` | `4` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/CorpusBuilder.py` | `3` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/DNABridge.py` | `3` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/BarPacker.py` | `2` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/Schema.py` | `1` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_dna_schema_contracts.py` | `33` |
| `tests/test_bitstring_codec_unit.py` | `26` |
| `tests/test_dna_solver_unit.py` | `26` |
| `tests/test_w4b_domain3_dna_matrix_and_kmgat.py` | `24` |
| `tests/test_t2_dna_dim11_variance_switchbar.py` | `17` |
| `tests/test_veb_universe_unit.py` | `16` |
| `tests/test_corpus_builder_unit.py` | `11` |
| `tests/test_s12_coupled_graph_runner.py` | `11` |
| `tests/test_s13_wp_n5b_fixes_and_hygiene.py` | `11` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `11` |
| `tests/test_dna_part_a.py` | `9` |
| `tests/test_dna_part_c.py` | `3` |
| `tests/test_laplace_shard_unit.py` | `3` |
| `tests/test_csr_index_unit.py` | `1` |
| `tests/test_dna_part_b.py` | `1` |
| `tests/test_dna_part_d.py` | `1` |
| `tests/test_dna_part_e_benchmark.py` | `1` |
| `tests/test_real_world_blind_benchmarks.py` | `1` |
| `tests/test_taxonomy_ssot.py` | `1` |
| `tests/test_w1_foundation_and_physics_parity.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/dna/BitstringCodec.py` | `engine.dna.BitstringCodec` | `273` | `9` | `C83` | `158` | `17` | `0` | `5` / `7` |
| `engine/dna/Schema.py` | `engine.dna.Schema` | `358` | `8` | `C83` | `347` | `8` | `5` | `0` / `2` |
| `engine/dna/VEBTree.py` | `engine.dna.VEBTree` | `231` | `15` | `C55` | `128` | `2` | `2` | `3` / `0` |
| `engine/dna/__init__.py` | `engine.dna` | `190` | `2` | `C26` | `76` | `1` | `0` | `0` / `2` |

### `engine/dna/BitstringCodec.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `MASK_BASIS1` | `L18` | `(1 << 24) - 1 << 40` |
| `MASK_BASIS2` | `L19` | `(1 << 20) - 1 << 20` |
| `MASK_BASIS3` | `L20` | `(1 << 20) - 1` |
| `MASK_MELODY_ORNAMENT` | `L21` | `MASK_BASIS1 \| MASK_BASIS2` |
| `MASK_ALL` | `L22` | `(1 << 64) - 1` |
| `_MORTON_U24_MAX` | `L23` | `(1 << 24) - 1` |
| `_SIMHASH_ORIGIN_BIAS` | `L25` | `0.25` |
| `_H_BASIS1` | `L49` | `_makeHyperplanes(seed=314159, dim=21, nBits=24)` |
| `_H_BASIS2` | `L50` | `_makeHyperplanes(seed=271828, dim=13, nBits=20)` |
| `_H_BASIS3` | `L51` | `_makeHyperplanes(seed=161803, dim=17, nBits=20)` |
| `_C_BASIS1` | `L54` | `np.array([0.35, 0.5, 0.3, 0.33, 0.33, 0.2, 0.5, 0.2, 0.15, 0.15, 0.15, 0.1, 0.15, 0.45] + [0.16] * 6, dtype=np.float64)` |
| `_C_BASIS2` | `L58` | `np.array([0.55, 0.15, 0.15, 0.15, 0.2, 0.25, 0.15, 0.15, 0.1, 0.5, 0.5, 0.6], dtype=np.float64)` |
| `_C_BASIS3` | `L62` | `np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.47, 0.48, 0.28, 0.85, 0.55, 0.4, 0.32, 0.26, 0.22, 0.19, 0.16], dtype=np.float64)` |
| `_W_BASIS3` | `L66` | `np.array([1.0, 1.0, 1.0, 1.0, 1.0, 2.6, 2.6, 1.8] + [0.85] * 8, dtype=np.float64)` |
| `_W_NORM_BASIS1` | `L206` | `np.ones(20, dtype=np.float64)` |
| `_W_NORM_BASIS2` | `L211` | `np.ones(12, dtype=np.float64)` |
| `_W_NORM_BASIS3` | `L212` | `np.ones(16, dtype=np.float64)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_makeHyperplanes` | internal | `L28` | `4` | `(seed, dim, nBits) -> np.ndarray` | Generate deterministic block-QR orthogonalized unit hyperplanes `[nBits, dim]`. |
| `_validateFiniteVec` | internal | `L72` | `3` | `(vec, expectedDim, label) -> np.ndarray` | - |
| `_simhashBits` | internal | `L81` | `4` | `(vec, hyperplanes, center, weights) -> int` | - |
| `encodeBitstringU64` | **public** | `L102` | `1` | `(b1, b2, b3) -> int` | Encode the 3-basis planar bar vector into a deterministic 64-bit partitioned Locality-Preserving QR-SimHash bitstring supporting O(1) bit... |
| `_validateU64Mask` | internal | `L117` | `5` | `(mask, name) -> int` | - |
| `maskedHammingDistance` | **public** | `L125` | `1` | `(aU64, bU64, mask) -> float` | Normalized Hamming distance strictly in `[0.0, 1.0]` restricted to valid unmasked 64-bit basis bits. |
| `_spread8To24` | internal | `L133` | `3` | `(x) -> int` | Spread 8 bits of `x` across every 3rd bit position of a 24-bit integer. |
| `_compact24To8` | internal | `L143` | `3` | `(m) -> int` | - |
| `encodeMortonU24` | **public** | `L151` | `1` | `(b1, b2, b3) -> int` | Encode 3-basis scalar coordinates onto a 24-bit 3D Morton Z-Order space-filling curve key in `[0, 2^24 - 1]`, rejecting any non-finite (`... |
| `decodeMortonU24` | **public** | `L198` | `4` | `(morton) -> tuple[int, int, int]` | Inverse of `encodeMortonU24` -> `(q1, q2, q3)` each in `0..255`. |
| `_collectMaskedBasisArrays` | internal | `L215` | `4` | `(nodeA, nodeB, validMask) -> tuple[np.ndarray, np.ndarray, np.ndarray]` | - |
| `computeInternalNorm` | **public** | `L238` | `9` | `(nodeA, nodeB, basisMask, wSym, wComplex) -> float` | Internal Norm Bridge combining masked 3-basis continuous vector distance + lazy-imported Laplace complex acoustic shard distance into a s... |

### `engine/dna/Schema.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `DIM_BASIS1` | `L10` | `20` |
| `DIM_BASIS2` | `L11` | `12` |
| `DIM_BASIS3` | `L12` | `16` |
| `DIM_PLANAR` | `L13` | `DIM_BASIS1 + DIM_BASIS2 + DIM_BASIS3` |
| `DIM_LAPLACE` | `L14` | `8` |
| `DIM_LAPLACE_SCALARS` | `L15` | `DIM_LAPLACE * 3 + 3` |
| `_SIMPLEX_TOL` | `L16` | `0.0001` |
| `_BAD_ID_CHARS` | `L18` | `frozenset({'\|', '\t', '\n', '\r'})` |

#### Classes & Complete Data Contracts

##### `Basis1MelodicVector(FrozenCamelModel)` (`L51`) — Basis 1 (20D): Melodic contour, rhythmic complexity, voice-leading, and harmonic tension for a single (bar, instrument) node.

| Field | Type | Default |
|---|---|---|
| `noteDensity` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `pitchCenterNorm` | `float` | `Field(default=0.5, ge=0.0, le=1.0)` |
| `pitchSpanNorm` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `contourUpRatio` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `contourDownRatio` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `contourRepeatRatio` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `stepwiseRatio` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `leapRatio` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `chromaticRatio` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `harmonicTension` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `syncopationRatio` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `tripletRatio` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `polyphonyRatio` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `pitchClassEntropy` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `intervalHist6` | `tuple[float, ...]` | `Field(default=(0.0,) * 6, min_length=6, max_length=6)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_checkIntervalHist6` | internal | `L76` | `2` | `(v) -> tuple[float, ...]` | - |
| `_validateBasis1Simplex` | internal | `L83` | `3` | `() -> Basis1MelodicVector` | - |
| `toArray` | **public** | `L92` | `2` | `() -> np.ndarray` | - |

##### `Basis2OrnamentVector(FrozenCamelModel)` (`L118`) — Basis 2 (12D): Ornamentation, articulation FSM profile, dynamics/hairpins, tempo curve, and mixer branch state for a single (bar, instrument) node.

| Field | Type | Default |
|---|---|---|
| `dynamicLevelNorm` | `float` | `Field(default=0.6, ge=0.0, le=1.0)` |
| `dynamicVariance` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `hasCrescendo` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `hasDiminuendo` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `staccatoRatio` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `legatoRatio` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `tenutoRatio` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `accentRatio` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `appoggiaturaRatio` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `tempoCurveNorm` | `float` | `Field(default=0.5, ge=0.0, le=1.0)` |
| `mixerGainNorm` | `float` | `Field(default=0.5, ge=0.0, le=1.0)` |
| `durationDutyCycle` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `toArray` | **public** | `L137` | `2` | `() -> np.ndarray` | - |

##### `Basis3SoundVector(FrozenCamelModel)` (`L160`) — Basis 3 (16D): Core internal instrument handling, orchestral family domain, register, spectral centroid, de-tail decay, and H1..H8 harmonic overtone fingerprint.

| Field | Type | Default |
|---|---|---|
| `familyOnehot5` | `tuple[float, ...]` | `Field(default=(1.0, 0.0, 0.0, 0.0, 0.0), min_length=5, max_length=5)` |
| `registerNorm` | `float` | `Field(default=0.5, ge=0.0, le=1.0)` |
| `spectralCentroidLogNorm` | `float` | `Field(default=0.5, ge=0.0, le=1.0)` |
| `tailDecayNorm` | `float` | `Field(default=0.25, ge=0.0, le=1.0)` |
| `harmonicProfile8` | `tuple[float, ...]` | `Field(default=(1.0,) + (0.0,) * 7, min_length=8, max_length=8)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_checkFamilyOnehot5` | internal | `L175` | `2` | `(v) -> tuple[float, ...]` | - |
| `_checkHarmonicProfile8` | internal | `L183` | `1` | `(v) -> tuple[float, ...]` | - |
| `toArray` | **public** | `L186` | `2` | `() -> np.ndarray` | - |

##### `LaplaceComplexShard(FrozenCamelModel)` (`L202`) — Phase-invariant 3D Laplace s-plane acoustic shard (s = sigma + j*d_omega) across K=8 harmonic bands:

| Field | Type | Default |
|---|---|---|
| `magnitudes` | `tuple[float, ...]` | `Field(default=(0.0,) * DIM_LAPLACE, min_length=DIM_LAPLACE, max_length=DIM_LA...` |
| `dampingSigmas` | `tuple[float, ...]` | `Field(default=(0.0,) * DIM_LAPLACE, min_length=DIM_LAPLACE, max_length=DIM_LA...` |
| `freqModDomega` | `tuple[float, ...]` | `Field(default=(0.0,) * DIM_LAPLACE, min_length=DIM_LAPLACE, max_length=DIM_LA...` |
| `onsetSharpness` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `meanDampingSigma` | `float` | `Field(default=0.0, le=0.0)` |
| `meanVibratoCents` | `float` | `Field(default=0.0, ge=0.0)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_checkMagnitudes` | internal | `L222` | `1` | `(v) -> tuple[float, ...]` | - |
| `_checkDampingSigmas` | internal | `L227` | `1` | `(v) -> tuple[float, ...]` | - |
| `_checkFreqModDomega` | internal | `L232` | `1` | `(v) -> tuple[float, ...]` | - |
| `_validateMeanSigmaConsistency` | internal | `L236` | `5` | `() -> LaplaceComplexShard` | - |
| `_extractBoundedCoords` | internal | `L253` | `7` | `() -> tuple[np.ndarray, np.ndarray, np.ndarray]` | - |
| `toRealTensor3d` | **public** | `L267` | `1` | `() -> np.ndarray` | Return lossless, strictly injective 3-channel coordinates (A_k, u_sigma, u_omega) in R^(8x3). |
| `toComplexArray` | **public** | `L272` | `1` | `() -> np.ndarray` | Project (A_k, sigma_k, d_omega_k) onto non-saturating complex coordinates in C^8: |

##### `BarFootprintNode(FrozenCamelModel)` (`L289`) — Packed 3-basis planar bar-instrument footprint node paired with its Laplace complex acoustic shard and locality-preserving integer keys (64-bit partitioned SimHash +

| Field | Type | Default |
|---|---|---|
| `pieceId` | `str` | `Field(default='target', min_length=1)` |
| `styleLabel` | `str` | `Field(default='unknown', min_length=1)` |
| `measureNumber` | `int` | `Field(ge=1)` |
| `instrumentId` | `str` | `Field(min_length=1)` |
| `startSec` | `float` | `Field(ge=0.0)` |
| `endSec` | `float` | `Field(gt=0.0)` |
| `noteCount` | `int` | `Field(default=0, ge=0)` |
| `basis1` | `Basis1MelodicVector` | `-` |
| `basis2` | `Basis2OrnamentVector` | `-` |
| `basis3` | `Basis3SoundVector` | `-` |
| `laplaceShard` | `LaplaceComplexShard` | `-` |
| `bitstringU64` | `int` | `Field(ge=0, le=(1 << 64) - 1)` |
| `mortonU24` | `int` | `Field(ge=0, le=(1 << 24) - 1)` |
| `relRegisterNorm` | `float` | `Field(default=0.5, ge=0.0, le=1.0)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_checkIds` | internal | `L313` | `1` | `(v, info) -> str` | - |
| `_validateNodeInvariants` | internal | `L317` | `8` | `() -> BarFootprintNode` | - |
| `planarVector48` | **public** | `L352` | `2` | `() -> np.ndarray` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateFiniteVec` | internal | `L21` | `8` | `(vals, expectedLen, name, minVal, maxVal) -> tuple[float, ...]` | - |
| `_validateCleanId` | internal | `L43` | `5` | `(value, fieldName) -> str` | - |

### `engine/dna/VEBTree.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_PACKED_FLOAT_COUNT` | `L17` | `75` |
| `_PACKED_STRUCT` | `L18` | `struct.Struct(f'<{_PACKED_FLOAT_COUNT}f')` |

#### Classes & Complete Data Contracts

##### `_VebNode` (`L80`) — Sparse recursive van Emde Boas tree over [0, U) with O(log log U) ops.

| Field | Type | Default |
|---|---|---|
| `__slots__` | `tuple` | `('u', 'lowerBits', 'lowerMask', 'minVal', 'maxVal', 'summary', 'clusters')` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L85` | `1` | `(universeSize) -> None` | - |
| `_high` | internal | `L95` | `1` | `(x) -> int` | - |
| `_low` | internal | `L98` | `1` | `(x) -> int` | - |
| `_index` | internal | `L101` | `1` | `(hi, lo) -> int` | - |
| `member` | **public** | `L104` | `8` | `(x) -> bool` | - |
| `insert` | **public** | `L114` | `9` | `(x) -> None` | - |
| `successor` | **public** | `L136` | `14` | `(x) -> int \| None` | - |
| `predecessor` | **public** | `L156` | `15` | `(x) -> int \| None` | - |

##### `RootedVebHierarchy` (`L175`) — Rooted Bar-1 van Emde Boas section, motif-class, and reprise-bridge hierarchy.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L178` | `3` | `(totalBars, universeSize) -> None` | - |
| `_validateBar` | internal | `L191` | `4` | `(barNumber) -> int` | - |
| `insert` | **public** | `L197` | `1` | `(barNumber) -> None` | - |
| `member` | **public** | `L202` | `1` | `(barNumber) -> bool` | - |
| `successor` | **public** | `L206` | `2` | `(barNumber) -> int \| None` | - |
| `predecessor` | **public** | `L211` | `2` | `(barNumber) -> int \| None` | - |
| `sectionForBar` | **public** | `L216` | `3` | `(barNumber) -> int` | - |
| `sectionSubRoots` | **public** | `L223` | `1` | `() -> tuple[int, ...]` | - |
| `registerMotifClass` | **public** | `L226` | `3` | `(classId, bars, exemplarBar) -> None` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `packNodeBlob` | **public** | `L21` | `1` | `(node) -> bytes` | Serialize a BarFootprintNode's 48D planar vector + 27D Laplace shard into compressed binary. |
| `unpackNodeBlob` | **public** | `L32` | `8` | `(blob, styleLabel, measureNumber, noteCount, mortonU24, bitstringU64, instrumentFamily) -> B...` | Reconstruct a verified BarFootprintNode from its compiled blackbox binary blob. |
| `nextPowerOfTwo` | **public** | `L74` | `1` | `(n) -> int` | Return smallest power-of-2 universe size U >= max(2, n). |

### `engine/dna/__init__.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_EXPORTS` | `L101` | `{'packGraphToBarFootprints': ('engine.dna.BarPacker', 'packGraphToBarFootprints'), 'computeLogNoteDensity': ('engine.dna.BarPackerFeatures', 'computeLogNoteDensity'), 'computeOnsetClusterPolyphony': ('engine.dna.BarPa...` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__getattr__` | internal | `L179` | `2` | `(name) -> Any` | - |
| `__dir__` | internal | `L189` | `1` | `() -> list[str]` | - |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [43. Orchestration Prior & Hybrid Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) | Next: [45. DNA Universe Store & Laplace Shards](45-DNA-Universe-Store-And-Laplace-Shards.md)
