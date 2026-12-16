# 44. Sparse van Emde Boas Tree & 3-Basis Morton Bitstrings

> Lazy O(log log U) integer universe tree (`VEBTree.py`), 64-bit partitioned SimHash + Internal Norm (`BitstringCodec.py`), and 48D bar packing (`BarPacker.py`).

## 3-Basis Planar Bar Representation (`BarPacker.py`)

Every active `(measure, instrument)` bar is packed into a compact, zero-raw-score-leakage `BarFootprintNode` spanning **48 continuous features** across three orthogonal bases:

1. **Basis 1 (20D Melodic & Harmonic Structure)**: Note density, pitch center/span, up/down/repeat contour, stepwise/leap ratios, **`chromaticRatio`**, **`harmonicTension`**, syncopation, triplet fraction, polyphony, pitch-class entropy, and 6-bucket interval histogram.
2. **Basis 2 (12D Articulation & Expressive Dynamics)**: Dynamic level & variance, crescendo/diminuendo flags, staccato/legato/tenuto/accent/appoggiatura ratios, tempo curve, mixer gain, and duty cycle.
3. **Basis 3 (16D Timbre & Register)**: 5D family one-hot, register norm, log spectral centroid, tail decay norm, and 8D harmonic profile.

## Partitioned 64-Bit SimHash & 24-Bit Morton Z-Order (`BitstringCodec.py`)

- **`encodeBitstringU64`**: Packs 24 bits (Basis 1) + 20 bits (Basis 2) + 20 bits (Basis 3) into a single `uint64` enabling $O(1)$ bitwise masked Hamming search (`MASK_BASIS1`, `MASK_BASIS2`, `MASK_BASIS3`, `MASK_ALL`).
- **`encodeMortonU24`**: Interleaves 8-bit principal summaries of `(Basis1, Basis2, Basis3)` onto a 24-bit 3D Morton Z-order space-filling key $k \in [0, 2^{24}-1]$.
- **`computeInternalNorm`**: Combines weighted continuous feature RMS distance (with `8.0x` musical saliency weighting on `chromaticRatio` and `harmonicTension` so diatonic Baroque bars never outrank polychordal modern bars purely due to shared concert-hall reverberation) with complex Laplace shard distance $\|z_a - z_b\|_{\mathbb{C}}$.

## Sparse van Emde Boas Tree (`VEBTree.py`)

`SparseVEBTree(bits=24)` implements a lazy recursive vEB integer universe tree over $U = 2^{24}$ (`16,777,216` possible keys) allocating clusters strictly on demand, supporting $O(\log \log U)$ `insert`, `member`, `predecessor`, `successor`, and `kNearestKeys` (verified exhaustively against a sorted `bisect` oracle across `2,013` random + boundary keys in `tests/test_dna_part_b.py`).

## Mathematical Formulations & Sparse vEB Tree + 64-Bit Morton Codec

`VEBTree.py` implements a **hash-backed Sparse van Emde Boas tree** over `64`-bit integer universe `U = 2^64` achieving **double-logarithmic successor/predecessor complexity**:

$$
T(u) = T(\sqrt{u}) + O(1) \implies T(U) = O(\log \log U)
$$

- **64-Bit Z-Order Morton Interleaving (`BitstringCodec.py`)**: Interleaves quantized multi-basis musical descriptor bits into `code64`, with **harmonic saliency weighting** (`w_8 = w_9 = 8.0` for `chromaticRatio` and `harmonicTension`) inside `computeInternalNorm`:

$$
d_{\text{norm}}(\mathbf{x}, \mathbf{y}) = \sqrt{\sum_{j} w_j \, (x_j - y_j)^2}, \qquad w_8 = w_9 = 8.0
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 5B: Stage 3++ vEB DNA**
- **Owned Tree Nodes**: `4` module(s) (`BitstringCodec.py, Schema.py, VEBTree.py, __init__.py`)
- **Graphify Community Membership**: `Community 5`, `Community 26`, `Community 38`, `Community 60`, `Community 76`, `Community 89`
- **Live AST Footprint**: `36` Graphify symbol nodes, `346` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_dna_VEBUniverse_py["VEBUniverse.py (19)"]
    UP_engine_dna_DNASolver_py["DNASolver.py (10)"]
    UP_engine_dna_BarPacker_py["BarPacker.py (9)"]
    UP_engine_dna_BarPackerFeatures_py["BarPackerFeatures.py (7)"]
    UP_engine_dna_CorpusBuilder_py["CorpusBuilder.py (6)"]
    UP_engine_dna_LaplaceShard_py["LaplaceShard.py (6)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_dna_BitstringCodec_py["BitstringCodec.py"]
    OW_engine_dna_Schema_py["Schema.py"]
    OW_engine_dna_VEBTree_py["VEBTree.py"]
    OW_engine_dna___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_dna_InstrumentTaxonomy_py["InstrumentTaxonomy.py (11)"]
    DN_engine_Schema_py["Schema.py (7)"]
    DN_engine_dna_DNASolver_py["DNASolver.py (6)"]
    DN_engine_dna_LaplaceShard_py["LaplaceShard.py (6)"]
    DN_engine_dna_Benchmark_py["Benchmark.py (5)"]
    DN_engine_dna_DNABridge_py["DNABridge.py (5)"]
  end
  OW_engine_dna___init___py --> OW_engine_dna_BitstringCodec_py
  UP_engine_dna_BarPacker_py --> OW_engine_dna_BitstringCodec_py
  UP_engine_dna_VEBUniverse_py --> OW_engine_dna_BitstringCodec_py
  UP_engine_dna_DNASolver_py --> OW_engine_dna_BitstringCodec_py
  OW_engine_dna_BitstringCodec_py --> DN_engine_dna_LaplaceShard_py
  OW_engine_dna_BitstringCodec_py --> OW_engine_dna_Schema_py
  OW_engine_dna_VEBTree_py --> OW_engine_dna_Schema_py
  UP_engine_dna_DNASolver_py --> OW_engine_dna_Schema_py
  UP_engine_dna_VEBUniverse_py --> OW_engine_dna_Schema_py
  UP_engine_dna_BarPackerFeatures_py --> OW_engine_dna_Schema_py
  UP_engine_dna_LaplaceShard_py --> OW_engine_dna_Schema_py
  OW_engine_dna___init___py --> OW_engine_dna_Schema_py
  UP_engine_dna_CorpusBuilder_py --> OW_engine_dna_Schema_py
  UP_engine_dna_BarPacker_py --> OW_engine_dna_Schema_py
  OW_engine_dna_Schema_py --> DN_engine_Schema_py
  UP_engine_dna_VEBUniverse_py --> OW_engine_dna_VEBTree_py
  OW_engine_dna___init___py --> DN_engine_dna_InstrumentTaxonomy_py
  OW_engine_dna___init___py --> DN_engine_dna_DNASolver_py
  OW_engine_dna___init___py --> DN_engine_dna_Benchmark_py
  OW_engine_dna___init___py --> DN_engine_dna_DNABridge_py
  OW_engine_dna___init___py --> DN_engine_dna_LaplaceShard_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/dna/VEBUniverse.py` | `19` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/DNASolver.py` | `10` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/BarPacker.py` | `9` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/BarPackerFeatures.py` | `7` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/CorpusBuilder.py` | `6` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/LaplaceShard.py` | `6` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/CLI.py` | `1` | [03-CLI-Reference](03-CLI-Reference.md) |
| `engine/dna/CSRIndex.py` | `1` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/InstrumentTaxonomy.py` | `1` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/dna/InstrumentTaxonomy.py` | `11` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/Schema.py` | `7` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/dna/DNASolver.py` | `6` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/LaplaceShard.py` | `6` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/Benchmark.py` | `5` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/DNABridge.py` | `5` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/ExternalFetcher.py` | `5` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/BarPackerFeatures.py` | `4` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/CSRIndex.py` | `4` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/VEBUniverse.py` | `4` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/CorpusBuilder.py` | `3` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/BarPacker.py` | `2` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `11` |
| `tests/test_dna_part_a.py` | `7` |
| `tests/test_dna_part_c.py` | `3` |
| `tests/test_s13_wp_n5b_fixes_and_hygiene.py` | `2` |
| `tests/test_dna_part_b.py` | `1` |
| `tests/test_dna_part_d.py` | `1` |
| `tests/test_dna_part_e_benchmark.py` | `1` |
| `tests/test_real_world_blind_benchmarks.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/dna/BitstringCodec.py` | `engine.dna.BitstringCodec` | `223` | `7` | `C38` | `80` | `15` | `0` | `5` / `4` |
| `engine/dna/Schema.py` | `engine.dna.Schema` | `175` | `1` | `C38` | `127` | `0` | `5` | `0` / `0` |
| `engine/dna/VEBTree.py` | `engine.dna.VEBTree` | `204` | `12` | `C60` | `68` | `2` | `1` | `2` / `0` |
| `engine/dna/__init__.py` | `engine.dna` | `171` | `0` | `C26` | `71` | `0` | `0` | `0` / `0` |

### `engine/dna/BitstringCodec.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `MASK_BASIS1` | `L17` | `(1 << 24) - 1 << 40` |
| `MASK_BASIS2` | `L18` | `(1 << 20) - 1 << 20` |
| `MASK_BASIS3` | `L19` | `(1 << 20) - 1` |
| `MASK_MELODY_ORNAMENT` | `L20` | `MASK_BASIS1 \| MASK_BASIS2` |
| `MASK_ALL` | `L21` | `(1 << 64) - 1` |
| `_H_BASIS1` | `L31` | `_makeHyperplanes(seed=314159, dim=20, nBits=24)` |
| `_H_BASIS2` | `L32` | `_makeHyperplanes(seed=271828, dim=12, nBits=20)` |
| `_H_BASIS3` | `L33` | `_makeHyperplanes(seed=161803, dim=16, nBits=20)` |
| `_C_BASIS1` | `L36` | `np.array([0.35, 0.5, 0.3, 0.33, 0.33, 0.2, 0.5, 0.2, 0.15, 0.15, 0.15, 0.1, 0.15, 0.45] + [0.16] * 6, dtype=np.float64)` |
| `_C_BASIS2` | `L41` | `np.array([0.55, 0.15, 0.15, 0.15, 0.2, 0.25, 0.15, 0.15, 0.1, 0.5, 0.5, 0.6], dtype=np.float64)` |
| `_C_BASIS3` | `L45` | `np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.47, 0.48, 0.28, 0.85, 0.55, 0.4, 0.32, 0.26, 0.22, 0.19, 0.16], dtype=np.float64)` |
| `_W_BASIS3` | `L51` | `np.array([1.0, 1.0, 1.0, 1.0, 1.0, 2.6, 2.6, 1.8] + [0.85] * 8, dtype=np.float64)` |
| `_W_NORM_BASIS1` | `L174` | `np.ones(20, dtype=np.float64)` |
| `_W_NORM_BASIS2` | `L177` | `np.ones(12, dtype=np.float64)` |
| `_W_NORM_BASIS3` | `L178` | `np.ones(16, dtype=np.float64)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_makeHyperplanes` | internal | `L24` | `1` | `(seed, dim, nBits) -> np.ndarray` | - |
| `_simhashBits` | internal | `L57` | `4` | `(vec, hyperplanes, center, weights) -> int` | - |
| `encodeBitstringU64` | **public** | `L74` | `1` | `(b1, b2, b3) -> int` | Encode the 3-basis planar bar vector into a deterministic 64-bit partitioned Locality-Preserving SimHash bitstring supporting O(1) bitwis... |
| `maskedHammingDistance` | **public** | `L89` | `2` | `(aU64, bU64, mask) -> float` | Normalized Hamming distance in [0.0, 1.0] restricted strictly to unmasked basis bits. |
| `_spread8To24` | internal | `L98` | `3` | `(x) -> int` | Spread 8 bits of `x` across every 3rd bit position of a 24-bit integer. |
| `_compact24To8` | internal | `L108` | `3` | `(m) -> int` | - |
| `encodeMortonU24` | **public** | `L116` | `1` | `(b1, b2, b3) -> int` | Encode 3-basis scalar coordinates onto a 24-bit 3D Morton Z-Order space-filling curve key in [0, 2^24 - 1], preserving 3D spatial localit... |
| `decodeMortonU24` | **public** | `L163` | `1` | `(morton) -> tuple[int, int, int]` | Inverse of `encode_morton_u24` -> (q1, q2, q3) each in 0..255. |
| `computeInternalNorm` | **public** | `L181` | `7` | `(nodeA, nodeB, basisMask, wSym, wComplex) -> float` | Internal Norm Bridge combining masked 3-basis continuous vector distance + Laplace complex acoustic shard distance \\|\\|z_a - z_b\\|\\|_... |

### `engine/dna/Schema.py`

#### Classes & Complete Data Contracts

##### `Basis1MelodicVector(CamelModel)` (`L8`) — Basis 1 (20D): Melodic contour, rhythmic complexity, voice-leading, and harmonic tension for a single (bar, instrument) node.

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
| `intervalHist6` | `list[float]` | `Field(default_factory=lambda: [0.0] * 6, min_length=6, max_length=6)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `toArray` | **public** | `L31` | `1` | `() -> np.ndarray` | - |

##### `Basis2OrnamentVector(CamelModel)` (`L54`) — Basis 2 (12D): Ornamentation, articulation FSM profile, dynamics/hairpins, tempo curve, and mixer branch state for a single (bar, instrument) node.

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
| `toArray` | **public** | `L73` | `1` | `() -> np.ndarray` | - |

##### `Basis3SoundVector(CamelModel)` (`L93`) — Basis 3 (16D): Core internal instrument handling, orchestral family domain, register, spectral centroid, de-tail decay, and H1..H8 harmonic overtone fingerprint.

| Field | Type | Default |
|---|---|---|
| `familyOnehot5` | `list[float]` | `Field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0, 0.0], min_length=5, max_le...` |
| `registerNorm` | `float` | `Field(default=0.5, ge=0.0, le=1.0)` |
| `spectralCentroidLogNorm` | `float` | `Field(default=0.5, ge=0.0, le=1.0)` |
| `tailDecayNorm` | `float` | `Field(default=0.25, ge=0.0, le=1.0)` |
| `harmonicProfile8` | `list[float]` | `Field(default_factory=lambda: [1.0] + [0.0] * 7, min_length=8, max_length=8)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `toArray` | **public** | `L106` | `1` | `() -> np.ndarray` | - |

##### `LaplaceComplexShard(CamelModel)` (`L119`) — Phase-invariant 3D Laplace s-plane acoustic shard (s = sigma + j*d_omega) across K=8 harmonic bands:

| Field | Type | Default |
|---|---|---|
| `magnitudes` | `list[float]` | `Field(default_factory=lambda: [0.0] * 8, min_length=8, max_length=8)` |
| `dampingSigmas` | `list[float]` | `Field(default_factory=lambda: [0.0] * 8, min_length=8, max_length=8)` |
| `freqModDomega` | `list[float]` | `Field(default_factory=lambda: [0.0] * 8, min_length=8, max_length=8)` |
| `onsetSharpness` | `float` | `Field(default=0.0, ge=0.0, le=1.0)` |
| `meanDampingSigma` | `float` | `0.0` |
| `meanVibratoCents` | `float` | `0.0` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `toComplexArray` | **public** | `L137` | `1` | `() -> np.ndarray` | Map (A_k, sigma_k, d_omega_k) onto complex Laplace pole coordinates: |

##### `BarFootprintNode(CamelModel)` (`L150`) — Packed 3-basis planar bar-instrument footprint node paired with its Laplace complex acoustic shard and locality-preserving integer keys (64-bit partitioned SimHash +

| Field | Type | Default |
|---|---|---|
| `pieceId` | `str` | `'target'` |
| `styleLabel` | `str` | `'unknown'` |
| `measureNumber` | `int` | `Field(ge=1)` |
| `instrumentId` | `str` | `-` |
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
| `planarVector48` | **public** | `L172` | `1` | `() -> np.ndarray` | - |

### `engine/dna/VEBTree.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_PACKED_FLOAT_COUNT` | `L16` | `75` |
| `_PACKED_STRUCT` | `L17` | `struct.Struct(f'<{_PACKED_FLOAT_COUNT}f')` |

#### Classes & Complete Data Contracts

##### `SparseVEBTree` (`L20`) — Lazy/Sparse Van Emde Boas integer universe tree over U = 2^bits (default U = 2^24).

| Field | Type | Default |
|---|---|---|
| `__slots__` | `tuple` | `('bits', 'lowBits', 'highBits', 'lowMask', 'min', 'max', 'mask', 'summary', '...` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L29` | `3` | `(bits) -> None` | - |
| `_checkKey` | internal | `L42` | `3` | `(x) -> None` | - |
| `_insertBase4` | internal | `L46` | `3` | `(x) -> None` | - |
| `insert` | **public** | `L54` | `11` | `(x) -> None` | - |
| `member` | **public** | `L80` | `12` | `(x) -> bool` | - |
| `_successorRecursive` | internal | `L92` | `10` | `(x) -> int \| None` | - |
| `successor` | **public** | `L104` | `7` | `(x) -> int \| None` | - |
| `_predecessorRecursive` | internal | `L114` | `10` | `(x) -> int \| None` | - |
| `predecessor` | **public** | `L126` | `7` | `(x) -> int \| None` | - |
| `kNearestKeys` | **public** | `L136` | `12` | `(queryKey, k) -> list[int]` | Retrieve up to `k` distinct keys closest in integer distance to `query_key`. |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `packNodeBlob` | **public** | `L154` | `1` | `(node) -> bytes` | Serialize a BarFootprintNode's 48D planar vector + 27D Laplace shard into compressed binary. |
| `unpackNodeBlob` | **public** | `L165` | `8` | `(blob, styleLabel, measureNumber, noteCount, mortonU24, bitstringU64, instrumentFamily) -> B...` | Reconstruct a verified BarFootprintNode from its compiled blackbox binary blob. |

### `engine/dna/__init__.py`

**Package Re-Exports**:

- From `engine.dna.BarPacker`: `packGraphToBarFootprints`
- From `engine.dna.BarPackerFeatures`: `computeLogNoteDensity`, `computeOnsetClusterPolyphony`, `computeRelRegisterNorm`
- From `engine.dna.CSRIndex`: `CSRHotIndex`, `buildCsrIndex`, `viterbiStyleTrajectory`
- From `engine.dna.Benchmark`: `Stage3ppBenchmarkReport`, `StyleBenchmarkRow`, `buildUnseenBenchmarkPieces`, `runStage3ppLiveBenchmark`
- From `engine.dna.BitstringCodec`: `MASK_ALL`, `MASK_BASIS1`, `MASK_BASIS2`, `MASK_BASIS3`, `MASK_MELODY_ORNAMENT`, `computeInternalNorm`, `decodeMortonU24`, `encodeBitstringU64`, `encodeMortonU24`, `maskedHammingDistance`
- From `engine.dna.CorpusBuilder`: `STYLE_CATALOG`, `compileDnaUniverse`, `compileScaledDnaUniverse`, `parseExternalMidiToGraph`, `parseExternalMusicxmlToGraph`
- From `engine.dna.DNABridge`: `adaptPriorToDna`, `applyDnaConductorReinforcement`, `buildDnaPromptContext`, `isProtectedNoteOvercorrection`
- From `engine.dna.DNASolver`: `BarDNAResult`, `BarPairMatch`, `SongDNAProfile`, `StyleTransition`, `solveSongDna`
- From `engine.dna.ExternalFetcher`: `BLIND_BENCHMARK_SPECS`, `DEFAULT_BLIND_BENCHMARK_DIR`, `DEFAULT_EXTERNAL_CORPUS_DIR`, `DEFAULT_SCALED_CORPUS_DIR`, `HOLD_OUT_PATTERNS`, `REAL_EXTERNAL_CORPUS_SPECS`, `alignLiveAudioToScoreBars`, `fetchBlindBenchmarkAssets`, `fetchRealExternalCorpus`, `fetchScaledExternalCorpus`, `isHeldOutPath`
- From `engine.dna.InstrumentTaxonomy`: `CANONICAL_INSTRUMENTS`, `INSTRUMENT_BY_ID`, `INSTRUMENT_ID_BY_NAME`, `TOTAL_PROTOTYPE_BUDGET`, `UNPITCHED_RHYTHMIC_MASK_48`, `CanonicalInstrumentSpec`, `CompiledUniverseV2`, `ProvenanceRecord`, `applyInstrumentFeatureMask`, `auditCoverageFloor`, `compileUniverseV2`, `empiricalBayesAlpha`, `isTierAGlobalPd`, `resolveCanonicalInstrumentId`, `shrinkToFamilySimilarity`
- From `engine.dna.LaplaceShard`: `complexShardDistance`, `extractLaplaceShard`
- From `engine.dna.Schema`: `BarFootprintNode`, `Basis1MelodicVector`, `Basis2OrnamentVector`, `Basis3SoundVector`, `LaplaceComplexShard`
- From `engine.dna.VEBUniverse`: `BLACKBOX_SCHEMA_VERSION`, `DNAUniverseStore`, `SparseVEBTree`, `UniverseManifest`, `UniverseQueryHit`, `packNodeBlob`, `unpackNodeBlob`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [43. Orchestration Prior & Hybrid Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) | Next: [45. DNA Universe Store & Laplace Shards](45-DNA-Universe-Store-And-Laplace-Shards.md)
