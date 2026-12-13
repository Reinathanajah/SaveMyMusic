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

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/dna/VEBTree.py` | `engine.dna.VEBTree` | 204 | 12 | 1 | 2 |
| `engine/dna/BitstringCodec.py` | `engine.dna.BitstringCodec` | 223 | 7 | 0 | 9 |
| `engine/dna/BarPacker.py` | `engine.dna.BarPacker` | 549 | 12 | 0 | 20 |
| `engine/dna/__init__.py` | `engine.dna` | 125 | 0 | 0 | 0 |

### `engine/dna/VEBTree.py`
#### Classes & Data Contracts

- **`SparseVEBTree`**: Lazy/Sparse Van Emde Boas integer universe tree over U = 2^bits (default U = 2^24).
  - Methods: `insert(x)`, `member(x)`, `successor(x)`, `predecessor(x)`, `kNearestKeys(queryKey, k)`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `packNodeBlob` | `(node)` -> `bytes` | 1 | Serialize a BarFootprintNode's 48D planar vector + 27D Laplace shard into compressed binary. |
| `unpackNodeBlob` | `(blob, styleLabel, measureNumber, noteCount, mortonU24, bitstringU64, ...)` -> `BarFootprintNode` | 8 | Reconstruct a verified BarFootprintNode from its compiled blackbox binary blob. |

### `engine/dna/BitstringCodec.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `encodeBitstringU64` | `(b1, b2, b3)` -> `int` | 1 | Encode the 3-basis planar bar vector into a deterministic 64-bit partitioned |
| `maskedHammingDistance` | `(aU64, bU64, mask)` -> `float` | 2 | Normalized Hamming distance in [0.0, 1.0] restricted strictly to unmasked basis bits. |
| `encodeMortonU24` | `(b1, b2, b3)` -> `int` | 1 | Encode 3-basis scalar coordinates onto a 24-bit 3D Morton Z-Order space-filling curve |
| `decodeMortonU24` | `(morton)` -> `tuple[int, int, int]` | 1 | Inverse of `encode_morton_u24` -> (q1, q2, q3) each in 0..255. |
| `computeInternalNorm` | `(nodeA, nodeB, basisMask, wSym, wComplex)` -> `float` | 7 | Internal Norm Bridge combining masked 3-basis continuous vector distance + |

### `engine/dna/BarPacker.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `packGraphToBarFootprints` | `(graph, preset, audio, sampleRate, store, dynamicKey, ...)` -> `list[BarFootprintNode]` | 12 | Pack every active (measure, instrument) into a 3-Basis + Laplace BarFootprintNode. |

### `engine/dna/__init__.py`
---**Navigation:** [Wiki Home](Home.md) | Prev: [43. Orchestration Prior & Hybrid Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) | Next: [45. DNA Universe Store & Laplace Shards](45-DNA-Universe-Store-And-Laplace-Shards.md)
