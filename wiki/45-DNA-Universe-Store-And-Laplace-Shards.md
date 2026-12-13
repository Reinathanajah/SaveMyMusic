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

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/dna/VEBUniverse.py` | `engine.dna.VEBUniverse` | 314 | 9 | 4 | 2 |
| `engine/dna/LaplaceShard.py` | `engine.dna.LaplaceShard` | 331 | 8 | 0 | 14 |
| `engine/dna/Schema.py` | `engine.dna.Schema` | 174 | 1 | 5 | 0 |

### `engine/dna/VEBUniverse.py`
**Constants:** `BLACKBOX_SCHEMA_VERSION`

#### Classes & Data Contracts

- **`UniverseManifest(CamelModel)`**
  - Fields: `schemaVersion`, `compiledAtUtc`, `presetName`, `codecProfile`, `totalNodes`, `blackboxMode`, `styleCounts`, `sha256Digest`
- **`UniverseQueryHit(CamelModel)`**
  - Fields: `nodeId`, `styleLabel`, `eraGroup`, `mortonU24`, `bitstringU64`, `maskedHamming`, `internalNorm`, `exemplarHint`, `node`
- **`_HotEntry`**
  - Methods: `node()`
- **`DNAUniverseStore`**: Invariant, pre-compiled hot local blackbox store for Stage 3++ Music DNA.
  - Methods: `writeCompiledUniverse(nodesWithHints, styleCatalog, presetName, codecProfile)`, `readManifest()`, `verifyIntegrity()`, `loadHotIndex()`, `queryMaskedUniverse(queryNode, basisMask, topK, vebKeyRadius, wSym)`

### `engine/dna/LaplaceShard.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `extractLaplaceShard` | `(barAudio, sampleRate, barNotes, cqtCfg, precomputedCqt, recMap, ...)` -> `LaplaceComplexShard` | 8 | Extract a phase-invariant 3D Laplace s-plane acoustic shard across K=8 harmonic bands |
| `complexShardDistance` | `(a, b)` -> `float` | 2 | Normalized phase-invariant distance in complex Laplace pole space C^8 + onset sharpness, |

### `engine/dna/Schema.py`
#### Classes & Data Contracts

- **`Basis1MelodicVector(CamelModel)`**: Basis 1 (20D): Melodic contour, rhythmic complexity, voice-leading, and harmonic tension
  - Fields: `noteDensity`, `pitchCenterNorm`, `pitchSpanNorm`, `contourUpRatio`, `contourDownRatio`, `contourRepeatRatio`, `stepwiseRatio`, `leapRatio`, `chromaticRatio`, `harmonicTension`, `syncopationRatio`, `tripletRatio`, `polyphonyRatio`, `pitchClassEntropy`, `intervalHist6`
  - Methods: `toArray()`
- **`Basis2OrnamentVector(CamelModel)`**: Basis 2 (12D): Ornamentation, articulation FSM profile, dynamics/hairpins, tempo curve,
  - Fields: `dynamicLevelNorm`, `dynamicVariance`, `hasCrescendo`, `hasDiminuendo`, `staccatoRatio`, `legatoRatio`, `tenutoRatio`, `accentRatio`, `appoggiaturaRatio`, `tempoCurveNorm`, `mixerGainNorm`, `durationDutyCycle`
  - Methods: `toArray()`
- **`Basis3SoundVector(CamelModel)`**: Basis 3 (16D): Core internal instrument handling, orchestral family domain, register,
  - Fields: `familyOnehot5`, `registerNorm`, `spectralCentroidLogNorm`, `tailDecayNorm`, `harmonicProfile8`
  - Methods: `toArray()`
- **`LaplaceComplexShard(CamelModel)`**: Phase-invariant 3D Laplace s-plane acoustic shard (s = sigma + j*d_omega) across K=8
  - Fields: `magnitudes`, `dampingSigmas`, `freqModDomega`, `onsetSharpness`, `meanDampingSigma`, `meanVibratoCents`
  - Methods: `toComplexArray()`
- **`BarFootprintNode(CamelModel)`**: Packed 3-basis planar bar-instrument footprint node paired with its Laplace complex
  - Fields: `pieceId`, `styleLabel`, `measureNumber`, `instrumentId`, `startSec`, `endSec`, `noteCount`, `basis1`, `basis2`, `basis3`, `laplaceShard`, `bitstringU64`, `mortonU24`
  - Methods: `planarVector48()`

---**Navigation:** [Wiki Home](Home.md) | Prev: [44. Sparse vEB Tree & Morton Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) | Next: [46. Song DNA Solver & DNA Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md)
