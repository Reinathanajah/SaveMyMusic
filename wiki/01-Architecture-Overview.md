# 01. Architecture Overview

> Layered local CPU-only design connecting signal physics, neural frontends, closed-loop MuseScore 4 verification, and concert engraving.

## Design Philosophy

SaveMyMusic is engineered as a **closed-loop physical and symbolic score recovery engine** that runs entirely on a local CPU workstation without daemon servers, cloud GPUs, or C++ compilation toolchains. Rather than trusting a single one-way neural transcriber, every layer produces typed, auditable intermediate representations (`CamelModel` Pydantic schemas) verified against the actual acoustic rendering engine (**MuseScore 4 CLI** with **MuseSounds Core**).

### Core Architectural Invariants

1. **Physical Grounding via Local Oracle**: Every instrument timbre in an instrumentation preset (`solo_piano`, `chamber_strings`, `full_orchestra`) is calibrated directly through headless `MuseScore4.exe -j batch.json` probes and cached in SQLite (`DeTailStore`).
2. **Pure Stateless Determinism**: `runRecoveryStage2(..., stateless=True)` isolates each invocation from external scratch caches so repeated runs on identical audio yield reproducible symbolic MusicXML output.
3. **Hard Modularity & Complexity Discipline**: Every module under `engine/` obeys `LOC <= 550`, `McCabe CC <= 15`, Transkun-style `PascalCase`/`camelCase` naming, and zero circular imports.
4. **Zero-Audio-Egress BYOK Boundary**: When optional Stage 3C LLM refinement is enabled, `assertZeroAudioEgress` strictly forbids raw PCM, spectrograms, or binary blobs from ever leaving the local host.

## Package Topology

```mermaid
flowchart TD
  Root["engine/ (CLI, Config, Schema, Pipeline*)"] --> Ing["ingress/ (FFmpeg, HallReverb, CodecProfile)"]
  Root --> Cal["calibration/ (MuseScoreOracle, DeTailStore, VoiceAllocator)"]
  Root --> Str["structure/ (BeatTracker, TempogramViterbi, KeyDetector, FormAnalyzer)"]
  Root --> Spc["spectral/ (CQTNMF, NeuralPiano, NeuralOrchestra, EigenNewton)"]
  Root --> Cnd["conductor/ (GlobalController, RTree2D, RhythmQuantizer, BeamingRules)"]
  Root --> Syn["synthesis/ (ArticulationFSM, DynamicMixerSolver, SphereManifold, DualClockBus)"]
  Root --> Rop["ropetree/ (RopeTree, RopeCoordinator, OrchestrationPrior, HybridRefiner)"]
  Root --> DNA["dna/ (VEBTree, VEBUniverse, DNASolver, DNABridge, LaplaceShard)"]
  Root --> Ref["refiner/ (Prompts, LLMClient, PatchApplier)"]
  Root --> Exp["export/ (MusicXMLWriter, DurationDecomposer, ResidualHeatmap, AcousticLayer)"]
```

## Subpackage Metrics

| Subpackage | Files | Total LOC | Max File LOC | Max Function CC | Primary Responsibility |
|---|---:|---:|---:|---:|---|
| `engine/` (root) | 8 | 2,643 | 468 | 13 | CLI, Config, Schema IR, Pipeline orchestration |
| `engine/ingress/` | 4 | 998 | 404 | 12 | FFmpeg PCM decode, Hall RT60 acoustics, social codec weights |
| `engine/calibration/` | 5 | 1,382 | 532 | 15 | Batched MS4 oracle rendering, SQLite DeTailStore, voice splitting |
| `engine/structure/` | 10 | 2,566 | 395 | 15 | Silence split, DP beat/tempo tracking, 24-state key HMM, form |
| `engine/spectral/` | 11 | 3,386 | 515 | 15 | CQT-NMF, Transkun V2, YourMT3+, HotSpectralDB, Gauss-Newton |
| `engine/conductor/` | 14 | 4,280 | 424 | 15 | 2D R-Tree, GlobalController routing, DP quantizer, beaming, RMS F25 |
| `engine/synthesis/` | 15 | 4,103 | 498 | 15 | Articulation FSM, LSQ mixer, Sphere manifold, Dual-Clock Bus |
| `engine/ropetree/` | 6 | 1,736 | 495 | 15 | O(log N) RopeTree slices, Bayesian prior, hybrid refinement loop |
| `engine/dna/` | 14 | 4,810 | 549 | 15 | Sparse vEB tree, Morton/SimHash, Laplace shards, Song DNA solver |
| `engine/refiner/` | 4 | 1,286 | 543 | 10 | Zero-audio-egress BYOK client, symbolic patch applier & guards |
| `engine/export/` | 9 | 2,588 | 499 | 15 | MusicXML 4.0 writer, `.mscz` export, heatmap HTML, acoustic layer |

## Mathematical Formulations & System Invariants

SaveMyMusic formulates **closed-loop score recovery** as minimizing the **multi-resolution perceptual spectrogram discrepancy** between observed concert audio `yObs` and the **MuseScore 4 oracle rendering** `S(G)` of candidate symbolic score `G`, subject to **symbolic playability** and **harmonic prior constraints**:

$$
G^* = \arg\min_{G \in \mathcal{G}_{\text{playable}}} \Big\{ \mathcal{L}_{\text{CQT}}\big(V(y_{\text{obs}}),\, \mathcal{H}_{\text{hall}}(V(S(G)))\big) + \lambda_{\text{prior}} \mathcal{R}_{\text{prior}}(G) + \lambda_{\text{DNA}} \mathcal{R}_{\text{DNA}}(G) \Big\}
$$

- **Observable Input Tensor**: `V(yObs)` is the **phase-invariant Constant-Q magnitude spectrogram** with `nBins = 252` (`binsPerOctave = 36`, 7 octaves from `C1` to `C8`).
- **Causal Acoustic Operator**: `H_hall` models **concert-hall reverberation** (`rt60Sec`, `wetDryRatio`) and **social lossy codec attenuation** (`wEmp`).
- **Structural Complexity Bound**: Every module `m` across all `100` files in `engine/` satisfies **strict McCabe and size invariants**:

$$
\forall m \in \text{engine/}, \quad \text{LOC}(m) \le 550 \quad \land \quad \max_{f \in m} \text{CC}(f) \le 15
$$

## Graphify Tree Observability

- **Architectural Layer**: **Core & Contracts**
- **Owned Tree Nodes**: `1` module(s) (`__init__.py`)
- **Graphify Community Membership**: `Community 71`
- **Live AST Footprint**: `1` Graphify symbol nodes, `1` incident edges, **`0` circular imports**

### Upstream Callers & Importers (`engine/`)

- **Root entrypoint or top-level facade**: no upstream `engine/` callers outside this page.

### Downstream Dependencies & Callees (`engine/`)

- **Leaf foundation module**: depends only on Python stdlib / scientific libraries (`numpy`, `scipy`, `librosa`, `pydantic`).

### Verifying Test Suites (`tests/`)

- **Indirectly verified**: exercised via end-to-end pipeline suites (`test_export_roundtrip.py`, `test_stage3b_heatmap_and_ensemble.py`, `test_wp1_stateless_dual_sphere.py`).

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/__init__.py` | `engine` | `3` | `0` | `C71` | `1` | `0` | `0` | `0` / `0` |

### `engine/__init__.py`

> SaveMyMusic CPU-only orchestral audio-to-MuseScore 4 recovery engine.

**Package Initializer**: Marks `engine` as a clean Python subpackage with `0` side-effect imports.

---

**Navigation:** [Wiki Home](Home.md) | Next: [02. Pipeline Orchestration](02-Pipeline-Orchestration.md)
