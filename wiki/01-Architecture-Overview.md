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

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/__init__.py` | `engine` | 3 | 0 | 0 | 0 |

### `engine/__init__.py`

SaveMyMusic CPU-only orchestral audio-to-MuseScore 4 recovery engine.

---**Navigation:** [Wiki Home](Home.md) | Next: [02. Pipeline Orchestration](02-Pipeline-Orchestration.md)
