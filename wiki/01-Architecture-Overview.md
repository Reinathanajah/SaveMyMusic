# 01. Architecture Overview

> Layered local CPU-first score recovery architecture connecting 264-bin signal physics, vendored Transkun V2 & YourMT3+ neural frontends, `$0` CPU dilated-TCN edge heads, a 12-Wave SSA Coupled DAG, Dual-Clock Bus + 4-Gate ROB, Stage 3++ CSR-IVF DNA, concert MusicXML/MSCX engraving, and anti-Goodhart visual/audio-flow evaluation.

## Design Philosophy

SaveMyMusic is engineered as a **closed-loop physical, neural, and symbolic score recovery engine** that runs end-to-end on a local CPU workstation (`Python 3.11+`, zero C++ build toolchain, zero daemon servers), verified against **MuseScore 4 CLI** (`MuseScore4.exe -j` with **MuseSounds Core**), visual PNG inspection, and applause-robust WAV-to-MP4 acoustic flow parity.

### Core Architectural Invariants

1. **Physical Grounding via Local Oracle**: Every instrument timbre in an instrumentation preset (`solo_piano`, `chamber_strings`, `full_orchestra`) is calibrated directly through headless `MuseScore4.exe -j batch.json` probes (`264` CQT bins, `A0..C8`) and cached in SQLite (`DeTailStore.py` + `DeTailBasis.py`).
2. **12-Wave Zero-Hazard SSA DAG (`StateTensor Z`)**: `CoupledGraphRunner.py` partitions all `32` musical features (`A1..A32`) into `15` Global / `9` Per-Line / `8` Hybrid features across `12` waves with single-writer SSA slots (`0` RAW/WAR/WAW hazards).
3. **Hard Modularity & Complexity Discipline**: Every SaveMyMusic-authored core module (`159` core files under `engine/`) obeys `LOC <= 550`, standard `McCabe CC <= 15` (including comprehension `if`s), Transkun-aligned `PascalCase`/`camelCase` naming, `0` silent `except`, and `0` runtime circular imports. Vendored `engine/neural/{transkun,yourmt3}/` (`50` files) preserve verbatim `nn.Module` attributes for 100% weight parity.
4. **Anti-Goodhart Two-Tier Evaluation**: Priority #1A is **Visual PNG + `E0..E8` Forensic Gate** (`EngravingForensicGate.py`, `ForensicVisualCropper.py`), Priority #1B is **Applause-Robust 4-Axis WAV-to-MP4 Flow** (`AudioFlowPolarEvaluator.py`), and Priority #2 is regime-stratified symbolic metrics (`PolarEvaluator.py`).

## Package Topology

```mermaid
flowchart TD
  Root["engine/ (CLI, Config, Schema, SchemaBase, SymbolicCatalog, Pipeline*)"] --> Ing["ingress/ (FFmpegLoader, HallReverb, CodecProfile)"]
  Root --> Cal["calibration/ (MuseScoreOracle, OracleProbeXml, OracleTemplates, DeTailStore, DeTailBasis, VoiceAllocator)"]
  Root --> Str["structure/ (BeatTracker, BeatDPTracker, TempogramViterbi, MotorTempoClock, MeterTempoMap, BarGridSSOT, KeyDetector, NeuralKeyPrior, FormAnalyzer)"]
  Root --> Spc["spectral/ (CQTNMF, NeuralPiano, TranskunAdapter, PianoHandSplitter, NeuralHandPrior, NeuralOrchestra, HotSpectralDB, EigenNewton, DamperOffsetRefiner)"]
  Root --> Cpl["coupled/ (CoupledGraphRunner, StateTensor, TranskunCacheBridge, YourMT3CacheBridge, YourMT3LogitController, PosteriorAttributeFuser, ScoreMotifGraph, DampedBeliefReinforcement)"]
  Root --> Syn["synthesis/ (ArticulationFSM, DynamicMixerSolver, SphereManifold, DualClockBus, BusPhysics, BusRobGate, BusInnerSolver, BusGramSolver, BusOuterLoop)"]
  Root --> Cnd["conductor/ (GlobalController, ExcitationCurve, HairpinPlaSolver, SphereHairpinBuilder, SymbolicLexicon, GridViterbiDP, NeuralGridPrior, RhythmQuantizer, VoiceSlotCleaner, BeamingRules)"]
  Root --> Rop["ropetree/ (RopeTree, RopeCoordinator, OrchestrationPrior, HybridRefiner)"]
  Root --> DNA["dna/ (VEBUniverse, CSRIndex, InstrumentTaxonomy, BarPacker, LaplaceShard, DNASolver, DNABridge, CorpusBuilder)"]
  Root --> Exp["export/ (MusicXMLWriter, ScoreXMLAssembler, MeasureXMLEmitter, NoteXMLBuilder, HarmonicPitchSpeller, OrnamentXMLBuilder, WedgeDirectionPlanner, MscxLayoutPatcher, ResidualHeatmap)"]
  Root --> Evl["evaluation/ (AudioFlowPolarEvaluator, EngravingForensicGate, ForensicPostAudit, ForensicVisualCropper, PolarEvaluator)"]
```

## Subpackage Metrics (`HEAD 7134099` — `209` `engine/` Modules + `4` Trainers = `213` Audited Files)

| Subpackage | Files | Total LOC | Max File LOC | Max Std CC | Primary Responsibility |
|---|---:|---:|---:|---:|---|
| `engine/` (root) | 10 | 3,585 | 525 | 14 | CLI, Config, Schema/SchemaBase IR, SymbolicCatalog, Pipeline facades |
| `engine/ingress/` | 4 | 1,601 | 540 | 13 | FFmpeg PCM decode, 4-band Hall RT60 & DRR acoustics, social codec weights |
| `engine/calibration/` | 7 | 2,233 | 544 | 15 | Batched MS4 oracle & probe XML, 264-bin DeTailStore/Basis, VoiceAllocator |
| `engine/structure/` | 14 | 5,304 | 545 | 15 | Silence split, DP beat/tempo/motor clock, 6-meter BIC, BarGridSSOT, Key HMM + `NeuralKeyPrior`, form |
| `engine/spectral/` | 19 | 6,980 | 549 | 15 | CQT-NMF, Transkun V2 + `TranskunAdapter`, Hand DP + `NeuralHandPrior`, YourMT3+, 3-band `HotSpectralDB`, `DamperOffsetRefiner` |
| `engine/synthesis/` | 16 | 6,468 | 549 | 15 | Articulation FSM, LSQ mixer, Sphere manifold, Dual-Clock Bus + 4-Gate ROB |
| `engine/conductor/` | 24 | 9,568 | 550 | 15 | GlobalController, `ExcitationCurve`, 3-Law PAVA hairpins, `SymbolicLexicon`, Grid DP + `NeuralGridPrior`, Ornaments, Gould slots, Beaming |
| `engine/coupled/` | 16 | 6,848 | 549 | 15 | 12-Wave SSA DAG, `StateTensor`, Transkun/YourMT3 cache bridges, `ScoreMotifGraph`, KM-damped BP, optional Urtext track |
| `engine/dna/` | 19 | 7,969 | 549 | 15 | `CSRIndex` `fp16` IVF, `InstrumentTaxonomy` (`18` instruments), `BarPacker`, `LaplaceShard`, `DNASolver`, `DNABridge` Governor 1R |
| `engine/ropetree/` | 6 | 2,323 | 539 | 15 | `O(log N)` RopeTree slices, Bayesian prior, hybrid refinement loop |
| `engine/export/` | 18 | 6,677 | 550 | 15 | `HarmonicPitchSpeller`, `EngravingLayoutPass`, `WedgeDirectionPlanner`, `MscxLayoutPatcher`, MusicXML 4.0 -> `.mscz`, heatmap |
| `engine/evaluation/` | 6 | 1,936 | 486 | 15 | Applause-robust 4-axis `AudioFlowPolarEvaluator`, `E0..E8` `EngravingForensicGate`, `ForensicVisualCropper`, `PolarEvaluator` |
| `engine/neural/` (vendored) | 50 | 14,832 | 874 | 45 | In-repo `Transkun V2` (`12` files) + `YourMT3+` (`37` files) + root init (`1` file), exempt from core LOC/CC gate for weight parity |

## Mathematical Formulations & System Invariants

SaveMyMusic formulates **closed-loop score recovery** as minimizing the **multi-resolution perceptual spectrogram discrepancy** between observed concert audio `yObs` and the **MuseScore 4 oracle rendering** `S(G)` of candidate symbolic score `G`, subject to **symbolic playability**, **DNA structural coherence**, and **anti-Goodhart engraving truth**:

$$
G^* = \arg\min_{G \in \mathcal{G}_{\text{playable}}} \Big\{ \mathcal{L}_{\text{CQT}}\big(V(y_{\text{obs}}),\, \mathcal{H}_{\text{hall}}(V(S(G)))\big) + \lambda_{\text{prior}} \mathcal{R}_{\text{prior}}(G) + \lambda_{\text{DNA}} \mathcal{R}_{\text{DNA}}(G) \Big\}
$$

- **Observable Input Tensor (`A0..C8` Full 88-Key Lattice)**: `V(yObs)` is the **phase-invariant Constant-Q magnitude spectrogram** with `nBins = 264` (`binsPerOctave = 36`, `fminMidi = 21` = `A0 = 27.500 Hz` through `C8`, purged legacy `252`-bin lattice in `S01 / B6`).
- **Causal Acoustic Operator**: `H_hall` models **4-band concert-hall reverberation** (`rt60Sec`, `rt60BandsSec`, `drrDb`, `wetDryRatio`) and **social lossy codec empirical bin weights** (`wEmp`).
- **Structural Complexity Bound (Core SaveMyMusic Gate)**: Every SaveMyMusic-authored core module `m` across all `159` core files under `engine/` (excluding vendored `engine/neural/transkun/` & `engine/neural/yourmt3/` weight-parity modules) satisfies **strict McCabe and size invariants**:

$$
\forall m \in \mathcal{M}_{\text{core}}, \quad \text{LOC}(m) \le 550 \quad \land \quad \max_{f \in m} \text{CC}(f) \le 15 \quad \land \quad |\text{cycles}(G_{\text{imp}})| = 0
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
