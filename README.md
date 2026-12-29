<div align="center">
  <img src="assets/savemymusic_banner.png" width="840" alt="SaveMyMusic Logo and Stack" />

  # SaveMyMusic

  CPU-only local pipeline to recover lost MuseScore 4 orchestral and virtuoso solo piano `.mscz` scores from YouTube `.mp4` / `.m4a` / `.wav` audio renders.
</div>

SaveMyMusic uses **MuseScore 4 CLI** (`-j` batch rendering and native MusicXML 4.0 import) as a closed-loop audio oracle, paired with **Transkun V2 / YourMT3+ neural frontends**, `$0` CPU **Dilated-TCN Edge Neural Heads** (`PianoHandPrior v2.1`, `KeyModPrior v2`, `GridSubdivPrior v2`), **NumPy / SciPy / librosa** `264`-bin (`A0..C8`) phase-invariant CQT & Supervised NMF, a **12-Wave Zero-Hazard Coupled DAG (`StateTensor Z`)**, a **Dual-Clock Von Neumann Single-Bus + 4-Gate Frozen-Nuisance ROB**, an **Adaptive Rope-Tree**, a **Stage 3++ CSR-IVF DNA Universe + Soft Governor 1R**, **Unified Plane-1 Excitation & 3-Law PAVA Gradual Hairpins**, a deterministic **Viterbi DP rhythmic engraving quantizer + `HarmonicPitchSpeller` + `MscxLayoutPatcher`**, and an **Anti-Goodhart Visual (`E0..E8`) & Applause-Robust 4-Axis WAV-to-MP4 Polar Evaluator**.

---

## Technical Wiki (58 Deep-Dive Pages)

Complete architectural documentation, mathematical derivations, module API references, data schemas, testing protocols, vendored neural architectures, and next-phase roadmap are maintained in the **[SaveMyMusic Technical Wiki](wiki/Home.md)** (61 files: `Home`, `_Sidebar`, `_Footer`, and 58 focused pages):

| Section | Wiki Entry Points |
|---|---|
| **Core & Contracts** | [01. Architecture Overview](wiki/01-Architecture-Overview.md) · [02. Pipeline Orchestration](wiki/02-Pipeline-Orchestration.md) · [03. CLI Reference](wiki/03-CLI-Reference.md) · [04. Configuration & Presets](wiki/04-Configuration-And-Presets.md) · [05. Schema & CamelModel IR](wiki/05-Schema-And-CamelModel-IR.md) |
| **Layer 0: Ingress & Acoustics** | [06. FFmpeg Audio Ingress & Lead-In](wiki/06-FFmpeg-Audio-Ingress-And-Lead-In.md) · [07. Hall Reverb & Concert Tuning](wiki/07-Hall-Reverb-And-Concert-Tuning.md) · [08. Social Lossy Codec Profiles](wiki/08-Social-Lossy-Codec-Profiles.md) |
| **Layer 1: Calibration & Oracle** | [09. MuseScore 4 Batch Oracle](wiki/09-MuseScore4-Batch-Oracle.md) · [10. Oracle Templates & Shifted CQT](wiki/10-Oracle-Templates-And-Shifted-CQT.md) · [11. DeTailStore & Multi-Dynamic Basis](wiki/11-DeTailStore-And-Multi-Dynamic-Basis.md) · [12. Voice Allocator & Counterpoint](wiki/12-Voice-Allocator-And-Counterpoint-Splitting.md) |
| **Layer 1.5: Structure & Meter** | [13. Silence & Meter Tempo](wiki/13-Silence-Segmentation-And-Meter-Tempo.md) · [14. Hybrid Onsets & Regimes](wiki/14-Hybrid-Onset-Envelopes-And-Macro-Regimes.md) · [15. Unbiased Tempogram](wiki/15-Unbiased-Tempogram-And-Subdivision-Clock.md) · [16. Bar-Phase DP Beat Tracker](wiki/16-Bar-Phase-DP-Beat-Tracker.md) · [17. Meter & Cadence Allargando](wiki/17-Meter-Downbeat-And-Cadence-Allargando.md) · [18. Key Viterbi HMM & Form](wiki/18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| **Layer 2: Spectral & Neural** | [19. CQT & Supervised NMF](wiki/19-Phase-Invariant-CQT-And-Supervised-NMF.md) · [20. Neural Piano (Transkun V2)](wiki/20-Neural-Piano-Transkun-Frontend.md) · [21. Piano Hand Splitter (Viterbi DP)](wiki/21-Piano-Hand-Splitter-Viterbi-DP.md) · [22. Neural Orchestra (YourMT3+)](wiki/22-Neural-Orchestra-YourMT3-Frontend.md) · [23. MIDI Seed Fusion](wiki/23-MIDI-Seed-Fusion.md) · [24. Hot Float32 Multi-Band Spectral DB](wiki/24-Hot-Float64-Spectral-DB.md) · [25. Continuous Gauss-Newton](wiki/25-Continuous-Gauss-Newton-Optimizer.md) · [26. Eigen Anomalies & Dual-Band](wiki/26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| **Layer 3: Conductor & Engraving** | [27. Grid Viterbi DP Quantizer](wiki/27-Grid-Viterbi-DP-Quantizer.md) · [28. Rhythm Quantizer & Ties](wiki/28-Rhythm-Quantizer-And-Tie-Splitting.md) · [29. Voice Slot Cleaner](wiki/29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) · [30. Standard Meter Beaming](wiki/30-Standard-Meter-Beaming-Rules.md) · [31. 2D R-Tree Conductor](wiki/31-Conductor-2D-RTree-And-Circle2-Promotion.md) · [32. GlobalController Routing](wiki/32-GlobalController-Routing-Policy.md) · [33. Tempo Wave & Sphere Hairpins](wiki/33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) · [34. Populis Consensus & RMS](wiki/34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| **Layer 4: Synthesis & Dual-Clock Bus** | [35. Articulation FSM](wiki/35-Articulation-FSM-Lookahead.md) · [36. Phrase Dynamics & LSQ Mixer](wiki/36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) · [37. Sphere Emotional Manifold](wiki/37-Sphere-Emotional-Manifold.md) · [38. Dual-Clock Bus Physics](wiki/38-Dual-Clock-Bus-Architecture-And-Physics.md) · [39. Inner Krasnoselskii-Mann](wiki/39-Bus-Inner-Krasnoselskii-Mann-Solver.md) · [40. Bus Discrete Refiner](wiki/40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) · [41. Bus Outer MS4 Loop](wiki/41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| **Layer 5: RopeTree & Stage 3++ DNA** | [42. RopeTree & Coordinator](wiki/42-RopeTree-Data-Structure-And-Coordinator.md) · [43. Orchestration Prior](wiki/43-Orchestration-Prior-And-Hybrid-Refiner.md) · [44. Sparse vEB & Morton Codec](wiki/44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) · [45. DNA Universe & Laplace Shards](wiki/45-DNA-Universe-Store-And-Laplace-Shards.md) · [46. Song DNA Solver & Bridge](wiki/46-Song-DNA-Solver-And-DNA-Bridge.md) · [47. External Corpus & Parsers](wiki/47-External-Corpus-Builder-And-Score-Parsers.md) |
| **Layers 6-7: BYOK (Archived), Export & Eval** | [48. BYOK Contract (Archived)](wiki/48-BYOK-Zero-Audio-Egress-Contract.md) · [49. BYOK Guardrails (Archived)](wiki/49-BYOK-Symbolic-Patch-Applier-And-Guardrails.md) · [50. Duration, Speller & Layout](wiki/50-Duration-Decomposer-And-Tuplet-Rules.md) · [51. MusicXML & Wedge Emitters](wiki/51-Note-Measure-And-Score-XML-Emitters.md) · [52. Heatmap, Forensic Gate & Flow](wiki/52-Residual-Heatmap-Diagnostics.md) · [53. Virtual Acoustic Layer](wiki/53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) |
| **Engineering & Roadmap** | [54. Naming & AST Complexity Gate](wiki/54-Codebase-Conventions-And-AST-Complexity-Gate.md) · [55. Testing & Real-Oracle Suites](wiki/55-Testing-Suite-And-Real-Oracle-Verification.md) · [56. Roadmap: 3-Way Transkun Bus](wiki/56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| **Vendored Neural Architectures** | [57. Vendored Transkun V2 & Semi-CRF](wiki/57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) · [58. Vendored YourMT3+ MoE](wiki/58-Vendored-YourMT3-MoE-Architecture.md) |

---

## Stack & Engineering Discipline

- **MuseScore 4 CLI**: headless batch rendering (`MuseScore4.exe -j batch.json`), timbre calibration oracle, and lossless MusicXML 4.0 to `.mscz` conversion.
- **Python 3.11+**: complete local CLI engine (`savemymusic` via `engine.CLI:main`), zero C++ build toolchain, zero daemon servers, zero GPU required.
- **FFmpeg**: `.mp4` / `.m4a` / `.wav` probing, 44.1 kHz PCM decoding, lead-in trimming, and forward lossy codec augmentation (`youtube_opus128`, `tiktok_aac96`, `repost_mp3_128`).
- **NumPy / SciPy / librosa**: BLAS-vectorized Supervised NMF (`V ≈ W H`), multi-resolution phase-invariant CQT, Continuous Gauss-Newton solver, Krasnoselskii-Mann `I/2` Dual-Clock Bus, Viterbi DP beat/key/grid tracking, and regularized least-squares mixer solve.
- **Neural Frontends (CPU-compatible)**: Transkun V2 Semi-CRF piano transcription (`engine/spectral/NeuralPiano.py`) and YourMT3+ MoE multi-instrument orchestral transcription (`engine/spectral/NeuralOrchestra.py`).
- **SQLite + Binary Shards**: local 264-bin timbre "de-tail" spectral templates (`DeTailStore.py`, `DeTailBasis.py`), empirical orchestration priors, single-GEMM fp16 CSR-IVF index (`CSRIndex.py`), deterministic zlib binary node codec (`VEBTree.py`), and SHA-256 tamper-evident `.smmdna` bar DNA universe (`VEBUniverse.py`).
- **Pydantic v2 (`CamelModel`)**: strict typed IR validation with automatic `snake_case` wire serialization for backward-compatible JSON/SQLite contracts (`engine/refiner/` BYOK was archived/purged in Wave 28; zero external API egress).
- **Transkun-Aligned Naming & Complexity Discipline**:
  - **Naming**: `PascalCase` modules & classes, `camelCase` functions, methods, parameters & fields, `UPPER_SNAKE_CASE` constants (aligned with Transkun internals ahead of direct Semi-CRF fusion).
  - **Complexity Gate**: **`159` SaveMyMusic core modules** in `engine/` (`209` total including `50` vendored Transkun V2 & YourMT3+ weight-parity files), every core function strictly `Standard McCabe CC <= 15` (including comprehension `if`s), every core module strictly `LOC <= 550`, **`0` silent `except`**, and **`0` runtime circular imports**.

## Pipeline Overview

![SaveMyMusic end-to-end CPU pipeline schematic](assets/diagrams/fig_pipeline_overview.png)

*End-to-end local CPU architecture: `engine/` runs acoustic ingress & 4-band hall/tuning estimation, 264-bin phase-invariant spectral and neural (`Transkun V2 + Adapter`, `YourMT3+`) transcription, 12-Wave Coupled SSA DAG (`StateTensor Z`, `ScoreMotifGraph`, KM-damped BP), Dual-Clock Von Neumann Bus & Adaptive Rope-Tree refinement, Stage 3++ CSR-IVF DNA + Soft Governor 1R grounding, 2D R-Tree + GlobalController + `ExcitationCurve` + 3-Law PAVA hairpins + `SymbolicLexicon` + `GridSubdivPrior` conducting, native `.mscz` export via `HarmonicPitchSpeller`, `WedgeDirectionPlanner`, and `MscxLayoutPatcher`, plus Priority #1A/1B `EngravingForensicGate` & `AudioFlowPolarEvaluator` verification.*

## Subsystem Architecture

### Ingress, Structure, Tempo, Meter & Key

![Ingress, structure, tempo, meter, and key schematic](assets/diagrams/fig_structure.png)

*`FFmpegLoader.py` decodes `.mp4`/`.m4a`/`.wav` to 44.1 kHz PCM and aligns tonal lead-ins; `HallReverb.py` estimates 4-band concert hall RT60, DRR, causal dereverb, and A4 tuning deviation; `SilenceSegmenter.py` splits movements at pauses `>= 1.5s` and `<= -50 dBFS`; `OnsetEnvelopes.py`, `TempogramViterbi.py`, `MotorTempoClock.py`, `BeatDPTracker.py`, `MeterTempoMap.py` (6-meter BIC `{2/4, 3/4, 4/4, 6/8, 5/4, 7/8}`), `BarGridSSOT.py`, and `ClosingCadenceAligner.py` track expressive rubato beats, downbeats, and cadential allargando; `KeyDetector.py` + `NeuralKeyPrior.py` (`T3`) and `FormAnalyzer.py` estimate key trajectories and formal structure into `StructureMap`.*

### MuseScore 4 Timbre & De-Tail Calibration

![MuseScore 4 timbre and de-tail calibration schematic](assets/diagrams/fig_calibration.png)

*`MuseScoreOracle.py`, `OracleProbeXml.py`, and `OracleTemplates.py` render multi-dynamic calibration scores per instrument through batched single-process `MuseScore4.exe -j batch.json` invocations; `DeTailStore.py` and `DeTailBasis.py` store 264-bin attack transients, harmonic ratios `H1..H10`, release "de-tail" decays, continuous `[1..127]` velocity bases, and empirical codec weights inside `data/calibration.sqlite`; `VoiceAllocator.py` separates simultaneous identical-instrument counterpoint into Voice 1 / Voice 2 with symmetrical moving-upper/restrike vetoes and beat-relative pedal-bass guards.*

### Phase-Invariant Spectral, Neural Frontends & Eigen-Newton

![Phase-invariant spectral proposal schematic](assets/diagrams/fig_spectral.png)

*`CQTNMF.py` and `NMFActivationDecoder.py` compute phase-invariant 264-bin (`A0..C8`) `librosa.cqt` magnitude spectra `V` and solve BLAS-accelerated Supervised NMF (`V ≈ W H`) with coherent global-floor thresholding, overtone peeling, and slow bow-attack backtracking; `NeuralPiano.py` + `TranskunAdapter.py` (`T5a/T5b`) + `PianoHandSplitter.py` + `HandAnatomyCosts.py` + `NeuralHandPrior.py` (`T2`) run 440 Hz `soxr`-calibrated Transkun V2 piano transcription with streaming-parity Viterbi DP RH/LH separation; `NeuralOrchestra.py` + `NeuralOrchestraRouting.py` wrap YourMT3+ MoE (`b80_ps2`); `HotSpectralDB.py` (float32 3-band Gabor + 264-bin CQT + steady-state bass bank), `GaussNewtonSolver.py`, `DualBandInterpolator.py`, `DamperOffsetRefiner.py`, `PedalCleaner.py`, `AcousticBleedAndEchoSanitizer.py`, and `EigenNewton.py` refine continuous note timings, offsets, and amplitudes.*

### 12-Wave Coupled DAG, Adaptive Rope-Tree & Stage 3++ CSR-IVF DNA

![Adaptive Rope-Tree and empirical orchestration prior schematic](assets/diagrams/fig_ropetree.png)

*`CoupledGraphRunner.py`, `StateTensor.py`, `TranskunCacheBridge.py`, `YourMT3CacheBridge.py`, `YourMT3LogitController.py`, `PosteriorAttributeFuser.py`, `ScoreMotifGraph.py`, `AcousticGrayZoneOracle.py`, `GapMotifWitness.py`, and `DampedBeliefReinforcement.py` execute a zero-hazard 12-Wave SSA DAG; `OrchestrationPrior.py`, `RopeCoordinator.py`, `RopeTree.py`, `SliceCandidateProposer.py`, and `HybridRefiner.py` expand/contract `O(log N)` dirty 2-4 bar slices; `engine/dna/` (`BitstringCodec.py`, `CSRIndex.py`, `InstrumentTaxonomy.py`, `VEBUniverse.py`, `LaplaceShard.py`, `BarPacker.py`, `DNASolver.py`, `DNABridge.py`) runs single-GEMM fp16 CSR-IVF retrieval and Soft DNA Governor 1R (`alphaBar < 0.15 -> 0.0` strict OOD neutrality).*

### Closed-Loop Synthesis, Dual-Clock Bus, Dynamics & Articulation

![Closed-loop MuseScore 4 synthesis, dynamics, and articulation schematic](assets/diagrams/fig_synthesis.png)

*`DualClockBus.py`, `BusInnerSolver.py`, `BusGramSolver.py`, `BusRobGate.py`, `BusDiscreteRefiner.py`, `BusMissingNoteRecovery.py`, and `BusOuterLoop.py` implement a stateless Dual-Clock Von Neumann Single-Bus combining sub-50 ms/bar inner Krasnoselskii-Mann `I/2` fixed-point iterations with 4-Gate Frozen-Nuisance ROB verification and outer MuseScore 4 checkpointing; `DynamicMixerSolver.py`, `PhraseDynamics.py`, and `SphereManifold.py` map spectral timbre to phrase dynamics (`ff..pp`) and expressive velocity manifolds; `ArticulationFSM.py` applies local-SPB duty-cycle, local velocity z-score accent, and R8 RT60/CC64 sustain modeling.*

### 2D R-Tree Conductor, GlobalController & Rhythmic Engraving Quantizer

![2D R-Tree conductor and rhythmic engraving quantizer schematic](assets/diagrams/fig_conductor.png)

*`RTree2D.py`, `ConductorPass.py`, `GlobalController.py`, `RoutingPolicy.py`, `ExcitationCurve.py` (pitch-dependent string decay + 7-symbol local-MAD transients), `TempoWaveSmoother.py` (unified Print-Hidden Plane-1 dynamics), `HairpinPlaSolver.py` + `SphereHairpinBuilder.py` (3-Law exact PAVA + persistence + adaptive BIC hairpins, Gould `<= 10`-beat sub-wedges), `SymbolicLexicon.py` (42-entry ABRSM DP + Lagrangian span bisection), `PopulisConsensus.py`, and `RMSGainCalibrator.py` coordinate musical expression; `GridGateRules.py`, `NeuralGridPrior.py` (`T4`), `GridViterbiDP.py` (bilateral cross-hand sync), `OrnamentPromoter.py`, `RhythmQuantizer.py`, `ChordClusterMerger.py`, `VoiceSlotCleaner.py` + `VoiceSlotFillHelpers.py` (Gould staccato conservation), and `BeamingRules.py` run deterministic DP grid quantization and engraving.*

### Direct BYOK Symbolic Musicologist [Archived in Wave 28]

![Direct BYOK symbolic refiner schematic](assets/diagrams/fig_refiner.png)

*Historical architectural specification preserved in Wiki pages `48`–`49`: `engine/refiner/` was purged in Wave 28 (`PreT5bCleanLens`) in favor of deterministic closed-loop acoustic verification (`AcousticGrayZoneOracle`, `EngravingForensicGate`, `AudioFlowPolarEvaluator`) and locally trained neural priors (`T2..T5b`) with zero external API egress.*

### MusicXML 4.0 to MuseScore 4 Export, Layout Patching & Anti-Goodhart Evaluation

![MusicXML 4.0 to MuseScore 4 export and residual heatmap schematic](assets/diagrams/fig_export.png)

*`HarmonicPitchSpeller.py` (90% tonal Viterbi DP + 10% DNA double-accidental prior), `EngravingLayoutPass.py`, `OctaveShiftPlanner.py`, `ScoreMapBuilder.py`, `ExportDirectionMaps.py`, `WedgeDirectionPlanner.py` (ACL hairpin-to-dynamic continuity & barrier non-overlap), `DurationDecomposer.py`, `OrnamentXMLBuilder.py`, `DirectionXMLBuilder.py`, `NoteXMLBuilder.py`, `MeasureXMLEmitter.py`, `ScoreXMLAssembler.py`, `MscxLayoutPatcher.py`, `MusicXMLWriter.py`, `AcousticLayer.py`, and `MuseScoreAdapter.py` emit clean MusicXML 4.0 and patch native `.mscz` files via `1x MuseScore4.exe -j`; `EngravingForensicGate.py` (`E0..E7`), `ForensicPostAudit.py` (`E8`), `AudioFlowPolarEvaluator.py` (Priority #1B applause-robust 4-axis WAV-to-MP4 flow), `PolarEvaluator.py` (Priority #2 symbolic guardrails), and `ResidualHeatmap.py` verify every recovered score.*

> **Accuracy note:** YouTube lossy compression (`~128-160 kbps` Opus/AAC) masks quiet inner voices under `ff` tutti. Automated recovery targets ~85-95% on solo/chamber lines and ~75-85% on dense tutti; `residual_heatmap.html` pinpoints remaining ambiguous bars so the composer completes 100% fidelity in MuseScore 4.

## Quick Start

```powershell
# Verify local MuseScore 4 CLI, FFmpeg, and Python runtime
savemymusic verify

# Calibrate MuseScore 4 timbre & de-tail templates for a preset
savemymusic calibrate --preset solo_piano

# Recover a score from audio (.mp4 / .m4a / .wav) into native MuseScore 4 (.mscz)
savemymusic recover path\to\recording.m4a --preset solo_piano --out out\recovered
```

## Repository Blueprint

```text
SaveMyMusic/
├── README.md
├── REFINING.md                         # Iterative architecture & forensic notes
├── LICENSE
├── .gitignore
├── .env.example                        # Local MuseScore 4 / FFmpeg path overrides
├── pyproject.toml                      # Entrypoint: savemymusic = "engine.CLI:main"
├── assets/
│   ├── logo_savemymusic.png
│   ├── savemymusic_banner.png
│   └── diagrams/                       # 9 architecture schematics (fig_*.png)
├── wiki/                               # 61-file Technical Wiki (Home, _Sidebar, _Footer, 01..58)
│   ├── Home.md
│   ├── _Sidebar.md
│   ├── _Footer.md
│   └── 01-Architecture-Overview.md ... 58-Vendored-YourMT3-MoE-Architecture.md
├── engine/                             # 159 SaveMyMusic core modules (CC <= 15, LOC <= 550) + 50 vendored neural/ = 209 total
│   ├── __init__.py
│   ├── CLI.py                          # CLI entrypoint (verify, calibrate, train-prior, recover, build-dna-universe, analyze-dna)
│   ├── Config.py                       # MuseScore 4 / FFmpeg paths, 264-bin CQTConfig, thresholds & preset loader
│   ├── SchemaBase.py                   # CamelModel / FrozenCamelModel wire-parity base, finite guards & SoftDnaSummary
│   ├── Schema.py                       # Core Pydantic IR contracts (CandidateNoteGraph, NoteEvent, HairpinEvent, ...)
│   ├── SymbolicCatalog.py              # 42-entry ABRSM expressive character & tempo heading catalog
│   ├── Pipeline.py                     # Top-level recovery facade -> 12-Wave Coupled DAG
│   ├── PipelineFrontend.py             # Ingress, structure, beat/key & neural/NMF frontend orchestrator
│   ├── PipelineRefinement.py           # Eigen-Newton & DNA harmonic judge refinement stage
│   ├── PipelineRMSExport.py            # Closed-loop dry-WAV RMS calibration & batched .mscz export
│   ├── ingress/
│   │   ├── FFmpegLoader.py             # MP4/M4A/WAV probe, 44.1 kHz PCM decode & tonal lead-in alignment
│   │   ├── HallReverb.py               # 4-band RT60, DRR, causal dereverb & concert A4 tuning estimator
│   │   └── CodecProfile.py             # Forward social lossy codec simulation & 264-bin empirical weights
│   ├── structure/
│   │   ├── SilenceSegmenter.py         # Long-pause movement/theme segmentation
│   │   ├── MeterTempo.py               # Unbiased autocorrelation & BPM sweet-spot folding
│   │   ├── MeterTempoMap.py            # 6-meter BIC selector ({2/4..7/8}), per-regime downbeats & Bar-1 heading
│   │   ├── BarGridSSOT.py              # Single source of truth for fractional canonical bar windows
│   │   ├── ClosingCadenceAligner.py    # Penultimate bar allargando & closing downbeat rescaling
│   │   ├── OnsetEnvelopes.py           # 264-bin hybrid flux/HFC/note onset envelopes & beat-relative pickups
│   │   ├── TempogramViterbi.py         # Unbiased Fourier tempogram & continuous log-BPM Viterbi DP
│   │   ├── MotorTempoClock.py          # Within-hand IOI motor subdivision clock & 1D bilateral smoother
│   │   ├── BeatDPTracker.py            # 4-state bar-phase motor-lock DP beat tracker
│   │   ├── BeatTracker.py              # Unified beat tracking & relative tail-applause trimmer
│   │   ├── KeyDetector.py              # 24-state Temperley/KS Viterbi HMM key & modulation detector
│   │   ├── NeuralKeyPrior.py           # Pure-NumPy folded-BN Dilated-TCN KeyModPrior v2 (T3, 28.5K params)
│   │   └── FormAnalyzer.py             # 16D chroma/rhythm SSM, relative fermatas & double barlines
│   ├── calibration/
│   │   ├── MuseScoreOracle.py          # Single-process batched MuseScore 4 CLI (-j) probe & slice renderer
│   │   ├── OracleProbeXml.py           # Deterministic probe MusicXML generator & WAV validator
│   │   ├── OracleTemplates.py          # 264-bin shifted-CQT templates & H1..H10 acoustic fingerprinting
│   │   ├── DeTailStore.py              # SQLite native 264-bin de-tail & codec-weight store
│   │   ├── DeTailBasis.py              # Multi-dynamic continuous [1..127] velocity basis & codec fallback
│   │   └── VoiceAllocator.py           # Symmetrical Voice 1/2 counterpoint & beat-relative pedal-bass splitter
│   ├── spectral/
│   │   ├── CQTNMF.py                   # Phase-invariant 264-bin CQT + BLAS Supervised NMF
│   │   ├── NMFActivationDecoder.py     # Overtone peeling (+12/+19/+28), vibrato pruning & bow backtracking
│   │   ├── NeuralPiano.py              # Transkun V2 piano frontend + 440 Hz soxr tuning roundtrip
│   │   ├── TranskunAdapter.py          # Zero-init downConvSkip (9,5) + encoder[4..5] LoRA adapter (T5a/T5b)
│   │   ├── PianoHandSplitter.py        # Beam-Viterbi DP RH/LH hand separation with sustained neural LH waiver
│   │   ├── HandAnatomyCosts.py         # Ergonomic span, leap & two-hand streaming parity costs
│   │   ├── NeuralHandPrior.py          # Pure-NumPy folded-BN Dilated-TCN PianoHandPrior v2.1 (T2, 34.5K params)
│   │   ├── NeuralOrchestra.py          # YourMT3+ MoE (b80_ps2) multi-instrument orchestral frontend
│   │   ├── NeuralOrchestraRouting.py   # Strict GM-to-preset family & twin-instrument routing
│   │   ├── MIDISeed.py                 # Optional external AMT MIDI (--seed-midi) soft NMF prior
│   │   ├── HotSpectralDB.py            # Pitch-compressed float32 3-band Gabor (5.8ms) + 264-bin CQT + bass steady bank
│   │   ├── EigenModels.py              # Eigen-Newton diagnostic & Gauss-Newton solution dataclasses
│   │   ├── GaussNewtonSolver.py        # Levenberg-Marquardt acoustic mix / EQ / RT60 optimizer
│   │   ├── DualBandInterpolator.py     # Dual-band attack/sustain interpolation & R8 RT60 pedal demudder
│   │   ├── PedalCleaner.py             # Harmonic bass pedal cuts & tiny sustain fragment merger
│   │   ├── DamperOffsetRefiner.py      # Collision-guarded multi-partial damper-kink offset refiner
│   │   ├── AcousticBleedAndEchoSanitizer.py # Beat-relative disjoint-partial bleed & echo sanitizer
│   │   └── EigenNewton.py              # Residual eigenmode missing/spurious/swap anomaly auditor
│   ├── coupled/
│   │   ├── CoupledGraphRunner.py       # 12-Wave Zero-Hazard SSA DAG scheduler (15 Global / 9 Per-Line / 8 Hybrid)
│   │   ├── StateTensor.py              # Memmap-backed run-local single-writer SSA ledger
│   │   ├── TranskunCacheBridge.py      # First-End-Read hPreUp cache, calibrated P_onset(+-1) & Pass-2 score hook
│   │   ├── YourMT3CacheBridge.py       # Pre-decoder fp16 enc_raw cache, 50% solo stride & MoE entropy hook
│   │   ├── YourMT3LogitController.py   # Per-(b, c) Token Grammar FSM + acousticBias hook
│   │   ├── PosteriorAttributeFuser.py  # Entropy-gated T5 velocity, sub-frame onset & dual offset fusion
│   │   ├── ScoreMotifGraph.py          # O(1) SoA lattice, bijective Q4/Q5 motif hashes, CSR hubs & Factor Oracle
│   │   ├── AcousticGrayZoneOracle.py   # Calibrated Transkun s0 + steady-state bass comb verifier
│   │   ├── GapMotifWitness.py          # Cross-bar motif slot gap proposer
│   │   ├── DampedBeliefReinforcement.py # KM-damped Banach-contractive CSR SpMM BP (BETA_SUM=0.80 < 1)
│   │   └── Urtext*.py / RedNoteSlotOverlay.py # Optional Track-B editorial Urtext fork (inactive on Track A)
│   ├── ropetree/
│   │   ├── RopeTree.py                 # O(log N) breadth (2-4 bar slices) x depth (family tree)
│   │   ├── OrchestrationPrior.py       # Empirical Bayesian co-occurrence & voice-leading prior
│   │   ├── RopeCoordinator.py          # Density-driven expand/contract & dirty-slice scheduler
│   │   ├── SliceCandidateProposer.py   # Per-slice hand-resplit & local candidate proposer
│   │   └── HybridRefiner.py            # RopeTree + lag-aligned Hall CQT hybrid refinement pass
│   ├── synthesis/
│   │   ├── ArticulationFSM.py          # Local-SPB duty-cycle, local z-score accent & R8 RT60/CC64 FSM
│   │   ├── DynamicMixerSolver.py       # Centroid timbre dynamics & regularized SciPy LSQ mixer
│   │   ├── PhraseDynamics.py           # Phrase-level dynamic trajectory mapper
│   │   ├── SphereManifold.py           # Continuous S^2 x R_+ manifold & virtual acoustic mix target
│   │   ├── ResidualEvaluator.py        # Gain-invariant 264-bin weighted CQT residual evaluator
│   │   ├── BusModels.py                # Dual-Clock Bus & ROB config/verdict models
│   │   ├── BusPhysics.py               # Causal concert-hall transfer operator & frozen-nuisance residual
│   │   ├── BusRobGate.py               # 4-Gate Frozen-Nuisance ROB & cycle-safe hash rollback guard
│   │   ├── BusGramSolver.py            # Gram-block Krasnoselskii-Mann I/2 fixed-point step
│   │   ├── BusInnerSolver.py           # Fast inner bus (< 50 ms/bar) & Pass-1 nuisance snapshot
│   │   ├── BusDiscreteRefiner.py       # Discrete ghost pruning & pitch-swap verification
│   │   ├── BusMissingNoteRecovery.py   # Targeted missing-note proposer on high-residual bars
│   │   ├── BusOuterLoop.py             # Slow outer MuseScore 4 (-j) checkpoint & rollback loop
│   │   ├── BusFeatureExtract.py        # Per-note physical bus features & self-supervised targets
│   │   └── DualClockBus.py             # Unified Dual-Clock Von Neumann Single-Bus facade
│   ├── conductor/
│   │   ├── RTree2D.py                  # STR-packed 2D (time, instrument) spatial R-Tree
│   │   ├── ConductorPass.py            # Circle-2 same-family dynamic promotion
│   │   ├── GlobalController.py         # Global phrase/tempo/sphere/Populis orchestrator
│   │   ├── RoutingPolicy.py            # Archetype & ensemble-tier feature routing policy
│   │   ├── SymbolicLexicon.py          # Wave-10a 42-entry ABRSM character DP + Lagrangian span bisection
│   │   ├── VoicingVelocityShaper.py    # Top-voice melody projection & mixer-coupled velocities
│   │   ├── ExcitationCurve.py          # Pitch-dependent string-decay Plane-1 excitation & 7-symbol transients
│   │   ├── TempoWaveSmoother.py        # Connected tempo waves & unified Print-Hidden Plane-1 dynamics
│   │   ├── HairpinPlaSolver.py         # 3-Law Gradual Hairpin Solver (exact PAVA + persistence + adaptive BIC)
│   │   ├── SphereHairpinBuilder.py     # Gould <= 10-beat sub-wedges, hidden/visible ACL hairpins & Baroque DNA weight
│   │   ├── PopulisConsensus.py         # O(1) ScoreMotifGraph thematic consensus voting
│   │   ├── RMSGainCalibrator.py        # Closed-loop dry-WAV beat dynamic calibration
│   │   ├── RmsEnvelopeMetrics.py       # 20 ms & bar-level dry-WAV vs live RMS telemetry
│   │   ├── GridGateRules.py            # Shift-invariant triplet, neighbor-binary guard & density gates
│   │   ├── NeuralGridPrior.py          # Pure-NumPy folded-BN Dilated-TCN GridSubdivPrior v2 (T4, 15.2K params)
│   │   ├── GridViterbiDP.py            # 4-state beat-subdivision Viterbi DP + bilateral cross-hand sync
│   │   ├── OrnamentPromoter.py         # Leading grace, wide-roll arpeggiate & free cadenza promoter
│   │   ├── RhythmQuantizer.py          # Zero-loss beat-relative quantization & barline tie splitting
│   │   ├── ChordClusterMerger.py       # Rolled-chord merger & fast-run un-chording
│   │   ├── ChordSlotHelpers.py         # Chord slot grouping & barline spillover guards
│   │   ├── VoiceSlotCleaner.py         # Monotonic voice cleaner & Baroque pedal-fill suppression
│   │   ├── VoiceSlotFillHelpers.py     # Gould beat-unit staccato conservation & pedaled metric fill
│   │   └── BeamingRules.py             # Standard simple, compound & asymmetric meter beaming
│   ├── dna/
│   │   ├── Schema.py                   # 48D 3-Basis bar footprint & Laplace shard contracts
│   │   ├── BitstringCodec.py           # 64-bit partitioned SimHash, 24-bit Morton & 8x saliency norm
│   │   ├── VEBTree.py                  # Deterministic zlib binary node blob codec
│   │   ├── VEBUniverse.py              # SHA-256 tamper-evident `.smmdna` SQLite universe store
│   │   ├── CSRIndex.py / CSRIndexIO.py # Single-GEMM fp16 CSR-IVF index & macro-shelf selector
│   │   ├── InstrumentTaxonomy.py       # 18-instrument branched taxonomy, Tier-A PD & CompiledUniverseV2
│   │   ├── LaplaceShard.py             # Complex partial damping/vibrato shard extractor
│   │   ├── BarPacker.py / BarPackerFeatures.py # Audio-free 48D bar footprint feature extractors
│   │   ├── DNASolver.py                # Vectorized Viterbi Song DNA solver & SoftDnaSummary
│   │   ├── DNABridge.py                # Soft DNA Governor 1R (OOD alphaBar < 0.15 -> 0.0) & anomaly judge
│   │   ├── ScorePartRouting.py         # MusicXML part-name & GM program canonical router
│   │   ├── ScoreParsers.py             # Concert-pitch MusicXML / MXL / MIDI corpus parser
│   │   ├── CorpusCatalog.py            # Canonical accent-folded holdout firewall & SHA-256 catalog
│   │   ├── ExternalFetcher.py          # Holdout-guarded OpenScore / Wikimedia fetcher
│   │   ├── CorpusBuilder.py            # Offline batched `.smmdna` corpus builder
│   │   └── Benchmark.py                # Stage 3++ DNA retrieval benchmark
│   ├── export/
│   │   ├── HarmonicPitchSpeller.py     # 90% tonal Viterbi DP + 10% DNA double-accidental speller
│   │   ├── EngravingLayoutPass.py      # DNA key hysteresis, Beat-4 clef lookahead & mid-bar clef switches
│   │   ├── OctaveShiftPlanner.py       # 8va/8vb span planner incl. 1-beat extreme-ledger tier
│   │   ├── ScoreMapBuilder.py          # Measure-indexed event buckets & hidden tempo contradiction filter
│   │   ├── ExportDirectionMaps.py      # Separated expression lanes & >= 16th pedal release floor
│   │   ├── WedgeDirectionPlanner.py    # ACL hairpin-to-dynamic continuity & barrier non-overlap planner
│   │   ├── DurationDecomposer.py       # Exact binary/tuplet rhythmic duration decomposer
│   │   ├── OrnamentXMLBuilder.py       # Dynamic LCM cadenza divisions, EOF pedal flush & clef carry-over
│   │   ├── DirectionXMLBuilder.py      # MusicXML 4.0 directions preserving all 7 transient marks
│   │   ├── NoteXMLBuilder.py           # Single-writer grace, accidental, tie, beam & tuplet XML builder
│   │   ├── MeasureXMLEmitter.py        # Voice-stream & dual-entity playback/engraving measure emitter
│   │   ├── ScoreXMLAssembler.py        # Braced grand-staff & multi-part `<score-partwise>` assembler
│   │   ├── MscxLayoutPatcher.py        # `.mscx` ACL snapToDynamics, invisible-dyn clearance & beam-side tuplets
│   │   ├── MusicXMLWriter.py           # Batched 1x MS4 `-j` `.mscz` writer & Track-A firewall assert
│   │   ├── AcousticLayer.py            # Hall-matched mix target & optional VST3 playback layer
│   │   ├── MuseScoreAdapter.py         # 3-band EQ tilt PCM & MuseScore mixer adapter
│   │   └── ResidualHeatmap.py          # Interactive per-measure CQT residual & DNA HTML/JSON report
│   ├── evaluation/
│   │   ├── AudioFlowPolarEvaluator.py  # Priority #1B applause-robust 4-axis WAV-to-MP4 flow evaluator
│   │   ├── EngravingForensicGate.py    # Priority #1A Gould-exact E0..E7 MusicXML forensic gate
│   │   ├── ForensicPostAudit.py        # Cross-bar key/clef/tempo/roll post-audit & E8 bar selection
│   │   ├── ForensicVisualCropper.py    # Staff-space-normalized side-by-side PNG visual audit cropper
│   │   └── PolarEvaluator.py           # Priority #2 dtw88KeyF1 / mirOnF1 / mirOffF1 / BarF1 guardrails
│   └── neural/                         # 50 in-repo vendored neural files (weights gitignored in data/models/)
│       ├── transkun/                   # Transkun V2 Transformer + CRF/NeuralSemiCRFInterval.py (MIT)
│       └── yourmt3/                    # YourMT3+ YPTF.MoE+Multi + native YourMT3Runner.py (GPL-3.0 / Apache-2.0)
├── scripts/
│   ├── TrainPianoHandTCN.py            # $0 CPU trainer for PianoHandPrior v2.1 (T2)
│   ├── TrainKeyModulationTCN.py        # $0 CPU trainer for KeyModPrior v2 (T3)
│   ├── TrainGridSubdivTCN.py           # $0 CPU trainer for GridSubdivPrior v2 (T4)
│   └── TrainTranskunAdapter.py         # GPU/CPU trainer for Transkun downConvSkip + LoRA + Forward KL (T5a/T5b)
├── data/
│   └── instrumentation_presets/
│       ├── full_orchestra.json         # Orchestra instruments, ranges, MIDI programs & families
│       ├── chamber_strings.json        # Chamber strings preset
│       └── solo_piano.json             # Grand piano RH/LH preset with pedal support
└── tests/                              # 195 unit, forensic & real-oracle verification suites
```
