<div align="center">
  <img src="assets/savemymusic_banner.png" width="840" alt="SaveMyMusic Logo and Stack" />

  # SaveMyMusic

  CPU-only local pipeline to recover lost MuseScore 4 orchestral and virtuoso solo piano `.mscz` scores from YouTube `.mp4` / `.m4a` / `.wav` audio renders.
</div>

SaveMyMusic uses **MuseScore 4 CLI** (`-j` batch rendering and native MusicXML 4.0 import) as a closed-loop audio oracle, paired with **Transkun V2 / YourMT3+ neural frontends**, **NumPy / SciPy / librosa** phase-invariant CQT & Supervised NMF decomposition, a **Dual-Clock Von Neumann Single-Bus** (fast inner Krasnoselskii-Mann `I/2` solver + outer MuseScore 4 checkpoint), an **Adaptive Rope-Tree**, a **Stage 3++ Sparse vEB DNA Universe**, a **2D R-Tree + GlobalController conductor**, a deterministic **Viterbi DP rhythmic engraving quantizer**, and an optional direct **BYOK** symbolic refiner.

---

## Technical Wiki (58 Deep-Dive Pages)

Complete architectural documentation, mathematical derivations, module API references, data schemas, testing protocols, vendored neural architectures, and next-phase roadmap are maintained in the **[SaveMyMusic Technical Wiki](wiki/Home.md)** (61 files: `Home`, `_Sidebar`, `_Footer`, and 58 focused pages):

| Section | Wiki Entry Points |
|---|---|
| **Core & Contracts** | [01. Architecture Overview](wiki/01-Architecture-Overview.md) · [02. Pipeline Orchestration](wiki/02-Pipeline-Orchestration.md) · [03. CLI Reference](wiki/03-CLI-Reference.md) · [04. Configuration & Presets](wiki/04-Configuration-And-Presets.md) · [05. Schema & CamelModel IR](wiki/05-Schema-And-CamelModel-IR.md) |
| **Layer 0: Ingress & Acoustics** | [06. FFmpeg Audio Ingress & Lead-In](wiki/06-FFmpeg-Audio-Ingress-And-Lead-In.md) · [07. Hall Reverb & Concert Tuning](wiki/07-Hall-Reverb-And-Concert-Tuning.md) · [08. Social Lossy Codec Profiles](wiki/08-Social-Lossy-Codec-Profiles.md) |
| **Layer 1: Calibration & Oracle** | [09. MuseScore 4 Batch Oracle](wiki/09-MuseScore4-Batch-Oracle.md) · [10. Oracle Templates & Shifted CQT](wiki/10-Oracle-Templates-And-Shifted-CQT.md) · [11. DeTailStore & Multi-Dynamic Basis](wiki/11-DeTailStore-And-Multi-Dynamic-Basis.md) · [12. Voice Allocator & Counterpoint](wiki/12-Voice-Allocator-And-Counterpoint-Splitting.md) |
| **Layer 1.5: Structure & Meter** | [13. Silence & Meter Tempo](wiki/13-Silence-Segmentation-And-Meter-Tempo.md) · [14. Hybrid Onsets & Regimes](wiki/14-Hybrid-Onset-Envelopes-And-Macro-Regimes.md) · [15. Unbiased Tempogram](wiki/15-Unbiased-Tempogram-And-Subdivision-Clock.md) · [16. Bar-Phase DP Beat Tracker](wiki/16-Bar-Phase-DP-Beat-Tracker.md) · [17. Meter & Cadence Allargando](wiki/17-Meter-Downbeat-And-Cadence-Allargando.md) · [18. Key Viterbi HMM & Form](wiki/18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| **Layer 2: Spectral & Neural** | [19. CQT & Supervised NMF](wiki/19-Phase-Invariant-CQT-And-Supervised-NMF.md) · [20. Neural Piano (Transkun V2)](wiki/20-Neural-Piano-Transkun-Frontend.md) · [21. Piano Hand Splitter (Viterbi DP)](wiki/21-Piano-Hand-Splitter-Viterbi-DP.md) · [22. Neural Orchestra (YourMT3+)](wiki/22-Neural-Orchestra-YourMT3-Frontend.md) · [23. MIDI Seed Fusion](wiki/23-MIDI-Seed-Fusion.md) · [24. Hot Float64 Spectral DB](wiki/24-Hot-Float64-Spectral-DB.md) · [25. Continuous Gauss-Newton](wiki/25-Continuous-Gauss-Newton-Optimizer.md) · [26. Eigen Anomalies & Dual-Band](wiki/26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| **Layer 3: Conductor & Engraving** | [27. Grid Viterbi DP Quantizer](wiki/27-Grid-Viterbi-DP-Quantizer.md) · [28. Rhythm Quantizer & Ties](wiki/28-Rhythm-Quantizer-And-Tie-Splitting.md) · [29. Voice Slot Cleaner](wiki/29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) · [30. Standard Meter Beaming](wiki/30-Standard-Meter-Beaming-Rules.md) · [31. 2D R-Tree Conductor](wiki/31-Conductor-2D-RTree-And-Circle2-Promotion.md) · [32. GlobalController Routing](wiki/32-GlobalController-Routing-Policy.md) · [33. Tempo Wave & Sphere Hairpins](wiki/33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) · [34. Populis Consensus & RMS](wiki/34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| **Layer 4: Synthesis & Dual-Clock Bus** | [35. Articulation FSM](wiki/35-Articulation-FSM-Lookahead.md) · [36. Phrase Dynamics & LSQ Mixer](wiki/36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) · [37. Sphere Emotional Manifold](wiki/37-Sphere-Emotional-Manifold.md) · [38. Dual-Clock Bus Physics](wiki/38-Dual-Clock-Bus-Architecture-And-Physics.md) · [39. Inner Krasnoselskii-Mann](wiki/39-Bus-Inner-Krasnoselskii-Mann-Solver.md) · [40. Bus Discrete Refiner](wiki/40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) · [41. Bus Outer MS4 Loop](wiki/41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| **Layer 5: RopeTree & Stage 3++ DNA** | [42. RopeTree & Coordinator](wiki/42-RopeTree-Data-Structure-And-Coordinator.md) · [43. Orchestration Prior](wiki/43-Orchestration-Prior-And-Hybrid-Refiner.md) · [44. Sparse vEB & Morton Codec](wiki/44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) · [45. DNA Universe & Laplace Shards](wiki/45-DNA-Universe-Store-And-Laplace-Shards.md) · [46. Song DNA Solver & Bridge](wiki/46-Song-DNA-Solver-And-DNA-Bridge.md) · [47. External Corpus & Parsers](wiki/47-External-Corpus-Builder-And-Score-Parsers.md) |
| **Layers 6-7: BYOK & Export** | [48. BYOK Zero-Audio Contract](wiki/48-BYOK-Zero-Audio-Egress-Contract.md) · [49. BYOK Patch Applier](wiki/49-BYOK-Symbolic-Patch-Applier-And-Guardrails.md) · [50. Duration Decomposer & Tuplets](wiki/50-Duration-Decomposer-And-Tuplet-Rules.md) · [51. MusicXML Emitters](wiki/51-Note-Measure-And-Score-XML-Emitters.md) · [52. Residual Heatmap](wiki/52-Residual-Heatmap-Diagnostics.md) · [53. Virtual Acoustic Layer](wiki/53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) |
| **Engineering & Roadmap** | [54. Naming & AST Complexity Gate](wiki/54-Codebase-Conventions-And-AST-Complexity-Gate.md) · [55. Testing & Real-Oracle Suites](wiki/55-Testing-Suite-And-Real-Oracle-Verification.md) · [56. Roadmap: 3-Way Transkun Bus](wiki/56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| **Vendored Neural Architectures** | [57. Vendored Transkun V2 & Semi-CRF](wiki/57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) · [58. Vendored YourMT3+ MoE](wiki/58-Vendored-YourMT3-MoE-Architecture.md) |

---

## Stack & Engineering Discipline

- **MuseScore 4 CLI**: headless batch rendering (`MuseScore4.exe -j batch.json`), timbre calibration oracle, and lossless MusicXML 4.0 to `.mscz` conversion.
- **Python 3.11+**: complete local CLI engine (`savemymusic` via `engine.CLI:main`), zero C++ build toolchain, zero daemon servers, zero GPU required.
- **FFmpeg**: `.mp4` / `.m4a` / `.wav` probing, 44.1 kHz PCM decoding, lead-in trimming, and forward lossy codec augmentation (`youtube_opus128`, `tiktok_aac96`, `repost_mp3_128`).
- **NumPy / SciPy / librosa**: BLAS-vectorized Supervised NMF (`V ≈ W H`), multi-resolution phase-invariant CQT, Continuous Gauss-Newton solver, Krasnoselskii-Mann `I/2` Dual-Clock Bus, Viterbi DP beat/key/grid tracking, and regularized least-squares mixer solve.
- **Neural Frontends (CPU-compatible)**: Transkun V2 Semi-CRF piano transcription (`engine/spectral/NeuralPiano.py`) and YourMT3+ MoE multi-instrument orchestral transcription (`engine/spectral/NeuralOrchestra.py`).
- **SQLite + Binary Shards**: local timbre "de-tail" spectral templates (`DeTailStore.py`), empirical orchestration priors, and Sparse van Emde Boas (`VEBTree.py`) Morton-coded bar DNA universe (`VEBUniverse.py`).
- **Pydantic v2 (`CamelModel`) / httpx**: strict typed IR validation with automatic `snake_case` wire serialization for backward-compatible JSON/SQLite contracts, and optional direct HTTPS BYOK symbolic refinement (OpenAI, Gemini, or Anthropic using local `.env` key; zero raw audio uploaded).
- **Transkun-Aligned Naming & Complexity Discipline**:
  - **Naming**: `PascalCase` modules & classes, `camelCase` functions, methods, parameters & fields, `UPPER_SNAKE_CASE` constants (aligned with Transkun internals ahead of direct Semi-CRF fusion).
  - **Complexity Gate**: **100 modules** in `engine/`, every function strictly `McCabe CC <= 15`, every module strictly `LOC <= 550`, and **0 circular imports**.

## Pipeline Overview

![SaveMyMusic end-to-end CPU pipeline schematic](assets/diagrams/fig_pipeline_overview.png)

*End-to-end local CPU architecture: `engine/` runs acoustic ingress & hall/tuning estimation, phase-invariant spectral and neural transcription, Dual-Clock Von Neumann Bus & Adaptive Rope-Tree refinement, Stage 3++ vEB DNA grounding, 2D R-Tree + GlobalController conducting, optional direct BYOK symbolic patching, and native `.mscz` export via MusicXML 4.0 plus per-bar residual diagnostics.*

## Subsystem Architecture

### Ingress, Structure, Tempo, Meter & Key

![Ingress, structure, tempo, meter, and key schematic](assets/diagrams/fig_structure.png)

*`FFmpegLoader.py` decodes `.mp4`/`.m4a`/`.wav` to 44.1 kHz PCM; `HallReverb.py` estimates concert hall RT60 and A4 tuning deviation; `SilenceSegmenter.py` splits movements at pauses `>= 1.5s` and `<= -50 dBFS`; `OnsetEnvelopes.py`, `TempogramViterbi.py`, `BeatDPTracker.py`, and `MeterTempoMap.py` track expressive rubato beats, downbeats, and cadential allargando; `KeyDetector.py` and `FormAnalyzer.py` estimate key trajectories and formal structure into `StructureMap`.*

### MuseScore 4 Timbre & De-Tail Calibration

![MuseScore 4 timbre and de-tail calibration schematic](assets/diagrams/fig_calibration.png)

*`MuseScoreOracle.py` and `OracleTemplates.py` render multi-dynamic calibration scores per instrument through batched `MuseScore4.exe -j batch.json` invocations; `DeTailStore.py` slices each probe into attack transients, harmonic ratios `H1..H10`, release "de-tail" decays, and spectral centroids inside `data/calibration.sqlite`; `VoiceAllocator.py` separates simultaneous identical-instrument counterpoint into Voice 1 / Voice 2 while preserving equal-duration chords.*

### Phase-Invariant Spectral, Neural Frontends & Eigen-Newton

![Phase-invariant spectral proposal schematic](assets/diagrams/fig_spectral.png)

*`CQTNMF.py` computes phase-invariant `librosa.cqt` magnitude spectra `V` and solves BLAS-accelerated Supervised NMF (`V ≈ W H`) with coherent global-floor thresholding, transient-spike clamping, harmonic overtone peeling, and slow bow-attack backtracking; `NeuralPiano.py` + `PianoHandSplitter.py` run Transkun V2 piano transcription with Viterbi DP RH/LH separation; `NeuralOrchestra.py` wraps YourMT3+ MoE; `HotSpectralDB.py`, `GaussNewtonSolver.py`, and `DualBandInterpolator.py` refine continuous note timings and amplitudes against float64 CQT energy.*

### Adaptive Rope-Tree, Orchestration Prior & Stage 3++ vEB DNA

![Adaptive Rope-Tree and empirical orchestration prior schematic](assets/diagrams/fig_ropetree.png)

*`OrchestrationPrior.py` fits lightweight Bayesian co-occurrence and voice-leading tables from open MIDI/MusicXML scores; `RopeCoordinator.py` and `RopeTree.py` expand/contract `O(log N)` dirty 2-4 bar slices based on local tutti density; `engine/dna/` (`BitstringCodec.py`, `VEBTree.py`, `VEBUniverse.py`, `LaplaceShard.py`, `DNASolver.py`, `DNABridge.py`) indexes musical bar-DNA signatures via 64-bit Morton codes with harmonic saliency weighting.*

### Closed-Loop Synthesis, Dual-Clock Bus, Dynamics & Articulation

![Closed-loop MuseScore 4 synthesis, dynamics, and articulation schematic](assets/diagrams/fig_synthesis.png)

*`DualClockBus.py`, `BusInnerSolver.py`, `BusDiscreteRefiner.py`, `BusMissingNoteRecovery.py`, and `BusOuterLoop.py` implement a stateless Dual-Clock Von Neumann Single-Bus combining sub-50 ms/bar inner Krasnoselskii-Mann `I/2` fixed-point iterations with outer MuseScore 4 checkpointing; `DynamicMixerSolver.py`, `PhraseDynamics.py`, and `SphereManifold.py` map spectral timbre to phrase dynamics (`ff..pp`) and expressive velocity manifolds; `ArticulationFSM.py` applies 1-step look-ahead articulation detection.*

### 2D R-Tree Conductor, GlobalController & Rhythmic Engraving Quantizer

![2D R-Tree conductor and rhythmic engraving quantizer schematic](assets/diagrams/fig_conductor.png)

*`RTree2D.py`, `ConductorPass.py`, `GlobalController.py`, `RoutingPolicy.py`, `TempoWaveSmoother.py`, `SphereHairpinBuilder.py`, `PopulisConsensus.py`, and `RMSGainCalibrator.py` coordinate hairpins, tempo waves, cross-family dynamic promotion, and RMS balance; `GridViterbiDP.py`, `RhythmQuantizer.py`, `VoiceSlotCleaner.py`, and `BeamingRules.py` run deterministic DP grid quantization, tie splitting, and standard meter beaming.*

### Direct BYOK Symbolic Musicologist (Optional)

![Direct BYOK symbolic refiner schematic](assets/diagrams/fig_refiner.png)

*`Prompts.py`, `LLMClient.py`, and `PatchApplier.py` serialize only compact symbolic JSON plus flagged high-residual bars (never raw audio) and call OpenAI, Gemini, or Anthropic directly over HTTPS with the user's local `.env` API key, returning Pydantic-validated patches guarded by strict playability and invariance checks.*

### MusicXML 4.0 to MuseScore 4 Export & Residual Heatmap

![MusicXML 4.0 to MuseScore 4 export and residual heatmap schematic](assets/diagrams/fig_export.png)

*`MusicXMLWriter.py`, `DurationDecomposer.py`, `NoteXMLBuilder.py`, `MeasureXMLEmitter.py`, `ScoreXMLAssembler.py`, `AcousticLayer.py`, and `MuseScoreAdapter.py` emit clean MusicXML 4.0 and invoke `MuseScore4.exe score.musicxml -o recovered_score.mscz`; `ResidualHeatmap.py` exports per-measure CQT residual and confidence diagnostics to `residual_heatmap.html`.*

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
├── .env.example                        # Local MuseScore 4 / FFmpeg paths & optional BYOK API keys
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
├── engine/                             # 100 SaveMyMusic core modules (CC <= 15, LOC <= 550) + in-repo neural/
│   ├── __init__.py
│   ├── CLI.py                          # CLI entrypoint (verify, calibrate, train-prior, recover, ...)
│   ├── Config.py                       # MuseScore 4 / FFmpeg paths, thresholds & preset loader
│   ├── Schema.py                       # CamelModel / FrozenCamelModel Pydantic IR contracts
│   ├── Pipeline.py                     # End-to-end recovery coordinator
│   ├── PipelineFrontend.py             # Ingress, structure, beat/key & neural/NMF frontend
│   ├── PipelineRefinement.py           # Dual-Clock Bus, RopeTree, DNA & conductor stages
│   ├── PipelineRMSExport.py            # RMS gain calibration, BYOK refiner & .mscz export
│   ├── ingress/
│   │   ├── FFmpegLoader.py             # MP4/M4A/WAV probe, 44.1 kHz PCM decode & slicing
│   │   ├── HallReverb.py               # Concert hall RT60, noise floor & A4 tuning estimator
│   │   └── CodecProfile.py             # Forward social lossy codec simulation profiles
│   ├── structure/
│   │   ├── SilenceSegmenter.py         # Long-pause movement/theme segmentation
│   │   ├── MeterTempo.py               # Legacy meter/tempo & overlapping window helper
│   │   ├── MeterTempoMap.py            # Meter, downbeat & cadential allargando modeling
│   │   ├── OnsetEnvelopes.py           # Hybrid flux/HFC/note onset envelopes & macro regimes
│   │   ├── TempogramViterbi.py         # Unbiased Fourier tempogram & Viterbi subdivision clock
│   │   ├── BeatDPTracker.py            # Bar-phase DP beat tracker with rubato tracking
│   │   ├── BeatTracker.py              # Unified beat & tempo tracking orchestrator
│   │   ├── KeyDetector.py              # Chromagram + Viterbi HMM key estimation
│   │   └── FormAnalyzer.py             # Self-similarity formal section analyzer
│   ├── calibration/
│   │   ├── MuseScoreOracle.py          # Batch MuseScore 4 CLI (-j) probe & slice renderer
│   │   ├── OracleTemplates.py          # Shifted CQT templates & probe score generation
│   │   ├── DeTailStore.py              # SQLite de-tail fingerprint & multi-dynamic basis store
│   │   └── VoiceAllocator.py           # Contrapuntal Voice 1/2 splitter & chord preserver
│   ├── spectral/
│   │   ├── CQTNMF.py                   # Phase-invariant CQT + BLAS Supervised NMF
│   │   ├── NeuralPiano.py              # Transkun V2 Semi-CRF piano frontend
│   │   ├── PianoHandSplitter.py        # Viterbi DP RH/LH hand separation
│   │   ├── NeuralOrchestra.py          # YourMT3+ MoE multi-instrument orchestral frontend
│   │   ├── MIDISeed.py                 # Optional external AMT MIDI (--seed-midi) fusion
│   │   ├── HotSpectralDB.py            # Float64 CQT / harmonic energy cache for fast queries
│   │   ├── EigenModels.py              # Eigen-Newton diagnostic & solution dataclasses
│   │   ├── GaussNewtonSolver.py        # Continuous Gauss-Newton onset/amplitude optimizer
│   │   ├── DualBandInterpolator.py     # Dual-band spectral anomaly & energy interpolator
│   │   └── EigenNewton.py              # Eigen-Newton spectral refinement facade
│   ├── ropetree/
│   │   ├── RopeTree.py                 # O(log N) breadth (2-4 bar slices) x depth (family tree)
│   │   ├── OrchestrationPrior.py       # Empirical Bayesian co-occurrence & voice-leading prior
│   │   ├── RopeCoordinator.py          # Density-driven expand/contract & dirty-slice scheduler
│   │   ├── SliceCandidateProposer.py   # Per-slice candidate proposal generator
│   │   └── HybridRefiner.py            # RopeTree + orchestration prior refinement pass
│   ├── synthesis/
│   │   ├── ArticulationFSM.py          # Look-ahead (D_i / IOI) articulations & Voice 1/2 split
│   │   ├── DynamicMixerSolver.py       # Top-down ff..pp centroid dynamics & SciPy LSQ mixer
│   │   ├── PhraseDynamics.py           # Phrase-level dynamic trajectory & timbre mapper
│   │   ├── SphereManifold.py           # Continuous emotional sphere manifold (arousal/valence)
│   │   ├── SphereVelocityShaper.py     # Expressive velocity shaping on the emotional manifold
│   │   ├── ResidualEvaluator.py        # Batched MS4 (-j) slice render & CQT residual loop
│   │   ├── BusModels.py                # Dual-Clock Bus configuration & telemetry models
│   │   ├── BusPhysics.py               # Spectral forward model, EQ tilt & hall decay physics
│   │   ├── BusInnerSolver.py           # Fast inner Krasnoselskii-Mann I/2 fixed-point solver
│   │   ├── BusDiscreteRefiner.py       # Discrete ghost pruning & harmonic verification
│   │   ├── BusMissingNoteRecovery.py   # Targeted missing-note proposal on high-residual bars
│   │   ├── BusOuterLoop.py             # Outer MuseScore 4 checkpoint & WAV calibration loop
│   │   ├── BusFeatureExtract.py        # Per-note physical bus telemetry & self-supervised targets
│   │   └── DualClockBus.py             # Unified Dual-Clock Von Neumann Single-Bus orchestrator
│   ├── conductor/
│   │   ├── RTree2D.py                  # 2D (time, instrument) spatial index for dual-circle pass
│   │   ├── ConductorPass.py            # Hairpins, rit./accel. & same-family dynamic promotion
│   │   ├── GlobalController.py         # Global policy controller across pipeline stages
│   │   ├── RoutingPolicy.py            # Per-bar quality & routing decision heuristics
│   │   ├── TempoWaveSmoother.py        # Expressive tempo wave & rubato smoothing
│   │   ├── SphereHairpinBuilder.py     # Manifold-driven crescendo/diminuendo hairpin builder
│   │   ├── PopulisConsensus.py         # Multi-view democratic consensus voting
│   │   ├── RMSGainCalibrator.py        # Closed-loop RMS loudness alignment
│   │   ├── GridViterbiDP.py            # Viterbi DP beat-subdivision grid quantizer
│   │   ├── RhythmQuantizer.py          # Deterministic rhythmic engraving & tie splitting
│   │   ├── VoiceSlotCleaner.py         # Voice overlap cleaner & chord collapser
│   │   ├── ChordSlotHelpers.py         # Chord grouping & voice-slot geometry utilities
│   │   └── BeamingRules.py             # Standard meter grouping & beaming rule engine
│   ├── dna/
│   │   ├── Schema.py                   # DNA bar signature & universe schema contracts
│   │   ├── BitstringCodec.py           # 64-bit Morton codec with harmonic saliency weighting
│   │   ├── VEBTree.py                  # Sparse van Emde Boas tree (O(log log U) ops)
│   │   ├── VEBUniverse.py              # Multi-mask vEB DNA universe query index
│   │   ├── LaplaceShard.py             # Compact binary `.smmdna` shard serialization
│   │   ├── BarPacker.py                # Bar-level symbolic & acoustic DNA extractor
│   │   ├── DNASolver.py                # Nearest-neighbor song DNA retrieval & scoring
│   │   ├── DNABridge.py                # Pipeline bridge integrating DNA prior into refinement
│   │   ├── ScoreParsers.py             # MusicXML / MIDI / Kern score parsers
│   │   ├── CorpusCatalog.py            # Open-corpus metadata catalog
│   │   ├── ExternalFetcher.py          # External reference score fetcher
│   │   ├── CorpusBuilder.py            # Offline DNA universe builder
│   │   └── Benchmark.py                # DNA retrieval accuracy & latency benchmark
│   ├── refiner/
│   │   ├── LLMClient.py                # Direct BYOK httpx client (OpenAI / Gemini / Anthropic)
│   │   ├── Prompts.py                  # Symbolic-only playability, inpainting & expression schemas
│   │   └── PatchApplier.py             # Guarded symbolic patch applier
│   ├── export/
│   │   ├── MusicXMLWriter.py           # MusicXML 4.0 export facade -> MuseScore 4 .mscz build
│   │   ├── DurationDecomposer.py       # Tie & tuplet-safe rhythmic duration decomposer
│   │   ├── NoteXMLBuilder.py           # Note, chord, articulation & notation XML builder
│   │   ├── MeasureXMLEmitter.py        # Measure-level backup/forward, dynamics & hairpins emitter
│   │   ├── ScoreXMLAssembler.py        # Part-list, instrument & score-partwise XML assembler
│   │   ├── AcousticLayer.py            # Virtual acoustic playback layer & hidden dynamics
│   │   ├── MuseScoreAdapter.py         # MuseScore 4 CLI MusicXML -> .mscz conversion adapter
│   │   └── ResidualHeatmap.py          # Per-measure residual & confidence JSON/HTML report
│   └── neural/                         # In-repo vendored neural architectures (weights gitignored in data/models/)
│       ├── transkun/                   # Transkun V2 Transformer + CRF/NeuralSemiCRFInterval.py (MIT)
│       └── yourmt3/                    # YourMT3+ YPTF.MoE+Multi + native YourMT3Runner.py (GPL-3.0 / Apache-2.0)
├── data/
│   └── instrumentation_presets/
│       ├── full_orchestra.json         # Orchestra instruments, ranges, MIDI programs & families
│       ├── chamber_strings.json        # Chamber strings preset
│       └── solo_piano.json             # Grand piano RH/LH preset with pedal support
└── tests/                              # 48 test & real-oracle verification suites
```
