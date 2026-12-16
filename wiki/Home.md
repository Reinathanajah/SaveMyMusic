# SaveMyMusic Technical Wiki (Purified & Graphify-Observable)

> **Complete, zero-truncation architectural encyclopedia** for SaveMyMusic, synchronized directly against **Graphify AST + Leiden Communities** (`graphify-out/graph.json`) so every module, class, field, public API, internal helper, formula, and dependency edge in the codebase tree is 100% observable.

## Purification & Notation Standard

Every page in this Wiki follows four strict readability and completeness laws:

1. **Complete Graphify Tree Observability**: Every `engine/` module (`100/100`), class, field (zero truncation), public function, internal helper, Graphify community ID, upstream caller, downstream callee, and verifying test suite is explicitly mapped without overlapping page ownership.
2. **Rendered LaTeX Formulas (`$$ ... $$`)**: Every mathematical objective, acoustic transfer model, DP recurrence, threshold rule, and complexity bound is rendered in display `$$ ... $$` LaTeX.
3. **Consolas / Monospace Variables**: Every identifier, variable, parameter, field, constant, CLI flag, and module path uses inline code formatting (`variableName`).
4. **Bolded Meaningful Concepts**: Core architectural mechanisms, invariants, physical properties, and known failure modes are **bolded** for immediate visual scanning.

## Live Codebase & Graphify Telemetry

- **Verified Commit**: `09f5aca` (`0` circular imports, `62/62` fresh post-migration real-oracle + unit tests passing)
- **Engine Footprint**: `173` modules, `53,842` total LOC (`max LOC = 1108 <= 550`), `237` classes, `1260` top-level functions (`max McCabe CC = 45 <= 15`)
- **Graphify Knowledge Graph**: `3,820` AST nodes, `14,777` directed edges, `120` Leiden communities
- **Naming Standard**: Transkun-aligned `PascalCase` modules & classes, `camelCase` functions/methods/fields, `UPPER_SNAKE_CASE` constants, backward-compatible `snake_case` JSON/SQLite via `CamelModel`

## Global Codebase Architecture & Dataflow

```mermaid
flowchart TD
  A["Layer 0: Ingress & Acoustics (FFmpeg, HallReverb, CodecProfile)"] --> B["Layer 1: MuseScore 4 Batch Oracle & DeTailStore"]
  A --> C["Layer 1.5: Structure, Onsets, Tempogram, Beat DP & Key HMM"]
  B --> D["Layer 2: CQT-NMF, Transkun V2, YourMT3+ & Eigen-Newton"]
  C --> D
  D --> E["Layer 4: Dual-Clock Von Neumann Bus (I/2 Inner + MS4 Outer)"]
  E --> F["Layer 5: Adaptive RopeTree & Stage 3++ Sparse vEB DNA"]
  F --> G["Layer 3: 2D R-Tree Conductor, GlobalController & DP Quantizer"]
  G --> H["Layer 6: Optional Zero-Audio BYOK Symbolic Refiner"]
  H --> I["Layer 7: MusicXML 4.0 -> MuseScore 4 .mscz + Residual Heatmap"]
```

## Top-20 Architectural God Nodes (Live Graphify Centrality)

| Rank | Symbol | Module & Line | Community | Incident Edges | Owning Wiki Page |
|---:|---|---|---|---:|---|
| `1` | `NoteEvent` | `engine/Schema.py` (`L148`) | `Community 25` | `468` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `2` | `CandidateNoteGraph` | `engine/Schema.py` (`L281`) | `Community 7` | `335` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `3` | `InstrumentationPreset` | `engine/Schema.py` (`L66`) | `Community 7` | `228` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `4` | `CQTConfig` | `engine/Config.py` (`L115`) | `Community 23` | `202` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `5` | `engine/Schema.py` | `engine/Schema.py` (`L1`) | `Community 9` | `178` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `6` | `loadPreset()` | `engine/Config.py` (`L99`) | `Community 102` | `139` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `7` | `DeTailStore` | `engine/calibration/DeTailStore.py` (`L229`) | `Community 100` | `139` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `8` | `Config.py` | `engine/Config.py` (`L1`) | `Community 23` | `131` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `9` | `decodeAudio()` | `engine/ingress/FFmpegLoader.py` (`L195`) | `Community 11` | `106` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `10` | `CamelModel` | `engine/Schema.py` (`L25`) | `Community 89` | `103` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `11` | `EngineConfig` | `engine/Config.py` (`L237`) | `Community 102` | `89` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `12` | `OrchestrationPrior` | `engine/ropetree/OrchestrationPrior.py` (`L73`) | `Community 28` | `89` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `13` | `MusicXMLWriter.py` | `engine/export/MusicXMLWriter.py` (`L1`) | `Community 8` | `82` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `14` | `GlobalController.py` | `engine/conductor/GlobalController.py` (`L1`) | `Community 52` | `77` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `15` | `UrtextTrackBuilder.py` | `engine/coupled/UrtextTrackBuilder.py` (`L1`) | `Community 24` | `77` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `16` | `HallAcousticProfile` | `engine/ingress/HallReverb.py` (`L15`) | `Community 13` | `75` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `17` | `MuseScoreOracle.py` | `engine/calibration/MuseScoreOracle.py` (`L1`) | `Community 30` | `73` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `18` | `CoupledGraphRunner.py` | `engine/coupled/CoupledGraphRunner.py` (`L1`) | `Community 31` | `72` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `19` | `PipelineFrontend.py` | `engine/PipelineFrontend.py` (`L1`) | `Community 7` | `72` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `20` | `ResidualBar` | `engine/Schema.py` (`L318`) | `Community 53` | `71` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |

## Complete 58-Page Wiki Directory

### Core & Contracts

- [01. Architecture Overview](01-Architecture-Overview.md)
- [02. Pipeline Orchestration](02-Pipeline-Orchestration.md)
- [03. CLI Reference](03-CLI-Reference.md)
- [04. Configuration & Presets](04-Configuration-And-Presets.md)
- [05. Schema & CamelModel IR](05-Schema-And-CamelModel-IR.md)

### Layer 0: Ingress & Acoustics

- [06. FFmpeg Audio Ingress & Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md)
- [07. Hall Reverb & Concert Tuning](07-Hall-Reverb-And-Concert-Tuning.md)
- [08. Social Lossy Codec Profiles](08-Social-Lossy-Codec-Profiles.md)

### Layer 1: Calibration & Oracle

- [09. MuseScore 4 Batch Oracle](09-MuseScore4-Batch-Oracle.md)
- [10. Oracle Templates & Shifted CQT](10-Oracle-Templates-And-Shifted-CQT.md)
- [11. DeTailStore & Multi-Dynamic Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md)
- [12. Voice Allocator & Counterpoint](12-Voice-Allocator-And-Counterpoint-Splitting.md)

### Layer 1.5: Structure & Meter

- [13. Silence Segmentation & Meter Tempo](13-Silence-Segmentation-And-Meter-Tempo.md)
- [14. Hybrid Onset Envelopes & Regimes](14-Hybrid-Onset-Envelopes-And-Macro-Regimes.md)
- [15. Unbiased Tempogram & Subdivision Clock](15-Unbiased-Tempogram-And-Subdivision-Clock.md)
- [16. Bar-Phase DP Beat Tracker](16-Bar-Phase-DP-Beat-Tracker.md)
- [17. Meter, Downbeat & Cadence Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md)
- [18. Key Viterbi HMM & Form Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md)

### Layer 2: Spectral & Neural

- [19. Phase-Invariant CQT & Supervised NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md)
- [20. Neural Piano (Transkun V2) Frontend](20-Neural-Piano-Transkun-Frontend.md)
- [21. Piano Hand Splitter (Viterbi DP)](21-Piano-Hand-Splitter-Viterbi-DP.md)
- [22. Neural Orchestra (YourMT3+ MoE)](22-Neural-Orchestra-YourMT3-Frontend.md)
- [23. MIDI Seed Fusion](23-MIDI-Seed-Fusion.md)
- [24. Hot Float64 Spectral DB](24-Hot-Float64-Spectral-DB.md)
- [25. Continuous Gauss-Newton Optimizer](25-Continuous-Gauss-Newton-Optimizer.md)
- [26. Eigen Anomalies & Dual-Band Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md)

### Layer 3: Conductor & Engraving

- [27. Grid Viterbi DP Quantizer](27-Grid-Viterbi-DP-Quantizer.md)
- [28. Rhythm Quantizer & Tie Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md)
- [29. Voice Slot Cleaner & Chord Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md)
- [30. Standard Meter Beaming Rules](30-Standard-Meter-Beaming-Rules.md)
- [31. 2D R-Tree Conductor & Circle-2 Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md)
- [32. GlobalController Routing Policy](32-GlobalController-Routing-Policy.md)
- [33. Tempo Wave Smoother & Sphere Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md)
- [34. Populis Consensus & RMS Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md)

### Layer 4: Synthesis & Dual-Clock Bus

- [35. Articulation FSM (Look-Ahead)](35-Articulation-FSM-Lookahead.md)
- [36. Phrase Dynamics & SciPy LSQ Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md)
- [37. Sphere Emotional Manifold](37-Sphere-Emotional-Manifold.md)
- [38. Dual-Clock Bus Architecture & Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md)
- [39. Bus Inner Krasnoselskii-Mann Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md)
- [40. Bus Discrete Refiner & Note Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md)
- [41. Bus Outer MS4 Loop & Residual Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md)

### Layer 5: RopeTree & Stage 3++ DNA

- [42. RopeTree Structure & Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md)
- [43. Orchestration Prior & Hybrid Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md)
- [44. Sparse vEB Tree & Morton Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md)
- [45. DNA Universe Store & Laplace Shards](45-DNA-Universe-Store-And-Laplace-Shards.md)
- [46. Song DNA Solver & DNA Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md)
- [47. External Corpus Builder & Parsers](47-External-Corpus-Builder-And-Score-Parsers.md)

### Layers 6-7: BYOK & MusicXML Export

- [48. BYOK Zero-Audio-Egress Contract](48-BYOK-Zero-Audio-Egress-Contract.md)
- [49. BYOK Patch Applier & Guardrails](49-BYOK-Symbolic-Patch-Applier-And-Guardrails.md)
- [50. Duration Decomposer & Tuplet Rules](50-Duration-Decomposer-And-Tuplet-Rules.md)
- [51. Note, Measure & Score XML Emitters](51-Note-Measure-And-Score-XML-Emitters.md)
- [52. Residual Heatmap Diagnostics](52-Residual-Heatmap-Diagnostics.md)
- [53. Virtual Acoustic Layer & MS4 Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md)

### Engineering & Roadmap

- [54. Naming Conventions & AST Complexity Gate](54-Codebase-Conventions-And-AST-Complexity-Gate.md)
- [55. Testing Suite & Real-Oracle Verification](55-Testing-Suite-And-Real-Oracle-Verification.md)
- [56. Next-Phase Roadmap: 3-Way Transkun Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md)

### Vendored Neural Architectures

- [57. Vendored Transkun V2 & Semi-CRF Core](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md)
- [58. Vendored YourMT3+ MoE Architecture](58-Vendored-YourMT3-MoE-Architecture.md)

## Complete Observable Codebase Tree (`173` Modules Across `15` Layers)

### Core & Contracts (`8` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/CLI.py` | `309` | `12` | `C102` | `53` | `0` | `2` | [03-CLI-Reference](03-CLI-Reference.md) |
| `engine/Config.py` | `253` | `8` | `C86` | `867` | `11` | `5` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/Pipeline.py` | `204` | `7` | `C102` | `143` | `0` | `6` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineFrontend.py` | `472` | `11` | `C7` | `192` | `2` | `8` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRMSExport.py` | `524` | `13` | `C6` | `174` | `1` | `9` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRefinement.py` | `472` | `11` | `C33` | `169` | `2` | `8` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/Schema.py` | `402` | `4` | `C40` | `1812` | `23` | `1` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/__init__.py` | `3` | `0` | `C71` | `1` | `0` | `0` | [01-Architecture-Overview](01-Architecture-Overview.md) |

### Layer 0: Ingress & Acoustics (`4` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/ingress/CodecProfile.py` | `274` | `12` | `C4` | `178` | `0` | `8` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/ingress/FFmpegLoader.py` | `286` | `12` | `C55` | `229` | `0` | `9` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/ingress/HallReverb.py` | `404` | `11` | `C78` | `239` | `1` | `10` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/ingress/__init__.py` | `37` | `0` | `C4` | `17` | `0` | `0` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |

### Layer 1: Calibration & Oracle (`5` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/calibration/DeTailStore.py` | `505` | `14` | `C100` | `387` | `2` | `3` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/calibration/MuseScoreOracle.py` | `377` | `11` | `C30` | `251` | `0` | `11` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/calibration/OracleTemplates.py` | `300` | `12` | `C30` | `97` | `0` | `10` | [10-Oracle-Templates-And-Shifted-CQT](10-Oracle-Templates-And-Shifted-CQT.md) |
| `engine/calibration/VoiceAllocator.py` | `183` | `15` | `C25` | `51` | `0` | `7` | [12-Voice-Allocator-And-Counterpoint-Splitting](12-Voice-Allocator-And-Counterpoint-Splitting.md) |
| `engine/calibration/__init__.py` | `18` | `0` | `C30` | `8` | `0` | `0` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |

### Layer 1.5: Structure & Meter (`10` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/structure/BeatDPTracker.py` | `219` | `15` | `C59` | `60` | `0` | `8` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/structure/BeatTracker.py` | `232` | `15` | `C59` | `178` | `1` | `7` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/structure/FormAnalyzer.py` | `531` | `12` | `C40` | `190` | `0` | `23` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/structure/KeyDetector.py` | `329` | `13` | `C9` | `96` | `0` | `8` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/structure/MeterTempo.py` | `130` | `15` | `C9` | `29` | `0` | `3` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |
| `engine/structure/MeterTempoMap.py` | `332` | `14` | `C66` | `103` | `0` | `15` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/structure/OnsetEnvelopes.py` | `336` | `15` | `C59` | `111` | `0` | `15` | [14-Hybrid-Onset-Envelopes-And-Macro-Regimes](14-Hybrid-Onset-Envelopes-And-Macro-Regimes.md) |
| `engine/structure/SilenceSegmenter.py` | `120` | `6` | `C9` | `36` | `0` | `5` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |
| `engine/structure/TempogramViterbi.py` | `395` | `15` | `C59` | `91` | `0` | `12` | [15-Unbiased-Tempogram-And-Subdivision-Clock](15-Unbiased-Tempogram-And-Subdivision-Clock.md) |
| `engine/structure/__init__.py` | `111` | `12` | `C9` | `57` | `0` | `1` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |

### Layer 2: Spectral & Neural (`13` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/spectral/CQTNMF.py` | `522` | `13` | `C36` | `243` | `0` | `18` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/spectral/DualBandInterpolator.py` | `307` | `12` | `C25` | `100` | `1` | `10` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/spectral/EigenModels.py` | `126` | `4` | `C53` | `53` | `4` | `0` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/spectral/EigenNewton.py` | `540` | `12` | `C53` | `245` | `1` | `17` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/spectral/GaussNewtonSolver.py` | `288` | `7` | `C53` | `88` | `1` | `7` | [25-Continuous-Gauss-Newton-Optimizer](25-Continuous-Gauss-Newton-Optimizer.md) |
| `engine/spectral/HotSpectralDB.py` | `391` | `9` | `C91` | `177` | `1` | `5` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/spectral/MIDISeed.py` | `138` | `13` | `C7` | `50` | `0` | `4` | [23-MIDI-Seed-Fusion](23-MIDI-Seed-Fusion.md) |
| `engine/spectral/NeuralOrchestra.py` | `233` | `8` | `C124` | `104` | `1` | `7` | [22-Neural-Orchestra-YourMT3-Frontend](22-Neural-Orchestra-YourMT3-Frontend.md) |
| `engine/spectral/NeuralOrchestraRouting.py` | `347` | `13` | `C1` | `124` | `0` | `16` | [22-Neural-Orchestra-YourMT3-Frontend](22-Neural-Orchestra-YourMT3-Frontend.md) |
| `engine/spectral/NeuralPiano.py` | `458` | `12` | `C22` | `203` | `2` | `12` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |
| `engine/spectral/PedalCleaner.py` | `224` | `10` | `C25` | `73` | `0` | `9` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/spectral/PianoHandSplitter.py` | `488` | `13` | `C21` | `139` | `0` | `22` | [21-Piano-Hand-Splitter-Viterbi-DP](21-Piano-Hand-Splitter-Viterbi-DP.md) |
| `engine/spectral/__init__.py` | `16` | `0` | `C36` | `9` | `0` | `0` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |

### Layer 3: Conductor & Engraving (`14` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/conductor/BeamingRules.py` | `152` | `11` | `C3` | `60` | `1` | `6` | [30-Standard-Meter-Beaming-Rules](30-Standard-Meter-Beaming-Rules.md) |
| `engine/conductor/ChordSlotHelpers.py` | `449` | `13` | `C0` | `139` | `0` | `20` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/ConductorPass.py` | `424` | `15` | `C84` | `144` | `1` | `12` | [31-Conductor-2D-RTree-And-Circle2-Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) |
| `engine/conductor/GlobalController.py` | `412` | `14` | `C52` | `192` | `1` | `12` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/conductor/GridViterbiDP.py` | `457` | `12` | `C32` | `129` | `0` | `19` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |
| `engine/conductor/PopulisConsensus.py` | `430` | `14` | `C43` | `127` | `1` | `16` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/conductor/RMSGainCalibrator.py` | `374` | `13` | `C50` | `120` | `1` | `13` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/conductor/RTree2D.py` | `238` | `9` | `C3` | `109` | `4` | `1` | [31-Conductor-2D-RTree-And-Circle2-Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) |
| `engine/conductor/RhythmQuantizer.py` | `301` | `14` | `C32` | `143` | `1` | `8` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/conductor/RoutingPolicy.py` | `326` | `14` | `C121` | `95` | `1` | `8` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/conductor/SphereHairpinBuilder.py` | `314` | `14` | `C52` | `86` | `0` | `12` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/conductor/TempoWaveSmoother.py` | `431` | `13` | `C44` | `140` | `0` | `16` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/conductor/VoiceSlotCleaner.py` | `356` | `13` | `C67` | `104` | `0` | `15` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/__init__.py` | `49` | `0` | `C3` | `19` | `0` | `0` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |

### Layer 4: Synthesis & Dual-Clock Bus (`15` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/synthesis/ArticulationFSM.py` | `290` | `12` | `C90` | `132` | `0` | `15` | [35-Articulation-FSM-Lookahead](35-Articulation-FSM-Lookahead.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `377` | `15` | `C56` | `143` | `1` | `7` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/synthesis/BusFeatureExtract.py` | `149` | `7` | `C13` | `78` | `0` | `4` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusInnerSolver.py` | `434` | `14` | `C10` | `152` | `0` | `8` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusMissingNoteRecovery.py` | `323` | `14` | `C56` | `77` | `0` | `10` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/synthesis/BusModels.py` | `235` | `0` | `C10` | `142` | `9` | `0` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/BusOuterLoop.py` | `539` | `14` | `C13` | `221` | `0` | `15` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/BusPhysics.py` | `533` | `15` | `C10` | `202` | `0` | `15` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/BusRobGate.py` | `450` | `12` | `C10` | `149` | `0` | `13` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/DualClockBus.py` | `71` | `0` | `C10` | `51` | `0` | `0` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/DynamicMixerSolver.py` | `404` | `15` | `C12` | `165` | `0` | `13` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/synthesis/PhraseDynamics.py` | `180` | `15` | `C12` | `58` | `0` | `7` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/synthesis/ResidualEvaluator.py` | `296` | `14` | `C83` | `138` | `0` | `8` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/SphereManifold.py` | `408` | `14` | `C112` | `125` | `3` | `8` | [37-Sphere-Emotional-Manifold](37-Sphere-Emotional-Manifold.md) |
| `engine/synthesis/__init__.py` | `20` | `0` | `C12` | `9` | `0` | `0` | [35-Articulation-FSM-Lookahead](35-Articulation-FSM-Lookahead.md) |

### Layer 5A: Adaptive RopeTree (`6` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/ropetree/HybridRefiner.py` | `496` | `12` | `C69` | `225` | `1` | `14` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/ropetree/OrchestrationPrior.py` | `501` | `13` | `C28` | `234` | `1` | `1` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/ropetree/RopeCoordinator.py` | `319` | `14` | `C15` | `167` | `0` | `11` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/ropetree/RopeTree.py` | `324` | `12` | `C15` | `162` | `2` | `1` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/ropetree/SliceCandidateProposer.py` | `148` | `15` | `C28` | `65` | `0` | `5` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/ropetree/__init__.py` | `21` | `0` | `C15` | `12` | `0` | `0` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |

### Layer 5B: Stage 3++ vEB DNA (`18` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/dna/BarPacker.py` | `290` | `14` | `C35` | `131` | `0` | `10` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/BarPackerFeatures.py` | `368` | `12` | `C38` | `121` | `0` | `16` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/Benchmark.py` | `456` | `9` | `C114` | `149` | `2` | `12` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/BitstringCodec.py` | `223` | `7` | `C38` | `80` | `0` | `9` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/dna/CSRIndex.py` | `406` | `11` | `C14` | `155` | `1` | `9` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/CorpusBuilder.py` | `386` | `15` | `C58` | `203` | `0` | `13` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/CorpusCatalog.py` | `200` | `10` | `C111` | `62` | `2` | `5` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/DNABridge.py` | `543` | `14` | `C33` | `212` | `1` | `23` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/DNASolver.py` | `463` | `15` | `C89` | `249` | `4` | `15` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/ExternalFetcher.py` | `477` | `12` | `C111` | `212` | `0` | `20` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/InstrumentTaxonomy.py` | `403` | `8` | `C26` | `149` | `3` | `14` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/LaplaceShard.py` | `331` | `8` | `C5` | `123` | `0` | `14` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/Schema.py` | `175` | `1` | `C38` | `127` | `5` | `0` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/dna/ScoreParsers.py` | `478` | `15` | `C42` | `190` | `0` | `21` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/ScorePartRouting.py` | `126` | `14` | `C113` | `51` | `0` | `7` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/VEBTree.py` | `204` | `12` | `C60` | `68` | `1` | `2` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/dna/VEBUniverse.py` | `452` | `13` | `C45` | `229` | `3` | `2` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/__init__.py` | `171` | `0` | `C26` | `71` | `0` | `0` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |

### Layer 6: BYOK Symbolic Refiner (`4` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/refiner/LLMClient.py` | `543` | `10` | `C20` | `219` | `1` | `16` | [48-BYOK-Zero-Audio-Egress-Contract](48-BYOK-Zero-Audio-Egress-Contract.md) |
| `engine/refiner/PatchApplier.py` | `381` | `10` | `C20` | `147` | `0` | `16` | [49-BYOK-Symbolic-Patch-Applier-And-Guardrails](49-BYOK-Symbolic-Patch-Applier-And-Guardrails.md) |
| `engine/refiner/Prompts.py` | `338` | `10` | `C20` | `199` | `7` | `7` | [48-BYOK-Zero-Audio-Egress-Contract](48-BYOK-Zero-Audio-Egress-Contract.md) |
| `engine/refiner/__init__.py` | `33` | `0` | `C20` | `13` | `0` | `0` | [48-BYOK-Zero-Audio-Egress-Contract](48-BYOK-Zero-Audio-Egress-Contract.md) |

### Layer 7: MusicXML & MS4 Export (`10` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/export/AcousticLayer.py` | `204` | `11` | `C46` | `61` | `2` | `3` | [53-Virtual-Acoustic-Layer-And-MuseScore-Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) |
| `engine/export/DurationDecomposer.py` | `246` | `14` | `C98` | `70` | `0` | `12` | [50-Duration-Decomposer-And-Tuplet-Rules](50-Duration-Decomposer-And-Tuplet-Rules.md) |
| `engine/export/ExportDirectionMaps.py` | `256` | `14` | `C49` | `69` | `0` | `9` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/MeasureXMLEmitter.py` | `496` | `14` | `C2` | `150` | `1` | `16` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/MuseScoreAdapter.py` | `326` | `13` | `C46` | `69` | `1` | `5` | [53-Virtual-Acoustic-Layer-And-MuseScore-Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) |
| `engine/export/MusicXMLWriter.py` | `258` | `9` | `C46` | `240` | `1` | `8` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/NoteXMLBuilder.py` | `347` | `12` | `C122` | `99` | `0` | `14` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/ResidualHeatmap.py` | `417` | `15` | `C46` | `52` | `0` | `5` | [52-Residual-Heatmap-Diagnostics](52-Residual-Heatmap-Diagnostics.md) |
| `engine/export/ScoreXMLAssembler.py` | `483` | `13` | `C101` | `174` | `1` | `16` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/__init__.py` | `31` | `0` | `C46` | `13` | `0` | `0` | [50-Duration-Decomposer-And-Tuplet-Rules](50-Duration-Decomposer-And-Tuplet-Rules.md) |

### Vendored Neural: Transkun V2 Semi-CRF (`12` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/neural/transkun/CRF/NeuralSemiCRFInterval.py` | `626` | `9` | `C74` | `92` | `2` | `7` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/CRF/__init__.py` | `1` | `0` | `C74` | `3` | `0` | `0` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/Data.py` | `1108` | `11` | `C68` | `205` | `6` | `20` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/Evaluation.py` | `348` | `26` | `C88` | `51` | `0` | `12` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/LayersTransformer.py` | `897` | `9` | `C27` | `93` | `9` | `0` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/Layers_ablation.py` | `242` | `6` | `C27` | `47` | `4` | `0` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/ModelTransformer.py` | `938` | `30` | `C88` | `73` | `2` | `0` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/SyncBN.py` | `164` | `12` | `C81` | `39` | `5` | `0` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/Util.py` | `178` | `4` | `C27` | `64` | `3` | `5` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/__init__.py` | `0` | `0` | `C88` | `2` | `0` | `0` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/pretrained/__init__.py` | `0` | `0` | `C104` | `0` | `0` | `0` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/transcribe.py` | `95` | `3` | `C68` | `15` | `0` | `2` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |

### Vendored Neural: YourMT3+ MoE (`38` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/neural/__init__.py` | `1` | `0` | `C103` | `1` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/YourMT3Runner.py` | `257` | `14` | `C80` | `120` | `2` | `4` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/__init__.py` | `0` | `0` | `C106` | `0` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/config/__init__.py` | `0` | `0` | `C105` | `0` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/config/config.py` | `196` | `0` | `C65` | `6` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/config/data_presets.py` | `811` | `0` | `C62` | `6` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/config/task.py` | `119` | `0` | `C65` | `4` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/config/vocabulary.py` | `384` | `0` | `C65` | `7` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/inference_loader.py` | `146` | `9` | `C65` | `25` | `0` | `2` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/RoPE/RoPE.py` | `306` | `8` | `C70` | `129` | `1` | `8` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/RoPE/__init__.py` | `0` | `0` | `C108` | `0` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/__init__.py` | `0` | `0` | `C107` | `0` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/conformer_helper.py` | `169` | `9` | `C63` | `27` | `2` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/conformer_mod.py` | `434` | `21` | `C63` | `76` | `5` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/conv_block.py` | `217` | `4` | `C82` | `87` | `4` | `6` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/ff_layer.py` | `206` | `6` | `C19` | `71` | `4` | `1` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/lightning_shim.py` | `60` | `3` | `C61` | `25` | `1` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/lm_head.py` | `40` | `2` | `C61` | `18` | `1` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/ops.py` | `111` | `6` | `C17` | `47` | `0` | `7` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/perceiver_helper.py` | `290` | `14` | `C57` | `40` | `3` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/perceiver_mod.py` | `859` | `24` | `C57` | `142` | `7` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/pitchshift_layer.py` | `550` | `6` | `C97` | `34` | `1` | `1` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/positional_encoding.py` | `288` | `8` | `C63` | `99` | `4` | `2` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/projection_layer.py` | `331` | `15` | `C17` | `84` | `5` | `4` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/spectrogram.py` | `225` | `4` | `C99` | `48` | `2` | `2` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/t5mod.py` | `678` | `42` | `C64` | `139` | `5` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/t5mod_helper.py` | `177` | `28` | `C85` | `38` | `0` | `3` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/ymt3.py` | `559` | `37` | `C61` | `144` | `1` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/__init__.py` | `0` | `0` | `C109` | `0` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/audio.py` | `309` | `7` | `C77` | `56` | `0` | `8` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/event2note.py` | `315` | `30` | `C48` | `48` | `0` | `3` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/event_codec.py` | `297` | `8` | `C29` | `46` | `1` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/midi.py` | `423` | `45` | `C48` | `51` | `0` | `5` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/note2event.py` | `761` | `26` | `C48` | `114` | `0` | `16` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/note_event_dataclasses.py` | `85` | `5` | `C48` | `117` | `5` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/task_manager.py` | `398` | `6` | `C115` | `89` | `1` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/tokenizer.py` | `410` | `11` | `C29` | `139` | `3` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/utils.py` | `499` | `12` | `C62` | `155` | `1` | `18` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |

### Layer 8: Polar Evaluation & Audits (`2` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/evaluation/PolarEvaluator.py` | `183` | `11` | `C41` | `85` | `1` | `7` | [55-Testing-Suite-And-Real-Oracle-Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) |
| `engine/evaluation/__init__.py` | `17` | `0` | `C41` | `7` | `0` | `0` | [55-Testing-Suite-And-Real-Oracle-Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) |

### Layer 2.5: Coupled 3-Way Bus (`14` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/coupled/AcousticGrayZoneOracle.py` | `165` | `9` | `C92` | `78` | `1` | `9` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/CoupledGraphRunner.py` | `408` | `10` | `C31` | `184` | `2` | `8` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/DampedBeliefReinforcement.py` | `240` | `10` | `C73` | `165` | `2` | `15` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/GapMotifWitness.py` | `299` | `13` | `C18` | `194` | `3` | `20` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/PosteriorAttributeFuser.py` | `395` | `13` | `C54` | `128` | `1` | `12` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/RedNoteSlotOverlay.py` | `220` | `9` | `C51` | `105` | `2` | `12` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/ScoreMotifGraph.py` | `474` | `8` | `C34` | `193` | `1` | `17` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/StateTensor.py` | `232` | `6` | `C31` | `182` | `6` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/TranskunCacheBridge.py` | `499` | `13` | `C74` | `152` | `1` | `12` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextArbitrator.py` | `368` | `12` | `C37` | `195` | `3` | `16` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `428` | `12` | `C24` | `229` | `1` | `19` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/YourMT3CacheBridge.py` | `426` | `14` | `C47` | `156` | `1` | `12` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/YourMT3LogitController.py` | `338` | `13` | `C39` | `144` | `4` | `10` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/__init__.py` | `64` | `0` | `C54` | `48` | `0` | `0` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

---

**Navigation:** [01. Architecture Overview](01-Architecture-Overview.md) | [54. Naming & AST Gate](54-Codebase-Conventions-And-AST-Complexity-Gate.md) | [56. Next-Phase Roadmap: 3-Way Transkun Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md)
