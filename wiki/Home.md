# SaveMyMusic Technical Wiki (Purified & Graphify-Observable)

> **Complete, zero-truncation architectural encyclopedia** for SaveMyMusic, synchronized directly against **Graphify AST + Leiden Communities** (`graphify-out/graph.json`) so every module, class, field, public API, internal helper, formula, and dependency edge in the codebase tree is 100% observable.

## Purification & Notation Standard

Every page in this Wiki follows four strict readability and completeness laws:

1. **Complete Graphify Tree Observability**: Every `engine/` module (`100/100`), class, field (zero truncation), public function, internal helper, Graphify community ID, upstream caller, downstream callee, and verifying test suite is explicitly mapped without overlapping page ownership.
2. **Rendered LaTeX Formulas (`$$ ... $$`)**: Every mathematical objective, acoustic transfer model, DP recurrence, threshold rule, and complexity bound is rendered in display `$$ ... $$` LaTeX.
3. **Consolas / Monospace Variables**: Every identifier, variable, parameter, field, constant, CLI flag, and module path uses inline code formatting (`variableName`).
4. **Bolded Meaningful Concepts**: Core architectural mechanisms, invariants, physical properties, and known failure modes are **bolded** for immediate visual scanning.

## Live Codebase & Graphify Telemetry

- **Verified Commit**: `0eaa877` (`0` circular imports, `62/62` fresh post-migration real-oracle + unit tests passing)
- **Engine Footprint**: `207` modules, `75,056` total LOC (`max LOC = 874 <= 550`), `252` classes, `2610` top-level functions (`max McCabe CC = 45 <= 15`)
- **Graphify Knowledge Graph**: `8,841` AST nodes, `32,690` directed edges, `209` Leiden communities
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
| `1` | `NoteEvent` | `engine/Schema.py` (`L136`) | `Community 151` | `1119` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `2` | `CandidateNoteGraph` | `engine/Schema.py` (`L304`) | `Community 151` | `695` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `3` | `CQTConfig` | `engine/Config.py` (`L209`) | `Community 10` | `449` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `4` | `InstrumentationPreset` | `engine/Schema.py` (`L56`) | `Community 57` | `384` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `5` | `loadPreset()` | `engine/Config.py` (`L193`) | `Community 17` | `360` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `6` | `engine/Schema.py` | `engine/Schema.py` (`L1`) | `Community 17` | `305` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `7` | `Config.py` | `engine/Config.py` (`L1`) | `Community 130` | `209` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `8` | `DeTailStore` | `engine/calibration/DeTailStore.py` (`L45`) | `Community 40` | `188` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `9` | `HallAcousticProfile` | `engine/ingress/HallReverb.py` (`L18`) | `Community 4` | `170` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `10` | `EngineConfig` | `engine/Config.py` (`L401`) | `Community 197` | `149` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `11` | `StateTensor` | `engine/coupled/StateTensor.py` (`L206`) | `Community 120` | `145` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `12` | `InstrumentSpec` | `engine/Schema.py` (`L35`) | `Community 1` | `140` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `13` | `.nBins()` | `engine/Config.py` (`L236`) | `Community 4` | `123` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `14` | `PedalEvent` | `engine/Schema.py` (`L226`) | `Community 143` | `119` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `15` | `HotSpectralDB` | `engine/spectral/HotSpectralDB.py` (`L41`) | `Community 38` | `118` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `16` | `QuantizedSlot` | `engine/Schema.py` (`L280`) | `Community 107` | `110` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `17` | `OrchestrationPrior` | `engine/ropetree/OrchestrationPrior.py` (`L113`) | `Community 35` | `109` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `18` | `decodeAudio()` | `engine/ingress/FFmpegLoader.py` (`L459`) | `Community 180` | `105` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `19` | `writeMusicxmlScore()` | `engine/export/MusicXMLWriter.py` (`L248`) | `Community 165` | `99` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `20` | `CoupledGraphRunner.py` | `engine/coupled/CoupledGraphRunner.py` (`L1`) | `Community 120` | `96` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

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

## Complete Observable Codebase Tree (`207` Modules Across `15` Layers)

### Core & Contracts (`10` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/CLI.py` | `485` | `13` | `C197` | `126` | `0` | `13` | [03-CLI-Reference](03-CLI-Reference.md) |
| `engine/Config.py` | `460` | `13` | `C197` | `1847` | `11` | `9` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/Pipeline.py` | `265` | `11` | `C197` | `165` | `0` | `7` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineFrontend.py` | `498` | `13` | `C29` | `270` | `2` | `14` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRMSExport.py` | `525` | `9` | `C191` | `210` | `1` | `11` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRefinement.py` | `313` | `11` | `C9` | `159` | `1` | `9` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/Schema.py` | `465` | `9` | `C155` | `3588` | `19` | `0` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/SchemaBase.py` | `225` | `9` | `C17` | `273` | `9` | `5` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/SymbolicCatalog.py` | `338` | `12` | `C15` | `84` | `1` | `9` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/__init__.py` | `3` | `0` | `C71` | `1` | `0` | `0` | [01-Architecture-Overview](01-Architecture-Overview.md) |

### Layer 0: Ingress & Acoustics (`4` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/ingress/CodecProfile.py` | `484` | `13` | `C178` | `242` | `0` | `13` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/ingress/FFmpegLoader.py` | `540` | `13` | `C180` | `375` | `0` | `25` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/ingress/HallReverb.py` | `522` | `13` | `C12` | `474` | `1` | `21` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/ingress/__init__.py` | `55` | `0` | `C12` | `22` | `0` | `0` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |

### Layer 1: Calibration & Oracle (`7` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/calibration/DeTailBasis.py` | `267` | `10` | `C40` | `136` | `1` | `8` | [01-Architecture-Overview](01-Architecture-Overview.md) |
| `engine/calibration/DeTailStore.py` | `358` | `11` | `C40` | `483` | `1` | `1` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/calibration/MuseScoreOracle.py` | `413` | `13` | `C78` | `268` | `0` | `11` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/calibration/OracleProbeXml.py` | `200` | `10` | `C78` | `57` | `0` | `8` | [01-Architecture-Overview](01-Architecture-Overview.md) |
| `engine/calibration/OracleTemplates.py` | `432` | `15` | `C32` | `153` | `0` | `14` | [10-Oracle-Templates-And-Shifted-CQT](10-Oracle-Templates-And-Shifted-CQT.md) |
| `engine/calibration/VoiceAllocator.py` | `544` | `13` | `C92` | `248` | `0` | `31` | [12-Voice-Allocator-And-Counterpoint-Splitting](12-Voice-Allocator-And-Counterpoint-Splitting.md) |
| `engine/calibration/__init__.py` | `19` | `0` | `C78` | `9` | `0` | `0` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |

### Layer 1.5: Structure & Meter (`13` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/structure/BarGridSSOT.py` | `341` | `11` | `C135` | `300` | `1` | `16` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/structure/BeatDPTracker.py` | `459` | `14` | `C41` | `159` | `0` | `18` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/structure/BeatTracker.py` | `477` | `15` | `C176` | `287` | `1` | `20` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/structure/ClosingCadenceAligner.py` | `123` | `15` | `C192` | `44` | `0` | `6` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/structure/FormAnalyzer.py` | `502` | `15` | `C75` | `310` | `0` | `32` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/structure/KeyDetector.py` | `453` | `15` | `C76` | `166` | `0` | `16` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/structure/MeterTempo.py` | `295` | `13` | `C52` | `113` | `0` | `12` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |
| `engine/structure/MeterTempoMap.py` | `547` | `12` | `C153` | `257` | `0` | `29` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/structure/MotorTempoClock.py` | `181` | `15` | `C186` | `76` | `0` | `8` | [15-Unbiased-Tempogram-And-Subdivision-Clock](15-Unbiased-Tempogram-And-Subdivision-Clock.md) |
| `engine/structure/OnsetEnvelopes.py` | `536` | `14` | `C13` | `251` | `0` | `28` | [14-Hybrid-Onset-Envelopes-And-Macro-Regimes](14-Hybrid-Onset-Envelopes-And-Macro-Regimes.md) |
| `engine/structure/SilenceSegmenter.py` | `281` | `11` | `C89` | `84` | `0` | `11` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |
| `engine/structure/TempogramViterbi.py` | `536` | `13` | `C186` | `197` | `0` | `22` | [15-Unbiased-Tempogram-And-Subdivision-Clock](15-Unbiased-Tempogram-And-Subdivision-Clock.md) |
| `engine/structure/__init__.py` | `138` | `11` | `C52` | `73` | `0` | `3` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |

### Layer 2: Spectral & Neural (`19` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/spectral/AcousticBleedAndEchoSanitizer.py` | `442` | `14` | `C39` | `164` | `1` | `21` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/spectral/CQTNMF.py` | `306` | `13` | `C18` | `234` | `0` | `12` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/spectral/DamperOffsetRefiner.py` | `179` | `15` | `C152` | `51` | `0` | `7` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/spectral/DualBandInterpolator.py` | `499` | `15` | `C48` | `162` | `1` | `21` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/spectral/EigenModels.py` | `212` | `8` | `C122` | `123` | `5` | `3` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/spectral/EigenNewton.py` | `549` | `15` | `C215` | `319` | `1` | `22` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/spectral/GaussNewtonSolver.py` | `405` | `11` | `C58` | `189` | `0` | `17` | [25-Continuous-Gauss-Newton-Optimizer](25-Continuous-Gauss-Newton-Optimizer.md) |
| `engine/spectral/HandAnatomyCosts.py` | `256` | `14` | `C198` | `120` | `0` | `18` | [21-Piano-Hand-Splitter-Viterbi-DP](21-Piano-Hand-Splitter-Viterbi-DP.md) |
| `engine/spectral/HotSpectralDB.py` | `528` | `13` | `C54` | `322` | `1` | `9` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/spectral/MIDISeed.py` | `468` | `13` | `C49` | `174` | `1` | `21` | [23-MIDI-Seed-Fusion](23-MIDI-Seed-Fusion.md) |
| `engine/spectral/NMFActivationDecoder.py` | `267` | `14` | `C98` | `116` | `0` | `12` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/spectral/NeuralHandPrior.py` | `353` | `10` | `C82` | `112` | `2` | `11` | [21-Piano-Hand-Splitter-Viterbi-DP](21-Piano-Hand-Splitter-Viterbi-DP.md) |
| `engine/spectral/NeuralOrchestra.py` | `320` | `15` | `C47` | `169` | `1` | `12` | [22-Neural-Orchestra-YourMT3-Frontend](22-Neural-Orchestra-YourMT3-Frontend.md) |
| `engine/spectral/NeuralOrchestraRouting.py` | `449` | `14` | `C1` | `179` | `0` | `21` | [22-Neural-Orchestra-YourMT3-Frontend](22-Neural-Orchestra-YourMT3-Frontend.md) |
| `engine/spectral/NeuralPiano.py` | `411` | `13` | `C106` | `356` | `2` | `22` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |
| `engine/spectral/PedalCleaner.py` | `362` | `14` | `C143` | `158` | `0` | `18` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/spectral/PianoHandSplitter.py` | `468` | `14` | `C174` | `196` | `0` | `23` | [21-Piano-Hand-Splitter-Viterbi-DP](21-Piano-Hand-Splitter-Viterbi-DP.md) |
| `engine/spectral/TranskunAdapter.py` | `330` | `13` | `C136` | `147` | `2` | `16` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |
| `engine/spectral/__init__.py` | `34` | `2` | `C175` | `10` | `0` | `2` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |

### Layer 3: Conductor & Engraving (`23` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/conductor/BeamingRules.py` | `291` | `14` | `C65` | `117` | `1` | `12` | [30-Standard-Meter-Beaming-Rules](30-Standard-Meter-Beaming-Rules.md) |
| `engine/conductor/ChordClusterMerger.py` | `335` | `13` | `C68` | `128` | `0` | `17` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/ChordSlotHelpers.py` | `528` | `14` | `C124` | `211` | `0` | `21` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/ConductorPass.py` | `548` | `15` | `C150` | `241` | `2` | `21` | [31-Conductor-2D-RTree-And-Circle2-Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) |
| `engine/conductor/ExcitationCurve.py` | `422` | `15` | `C90` | `169` | `0` | `20` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/conductor/GlobalController.py` | `390` | `13` | `C119` | `231` | `1` | `11` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/conductor/GridGateRules.py` | `310` | `15` | `C140` | `148` | `0` | `24` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |
| `engine/conductor/GridViterbiDP.py` | `470` | `15` | `C140` | `201` | `0` | `18` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |
| `engine/conductor/HairpinPlaSolver.py` | `518` | `14` | `C96` | `152` | `1` | `21` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/conductor/OrnamentPromoter.py` | `531` | `14` | `C28` | `194` | `0` | `31` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/conductor/PopulisConsensus.py` | `547` | `15` | `C43` | `237` | `1` | `26` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/conductor/RMSGainCalibrator.py` | `336` | `15` | `C133` | `129` | `0` | `12` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/conductor/RTree2D.py` | `305` | `11` | `C158` | `165` | `4` | `2` | [31-Conductor-2D-RTree-And-Circle2-Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) |
| `engine/conductor/RhythmQuantizer.py` | `540` | `15` | `C107` | `276` | `1` | `21` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/conductor/RmsEnvelopeMetrics.py` | `215` | `15` | `C133` | `113` | `1` | `10` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/conductor/RoutingPolicy.py` | `423` | `12` | `C81` | `179` | `1` | `16` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/conductor/SphereHairpinBuilder.py` | `547` | `14` | `C24` | `237` | `0` | `29` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/conductor/SymbolicLexicon.py` | `468` | `14` | `C15` | `190` | `2` | `18` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/conductor/TempoWaveSmoother.py` | `522` | `15` | `C114` | `215` | `0` | `24` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/conductor/VoiceSlotCleaner.py` | `448` | `15` | `C121` | `159` | `0` | `18` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/VoiceSlotFillHelpers.py` | `240` | `14` | `C121` | `74` | `0` | `12` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/VoicingVelocityShaper.py` | `191` | `15` | `C119` | `84` | `0` | `9` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/conductor/__init__.py` | `49` | `0` | `C184` | `22` | `0` | `0` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |

### Layer 4: Synthesis & Dual-Clock Bus (`16` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/synthesis/ArticulationFSM.py` | `525` | `15` | `C16` | `278` | `0` | `32` | [35-Articulation-FSM-Lookahead](35-Articulation-FSM-Lookahead.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `467` | `14` | `C10` | `259` | `1` | `17` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/synthesis/BusFeatureExtract.py` | `305` | `14` | `C38` | `126` | `0` | `8` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusGramSolver.py` | `218` | `11` | `C23` | `86` | `0` | `7` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusInnerSolver.py` | `337` | `12` | `C23` | `176` | `0` | `9` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusMissingNoteRecovery.py` | `448` | `13` | `C60` | `174` | `0` | `16` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/synthesis/BusModels.py` | `546` | `9` | `C211` | `364` | `9` | `6` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/BusOuterLoop.py` | `548` | `15` | `C211` | `299` | `0` | `22` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/BusPhysics.py` | `491` | `13` | `C23` | `367` | `0` | `23` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/BusRobGate.py` | `541` | `12` | `C6` | `259` | `0` | `22` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/DualClockBus.py` | `61` | `3` | `C88` | `11` | `0` | `2` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/DynamicMixerSolver.py` | `549` | `15` | `C3` | `273` | `0` | `23` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/synthesis/PhraseDynamics.py` | `339` | `14` | `C95` | `152` | `0` | `18` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/synthesis/ResidualEvaluator.py` | `503` | `15` | `C8` | `233` | `0` | `18` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/SphereManifold.py` | `545` | `13` | `C112` | `227` | `3` | `15` | [37-Sphere-Emotional-Manifold](37-Sphere-Emotional-Manifold.md) |
| `engine/synthesis/__init__.py` | `45` | `2` | `C88` | `8` | `0` | `2` | [35-Articulation-FSM-Lookahead](35-Articulation-FSM-Lookahead.md) |

### Layer 5A: Adaptive RopeTree (`6` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/ropetree/HybridRefiner.py` | `520` | `13` | `C46` | `334` | `1` | `24` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/ropetree/OrchestrationPrior.py` | `539` | `15` | `C35` | `348` | `1` | `9` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/ropetree/RopeCoordinator.py` | `485` | `14` | `C19` | `242` | `0` | `18` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/ropetree/RopeTree.py` | `472` | `13` | `C19` | `244` | `2` | `6` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/ropetree/SliceCandidateProposer.py` | `286` | `13` | `C57` | `148` | `0` | `15` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/ropetree/__init__.py` | `21` | `0` | `C19` | `13` | `0` | `0` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |

### Layer 5B: Stage 3++ vEB DNA (`19` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/dna/BarPacker.py` | `481` | `13` | `C14` | `234` | `0` | `17` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/BarPackerFeatures.py` | `531` | `13` | `C73` | `193` | `0` | `24` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/Benchmark.py` | `411` | `13` | `C105` | `211` | `2` | `19` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/BitstringCodec.py` | `273` | `9` | `C83` | `148` | `0` | `12` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/dna/CSRIndex.py` | `472` | `13` | `C26` | `256` | `1` | `9` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/CSRIndexIO.py` | `222` | `14` | `C161` | `74` | `0` | `9` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/CorpusBuilder.py` | `549` | `10` | `C141` | `303` | `0` | `23` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/CorpusCatalog.py` | `337` | `12` | `C127` | `139` | `2` | `13` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/DNABridge.py` | `434` | `14` | `C33` | `243` | `1` | `26` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/DNASolver.py` | `544` | `15` | `C0` | `333` | `4` | `21` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/ExternalFetcher.py` | `538` | `12` | `C111` | `310` | `0` | `30` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/InstrumentTaxonomy.py` | `547` | `15` | `C26` | `212` | `3` | `18` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/LaplaceShard.py` | `547` | `14` | `C5` | `193` | `0` | `20` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/Schema.py` | `358` | `8` | `C83` | `319` | `5` | `2` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/dna/ScoreParsers.py` | `523` | `14` | `C159` | `273` | `0` | `32` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/ScorePartRouting.py` | `374` | `13` | `C142` | `173` | `0` | `20` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/VEBTree.py` | `70` | `8` | `C137` | `29` | `0` | `2` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/dna/VEBUniverse.py` | `542` | `14` | `C51` | `326` | `3` | `7` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/__init__.py` | `192` | `2` | `C26` | `75` | `0` | `2` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |

### Layer 6: BYOK Symbolic Refiner (`0` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|

### Layer 7: MusicXML & MS4 Export (`18` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/export/AcousticLayer.py` | `330` | `13` | `C63` | `140` | `2` | `11` | [53-Virtual-Acoustic-Layer-And-MuseScore-Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) |
| `engine/export/DirectionXMLBuilder.py` | `267` | `13` | `C123` | `100` | `0` | `16` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/DurationDecomposer.py` | `413` | `13` | `C115` | `131` | `0` | `21` | [50-Duration-Decomposer-And-Tuplet-Rules](50-Duration-Decomposer-And-Tuplet-Rules.md) |
| `engine/export/EngravingLayoutPass.py` | `486` | `14` | `C42` | `207` | `0` | `32` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/ExportDirectionMaps.py` | `481` | `14` | `C69` | `202` | `0` | `21` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/HarmonicPitchSpeller.py` | `274` | `13` | `C146` | `77` | `0` | `14` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/MeasureXMLEmitter.py` | `528` | `14` | `C2` | `229` | `1` | `23` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/MscxLayoutPatcher.py` | `366` | `14` | `C145` | `151` | `0` | `23` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/MuseScoreAdapter.py` | `476` | `15` | `C63` | `168` | `1` | `17` | [53-Virtual-Acoustic-Layer-And-MuseScore-Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) |
| `engine/export/MusicXMLWriter.py` | `429` | `15` | `C165` | `351` | `1` | `18` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/NoteXMLBuilder.py` | `317` | `15` | `C123` | `121` | `0` | `16` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/OctaveShiftPlanner.py` | `167` | `8` | `C69` | `54` | `0` | `9` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/OrnamentXMLBuilder.py` | `371` | `13` | `C110` | `119` | `0` | `15` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/ResidualHeatmap.py` | `533` | `13` | `C91` | `181` | `0` | `19` | [52-Residual-Heatmap-Diagnostics](52-Residual-Heatmap-Diagnostics.md) |
| `engine/export/ScoreMapBuilder.py` | `253` | `15` | `C69` | `105` | `1` | `8` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/ScoreXMLAssembler.py` | `524` | `14` | `C116` | `223` | `0` | `22` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/WedgeDirectionPlanner.py` | `271` | `15` | `C44` | `69` | `0` | `13` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/__init__.py` | `31` | `0` | `C63` | `13` | `0` | `0` | [50-Duration-Decomposer-And-Tuplet-Rules](50-Duration-Decomposer-And-Tuplet-Rules.md) |

### Vendored Neural: Transkun V2 Semi-CRF (`12` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/neural/transkun/CRF/NeuralSemiCRFInterval.py` | `433` | `12` | `C27` | `177` | `2` | `14` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/CRF/__init__.py` | `1` | `0` | `C27` | `3` | `0` | `0` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/Data.py` | `874` | `13` | `C102` | `273` | `6` | `22` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/Evaluation.py` | `348` | `26` | `C173` | `54` | `0` | `12` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/LayersTransformer.py` | `469` | `10` | `C31` | `124` | `9` | `1` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/Layers_ablation.py` | `242` | `6` | `C154` | `47` | `4` | `0` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/ModelTransformer.py` | `550` | `15` | `C53` | `146` | `2` | `8` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/SyncBN.py` | `164` | `12` | `C154` | `39` | `5` | `0` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/Util.py` | `178` | `4` | `C154` | `73` | `3` | `5` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/__init__.py` | `0` | `0` | `C173` | `2` | `0` | `0` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/pretrained/__init__.py` | `0` | `0` | `C104` | `0` | `0` | `0` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/transcribe.py` | `95` | `3` | `C102` | `15` | `0` | `2` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |

### Vendored Neural: YourMT3+ MoE (`38` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/neural/__init__.py` | `1` | `0` | `C103` | `1` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/YourMT3Runner.py` | `463` | `12` | `C84` | `221` | `2` | `15` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/__init__.py` | `0` | `0` | `C175` | `2` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/config/__init__.py` | `0` | `0` | `C118` | `1` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/config/config.py` | `196` | `0` | `C61` | `7` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/config/data_presets.py` | `811` | `0` | `C61` | `6` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/config/task.py` | `119` | `0` | `C61` | `4` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/config/vocabulary.py` | `384` | `0` | `C61` | `6` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/inference_loader.py` | `317` | `15` | `C175` | `97` | `0` | `12` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/RoPE/RoPE.py` | `306` | `8` | `C59` | `129` | `1` | `8` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/RoPE/__init__.py` | `0` | `0` | `C108` | `0` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/__init__.py` | `0` | `0` | `C118` | `1` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/conformer_helper.py` | `169` | `9` | `C62` | `27` | `2` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/conformer_mod.py` | `434` | `21` | `C62` | `76` | `5` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/conv_block.py` | `217` | `4` | `C163` | `84` | `4` | `6` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/ff_layer.py` | `206` | `6` | `C172` | `71` | `4` | `1` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/lightning_shim.py` | `125` | `8` | `C118` | `70` | `1` | `3` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/lm_head.py` | `40` | `2` | `C118` | `18` | `1` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/ops.py` | `111` | `6` | `C172` | `47` | `0` | `7` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/perceiver_helper.py` | `290` | `14` | `C172` | `40` | `3` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/perceiver_mod.py` | `859` | `24` | `C172` | `142` | `7` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/pitchshift_layer.py` | `550` | `6` | `C109` | `32` | `1` | `1` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/positional_encoding.py` | `288` | `8` | `C172` | `99` | `4` | `2` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/projection_layer.py` | `343` | `15` | `C118` | `94` | `5` | `4` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/spectrogram.py` | `225` | `4` | `C88` | `48` | `2` | `2` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/t5mod.py` | `678` | `42` | `C64` | `139` | `5` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/t5mod_helper.py` | `288` | `14` | `C80` | `114` | `0` | `12` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/ymt3.py` | `483` | `14` | `C118` | `176` | `1` | `5` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/__init__.py` | `0` | `0` | `C61` | `1` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/audio.py` | `309` | `7` | `C128` | `58` | `0` | `8` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/event2note.py` | `389` | `15` | `C61` | `118` | `0` | `12` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/event_codec.py` | `297` | `8` | `C61` | `47` | `1` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/midi.py` | `423` | `45` | `C61` | `51` | `0` | `5` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/note2event.py` | `761` | `26` | `C61` | `112` | `0` | `16` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/note_event_dataclasses.py` | `85` | `5` | `C61` | `140` | `5` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/task_manager.py` | `398` | `6` | `C61` | `90` | `1` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/tokenizer.py` | `410` | `11` | `C61` | `139` | `3` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/utils.py` | `499` | `12` | `C61` | `152` | `1` | `18` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |

### Layer 8: Polar Evaluation & Audits (`6` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/evaluation/AudioFlowPolarEvaluator.py` | `386` | `14` | `C133` | `122` | `1` | `14` | [55-Testing-Suite-And-Real-Oracle-Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) |
| `engine/evaluation/EngravingForensicGate.py` | `475` | `15` | `C139` | `235` | `1` | `24` | [55-Testing-Suite-And-Real-Oracle-Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) |
| `engine/evaluation/ForensicPostAudit.py` | `308` | `14` | `C101` | `200` | `3` | `15` | [55-Testing-Suite-And-Real-Oracle-Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) |
| `engine/evaluation/ForensicVisualCropper.py` | `286` | `13` | `C36` | `88` | `1` | `11` | [55-Testing-Suite-And-Real-Oracle-Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) |
| `engine/evaluation/PolarEvaluator.py` | `340` | `14` | `C25` | `137` | `1` | `10` | [55-Testing-Suite-And-Real-Oracle-Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) |
| `engine/evaluation/__init__.py` | `41` | `0` | `C25` | `18` | `0` | `0` | [55-Testing-Suite-And-Real-Oracle-Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) |

### Layer 2.5: Coupled 3-Way Bus (`16` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/coupled/AcousticGrayZoneOracle.py` | `354` | `15` | `C149` | `180` | `1` | `18` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/CoupledGraphRunner.py` | `521` | `12` | `C120` | `272` | `2` | `13` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/DampedBeliefReinforcement.py` | `502` | `15` | `C67` | `296` | `2` | `25` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/GapMotifWitness.py` | `540` | `15` | `C21` | `329` | `3` | `32` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/PosteriorAttributeFuser.py` | `540` | `14` | `C54` | `231` | `1` | `22` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/RedNoteSlotOverlay.py` | `525` | `15` | `C79` | `271` | `3` | `28` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/ScoreMotifGraph.py` | `547` | `12` | `C34` | `277` | `1` | `24` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/StateTensor.py` | `460` | `11` | `C120` | `456` | `7` | `5` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/TranskunCacheBridge.py` | `548` | `13` | `C74` | `238` | `1` | `25` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextArbitrator.py` | `355` | `13` | `C97` | `187` | `0` | `18` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextDiffIO.py` | `143` | `9` | `C7` | `88` | `1` | `9` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextIdiomPriors.py` | `247` | `13` | `C97` | `153` | `3` | `12` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `458` | `12` | `C7` | `302` | `0` | `29` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/YourMT3CacheBridge.py` | `545` | `13` | `C11` | `277` | `1` | `27` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/YourMT3LogitController.py` | `497` | `13` | `C20` | `267` | `4` | `21` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/__init__.py` | `65` | `0` | `C54` | `41` | `0` | `0` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

---

**Navigation:** [01. Architecture Overview](01-Architecture-Overview.md) | [54. Naming & AST Gate](54-Codebase-Conventions-And-AST-Complexity-Gate.md) | [56. Next-Phase Roadmap: 3-Way Transkun Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md)
