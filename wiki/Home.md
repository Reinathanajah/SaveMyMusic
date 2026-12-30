# SaveMyMusic Technical Wiki (Purified & Graphify-Observable)

> **Complete, zero-truncation architectural encyclopedia** for SaveMyMusic, synchronized directly against **Graphify AST + Leiden Communities** (`graphify-out/graph.json`) so every module, class, field, public API, internal helper, formula, and dependency edge in the codebase tree is 100% observable.

## Purification & Notation Standard

Every page in this Wiki follows four strict readability and completeness laws:

1. **Complete Graphify Tree Observability**: Every `engine/` module (`217/217`: `167` SaveMyMusic core + `50` vendored Transkun V2 & YourMT3+), class, field (zero truncation), public function, internal helper, Graphify community ID, upstream caller, downstream callee, and verifying test suite is explicitly mapped without overlapping page ownership.
2. **Rendered LaTeX Formulas (`$$ ... $$`)**: Every mathematical objective, acoustic transfer model, DP recurrence, threshold rule, and complexity bound is rendered in display `$$ ... $$` LaTeX.
3. **Consolas / Monospace Variables**: Every identifier, variable, parameter, field, constant, CLI flag, and module path uses inline code formatting (`variableName`).
4. **Bolded Meaningful Concepts**: Core architectural mechanisms, invariants, physical properties, and known failure modes are **bolded** for immediate visual scanning.

## Live Codebase & Graphify Telemetry

- **Verified Commit**: `69ea5b6` (`0` circular imports, `0` silent `except`, `195/195` test files clean imports, `CLI verify == ok`)
- **Core Engine Gate (`167` modules)**: `66,017` LOC (`max LOC = 549 <= 550`, `max McCabe CC = 15 <= 15`)
- **Total `engine/` Footprint (`217` modules incl. `50` vendored Transkun V2 & YourMT3+)**: `80,858` LOC, `267` classes, `2954` top-level functions
- **Graphify Knowledge Graph**: `9,954` AST nodes, `37,290` directed edges, `211` Leiden communities
- **Naming Standard**: Transkun-aligned `PascalCase` modules & classes, `camelCase` functions/methods/fields, `UPPER_SNAKE_CASE` constants, backward-compatible `snake_case` JSON/SQLite via `CamelModel`

## Global Codebase Architecture & Dataflow

```mermaid
flowchart TD
  A["Layer 0: Ingress & Acoustics (FFmpeg, HallReverb, CodecProfile)"] --> B["Layer 1: MuseScore 4 Batch Oracle & DeTailStore"]
  A --> C["Layer 1.5: Structure, Onsets, Tempogram, Beat DP, BarGridSSOT & Key HMM + NeuralKeyPrior"]
  B --> D["Layer 2: CQT-NMF, Transkun V2 + Adapter, PianoHandPrior, YourMT3+ & HotSpectralDB"]
  C --> D
  D --> E["Layer 2.5 + 4: 12-Wave Coupled DAG, StateTensor Z & Dual-Clock Von Neumann Bus + 4-Gate ROB"]
  E --> F["Layer 5: Adaptive RopeTree & Stage 3++ CSR-IVF DNA + Soft Governor 1R"]
  F --> G["Layer 3: GlobalController, ExcitationCurve, 3-Law PAVA Hairpins, SymbolicLexicon & GridSubdivPrior DP"]
  G --> H["Layer 7: HarmonicPitchSpeller, EngravingLayoutPass, MusicXML 4.0 -> MscxLayoutPatcher .mscz"]
  H --> I["Layer 8: Anti-Goodhart E0..E8 Forensic Gate & Applause-Robust 4-Axis AudioFlowPolarEvaluator"]
```

## Top-20 Architectural God Nodes (Live Graphify Centrality)

| Rank | Symbol | Module & Line | Community | Incident Edges | Owning Wiki Page |
|---:|---|---|---|---:|---|
| `1` | `NoteEvent` | `engine/Schema.py` (`L136`) | `Community 122` | `1265` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `2` | `CandidateNoteGraph` | `engine/Schema.py` (`L351`) | `Community 75` | `787` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `3` | `CQTConfig` | `engine/Config.py` (`L209`) | `Community 46` | `468` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `4` | `loadPreset()` | `engine/Config.py` (`L193`) | `Community 98` | `399` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `5` | `InstrumentationPreset` | `engine/Schema.py` (`L56`) | `Community 13` | `395` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `6` | `engine/Schema.py` | `engine/Schema.py` (`L1`) | `Community 159` | `334` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `7` | `Config.py` | `engine/Config.py` (`L1`) | `Community 98` | `229` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `8` | `DeTailStore` | `engine/calibration/DeTailStore.py` (`L45`) | `Community 46` | `194` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `9` | `HallAcousticProfile` | `engine/ingress/HallReverb.py` (`L18`) | `Community 93` | `190` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `10` | `EngineConfig` | `engine/Config.py` (`L416`) | `Community 131` | `167` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `11` | `StateTensor` | `engine/coupled/StateTensor.py` (`L207`) | `Community 121` | `165` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `12` | `InstrumentSpec` | `engine/Schema.py` (`L35`) | `Community 1` | `144` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `13` | `PedalEvent` | `engine/Schema.py` (`L229`) | `Community 30` | `133` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `14` | `HotSpectralDB` | `engine/spectral/HotSpectralDB.py` (`L47`) | `Community 6` | `130` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `15` | `.nBins()` | `engine/Config.py` (`L236`) | `Community 46` | `129` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `16` | `QuantizedSlot` | `engine/Schema.py` (`L283`) | `Community 88` | `124` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `17` | `CoupledGraphRunner.py` | `engine/coupled/CoupledGraphRunner.py` (`L1`) | `Community 131` | `115` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `18` | `TrainTranskunAdapter.py` | `scripts/TrainTranskunAdapter.py` (`L1`) | `Community 47` | `114` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |
| `19` | `OrchestrationPrior` | `engine/ropetree/OrchestrationPrior.py` (`L113`) | `Community 8` | `113` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `20` | `writeMusicxmlScore()` | `engine/export/MusicXMLWriter.py` (`L248`) | `Community 134` | `111` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |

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
- [24. Hot Float32 Multi-Band Spectral DB](24-Hot-Float64-Spectral-DB.md)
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

### Layers 6-7: BYOK (Archived), MusicXML Export & Evaluation

- [48. BYOK Zero-Audio-Egress Contract (Archived)](48-BYOK-Zero-Audio-Egress-Contract.md)
- [49. BYOK Patch Applier & Guardrails (Archived)](49-BYOK-Symbolic-Patch-Applier-And-Guardrails.md)
- [50. Duration Decomposer, Speller & Layout](50-Duration-Decomposer-And-Tuplet-Rules.md)
- [51. Note, Measure, Wedge & Score XML Emitters](51-Note-Measure-And-Score-XML-Emitters.md)
- [52. Residual Heatmap, Forensic Gate & Audio Flow](52-Residual-Heatmap-Diagnostics.md)
- [53. Virtual Acoustic Layer & MS4 Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md)

### Engineering & Roadmap

- [54. Naming Conventions & AST Complexity Gate](54-Codebase-Conventions-And-AST-Complexity-Gate.md)
- [55. Testing Suite & Real-Oracle Verification](55-Testing-Suite-And-Real-Oracle-Verification.md)
- [56. Next-Phase Roadmap: 3-Way Transkun Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md)

### Vendored Neural Architectures

- [57. Vendored Transkun V2 & Semi-CRF Core](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md)
- [58. Vendored YourMT3+ MoE Architecture](58-Vendored-YourMT3-MoE-Architecture.md)

## Complete Observable Codebase Tree (`217` Modules Across `15` Layers)

### Core & Contracts (`10` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/CLI.py` | `494` | `13` | `C160` | `131` | `0` | `13` | [03-CLI-Reference](03-CLI-Reference.md) |
| `engine/Config.py` | `477` | `13` | `C131` | `1982` | `12` | `9` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/Pipeline.py` | `265` | `11` | `C78` | `165` | `0` | `7` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineFrontend.py` | `541` | `15` | `C13` | `310` | `2` | `17` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRMSExport.py` | `523` | `9` | `C50` | `224` | `1` | `12` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/PipelineRefinement.py` | `443` | `14` | `C52` | `230` | `1` | `15` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/Schema.py` | `514` | `9` | `C158` | `3972` | `20` | `1` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/SchemaBase.py` | `225` | `9` | `C159` | `286` | `9` | `5` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/SymbolicCatalog.py` | `338` | `12` | `C15` | `84` | `1` | `9` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/__init__.py` | `3` | `0` | `C71` | `1` | `0` | `0` | [01-Architecture-Overview](01-Architecture-Overview.md) |

### Layer 0: Ingress & Acoustics (`4` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/ingress/CodecProfile.py` | `484` | `13` | `C78` | `242` | `0` | `13` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/ingress/FFmpegLoader.py` | `545` | `15` | `C48` | `409` | `0` | `28` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/ingress/HallReverb.py` | `523` | `13` | `C12` | `506` | `1` | `21` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/ingress/__init__.py` | `55` | `0` | `C78` | `22` | `0` | `0` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |

### Layer 1: Calibration & Oracle (`8` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/calibration/DeTailBasis.py` | `267` | `10` | `C46` | `138` | `1` | `8` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/calibration/DeTailStore.py` | `358` | `11` | `C46` | `496` | `1` | `1` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/calibration/MuseScoreOracle.py` | `478` | `11` | `C178` | `293` | `0` | `14` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/calibration/NeuralVoicePrior.py` | `323` | `15` | `C152` | `137` | `2` | `13` | [12-Voice-Allocator-And-Counterpoint-Splitting](12-Voice-Allocator-And-Counterpoint-Splitting.md) |
| `engine/calibration/OracleProbeXml.py` | `200` | `10` | `C178` | `56` | `0` | `8` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/calibration/OracleTemplates.py` | `432` | `15` | `C178` | `153` | `0` | `14` | [10-Oracle-Templates-And-Shifted-CQT](10-Oracle-Templates-And-Shifted-CQT.md) |
| `engine/calibration/VoiceAllocator.py` | `534` | `13` | `C92` | `301` | `0` | `35` | [12-Voice-Allocator-And-Counterpoint-Splitting](12-Voice-Allocator-And-Counterpoint-Splitting.md) |
| `engine/calibration/__init__.py` | `19` | `0` | `C178` | `9` | `0` | `0` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |

### Layer 1.5: Structure & Meter (`15` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/structure/BarGridSSOT.py` | `464` | `12` | `C171` | `400` | `1` | `22` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/structure/BeatDPTracker.py` | `508` | `14` | `C41` | `183` | `0` | `20` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/structure/BeatTracker.py` | `537` | `14` | `C179` | `349` | `1` | `25` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/structure/ClosingCadenceAligner.py` | `169` | `15` | `C70` | `62` | `0` | `8` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/structure/FormAnalyzer.py` | `520` | `15` | `C75` | `326` | `0` | `33` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/structure/KeyDetector.py` | `513` | `15` | `C109` | `208` | `0` | `19` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/structure/MeterTempo.py` | `295` | `13` | `C109` | `113` | `0` | `12` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |
| `engine/structure/MeterTempoMap.py` | `538` | `14` | `C70` | `287` | `0` | `31` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/structure/MotorTempoClock.py` | `181` | `15` | `C186` | `76` | `0` | `8` | [15-Unbiased-Tempogram-And-Subdivision-Clock](15-Unbiased-Tempogram-And-Subdivision-Clock.md) |
| `engine/structure/NeuralKeyPrior.py` | `281` | `12` | `C138` | `96` | `2` | `9` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |
| `engine/structure/OnsetEnvelopes.py` | `536` | `14` | `C28` | `256` | `0` | `28` | [14-Hybrid-Onset-Envelopes-And-Macro-Regimes](14-Hybrid-Onset-Envelopes-And-Macro-Regimes.md) |
| `engine/structure/PickupAndCadenzaHelpers.py` | `226` | `13` | `C41` | `93` | `0` | `14` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/structure/SilenceSegmenter.py` | `320` | `11` | `C56` | `102` | `0` | `13` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |
| `engine/structure/TempogramViterbi.py` | `547` | `15` | `C186` | `211` | `0` | `23` | [15-Unbiased-Tempogram-And-Subdivision-Clock](15-Unbiased-Tempogram-And-Subdivision-Clock.md) |
| `engine/structure/__init__.py` | `161` | `11` | `C33` | `85` | `0` | `4` | [13-Silence-Segmentation-And-Meter-Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) |

### Layer 2: Spectral & Neural (`19` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/spectral/AcousticBleedAndEchoSanitizer.py` | `467` | `15` | `C39` | `180` | `1` | `22` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/spectral/CQTNMF.py` | `306` | `13` | `C94` | `237` | `0` | `12` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/spectral/DamperOffsetRefiner.py` | `179` | `15` | `C199` | `51` | `0` | `7` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/spectral/DualBandInterpolator.py` | `493` | `15` | `C79` | `167` | `1` | `21` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/spectral/EigenModels.py` | `212` | `8` | `C87` | `123` | `5` | `3` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/spectral/EigenNewton.py` | `535` | `15` | `C215` | `349` | `1` | `25` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/spectral/GaussNewtonSolver.py` | `434` | `14` | `C10` | `197` | `0` | `18` | [25-Continuous-Gauss-Newton-Optimizer](25-Continuous-Gauss-Newton-Optimizer.md) |
| `engine/spectral/HandAnatomyCosts.py` | `275` | `15` | `C38` | `131` | `0` | `19` | [21-Piano-Hand-Splitter-Viterbi-DP](21-Piano-Hand-Splitter-Viterbi-DP.md) |
| `engine/spectral/HotSpectralDB.py` | `515` | `13` | `C18` | `354` | `1` | `10` | [24-Hot-Float64-Spectral-DB](24-Hot-Float64-Spectral-DB.md) |
| `engine/spectral/MIDISeed.py` | `468` | `13` | `C90` | `174` | `1` | `21` | [23-MIDI-Seed-Fusion](23-MIDI-Seed-Fusion.md) |
| `engine/spectral/NMFActivationDecoder.py` | `267` | `14` | `C94` | `116` | `0` | `12` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |
| `engine/spectral/NeuralHandPrior.py` | `425` | `13` | `C82` | `137` | `2` | `13` | [21-Piano-Hand-Splitter-Viterbi-DP](21-Piano-Hand-Splitter-Viterbi-DP.md) |
| `engine/spectral/NeuralOrchestra.py` | `320` | `15` | `C9` | `170` | `1` | `12` | [22-Neural-Orchestra-YourMT3-Frontend](22-Neural-Orchestra-YourMT3-Frontend.md) |
| `engine/spectral/NeuralOrchestraRouting.py` | `449` | `14` | `C1` | `179` | `0` | `21` | [22-Neural-Orchestra-YourMT3-Frontend](22-Neural-Orchestra-YourMT3-Frontend.md) |
| `engine/spectral/NeuralPiano.py` | `442` | `13` | `C174` | `405` | `2` | `24` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |
| `engine/spectral/PedalCleaner.py` | `373` | `14` | `C143` | `162` | `0` | `18` | [26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) |
| `engine/spectral/PianoHandSplitter.py` | `542` | `15` | `C44` | `276` | `0` | `32` | [21-Piano-Hand-Splitter-Viterbi-DP](21-Piano-Hand-Splitter-Viterbi-DP.md) |
| `engine/spectral/TranskunAdapter.py` | `350` | `14` | `C62` | `168` | `2` | `17` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |
| `engine/spectral/__init__.py` | `34` | `2` | `C7` | `12` | `0` | `2` | [19-Phase-Invariant-CQT-And-Supervised-NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) |

### Layer 3: Conductor & Engraving (`27` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/conductor/BeamingRules.py` | `291` | `14` | `C65` | `117` | `1` | `12` | [30-Standard-Meter-Beaming-Rules](30-Standard-Meter-Beaming-Rules.md) |
| `engine/conductor/CadenzaAndGraceHelpers.py` | `447` | `14` | `C59` | `162` | `0` | `28` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/conductor/ChordClusterMerger.py` | `304` | `13` | `C4` | `135` | `0` | `15` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/ChordClusterSSOT.py` | `324` | `12` | `C23` | `210` | `0` | `21` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/ChordSlotHelpers.py` | `518` | `14` | `C4` | `218` | `0` | `21` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/ConductorPass.py` | `548` | `14` | `C17` | `260` | `2` | `22` | [31-Conductor-2D-RTree-And-Circle2-Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) |
| `engine/conductor/ExcitationCurve.py` | `444` | `15` | `C30` | `185` | `0` | `21` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/conductor/GlobalController.py` | `464` | `15` | `C119` | `260` | `1` | `13` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/conductor/GridGateRules.py` | `407` | `15` | `C157` | `197` | `0` | `29` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |
| `engine/conductor/GridViterbiDP.py` | `530` | `15` | `C157` | `259` | `0` | `23` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |
| `engine/conductor/HairpinPlaSolver.py` | `518` | `14` | `C24` | `152` | `1` | `21` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/conductor/NeuralGridPrior.py` | `332` | `14` | `C120` | `124` | `2` | `12` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |
| `engine/conductor/NeuralOrnamentPrior.py` | `321` | `13` | `C155` | `151` | `2` | `15` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/conductor/OrnamentPromoter.py` | `547` | `14` | `C110` | `281` | `0` | `37` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/conductor/PopulisConsensus.py` | `530` | `15` | `C43` | `246` | `1` | `26` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/conductor/RMSGainCalibrator.py` | `353` | `15` | `C114` | `148` | `0` | `14` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/conductor/RTree2D.py` | `305` | `11` | `C17` | `168` | `4` | `2` | [31-Conductor-2D-RTree-And-Circle2-Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md) |
| `engine/conductor/RhythmQuantizer.py` | `537` | `14` | `C40` | `307` | `1` | `23` | [28-Rhythm-Quantizer-And-Tie-Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md) |
| `engine/conductor/RmsEnvelopeMetrics.py` | `215` | `15` | `C114` | `113` | `1` | `10` | [34-Populis-Consensus-And-RMS-Gain-Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md) |
| `engine/conductor/RoutingPolicy.py` | `445` | `12` | `C66` | `197` | `1` | `17` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/conductor/SphereHairpinBuilder.py` | `546` | `15` | `C24` | `253` | `0` | `30` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/conductor/SymbolicLexicon.py` | `502` | `15` | `C15` | `211` | `2` | `20` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/conductor/TempoWaveSmoother.py` | `497` | `15` | `C114` | `241` | `0` | `23` | [33-Tempo-Wave-Smoother-And-Sphere-Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) |
| `engine/conductor/VoiceSlotCleaner.py` | `455` | `15` | `C124` | `171` | `0` | `19` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/VoiceSlotFillHelpers.py` | `265` | `12` | `C124` | `94` | `0` | `15` | [29-Voice-Slot-Cleaner-And-Chord-Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) |
| `engine/conductor/VoicingVelocityShaper.py` | `185` | `15` | `C119` | `90` | `0` | `9` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/conductor/__init__.py` | `49` | `0` | `C17` | `22` | `0` | `0` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |

### Layer 4: Synthesis & Dual-Clock Bus (`16` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/synthesis/ArticulationFSM.py` | `527` | `15` | `C122` | `293` | `0` | `32` | [35-Articulation-FSM-Lookahead](35-Articulation-FSM-Lookahead.md) |
| `engine/synthesis/BusDiscreteRefiner.py` | `490` | `14` | `C49` | `270` | `1` | `18` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/synthesis/BusFeatureExtract.py` | `377` | `14` | `C197` | `161` | `0` | `11` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusGramSolver.py` | `218` | `11` | `C31` | `86` | `0` | `7` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusInnerSolver.py` | `370` | `15` | `C31` | `207` | `0` | `11` | [39-Bus-Inner-Krasnoselskii-Mann-Solver](39-Bus-Inner-Krasnoselskii-Mann-Solver.md) |
| `engine/synthesis/BusMissingNoteRecovery.py` | `478` | `14` | `C34` | `199` | `0` | `19` | [40-Bus-Discrete-Refiner-And-Missing-Note-Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) |
| `engine/synthesis/BusModels.py` | `546` | `9` | `C11` | `383` | `9` | `6` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/BusOuterLoop.py` | `541` | `14` | `C6` | `335` | `0` | `24` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/BusPhysics.py` | `500` | `13` | `C31` | `392` | `0` | `24` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/BusRobGate.py` | `532` | `12` | `C111` | `279` | `0` | `23` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/DualClockBus.py` | `61` | `3` | `C26` | `12` | `0` | `2` | [38-Dual-Clock-Bus-Architecture-And-Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) |
| `engine/synthesis/DynamicMixerSolver.py` | `527` | `15` | `C96` | `283` | `0` | `24` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/synthesis/PhraseDynamics.py` | `339` | `14` | `C3` | `152` | `0` | `18` | [36-Phrase-Timbre-Dynamics-And-LSQ-Mixer](36-Phrase-Timbre-Dynamics-And-LSQ-Mixer.md) |
| `engine/synthesis/ResidualEvaluator.py` | `505` | `15` | `C78` | `233` | `0` | `18` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/synthesis/SphereManifold.py` | `541` | `15` | `C112` | `236` | `3` | `15` | [37-Sphere-Emotional-Manifold](37-Sphere-Emotional-Manifold.md) |
| `engine/synthesis/__init__.py` | `45` | `2` | `C26` | `8` | `0` | `2` | [35-Articulation-FSM-Lookahead](35-Articulation-FSM-Lookahead.md) |

### Layer 5A: Adaptive RopeTree (`6` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/ropetree/HybridRefiner.py` | `522` | `13` | `C19` | `334` | `1` | `24` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/ropetree/OrchestrationPrior.py` | `540` | `15` | `C8` | `353` | `1` | `9` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/ropetree/RopeCoordinator.py` | `485` | `14` | `C19` | `242` | `0` | `18` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/ropetree/RopeTree.py` | `472` | `13` | `C19` | `244` | `2` | `6` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/ropetree/SliceCandidateProposer.py` | `301` | `13` | `C57` | `148` | `0` | `15` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |
| `engine/ropetree/__init__.py` | `21` | `0` | `C19` | `13` | `0` | `0` | [42-RopeTree-Data-Structure-And-Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) |

### Layer 5B: Stage 3++ vEB DNA (`21` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/dna/BarNodeMatrix.py` | `530` | `12` | `C55` | `285` | `1` | `27` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/BarPacker.py` | `492` | `13` | `C171` | `252` | `0` | `18` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/BarPackerFeatures.py` | `511` | `13` | `C60` | `200` | `0` | `24` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/Benchmark.py` | `411` | `13` | `C45` | `211` | `2` | `19` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/BitstringCodec.py` | `273` | `9` | `C83` | `158` | `0` | `12` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/dna/CSRIndex.py` | `474` | `13` | `C95` | `261` | `1` | `9` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/CSRIndexIO.py` | `222` | `14` | `C95` | `77` | `0` | `9` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/CorpusBuilder.py` | `549` | `10` | `C141` | `304` | `0` | `23` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/CorpusCatalog.py` | `347` | `12` | `C127` | `142` | `2` | `13` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/DNABridge.py` | `459` | `13` | `C16` | `274` | `1` | `29` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/DNASolver.py` | `548` | `15` | `C0` | `367` | `4` | `22` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/ExternalFetcher.py` | `538` | `12` | `C86` | `310` | `0` | `30` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/InstrumentTaxonomy.py` | `547` | `15` | `C26` | `227` | `3` | `18` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/LaplaceShard.py` | `547` | `14` | `C5` | `193` | `0` | `20` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/NeuralDnaHeads.py` | `267` | `9` | `C55` | `162` | `1` | `15` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/Schema.py` | `358` | `8` | `C83` | `347` | `5` | `2` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/dna/ScoreParsers.py` | `529` | `14` | `C85` | `282` | `0` | `32` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/ScorePartRouting.py` | `374` | `13` | `C117` | `173` | `0` | `20` | [47-External-Corpus-Builder-And-Score-Parsers](47-External-Corpus-Builder-And-Score-Parsers.md) |
| `engine/dna/VEBTree.py` | `231` | `15` | `C55` | `128` | `2` | `3` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/dna/VEBUniverse.py` | `542` | `14` | `C0` | `336` | `3` | `7` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/__init__.py` | `190` | `2` | `C26` | `76` | `0` | `2` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |

### Layer 7: MusicXML & MS4 Export (`18` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/export/AcousticLayer.py` | `330` | `13` | `C101` | `140` | `2` | `11` | [53-Virtual-Acoustic-Layer-And-MuseScore-Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) |
| `engine/export/DirectionXMLBuilder.py` | `267` | `13` | `C123` | `102` | `0` | `16` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/DurationDecomposer.py` | `474` | `14` | `C115` | `157` | `0` | `24` | [50-Duration-Decomposer-And-Tuplet-Rules](50-Duration-Decomposer-And-Tuplet-Rules.md) |
| `engine/export/EngravingLayoutPass.py` | `542` | `13` | `C140` | `264` | `0` | `39` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/ExportDirectionMaps.py` | `494` | `14` | `C69` | `213` | `0` | `22` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/HarmonicPitchSpeller.py` | `299` | `15` | `C146` | `98` | `0` | `15` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/MeasureXMLEmitter.py` | `540` | `13` | `C2` | `273` | `1` | `25` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/MscxLayoutPatcher.py` | `395` | `15` | `C145` | `166` | `0` | `24` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/MuseScoreAdapter.py` | `531` | `15` | `C106` | `207` | `1` | `21` | [53-Virtual-Acoustic-Layer-And-MuseScore-Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) |
| `engine/export/MusicXMLWriter.py` | `429` | `15` | `C134` | `368` | `1` | `18` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/NoteXMLBuilder.py` | `339` | `15` | `C123` | `130` | `0` | `17` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/OctaveShiftPlanner.py` | `239` | `11` | `C69` | `81` | `0` | `12` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/OrnamentXMLBuilder.py` | `498` | `15` | `C144` | `165` | `0` | `21` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/ResidualHeatmap.py` | `533` | `13` | `C61` | `181` | `0` | `19` | [52-Residual-Heatmap-Diagnostics](52-Residual-Heatmap-Diagnostics.md) |
| `engine/export/ScoreMapBuilder.py` | `268` | `13` | `C69` | `118` | `1` | `9` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/ScoreXMLAssembler.py` | `549` | `14` | `C116` | `257` | `0` | `25` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/WedgeDirectionPlanner.py` | `342` | `15` | `C192` | `103` | `0` | `18` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/export/__init__.py` | `31` | `0` | `C134` | `13` | `0` | `0` | [50-Duration-Decomposer-And-Tuplet-Rules](50-Duration-Decomposer-And-Tuplet-Rules.md) |

### Vendored Neural: Transkun V2 Semi-CRF (`12` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/neural/transkun/CRF/NeuralSemiCRFInterval.py` | `433` | `12` | `C27` | `179` | `2` | `14` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/CRF/__init__.py` | `1` | `0` | `C27` | `3` | `0` | `0` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/Data.py` | `874` | `13` | `C102` | `288` | `6` | `22` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/Evaluation.py` | `348` | `26` | `C53` | `54` | `0` | `12` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/LayersTransformer.py` | `473` | `10` | `C91` | `128` | `9` | `1` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/Layers_ablation.py` | `242` | `6` | `C58` | `47` | `4` | `0` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/ModelTransformer.py` | `550` | `15` | `C53` | `151` | `2` | `8` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/SyncBN.py` | `164` | `12` | `C58` | `39` | `5` | `0` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/Util.py` | `178` | `4` | `C58` | `73` | `3` | `5` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/__init__.py` | `0` | `0` | `C53` | `2` | `0` | `0` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/pretrained/__init__.py` | `0` | `0` | `C104` | `0` | `0` | `0` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/transcribe.py` | `95` | `3` | `C58` | `15` | `0` | `2` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |

### Vendored Neural: YourMT3+ MoE (`38` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/neural/__init__.py` | `1` | `0` | `C103` | `1` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/YourMT3Runner.py` | `473` | `12` | `C84` | `219` | `2` | `15` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/__init__.py` | `0` | `0` | `C7` | `2` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/config/__init__.py` | `0` | `0` | `C37` | `1` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/config/config.py` | `196` | `0` | `C150` | `7` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/config/data_presets.py` | `811` | `0` | `C68` | `6` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/config/task.py` | `119` | `0` | `C22` | `4` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/config/vocabulary.py` | `384` | `0` | `C68` | `6` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/inference_loader.py` | `317` | `15` | `C118` | `96` | `0` | `12` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/RoPE/RoPE.py` | `305` | `8` | `C129` | `128` | `1` | `8` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/RoPE/__init__.py` | `0` | `0` | `C108` | `0` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/__init__.py` | `0` | `0` | `C37` | `1` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/conformer_helper.py` | `169` | `9` | `C29` | `27` | `2` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/conformer_mod.py` | `434` | `21` | `C29` | `76` | `5` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/conv_block.py` | `217` | `4` | `C165` | `84` | `4` | `6` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/ff_layer.py` | `206` | `6` | `C190` | `71` | `4` | `1` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/lightning_shim.py` | `125` | `8` | `C63` | `70` | `1` | `3` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/lm_head.py` | `40` | `2` | `C165` | `18` | `1` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/ops.py` | `111` | `6` | `C100` | `47` | `0` | `7` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/perceiver_helper.py` | `290` | `14` | `C154` | `40` | `3` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/perceiver_mod.py` | `859` | `24` | `C154` | `142` | `7` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/pitchshift_layer.py` | `550` | `6` | `C180` | `32` | `1` | `1` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/positional_encoding.py` | `288` | `8` | `C183` | `99` | `4` | `2` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/projection_layer.py` | `343` | `15` | `C37` | `94` | `5` | `4` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/spectrogram.py` | `225` | `4` | `C150` | `48` | `2` | `2` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/t5mod.py` | `678` | `42` | `C64` | `139` | `5` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/t5mod_helper.py` | `288` | `14` | `C80` | `114` | `0` | `12` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/model/ymt3.py` | `483` | `14` | `C165` | `176` | `1` | `5` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/__init__.py` | `0` | `0` | `C76` | `1` | `0` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/audio.py` | `309` | `7` | `C89` | `58` | `0` | `8` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/event2note.py` | `389` | `15` | `C76` | `118` | `0` | `12` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/event_codec.py` | `297` | `8` | `C22` | `47` | `1` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/midi.py` | `423` | `45` | `C68` | `51` | `0` | `5` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/note2event.py` | `761` | `26` | `C133` | `112` | `0` | `16` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/note_event_dataclasses.py` | `85` | `5` | `C76` | `140` | `5` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/task_manager.py` | `398` | `6` | `C22` | `90` | `1` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/tokenizer.py` | `410` | `11` | `C22` | `139` | `3` | `0` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/utils/utils.py` | `499` | `12` | `C68` | `151` | `1` | `18` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |

### Layer 8: Polar Evaluation & Audits (`6` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/evaluation/AudioFlowPolarEvaluator.py` | `547` | `13` | `C139` | `172` | `1` | `21` | [55-Testing-Suite-And-Real-Oracle-Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) |
| `engine/evaluation/EngravingForensicGate.py` | `538` | `15` | `C130` | `286` | `2` | `28` | [55-Testing-Suite-And-Real-Oracle-Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) |
| `engine/evaluation/ForensicPostAudit.py` | `308` | `14` | `C130` | `189` | `3` | `15` | [55-Testing-Suite-And-Real-Oracle-Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) |
| `engine/evaluation/ForensicVisualCropper.py` | `286` | `13` | `C128` | `89` | `1` | `11` | [55-Testing-Suite-And-Real-Oracle-Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) |
| `engine/evaluation/PolarEvaluator.py` | `340` | `14` | `C32` | `137` | `1` | `10` | [55-Testing-Suite-And-Real-Oracle-Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) |
| `engine/evaluation/__init__.py` | `41` | `0` | `C32` | `19` | `0` | `0` | [55-Testing-Suite-And-Real-Oracle-Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) |

### Layer 2.5: Coupled 3-Way Bus (`17` modules)

| Module | LOC | Max CC | Community | Edges | Classes | Functions | Owning Wiki Page |
|---|---:|---:|---|---:|---:|---:|---|
| `engine/coupled/AcousticGrayZoneOracle.py` | `349` | `15` | `C149` | `189` | `1` | `18` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/CoupledGraphRunner.py` | `542` | `12` | `C131` | `348` | `2` | `18` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/DampedBeliefReinforcement.py` | `530` | `15` | `C67` | `318` | `2` | `26` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/DomainFusionContract.py` | `236` | `14` | `C7` | `142` | `0` | `14` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/GapMotifWitness.py` | `540` | `15` | `C21` | `333` | `3` | `32` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/PosteriorAttributeFuser.py` | `526` | `15` | `C54` | `243` | `1` | `23` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/RedNoteSlotOverlay.py` | `525` | `15` | `C88` | `271` | `3` | `28` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/ScoreMotifGraph.py` | `547` | `12` | `C151` | `277` | `1` | `24` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/StateTensor.py` | `480` | `13` | `C164` | `509` | `7` | `5` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/TranskunCacheBridge.py` | `549` | `13` | `C74` | `243` | `1` | `25` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextArbitrator.py` | `353` | `13` | `C97` | `193` | `0` | `18` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextDiffIO.py` | `143` | `9` | `C166` | `88` | `1` | `9` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextIdiomPriors.py` | `247` | `13` | `C97` | `153` | `3` | `12` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/UrtextTrackBuilder.py` | `504` | `12` | `C166` | `329` | `0` | `33` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/YourMT3CacheBridge.py` | `545` | `13` | `C35` | `277` | `1` | `27` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/YourMT3LogitController.py` | `497` | `13` | `C135` | `267` | `4` | `21` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/__init__.py` | `65` | `0` | `C74` | `41` | `0` | `0` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

---

**Navigation:** [01. Architecture Overview](01-Architecture-Overview.md) | [54. Naming & AST Gate](54-Codebase-Conventions-And-AST-Complexity-Gate.md) | [56. Next-Phase Roadmap: 3-Way Transkun Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md)
