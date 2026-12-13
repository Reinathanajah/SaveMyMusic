# SaveMyMusic Technical Wiki

> Comprehensive 59-page engineering reference for the local CPU-only orchestral and solo piano audio-to-MuseScore 4 (`.mscz`) recovery engine.

SaveMyMusic recovers lost or audio-only MuseScore 4 scores (`.mp4`, `.wav`, `.flac`, `.m4a`, `.ogg`, `.webm`) back into clean, studio-editable **MusicXML 4.0** and native **MuseScore 4 `.mscz`** archives using real local **MuseScore 4 CLI** (`-j` batch rendering + MuseSounds Core) as a closed-loop physical audio oracle.

## Verified Codebase Metrics

| Metric | Value | Standard / Gate |
|---|---|---|
| Engine Python Modules | 100 files across 10 subpackages + root | 100% standalone circular-import-free |
| Total Engine Production LOC | 29,778 LOC | Max 549 LOC/file (strict gate `<= 550`) |
| Max McCabe Cyclomatic Complexity | 15 | Zero violations (strict gate `<= 15`) |
| Naming Convention | Transkun-aligned `PascalCase` modules/classes, `camelCase` APIs | Zero snake_case API drift + `CamelModel` JSON wire compatibility |
| External Network Audio Upload | 0 bytes | Hard `assertZeroAudioEgress` contract on BYOK refiner |

## End-to-End Architecture Flow

```mermaid
flowchart LR
  A["Layer 0: FFmpeg Ingress + Hall RT60 + Codec Profile"] --> B["Layer 1.5: Structure, Beats, Meter & Key"]
  B --> C["Layer 2: CQT-NMF / Transkun V2 / YourMT3+ Frontends"]
  D["Layer 1: MuseScore 4 Oracle + DeTailStore SQLite"] --> C
  C --> E["Layer 3: GlobalController + 2D R-Tree + DP Quantizer"]
  E --> F["Layer 4: Articulation FSM + Sphere Manifold + Dual-Clock Bus"]
  F --> G["Layer 5: Adaptive RopeTree + Stage 3++ vEB Song DNA"]
  G --> H["Layer 6: Optional BYOK Zero-Audio-Egress Symbolic Refiner"]
  H --> I["Layer 7: MusicXML 4.0 Writer + MuseScore 4 .mscz + Heatmap"]
```

## Complete Wiki Index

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
