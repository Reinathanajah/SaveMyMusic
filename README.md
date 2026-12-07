<div align="center">
  <img src="assets/savemymusic_banner.png" width="880" alt="SaveMyMusic Logo and Stack" />

  # SaveMyMusic

  CPU-only reverse-engineering pipeline to recover lost MuseScore 4 orchestral `.mscz` scores from YouTube `.mp4` / `.wav` audio renders.
</div>

SaveMyMusic pairs **MuseScore 4 CLI** as a closed-loop audio oracle with a C++20 **Adaptive Rope-Tree**, a deterministic **rhythmic engraving quantizer**, and a stateless **Cloudflare Workers BYOK** router for symbolic orchestration refinement.

## Stack

- **MuseScore 4 CLI**: headless slice rendering (`-o slice.wav`), Layer 0 timbre calibration, and native `.mscx`/`.mscz` target.
- **Python 3.11+**: pipeline orchestration (`librosa`, `music21`, `lightgbm`), rhythmic quantizer, and `.mscx` XML serializer.
- **C++20 (`pybind11`)**: multi-resolution CQT, Supervised NMF, Adaptive Rope-Tree, and 2D `(time, instrument)` R-Tree on CPU.
- **FFmpeg**: `.mp4` to 44.1/48 kHz PCM `.wav` decoding, stream probing, and time slicing.
- **NumPy / SciPy**: CQT magnitude spectra, spectral centroid analysis, chromagram key finding, and regularized least-squares mixer solve.
- **PyTorch / ONNX Runtime**: optional 1-shot pretrained AMT proposal (`YourMT3+`) and CPU-quantized beat/downbeat tracking.
- **SQLite**: local Layer 0 "de-tail" spectral templates, slice residuals, and calibration cache.
- **FastAPI**: local job bridge, per-bar residual heatmap API, and symbolic BYOK client.
- **Cloudflare Workers (BYOK)**: stateless HTTPS gateway routing compact symbolic JSON (never raw audio) to user-supplied OpenAI, Gemini, or Anthropic API keys.

## Pipeline Overview

![SaveMyMusic end-to-end CPU pipeline schematic](assets/diagrams/fig_pipeline_overview.png)

*End-to-end architecture: `core_cpp/` and `engine/` execute phase-invariant transcription, adaptive Rope-Tree tutti refinement, closed-loop MuseScore 4 verification, 2D R-Tree conducting, stateless BYOK symbolic patching, and native `.mscz` export with per-bar residual diagnostics.*

## Architecture by Layer

### Layer Pre-1: Ingress, Structure, Tempo, Meter & Key

![Layer Pre-1 structure, tempo, meter, and key schematic](assets/diagrams/fig_layer_pre1.png)

*`ffmpeg_loader.py` decodes `.mp4`/`.wav` to 44.1/48 kHz PCM; `silence_segmenter.py` splits movements at pauses `>= 1.5s` and `<= -50 dBFS`; `meter_tempo.py` tracks sweetspot BPM and generates 1-beat-hop overlapping windows (e.g., `1/4-4/4`, `2/4-5/4`, `3/4-6/4` in `3/4`); `key_detector.py` estimates per-segment key signatures into `StructureMap`.*

### Layer 0: MuseScore 4 De-Tail Instrument Calibration

![Layer 0 MuseScore 4 de-tail calibration schematic](assets/diagrams/fig_layer_0.png)

*`musescore_oracle.py` renders headless MuseScore 4 calibration probes across instrument, pitch, dynamic (`pp..ff`), and articulation; `detail_store.py` caches attack transients, harmonic ratios `H1..H10`, release "de-tail" decays, and spectral centroids in `data/calibration.sqlite`. Simultaneous identical de-tail matches map to Voice 1 / Voice 2 on the same staff.*

### Layer 1: Phase-Invariant Multi-Resolution Spectral Proposal

![Layer 1 phase-invariant spectral proposal schematic](assets/diagrams/fig_layer_1.png)

*`cqt_engine.hpp` computes phase-invariant CQT/STFT magnitude spectra `V`; `nmf_solver.hpp` solves supervised NMF (`V ≈ W H`) against fixed Layer 0 basis `W` using bottom-up low-register anchoring and top-down peeling; `amt_proposal.py` and `spectral_driver.py` optionally fuse 1-shot `YourMT3+` MIDI/JSON proposals into `CandidateNoteGraph`.*

### Layer 2: Adaptive Rope-Tree & CPU Orchestration Prior

![Layer 2 adaptive Rope-Tree and CPU orchestration prior schematic](assets/diagrams/fig_layer_2.png)

*`prior_trainer.py` trains a lightweight CPU HMM/LightGBM prior (`orchestration_prior.bin`) on open MusicXML/MIDI orchestral corpora; `rope_coordinator.py` scores local tutti density to contract depth on solo passages or expand family depth, high-resolution CQT, and beam search on dense tutti inside `rope_tree.hpp`, emitting an `O(log N)` queue of 2-4 bar dirty slices.*

### Layer 3: Closed-Loop Synthesis, Dynamics, Articulation & Mixer

![Layer 3 closed-loop MuseScore 4 synthesis, dynamics, and articulation schematic](assets/diagrams/fig_layer_3.png)

*`dynamic_mixer_solver.py` resolves musical dynamics (`ff..pp`) via spectral centroid timbre before solving global regularized least-squares mixer gains (bypassing mixer overrides when dynamic groups already match target loudness); `articulation_fsm.py` uses 1-step look-ahead (`D_i/IOI <= 0.5` staccato, `~1.0` legato slur, `<= 80 ms` appoggiatura) and Voice 1/2 assignment; `residual_evaluator.py` renders only dirty slices in MuseScore 4 CLI and loops back to Layer 2 until convergence.*

### Layer 4: Conductor 2D R-Tree & Rhythmic Engraving Quantizer

![Layer 4 conductor 2D R-Tree and rhythmic engraving quantizer schematic](assets/diagrams/fig_layer_4.png)

*`conductor_rtree.hpp` and `conductor_pass.py` run a dual-circle 2D `(time, instrument)` R-Tree to consolidate `<HairPin>` crescendo/diminuendo spans, `rit.`/`accel.` tempo curves, and same-family dynamic promotion; `rhythm_quantizer.py` and `beaming_rules.py` apply deterministic DP grid quantization (`1/16`, `1/12`, `1/32`), barline tie splitting, and standard meter beaming.*

### Layer 5: Local FastAPI Bridge & Stateless Edge BYOK Musicologist

![Layer 5 local FastAPI bridge and stateless Cloudflare Workers BYOK schematic](assets/diagrams/fig_layer_5.png)

*`bridge_api/` strips all audio and forwards only compact symbolic JSON plus flagged high-residual bars over HTTPS with `X-Provider-Key`; `edge_byok/src/index.ts` enforces schema validation, token limits, and in-memory-only key forwarding through `prompts.ts` to OpenAI, Gemini, or Anthropic adapters for playability checks, masked-tutti inpainting, and expression markings.*

### Layer 6: Native MuseScore 4 Export & Residual Heatmap

![Layer 6 native MuseScore 4 export and residual heatmap schematic](assets/diagrams/fig_layer_6.png)

*`mscx_writer.py` serializes the final multi-staff score into MuseScore 4 `.mscx` XML + `META-INF/container.xml`, builds `recovered_score.mscz`, and runs a headless MuseScore 4 CLI open/render check; `residual_heatmap.py` exports per-measure CQT residual and confidence diagnostics to `residual_heatmap.html`.*

> **Accuracy note:** YouTube lossy compression (`~128-160 kbps` Opus/AAC) masks quiet inner voices under `ff` tutti. Automated recovery targets ~85-95% on solo/chamber lines and ~75-85% on dense tutti; `residual_heatmap.html` pinpoints remaining ambiguous bars so the composer finishes 100% fidelity in MuseScore 4.

## Implementation Roadmap

```mermaid
gantt
  title SaveMyMusic Implementation Roadmap
  dateFormat X
  axisFormat ·
  todayMarker off

  section Core Pipeline
  FFmpeg Ingress & Layer Pre-1 (Segments, Meter, Key)   :p1, 0, 2
  Layer 0 MuseScore 4 Calibration & SQLite Store        :p2, after p1, 2s
  Layer 1 C++20 CQT / Supervised NMF & AMT Fusion       :p3, after p2, 2s
  Deterministic Rhythm Quantizer & .mscz Exporter       :p4, after p3, 2s

  section Rope-Tree
  C++20 Adaptive Rope-Tree (pybind11)                   :r1, after p4, 3s
  MuseScore 4 Slice Renderer & CQT Residual Loop        :r2, after r1, 2s
  Timbre Dynamic vs Least-Squares Mixer Solver          :r3, after r2, 2s

  section Conductor
  CPU Symbolic Orchestration Prior (HMM / LightGBM)     :c1, after r1, 3s
  Look-Ahead Articulation FSM & Voice 1/2 Separation    :c2, after r3, 2s
  2D R-Tree Conductor (Hairpins, Tempo, Family Promo)   :c3, after c2, 2s

  section Edge & Verify
  Cloudflare Workers Stateless BYOK Gateway             :e1, after c3, 2s
  FastAPI Local Bridge & Residual Heatmap Viewer        :e2, after e1, 2s
  Full-Orchestra Recovery Benchmark on 2 Lost Scores    :e3, after e2, 2s
```

## Repository Blueprint

```text
SaveMyMusic/
├── README.md
├── .gitignore
├── pyproject.toml
├── CMakeLists.txt
├── assets/
│   ├── logo_savemymusic.png
│   ├── savemymusic_banner.png
│   └── diagrams/
│       ├── fig_pipeline_overview.png   # End-to-end CPU pipeline schematic
│       ├── fig_layer_pre1.png          # Layer Pre-1: Ingress, structure, meter & key
│       ├── fig_layer_0.png             # Layer 0: MuseScore 4 de-tail calibration
│       ├── fig_layer_1.png             # Layer 1: Phase-invariant CQT + NMF + AMT
│       ├── fig_layer_2.png             # Layer 2: Adaptive Rope-Tree & CPU prior
│       ├── fig_layer_3.png             # Layer 3: Closed-loop MS4 synthesis & residual
│       ├── fig_layer_4.png             # Layer 4: 2D R-Tree conductor & quantizer
│       ├── fig_layer_5.png             # Layer 5: Local FastAPI bridge & Edge BYOK
│       └── fig_layer_6.png             # Layer 6: Native .mscz export & heatmap
├── core_cpp/
│   ├── include/
│   │   ├── cqt_engine.hpp              # Multi-resolution CQT & STFT magnitude spectra
│   │   ├── nmf_solver.hpp              # Supervised NMF against Layer 0 spectral basis W
│   │   ├── rope_tree.hpp               # Adaptive breadth/depth Rope-Tree (O(log N) slices)
│   │   └── conductor_rtree.hpp         # Dual-circle 2D (time, instrument) R-Tree
│   └── src/
│       ├── cqt_engine.cpp
│       ├── nmf_solver.cpp
│       ├── rope_tree.cpp
│       ├── conductor_rtree.cpp
│       └── bindings.cpp                # pybind11 extension module (_smm_core)
├── engine/
│   ├── __init__.py
│   ├── cli.py                          # CLI entrypoint (calibrate, train-prior, recover, verify)
│   ├── config.py                       # MS4/FFmpeg paths, CPU threads, convergence thresholds
│   ├── schema.py                       # Shared IR dataclasses (StructureMap, RopeSlice, ResidualBar)
│   ├── ingress/
│   │   └── ffmpeg_loader.py            # MP4/WAV probe, PCM decode, and time-slice extraction
│   ├── pre1_structure/
│   │   ├── silence_segmenter.py        # Long-pause (>= 1.5s, <= -50 dBFS) movement/theme split
│   │   ├── meter_tempo.py              # ONNX beat/downbeat tracker & 1-beat-hop overlap windows
│   │   └── key_detector.py             # Chromagram + Krumhansl-Schmuckler key estimation
│   ├── layer0_calibration/
│   │   ├── musescore_oracle.py         # Headless MuseScore 4 calibration probe renderer
│   │   └── detail_store.py             # SQLite de-tail fingerprint & centroid repository
│   ├── layer1_spectral/
│   │   ├── spectral_driver.py          # Calls _smm_core CQT + top-down/bottom-up NMF
│   │   └── amt_proposal.py             # Optional 1-shot YourMT3+ MIDI/JSON fusion
│   ├── layer2_ropetree/
│   │   ├── prior_trainer.py            # Offline CPU HMM / LightGBM corpus trainer
│   │   ├── orchestration_prior.py      # Runtime CPU orchestration probability scorer
│   │   └── rope_coordinator.py         # Density-driven Rope-Tree expand/contract controller
│   ├── layer3_synthesis_loop/
│   │   ├── dynamic_mixer_solver.py     # Spectral centroid dynamics & least-squares mixer solve
│   │   ├── articulation_fsm.py         # Look-ahead (D_i / IOI) articulations & Voice 1/2 split
│   │   └── residual_evaluator.py       # Slice-level MS4 CLI render & CQT diff convergence gate
│   ├── layer4_conductor/
│   │   ├── conductor_pass.py           # 2D R-Tree hairpins, rit./accel., and family promotion
│   │   ├── rhythm_quantizer.py         # Deterministic DP beat-grid quantizer & tie splitting
│   │   └── beaming_rules.py            # Standard meter grouping & beaming rule engine
│   └── layer6_export/
│       ├── mscx_writer.py              # Native MS4 .mscx XML -> .mscz builder & CLI check
│       └── residual_heatmap.py         # Per-measure residual & confidence JSON/HTML report
├── bridge_api/
│   ├── main.py                         # FastAPI local job, status, and heatmap endpoints
│   └── byok_client.py                  # Compact symbolic JSON client (no raw audio egress)
├── edge_byok/
│   ├── package.json
│   ├── tsconfig.json
│   ├── wrangler.jsonc                  # Stateless Cloudflare Workers configuration
│   └── src/
│       ├── index.ts                    # Schema validation, token guard, in-memory key router
│       ├── prompts.ts                  # Playability, masked-tutti inpainting & expression schemas
│       └── providers/
│           ├── openai.ts
│           ├── gemini.ts
│           └── anthropic.ts
├── data/
│   ├── instrumentation_presets/
│   │   ├── full_orchestra.json         # Orchestra instruments, ranges, MS4 IDs & family tree
│   │   └── chamber_strings.json        # Chamber strings preset
│   └── models/                         # Quantized ONNX & orchestration_prior.bin (gitignored)
└── tests/
    ├── test_pre1_structure.py          # Silence split, overlap windows, meter & key tests
    ├── test_layer0_calibration.py      # De-tail SQLite lookup & Voice 1/2 duplicate-tail tests
    ├── test_rope_tree.py               # Dynamic expand/contract & O(log N) slice tests
    ├── test_dynamic_mixer_solver.py    # Timbre dynamic vs mixer balance & bypass tests
    ├── test_articulation_fsm.py        # Look-ahead staccato, legato & appoggiatura tests
    ├── test_conductor_rtree.py         # Hairpins, tempo curves & family promotion tests
    ├── test_rhythm_quantizer.py        # Standard meter grouping, tie split & beaming tests
    └── test_mscx_roundtrip.py          # MuseScore 4 CLI .mscz XML & render integrity tests
```
