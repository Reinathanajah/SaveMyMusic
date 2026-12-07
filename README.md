<div align="center">
  <img src="assets/savemymusic_banner.png" width="880" alt="SaveMyMusic Logo and Stack" />

  # SaveMyMusic

  CPU-only reverse-engineering pipeline to recover lost MuseScore 4 orchestral `.mscz` scores from YouTube `.mp4` / `.wav` audio renders.
</div>

SaveMyMusic pairs **MuseScore 4 CLI** as a closed-loop audio oracle with SIMD-accelerated C++20 DSP (**KFR**, **Eigen**, **Boost.Geometry**), an **Adaptive Rope-Tree**, a deterministic **rhythmic engraving quantizer**, and a stateless **Cloudflare Workers BYOK** router for symbolic orchestration refinement.

## Stack

- **MuseScore 4 CLI**: headless slice rendering (`-o slice.wav`), timbre calibration oracle, and native `.mscx`/`.mscz` target.
- **Python 3.11+**: pipeline orchestration (`librosa`, `music21`), rhythmic quantizer, and `.mscx` XML serializer.
- **C++20 (`pybind11` + CMake)**: native extension module (`_smm_core`) built with **KFR** (AVX2/SSE2 FFT, STFT, and CQT filterbanks), **Eigen** (SIMD Supervised NMF and regularized least-squares mixer solve), **Boost.Geometry** (2D `(time, instrument)` R*-Tree), and **Catch2** C++ tests.
- **FFmpeg**: `.mp4` to 44.1/48 kHz PCM `.wav` decoding, stream probing, and time slicing.
- **NumPy / SciPy**: zero-copy spectral buffers, chromagram smoothing, peak/envelope extraction, and key detection.
- **PyTorch / ONNX Runtime / LightGBM**: optional 1-shot pretrained AMT proposal (`YourMT3+`), CPU-quantized beat/downbeat tracking, and fast CPU gradient-boosted orchestration priors.
- **SQLite**: local timbre "de-tail" spectral templates, slice residuals, and calibration cache.
- **FastAPI / Pydantic**: local job bridge, typed IR validation, per-bar residual heatmap API, and symbolic BYOK client.
- **Cloudflare Workers (TypeScript + Hono + Zod)**: stateless HTTPS gateway routing compact symbolic JSON (never raw audio) to user-supplied OpenAI, Gemini, or Anthropic API keys.
- **pytest**: end-to-end automated verification across DSP, Rope-Tree, conductor rules, quantizer, BYOK contracts, and `.mscz` roundtrip integrity.

## Pipeline Overview

![SaveMyMusic end-to-end CPU pipeline schematic](assets/diagrams/fig_pipeline_overview.png)

*End-to-end architecture: `core_cpp/` (KFR, Eigen, Boost.Geometry) and `engine/` execute phase-invariant transcription, adaptive Rope-Tree tutti refinement, closed-loop MuseScore 4 verification, 2D R*-Tree conducting, stateless BYOK symbolic patching, and native `.mscz` export with per-bar residual diagnostics.*

## Subsystem Architecture

### Ingress, Structure, Tempo, Meter & Key

![Ingress, structure, tempo, meter, and key schematic](assets/diagrams/fig_structure.png)

*`ffmpeg_loader.py` decodes `.mp4`/`.wav` to 44.1/48 kHz PCM; `silence_segmenter.py` splits movements at pauses `>= 1.5s` and `<= -50 dBFS`; `meter_tempo.py` tracks sweetspot BPM via quantized ONNX beat/downbeat inference and generates 1-beat-hop overlapping windows (e.g., `1/4-4/4`, `2/4-5/4`, `3/4-6/4` in `3/4`); `key_detector.py` estimates per-segment key signatures via SciPy chromagrams into `StructureMap`.*

### MuseScore 4 Timbre & De-Tail Calibration

![MuseScore 4 timbre and de-tail calibration schematic](assets/diagrams/fig_calibration.png)

*`musescore_oracle.py` renders headless MuseScore 4 calibration probes across instrument, pitch, dynamic (`pp..ff`), and articulation; `detail_store.py` caches attack transients, harmonic ratios `H1..H10`, release "de-tail" decays, and spectral centroids in `data/calibration.sqlite`. Simultaneous identical de-tail matches map to Voice 1 / Voice 2 on the same staff.*

### Phase-Invariant Multi-Resolution Spectral Proposal

![Phase-invariant spectral proposal schematic](assets/diagrams/fig_spectral.png)

*`cqt_engine.hpp` uses **KFR** SIMD kernels to compute phase-invariant CQT/STFT magnitude spectra `V`; `nmf_solver.hpp` solves supervised NMF (`V ≈ W H`) with **Eigen** against fixed calibrated basis `W` using bottom-up low-register anchoring and top-down peeling; `amt_proposal.py` and `spectral_driver.py` optionally fuse 1-shot `YourMT3+` MIDI/JSON proposals into `CandidateNoteGraph`.*

### Adaptive Rope-Tree & CPU Orchestration Prior

![Adaptive Rope-Tree and CPU orchestration prior schematic](assets/diagrams/fig_ropetree.png)

*`prior_trainer.py` trains a lightweight CPU **LightGBM**/HMM prior (`orchestration_prior.bin`) on open MusicXML/MIDI orchestral corpora; `rope_coordinator.py` scores local tutti density to contract depth on solo passages or expand family depth, high-resolution KFR CQT, and beam search on dense tutti inside `rope_tree.hpp`, emitting an `O(log N)` queue of 2-4 bar dirty slices.*

### Closed-Loop Synthesis, Dynamics, Articulation & Mixer

![Closed-loop MuseScore 4 synthesis, dynamics, and articulation schematic](assets/diagrams/fig_synthesis.png)

*`dynamic_mixer_solver.py` resolves musical dynamics (`ff..pp`) via spectral centroid timbre before solving global regularized least-squares mixer gains via **Eigen** (bypassing mixer overrides when dynamic groups already match target loudness); `articulation_fsm.py` applies 1-step look-ahead (`D_i/IOI <= 0.5` staccato, `~1.0` legato slur, `<= 80 ms` appoggiatura) and Voice 1/2 assignment; `residual_evaluator.py` renders only dirty slices in MuseScore 4 CLI and loops back to `rope_coordinator.py` until convergence.*

### 2D R-Tree Conductor & Rhythmic Engraving Quantizer

![2D R-Tree conductor and rhythmic engraving quantizer schematic](assets/diagrams/fig_conductor.png)

*`conductor_rtree.hpp` (**Boost.Geometry** R*-Tree) and `conductor_pass.py` run a dual-circle 2D `(time, instrument)` spatial pass to consolidate `<HairPin>` crescendo/diminuendo spans, `rit.`/`accel.` tempo curves, and same-family dynamic promotion; `rhythm_quantizer.py` and `beaming_rules.py` apply deterministic DP grid quantization (`1/16`, `1/12`, `1/32`), barline tie splitting, and standard meter beaming.*

### Local FastAPI Bridge & Stateless Edge BYOK Musicologist

![Local FastAPI bridge and stateless Cloudflare Workers BYOK schematic](assets/diagrams/fig_edge_byok.png)

*`bridge_api/` (FastAPI + **Pydantic**) strips all audio and forwards only compact symbolic JSON plus flagged high-residual bars over HTTPS with `X-Provider-Key`; `edge_byok/` (**Hono** + **Zod** on Cloudflare Workers) enforces schema validation, token budgets, and in-memory-only key forwarding through `prompts.ts` to OpenAI, Gemini, or Anthropic adapters for playability checks, masked-tutti inpainting, and expression markings.*

### Native MuseScore 4 Export & Residual Heatmap

![Native MuseScore 4 export and residual heatmap schematic](assets/diagrams/fig_export.png)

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
  FFmpeg Ingress & Structure (Segments, Meter, Key)     :p1, 0, 2
  MuseScore 4 Timbre Calibration & SQLite Store         :p2, after p1, 2s
  C++20 KFR CQT / Eigen NMF & Optional AMT Fusion       :p3, after p2, 2s
  Deterministic Rhythm Quantizer & .mscz Exporter       :p4, after p3, 2s

  section Rope-Tree
  C++20 Adaptive Rope-Tree (pybind11 + CMake)           :r1, after p4, 3s
  MuseScore 4 Slice Renderer & CQT Residual Loop        :r2, after r1, 2s
  Timbre Dynamic vs Eigen Least-Squares Mixer Solver    :r3, after r2, 2s

  section Conductor
  CPU Symbolic Orchestration Prior (LightGBM / HMM)     :c1, after r1, 3s
  Look-Ahead Articulation FSM & Voice 1/2 Separation    :c2, after r3, 2s
  Boost 2D R*-Tree Conductor (Hairpins, Tempo, Promo)   :c3, after c2, 2s

  section Edge & Verify
  Cloudflare Workers BYOK Gateway (Hono + Zod)          :e1, after c3, 2s
  FastAPI Local Bridge & Residual Heatmap Viewer        :e2, after e1, 2s
  Full-Orchestra Recovery Benchmark on 2 Lost Scores    :e3, after e2, 2s
```

## Repository Blueprint

```text
SaveMyMusic/
├── README.md
├── LICENSE
├── .gitignore
├── .env.example                        # Local MS4/FFmpeg paths & Edge BYOK URL template
├── pyproject.toml                      # Python 3.11+, scikit-build-core, ruff, pytest config
├── CMakeLists.txt                      # C++20 build: KFR, Eigen3, Boost.Geometry, pybind11, Catch2
├── Makefile                            # Developer targets (build, test, test-cpp, calibrate, recover)
├── assets/
│   ├── logo_savemymusic.png
│   ├── savemymusic_banner.png
│   └── diagrams/
│       ├── fig_pipeline_overview.png   # End-to-end CPU pipeline schematic
│       ├── fig_structure.png           # Ingress, silence split, meter, tempo & key
│       ├── fig_calibration.png         # MuseScore 4 timbre & de-tail calibration
│       ├── fig_spectral.png            # Phase-invariant KFR CQT + Eigen NMF + AMT
│       ├── fig_ropetree.png            # Adaptive Rope-Tree & LightGBM CPU prior
│       ├── fig_synthesis.png           # Closed-loop MS4 synthesis, dynamics & articulation
│       ├── fig_conductor.png           # Boost.Geometry 2D R*-Tree & rhythmic quantizer
│       ├── fig_edge_byok.png           # Local FastAPI bridge & Cloudflare Hono/Zod BYOK
│       └── fig_export.png              # Native .mscz export & residual heatmap
├── core_cpp/
│   ├── include/
│   │   ├── simd_types.hpp              # Aligned KFR/Eigen tensor views & zero-copy buffer types
│   │   ├── cqt_engine.hpp              # KFR AVX2/SSE2 multi-resolution CQT & STFT magnitude
│   │   ├── nmf_solver.hpp              # Eigen SIMD Supervised NMF & regularized LSQ mixer solver
│   │   ├── rope_tree.hpp               # Adaptive breadth/depth Rope-Tree (O(log N) slices)
│   │   └── conductor_rtree.hpp         # Boost.Geometry 2D (time, instrument) R*-Tree
│   ├── src/
│   │   ├── cqt_engine.cpp
│   │   ├── nmf_solver.cpp
│   │   ├── rope_tree.cpp
│   │   ├── conductor_rtree.cpp
│   │   └── bindings.cpp                # pybind11 extension module (_smm_core)
│   └── tests/
│       ├── test_cqt_nmf.cpp            # Catch2 SIMD CQT accuracy & NMF convergence tests
│       ├── test_rope_tree_cpp.cpp      # Catch2 O(log N) slice split/merge & depth tests
│       └── test_conductor_rtree_cpp.cpp # Catch2 2D spatial query & hairpin range tests
├── engine/
│   ├── __init__.py
│   ├── cli.py                          # CLI entrypoint (calibrate, train-prior, recover, verify)
│   ├── config.py                       # MS4/FFmpeg paths, CPU threads, convergence thresholds
│   ├── schema.py                       # Shared IR dataclasses (StructureMap, RopeSlice, ResidualBar)
│   ├── pipeline.py                     # End-to-end execution coordinator across all stages
│   ├── ingress/
│   │   ├── __init__.py
│   │   └── ffmpeg_loader.py            # MP4/WAV probe, PCM decode, and time-slice extraction
│   ├── structure/
│   │   ├── __init__.py
│   │   ├── silence_segmenter.py        # Long-pause (>= 1.5s, <= -50 dBFS) movement/theme split
│   │   ├── meter_tempo.py              # ONNX beat/downbeat tracker & 1-beat-hop overlap windows
│   │   └── key_detector.py             # SciPy chromagram + Krumhansl-Schmuckler key estimation
│   ├── calibration/
│   │   ├── __init__.py
│   │   ├── musescore_oracle.py         # Headless MuseScore 4 calibration probe renderer
│   │   └── detail_store.py             # SQLite de-tail fingerprint & centroid repository
│   ├── spectral/
│   │   ├── __init__.py
│   │   ├── spectral_driver.py          # Calls _smm_core KFR CQT + top-down/bottom-up Eigen NMF
│   │   └── amt_proposal.py             # Optional 1-shot YourMT3+ MIDI/JSON fusion
│   ├── ropetree/
│   │   ├── __init__.py
│   │   ├── prior_trainer.py            # Offline CPU LightGBM / HMM corpus trainer
│   │   ├── orchestration_prior.py      # Runtime CPU orchestration probability scorer
│   │   └── rope_coordinator.py         # Density-driven Rope-Tree expand/contract controller
│   ├── synthesis/
│   │   ├── __init__.py
│   │   ├── dynamic_mixer_solver.py     # Spectral centroid dynamics & Eigen least-squares mixer
│   │   ├── articulation_fsm.py         # Look-ahead (D_i / IOI) articulations & Voice 1/2 split
│   │   └── residual_evaluator.py       # Slice-level MS4 CLI render & CQT diff convergence gate
│   ├── conductor/
│   │   ├── __init__.py
│   │   ├── conductor_pass.py           # Boost 2D R*-Tree hairpins, rit./accel., family promotion
│   │   ├── rhythm_quantizer.py         # Deterministic DP beat-grid quantizer & tie splitting
│   │   └── beaming_rules.py            # Standard meter grouping & beaming rule engine
│   └── export/
│       ├── __init__.py
│       ├── mscx_writer.py              # Native MS4 .mscx XML -> .mscz builder & CLI check
│       └── residual_heatmap.py         # Per-measure residual & confidence JSON/HTML report
├── bridge_api/
│   ├── __init__.py
│   ├── main.py                         # FastAPI local job, status, and heatmap endpoints
│   ├── schemas.py                      # Pydantic request/response & symbolic bar contracts
│   └── byok_client.py                  # Compact symbolic JSON client (no raw audio egress)
├── edge_byok/
│   ├── package.json
│   ├── tsconfig.json
│   ├── wrangler.jsonc                  # Stateless Cloudflare Workers configuration
│   ├── .dev.vars.example               # Local Wrangler dev env template (no real keys)
│   └── src/
│       ├── index.ts                    # Hono router, token guard & in-memory X-Provider-Key pass
│       ├── schemas.ts                  # Zod request/response validation & payload size caps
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
    ├── conftest.py                     # Shared synthetic WAV & mock MuseScore fixtures
    ├── test_structure.py               # Silence split, overlap windows, meter & key tests
    ├── test_calibration.py             # De-tail SQLite lookup & Voice 1/2 duplicate-tail tests
    ├── test_spectral.py                # KFR CQT phase-invariance & Eigen NMF recovery tests
    ├── test_rope_tree.py               # Dynamic expand/contract & O(log N) slice tests
    ├── test_dynamic_mixer_solver.py    # Timbre dynamic vs mixer balance & bypass tests
    ├── test_articulation_fsm.py        # Look-ahead staccato, legato & appoggiatura tests
    ├── test_conductor_rtree.py         # Hairpins, tempo curves & family promotion tests
    ├── test_rhythm_quantizer.py        # Standard meter grouping, tie split & beaming tests
    ├── test_edge_byok.py               # Zero-audio-egress & Zod/Pydantic contract tests
    └── test_mscx_roundtrip.py          # MuseScore 4 CLI .mscz XML & render integrity tests
```
