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

```mermaid
flowchart LR
  OV_IN["MP4 / WAV + Preset"] --> OV_PRE1["Pre-1: Structure"]
  OV_PRE1 --> OV_L1["Layer 1: Spectral"]
  OV_L0["Layer 0: De-Tail DB"] --> OV_L1
  OV_L1 --> OV_L2["Layer 2: Rope-Tree"]
  OV_L2 --> OV_L3["Layer 3: MS4 Loop"]
  OV_L3 -- "High Residual" --> OV_L2
  OV_L3 -- "Converged" --> OV_L4["Layer 4: Conductor"]
  OV_L4 --> OV_L5["Layer 5: Edge BYOK"]
  OV_L5 --> OV_L6["Layer 6: .mscz + Heatmap"]
```

## Architecture by Layer

### Layer Pre-1: Ingress, Structure, Tempo, Meter & Key

```mermaid
flowchart LR
  P1_IN["Input: .mp4 / .wav + data/instrumentation_presets/*.json"] --> P1_FF["ingress/ffmpeg_loader.py: 44.1/48 kHz PCM WAV"]
  P1_FF --> P1_SIL["pre1_structure/silence_segmenter.py: Pause ≥ 1.5s, ≤ -50 dBFS Split"]
  P1_SIL --> P1_MT["pre1_structure/meter_tempo.py: ONNX Beat/Downbeat, Sweetspot Tempo"]
  P1_MT --> P1_WIN["pre1_structure/meter_tempo.py: 1-Beat-Hop Overlap Windows (1/4-4/4, 2/4-5/4, 3/4-6/4)"]
  P1_SIL --> P1_KEY["pre1_structure/key_detector.py: Chromagram + Krumhansl-Schmuckler"]
  P1_WIN --> P1_OUT["schema.py: StructureMap (segments, bpm_curve, meters, keys, beat_windows)"]
  P1_KEY --> P1_OUT
```

### Layer 0: MuseScore 4 De-Tail Instrument Calibration

```mermaid
flowchart LR
  L0_PRE["data/instrumentation_presets/*.json"] --> L0_ORC["layer0_calibration/musescore_oracle.py: Headless MS4 Render (Instrument x Pitch x pp..ff x Articulation)"]
  L0_ORC --> L0_FEAT["layer0_calibration/detail_store.py: Attack Transient, H1..H10 Ratios, Release De-Tail, Centroid"]
  L0_FEAT --> L0_DB[("data/calibration.sqlite")]
  L0_DB --> L0_VC["Identical Simultaneous De-Tail Rule: Assign Voice 1 / Voice 2 on Same Staff"]
```

### Layer 1: Phase-Invariant Multi-Resolution Spectral Proposal

```mermaid
flowchart LR
  L1_WAV["PCM WAV + StructureMap"] --> L1_CQT["core_cpp/cqt_engine.hpp: Multi-Resolution CQT / STFT Magnitude (Phase-Invariant)"]
  L1_DB[("data/calibration.sqlite (Basis W)")] --> L1_NMF["core_cpp/nmf_solver.hpp: Supervised NMF (V ≈ W H), Bottom-Up Anchor, Top-Down Peel"]
  L1_CQT --> L1_NMF
  L1_OPT["Optional 1-Shot YourMT3+ MIDI/JSON"] --> L1_AMT["layer1_spectral/amt_proposal.py: Merge NMF Activations + Neural Proposal"]
  L1_NMF --> L1_AMT
  L1_AMT --> L1_DRV["layer1_spectral/spectral_driver.py: CandidateNoteGraph"]
```

### Layer 2: Adaptive Rope-Tree & CPU Orchestration Prior

```mermaid
flowchart LR
  L2_CRP["Open MusicXML / MIDI Orchestral Corpora"] --> L2_TRN["layer2_ropetree/prior_trainer.py: Offline CPU HMM / LightGBM Trainer"]
  L2_TRN --> L2_BIN[("data/models/orchestration_prior.bin")]
  L2_CND["CandidateNoteGraph"] --> L2_CRD["layer2_ropetree/rope_coordinator.py: Local Tutti Density Scorer"]
  L2_BIN --> L2_PR["layer2_ropetree/orchestration_prior.py: P(orchestration | audio, harmony, context)"]
  L2_PR --> L2_CRD
  L2_CRD -- "Low Density (Solo)" --> L2_CNT["core_cpp/rope_tree.hpp: Contract Depth, Narrow Beam"]
  L2_CRD -- "High Density (Tutti)" --> L2_EXP["core_cpp/rope_tree.hpp: Expand Family Depth, High-Res CQT, Beam Search"]
  L2_CNT --> L2_OUT["O(log N) 2-4 Bar Dirty RopeSlice Queue"]
  L2_EXP --> L2_OUT
```

### Layer 3: Closed-Loop Synthesis, Dynamics, Articulation & Mixer

```mermaid
flowchart LR
  L3_IN["Dirty RopeSlice (2-4 Bars)"] --> L3_DYN["layer3_synthesis_loop/dynamic_mixer_solver.py: Top-Down ff..pp Centroid + Least-Squares Mixer (Bypass if 100% Match)"]
  L3_DYN --> L3_ART["layer3_synthesis_loop/articulation_fsm.py: Look-Ahead (D_i/IOI ≤ 0.5 staccato, ~1.0 legato, ≤ 80 ms appoggiatura) + Voice 1/2"]
  L3_ART --> L3_REN["layer3_synthesis_loop/residual_evaluator.py: MS4 CLI Render (-o slice.wav) vs Target CQT Diff"]
  L3_REN -- "Residual ≥ tol, iter ≤ max" --> L3_LP["Feedback to Layer 2 rope_coordinator.py (Expand Depth)"]
  L3_REN -- "Converged or max iter" --> L3_OUT["Verified Slice + ResidualBar to Layer 4"]
```

### Layer 4: Conductor 2D R-Tree & Rhythmic Engraving Quantizer

```mermaid
flowchart LR
  L4_IN["Verified Slices + Overlap Beat Windows"] --> L4_RT["core_cpp/conductor_rtree.hpp + layer4_conductor/conductor_pass.py: Dual-Circle 2D (time, instrument) R-Tree"]
  L4_RT --> L4_HP["HairPin Cresc / Dim Spans + Global rit./accel. Curves"]
  L4_RT --> L4_PR["Same-Family Baseline Match: Family Dynamic Promotion"]
  L4_HP --> L4_QNT["layer4_conductor/rhythm_quantizer.py: Deterministic DP Grid (1/16, 1/12, 1/32) + Barline Tie Split"]
  L4_PR --> L4_QNT
  L4_QNT --> L4_BM["layer4_conductor/beaming_rules.py: Standard Meter Beat Grouping + Beaming"]
  L4_BM --> L4_OUT["ConductedScore IR to Layer 5"]
```

### Layer 5: Local FastAPI Bridge & Stateless Edge BYOK Musicologist

```mermaid
flowchart LR
  L5_IN["ConductedScore + High-Residual Bars"] --> L5_BR["bridge_api/main.py + byok_client.py: Strip Audio, Compact Symbolic JSON Only"]
  L5_BR -- "HTTPS + X-Provider-Key" --> L5_CF["edge_byok/src/index.ts: Schema Check, Token Guard, In-Memory Key Only"]
  L5_CF --> L5_PR["edge_byok/src/prompts.ts: Playability, Masked-Tutti Inpainting, Expression"]
  L5_PR --> L5_OAI["providers/openai.ts"]
  L5_PR --> L5_GEM["providers/gemini.ts"]
  L5_PR --> L5_ANT["providers/anthropic.ts"]
  L5_OAI --> L5_OUT["Validated Symbolic Patch JSON to Layer 6"]
  L5_GEM --> L5_OUT
  L5_ANT --> L5_OUT
```

### Layer 6: Native MuseScore 4 Export & Residual Heatmap

```mermaid
flowchart LR
  L6_IN["Final ConductedScore + Symbolic Patches"] --> L6_XML["layer6_export/mscx_writer.py: Serialize MS4 .mscx XML + META-INF/container.xml to .mscz"]
  L6_XML --> L6_CHK["layer6_export/mscx_writer.py: Headless MS4 CLI Open + Render Integrity Check"]
  L6_IN --> L6_MAP["layer6_export/residual_heatmap.py: Per-Measure CQT Residual + Confidence JSON/HTML"]
  L6_CHK --> L6_OUT["Output: recovered_score.mscz + residual_heatmap.html"]
  L6_MAP --> L6_OUT
```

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
│   └── savemymusic_banner.png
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
│   │   ├── silence_segmenter.py        # Long-pause (> 1.5s, < -50 dBFS) movement/theme split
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
