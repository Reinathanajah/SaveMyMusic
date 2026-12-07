<div align="center">
  <img src="assets/savemymusic_banner.png" width="840" alt="SaveMyMusic Logo and Stack" />

  # SaveMyMusic

  CPU-only local pipeline to recover lost MuseScore 4 orchestral `.mscz` scores from YouTube `.mp4` / `.wav` audio renders.
</div>

SaveMyMusic uses **MuseScore 4 CLI** (`-j` batch rendering and native MusicXML import) as a closed-loop audio oracle, paired with **NumPy / SciPy / librosa** phase-invariant spectral decomposition, an **Adaptive Rope-Tree** for fast tutti slice refinement on CPU, a **2D R-Tree conductor**, a deterministic **rhythmic engraving quantizer**, and an optional direct **BYOK** symbolic refiner.

## Stack

- **MuseScore 4 CLI**: headless batch rendering (`MuseScore4.exe -j batch.json`), timbre calibration oracle, and lossless MusicXML 4.0 to `.mscz` conversion.
- **Python 3.11+**: complete local CLI engine (zero C++ build toolchain, zero daemon servers, zero GPU required).
- **FFmpeg**: `.mp4` / `.wav` probing, 44.1 kHz PCM decoding, and time slicing.
- **NumPy / SciPy**: BLAS-vectorized Supervised NMF (`V ≈ W H`), spectral centroid estimation, chromagram key finding, and regularized least-squares mixer solve.
- **librosa**: multi-resolution phase-invariant CQT spectrograms and dynamic-programming beat/tempo tracking.
- **SQLite**: local timbre "de-tail" spectral templates, slice residuals, and empirical orchestration prior cache.
- **Pydantic / httpx**: strict typed IR validation and direct HTTPS BYOK symbolic refinement (OpenAI, Gemini, or Anthropic using local `.env` key; zero raw audio uploaded).
- **pytest**: unit, synthetic-audio, and real MuseScore 4 CLI `.mscz` roundtrip tests.

## Pipeline Overview

![SaveMyMusic end-to-end CPU pipeline schematic](assets/diagrams/fig_pipeline_overview.png)

*End-to-end local CPU architecture: `engine/` runs phase-invariant transcription, adaptive Rope-Tree tutti refinement, batched MuseScore 4 CLI (`-j`) verification, 2D R-Tree conducting, optional direct BYOK symbolic patching, and native `.mscz` export via MusicXML 4.0 plus per-bar residual diagnostics.*

## Subsystem Architecture

### Ingress, Structure, Tempo, Meter & Key

![Ingress, structure, tempo, meter, and key schematic](assets/diagrams/fig_structure.png)

*`ffmpeg_loader.py` decodes `.mp4`/`.wav` to 44.1 kHz PCM; `silence_segmenter.py` splits movements at pauses `>= 1.5s` and `<= -50 dBFS`; `meter_tempo.py` tracks sweetspot BPM and generates 1-beat-hop overlapping windows (e.g., `1/4-4/4`, `2/4-5/4`, `3/4-6/4` in `3/4`); `key_detector.py` estimates per-segment key signatures into `StructureMap`.*

### MuseScore 4 Timbre & De-Tail Calibration

![MuseScore 4 timbre and de-tail calibration schematic](assets/diagrams/fig_calibration.png)

*`musescore_oracle.py` renders one multi-measure calibration score per instrument through a single batched `MuseScore4.exe -j batch.json` invocation; `detail_store.py` slices each probe into attack transients, harmonic ratios `H1..H10`, release "de-tail" decays, and spectral centroids inside `data/calibration.sqlite`. Simultaneous identical de-tail matches map to Voice 1 / Voice 2 on the same staff.*

### Phase-Invariant Multi-Resolution Spectral Proposal

![Phase-invariant spectral proposal schematic](assets/diagrams/fig_spectral.png)

*`cqt_nmf.py` computes phase-invariant `librosa.cqt` magnitude spectra `V` and solves BLAS-accelerated Supervised NMF (`V ≈ W H`) against fixed calibrated basis `W` with bottom-up low-register anchoring and top-down peeling; `midi_seed.py` optionally merges an external `--seed-midi` (e.g., from a 1-shot Colab AMT run) into `CandidateNoteGraph`.*

### Adaptive Rope-Tree & Orchestration Prior

![Adaptive Rope-Tree and empirical orchestration prior schematic](assets/diagrams/fig_ropetree.png)

*`orchestration_prior.py` fits lightweight Bayesian co-occurrence and voice-leading log-probability tables from open MIDI/MusicXML scores in `data/reference_scores/`; `rope_coordinator.py` scores local tutti density to contract depth on solo passages or expand family depth, high-resolution CQT, and beam search on dense tutti inside `rope_tree.py`, scheduling an `O(log N)` queue of 2-4 bar dirty slices.*

### Closed-Loop Synthesis, Dynamics, Articulation & Mixer

![Closed-loop MuseScore 4 synthesis, dynamics, and articulation schematic](assets/diagrams/fig_synthesis.png)

*`dynamic_mixer_solver.py` resolves musical dynamics (`ff..pp`) via spectral centroid timbre before solving global regularized least-squares mixer gains via SciPy (bypassing mixer overrides when dynamic groups already match target loudness); `articulation_fsm.py` applies 1-step look-ahead (`D_i/IOI <= 0.5` staccato, `~1.0` legato slur, `<= 80 ms` appoggiatura) and Voice 1/2 assignment; `residual_evaluator.py` renders only dirty slices via batched `MuseScore4.exe -j` and feeds high-residual slices back to `rope_coordinator.py`.*

### 2D R-Tree Conductor & Rhythmic Engraving Quantizer

![2D R-Tree conductor and rhythmic engraving quantizer schematic](assets/diagrams/fig_conductor.png)

*`rtree_2d.py` and `conductor_pass.py` run a dual-circle 2D `(time, instrument)` spatial pass to consolidate `<wedge>` crescendo/diminuendo hairpins, `rit.`/`accel.` tempo curves, and same-family dynamic promotion; `rhythm_quantizer.py` and `beaming_rules.py` apply deterministic DP grid quantization (`1/16`, `1/12`, `1/32`), barline tie splitting, and standard meter beaming.*

### Direct BYOK Symbolic Musicologist (Optional)

![Direct BYOK symbolic refiner schematic](assets/diagrams/fig_refiner.png)

*`prompts.py` and `llm_client.py` serialize only compact symbolic JSON plus flagged high-residual bars (never raw audio) and call OpenAI, Gemini, or Anthropic directly over HTTPS with the user's local `.env` API key, returning Pydantic-validated patches for playable range fixes, masked-tutti inpainting, and expression text.*

### MusicXML 4.0 to MuseScore 4 Export & Residual Heatmap

![MusicXML 4.0 to MuseScore 4 export and residual heatmap schematic](assets/diagrams/fig_export.png)

*`musicxml_writer.py` writes standard MusicXML 4.0 (parts, voices 1/2, dynamics, hairpins, slurs, articulations, tempo, and mixer volumes) and invokes `MuseScore4.exe score.musicxml -o recovered_score.mscz` for native `.mscz` conversion; `residual_heatmap.py` exports per-measure CQT residual and confidence diagnostics to `residual_heatmap.html`.*

> **Accuracy note:** YouTube lossy compression (`~128-160 kbps` Opus/AAC) masks quiet inner voices under `ff` tutti. Automated recovery targets ~85-95% on solo/chamber lines and ~75-85% on dense tutti; `residual_heatmap.html` pinpoints remaining ambiguous bars so the composer completes 100% fidelity in MuseScore 4.

## Implementation Roadmap

```mermaid
gantt
  title SaveMyMusic Implementation Roadmap
  dateFormat X
  axisFormat ·
  todayMarker off

  section Core Pipeline
  FFmpeg Ingress & Structure (Segments, Meter, Key)     :p1, 0, 2
  Batch MuseScore 4 (-j) Calibration & SQLite Store     :p2, after p1, 2s
  Phase-Invariant CQT, Supervised NMF & MIDI Seed       :p3, after p2, 2s
  MusicXML 4.0 Writer & MuseScore 4 .mscz Export        :p4, after p3, 2s

  section Adaptive Loop
  Adaptive Rope-Tree & Empirical Orchestration Prior    :r1, after p4, 3s
  Batched MS4 (-j) Residual Loop & Dynamic/Mixer Solve  :r2, after r1, 3s
  Look-Ahead Articulation FSM & Voice 1/2 Assignment    :r3, after r2, 2s

  section Engraving & Verify
  2D R-Tree Conductor, DP Quantizer & Beaming Rules     :c1, after r3, 3s
  Direct BYOK Symbolic Refiner & Residual Heatmap       :c2, after c1, 2s
  Full-Orchestra Recovery Test on 2 Lost Scores         :c3, after c2, 2s
```

## Repository Blueprint

```text
SaveMyMusic/
├── README.md
├── LICENSE
├── .gitignore
├── .env.example                        # Local MuseScore 4 / FFmpeg paths & optional BYOK API keys
├── pyproject.toml                      # Python 3.11+ deps (numpy, scipy, librosa, mido, pydantic, httpx, pytest)
├── assets/
│   ├── logo_savemymusic.png
│   ├── savemymusic_banner.png
│   └── diagrams/
│       ├── fig_pipeline_overview.png   # End-to-end local CPU pipeline schematic
│       ├── fig_structure.png           # Ingress, silence split, meter, tempo & key
│       ├── fig_calibration.png         # Batch MuseScore 4 (-j) timbre & de-tail calibration
│       ├── fig_spectral.png            # Phase-invariant CQT, Supervised NMF & optional MIDI seed
│       ├── fig_ropetree.png            # Adaptive Rope-Tree & empirical orchestral prior
│       ├── fig_synthesis.png           # Closed-loop MS4 (-j) synthesis, dynamics & articulation
│       ├── fig_conductor.png           # 2D R-Tree conductor & deterministic rhythmic quantizer
│       ├── fig_refiner.png             # Direct stateless BYOK symbolic refiner (httpx + Pydantic)
│       └── fig_export.png              # MusicXML 4.0 -> MuseScore 4 .mscz export & residual heatmap
├── engine/
│   ├── __init__.py
│   ├── cli.py                          # CLI entrypoint (calibrate, train-prior, recover, verify)
│   ├── config.py                       # MuseScore 4 / FFmpeg paths, thresholds & preset loader
│   ├── schema.py                       # Pydantic IR models (StructureMap, RopeSlice, ResidualBar)
│   ├── pipeline.py                     # End-to-end recovery coordinator across all stages
│   ├── ingress/
│   │   ├── __init__.py
│   │   └── ffmpeg_loader.py            # MP4/WAV probe, 44.1 kHz PCM decode & time-slice export
│   ├── structure/
│   │   ├── __init__.py
│   │   ├── silence_segmenter.py        # Long-pause (>= 1.5s, <= -50 dBFS) movement/theme split
│   │   ├── meter_tempo.py              # librosa beat/tempo tracker & 1-beat-hop overlap windows
│   │   └── key_detector.py             # Chromagram + Krumhansl-Schmuckler key estimation
│   ├── calibration/
│   │   ├── __init__.py
│   │   ├── musescore_oracle.py         # Batch MuseScore 4 CLI (-j) probe & slice renderer
│   │   └── detail_store.py             # SQLite de-tail fingerprint & spectral centroid store
│   ├── spectral/
│   │   ├── __init__.py
│   │   ├── cqt_nmf.py                  # Phase-invariant librosa CQT + BLAS Supervised NMF
│   │   └── midi_seed.py                # Optional external AMT MIDI (--seed-midi) fusion via mido
│   ├── ropetree/
│   │   ├── __init__.py
│   │   ├── rope_tree.py                # O(log N) breadth (2-4 bar slices) x depth (family tree)
│   │   ├── orchestration_prior.py      # Empirical Bayesian co-occurrence & voice-leading prior
│   │   └── rope_coordinator.py         # Density-driven expand/contract & dirty-slice scheduler
│   ├── synthesis/
│   │   ├── __init__.py
│   │   ├── dynamic_mixer_solver.py     # Top-down ff..pp centroid dynamics & SciPy LSQ mixer
│   │   ├── articulation_fsm.py         # Look-ahead (D_i / IOI) articulations & Voice 1/2 split
│   │   └── residual_evaluator.py       # Batched MS4 (-j) slice render & CQT residual loop
│   ├── conductor/
│   │   ├── __init__.py
│   │   ├── rtree_2d.py                 # 2D (time, instrument) spatial index for dual-circle pass
│   │   ├── conductor_pass.py           # Hairpins, rit./accel., and same-family dynamic promotion
│   │   ├── rhythm_quantizer.py         # Deterministic DP beat-grid quantizer & tie splitting
│   │   └── beaming_rules.py            # Standard meter grouping & beaming rule engine
│   ├── refiner/
│   │   ├── __init__.py
│   │   ├── llm_client.py               # Direct BYOK httpx client (OpenAI / Gemini / Anthropic)
│   │   └── prompts.py                  # Symbolic-only playability, inpainting & expression schemas
│   └── export/
│       ├── __init__.py
│       ├── musicxml_writer.py          # MusicXML 4.0 serializer -> MuseScore 4 CLI .mscz build
│       └── residual_heatmap.py         # Per-measure residual & confidence JSON/HTML report
├── data/
│   ├── instrumentation_presets/
│   │   ├── full_orchestra.json         # Orchestra instruments, ranges, MIDI programs & families
│   │   └── chamber_strings.json        # Chamber strings preset
│   └── reference_scores/               # Optional .mid/.musicxml orchestral scores for prior fitting
└── tests/
    ├── conftest.py                     # Shared synthetic WAV & MuseScore 4 fixtures
    ├── test_structure.py               # Silence split, overlap windows, meter & key tests
    ├── test_calibration.py             # Batch MS4 (-j) probe & Voice 1/2 duplicate-tail tests
    ├── test_spectral.py                # CQT phase-invariance & Supervised NMF recovery tests
    ├── test_rope_tree.py               # Dynamic expand/contract & O(log N) slice tests
    ├── test_dynamic_mixer_solver.py    # Timbre dynamic vs mixer balance & bypass tests
    ├── test_articulation_fsm.py        # Look-ahead staccato, legato & appoggiatura tests
    ├── test_conductor_rtree.py         # Hairpins, tempo curves & family promotion tests
    ├── test_rhythm_quantizer.py        # Standard meter grouping, tie split & beaming tests
    ├── test_refiner.py                 # Zero-audio-egress & Pydantic symbolic patch tests
    └── test_export_roundtrip.py        # MusicXML 4.0 -> MuseScore 4 CLI .mscz integrity tests
```
