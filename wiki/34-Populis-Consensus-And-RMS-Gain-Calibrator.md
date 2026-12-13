# 34. Populis Consensus & Closed-Loop Dry-WAV RMS Calibrator (F25)

> Cross-bar thematic motif consensus (`PopulisConsensus.py`) and MuseScore 4 dry-WAV envelope alignment (`RMSGainCalibrator.py`).

## Populis Node Thematic Consensus (`PopulisConsensus.py`)

Classical and Romantic scores repeat thematic motifs across expositions, developments, and recapitulations (e.g., Chopin *Winter Wind* opening A-minor motif recurring throughout the Etude). When audio compression or reverberation degrades one occurrence of a motif, `engine/conductor/PopulisConsensus.py`:
1. Computes pitch-class and rhythmic similarity signatures across all measures to cluster recurrent thematic passages.
2. Identifies high-confidence **Populis motif anchor bars** (`populisMotifAnchors`) and preferred rhythmic grids (`populisPreferredGrids`).
3. Provides cross-bar evidence to `DNABridge` and `EigenNewton` so missing pitches in a noisy reprise are corroborated against their clean anchor bar, while genuine harmonic variations remain protected.

## Closed-Loop Dry-WAV RMS Calibration (`RMSGainCalibrator.py`, F25)

Even after exact symbolic pitch recovery, MuseScore 4's MuseSounds playback loudness can deviate from the live recording's dynamic contour (e.g., an overly loud *Lento* intro or compressed climax). `RMSGainCalibrator.py`:
- Evaluates 20 ms fine envelope correlation (`raw_20ms_env_corr`), per-bar linear/dB RMS correlation (`bar_rms_corr`, `bar_db_corr`), per-bar MAE in dB (`bar_rms_mae_db`), and intro loudness balance (`intro_diff_db`) directly between live audio and real `MuseScore4.exe` dry WAV renders.
- Runs bounded closed-loop beat dynamic calibration iterations (`calibrateBeatDynamicsClosedLoop`) with strict monotonic rollback protection (`tests/test_wp1_stateless_dual_sphere.py` verifies `raw_20ms_env_corr >= 0.655`, `bar_rms_mae_db <= 1.45 dB`, `bar_db_corr >= 0.800` on real Kissin audio).

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/conductor/PopulisConsensus.py` | `engine.conductor.PopulisConsensus` | 380 | 14 | 1 | 13 |
| `engine/conductor/RMSGainCalibrator.py` | `engine.conductor.RMSGainCalibrator` | 321 | 13 | 1 | 11 |

### `engine/conductor/PopulisConsensus.py`
#### Classes & Data Contracts

- **`PopulisBarDescriptor(CamelModel)`**
  - Fields: `measureNumber`, `chainId`, `dominantGrid`, `noteCount`, `medianIoiSec`, `polyphonyRatio`, `similarityToPrev`, `motifAnchorBar`

### `engine/conductor/RMSGainCalibrator.py`
#### Classes & Data Contracts

- **`ClosedLoopRMSCalibrationReport(CamelModel)`**: Telemetry from Sprint 10 (`F25`) 1-Pass Closed-Loop MuseSounds Core Bar RMS Calibration.
  - Fields: `beatsCalibrated`, `barsMeasured`, `headroomShiftDb`, `dynamicLevelsChanged`, `barRmsMaeDb`, `barRmsRmseDb`, `barRmsCorr`, `raw20msEnvCorr`, `introDiffDb`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `evaluateDryWavEnvelopeMetrics` | `(liveAudio, synAudio, beatTemposBpm, beatsPerBar, leadInSec, sampleRate, ...)` -> `dict[str, float]` | 3 | Measure exact time-locked acoustic envelope metrics on a real MuseScore 4.7.8 dry WAV. |
| `calibrateBeatDynamicsClosedLoopRms` | `(graph, liveAudio, synAudio, preset, sampleRate, damping, ...)` | 12 | Sprint 10 (`F25`) 1-Pass Deadband Closed-Loop Bar/Beat RMS Calibration against real MS4 WAV. |

---**Navigation:** [Wiki Home](Home.md) | Prev: [33. Tempo Wave Smoother & Sphere Hairpins](33-Tempo-Wave-Smoother-And-Sphere-Hairpins.md) | Next: [35. Articulation FSM (Look-Ahead)](35-Articulation-FSM-Lookahead.md)
