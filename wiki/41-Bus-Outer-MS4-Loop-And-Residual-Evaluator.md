# 41. Bus Outer MuseScore 4 Loop, Feature Extraction & Residual Evaluator

> Outer real-MS4 checkpointing (`BusOuterLoop.py`), telemetry extraction (`BusFeatureExtract.py`), and gain-invariant CQT evaluation (`ResidualEvaluator.py`).

## Outer MuseScore 4 Verification & Rollback (`BusOuterLoop.py`)

While the fast inner bus uses linearized template superposition + hall transfer, real MuseSounds Core synthesis includes sympathetically coupled string resonances, legato transitions, and dynamic sample-layer crossfades. `engine/synthesis/BusOuterLoop.py`:
- Renders ONLY modified dirty bars through a single batched `MuseScore4.exe -j` invocation.
- Evaluates the true hall-compensated CQT residual of the real MuseScore 4 render against the observed audio.
- Applies a **strict per-bar monotonic rollback guard**: if the real MuseScore 4 render fails to improve (or degrades) a bar's residual, that bar reverts atomically to its pre-edit checkpoint.

## Bus Telemetry & Feature Extraction (`BusFeatureExtract.py`)

`BusFeatureExtract.py` extracts structured per-note and per-bar diagnostic vectors (soft keep probabilities, local residual drops, harmonic support, flux ratios, carry-in reverb ratios) used for telemetry reporting and future neural-bus coupling.

## Gain-Invariant CQT Residual Evaluator (`ResidualEvaluator.py`)

`computeGainInvariantCqtResidual` measures scale-invariant spectral fidelity between observed audio $V_{\text{obs}}$ and synthesized audio $V_{\text{syn}}$ under codec weights $w(f)$ and concert tuning shift `obsTuningBins`:

$$\alpha^* = \frac{\langle W \odot V_{\text{obs}},\; W \odot V_{\text{syn}} \rangle}{\|W \odot V_{\text{syn}}\|_F^2 + \epsilon}, \qquad r = \frac{\|W \odot (V_{\text{obs}} - \alpha^* V_{\text{syn}})\|_F}{\|W \odot V_{\text{obs}}\|_F + \epsilon}$$

Projection onto optimal gain $\alpha^*$ guarantees that global playback volume differences never masquerade as wrong pitches.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/synthesis/BusOuterLoop.py` | `engine.synthesis.BusOuterLoop` | 498 | 14 | 0 | 14 |
| `engine/synthesis/BusFeatureExtract.py` | `engine.synthesis.BusFeatureExtract` | 149 | 7 | 0 | 4 |
| `engine/synthesis/ResidualEvaluator.py` | `engine.synthesis.ResidualEvaluator` | 289 | 12 | 0 | 8 |

### `engine/synthesis/BusOuterLoop.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `runDualClockBus` | `(graph, hotDb, multiBasis, barBounds, hallProfile, cqtCfg, ...)` | 7 | Full stateless Dual-Clock Von Neumann Single-Bus (`I/2` Inner Fast Bus + Optional Outer MS4 Checkpoint Bus). |

### `engine/synthesis/BusFeatureExtract.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `extractBusNoteFeatures` | `(notes, hotDb, multiBasis, barBounds, hallProfile, cqtCfg, ...)` -> `tuple[np.ndarray, DualClockBusReport]` | 4 | Stateless Bus feature extractor returning `(bus_feats [N, 6] float32, report)`: |
| `computeBusSelfSupervisedTargets` | `(notes, hotDb, multiBasis, barBounds, hallProfile, cqtCfg, ...)` -> `dict[str, np.ndarray]` | 2 | Pure physics-derived self-supervised acoustic consistency targets with zero fake labels. |

### `engine/synthesis/ResidualEvaluator.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `computeGainInvariantCqtResidual` | `(obsAudio, synAudio, cqtCfg, codecProfile, empiricalWeights, obsTuningBins, ...)` -> `float` | 12 | Compute phase-invariant, master-gain-invariant, tuning-compensated CQT magnitude residual: |
| `evaluateDirtySlicesMusescore` | `(dirtySlices, fullAudio, sampleRate, baseGraph, preset, cqtCfg, ...)` -> `tuple[dict[int, float], list[ResidualBar]]` | 7 | Render ONLY `dirty_slices` in a single batched `MuseScore4.exe -j batch.json` invocation, |

---**Navigation:** [Wiki Home](Home.md) | Prev: [40. Bus Discrete Refiner & Note Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md) | Next: [42. RopeTree Structure & Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md)
