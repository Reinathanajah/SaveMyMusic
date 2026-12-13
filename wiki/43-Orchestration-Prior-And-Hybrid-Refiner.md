# 43. Empirical Orchestration Prior & Hybrid RopeTree-DNA Loop

> Bayesian co-occurrence/voice-leading prior (`OrchestrationPrior.py`) and neural-mode hybrid RopeTree-DNA loop (`HybridRefiner.py`).

## Empirical Bayesian Orchestration Prior (`OrchestrationPrior.py`)

Acoustic NMF or neural beam search often faces ambiguous overtone ties (e.g., whether an upper partial belongs to Flute or Violin, or whether an inner chromatic tone is a genuine passing note or ghost). `OrchestrationPrior` learns lightweight Laplace-smoothed log-probability tables directly from open-source `.mid`, `.musicxml`, and `.mxl` reference scores (automatically honoring `isHeldOutPath` so blind benchmark pieces never leak into prior training):

- **Pitch Co-Occurrence Log-Prior**: Vertical harmonic interval plausibility across simultaneous voices.
- **Voice-Leading Transition Prior**: Melodic step-vs-leap log-probabilities per instrument.
- **Family Co-Occurrence Prior**: Ensemble doubling habits across `strings`, `woodwinds`, `brass`, `percussion`, `keyboard`.
- **SQLite Persistence**: Cached per `presetName` in `calibration.sqlite` (`orchestration_priors` table).

## Hybrid RopeTree-DNA Loop (`HybridRefiner.py`)

In neural modes (`solo_piano` / `neural_orchestra`), `runHybridRopetreeDnaLoop` integrates the DNA-adapted `OrchestrationPrior`, `RopeTree`, and batched MuseScore 4 / MuseSounds Core dirty-slice rendering:
1. Evaluates all bars against real audio (with Hall RT60 and unwrapped concert tuning compensation) to record 100% bar coverage in `residual_bars` and `slice_residuals`.
2. Refines only flagged dirty slices while keeping clean bars frozen, verifying monotonic CQT residual improvement via real MuseSounds Core renders.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/ropetree/OrchestrationPrior.py` | `engine.ropetree.OrchestrationPrior` | 495 | 13 | 1 | 1 |
| `engine/ropetree/HybridRefiner.py` | `engine.ropetree.HybridRefiner` | 447 | 15 | 1 | 11 |

### `engine/ropetree/OrchestrationPrior.py`
#### Classes & Data Contracts

- **`OrchestrationPrior`**: Lightweight empirical Bayesian co-occurrence & voice-leading prior over orchestral scores.
  - Methods: `fitFromEvents(events, preset, cooccurWindow)`, `fitFromDirectory(scoresDir, preset, enforceHoldout)`, `logProbVoiceLeading(instrumentId, deltaSemitones)`, `logProbCooccurrence(instA, instB, intervalSemitones)`, `scoreNotes(notes, overlapTolSec)`, `saveToSqlite(dbPath)`, `loadFromSqlite(dbPath, presetName)`

### `engine/ropetree/HybridRefiner.py`
#### Classes & Data Contracts

- **`HybridRopeLoopReport`**
  - Fields: `totalMeasures`, `totalSlices`, `dirtySlicesInitial`, `dirtySlicesInspected`, `slicesImproved`, `slicesKeptMonotonic`, `meanBarResidualBefore`, `meanBarResidualAfter`, `meanSliceResidualBefore`, `meanSliceResidualAfter`, `musesoundsRendersExecuted`, `dnaAdaptedPriorChromaticTolerance`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `evaluateFullGraphMusesoundsResiduals` | `(graph, fullAudio, sampleRate, preset, hall, cqtCfg, ...)` -> `tuple[list[ResidualBar], dict[int, float]]` | 15 | Render full graph via MuseScore 4.7.8 + Hall RIR once and score every measure via DTW NNLS. |
| `runHybridRopetreeDnaLoop` | `(graph, fullAudio, sampleRate, preset, store, adaptedPrior, ...)` | 15 | Closed-Loop Adaptive Rope-Tree + DNA-Adapted Prior + MuseSounds Core + Hall RT60. |

---**Navigation:** [Wiki Home](Home.md) | Prev: [42. RopeTree Structure & Coordinator](42-RopeTree-Data-Structure-And-Coordinator.md) | Next: [44. Sparse vEB Tree & Morton Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md)
