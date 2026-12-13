# 36. Phrase Timbre Dynamics & Regularized LSQ Mixer

> Top-down centroid/RMS phrase dynamics (`PhraseDynamics.py`) and SciPy bounded ridge LSQ mixer solver (`DynamicMixerSolver.py`).

## Timbre-First Dynamic Classification (`PhraseDynamics.py`)

Loudness in acoustic music changes both **amplitude (RMS)** and **spectral brightness (centroid)**. `engine/synthesis/PhraseDynamics.py` assigns phrase-level dynamics (`pp`, `p`, `mp`, `mf`, `f`, `ff`) by fusing:
- Global phrase RMS loudness (`72%`) and note velocity / spectral centroid contrast (`28%`),
- Multi-bar hysteresis (`2-3` bars) to prevent erratic note-by-note dynamic flickering,
- Explicit *subito* contrast guards so sudden *sfz* / *subito p* shifts are preserved instantaneously.

## Bounded Ridge LSQ Mixer Solver (`DynamicMixerSolver.py`)

When multi-instrument ensemble loudness balance cannot be explained by symbolic dynamics alone (e.g., close-mic'd Violin over distant Cello), `solveDynamicsAndMixer` constructs per-instrument predicted spectral matrices $X_i$ and solves a **bounded Tikhonov-regularized least-squares** problem via `scipy.optimize.lsq_linear`:

$$\min_{g \in [0.25, 2.50]^M} \; \left\| \sum_{i=1}^M g_i X_i - Y_{\text{obs}} \right\|_2^2 + \lambda_{\text{ridge}} \|g - \mathbf{1}\|_2^2$$

### Smart Mixer Bypass

If symbolic dynamics alone (`g = 1.0`) already match target ensemble loudness within `mixerBypassTolerance = 12%`, `DynamicMixerSolver` sets `mixerBypassed = True` and leaves all MusicXML `<volume>` sliders clean at unity (`1.0`).

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/synthesis/PhraseDynamics.py` | `engine.synthesis.PhraseDynamics` | 180 | 15 | 0 | 7 |
| `engine/synthesis/DynamicMixerSolver.py` | `engine.synthesis.DynamicMixerSolver` | 394 | 14 | 0 | 13 |

### `engine/synthesis/PhraseDynamics.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `estimatePhraseDynamics` | `(notes, audio, preset, sampleRate, tempoBpm, timeSigNum, ...)` -> `tuple[list[NoteEvent], dict[str, str]]` | 15 | Gate 4 Global Phrase-Level Dynamic Estimator (pp..ff): |

### `engine/synthesis/DynamicMixerSolver.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `estimateTimbreDynamics` | `(notes, audio, preset, store, cqtCfg, dynamicRef)` -> `tuple[list[NoteEvent], dict[str, str]]` | 8 | Top-down timbre dynamic assignment (pp..ff): |
| `solveDynamicsAndMixer` | `(graph, audio, preset, store, cqtCfg, synthCfg, ...)` -> `tuple[CandidateNoteGraph, MixerSolution]` | 14 | Two-stage Dynamics + Mixer Balance Solver: |

---**Navigation:** [Wiki Home](Home.md) | Prev: [35. Articulation FSM (Look-Ahead)](35-Articulation-FSM-Lookahead.md) | Next: [37. Sphere Emotional Manifold](37-Sphere-Emotional-Manifold.md)
