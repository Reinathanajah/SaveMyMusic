# 33. Tempo Wave Smoother & Dual-Entity Sphere Hairpins

> Connected beat-tempo/energy wave smoothing (`TempoWaveSmoother.py`) and Dual-Entity Print/Perform hairpins (`SphereHairpinBuilder.py`).

## Connected Tempo & Energy Wave Smoothing (`TempoWaveSmoother.py`)

Raw beat-to-beat durations fluctuate slightly from micro-rubato and onset jitter. `TempoWaveSmoother.py`:
- Computes smooth, connected beat-level tempo waves (`beatTemposBpm`) while preserving **sudden tempo breakpoints** (e.g., *Lento -> Allegro* cliffs) and **sudden dynamic breakpoints** (*subito ff* / *subito p*) without blurring across structural edges.
- Maps continuous acoustic RMS envelopes through an **empirical MuseSounds Core inverse dynamics curve**, translating target dB loudness into exact MuseScore 4 dynamic steps (`ppp..fff`) and per-note playback velocity percentages so MuseSounds playback reproduces the concert recording's true macro dynamic arc.

## Dual-Entity 3D Sphere Hairpins (`SphereHairpinBuilder.py`)

Studio engraving and realistic acoustic playback have opposing needs:
- **Engraving (`Sphere_Print`, `hidden=False`)**: A performer wants clean, readable crescendo/diminuendo wedges at major phrase swells (typically `14-40` visible hairpins in a 96-bar Etude).
- **Acoustic Playback (`Sphere_Perform`, `hidden=True`)**: MuseSounds Core interpolates dynamic loudness continuously along hidden hairpins between inflection knots, eliminating blocky step-function loudness jumps between bars.

`buildDualEntitySphereHairpins` generates BOTH streams cleanly while enforcing the **strict interior dynamic invariant**: no hidden dynamic mark is ever emitted strictly inside an active `<HairPin>` span (`hidden_dyn_inside_hairpin == 0`, verified directly on `.mscx` XML inside `.mscz` archives in `tests/test_wp1_stateless_dual_sphere.py`).

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/conductor/TempoWaveSmoother.py` | `engine.conductor.TempoWaveSmoother` | 373 | 13 | 0 | 14 |
| `engine/conductor/SphereHairpinBuilder.py` | `engine.conductor.SphereHairpinBuilder` | 314 | 14 | 0 | 12 |

### `engine/conductor/TempoWaveSmoother.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `solveMusesoundsInverseBeatDynamics` | `(notes, pedals, beatSpans, smoothBeatRmsDb, suddenBeats, suddenBars, ...)` -> `tuple[list[str], int]` | 7 | Sprint 2 Empirical MuseSounds Core Inverse Transfer Solver (`<dynamics print-object="no">`). |

### `engine/conductor/SphereHairpinBuilder.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `buildDualEntitySphereHairpins` | `(beatPlaybackDynamics, beatSpans, smoothBeatRmsDb, printedBarDyns, suddenBeats, suddenBars, ...)` -> `tuple[list[HairpinEvent], int, int, int]` | 9 | WP1 Dual-Entity 3D Sphere (`Sphere_Print` + `Sphere_Perform`) Hairpin & Knot Synthesizer. |
| `syncDualEntitySphereHairpins` | `(graph, audio, preset, sampleRate)` -> `CandidateNoteGraph` | 11 | Re-synchronize `Sphere_Print` + `Sphere_Perform` hairpins after F25 RMS calibration. |
| `reconcileHairpinsToCalibratedDynamics` | `(graph)` -> `CandidateNoteGraph` | 14 | Drop hairpins contradicting calibrated knot dynamics and refresh surviving hairpin labels. |

---**Navigation:** [Wiki Home](Home.md) | Prev: [32. GlobalController Routing Policy](32-GlobalController-Routing-Policy.md) | Next: [34. Populis Consensus & RMS Calibrator](34-Populis-Consensus-And-RMS-Gain-Calibrator.md)
