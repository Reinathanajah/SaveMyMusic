# 15. Unbiased Tempogram & Motor Subdivision Clock

> Octave-unbiased Viterbi tempogram tracking and motor-rhythm subdivision clock inference in `TempogramViterbi.py`.

## Solving the Tempo Octave-Drift Problem

Standard librosa tempograms exhibit a well-known harmonic bias: during rapid continuous 16th-note or sextuplet motor passages, the highest autocorrelation peak shifts up by `1.5x` or `2.0x` (e.g., drifting from 128 BPM up to 170-187 BPM, inflating a 96-bar work into 112+ bars).

`engine/structure/TempogramViterbi.py` solves this via three coupled mechanisms:

1. **Octave-Unbiased Local Autocorrelation Tempogram**: Penalizes spurious harmonic over-multiples when strong sub-harmonic bar-level periodicity (4-beat or 3-beat bass anchors) is present.
2. **Motor Subdivision Clock Detection**: Analyzes the inter-onset interval (IOI) histogram of dense notes to identify the finest repeating motor pulse (e.g., 6 notes/beat for sextuplets or 4 notes/beat for 16ths) and maps it back to the true quarter-note tactus.
3. **Viterbi Continuous Tempo Trajectory**: Solves a dynamic-programming path across BPM states with smoothness transition costs broken cleanly at macro-regime cliffs (`Lento -> Allegro`), yielding a continuous per-second tempo trajectory immune to single-bar rubato spikes.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/structure/TempogramViterbi.py` | `engine.structure.TempogramViterbi` | 395 | 15 | 0 | 12 |

### `engine/structure/TempogramViterbi.py`
---**Navigation:** [Wiki Home](Home.md) | Prev: [14. Hybrid Onset Envelopes & Regimes](14-Hybrid-Onset-Envelopes-And-Macro-Regimes.md) | Next: [16. Bar-Phase DP Beat Tracker](16-Bar-Phase-DP-Beat-Tracker.md)
