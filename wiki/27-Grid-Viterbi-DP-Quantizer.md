# 27. Grid Viterbi DP Quantizer

> Bar-adaptive Viterbi dynamic programming across 1/16, 1/12, 1/24 (sextuplet), and 1/32 rhythmic grids in `GridViterbiDP.py`.

## Adaptive Rhythmic Grid Selection

A single fixed 16th-note grid destroys triplets and Chopin/Liszt sextuplets (`1/24`), whereas an unconstrained `1/32` grid turns slight human rubato into unreadable 32nd-note rest soup. `engine/conductor/GridViterbiDP.py` models rhythmic grid selection per measure (and per staff/instrument) as a **4-state Viterbi Dynamic Program** over exact integer division grids (`divisionsPerQuarter = 24`):

| Grid State | Division Step (`div`) | Musical Meaning | Complexity Prior |
|---|---:|---|---|
| `1/16` | `6` | Standard duple 16th-note grid | Baseline (`0.0`) |
| `1/12` | `8` | Triplet 8th-note grid (3 per quarter) | Mild penalty |
| `1/24` | `4` | Sextuplet 16th-note grid (6 per quarter) | Density-gated |
| `1/32` | `3` | Virtuoso 32nd-note subdivision | Density-gated + `dpComplexityPenalty` |

## Objective Formulation

For bar $m$ and candidate grid $g \in \{\text{1/16}, \text{1/12}, \text{1/24}, \text{1/32}\}$:

$$J(m, g) = \text{SnapRMSE}(m, g) + \lambda_{\text{complex}}(g) + \min_{g'} \left[ J(m-1, g') + \lambda_{\text{switch}} \cdot \mathbb{I}[g \neq g'] \right]$$

where `dpSwitchPenalty = 0.025` prevents jittery bar-by-bar oscillation between duple and tuple grids, and Populis thematic motif anchors (`populisPreferredGrids`) reinforce consistent rhythmic notation across recapitulated phrases.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/conductor/GridViterbiDP.py` | `engine.conductor.GridViterbiDP` | 400 | 12 | 0 | 18 |
| `engine/conductor/__init__.py` | `engine.conductor` | 49 | 0 | 0 | 0 |

### `engine/conductor/GridViterbiDP.py`
**Constants:** `DIVISIONS_PER_QUARTER`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `selectOptimalBeatGridsDp` | `(notes, tempoBpm, totalBeats, cfg, beatTimesSec, populisPreferredGrids, ...)` -> `list[GridName]` | 5 | Sprint 6 Per-Staff Deterministic Viterbi DP Beat-Grid Selector over {'1/16', '1/12', '1/24', '1/32'}. |

### `engine/conductor/__init__.py`
---**Navigation:** [Wiki Home](Home.md) | Prev: [26. Eigen Anomalies & Dual-Band Interpolator](26-Eigen-Anomaly-Diagnostics-And-Dual-Band-Interpolator.md) | Next: [28. Rhythm Quantizer & Tie Splitting](28-Rhythm-Quantizer-And-Tie-Splitting.md)
