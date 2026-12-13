# 17. Meter, Downbeat Alignment & Final Cadence Allargando

> Downbeat phase inference, structural tempo-change markers, and post-concert applause / cadence barline alignment in `MeterTempoMap.py`.

## Metrical Downbeat & Tempo Map Assembly

Once raw beat times are extracted, `engine/structure/MeterTempoMap.py` converts them into a score-ready metrical structure:

1. **Downbeat Phase Inference**: Scores every candidate bar phase offset $r \in \{0..M-1\}$ against bass harmonic-change density, chord-root stability, and macro-regime cliff alignment (ensuring a *Lento -> Allegro* cliff lands strictly on Beat 1 of a new measure).
2. **Tempo-Change Event Extraction (`TempoChangeEvent`)**: Emits clean editorial metronome transitions (e.g., `Lento`, `Allegro`) at verified macro cliffs rather than cluttering every measure with noisy BPM labels.
3. **Final Cadence *Allargando* & Post-Concert Applause Guard (`_alignFinalCadenceAllargando`)**:
   - Detects dramatic final-bar ritardando/fermata deceleration so the final tonic chord aligns cleanly on the last measure's downbeat rather than spilling into phantom trailing bars.
   - Rejects post-concert audience applause tails so closing cadences stay crisp (verified in `tests/test_wp1_stateless_dual_sphere.py`: exact `96/96` bars on Kissin *Winter Wind*, Bar 96 `<= 3` attacks, `F1 >= 0.85`).

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/structure/MeterTempoMap.py` | `engine.structure.MeterTempoMap` | 310 | 12 | 0 | 14 |

### `engine/structure/MeterTempoMap.py`
---**Navigation:** [Wiki Home](Home.md) | Prev: [16. Bar-Phase DP Beat Tracker](16-Bar-Phase-DP-Beat-Tracker.md) | Next: [18. Key Viterbi HMM & Form Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md)
