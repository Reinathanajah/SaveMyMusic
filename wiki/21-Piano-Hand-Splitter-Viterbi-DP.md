# 21. Piano Hand Splitter (Beam-Viterbi DP)

> Anatomical two-hand separation for 88-key solo piano in `PianoHandSplitter.py`.

## Ergonomic Hand Separation Problem

A fixed split point (such as Middle C `MIDI 60`) fails catastrophically on virtuoso piano repertoire where the right hand descends into the bass clef or the left hand crosses over into treble arpeggios. `engine/spectral/PianoHandSplitter.py` solves RH/LH assignment as a **Beam-Viterbi Dynamic Program** over simultaneous onset clusters.

## Cost Model (`_handPartitionCost`)

At each onset cluster $C_t$, candidate partitions $(R_t, L_t)$ are scored against previous hand states $(R_{t-1}, L_{t-1})$ using four ergonomic and musical terms:

1. **Anatomical Span Cost**: Strongly penalizes any single hand span exceeding a comfortable 10th (`16` semitones) and forbids impossible chords exceeding `19` semitones unless forced.
2. **Voice-Leading Continuity**: Rewards smooth hand-centroid motion from $t-1 \to t$, keeping rapid arpeggio cascades (such as *Winter Wind* right-hand chromatic sextuplets) locked to one hand even when sweeping below C4.
3. **Hand-Crossing & Register Prior**: Mildly prefers `mean(R_t) >= mean(L_t)` and anchors bass octaves (`<= MIDI 48`) to `piano_lh` and high treble (`>= MIDI 76`) to `piano_rh`.
4. **Velocity & Dynamic Seeding (`_velocityToInitialDynamic`)**: Initializes per-note dynamic marks cleanly from raw Transkun velocities before GlobalController phrase shaping.

Verified in `tests/test_sprint7_hand_articulation_populis_key.py` on both synthetic RH/LH crossover cascades and real Chopin *Winter Wind* (`hand_split_accuracy > 96%`).

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/spectral/PianoHandSplitter.py` | `engine.spectral.PianoHandSplitter` | 428 | 11 | 0 | 19 |

### `engine/spectral/PianoHandSplitter.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `splitPianoHandsDp` | `(rawNotes, rhId, lhId, clusterWindowSec, beamWidth, prior)` -> `list[NoteEvent]` | 6 | Sprint 7 (`F15`) Voice-Stream Continuity Beam-Viterbi Ergonomic Piano Hand Splitter: |

---**Navigation:** [Wiki Home](Home.md) | Prev: [20. Neural Piano (Transkun V2) Frontend](20-Neural-Piano-Transkun-Frontend.md) | Next: [22. Neural Orchestra (YourMT3+ MoE)](22-Neural-Orchestra-YourMT3-Frontend.md)
