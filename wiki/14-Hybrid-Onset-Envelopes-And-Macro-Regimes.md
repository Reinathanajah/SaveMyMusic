# 14. Hybrid Onset Envelopes & Macro Tempo Regimes

> 100 Hz acoustic + symbolic onset fusion and structural tempo-cliff detection (e.g., Lento -> Allegro) in `OnsetEnvelopes.py`.

## Hybrid 100 Hz Acoustic + Symbolic Onset Curve

In dense solo piano (such as Chopin *Winter Wind* Op. 25 No. 11) or legato orchestral strings, pure acoustic spectral flux suffers from reverberant smearing during fast 16th/sextuplet passages, while pure symbolic note density misses bass accent energy. `engine/structure/OnsetEnvelopes.py` fuses both signals onto a common `100 Hz` (`10 ms/frame`) grid:

- **Acoustic Spectral Flux + Percussive Energy**: Captures hammer attacks and orchestral downbeat accents directly from the mono PCM waveform.
- **Symbolic Velocity-Weighted Onset Pulses**: Projects `NoteEvent` onsets with bass-register weighting (`midiPitch <= 55`) so structural harmonic changes on Beat 1 stand out sharply against rapid right-hand passagework.

## Macro-Regime Cliff Segmentation

Romantic and classical works frequently shift abruptly between slow introductions and fast main sections (e.g., Bar 1-4 *Lento* at ~58 BPM -> Bar 5 *Allegro con brio* at ~128 BPM). `OnsetEnvelopes.py` computes sliding local note-density and IOI envelopes to detect sharp regime cliffs, enabling the downstream tempogram and beat DP tracker to lock onto each macro tempo regime independently without smearing BPM across the transition barline.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/structure/OnsetEnvelopes.py` | `engine.structure.OnsetEnvelopes` | 336 | 15 | 0 | 15 |

### `engine/structure/OnsetEnvelopes.py`
---**Navigation:** [Wiki Home](Home.md) | Prev: [13. Silence Segmentation & Meter Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) | Next: [15. Unbiased Tempogram & Subdivision Clock](15-Unbiased-Tempogram-And-Subdivision-Clock.md)
