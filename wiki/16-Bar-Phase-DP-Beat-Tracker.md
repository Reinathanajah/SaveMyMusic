# 16. 4-State Bar-Phase DP Beat Tracker

> Time-varying dynamic programming beat alignment (`BeatDPTracker.py`) and high-level `BeatTracker.py` facade.

## Time-Varying Bar-Phase Dynamic Programming

Given a time-varying target beat period $P(t) = 60 / \text{BPM}(t)$ from `TempogramViterbi.py`, `engine/structure/BeatDPTracker.py` tracks exact beat timestamps using an Ellis-style dynamic program augmented with explicit **metrical bar-phase state** (`phase in {0, 1, 2, 3}` for `4/4` or `{0, 1, 2}` for `3/4`):

$$C(t, \phi) = O_{\text{phase}}(t, \phi) + \max_{\tau} \left[ C(\tau, (\phi - 1) \bmod M) - \lambda_{\text{tempo}} \left(\log \frac{t - \tau}{P(t)}\right)^2 \right]$$

where Beat 1 (`phase == 0`) rewards strong bass-register harmonic changes and bar-level downbeat accents, while inner beats (`phase > 0`) follow regular subdivisions smoothly across expressive rubato.

## Facade & Fractional Beat Mapping (`BeatTracker.py`)

`engine/structure/BeatTracker.py` exposes:
- `trackDynamicBeatsAndTempo`: Full 4-stage pipeline (`OnsetEnvelopes -> TempogramViterbi -> BeatDPTracker -> MeterTempoMap`) returning `DynamicBeatResult`.
- `mapTimeToFractionalBeat`: Piecewise-linear interpolation mapping any continuous timestamp `t_sec` onto fractional musical beats `b` (anchored strictly to the tracked dynamic beat array `beatTimesSec`, with monotonic extrapolation beyond the first/last beat).

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/structure/BeatDPTracker.py` | `engine.structure.BeatDPTracker` | 215 | 14 | 0 | 7 |
| `engine/structure/BeatTracker.py` | `engine.structure.BeatTracker` | 232 | 15 | 1 | 7 |

### `engine/structure/BeatDPTracker.py`
### `engine/structure/BeatTracker.py`
#### Classes & Data Contracts

- **`DynamicBeatResult`**
  - Fields: `beatTimesSec`, `downbeatBeatIndices`, `timeSigNum`, `timeSigDen`, `globalTempoBpm`, `tempoChanges`, `tempoCurves`, `regimeBoundariesSec`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `trackDynamicBeatsAndTempo` | `(audio, sampleRate, notes, bpmMin, bpmMax)` -> `DynamicBeatResult` | 15 | Gate 2 Hybrid Symbolic + Acoustic Dynamic Beat, Downbeat & Multi-Tempo Tracker. |
| `mapTimeToFractionalBeat` | `(timeSec, beatTimesSec, fallbackTempoBpm)` -> `float` | 6 | Map any continuous audio timestamp `time_sec` into musical beat coordinates via piecewise linear interp. |

---**Navigation:** [Wiki Home](Home.md) | Prev: [15. Unbiased Tempogram & Subdivision Clock](15-Unbiased-Tempogram-And-Subdivision-Clock.md) | Next: [17. Meter, Downbeat & Cadence Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md)
