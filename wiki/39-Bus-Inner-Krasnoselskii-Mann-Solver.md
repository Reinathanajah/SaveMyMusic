# 39. Bus Inner Krasnoselskii-Mann (I/2) Fixed-Point Solver

> Contractive non-oscillatory inner fixed-point solver (`BusInnerSolver.py`) executing in under 50 ms/bar on CPU.

## Why Krasnoselskii-Mann Damping ($\lambda = 0.5$)?

Undamped Gauss-Seidel or alternating projection updates ($\lambda = 1.0$) on overlapping polyphonic templates can oscillate between competing chord voicings or shared harmonics. `engine/synthesis/BusInnerSolver.py` applies a **Krasnoselskii-Mann averaged fixed-point operator**:

$$x^{(k+1)} = (1 - \lambda) x^{(k)} + \lambda T\!\left(x^{(k)}\right), \quad \lambda \in (0, 1), \text{ default } \lambda = 0.5$$

By the Krasnoselskii-Mann fixed-point theorem for nonexpansive operators $T$, half-averaging ($I/2$) guarantees **asymptotic regularity** $\|x^{(k+1)} - x^{(k)}\| \to 0$ and eliminates 2-cycle oscillation on densely voiced piano chords and reverberant passages.

## Performance & Convergence Guarantees

- Operates strictly on precomputed `HotSpectralDB` float64 slices and unit templates in RAM (`< 50 ms/bar` on CPU).
- Clean bars whose initial weighted CQT residual already sits below `cleanFreezeResidual` are frozen immediately (`0` inner iterations), focusing CPU budget exclusively on dirty bars.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/synthesis/BusInnerSolver.py` | `engine.synthesis.BusInnerSolver` | 379 | 14 | 0 | 7 |

### `engine/synthesis/BusInnerSolver.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `runInnerFastBusBar` | `(barNotes, measureNumber, barStartSec, barEndSec, hotDb, multiBasis, ...)` | 11 | Execute the complete Inner Fast Bus (`I/2` Krasnoselskii-Mann continuous exchange + |

---**Navigation:** [Wiki Home](Home.md) | Prev: [38. Dual-Clock Bus Architecture & Physics](38-Dual-Clock-Bus-Architecture-And-Physics.md) | Next: [40. Bus Discrete Refiner & Note Recovery](40-Bus-Discrete-Refiner-And-Missing-Note-Recovery.md)
