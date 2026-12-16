# 17. Meter, Downbeat Alignment & Final Cadence Allargando

> Downbeat phase inference, structural tempo-change markers, and post-concert applause / cadence barline alignment in `MeterTempoMap.py`.

## Metrical Downbeat & Tempo Map Assembly

Once raw beat times are extracted, `engine/structure/MeterTempoMap.py` converts them into a score-ready metrical structure:

1. **Downbeat Phase Inference**: Scores every candidate bar phase offset $r \in \{0..M-1\}$ against bass harmonic-change density, chord-root stability, and macro-regime cliff alignment (ensuring a *Lento -> Allegro* cliff lands strictly on Beat 1 of a new measure).
2. **Tempo-Change Event Extraction (`TempoChangeEvent`)**: Emits clean editorial metronome transitions (e.g., `Lento`, `Allegro`) at verified macro cliffs rather than cluttering every measure with noisy BPM labels.
3. **Final Cadence *Allargando* & Post-Concert Applause Guard (`_alignFinalCadenceAllargando`)**:
   - Detects dramatic final-bar ritardando/fermata deceleration so the final tonic chord aligns cleanly on the last measure's downbeat rather than spilling into phantom trailing bars.
   - Rejects post-concert audience applause tails so closing cadences stay crisp (verified in `tests/test_wp1_stateless_dual_sphere.py`: exact `96/96` bars on Kissin *Winter Wind*, Bar 96 `<= 3` attacks, `F1 >= 0.85`).

## Mathematical Formulations & Meter Scoring + Cadential Allargando

`MeterTempoMap.py` infers **time signature** `M in {2, 3, 4, 6}` by comparing **periodic bass/harmonic accent autocorrelation** at lag `M` beats against competing meters:

$$
M^* = \arg\max_{M \in \{2,3,4,6\}} \frac{1}{|\mathcal{B}_M|} \sum_{k} \Big( A_{\text{bass}}(kM) + w_{\text{harm}} \Delta C_{\text{chroma}}(kM) \Big)
$$

- **Cadential Allargando Detection**: Phrase-ending **ritardando / fermata stretches** are detected when consecutive **inter-beat intervals** `IBI_k = b_{k+1} - b_k` expand monotonically beyond threshold `rho_allarg`:

$$
\frac{\text{IBI}_k}{\text{median}(\text{IBI}_{k-4:k-1})} \ge \rho_{\text{allarg}} \implies \text{emit } \texttt{allargando / fermata}
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 1.5: Structure & Meter**
- **Owned Tree Nodes**: `1` module(s) (`MeterTempoMap.py`)
- **Graphify Community Membership**: `Community 59`, `Community 66`
- **Live AST Footprint**: `16` Graphify symbol nodes, `103` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_structure_BeatTracker_py["BeatTracker.py (7)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_structure_MeterTempoMap_py["MeterTempoMap.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (15)"]
  end
  UP_engine_structure_BeatTracker_py --> OW_engine_structure_MeterTempoMap_py
  OW_engine_structure_MeterTempoMap_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/structure/BeatTracker.py` | `7` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `15` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_s12_coupled_graph_runner.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/structure/MeterTempoMap.py` | `engine.structure.MeterTempoMap` | `332` | `14` | `C66` | `103` | `0` | `0` | `0` / `15` |

### `engine/structure/MeterTempoMap.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_beatSyncHarmonicChange` | internal | `L12` | `9` | `(beatTimes, audio, sampleRate) -> np.ndarray` | - |
| `_bestPhaseForMeter` | internal | `L33` | `7` | `(combined, m, regimeBoundaryBeats) -> tuple[float, int]` | - |
| `_alignMeterAndDownbeats` | internal | `L47` | `9` | `(beatTimes, envBass, audio, sampleRate, regimeBoundaryBeats, fps) -> tuple[int, int, list[int]]` | Estimate meter (4/4 vs 3/4) and downbeat indices via bass accent + harmonic chroma change. |
| `_computeSmoothBarBpms` | internal | `L81` | `13` | `(bts, timeSigNum, globalBpm, regimeBoundaryBeats) -> tuple[np.ndarray, list[float], list[int]]` | - |
| `_tempoJumpLabel` | internal | `L116` | `4` | `(isJump, curBpm, activeBpm) -> str` | - |
| `_emitTempoChangeEvents` | internal | `L124` | `12` | `(smoothBpms, barStarts, regimeBarBounds) -> list[TempoChangeEvent]` | - |
| `_tempoChangeDirectionByBar` | internal | `L152` | `6` | `(changes) -> dict[int, int]` | Map 0-based measure index -> +1 (faster BPM) / -1 (slower BPM) for metronome changes. |
| `_detectTempoCurves` | internal | `L168` | `14` | `(smoothBpms, barStarts, timeSigNum, regimeBarSet, tempoChanges) -> list[TempoCurveEvent]` | - |
| `_buildPiecewiseTempoMap` | internal | `L214` | `3` | `(beatTimes, timeSigNum, regimeBoundaryBeats) -> tuple[float, list[TempoChangeEvent], list[Te...` | Build clean human-readable MusicXML measure-level `TempoChangeEvent`s and `TempoCurveEvent`s. |
| `_extractClosingCadenceCluster` | internal | `L233` | `6` | `(ordered) -> list[NoteEvent]` | - |
| `_clusterPrecedingRun` | internal | `L246` | `3` | `(preNotes) -> list[list[NoteEvent]]` | - |
| `_isRapidRunToCadence` | internal | `L256` | `10` | `(runClusters, cadCluster) -> bool` | - |
| `_detectClosingCadenceRun` | internal | `L266` | `10` | `(ordered) -> tuple[float, float] \| None` | Return `(t_cad, gap_to_cad)` if the piece ends with a rapid run into a closing cadence, else None. |
| `_rescalePenultimateBar` | internal | `L282` | `8` | `(allBeats, downbeats, dbIdx, tsNum, tAnchor, shift, medDt) -> tuple[list[float], list[int]]` | - |
| `_alignFinalCadenceAllargando` | internal | `L309` | `12` | `(allBeats, downbeats, tsNum, cleanNotes) -> tuple[list[float], list[int]]` | WP1 Generalized Final Cadence *Allargando* Barline Alignment. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [16. Bar-Phase DP Beat Tracker](16-Bar-Phase-DP-Beat-Tracker.md) | Next: [18. Key Viterbi HMM & Form Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md)
