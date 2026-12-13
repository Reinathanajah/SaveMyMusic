# 14. Hybrid Onset Envelopes & Macro Tempo Regimes

> 100 Hz acoustic + symbolic onset fusion and structural tempo-cliff detection (e.g., Lento -> Allegro) in `OnsetEnvelopes.py`.

## Hybrid 100 Hz Acoustic + Symbolic Onset Curve

In dense solo piano (such as Chopin *Winter Wind* Op. 25 No. 11) or legato orchestral strings, pure acoustic spectral flux suffers from reverberant smearing during fast 16th/sextuplet passages, while pure symbolic note density misses bass accent energy. `engine/structure/OnsetEnvelopes.py` fuses both signals onto a common `100 Hz` (`10 ms/frame`) grid:

- **Acoustic Spectral Flux + Percussive Energy**: Captures hammer attacks and orchestral downbeat accents directly from the mono PCM waveform.
- **Symbolic Velocity-Weighted Onset Pulses**: Projects `NoteEvent` onsets with bass-register weighting (`midiPitch <= 55`) so structural harmonic changes on Beat 1 stand out sharply against rapid right-hand passagework.

## Macro-Regime Cliff Segmentation

Romantic and classical works frequently shift abruptly between slow introductions and fast main sections (e.g., Bar 1-4 *Lento* at ~58 BPM -> Bar 5 *Allegro con brio* at ~128 BPM). `OnsetEnvelopes.py` computes sliding local note-density and IOI envelopes to detect sharp regime cliffs, enabling the downstream tempogram and beat DP tracker to lock onto each macro tempo regime independently without smearing BPM across the transition barline.

## Mathematical Formulations & Hybrid Onset Function

`OnsetEnvelopes.py` fuses **positive log-CQT spectral flux** `O_flux[t]`, **high-frequency content** `O_hfc[t]`, and **symbolic neural note density** `O_note[t]` into a unified **hybrid onset strength envelope** `O_hyb[t]`:

$$
O_{\text{flux}}[t] = \sum_{k=0}^{251} \max\!\big(0,\; \log(1 + \gamma V_{k,t}) - \log(1 + \gamma V_{k,t-1})\big)
$$

$$
O_{\text{hyb}}[t] = w_{\text{flux}} \tilde{O}_{\text{flux}}[t] + w_{\text{hfc}} \tilde{O}_{\text{hfc}}[t] + w_{\text{note}} \tilde{O}_{\text{note}}[t]
$$

- **Macro-Regime Segmentation**: Detects sharp **tempo-character transitions** (e.g., *Lento* introduction to *Allegro con fuoco* in Chopin Op. 25 No. 11) via **novelty peaks** in local onset density so downstream DP tracking resets cleanly across regime boundaries.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 1.5: Structure & Meter**
- **Owned Tree Nodes**: `1` module(s) (`OnsetEnvelopes.py`)
- **Graphify Community Membership**: `Community 78`, `Community 83`, `Community 86`
- **Live AST Footprint**: `16` Graphify symbol nodes, `108` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_structure_BeatTracker_py["BeatTracker.py (10)"]
    UP_engine_structure_TempogramViterbi_py["TempogramViterbi.py (5)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_structure_OnsetEnvelopes_py["OnsetEnvelopes.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (11)"]
  end
  UP_engine_structure_BeatTracker_py --> OW_engine_structure_OnsetEnvelopes_py
  UP_engine_structure_TempogramViterbi_py --> OW_engine_structure_OnsetEnvelopes_py
  OW_engine_structure_OnsetEnvelopes_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/structure/BeatTracker.py` | `10` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/structure/TempogramViterbi.py` | `5` | [15-Unbiased-Tempogram-And-Subdivision-Clock](15-Unbiased-Tempogram-And-Subdivision-Clock.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `11` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |

### Verifying Test Suites (`tests/`)

- **Indirectly verified**: exercised via end-to-end pipeline suites (`test_export_roundtrip.py`, `test_stage3b_heatmap_and_ensemble.py`, `test_wp1_stateless_dual_sphere.py`).

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/structure/OnsetEnvelopes.py` | `engine.structure.OnsetEnvelopes` | `336` | `15` | `C86` | `108` | `0` | `0` | `0` / `15` |

### `engine/structure/OnsetEnvelopes.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_clusterNoteOnsets` | internal | `L12` | `6` | `(notes, windowSec) -> list[tuple[float, list[NoteEvent]]]` | - |
| `_computeAcousticOnsetEnv` | internal | `L33` | `4` | `(audio, sampleRate, nFrames, fps) -> np.ndarray` | - |
| `_tagBassClusters` | internal | `L47` | `9` | `(clusters) -> tuple[list[bool], list[int]]` | - |
| `_bassNeighborIois` | internal | `L60` | `4` | `(bi, bassIndices, clusters) -> tuple[float, float, float]` | - |
| `_classifySingleBassRole` | internal | `L73` | `14` | `(bi, bassIndices, clusters, bassRole, inRapidRun) -> tuple[str, bool]` | - |
| `_classifyBassClusterRoles` | internal | `L92` | `2` | `(clusters) -> tuple[list[bool], dict[int, str]]` | Two-sided look-ahead bass role classifier (`pickup` / `anchor` / `rapid_leap` / `rapid`). |
| `_accumulateSymbolicEnvelopes` | internal | `L105` | `15` | `(clusters, bassFlags, bassRole, nFrames, fps) -> tuple[np.ndarray, np.ndarray, np.ndarray]` | - |
| `_smoothAndNormEnv` | internal | `L151` | `2` | `(arr, sigma) -> np.ndarray` | - |
| `_buildHybridEnvelopes` | internal | `L157` | `6` | `(audio, sampleRate, notes, fps) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, lis...` | Build 100 Hz (10 ms) synchronized acoustic + symbolic beat/bass/deep-bass accent envelopes. |
| `_buildHarmonicChangeEnvelope` | internal | `L179` | `6` | `(audio, sampleRate, nFrames, fps) -> np.ndarray` | Compute 100 Hz beat-scale harmonic chroma-change novelty curve. |
| `_extractOnsetTimes` | internal | `L202` | `10` | `(clusters, audioEnv, fps) -> np.ndarray` | - |
| `_refineRegimeCliffTime` | internal | `L214` | `10` | `(cTimes, tCand) -> float` | - |
| `_computeDensityJumpScores` | internal | `L234` | `10` | `(cTimes, tGrid, win) -> np.ndarray` | - |
| `_detectMacroRegimes` | internal | `L249` | `12` | `(durationSec, clusters, audioEnv, fps) -> list[tuple[float, float, float]]` | Detect sharp structural tempo/texture regime transitions (e.g. Lento -> Allegro). |
| `_coalesceSparseBeatAnchors` | internal | `L289` | `14` | `(cT) -> tuple[np.ndarray, np.ndarray]` | Drop decorative dotted-16th pickups and subdivide sustained half-notes into virtual quarter beats. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [13. Silence Segmentation & Meter Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) | Next: [15. Unbiased Tempogram & Subdivision Clock](15-Unbiased-Tempogram-And-Subdivision-Clock.md)
