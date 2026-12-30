# 14. Hybrid Onset Envelopes & Macro Tempo Regimes

> 100 Hz acoustic + symbolic onset fusion and structural tempo-cliff detection (e.g., Lento -> Allegro) in `OnsetEnvelopes.py`.

## Hybrid 100 Hz Acoustic + Symbolic Onset Curve

In dense solo piano (such as Chopin *Winter Wind* Op. 25 No. 11) or legato orchestral strings, pure acoustic spectral flux suffers from reverberant smearing during fast 16th/sextuplet passages, while pure symbolic note density misses bass accent energy. `engine/structure/OnsetEnvelopes.py` fuses both signals onto a common `100 Hz` (`10 ms/frame`) grid:

- **Acoustic Spectral Flux + Percussive Energy**: Captures hammer attacks and orchestral downbeat accents directly from the mono PCM waveform.
- **Symbolic Velocity-Weighted Onset Pulses**: Projects `NoteEvent` onsets with bass-register weighting (`midiPitch <= 55`) so structural harmonic changes on Beat 1 stand out sharply against rapid right-hand passagework.

## Macro-Regime Cliff Segmentation

Romantic and classical works frequently shift abruptly between slow introductions and fast main sections (e.g., Bar 1-4 *Lento* at ~58 BPM -> Bar 5 *Allegro con brio* at ~128 BPM). `OnsetEnvelopes.py` computes sliding local note-density and IOI envelopes to detect sharp regime cliffs, enabling the downstream tempogram and beat DP tracker to lock onto each macro tempo regime independently without smearing BPM across the transition barline.

## Mathematical Formulations & 264-Bin Hybrid Onset Envelope + Expressive Pickup Classifier

`OnsetEnvelopes.py` fuses **positive log-CQT spectral flux** `O_flux[t]` (over all `264` bins `A0..C8`), **high-frequency content** `O_hfc[t]`, and **symbolic neural note density** `O_note[t]` into a unified **hybrid onset strength envelope** `O_hyb[t]`:

$$
O_{\text{flux}}[t] = \sum_{k=0}^{263} \max\!\big(0,\; \log(1 + \gamma V_{k,t}) - \log(1 + \gamma V_{k,t-1})\big), \qquad O_{\text{hyb}}[t] = w_{\text{flux}} \tilde{O}_{\text{flux}}[t] + w_{\text{hfc}} \tilde{O}_{\text{hfc}}[t] + w_{\text{note}} \tilde{O}_{\text{note}}[t]
$$

- **Beat-Relative Expressive Pre-Downbeat Bass Pickup (`_classifySingleBassRole`, `P4D-05`)**: Classifies rubato pre-downbeat octave/harmonic pickups strictly in **local beat-fraction coordinates** (never raw seconds!) so pickups stay invariant from Adagio to Presto:

$$
\text{pickup}(i) \iff \Delta t_{\text{next}} < 0.36 \;\land\; \Delta t_{\text{prev}} \ge 1.20 \;\land\; \Delta t_{\text{next}} < 0.35\,\Delta t_{\text{prev}} \;\land\; \Delta t_{\text{next2}} \ge 0.22 \;\land\; \text{resolvesOctaveOrHarmony}(i, i+1)
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 1.5: Structure & Meter**
- **Owned Tree Nodes**: `1` module(s) (`OnsetEnvelopes.py`)
- **Graphify Community Membership**: `Community 28`, `Community 186`
- **Live AST Footprint**: `29` Graphify symbol nodes, `256` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_structure_BeatTracker_py["BeatTracker.py (11)"]
    UP_engine_structure_MotorTempoClock_py["MotorTempoClock.py (3)"]
    UP_engine_structure_TempogramViterbi_py["TempogramViterbi.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_structure_OnsetEnvelopes_py["OnsetEnvelopes.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (17)"]
  end
  UP_engine_structure_BeatTracker_py --> OW_engine_structure_OnsetEnvelopes_py
  UP_engine_structure_MotorTempoClock_py --> OW_engine_structure_OnsetEnvelopes_py
  UP_engine_structure_TempogramViterbi_py --> OW_engine_structure_OnsetEnvelopes_py
  OW_engine_structure_OnsetEnvelopes_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/structure/BeatTracker.py` | `11` | [16-Bar-Phase-DP-Beat-Tracker](16-Bar-Phase-DP-Beat-Tracker.md) |
| `engine/structure/MotorTempoClock.py` | `3` | [15-Unbiased-Tempogram-And-Subdivision-Clock](15-Unbiased-Tempogram-And-Subdivision-Clock.md) |
| `engine/structure/TempogramViterbi.py` | `3` | [15-Unbiased-Tempogram-And-Subdivision-Clock](15-Unbiased-Tempogram-And-Subdivision-Clock.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `17` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_onset_envelopes_unit.py` | `32` |
| `tests/test_tempogram_viterbi_unit.py` | `10` |
| `tests/test_cp4d_w2_rhythm_structure.py` | `6` |
| `tests/test_w4d_core_remediation.py` | `5` |
| `tests/test_s09_5a_forensic_repairs.py` | `3` |
| `tests/test_t4_meter_tempo_stabilization.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/structure/OnsetEnvelopes.py` | `engine.structure.OnsetEnvelopes` | `536` | `14` | `C28` | `256` | `5` | `0` | `0` / `28` |

### `engine/structure/OnsetEnvelopes.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_AUDIO_RMS_FLOOR` | `L12` | `0.0005` |
| `_CHROMA_REL_RMS_GATE` | `L13` | `0.008` |
| `_CHROMA_REL_NORM_GATE` | `L14` | `0.02` |
| `_RAPID_RUN_RESET_GAP_SEC` | `L15` | `0.5` |
| `_RAPID_LEAP_MIN_IOI_SEC` | `L16` | `0.065` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateRates` | internal | `L19` | `11` | `(sampleRate, fps, nFrames) -> tuple[int, int]` | - |
| `_sanitizeAudioMono` | internal | `L29` | `10` | `(audio) -> np.ndarray` | Convert 1D or 2D (N, C)/(C, N) audio to finite 1D float32 mono without 2x float64 copies. |
| `_filterMusicalNotes` | internal | `L56` | `6` | `(notes) -> list[NoteEvent]` | Exclude Track-B advisory red notes and notes with non-finite/negative timestamps. |
| `_clusterNoteOnsets` | internal | `L64` | `6` | `(notes, windowSec) -> list[tuple[float, list[NoteEvent]]]` | - |
| `_computeAcousticOnsetEnv` | internal | `L86` | `5` | `(audio, sampleRate, nFrames, fps) -> np.ndarray` | - |
| `_tagBassClusters` | internal | `L106` | `14` | `(clusters) -> tuple[list[bool], list[int]]` | - |
| `_computeDeepPitchCeil` | internal | `L128` | `5` | `(clusters, bassIndices) -> int` | - |
| `_bassNeighborIois` | internal | `L136` | `4` | `(bi, bassIndices, clusters) -> tuple[float, float, float]` | - |
| `_estimateLocalBassSpb` | internal | `L145` | `7` | `(bi, bassIndices, clusters) -> float` | - |
| `_resolvesOctaveOrHarmony` | internal | `L164` | `5` | `(curGrp, nxtGrp) -> bool` | - |
| `_isExpressiveBassPickup` | internal | `L170` | `7` | `(bi, bassIndices, clusters, dtPrev, dtNext, dtNext2, localSpb) -> bool` | - |
| `_isRapidBassLeap` | internal | `L182` | `5` | `(bi, bassIndices, clusters, dtPrev, deepPitchCeil) -> bool` | - |
| `_classifySingleBassRole` | internal | `L188` | `13` | `(bi, bassIndices, clusters, bassRole, inRapidRun, deepPitchCeil, localSpb) -> tuple[str, bool]` | - |
| `_classifyBassClusterRoles` | internal | `L207` | `2` | `(clusters) -> tuple[list[bool], dict[int, str]]` | Two-sided look-ahead bass role classifier (`pickup` / `anchor` / `rapid_leap` / `rapid`). |
| `_accumulateBassRole` | internal | `L219` | `8` | `(role, minPitch, prevAnchorPitch, deepPitchCeil, meanVel, chordBoost) -> tuple[float, float,...` | Compute additive (symBass, symDeep) contribution and next prevAnchorPitch for one bass cluster. |
| `_accumulateSymbolicEnvelopes` | internal | `L237` | `10` | `(clusters, bassFlags, bassRole, nFrames, fps) -> tuple[np.ndarray, np.ndarray, np.ndarray]` | - |
| `_smoothAndNormEnv` | internal | `L266` | `2` | `(arr, sigma) -> np.ndarray` | - |
| `_buildHybridEnvelopes` | internal | `L272` | `6` | `(audio, sampleRate, notes, fps) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, lis...` | Build synchronized acoustic + symbolic beat/bass/deep-bass accent envelopes (default 100 Hz). |
| `_buildHarmonicChangeEnvelope` | internal | `L292` | `9` | `(audio, sampleRate, nFrames, fps, tuning) -> np.ndarray` | Compute energy-gated beat-scale harmonic chroma-change novelty curve (hiss-immune & tuning-aware). |
| `_extractOnsetTimes` | internal | `L353` | `10` | `(clusters, audioEnv, fps) -> np.ndarray` | - |
| `_refineRegimeCliffTime` | internal | `L366` | `11` | `(cTimes, tCand) -> float` | - |
| `_computeDensityJumpScores` | internal | `L391` | `4` | `(cTimes, tGrid, win) -> np.ndarray` | Vectorized O(G log N) density-jump scoring via np.searchsorted. |
| `_isRealRegimeTransition` | internal | `L412` | `3` | `(cTimes, tSplit) -> bool` | Confirm genuine tempo/texture change across tSplit by ignoring grand-pause gaps >= 2.0 s. |
| `_suppressRegimeScore` | internal | `L425` | `3` | `(scoresWork, bestI, tExact, step, accepted, minSepSec) -> None` | - |
| `_acceptRegimeBoundary` | internal | `L437` | `4` | `(cTimes, tExact, durationSec, boundaries, minSepSec) -> bool` | - |
| `_detectMacroRegimes` | internal | `L445` | `12` | `(durationSec, clusters, audioEnv, fps) -> list[tuple[float, float, float]]` | Detect sharp structural tempo/texture regime transitions (e.g. Lento -> Allegro). |
| `_extractPrimaryAnchors` | internal | `L477` | `7` | `(arr, minBeatDt) -> list[float]` | - |
| `_coalesceSparseBeatAnchors` | internal | `L494` | `11` | `(cT) -> tuple[np.ndarray, np.ndarray]` | Drop decorative dotted-16th pickups and subdivide sustained half/whole notes into virtual quarter beats. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [13. Silence Segmentation & Meter Tempo](13-Silence-Segmentation-And-Meter-Tempo.md) | Next: [15. Unbiased Tempogram & Subdivision Clock](15-Unbiased-Tempogram-And-Subdivision-Clock.md)
