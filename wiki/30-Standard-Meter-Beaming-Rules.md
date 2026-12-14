# 30. Standard Meter Beaming Rules

> Deterministic music-engraving beaming engine for simple, compound, and tuplet meters in `BeamingRules.py`.

## Engraving Grammar for Note Beaming

Standard orchestral and piano engraving breaks beams strictly at metrical beat boundaries (including the "invisible barline" between Beat 2 and Beat 3 in `4/4` time, dotted-quarter groups in `6/8`, `9/8`, `12/8`, and unbroken 6-note groups for `6:4` sextuplets).

`engine/conductor/BeamingRules.py` operates on sequential `BeamableToken(startDiv, durDivs, noteType, isRest)` streams per measure and emits exact MusicXML `<beam number="k">begin|continue|end|forward hook|backward hook</beam>` directives across beam levels `1` (8th), `2` (16th), and `3` (32nd):

- **Simple Meters (`4/4`, `3/4`, `2/4`)**: Groups eighth and sixteenth beams strictly within beat boundaries (or half-bar `48`-div spans in `4/4` for pure eighth groups without crossing Beat 3).
- **Compound Meters (`6/8`, `9/8`, `12/8`)**: Groups beams in `3`-eighth (`36`-div) compound beats.
- **Sextuplets & Triplets**: Keeps `6:4` sextuplet 16ths (`4` divs each) cleanly beamed per quarter beat without fragmented broken hooks.
- **Rests**: Strictly break primary and secondary beams at every rest token.

## Mathematical Formulations & Metric Beat-Group Beaming

`BeamingRules.py` partitions each measure into **canonical metric beam groups** `G_m` determined by `(timeSigNum, timeSigDen)`:

$$
\text{groupIndex}(q) = \left\lfloor \frac{q}{D_{\text{group}}(\texttt{timeSigNum}, \texttt{timeSigDen})} \right\rfloor
$$

- **Compound vs Simple Meter**: Compound meters (`6/8`, `9/8`, `12/8`) group by **dotted quarters** (`3` eighths), whereas simple meters (`2/4`, `3/4`, `4/4`) break beams strictly across **half-bar and beat boundaries** so eighth/sixteenth/sextuplet beams stay sight-readable.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 3: Conductor & Engraving**
- **Owned Tree Nodes**: `1` module(s) (`BeamingRules.py`)
- **Graphify Community Membership**: `Community 51`
- **Live AST Footprint**: `8` Graphify symbol nodes, `60` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_export_MeasureXMLEmitter_py["MeasureXMLEmitter.py (6)"]
    UP_engine_conductor___init___py["__init__.py (4)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_conductor_BeamingRules_py["BeamingRules.py"]
  end
  UP_engine_export_MeasureXMLEmitter_py --> OW_engine_conductor_BeamingRules_py
  UP_engine_conductor___init___py --> OW_engine_conductor_BeamingRules_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/export/MeasureXMLEmitter.py` | `6` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/conductor/__init__.py` | `4` | [27-Grid-Viterbi-DP-Quantizer](27-Grid-Viterbi-DP-Quantizer.md) |

### Downstream Dependencies & Callees (`engine/`)

- **Leaf foundation module**: depends only on Python stdlib / scientific libraries (`numpy`, `scipy`, `librosa`, `pydantic`).

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_rhythm_quantizer.py` | `7` |
| `tests/test_sprint6_zero_loss_quantizer.py` | `5` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/conductor/BeamingRules.py` | `engine.conductor.BeamingRules` | `152` | `11` | `C51` | `60` | `1` | `1` | `2` / `4` |

### `engine/conductor/BeamingRules.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_BEAM_LEVELS` | `L5` | `{'eighth': 1, '16th': 2, '32nd': 3}` |

#### Classes & Complete Data Contracts

##### `BeamableToken` (`L13`) — Single emitted non-chord rhythmic slot inside one voice of one measure.

| Field | Type | Default |
|---|---|---|
| `startDiv` | `int` | `-` |
| `durationDiv` | `int` | `-` |
| `noteType` | `str` | `-` |
| `isRest` | `bool` | `False` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `meterBeatGroupsDivs` | **public** | `L22` | `7` | `(timeSigNum, timeSigDen, divisions) -> list[tuple[int, int]]` | Return standard musical engraving beaming groups (start_div, end_div) for one measure. |
| `_groupIndexForToken` | internal | `L58` | `4` | `(token, groups) -> int` | - |
| `_collectBeamableRuns` | internal | `L69` | `11` | `(tokens, groups) -> list[list[int]]` | Identify contiguous runs of beamable non-rest tokens strictly inside the same beat group. |
| `_beamValueForPosition` | internal | `L99` | `8` | `(pos, prevHas, nextHas) -> str` | - |
| `_annotateRunBeams` | internal | `L110` | `7` | `(run, tokens, out) -> None` | Assign beam values for every beam level (1 = eighth, 2 = 16th, 3 = 32nd) inside one run. |
| `computeMeasureBeams` | **public** | `L131` | `4` | `(tokens, timeSigNum, timeSigDen, divisions) -> list[list[tuple[int, str]]]` | Compute MusicXML `<beam number="level">begin\\|continue\\|end\\|forward hook\\|backward hook</beam>` annotations for each token in `tokens`. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [29. Voice Slot Cleaner & Chord Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) | Next: [31. 2D R-Tree Conductor & Circle-2 Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md)
