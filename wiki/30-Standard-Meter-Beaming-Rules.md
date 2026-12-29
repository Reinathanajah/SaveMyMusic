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

`BeamingRules.py` partitions each measure into **canonical metric beam groups** `G_m` determined by `(timeSigNum, timeSigDen)` across simple (`2/4, 3/4, 4/4`), compound (`6/8, 9/8, 12/8`), and additive asymmetric (`5/4, 5/8, 7/8`) meters:

$$
\text{groupIndex}(q) = \left\lfloor \frac{q}{D_{\text{group}}(\texttt{timeSigNum}, \texttt{timeSigDen})} \right\rfloor
$$

- **Tuplet & Metric Boundary Preservation**: Never beams across half-bar boundaries in `4/4` or across compound dotted-quarter beats in `6/8`/`9/8`, and isolates tuplet beam brackets cleanly by `(tupletKey, groupIndex)`.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 3: Conductor & Engraving**
- **Owned Tree Nodes**: `1` module(s) (`BeamingRules.py`)
- **Graphify Community Membership**: `Community 65`
- **Live AST Footprint**: `15` Graphify symbol nodes, `117` incident edges, **`0` circular imports**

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
| `tests/test_beaming_rules_unit.py` | `11` |
| `tests/test_rhythm_quantizer.py` | `10` |
| `tests/test_engraving_layout_pass_unit.py` | `5` |
| `tests/test_sprint6_zero_loss_quantizer.py` | `5` |
| `tests/test_bar_grid_ssot.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/conductor/BeamingRules.py` | `engine.conductor.BeamingRules` | `291` | `14` | `C65` | `117` | `2` | `1` | `2` / `10` |

### `engine/conductor/BeamingRules.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_BEAM_LEVELS` | `L5` | `{'eighth': 1, '16th': 2, '32nd': 3, '64th': 4, '128th': 5}` |
| `_ADDITIVE_GROUP_TABLE` | `L13` | `{1: (1,), 2: (2,), 4: (2, 2), 5: (3, 2), 7: (2, 2, 3), 8: (3, 3, 2), 10: (3, 3, 2, 2), 11: (3, 3, 3, 2)}` |

#### Classes & Complete Data Contracts

##### `BeamableToken` (`L26`) — Single emitted non-chord rhythmic slot inside one voice of one measure.

| Field | Type | Default |
|---|---|---|
| `startDiv` | `int` | `-` |
| `durationDiv` | `int` | `-` |
| `noteType` | `str` | `-` |
| `isRest` | `bool` | `False` |
| `tupletGroup` | `str \| int \| None` | `None` |
| `breakBefore` | `bool` | `False` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__post_init__` | **public** | `L36` | `3` | `() -> None` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_beamLevel` | internal | `L43` | `1` | `(noteType) -> int` | - |
| `_tupletKey` | internal | `L47` | `3` | `(tok) -> object` | - |
| `_additiveUnitCounts` | internal | `L57` | `6` | `(timeSigNum) -> list[int]` | - |
| `meterBeatGroupsDivs` | **public** | `L74` | `8` | `(timeSigNum, timeSigDen, divisions) -> list[tuple[int, int]]` | Return standard musical engraving beaming groups `(startDiv, endDiv)` for one measure. |
| `_groupIndexForToken` | internal | `L112` | `4` | `(token, groups) -> int` | - |
| `_collectBeamableRuns` | internal | `L124` | `14` | `(tokens, groups) -> list[tuple[list[int], int]]` | Identify contiguous, same-group, same-tuplet runs of beamable non-rest tokens (chronologically sorted). |
| `_beamValueForPosition` | internal | `L170` | `9` | `(pos, prevHas, nextHas, *, preferForward) -> str` | - |
| `_secondaryBreakUnit` | internal | `L187` | `4` | `(groupLen, divisions, maxLvl) -> int` | - |
| `_shouldBreakSecondary` | internal | `L195` | `5` | `(level, prevTok, curTok, g0, secUnit) -> bool` | - |
| `_preferForwardHook` | internal | `L211` | `8` | `(pos, runLen, tok, prevTok, nextTok, g0, hookUnit) -> bool` | - |
| `_annotateRunBeams` | internal | `L234` | `12` | `(run, tokens, out, groupSpan, divisions) -> None` | Assign beam values for every beam level (1=eighth .. 5=128th) inside one contiguous run. |
| `computeMeasureBeams` | **public** | `L270` | `4` | `(tokens, timeSigNum, timeSigDen, divisions) -> list[list[tuple[int, str]]]` | Compute MusicXML `<beam number="level">begin\\|continue\\|end\\|forward hook\\|backward hook</beam>` annotations for each token in `tokens`. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [29. Voice Slot Cleaner & Chord Collapsing](29-Voice-Slot-Cleaner-And-Chord-Collapsing.md) | Next: [31. 2D R-Tree Conductor & Circle-2 Promotion](31-Conductor-2D-RTree-And-Circle2-Promotion.md)
