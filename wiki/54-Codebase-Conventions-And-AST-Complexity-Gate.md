# 54. Codebase Naming Conventions & AST Complexity Gate

> Transkun-aligned PascalCase/camelCase architecture, strict McCabe CC <= 15 & LOC <= 550 structural gates, and zero circular imports.

## Transkun-Aligned Naming Standard

To prepare for tight head-to-head integration with **Transkun V2** (whose modules and APIs follow `PascalCase.py` / `camelCase`), the entire SaveMyMusic codebase (`engine/` and `tests/`) enforces a uniform naming specification:

| Element | Convention | Examples |
|---|---|---|
| Package directories | `lowercase` | `engine/spectral/`, `engine/conductor/`, `engine/synthesis/` |
| Module filenames | `PascalCase.py` (except `__init__.py`, `tests/test_*.py`) | `CQTNMF.py`, `GlobalController.py`, `DualClockBus.py`, `MusicXMLWriter.py` |
| Classes | `PascalCase` | `CandidateNoteGraph`, `SparseVEBTree`, `CamelModel`, `DeTailStore` |
| Functions, methods, params, fields, locals | `camelCase` (`_camelCase` private) | `runRecoveryStage2`, `decodeActivationsToNotes`, `midiPitch`, `onsetSec` |
| Constants | `UPPER_SNAKE_CASE` | `PROJECT_ROOT`, `MUSESCORE_FERMATA_STRETCH`, `BLACKBOX_SCHEMA_VERSION` |
| CLI flags / MusicXML tags / SQLite columns / JSON wire aliases | Preserved external standards | `--youtube-codec`, `<time-modification>`, `calibration_templates`, `CamelModel` aliases |

## Automated Structural Quality Gates

Every commit to `main` must pass four automated static checks across all **100 modules** in `engine/`:

1. **File Length Gate**: Every `.py` file strictly `<= 550 LOC` (verified maximum: `549 LOC`, total `29,778 LOC`).
2. **McCabe Cyclomatic Complexity Gate**: Every function and method strictly `<= 15` (verified maximum: `15`, `0` violations).
3. **Standalone Import Gate**: Every single one of the `100` modules in `engine/` imports cleanly standalone in a fresh Python subprocess (`checked=100, failed=0`, zero circular imports).
4. **Naming Compliance Gate**: AST verification confirming `0` bad module names, `0` non-PascalCase classes, `0` snake_case functions/methods, and `0` snake_case model fields.

## Mathematical Formulations & Cyclomatic Complexity Gate

Every function and method `f` in `engine/` is audited by **McCabe's Cyclomatic Complexity** `M(f)` over its control-flow graph `(V, E, P)`:

$$
M(f) = E - N + 2P = 1 + |\text{branches}(f)| \le 15, \qquad \text{LOC}(\text{file}) \le 550
$$

- **Graphify Cycle Invariant**: File-level directed import graph `G_imp` must remain a **strict Directed Acyclic Graph (DAG)**:

$$
|\text{cycles}(G_{\text{imp}})| = 0
$$

## Graphify Tree Observability

This engineering reference page governs the **global SaveMyMusic codebase tree** tracked by **Graphify** (`8684` AST nodes, `32175` directed edges, `200` Leiden communities, **`0` circular imports**).

### Top-10 Architectural God Nodes (Live Graphify Centrality)

| Rank | Symbol | Owning Module | Community | Edges | Owning Wiki Page |
|---:|---|---|---|---:|---|
| `1` | `NoteEvent` | `engine/Schema.py` (`L136`) | `Community 6` | `1112` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `2` | `CandidateNoteGraph` | `engine/Schema.py` (`L304`) | `Community 165` | `695` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `3` | `CQTConfig` | `engine/Config.py` (`L209`) | `Community 12` | `449` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `4` | `InstrumentationPreset` | `engine/Schema.py` (`L56`) | `Community 191` | `384` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `5` | `loadPreset()` | `engine/Config.py` (`L193`) | `Community 165` | `360` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `6` | `engine/Schema.py` | `engine/Schema.py` (`L1`) | `Community 165` | `304` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `7` | `Config.py` | `engine/Config.py` (`L1`) | `Community 165` | `207` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `8` | `DeTailStore` | `engine/calibration/DeTailStore.py` (`L45`) | `Community 40` | `188` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `9` | `HallAcousticProfile` | `engine/ingress/HallReverb.py` (`L18`) | `Community 38` | `168` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `10` | `EngineConfig` | `engine/Config.py` (`L401`) | `Community 148` | `149` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [53. Virtual Acoustic Layer & MS4 Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) | Next: [55. Testing Suite & Real-Oracle Verification](55-Testing-Suite-And-Real-Oracle-Verification.md)
