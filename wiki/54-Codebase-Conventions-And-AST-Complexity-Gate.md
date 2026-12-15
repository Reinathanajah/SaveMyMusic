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

This engineering reference page governs the **global SaveMyMusic codebase tree** tracked by **Graphify** (`3532` AST nodes, `13532` directed edges, `135` Leiden communities, **`0` circular imports**).

### Top-10 Architectural God Nodes (Live Graphify Centrality)

| Rank | Symbol | Owning Module | Community | Edges | Owning Wiki Page |
|---:|---|---|---|---:|---|
| `1` | `NoteEvent` | `engine/Schema.py` (`L146`) | `Community 30` | `432` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `2` | `CandidateNoteGraph` | `engine/Schema.py` (`L274`) | `Community 122` | `282` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `3` | `InstrumentationPreset` | `engine/Schema.py` (`L66`) | `Community 28` | `223` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `4` | `CQTConfig` | `engine/Config.py` (`L115`) | `Community 90` | `196` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `5` | `engine/Schema.py` | `engine/Schema.py` (`L1`) | `Community 55` | `166` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `6` | `DeTailStore` | `engine/calibration/DeTailStore.py` (`L229`) | `Community 24` | `135` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `7` | `Config.py` | `engine/Config.py` (`L1`) | `Community 55` | `125` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `8` | `loadPreset()` | `engine/Config.py` (`L99`) | `Community 122` | `122` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `9` | `CamelModel` | `engine/Schema.py` (`L25`) | `Community 38` | `104` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `10` | `decodeAudio()` | `engine/ingress/FFmpegLoader.py` (`L192`) | `Community 102` | `103` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [53. Virtual Acoustic Layer & MS4 Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) | Next: [55. Testing Suite & Real-Oracle Verification](55-Testing-Suite-And-Real-Oracle-Verification.md)
