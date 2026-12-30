# 54. Codebase Naming Conventions & AST Complexity Gate

> Transkun-aligned `PascalCase`/`camelCase` standard, strict `LOC <= 550` & Standard `McCabe CC <= 15` (including comprehension `if`s) across all `159` SaveMyMusic core modules, `0` silent `except`, and `0` runtime circular imports.

## Transkun-Aligned Naming Standard

| Element | Convention | Examples |
|---|---|---|
| Package directories | `lowercase` | `engine/spectral/`, `engine/conductor/`, `engine/coupled/` |
| Module filenames | `PascalCase.py` (except `__init__.py`, `tests/test_*.py`) | `ExcitationCurve.py`, `HarmonicPitchSpeller.py`, `AudioFlowPolarEvaluator.py` |
| Classes | `PascalCase` | `CandidateNoteGraph`, `ForensicGateReport`, `CamelModel`, `StateTensor` |
| Functions, methods, params, fields, locals | `camelCase` (`_camelCase` private) | `runCoupled12WaveGraph`, `computeDeconfoundedExcitationCurve`, `midiPitch` |
| Constants | `UPPER_SNAKE_CASE` | `TOTAL_PROTOTYPE_BUDGET`, `BETA_SUM`, `HAND_PRIOR_DILATIONS` |
| Wire / MusicXML / SQLite / CLI | Preserved external contracts | `--youtube-codec`, `<time-modification>`, `CamelModel` `snake_case` aliases |

## Automated Structural Quality Gates (`HEAD 7134099`)

1. **Core File Length Gate (`159` core modules, `61,492 LOC`)**: Every core `.py` file strictly `<= 550 LOC` (`0` violations). Vendored `engine/neural/{transkun,yourmt3}/` (`50` files, `14,832 LOC`) retain upstream `nn.Module` structure for 100% weight parity.
2. **Standard McCabe Complexity Gate**: Every core function/method strictly `<= 15` including comprehension `if` clauses (`0` violations).
3. **Zero Silent `except` & Zero Runtime Circular Imports**: `SILENT_EXCEPTS == 0`, `graphify cycles == 0`, `195/195` test files clean imports, `savemymusic verify == ok`.

## Mathematical Formulations & Standard McCabe Complexity Gate

Every function and method `f` across all **`159` SaveMyMusic core modules** in `engine/` (excluding `50` vendored `engine/neural/{transkun,yourmt3}/` state-dict-locked files) is audited by **Standard McCabe Cyclomatic Complexity** `M(f)` **including comprehension `if` clauses**:

$$
M(f) = 1 + |\text{branches}(f)| + |\text{boolOps}(f)| + \sum_{c \in \text{comp}(f)} \big(1 + |\text{ifs}(c)|\big) \le 15, \qquad \text{LOC}(\text{file}) \le 550
$$

- **Zero-Cycle & Fail-Loud Invariants (Verified on `HEAD 7134099`)**: `CORE_LOC_GT_550 == 0`, `CORE_CC_GT_15 == 0`, `SILENT_EXCEPTS == 0`, `195/195` test files clean imports, and file-level runtime import graph `G_imp` is a strict DAG:

$$
|\text{cycles}_{\text{runtime}}(G_{\text{imp}})| = 0
$$

## Graphify Tree Observability

This engineering reference page governs the **global SaveMyMusic codebase tree** tracked by **Graphify** (`9742` AST nodes, `36269` directed edges, `215` Leiden communities, **`0` circular imports**).

### Top-10 Architectural God Nodes (Live Graphify Centrality)

| Rank | Symbol | Owning Module | Community | Edges | Owning Wiki Page |
|---:|---|---|---|---:|---|
| `1` | `NoteEvent` | `engine/Schema.py` (`L136`) | `Community 6` | `1228` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `2` | `CandidateNoteGraph` | `engine/Schema.py` (`L327`) | `Community 16` | `760` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `3` | `CQTConfig` | `engine/Config.py` (`L209`) | `Community 46` | `456` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `4` | `loadPreset()` | `engine/Config.py` (`L193`) | `Community 206` | `392` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `5` | `InstrumentationPreset` | `engine/Schema.py` (`L56`) | `Community 119` | `389` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `6` | `engine/Schema.py` | `engine/Schema.py` (`L1`) | `Community 138` | `326` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `7` | `Config.py` | `engine/Config.py` (`L1`) | `Community 138` | `226` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `8` | `DeTailStore` | `engine/calibration/DeTailStore.py` (`L45`) | `Community 46` | `190` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `9` | `HallAcousticProfile` | `engine/ingress/HallReverb.py` (`L18`) | `Community 12` | `178` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `10` | `EngineConfig` | `engine/Config.py` (`L416`) | `Community 78` | `159` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [53. Virtual Acoustic Layer & MS4 Adapter](53-Virtual-Acoustic-Layer-And-MuseScore-Adapter.md) | Next: [55. Testing Suite & Real-Oracle Verification](55-Testing-Suite-And-Real-Oracle-Verification.md)
