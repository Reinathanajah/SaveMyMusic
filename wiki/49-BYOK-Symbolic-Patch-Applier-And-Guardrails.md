# 49. [Archived] BYOK Symbolic Patch Applier & Guardrails

> **Archived Reference Specification (`0` active modules in `engine/refiner/`)**: `engine/refiner/PatchApplier.py` was removed alongside `engine/refiner/`. Preserved here as the formal safety floor for any future external symbolic patcher.

## Five Mandatory Defensive Guards

1. **Viterbi Spine Lock**: Reject any pitch alteration to notes already inside `[midiMin, midiMax]`.
2. **DNA Protected-Bar Guard**: Block chromatic flattening inside `dissonanceProtectedBars` via `isProtectedNoteOvercorrection`.
3. **Acoustic Corroboration**: Require `EigenNewton` / `BusRobGate` corroboration for any deletion or swap.
4. **Playable-Range & Bounds Check**: Keep inpainted notes strictly inside flagged bars and playable spans.
5. **Monotonic Post-Patch Rollback**: Atomically roll back any patch set that regresses acoustic residual or violates note conservation.

## Mathematical Formulations & Archived Guarded Patch Verification Invariants

> **Archived Reference Specification (`0` active modules in `engine/refiner/`)**: Preserved as the mandatory formal safety floor for any future optional symbolic refiner. Every external symbolic proposal `Delta G` MUST satisfy playable range, polyphony cap, DNA protected-bar invariance, and bounded edit ratio:

$$
\text{accept}(\Delta G) \iff \text{inRange}(\Delta G) \;\land\; \text{polyphony}(\Delta G) \le P_{\max} \;\land\; \frac{|\Delta G|}{|G|} \le \eta_{\max} \;\land\; \neg\text{dnaOvercorrection}(\Delta G)
$$

## Graphify Tree Observability

This engineering reference page governs the **global SaveMyMusic codebase tree** tracked by **Graphify** (`9271` AST nodes, `34396` directed edges, `213` Leiden communities, **`0` circular imports**).

### Top-10 Architectural God Nodes (Live Graphify Centrality)

| Rank | Symbol | Owning Module | Community | Edges | Owning Wiki Page |
|---:|---|---|---|---:|---|
| `1` | `NoteEvent` | `engine/Schema.py` (`L136`) | `Community 13` | `1178` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `2` | `CandidateNoteGraph` | `engine/Schema.py` (`L305`) | `Community 16` | `722` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `3` | `CQTConfig` | `engine/Config.py` (`L209`) | `Community 17` | `454` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `4` | `InstrumentationPreset` | `engine/Schema.py` (`L56`) | `Community 134` | `384` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `5` | `loadPreset()` | `engine/Config.py` (`L193`) | `Community 75` | `379` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `6` | `engine/Schema.py` | `engine/Schema.py` (`L1`) | `Community 16` | `315` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `7` | `Config.py` | `engine/Config.py` (`L1`) | `Community 68` | `217` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `8` | `DeTailStore` | `engine/calibration/DeTailStore.py` (`L45`) | `Community 46` | `190` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `9` | `HallAcousticProfile` | `engine/ingress/HallReverb.py` (`L18`) | `Community 12` | `173` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `10` | `EngineConfig` | `engine/Config.py` (`L402`) | `Community 131` | `154` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [48. BYOK Zero-Audio-Egress Contract](48-BYOK-Zero-Audio-Egress-Contract.md) | Next: [50. Duration Decomposer & Tuplet Rules](50-Duration-Decomposer-And-Tuplet-Rules.md)
