# 49. BYOK Symbolic Patch Applier & Anti-Hallucination Guardrails

> Strict Pydantic patch validation, Viterbi spine lock, DNA overcorrection blocking, and monotonic rollback in `PatchApplier.py`.

## Defensive Symbolic Patching (`PatchApplier.py`)

LLMs can hallucinate musically plausible but acoustically wrong notes if given unrestricted edit power over a score. `engine/refiner/PatchApplier.py` treats every returned `SymbolicPatchSet` as an untrusted proposal subjected to five deterministic guards:

1. **Hard Non-Destructive Viterbi Spine Lock (`_applyRangeFixes`)**: If a note is ALREADY strictly within its instrument's playable range `[midiMin, midiMax]`, any LLM attempt to transpose or alter its pitch is unconditionally rejected (`dnaOvercorrectionsBlocked += 1`).
2. **DNA Protected-Bar Guard**: In bars flagged by `SongDNAProfile.dissonanceProtectedBars`, chromatic alterations are blocked via `isProtectedNoteOvercorrection`.
3. **Acoustic-Corroborated Paired Swaps & Deletions**: `PairedSwapPatch` and `DeleteNotePatch` require corroboration from `EigenNewton` (`surplusDb`, `deficitDb`, `coherenceDelta`) so verified acoustic notes cannot be deleted on linguistic speculation.
4. **Playable-Range & Bounds Validation for Inpainting**: `InpaintNotePatch` must fall inside a flagged high-residual bar, stay strictly inside `[midiMin, midiMax]`, and respect valid onset/offset timing.
5. **Monotonic Post-Patch Rollback**: In `PipelineRefinement.py`, if applying the patch set degrades DNA norm or violates note-count conservation bounds, the graph rolls back cleanly and logs full audit receipts (`*_byok_receipts.json`).

## Mathematical Formulations & Guarded Patch Verification Invariants

`PatchApplier.py` validates every LLM-returned `SymbolicPatch` against **deterministic hard guardrails** before applying edits:

$$
\text{accept}(\Delta G) \iff \text{inRange}(\Delta G) \;\land\; \text{polyphony}(\Delta G) \le P_{\max} \;\land\; \frac{|\Delta G|}{|G|} \le \eta_{\max}
$$

- **Zero Hallucination Spillover**: Any patch violating instrument range `[minMidi, maxMidi]`, altering unflagged clean bars, or exceeding change ratio `etaMax` is **atomically rejected**.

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

**Navigation:** [Wiki Home](Home.md) | Prev: [48. BYOK Zero-Audio-Egress Contract](48-BYOK-Zero-Audio-Egress-Contract.md) | Next: [50. Duration Decomposer & Tuplet Rules](50-Duration-Decomposer-And-Tuplet-Rules.md)
