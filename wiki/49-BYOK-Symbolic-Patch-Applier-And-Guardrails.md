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

- **Architectural Layer**: **Layer 6: BYOK Symbolic Refiner**
- **Owned Tree Nodes**: `1` module(s) (`PatchApplier.py`)
- **Graphify Community Membership**: `Community 11`, `Community 22`, `Community 23`
- **Live AST Footprint**: `17` Graphify symbol nodes, `143` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_refiner_Prompts_py["Prompts.py (1)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_refiner_PatchApplier_py["PatchApplier.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (33)"]
    DN_engine_refiner_Prompts_py["Prompts.py (26)"]
    DN_engine_dna_DNASolver_py["DNASolver.py (5)"]
    DN_engine_dna_DNABridge_py["DNABridge.py (2)"]
  end
  UP_engine_refiner_Prompts_py --> OW_engine_refiner_PatchApplier_py
  OW_engine_refiner_PatchApplier_py --> DN_engine_Schema_py
  OW_engine_refiner_PatchApplier_py --> DN_engine_refiner_Prompts_py
  OW_engine_refiner_PatchApplier_py --> DN_engine_dna_DNASolver_py
  OW_engine_refiner_PatchApplier_py --> DN_engine_dna_DNABridge_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/refiner/Prompts.py` | `1` | [48-BYOK-Zero-Audio-Egress-Contract](48-BYOK-Zero-Audio-Egress-Contract.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `33` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/refiner/Prompts.py` | `26` | [48-BYOK-Zero-Audio-Egress-Contract](48-BYOK-Zero-Audio-Egress-Contract.md) |
| `engine/dna/DNASolver.py` | `5` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/DNABridge.py` | `2` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |

### Verifying Test Suites (`tests/`)

- **Indirectly verified**: exercised via end-to-end pipeline suites (`test_export_roundtrip.py`, `test_stage3b_heatmap_and_ensemble.py`, `test_wp1_stateless_dual_sphere.py`).

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/refiner/PatchApplier.py` | `engine.refiner.PatchApplier` | `372` | `10` | `C23` | `143` | `0` | `0` | `1` / `15` |

### `engine/refiner/PatchApplier.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_isValidRangeFix` | internal | `L27` | `4` | `(fix, instMap, notes) -> bool` | - |
| `_isDnaProtectedRangeFix` | internal | `L40` | `2` | `(curNote, spec, graph, songDna) -> bool` | - |
| `_applyRangeFixes` | internal | `L62` | `5` | `(graph, notes, instMap, rangeFixes, songDna, report) -> None` | Apply playable range fixes while blocking alterations to already-playable notes. |
| `_extractAllowedSwaps` | internal | `L92` | `6` | `(eigenAnomalies) -> set[tuple[int, int, int]]` | - |
| `_isValidPairedSwap` | internal | `L103` | `6` | `(sp, instMap, allowedSwaps, notes) -> bool` | - |
| `_applyPairedSwapFixes` | internal | `L120` | `4` | `(notes, instMap, pairedSwapFixes, eigenAnomalies, report) -> None` | Apply surgical eigen-verified +-1 semitone / +-12 octave swaps from strict allowlist. |
| `_extractAllowedMissing` | internal | `L140` | `10` | `(eigenAnomalies) -> list[tuple[int, int, float]]` | - |
| `_isValidInpaintBounds` | internal | `L154` | `5` | `(inp, spec, bar) -> bool` | - |
| `_isInpaintEigenBacked` | internal | `L168` | `4` | `(inp, allowedMissing) -> bool` | - |
| `_isDuplicateSimultaneousNote` | internal | `L180` | `5` | `(inp, notes) -> bool` | - |
| `_applyInpaintedNotes` | internal | `L191` | `6` | `(graph, notes, instMap, flaggedByMeasure, inpaintedNotes, eigenAnomalies, report) -> None` | Apply masked-tutti inpainting strictly inside flagged high-residual bars. |
| `_extractAllowedSpurious` | internal | `L235` | `7` | `(eigenAnomalies) -> set[tuple[int, int]]` | - |
| `_isDeletableSpurious` | internal | `L245` | `7` | `(dp, allowedSpurious, notes, origNoteCount) -> bool` | - |
| `_applySpuriousDeletions` | internal | `L261` | `7` | `(notes, origNoteCount, deleteSpuriousNotes, eigenAnomalies, report) -> list[NoteEvent]` | Apply surgical eigen-verified spurious ghost deletions strictly from deficit allowlist. |
| `_applyExpressions` | internal | `L284` | `10` | `(expressions, instMap, expPatches, report) -> None` | Attach musical expression markings with strict anti-spam dedup guard. |
| `applySymbolicPatches` | **public** | `L323` | `10` | `(graph, preset, patchSet, flaggedBars, songDna, eigenAnomalies) -> tuple[CandidateNoteGraph,...` | Deterministically validate and apply BYOK symbolic patches to `graph`: |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [48. BYOK Zero-Audio-Egress Contract](48-BYOK-Zero-Audio-Egress-Contract.md) | Next: [50. Duration Decomposer & Tuplet Rules](50-Duration-Decomposer-And-Tuplet-Rules.md)
