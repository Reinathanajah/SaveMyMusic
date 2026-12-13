# 49. BYOK Symbolic Patch Applier & Anti-Hallucination Guardrails

> Strict Pydantic patch validation, Viterbi spine lock, DNA overcorrection blocking, and monotonic rollback in `PatchApplier.py`.

## Defensive Symbolic Patching (`PatchApplier.py`)

LLMs can hallucinate musically plausible but acoustically wrong notes if given unrestricted edit power over a score. `engine/refiner/PatchApplier.py` treats every returned `SymbolicPatchSet` as an untrusted proposal subjected to five deterministic guards:

1. **Hard Non-Destructive Viterbi Spine Lock (`_applyRangeFixes`)**: If a note is ALREADY strictly within its instrument's playable range `[midiMin, midiMax]`, any LLM attempt to transpose or alter its pitch is unconditionally rejected (`dnaOvercorrectionsBlocked += 1`).
2. **DNA Protected-Bar Guard**: In bars flagged by `SongDNAProfile.dissonanceProtectedBars`, chromatic alterations are blocked via `isProtectedNoteOvercorrection`.
3. **Acoustic-Corroborated Paired Swaps & Deletions**: `PairedSwapPatch` and `DeleteNotePatch` require corroboration from `EigenNewton` (`surplusDb`, `deficitDb`, `coherenceDelta`) so verified acoustic notes cannot be deleted on linguistic speculation.
4. **Playable-Range & Bounds Validation for Inpainting**: `InpaintNotePatch` must fall inside a flagged high-residual bar, stay strictly inside `[midiMin, midiMax]`, and respect valid onset/offset timing.
5. **Monotonic Post-Patch Rollback**: In `PipelineRefinement.py`, if applying the patch set degrades DNA norm or violates note-count conservation bounds, the graph rolls back cleanly and logs full audit receipts (`*_byok_receipts.json`).

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/refiner/PatchApplier.py` | `engine.refiner.PatchApplier` | 372 | 10 | 0 | 16 |

### `engine/refiner/PatchApplier.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `applySymbolicPatches` | `(graph, preset, patchSet, flaggedBars, songDna, eigenAnomalies)` | 9 | Deterministically validate and apply BYOK symbolic patches to `graph`: |

---**Navigation:** [Wiki Home](Home.md) | Prev: [48. BYOK Zero-Audio-Egress Contract](48-BYOK-Zero-Audio-Egress-Contract.md) | Next: [50. Duration Decomposer & Tuplet Rules](50-Duration-Decomposer-And-Tuplet-Rules.md)
