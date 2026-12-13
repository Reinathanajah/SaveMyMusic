# 46. Dynamic Song DNA Solver & Bidirectional DNA Bridge

> Bidirectional Dijkstra confidence trajectory (`DNASolver.py`) and overcorrection guardrails / prior adaptation (`DNABridge.py`).

## Bidirectional Dijkstra Song DNA Solver (`DNASolver.py`)

Identifying a piece's musical idiom bar-by-bar in isolation suffers from single-bar noise (e.g., one diatonic cadence bar inside a chromatic Chopin Etude). `solveSongDna` solves a **bidirectional Dijkstra shortest-path style trajectory** across the piece's bars using inverse-frequency class balancing against `DNAUniverseStore`:
- Produces a deterministic `SongDNAProfile` containing `dominantStyle`, `isHybrid`, compact `songDnaHex` fingerprint, normalized `composerAffinity` distribution, continuous `chromaticTolerance`, and `dissonanceProtectedBars`.
- Smooths isolated single-bar glitches while cleanly detecting genuine multi-section style hybrids (e.g., Baroque exposition transitioning into Extended-Modern development in `tests/test_dna_part_c.py`).

## Bidirectional DNA Bridge (`DNABridge.py`)

`DNABridge.py` wires `SongDNAProfile` back into four downstream subsystems:
1. **Prior Adaptation (`adaptPriorToDna`)**: Modulates `OrchestrationPrior` chromatic tolerance so Chopin/Liszt/Debussy chromaticism is not penalized like diatonic Mozart.
2. **Hard Anti-Overcorrection Guard (`isProtectedNoteOvercorrection`)**: Protects chromatic passing tones and intentional polychords in `dissonanceProtectedBars` from being "corrected" into bland diatonic triads by downstream refiners.
3. **Conductor Expression Reinforcement (`applyDnaConductorReinforcement`)**: Injects idiomatic section expression markings (`espressivo`, `con fuoco`, `grazioso`, `molto colorato`).
4. **Deterministic Eigen-DNA Judge**: Cross-validates `EigenNewton` anomalies against Populis anchor bars and harmonic DNA context before handing compact summaries to optional BYOK refinement.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/dna/DNASolver.py` | `engine.dna.DNASolver` | 450 | 11 | 4 | 13 |
| `engine/dna/DNABridge.py` | `engine.dna.DNABridge` | 542 | 15 | 2 | 22 |

### `engine/dna/DNASolver.py`
#### Classes & Data Contracts

- **`BarPairMatch(CamelModel)`**: Single (bar, instrument) pairing against the invariant vEB blackbox universe.
  - Fields: `measureNumber`, `instrumentId`, `targetBitstringU64`, `targetMortonU24`, `matchedNodeId`, `matchedStyle`, `matchedBitstringU64`, `internalNorm`, `maskedHamming`, `pairConfidence`, `exemplarHint`
- **`StyleTransition(CamelModel)`**
  - Fields: `measureNumber`, `fromStyle`, `toStyle`, `confidence`
- **`BarDNAResult(CamelModel)`**: Dijkstra-smoothed stylistic DNA assignment for one measure of the target song.
  - Fields: `measureNumber`, `dominantStyle`, `eraGroup`, `localConfidence`, `recursiveConfidence`, `meanInternalNorm`, `stylePosteriors`, `recommendedExpression`, `protectChromaticHarmony`, `barDnaU64`, `pairMatches`
- **`SongDNAProfile(CamelModel)`**: Dynamic, song-specific Music DNA synthesized by summing all piecewise complex data tree
  - Fields: `pieceId`, `universeDigest`, `totalBarsAnalyzed`, `totalBarInstrumentPairs`, `dominantStyle`, `isHybridStyle`, `composerAffinity`, `styleTransitions`, `barDna`, `songDnaU64`, `songDnaHex`, `dnaBitCertainty`, `meanInternalNorm`, `meanRecursiveConfidence`, `dijkstraTotalCost`, `chromaticTolerance`, `dissonanceProtectionBars`, `recommendedExpressions`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `solveSongDna` | `(graph, preset, universeStore, audio, sampleRate, calibrationStore, ...)` -> `SongDNAProfile` | 9 | Stage 3++ Part C: Dynamic Per-Song Queue + Masked Joint Universe Lookup + Dijkstra. |

### `engine/dna/DNABridge.py`
#### Classes & Data Contracts

- **`DNABridgeReport(CamelModel)`**: Telemetry from applying Dynamic Song DNA across Conductor, Prior, and Refiner.
  - Fields: `dominantStyle`, `isHybridStyle`, `songDnaHex`, `expressionsReinforced`, `overcorrectionsBlocked`, `chromaticTolerance`, `protectedBars`, `dnaNormBefore`, `dnaNormAfter`
- **`DNAHarmonicJudgment(CamelModel)`**: Sprint 10 (`F29`) DNA + Populis Motif-Anchor Harmonic Verdict for a single acoustic anomaly.
  - Fields: `anomalyType`, `measureNumber`, `noteIndex`, `midiPitch`, `targetMidiPitch`, `verdict`, `motifAnchorBar`, `motifTranspositionSemitones`, `inLocalScale`, `anchorSupportsAction`, `reason`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `buildDnaPromptContext` | `(dna, flaggedMeasures)` -> `dict[str, Any]` | 6 | Serialize compact, strictly symbolic Song DNA + Viterbi-Lattice + Corpus Neighbor context |
| `adaptPriorToDna` | `(prior, dna)` -> `OrchestrationPrior` | 3 | Create a non-destructive copy of `OrchestrationPrior` whose harmonic interval and |
| `applyDnaConductorReinforcement` | `(graph, preset, dna, minRecursiveConfidence, minBarGap, maxExpressions)` -> `tuple[CandidateNoteGraph, int]` | 12 | Reinforce Stage 3A engraving with idiom-authentic MusicXML expression markings. |
| `isProtectedNoteOvercorrection` | `(noteOnsetSec, oldMidiPitch, allowedMin, allowedMax, tempoBpm, timeSigNum, ...)` -> `bool` | 4 | Hard anti-over-correction guardrail for Stage 3++ Part D: |
| `judgeAnomaliesWithDnaAndPopulis` | `(graph, eigenByokCtx, songDna, flaggedMeasures)` | 13 | Sprint 10 DNA Harmonic Judge + Populis Motif-Anchor Verifier. |
| `applyDnaHarmonicPruning` | `(graph, preset, judgments, eigenByokCtx)` -> `tuple[CandidateNoteGraph, int, int]` | 8 | Deterministic Triple-Judge Harmonic Repair (0 LLM tokens, ultra-conservative). |

---**Navigation:** [Wiki Home](Home.md) | Prev: [45. DNA Universe Store & Laplace Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) | Next: [47. External Corpus Builder & Parsers](47-External-Corpus-Builder-And-Score-Parsers.md)
