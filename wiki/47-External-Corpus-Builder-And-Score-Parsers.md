# 47. External Corpus Builder, Score Parsers & Anti-Leakage Filter

> ASAP/OpenScore ingestion (`CorpusBuilder.py`, `CorpusCatalog.py`, `ExternalFetcher.py`, `ScoreParsers.py`) and retrieval benchmarks (`Benchmark.py`).

## Zero-Leakage Real External Corpus Pipeline

Stage 3++ DNA universes are compiled strictly from real open-source musical scores (ASAP, OpenScore, Public Domain MusicXML/MIDI) and aligned Wikimedia live performances — never synthetic toy placeholders:

- **`ExternalFetcher.py` & `CorpusCatalog.py`**: Manages public-domain score manifests, downloads paired live concert audio, computes DTW score-to-audio bar alignment (`alignLiveAudioToScoreBars`), and enforces `isHeldOutPath` so blind benchmark pieces (e.g., Chopin Op. 25 No. 11 *Winter Wind*, Grieg *Mountain King*, Strauss *Don Juan*) are **strictly excluded** from every corpus and prior build.
- **`ScoreParsers.py`**: Parses `.musicxml`, compressed `.mxl` archives (reading `META-INF/container.xml`), and `.mid` files into normalized `CandidateNoteGraph` instances with automatic instrument folding onto target presets.
- **`CorpusBuilder.py`**: Orchestrates batched `MuseScore4.exe -j` rendering + forward lossy codec matching (`youtube_opus128` / `social_lossy_mix`) + `BarPacker` -> atomic `DNAUniverseStore.writeCompiledUniverse`.
- **`Benchmark.py`**: Evaluates retrieval latency, vEB exactness, and style classification precision/recall on unseen held-out test sets.

## Exact Module Inventory & Public API (Post-Migration AST)

| Module Path | Python Import | LOC | Max McCabe CC | Classes | Functions |
|---|---|---:|---:|---:|---:|
| `engine/dna/CorpusBuilder.py` | `engine.dna.CorpusBuilder` | 376 | 15 | 0 | 13 |
| `engine/dna/CorpusCatalog.py` | `engine.dna.CorpusCatalog` | 181 | 10 | 2 | 5 |
| `engine/dna/ExternalFetcher.py` | `engine.dna.ExternalFetcher` | 452 | 12 | 0 | 19 |
| `engine/dna/ScoreParsers.py` | `engine.dna.ScoreParsers` | 433 | 15 | 0 | 21 |
| `engine/dna/Benchmark.py` | `engine.dna.Benchmark` | 456 | 9 | 2 | 12 |

### `engine/dna/CorpusBuilder.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `compileDnaUniverse` | `(preset, outDbPath, piecesPerStyle, barsPerPiece, codecProfile, scoresDir, ...)` -> `tuple[UniverseManifest, dict[str, int]]` | 7 | 100% Real External-Corpus Blackbox Universe Compiler. |
| `compileScaledDnaUniverse` | `(preset, outDbPath, maxPerStyle, barsPerPiece, codecProfile, scoresDir, ...)` -> `tuple[UniverseManifest, dict[str, int]]` | 15 | Gate 6 Large-Scale Real External-Corpus Blackbox Compiler (300-400+ real scores + live audio). |

### `engine/dna/CorpusCatalog.py`
**Constants:** `DEFAULT_EXTERNAL_CORPUS_DIR`, `DEFAULT_SCALED_CORPUS_DIR`, `DEFAULT_BLIND_BENCHMARK_DIR`

#### Classes & Data Contracts

- **`ExternalScoreSpec(CamelModel)`**
  - Fields: `pieceId`, `styleLabel`, `composer`, `title`, `scoreUrl`, `scoreExt`, `liveAudioWikiTitle`, `asapPerfMidiUrl`
- **`DownloadedExternalItem(CamelModel)`**
  - Fields: `pieceId`, `styleLabel`, `scorePath`, `liveAudioPath`, `perfMidiPath`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `isHeldOutPath` | `(pathOrUrl)` -> `bool` | 2 | Internal pipeline helper. |

### `engine/dna/ExternalFetcher.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `resolveWikimediaAudioUrl` | `(wikiTitle, client)` -> `tuple[str | None, str]` | 7 | Query Wikimedia Commons API for direct original audio URL and extension. |
| `fetchRealExternalCorpus` | `(corpusDir, piecesPerStyle, downloadLiveAudio, timeoutSec)` -> `list[DownloadedExternalItem]` | 11 | Download and cache real open-source classical & modern scores + live recordings. |
| `fetchScaledExternalCorpus` | `(corpusDir, maxPerStyle, downloadLiveAudio, maxWorkers, timeoutSec)` -> `list[DownloadedExternalItem]` | 12 | Gate 6 Scaled Real Open-Source Corpus Fetcher (ASAP + OpenScore StringQuartets + Lieder). |
| `fetchBlindBenchmarkAssets` | `(benchmarkKey, outDir, timeoutSec)` -> `tuple[Path, Path]` | 11 | Download a strictly held-out real benchmark pair into `data/blind_benchmarks/`. |
| `alignLiveAudioToScoreBars` | `(graph, scoreRefPcm, liveAudioPath, sampleRate, ffmpegPath, cqtCfg)` -> `dict[int, np.ndarray]` | 5 | Align a real live recording to a maestro score's bar grid using Chroma-CQT DTW. |

### `engine/dna/ScoreParsers.py`
#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `parseExternalMusicxmlToGraph` | `(xmlPath, preset, maxBars)` -> `CandidateNoteGraph | None` | 10 | Parse a real `.musicxml`, `.xml`, or `.mxl` score into a CandidateNoteGraph. |
| `parseExternalMidiToGraph` | `(midiPath, preset, maxBars)` -> `CandidateNoteGraph | None` | 10 | Parse a real open-source `.mid`/`.midi` file into a CandidateNoteGraph aligned to `preset`. |

### `engine/dna/Benchmark.py`
#### Classes & Data Contracts

- **`StyleBenchmarkRow(CamelModel)`**
  - Fields: `caseName`, `expectedStyles`, `gtDnaStyle`, `gtDnaCorrect`, `gtChromaticTolerance`, `gtProtectedBars`, `noDnaNotes`, `withDnaNotes`, `noDnaCqtResidual`, `withDnaCqtResidual`, `noDnaExpressions`, `withDnaExpressions`, `recoveredDnaStyle`, `recoveredDnaHex`, `recoveredDnaNormBefore`, `recoveredDnaNormAfter`, `noDnaByokPatches`, `withDnaByokPatches` *(+4 more)*
- **`Stage3ppBenchmarkReport(CamelModel)`**
  - Fields: `universeDb`, `universeDigest`, `universeNodes`, `codecProfile`, `byokEnabled`, `gtStyleAccuracy`, `totalOvercorrectionsLeakedNoDna`, `totalOvercorrectionsBlockedWithDna`, `meanCqtResidualNoDna`, `meanCqtResidualWithDna`, `totalExpressionsNoDna`, `totalExpressionsWithDna`, `elapsedSec`, `rows`

#### Public Functions

| Function | Signature | CC | Summary |
|---|---|---:|---|
| `buildUnseenBenchmarkPieces` | `(presetName)` | 1 | Build 3 completely unseen, contrasting 4-bar 4-instrument compositions (never in the |
| `runStage3ppLiveBenchmark` | `(universeDbPath, calibrationDbPath, workDir, presetName, musescorePath, ffmpegPath, ...)` -> `Stage3ppBenchmarkReport` | 5 | Stage 3++ Part E Full End-to-End Live Multi-Style Benchmark: |

---**Navigation:** [Wiki Home](Home.md) | Prev: [46. Song DNA Solver & DNA Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) | Next: [48. BYOK Zero-Audio-Egress Contract](48-BYOK-Zero-Audio-Egress-Contract.md)
