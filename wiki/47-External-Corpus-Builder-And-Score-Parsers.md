# 47. External Corpus Builder, Score Parsers & Anti-Leakage Filter

> ASAP/OpenScore ingestion (`CorpusBuilder.py`, `CorpusCatalog.py`, `ExternalFetcher.py`, `ScoreParsers.py`) and retrieval benchmarks (`Benchmark.py`).

## Zero-Leakage Real External Corpus Pipeline

Stage 3++ DNA universes are compiled strictly from real open-source musical scores (ASAP, OpenScore, Public Domain MusicXML/MIDI) and aligned Wikimedia live performances — never synthetic toy placeholders:

- **`ExternalFetcher.py` & `CorpusCatalog.py`**: Manages public-domain score manifests, downloads paired live concert audio, computes DTW score-to-audio bar alignment (`alignLiveAudioToScoreBars`), and enforces `isHeldOutPath` so blind benchmark pieces (e.g., Chopin Op. 25 No. 11 *Winter Wind*, Grieg *Mountain King*, Strauss *Don Juan*) are **strictly excluded** from every corpus and prior build.
- **`ScoreParsers.py`**: Parses `.musicxml`, compressed `.mxl` archives (reading `META-INF/container.xml`), and `.mid` files into normalized `CandidateNoteGraph` instances with automatic instrument folding onto target presets.
- **`CorpusBuilder.py`**: Orchestrates batched `MuseScore4.exe -j` rendering + forward lossy codec matching (`youtube_opus128` / `social_lossy_mix`) + `BarPacker` -> atomic `DNAUniverseStore.writeCompiledUniverse`.
- **`Benchmark.py`**: Evaluates retrieval latency, vEB exactness, and style classification precision/recall on unseen held-out test sets.

## Mathematical Formulations & Post-B8 Concert-Pitch Score Parsers & B9 DTW Corpus Alignment

`ScoreParsers.py`, `CorpusCatalog.py`, `ExternalFetcher.py`, and `CorpusBuilder.py` parse `.musicxml`, `.mxl`, and `.mid` scores into **concert-pitch, Krumhansl-Schmuckler key-estimated, DTW-aligned bar footprints** with zero piano-into-orchestra pitch-range guessing:

$$
p_{\text{concert}} = p_{\text{written}} + \Delta_{\text{chromatic}} + 12\, \Delta_{\text{octave}}, \qquad (k^*, m^*) = \arg\max_{k \in \mathbb{Z}_{12},\, m \in \{\text{maj},\text{min}\}} \operatorname{corr}\!\big(\mathbf{h}_{\text{dur}},\; \mathbf{p}_{k,m}\big)
$$

- **Post-B8 Parser Invariants**: Lifted tempo clamp `BPM in [20, 360]`, meter numerator/denominator `[1, 32]`, minimum note duration `15 ms`, MIDI channel-9 percussion exclusion, and first-event tempo/meter retention.
- **Post-B9 DTW Bar Timestamps**: Live audio alignments propagate true DTW warped bar spans `(t0, t1)` into `CorpusBuilder` instead of resetting bar cursors to `0.0`.

## Graphify Tree Observability

- **Architectural Layer**: **Layer 5B: Stage 3++ vEB DNA**
- **Owned Tree Nodes**: `5` module(s) (`CorpusBuilder.py, CorpusCatalog.py, ExternalFetcher.py, ScoreParsers.py, ScorePartRouting.py`)
- **Graphify Community Membership**: `Community 85`, `Community 111`, `Community 127`, `Community 129`, `Community 130`, `Community 141`, `Community 156`, `Community 175`
- **Live AST Footprint**: `126` Graphify symbol nodes, `1201` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_ropetree_OrchestrationPrior_py["OrchestrationPrior.py (11)"]
    UP_engine_dna___init___py["__init__.py (8)"]
    UP_engine_Pipeline_py["Pipeline.py (4)"]
    UP_engine_dna_Benchmark_py["Benchmark.py (3)"]
    UP_engine_dna_InstrumentTaxonomy_py["InstrumentTaxonomy.py (3)"]
    UP_engine_dna_DNASolver_py["DNASolver.py (1)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_dna_CorpusBuilder_py["CorpusBuilder.py"]
    OW_engine_dna_CorpusCatalog_py["CorpusCatalog.py"]
    OW_engine_dna_ExternalFetcher_py["ExternalFetcher.py"]
    OW_engine_dna_ScoreParsers_py["ScoreParsers.py"]
    OW_engine_dna_ScorePartRouting_py["ScorePartRouting.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (73)"]
    DN_engine_Config_py["Config.py (16)"]
    DN_engine_dna_Schema_py["Schema.py (10)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (9)"]
    DN_engine_dna_VEBUniverse_py["VEBUniverse.py (8)"]
    DN_engine_ingress_CodecProfile_py["CodecProfile.py (6)"]
  end
  UP_engine_Pipeline_py --> OW_engine_dna_CorpusBuilder_py
  UP_engine_dna___init___py --> OW_engine_dna_CorpusBuilder_py
  UP_engine_dna_DNASolver_py --> OW_engine_dna_CorpusBuilder_py
  OW_engine_dna_CorpusBuilder_py --> DN_engine_Schema_py
  OW_engine_dna_CorpusBuilder_py --> DN_engine_Config_py
  OW_engine_dna_CorpusBuilder_py --> DN_engine_dna_Schema_py
  OW_engine_dna_CorpusBuilder_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_dna_CorpusBuilder_py --> DN_engine_dna_VEBUniverse_py
  OW_engine_dna_CorpusBuilder_py --> DN_engine_ingress_CodecProfile_py
  OW_engine_dna_ExternalFetcher_py --> OW_engine_dna_CorpusCatalog_py
  UP_engine_dna_InstrumentTaxonomy_py --> OW_engine_dna_CorpusCatalog_py
  UP_engine_ropetree_OrchestrationPrior_py --> OW_engine_dna_CorpusCatalog_py
  OW_engine_dna_CorpusCatalog_py --> DN_engine_Config_py
  OW_engine_dna_CorpusCatalog_py --> DN_engine_Schema_py
  OW_engine_dna_CorpusBuilder_py --> OW_engine_dna_ExternalFetcher_py
  UP_engine_dna___init___py --> OW_engine_dna_ExternalFetcher_py
  UP_engine_Pipeline_py --> OW_engine_dna_ExternalFetcher_py
  OW_engine_dna_ExternalFetcher_py --> DN_engine_Config_py
  OW_engine_dna_ExternalFetcher_py --> DN_engine_Schema_py
  OW_engine_dna_CorpusBuilder_py --> OW_engine_dna_ScoreParsers_py
  UP_engine_dna_Benchmark_py --> OW_engine_dna_ScoreParsers_py
  OW_engine_dna_ScoreParsers_py --> DN_engine_Schema_py
  UP_engine_ropetree_OrchestrationPrior_py --> OW_engine_dna_ScorePartRouting_py
  OW_engine_dna_ScoreParsers_py --> OW_engine_dna_ScorePartRouting_py
  OW_engine_dna_ScorePartRouting_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/ropetree/OrchestrationPrior.py` | `11` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/dna/__init__.py` | `8` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/Pipeline.py` | `4` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/dna/Benchmark.py` | `3` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/dna/InstrumentTaxonomy.py` | `3` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/DNASolver.py` | `1` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `73` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `16` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/dna/Schema.py` | `10` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/calibration/DeTailStore.py` | `9` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/dna/VEBUniverse.py` | `8` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/ingress/CodecProfile.py` | `6` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/ingress/FFmpegLoader.py` | `6` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/dna/BarPacker.py` | `5` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/calibration/MuseScoreOracle.py` | `4` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/export/MusicXMLWriter.py` | `4` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/SchemaBase.py` | `3` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/SymbolicCatalog.py` | `3` | [32-GlobalController-Routing-Policy](32-GlobalController-Routing-Policy.md) |
| `engine/structure/BarGridSSOT.py` | `3` | [17-Meter-Downbeat-And-Cadence-Allargando](17-Meter-Downbeat-And-Cadence-Allargando.md) |
| `engine/structure/KeyDetector.py` | `3` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_score_part_routing.py` | `18` |
| `tests/test_score_parsers_unit.py` | `17` |
| `tests/test_external_fetcher_unit.py` | `16` |
| `tests/test_holdout_firewall.py` | `12` |
| `tests/test_corpus_builder_unit.py` | `9` |
| `tests/test_s06_dna_csr_parsers_packer.py` | `6` |
| `tests/test_s01_hygiene_bugs_polar.py` | `4` |
| `tests/test_cp4d_w1_p0_safety_and_tuning.py` | `3` |
| `tests/test_real_world_blind_benchmarks.py` | `3` |
| `tests/test_s09_urtext_dual_output.py` | `3` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |
| `tests/test_s14b_rednote_and_belief_reinforcement.py` | `3` |
| `tests/test_wave2_t2_t3_t5a_bugfixes.py` | `3` |
| `tests/test_dna_part_b.py` | `2` |
| `tests/test_dna_part_c.py` | `2` |
| `tests/test_dna_part_d.py` | `2` |
| `tests/test_dna_solver_unit.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/dna/CorpusBuilder.py` | `engine.dna.CorpusBuilder` | `549` | `10` | `C141` | `303` | `4` | `0` | `2` / `21` |
| `engine/dna/CorpusCatalog.py` | `engine.dna.CorpusCatalog` | `337` | `12` | `C127` | `136` | `12` | `2` | `2` / `11` |
| `engine/dna/ExternalFetcher.py` | `engine.dna.ExternalFetcher` | `538` | `12` | `C111` | `310` | `1` | `0` | `6` / `24` |
| `engine/dna/ScoreParsers.py` | `engine.dna.ScoreParsers` | `529` | `14` | `C85` | `279` | `6` | `0` | `2` / `30` |
| `engine/dna/ScorePartRouting.py` | `engine.dna.ScorePartRouting` | `374` | `13` | `C130` | `173` | `11` | `0` | `1` / `19` |

### `engine/dna/CorpusBuilder.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LOGGER` | `L41` | `logging.getLogger(__name__)` |
| `_LOSSLESS_AUDIO_EXTS` | `L43` | `frozenset(('.flac', '.wav'))` |
| `_AUDIO_EXT_RANK` | `L44` | `{'.flac': 0, '.wav': 1, '.opus': 2, '.m4a': 3, '.mp3': 4, '.ogg': 5, '.mp4': 6, '.webm': 7}` |
| `_SCORE_EXT_RANK` | `L47` | `{'.musicxml': 0, '.mxl': 1, '.xml': 2, '.mid': 3, '.midi': 4}` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_findPairedLiveAudio` | internal | `L52` | `10` | `(scorePath) -> Path \| None` | Locate a paired live recording beside `scorePath` (lossless .flac/.wav prioritized, case-insensitive). |
| `_makeExemplarHint` | internal | `L75` | `5` | `(node, audioSource) -> str` | Create a compact, non-leaky stylistic hint string for Bagian C/D symbolic guidance. |
| `_scanRealScores` | internal | `L90` | `9` | `(directory) -> list[Path]` | - |
| `_parseScoreForCorpus` | internal | `L105` | `3` | `(fp, preset, maxBars, *, allowStringsTranscription) -> CandidateNoteGraph \| None` | - |
| `_sortCompiledPairs` | internal | `L120` | `1` | `(pairs) -> list[tuple[BarFootprintNode, str]]` | - |
| `_finalizeCompiledUniverse` | internal | `L124` | `4` | `(compiledPairs, outDbPath, preset, codecProfile) -> UniverseManifest` | - |
| `compileDnaUniverse` | **public** | `L138` | `7` | `(preset, outDbPath, piecesPerStyle, barsPerPiece, codecProfile, scoresDir, calibrationStore,...` | 100% Real External-Corpus Blackbox Universe Compiler. |
| `_allowStringsCorpusTranscription` | internal | `L177` | `3` | `(preset) -> bool` | Enable keyboard-to-strings transcription only for pure string presets (vocal/brass/percussion blocked). |
| `_collectPieceSpecs` | internal | `L182` | `6` | `(scoreFiles, targetDir, preset, piecesPerStyle, barsPerPiece) -> list[tuple[str, str, Candid...` | - |
| `_safeIndexedStem` | internal | `L205` | `4` | `(idx, pieceId) -> str` | - |
| `_dtwCachePath` | internal | `L211` | `5` | `(liveAudio, pid, presetName, maxBars, tempoBpm, sampleRate, cacheDir) -> Path` | - |
| `_writeJsonAtomic` | internal | `L221` | `1` | `(path, payload) -> None` | - |
| `_isValidDtwCache` | internal | `L228` | `7` | `(cacheJson) -> bool` | - |
| `_loadRenderedReferencePcm` | internal | `L238` | `2` | `(wavPath, codecProfile, ccfg, ffmpegPath) -> tuple[np.ndarray, int]` | - |
| `_packSingleRenderedPiece` | internal | `L251` | `9` | `(pieceId, styleLabel, graph, wp, liveAudio, preset, codecProfile, calibrationStore, dynKey,...` | - |
| `_renderAndPackPieces` | internal | `L278` | `4` | `(pieceSpecs, preset, codecProfile, calibrationStore, dynKey, ccfg, musescorePath, ffmpegPath...` | - |
| `_collectScaledSpecs` | internal | `L309` | `10` | `(scoreFiles, targetDir, preset, maxPerStyle, maxBars) -> tuple[list[tuple[str, str, Candidat...` | - |
| `_packSingleLiveDtwItem` | internal | `L338` | `8` | `(pid, lbl, subGraph, wp, liveAudio, cacheJson, preset, calibrationStore, dynKey, ccfg, ffmpe...` | - |
| `_packLiveDtwRenders` | internal | `L372` | `6` | `(needRender, preset, calibrationStore, dynKey, ccfg, musescorePath, ffmpegPath, codecProfile...` | - |
| `_loadCachedLiveBarSlices` | internal | `L410` | `7` | `(liveAudio, cacheJson, ccfg, ffmpegPath, codecProfile) -> dict[int, np.ndarray] \| None` | - |
| `_prepareLiveSpecs` | internal | `L438` | `8` | `(liveSpecs, maxBars, cacheDir, presetName, sampleRate) -> tuple[list[tuple[str, str, Candida...` | - |
| `_packRemainingScaledSpecs` | internal | `L461` | `8` | `(preparedLive, packedIdxs, scoreOnlySpecs, preset, calibrationStore, dynKey, ccfg, ffmpegPat...` | - |
| `compileScaledDnaUniverse` | **public** | `L488` | `10` | `(preset, outDbPath, maxPerStyle, barsPerPiece, codecProfile, scoresDir, calibrationStore, mu...` | Gate 6 Large-Scale Real External-Corpus Blackbox Compiler (300-400+ real scores + live audio). |

### `engine/dna/CorpusCatalog.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `DEFAULT_EXTERNAL_CORPUS_DIR` | `L16` | `DATA_DIR / 'external_corpus'` |
| `DEFAULT_SCALED_CORPUS_DIR` | `L17` | `DATA_DIR / 'external_corpus_scaled'` |
| `DEFAULT_BLIND_BENCHMARK_DIR` | `L18` | `DATA_DIR / 'blind_benchmarks'` |
| `HOLD_OUT_PATTERNS` | `L20` | `('etudes_op_25/11', 'etudes_op_25_11', 'winter_wind', 'winterwind', 'op25_11', 'op_25_11', 'op_25_no_11', 'mountain_king', 'peer_gynt', 'don_juan', 'donjuan', 'strauss_op_20', 'strauss_op20', 'bwv_1007', 'bwv1007', 'b...` |
| `_HTTP_HEADERS` | `L58` | `{'User-Agent': 'SaveMyMusic-RealCorpusFetcher/1.0 (https://github.com/SaveMyMusic; academic-research)'}` |
| `_ASAP_RAW` | `L59` | `'https://raw.githubusercontent.com/fosfrancesco/asap-dataset/master'` |
| `_OPENSCORE_LIEDER_RAW` | `L60` | `'https://raw.githubusercontent.com/OpenScore/Lieder/main/scores'` |
| `REAL_EXTERNAL_CORPUS_SPECS` | `L82` | `[ExternalScoreSpec(pieceId='bach_bwv_846_prelude', styleLabel='bach', composer='Bach', title='WTC Book 1 Prelude No. 1 in C major BWV 846', scoreUrl=f'{_ASAP_RAW}/Bach/Prelude/bwv_846/xml_score.musicxml', scoreExt='.m...` |
| `BLIND_BENCHMARK_SPECS` | `L119` | `{'chopin_winter_wind': {'title': 'Chopin Etude Op. 25 No. 11 in A minor (Winter Wind)', 'preset': 'solo_piano', 'expected_style': 'chopin', 'score_url': f'{_ASAP_RAW}/Chopin/Etudes_op_25/11/xml_score.musicxml', 'score...` |
| `SCALED_LIVE_AUDIO_MAP` | `L140` | `{'bach/prelude/bwv_846': 'File:JS Bach - Well Tempered Clavier - Prelude in Fugue No.1 in C major.ogg', 'bach/prelude/bwv_847': 'File:Kimiko Ishizaka - Bach - Well-Tempered Clavier, Book 1 - 03 Prelude No. 2 in C mino...` |
| `_EXTRA_HOLDOUT_REGEXES` | `L206` | `(re.compile('(?<![a-z0-9])(?:etudes?\|chopin)(?:\\s+op(?:us)?)?\\s+25(?:\\s+no)?\\s+11(?![0-9])'), re.compile('(?<![a-z0-9])op(?:us)?\\s+25(?:\\s+no)?\\s+11(?![0-9])'), re.compile('(?<![a-z0-9])grieg(?:\\s+[a-z0-9]+){...` |
| `_HOLD_OUT_NORM_REGEXES` | `L215` | `(*tuple((_compileHoldoutRegex(pat) for pat in HOLD_OUT_PATTERNS)), *_EXTRA_HOLDOUT_REGEXES)` |

#### Classes & Complete Data Contracts

##### `ExternalScoreSpec(CamelModel)` (`L63`)

| Field | Type | Default |
|---|---|---|
| `pieceId` | `str` | `-` |
| `styleLabel` | `str` | `-` |
| `composer` | `str` | `-` |
| `title` | `str` | `-` |
| `scoreUrl` | `str` | `-` |
| `scoreExt` | `str` | `-` |
| `liveAudioWikiTitle` | `str \| None` | `None` |
| `asapPerfMidiUrl` | `str \| None` | `None` |

##### `DownloadedExternalItem(CamelModel)` (`L74`)

| Field | Type | Default |
|---|---|---|
| `pieceId` | `str` | `-` |
| `styleLabel` | `str` | `-` |
| `scorePath` | `Path` | `-` |
| `liveAudioPath` | `Path \| None` | `None` |
| `perfMidiPath` | `Path \| None` | `None` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_foldAccents` | internal | `L179` | `3` | `(raw) -> str` | - |
| `_normalizeHoldoutText` | internal | `L184` | `3` | `(raw) -> str` | Iteratively URL-unquote (max 5 passes), NFKD-fold, split CamelCase & letter-digit boundaries, and normalize spaces. |
| `_compileHoldoutRegex` | internal | `L200` | `3` | `(pattern) -> re.Pattern[str]` | - |
| `isHeldOutPath` | **public** | `L221` | `2` | `(pathOrUrl) -> bool` | - |
| `_sha256File` | internal | `L226` | `2` | `(path) -> str` | - |
| `_filterDictRows` | internal | `L234` | `3` | `(items) -> list[dict[str, Any]]` | - |
| `_loadManifestRecords` | internal | `L238` | `10` | `(manifestPath) -> list[dict[str, Any]]` | - |
| `_collectBlockedHashes` | internal | `L256` | `12` | `(holdoutHashes, holdoutAudioDirs) -> set[str]` | - |
| `verifyDatasetHoldoutFirewall` | **public** | `L274` | `11` | `(datasetManifestPath, holdoutHashes, holdoutAudioDirs) -> dict[str, int]` | Fail-loud holdout firewall verifying normalized work keys/paths AND audio SHA-256 digests. |
| `_slugifyPieceId` | internal | `L300` | `2` | `(raw) -> str` | - |
| `_mapAsapComposerToStyle` | internal | `L305` | `5` | `(composer, scoreRel) -> str` | - |
| `_mapOpenscoreComposerToStyle` | internal | `L320` | `10` | `(folder) -> str \| None` | - |
| `_matchScaledLiveAudio` | internal | `L335` | `3` | `(scoreRel) -> str \| None` | - |

### `engine/dna/ExternalFetcher.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LOGGER` | `L33` | `logging.getLogger(__name__)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_isHeldOutAny` | internal | `L36` | `4` | `(*fields) -> bool` | Check raw and URL-decoded values against the blind-benchmark holdout firewall. |
| `_writeJsonAtomic` | internal | `L41` | `1` | `(path, payload) -> None` | - |
| `_extFromMedia` | internal | `L48` | `4` | `(url, mime) -> str` | - |
| `resolveWikimediaAudioUrl` | **public** | `L56` | `8` | `(wikiTitle, client) -> tuple[str \| None, str]` | Query Wikimedia Commons API for direct original audio URL and extension. |
| `_isHtmlPayload` | internal | `L81` | `4` | `(dst, contentType, firstChunk) -> bool` | - |
| `_streamToTempFile` | internal | `L90` | `6` | `(resp, dst, tmp, ctype, maxBytes) -> int` | - |
| `_downloadFileCached` | internal | `L105` | `8` | `(url, dst, client, maxBytes) -> bool` | - |
| `_discoverOpenscoreMahlerMxl` | internal | `L127` | `8` | `(folderApiUrl, client) -> str \| None` | - |
| `_resolveLiveAudioForItem` | internal | `L143` | `11` | `(spec, styleDir, downloadLiveAudio, client) -> Path \| None` | - |
| `fetchRealExternalCorpus` | **public** | `L159` | `12` | `(corpusDir, piecesPerStyle, downloadLiveAudio, timeoutSec) -> list[DownloadedExternalItem]` | Download and cache real open-source classical & modern scores + live recordings. |
| `_registerWikiAliases` | internal | `L196` | `8` | `(data, out) -> None` | - |
| `_resolveWikimediaBatch` | internal | `L214` | `8` | `(titles, client) -> dict[str, tuple[str, str]]` | Resolve Wikimedia Commons file titles in batches of 25 API calls (with normalization & redirects). |
| `_appendScaledSpec` | internal | `L233` | `4` | `(specs, seenIds, perStyle, maxPerStyle, pieceId, styleLabel, composer, title, scoreUrl, scor...` | - |
| `_collectAsapSpecs` | internal | `L248` | `11` | `(client, specs, seen, perStyle, cap) -> None` | - |
| `_collectStringQuartetSpecs` | internal | `L266` | `10` | `(client, specs, seen, perStyle, cap) -> None` | - |
| `_liederPriority` | internal | `L285` | `7` | `(p) -> tuple[int, int, str]` | - |
| `_collectLiederSpecs` | internal | `L297` | `12` | `(client, specs, seen, perStyle, cap) -> None` | - |
| `_legacyTokensMatch` | internal | `L319` | `12` | `(lst, pidLow) -> bool` | Exact work-ID or exact significant-token matching (prevents vacuous all([]) & op1->op10 leaks). |
| `_legacyLiveMatch` | internal | `L328` | `5` | `(spec, styleDir, legacyCache) -> Path \| None` | - |
| `_downloadWikiLive` | internal | `L347` | `6` | `(spec, styleDir, wikiResolved, wClient) -> Path \| None` | - |
| `_resolveScaledLivePath` | internal | `L359` | `7` | `(spec, styleDir, legacyCache, wikiResolved, wClient) -> Path \| None` | - |
| `_scanLegacyLiveCache` | internal | `L368` | `8` | `() -> dict[str, Path]` | - |
| `_downloadScaledLiveAudios` | internal | `L380` | `5` | `(fetchedScores, wikiResolved, downloadLiveAudio, timeoutSec) -> list[DownloadedExternalItem]` | - |
| `_downloadScaledSpecsPool` | internal | `L396` | `8` | `(specs, root, client, maxPerStyle, maxWorkers) -> list[tuple[ExternalScoreSpec, Path]]` | - |
| `fetchScaledExternalCorpus` | **public** | `L419` | `7` | `(corpusDir, maxPerStyle, downloadLiveAudio, maxWorkers, timeoutSec) -> list[DownloadedExtern...` | Gate 6 Scaled Real Open-Source Corpus Fetcher (shared httpx.Client + post-download quota backfill). |
| `fetchBlindBenchmarkAssets` | **public** | `L443` | `12` | `(benchmarkKey, outDir, timeoutSec) -> tuple[Path, Path]` | Download a strictly held-out real benchmark pair into `data/blind_benchmarks/`. |
| `_normalizeChromaSafe` | internal | `L471` | `2` | `(chroma) -> np.ndarray` | Unit-normalize chroma columns, replacing silent zero columns with uniform unit vectors (0 cosine NaN). |
| `_buildMonotonicWarpMap` | internal | `L483` | `1` | `(refF, liveF) -> tuple[np.ndarray, np.ndarray, np.ndarray]` | Collapse duplicate DTW `refF` indices into (uniqueRef, firstLive, lastLive) so rubato bars are not clipped. |
| `alignLiveAudioToScoreBarSpans` | **public** | `L490` | `8` | `(graph, scoreRefPcm, liveAudioPath, sampleRate, ffmpegPath, cqtCfg) -> tuple[dict[int, np.nd...` | Align a real live recording to a score's BarGridSSOT bars using NaN-safe Chroma-CQT DTW. |
| `alignLiveAudioToScoreBars` | **public** | `L522` | `1` | `(graph, scoreRefPcm, liveAudioPath, sampleRate, ffmpegPath, cqtCfg) -> dict[int, np.ndarray]` | Align a real live recording to a maestro score's bar grid using Chroma-CQT DTW. |

### `engine/dna/ScoreParsers.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `STYLE_CATALOG` | `L22` | `{'bach': ('baroque', 'Real Bach WTC counterpoint: stepwise diatonic polyphony, terraced dynamics, crisp Baroque phrasing'), 'mozart': ('classical', 'Real Mozart Sonatas & Fantasie: Galant balanced phrasing, Alberti cl...` |
| `_STEP_TO_PC` | `L30` | `{'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}` |
| `_BEAT_UNIT_Q` | `L31` | `{'whole': 4.0, 'half': 2.0, 'quarter': 1.0, 'eighth': 0.5, '16th': 0.25}` |
| `_VALID_DYNS` | `L32` | `frozenset(DYNAMICS_ORDER_8)` |
| `_RIT_PAT` | `L33` | `re.compile('\\b(?:rit(?:ardando\|enuto)?\|rall(?:entando)?)\\b\\.?', re.IGNORECASE)` |
| `_ACCEL_PAT` | `L34` | `re.compile('\\b(?:accel(?:erando)?\|stringendo)\\b\\.?', re.IGNORECASE)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_foldPitchToSpec` | internal | `L38` | `3` | `(pitch, spec) -> int` | - |
| `_dynFromVelocity` | internal | `L47` | `3` | `(vel) -> str` | - |
| `_velFromDyn` | internal | `L54` | `1` | `(dyn) -> int` | - |
| `_inferStyleFromPath` | internal | `L58` | `8` | `(scorePath, rootDir) -> str` | - |
| `_stripXmlNamespaces` | internal | `L70` | `8` | `(root) -> ET.Element` | - |
| `_resolveMxlTarget` | internal | `L79` | `10` | `(zf) -> str \| None` | - |
| `_loadMusicxmlRoot` | internal | `L92` | `4` | `(xmlPath) -> ET.Element \| None` | Load XML root from `.musicxml`/`.xml`/`.mxl` and strip XML namespaces cleanly. |
| `_safeFloat` | internal | `L104` | `5` | `(text, default) -> float` | - |
| `_safeInt` | internal | `L114` | `2` | `(text, default) -> int` | - |
| `_parseXmlScoreHeader` | internal | `L119` | `12` | `(root) -> tuple[dict[str, int \| None], dict[str, str], float, int, int, int, str]` | - |
| `_qToSec` | internal | `L145` | `5` | `(qPos, mStartSec, segTempos) -> float` | - |
| `_recordSegTempo` | internal | `L157` | `4` | `(segTempos, qPos, bpm) -> None` | - |
| `_extractNoteArticulation` | internal | `L168` | `9` | `(child, isGrace) -> str` | - |
| `_updateOpenWedge` | internal | `L180` | `12` | `(child, pid, cursorSec, curDyn, openWedges, rawHairpins) -> None` | - |
| `_appendTempoWordCurve` | internal | `L198` | `5` | `(child, cursorSec, mBpm, barQuarters, tempoCurves) -> None` | - |
| `_handleXmlDirection` | internal | `L209` | `6` | `(child, pid, cursorSec, mBpm, curDyn, staffDyns, barQuarters, openWedges, rawHairpins, tempo...` | - |
| `_applyXmlAttributes` | internal | `L228` | `5` | `(attrEl, divisions, transposeSt, barQuarters) -> tuple[int, int, float]` | - |
| `_extendTiedXmlNote` | internal | `L241` | `5` | `(bucket, midi, vClamped, onsetSec, endSec) -> bool` | - |
| `_extractXmlNoteEntry` | internal | `L250` | `11` | `(child, pid, onsetSec, durSec, isGrace, curDyn, transposeSt, rawPartNotes, partStaffSets) ->...` | - |
| `_handleXmlMeasureNote` | internal | `L271` | `9` | `(child, pid, divisions, curBpm, mStartSec, cursorQ, lastOnsetQ, maxQ, curDyn, transposeSt, b...` | - |
| `_walkXmlMeasure` | internal | `L287` | `14` | `(measure, pid, mBpm, divisions, transposeSt, mStartSec, curDyn, staffDyns, barQuarters, open...` | - |
| `_buildXmlNoteEvents` | internal | `L315` | `7` | `(rawPartNotes, partStaffSets, partPrograms, partNames, preset, *, allowStringsTranscription)...` | - |
| `_reconcileSubitoEndDyn` | internal | `L331` | `5` | `(wt, d0, d1) -> str` | - |
| `_finalizeXmlDecorations` | internal | `L338` | `10` | `(rawHairpins, staffInstMap, tempoCurves, actualDur) -> tuple[list[HairpinEvent], list[TempoC...` | - |
| `_recordCanonicalMeasureTimeline` | internal | `L355` | `10` | `(mIdx, mStart, endSec, barQuarters, finalQ, segTempos, lastLoggedBpm, canonStarts, tempoChan...` | - |
| `parseExternalMusicxmlToGraph` | **public** | `L376` | `10` | `(xmlPath, preset, maxBars, *, allowStringsTranscription) -> CandidateNoteGraph \| None` | Parse a real `.musicxml`, `.xml`, or `.mxl` score into a concert-pitch CandidateNoteGraph. |
| `_buildMidiTempoTable` | internal | `L421` | `11` | `(mid) -> tuple[float, int, int, list[int], list[tuple[int, float, int]]]` | - |
| `_midiTickToSec` | internal | `L444` | `1` | `(tick, tpb, ticks, table) -> float` | - |
| `_handleTrackMidiMsg` | internal | `L449` | `12` | `(msg, trIdx, tSec, chProg, active, rawStreams) -> None` | - |
| `_collectMidiTrackStreams` | internal | `L465` | `6` | `(mid, ticks, table) -> tuple[dict[tuple[int, int, int \| None], list[tuple[int, float, float...` | - |
| `_buildMidiNotes` | internal | `L483` | `7` | `(rawStreams, trackNames, preset, maxSec, allowStringsTranscription) -> list[NoteEvent]` | - |
| `parseExternalMidiToGraph` | **public** | `L497` | `12` | `(midiPath, preset, maxBars, *, allowStringsTranscription) -> CandidateNoteGraph \| None` | Parse a real `.mid`/`.midi` file into a CandidateNoteGraph with per-track isolation & dynamic tempo. |

### `engine/dna/ScorePartRouting.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_PART_NAME_KEYWORDS` | `L9` | `((('contrabassoon', 'contrafagott', 'bassoon', 'basson', 'fagott', 'fagotto'), 'bassoon'), (('contrabass clarinet', 'bass clarinet', 'basset horn', 'clarinet', 'clarinette', 'klarinette'), 'clarinet'), (('piccolo trum...` |
| `_KEYBOARD_PART_KW` | `L28` | `('piano', 'pianoforte', 'fortepiano', 'klavier', 'cembalo', 'harpsichord', 'clavecin', 'clavichord', 'keyboard')` |
| `_NON_KEYBOARD_PART_KW` | `L32` | `('violin', 'violon', 'violino', 'geige', 'viola', 'bratsche', 'cello', 'violoncello', 'contrabass', 'contrebasse', 'double bass', 'kontrabass', 'string bass', 'upright bass', 'flute', 'flauto', 'flote', 'piccolo', 're...` |
| `_PART_NAME_PATTERNS` | `L62` | `tuple(((_compileWordPattern(kws), canon) for kws, canon in _PART_NAME_KEYWORDS))` |
| `_KEYBOARD_PAT` | `L65` | `_compileWordPattern(_KEYBOARD_PART_KW)` |
| `_NON_KEYBOARD_PAT` | `L66` | `_compileWordPattern(_NON_KEYBOARD_PART_KW)` |
| `_GENERIC_BASS_PAT` | `L67` | `re.compile('(?<![a-z])bass(?![a-z])', flags=re.IGNORECASE)` |
| `_LEFT_HAND_PAT` | `L68` | `re.compile('(?<![a-z])(?:left(?:\\s+hand)?\|l\\.?\\s*h\\.?\|mano\\s+sinistra\|main\\s+gauche\|linke\\s+hand)(?![a-z])', flags=re.IGNORECASE)` |
| `_RIGHT_HAND_PAT` | `L72` | `re.compile('(?<![a-z])(?:right(?:\\s+hand)?\|r\\.?\\s*h\\.?\|mano\\s+destra\|main\\s+droite\|rechte\\s+hand)(?![a-z])', flags=re.IGNORECASE)` |
| `_ORDINAL_TOKEN_PAT` | `L167` | `re.compile('(?<![a-z0-9])(viii\|vii\|vi\|iv\|v\|iii\|ii\|i\|[1-8](?:st\|nd\|rd\|th)?)(?![a-z0-9])', flags=re.IGNORECASE)` |
| `_ORDINAL_VALUE_MAP` | `L171` | `{'i': 1, '1': 1, '1st': 1, 'ii': 2, '2': 2, '2nd': 2, 'iii': 3, '3': 3, '3rd': 3, 'iv': 4, '4': 4, '4th': 4, 'v': 5, '5': 5, '5th': 5, 'vi': 6, '6': 6, '6th': 6, 'vii': 7, '7': 7, '7th': 7, 'viii': 8, '8': 8, '8th': 8}` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_compileWordPattern` | internal | `L55` | `2` | `(keywords) -> re.Pattern[str]` | - |
| `_normalizePartName` | internal | `L78` | `3` | `(partName) -> str` | Fold Unicode diacritics (NFKD), lowercase, and replace punctuation delimiters with spaces. |
| `_normalizeGmProgram` | internal | `L86` | `4` | `(midiProgram) -> int \| None` | Normalize GM program to 1-based [1..128] (accepts 0-based Acoustic Grand Piano `0 -> 1`). |
| `_isNonKeyboardPart` | internal | `L96` | `10` | `(midiProgram, partName) -> bool` | H-05: Reject non-keyboard (outside GM 1..8 or non-keyboard instrument name) from solo_piano DNA. |
| `_inferPianoHandByLabel` | internal | `L111` | `9` | `(partName) -> str \| None` | - |
| `_routePianoStaff` | internal | `L127` | `9` | `(instIds, avgPitch, staffNum, partName, midiProgram) -> InstrumentSpec \| None` | - |
| `_gmProgramFamily` | internal | `L150` | `10` | `(midiProgram) -> str \| None` | - |
| `_extractPartOrdinal` | internal | `L183` | `2` | `(text) -> int \| None` | Extract primary multi-part index (1..8) ignoring parenthetical notes (takes first ordinal token). |
| `_pickOrdinalMatch` | internal | `L192` | `7` | `(partName, matches) -> InstrumentSpec` | - |
| `_matchPresetByPartName` | internal | `L204` | `13` | `(partName, preset) -> InstrumentSpec \| None` | - |
| `_nearestByMidpoint` | internal | `L223` | `3` | `(cands, avgPitch) -> InstrumentSpec \| None` | - |
| `_isAllowedForStringsTranscription` | internal | `L230` | `12` | `(midiProgram, partName) -> bool` | - |
| `_fallbackStringsTranscription` | internal | `L247` | `9` | `(avgPitch, preset, midiProgram, partName) -> InstrumentSpec \| None` | - |
| `_filterFamilyCandidates` | internal | `L264` | `10` | `(sameFam, gmNorm) -> list[InstrumentSpec]` | - |
| `_isExplicitKeyboardInput` | internal | `L275` | `5` | `(midiProgram, partName) -> bool` | - |
| `_shouldRouteToGrandPiano` | internal | `L285` | `5` | `(instIds, preset, midiProgram, partName) -> bool` | - |
| `_isExplicitUnmatchedName` | internal | `L298` | `5` | `(partName) -> bool` | True when `partName` explicitly names a non-keyboard instrument absent from the preset. |
| `_allowsKeyboardGm` | internal | `L308` | `5` | `(nonKb, inst, gmNorm) -> bool` | - |
| `_matchPresetByGm` | internal | `L314` | `11` | `(preset, midiProgram, avgPitch, partName) -> InstrumentSpec \| None` | - |
| `mapInstrumentForExternal` | **public** | `L334` | `9` | `(midiProgram, avgPitch, preset, staffNum, partName, *, allowStringsTranscription) -> Instrum...` | Strict external part-to-preset mapper (B8 + H-05: zero cross-family or non-keyboard contamination). |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [46. Song DNA Solver & DNA Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) | Next: [48. BYOK Zero-Audio-Egress Contract](48-BYOK-Zero-Audio-Egress-Contract.md)
