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
- **Graphify Community Membership**: `Community 42`, `Community 58`, `Community 111`, `Community 113`
- **Live AST Footprint**: `74` Graphify symbol nodes, `718` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_dna___init___py["__init__.py (8)"]
    UP_engine_Pipeline_py["Pipeline.py (4)"]
    UP_engine_dna_InstrumentTaxonomy_py["InstrumentTaxonomy.py (3)"]
    UP_engine_dna_DNASolver_py["DNASolver.py (1)"]
    UP_engine_ropetree_OrchestrationPrior_py["OrchestrationPrior.py (1)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_dna_CorpusBuilder_py["CorpusBuilder.py"]
    OW_engine_dna_CorpusCatalog_py["CorpusCatalog.py"]
    OW_engine_dna_ExternalFetcher_py["ExternalFetcher.py"]
    OW_engine_dna_ScoreParsers_py["ScoreParsers.py"]
    OW_engine_dna_ScorePartRouting_py["ScorePartRouting.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (59)"]
    DN_engine_Config_py["Config.py (12)"]
    DN_engine_dna_VEBUniverse_py["VEBUniverse.py (8)"]
    DN_engine_ingress_FFmpegLoader_py["FFmpegLoader.py (8)"]
    DN_engine_calibration_DeTailStore_py["DeTailStore.py (6)"]
    DN_engine_dna_Schema_py["Schema.py (6)"]
  end
  UP_engine_Pipeline_py --> OW_engine_dna_CorpusBuilder_py
  UP_engine_dna___init___py --> OW_engine_dna_CorpusBuilder_py
  UP_engine_dna_DNASolver_py --> OW_engine_dna_CorpusBuilder_py
  OW_engine_dna_CorpusBuilder_py --> DN_engine_Schema_py
  OW_engine_dna_CorpusBuilder_py --> DN_engine_dna_VEBUniverse_py
  OW_engine_dna_CorpusBuilder_py --> DN_engine_Config_py
  OW_engine_dna_CorpusBuilder_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_dna_CorpusBuilder_py --> DN_engine_dna_Schema_py
  OW_engine_dna_CorpusBuilder_py --> DN_engine_ingress_FFmpegLoader_py
  OW_engine_dna_ExternalFetcher_py --> OW_engine_dna_CorpusCatalog_py
  UP_engine_dna_InstrumentTaxonomy_py --> OW_engine_dna_CorpusCatalog_py
  UP_engine_ropetree_OrchestrationPrior_py --> OW_engine_dna_CorpusCatalog_py
  OW_engine_dna_CorpusCatalog_py --> DN_engine_Schema_py
  OW_engine_dna_CorpusCatalog_py --> DN_engine_Config_py
  OW_engine_dna_CorpusBuilder_py --> OW_engine_dna_ExternalFetcher_py
  UP_engine_dna___init___py --> OW_engine_dna_ExternalFetcher_py
  UP_engine_Pipeline_py --> OW_engine_dna_ExternalFetcher_py
  OW_engine_dna_ExternalFetcher_py --> DN_engine_Config_py
  OW_engine_dna_ExternalFetcher_py --> DN_engine_Schema_py
  OW_engine_dna_ExternalFetcher_py --> DN_engine_ingress_FFmpegLoader_py
  OW_engine_dna_CorpusBuilder_py --> OW_engine_dna_ScoreParsers_py
  OW_engine_dna_ScoreParsers_py --> DN_engine_Schema_py
  OW_engine_dna_ScoreParsers_py --> OW_engine_dna_ScorePartRouting_py
  OW_engine_dna_ScorePartRouting_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/dna/__init__.py` | `8` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/Pipeline.py` | `4` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/dna/InstrumentTaxonomy.py` | `3` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/dna/DNASolver.py` | `1` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/ropetree/OrchestrationPrior.py` | `1` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `59` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `12` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/dna/VEBUniverse.py` | `8` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/ingress/FFmpegLoader.py` | `8` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/calibration/DeTailStore.py` | `6` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/dna/Schema.py` | `6` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/ingress/CodecProfile.py` | `6` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/dna/BarPacker.py` | `5` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/calibration/MuseScoreOracle.py` | `4` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/export/MusicXMLWriter.py` | `4` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |
| `engine/structure/KeyDetector.py` | `3` | [18-Key-Viterbi-HMM-And-Form-Analyzer](18-Key-Viterbi-HMM-And-Form-Analyzer.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_gate6_dna_scale.py` | `6` |
| `tests/test_s06_dna_csr_parsers_packer.py` | `6` |
| `tests/test_real_world_blind_benchmarks.py` | `4` |
| `tests/test_s01_hygiene_bugs_polar.py` | `3` |
| `tests/test_s09_urtext_dual_output.py` | `3` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `3` |
| `tests/test_s14b_rednote_and_belief_reinforcement.py` | `3` |
| `tests/test_dna_part_b.py` | `2` |
| `tests/test_dna_part_c.py` | `2` |
| `tests/test_dna_part_d.py` | `2` |
| `tests/test_gate4_piano_e2e.py` | `2` |
| `tests/test_gate1_neural_piano.py` | `1` |
| `tests/test_gate3_quantizer_engraving.py` | `1` |
| `tests/test_gate5_neural_orchestra.py` | `1` |
| `tests/test_unit1a_ingress_hall_tuning_codec.py` | `1` |
| `tests/test_unit1b_musesounds_cal_and_prior.py` | `1` |
| `tests/test_unit1e_hybrid_ropetree_dna_loop.py` | `1` |
| `tests/test_unit1g_full_fase1_winter_wind.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/dna/CorpusBuilder.py` | `engine.dna.CorpusBuilder` | `386` | `15` | `C58` | `203` | `1` | `0` | `2` / `11` |
| `engine/dna/CorpusCatalog.py` | `engine.dna.CorpusCatalog` | `200` | `10` | `C111` | `62` | `10` | `2` | `1` / `4` |
| `engine/dna/ExternalFetcher.py` | `engine.dna.ExternalFetcher` | `477` | `12` | `C111` | `212` | `1` | `0` | `6` / `14` |
| `engine/dna/ScoreParsers.py` | `engine.dna.ScoreParsers` | `478` | `15` | `C42` | `190` | `4` | `0` | `2` / `19` |
| `engine/dna/ScorePartRouting.py` | `engine.dna.ScorePartRouting` | `126` | `14` | `C113` | `51` | `3` | `0` | `0` / `7` |

### `engine/dna/CorpusBuilder.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LOGGER` | `L43` | `logging.getLogger(__name__)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_findPairedLiveAudio` | internal | `L46` | `5` | `(scorePath) -> Path \| None` | Locate a paired live concert recording beside `score_path` (`<stem>_live.*`). |
| `_makeExemplarHint` | internal | `L55` | `5` | `(node, audioSource) -> str` | Create a compact, non-leaky stylistic hint string for Bagian C/D symbolic guidance. |
| `_scanRealScores` | internal | `L70` | `6` | `(directory) -> list[Path]` | - |
| `_parseScoreForCorpus` | internal | `L81` | `3` | `(fp, preset, maxBars, *, allowStringsTranscription) -> CandidateNoteGraph \| None` | - |
| `_finalizeCompiledUniverse` | internal | `L96` | `3` | `(compiledPairs, outDbPath, preset, codecProfile) -> UniverseManifest` | - |
| `compileDnaUniverse` | **public** | `L110` | `7` | `(preset, outDbPath, piecesPerStyle, barsPerPiece, codecProfile, scoresDir, calibrationStore,...` | 100% Real External-Corpus Blackbox Universe Compiler. |
| `_collectPieceSpecs` | internal | `L146` | `8` | `(scoreFiles, targetDir, preset, piecesPerStyle, barsPerPiece) -> list[tuple[str, str, Candid...` | - |
| `_renderAndPackPieces` | internal | `L170` | `13` | `(pieceSpecs, preset, codecProfile, calibrationStore, dynKey, ccfg, musescorePath, ffmpegPath...` | - |
| `_collectScaledSpecs` | internal | `L205` | `11` | `(scoreFiles, targetDir, preset, maxPerStyle, maxBars) -> tuple[list[tuple[str, str, Candidat...` | - |
| `_packLiveDtwRenders` | internal | `L234` | `14` | `(needRender, preset, calibrationStore, dynKey, ccfg, musescorePath, ffmpegPath) -> tuple[lis...` | - |
| `_loadCachedLiveBarSlices` | internal | `L278` | `8` | `(liveAudio, cacheJson, ccfg, ffmpegPath) -> dict[int, np.ndarray] \| None` | - |
| `_prepareLiveSpecs` | internal | `L298` | `7` | `(liveSpecs, maxBars) -> tuple[list[tuple[str, str, CandidateNoteGraph, Path, Path]], list[tu...` | - |
| `compileScaledDnaUniverse` | **public** | `L314` | `15` | `(preset, outDbPath, maxPerStyle, barsPerPiece, codecProfile, scoresDir, calibrationStore, mu...` | Gate 6 Large-Scale Real External-Corpus Blackbox Compiler (300-400+ real scores + live audio). |

### `engine/dna/CorpusCatalog.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `DEFAULT_EXTERNAL_CORPUS_DIR` | `L9` | `DATA_DIR / 'external_corpus'` |
| `DEFAULT_SCALED_CORPUS_DIR` | `L10` | `DATA_DIR / 'external_corpus_scaled'` |
| `DEFAULT_BLIND_BENCHMARK_DIR` | `L11` | `DATA_DIR / 'blind_benchmarks'` |
| `HOLD_OUT_PATTERNS` | `L13` | `('etudes_op_25/11', 'etudes_op_25_11', 'winter_wind', 'winterwind', 'op25_11', 'op_25_11', 'mountain_king', 'peer_gynt', 'don_juan', 'donjuan', 'bwv_1007', 'bwv1007', 'bwv_1011', 'bwv1011', 'bwv_1004', 'bwv1004', 'kod...` |
| `_HTTP_HEADERS` | `L37` | `{'User-Agent': 'SaveMyMusic-RealCorpusFetcher/1.0 (https://github.com/SaveMyMusic; academic-research)'}` |
| `_ASAP_RAW` | `L38` | `'https://raw.githubusercontent.com/fosfrancesco/asap-dataset/master'` |
| `_OPENSCORE_LIEDER_RAW` | `L39` | `'https://raw.githubusercontent.com/OpenScore/Lieder/main/scores'` |
| `REAL_EXTERNAL_CORPUS_SPECS` | `L61` | `[ExternalScoreSpec(pieceId='bach_bwv_846_prelude', styleLabel='bach', composer='Bach', title='WTC Book 1 Prelude No. 1 in C major BWV 846', scoreUrl=f'{_ASAP_RAW}/Bach/Prelude/bwv_846/xml_score.musicxml', scoreExt='.m...` |
| `BLIND_BENCHMARK_SPECS` | `L98` | `{'chopin_winter_wind': {'title': 'Chopin Etude Op. 25 No. 11 in A minor (Winter Wind)', 'preset': 'solo_piano', 'expected_style': 'chopin', 'score_url': f'{_ASAP_RAW}/Chopin/Etudes_op_25/11/xml_score.musicxml', 'score...` |
| `SCALED_LIVE_AUDIO_MAP` | `L119` | `{'bach/prelude/bwv_846': 'File:JS Bach - Well Tempered Clavier - Prelude in Fugue No.1 in C major.ogg', 'bach/prelude/bwv_847': 'File:Kimiko Ishizaka - Bach - Well-Tempered Clavier, Book 1 - 03 Prelude No. 2 in C mino...` |

#### Classes & Complete Data Contracts

##### `ExternalScoreSpec(CamelModel)` (`L42`)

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

##### `DownloadedExternalItem(CamelModel)` (`L53`)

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
| `isHeldOutPath` | **public** | `L158` | `2` | `(pathOrUrl) -> bool` | - |
| `_slugifyPieceId` | internal | `L163` | `2` | `(raw) -> str` | - |
| `_mapAsapComposerToStyle` | internal | `L168` | `5` | `(composer, scoreRel) -> str` | - |
| `_mapOpenscoreComposerToStyle` | internal | `L183` | `10` | `(folder) -> str \| None` | - |
| `_matchScaledLiveAudio` | internal | `L198` | `3` | `(scoreRel) -> str \| None` | - |

### `engine/dna/ExternalFetcher.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LOGGER` | `L17` | `logging.getLogger(__name__)` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_extFromMedia` | internal | `L42` | `5` | `(url, mime) -> str` | - |
| `resolveWikimediaAudioUrl` | **public** | `L50` | `7` | `(wikiTitle, client) -> tuple[str \| None, str]` | Query Wikimedia Commons API for direct original audio URL and extension. |
| `_downloadFileCached` | internal | `L72` | `8` | `(url, dst, client, maxBytes) -> bool` | - |
| `_discoverOpenscoreMahlerMxl` | internal | `L99` | `6` | `(folderApiUrl, client) -> str \| None` | - |
| `_resolveLiveAudioForItem` | internal | `L113` | `9` | `(spec, styleDir, downloadLiveAudio, client) -> Path \| None` | - |
| `fetchRealExternalCorpus` | **public** | `L132` | `10` | `(corpusDir, piecesPerStyle, downloadLiveAudio, timeoutSec) -> list[DownloadedExternalItem]` | Download and cache real open-source classical & modern scores + live recordings. |
| `_resolveWikimediaBatch` | internal | `L168` | `12` | `(titles, client) -> dict[str, tuple[str, str]]` | Resolve Wikimedia Commons file titles in batches of 25 API calls. |
| `_appendScaledSpec` | internal | `L199` | `6` | `(specs, seenIds, perStyle, maxPerStyle, pieceId, styleLabel, composer, title, scoreUrl, scor...` | - |
| `_collectAsapSpecs` | internal | `L213` | `11` | `(client, specs, seen, perStyle, cap) -> None` | - |
| `_collectStringQuartetSpecs` | internal | `L231` | `10` | `(client, specs, seen, perStyle, cap) -> None` | - |
| `_liederPriority` | internal | `L250` | `7` | `(p) -> tuple[int, int, str]` | - |
| `_collectLiederSpecs` | internal | `L262` | `12` | `(client, specs, seen, perStyle, cap) -> None` | - |
| `_legacyLiveMatch` | internal | `L284` | `6` | `(spec, styleDir, legacyCache) -> Path \| None` | - |
| `_downloadWikiLive` | internal | `L294` | `5` | `(spec, styleDir, wikiResolved, wClient) -> Path \| None` | - |
| `_resolveScaledLivePath` | internal | `L306` | `6` | `(spec, styleDir, legacyCache, wikiResolved, wClient) -> Path \| None` | - |
| `_downloadScaledLiveAudios` | internal | `L320` | `9` | `(fetchedScores, wikiResolved, downloadLiveAudio, timeoutSec) -> list[DownloadedExternalItem]` | - |
| `fetchScaledExternalCorpus` | **public** | `L342` | `11` | `(corpusDir, maxPerStyle, downloadLiveAudio, maxWorkers, timeoutSec) -> list[DownloadedExtern...` | Gate 6 Scaled Real Open-Source Corpus Fetcher (ASAP + OpenScore StringQuartets + Lieder). |
| `fetchBlindBenchmarkAssets` | **public** | `L376` | `11` | `(benchmarkKey, outDir, timeoutSec) -> tuple[Path, Path]` | Download a strictly held-out real benchmark pair into `data/blind_benchmarks/`. |
| `alignLiveAudioToScoreBarSpans` | **public** | `L406` | `5` | `(graph, scoreRefPcm, liveAudioPath, sampleRate, ffmpegPath, cqtCfg) -> tuple[dict[int, np.nd...` | Align a real live recording to a maestro score's bar grid using Chroma-CQT DTW, returning true timestamps. |
| `alignLiveAudioToScoreBars` | **public** | `L443` | `1` | `(graph, scoreRefPcm, liveAudioPath, sampleRate, ffmpegPath, cqtCfg) -> dict[int, np.ndarray]` | Align a real live recording to a maestro score's bar grid using Chroma-CQT DTW. |

### `engine/dna/ScoreParsers.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `STYLE_CATALOG` | `L31` | `{'bach': ('baroque', 'Real Bach WTC counterpoint: stepwise diatonic polyphony, terraced dynamics, crisp Baroque phrasing'), 'mozart': ('classical', 'Real Mozart Sonatas & Fantasie: Galant balanced phrasing, Alberti cl...` |
| `_STYLE_EXPRESSION_WORD` | `L40` | `{'bach': 'semplice', 'mozart': 'grazioso', 'chopin': 'cantabile', 'liszt': 'con fuoco', 'mahler': 'espressivo', 'extended_modern': 'molto colorato'}` |
| `_STEP_TO_PC` | `L44` | `{'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}` |
| `_MIN_NOTE_DUR_SEC` | `L46` | `0.015` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_foldPitchToSpec` | internal | `L49` | `3` | `(pitch, spec) -> int` | - |
| `_dynFromVelocity` | internal | `L58` | `3` | `(vel) -> str` | - |
| `_velFromDyn` | internal | `L65` | `1` | `(dyn) -> int` | - |
| `_inferStyleFromPath` | internal | `L69` | `8` | `(scorePath, rootDir) -> str` | - |
| `_loadMusicxmlRoot` | internal | `L83` | `12` | `(xmlPath) -> ET.Element \| None` | Load XML root from either uncompressed `.musicxml`/`.xml` or compressed `.mxl` ZIP. |
| `_safeFloat` | internal | `L101` | `4` | `(text, default) -> float` | - |
| `_parseXmlScoreHeader` | internal | `L108` | `15` | `(root) -> tuple[dict[str, int \| None], dict[str, str], float, int, int, int, str]` | - |
| `_collectMeasureTempos` | internal | `L133` | `6` | `(root, defaultBpm, maxBars) -> dict[int, float]` | - |
| `_extractNoteArticulation` | internal | `L149` | `9` | `(child, isGrace) -> str` | - |
| `_updateOpenWedge` | internal | `L165` | `6` | `(child, cursorSec, curDyn, openWedge, leadInstId, hairpins) -> tuple[str, float, str] \| None` | - |
| `_appendTempoWordCurve` | internal | `L186` | `6` | `(child, cursorSec, mBpm, mSpq, tsNum, tempoCurves) -> None` | - |
| `_handleXmlDirection` | internal | `L202` | `6` | `(child, cursorSec, mBpm, curDyn, openWedge, tsNum, leadInstId, hairpins, tempoCurves) -> tup...` | - |
| `_parseTransposeSemitones` | internal | `L227` | `2` | `(attrEl, current) -> int` | - |
| `_extendTiedXmlNote` | internal | `L236` | `5` | `(bucket, midi, vClamped, onsetSec, endSec) -> bool` | - |
| `_extractXmlNoteEntry` | internal | `L251` | `14` | `(child, pid, onsetSec, durSec, isGrace, curDyn, transposeSemitones, rawPartNotes, partStaffS...` | - |
| `_walkXmlMeasure` | internal | `L289` | `12` | `(measure, pid, mBpm, divisions, transposeSemitones, cursorSec, curDyn, openWedge, tsNum, lea...` | - |
| `_buildXmlNoteEvents` | internal | `L333` | `7` | `(rawPartNotes, partStaffSets, partPrograms, partNames, preset, *, allowStringsTranscription)...` | - |
| `parseExternalMusicxmlToGraph` | **public** | `L357` | `11` | `(xmlPath, preset, maxBars, *, allowStringsTranscription) -> CandidateNoteGraph \| None` | Parse a real `.musicxml`, `.xml`, or `.mxl` score into a concert-pitch CandidateNoteGraph. |
| `_collectMidiChannelEvents` | internal | `L401` | `8` | `(mid) -> tuple[float, int, int, dict[int, int], dict[int, list[tuple[int, float, float, int]]]]` | - |
| `_handleMidiChannelMsg` | internal | `L423` | `11` | `(msg, t, chProg, active, rawByCh) -> None` | - |
| `parseExternalMidiToGraph` | **public** | `L442` | `11` | `(midiPath, preset, maxBars, *, allowStringsTranscription) -> CandidateNoteGraph \| None` | Parse a real open-source `.mid`/`.midi` file into a CandidateNoteGraph with Krumhansl-Schmuckler key estimation. |

### `engine/dna/ScorePartRouting.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_PART_NAME_KEYWORDS` | `L5` | `((('contrabass', 'double bass', 'kontrabass', 'string bass'), 'contrabass'), (('violoncello', 'cello'), 'cello'), (('viola', 'bratsche'), 'viola'), (('violin', 'violino', 'geige'), 'violin'), (('piccolo', 'flute', 'fl...` |
| `_KEYBOARD_PART_KW` | `L22` | `('piano', 'klavier', 'cembalo', 'harpsichord', 'organ', 'clavichord', 'forte', 'keyboard')` |
| `_NON_KEYBOARD_PART_KW` | `L26` | `('violin', 'violino', 'geige', 'viola', 'bratsche', 'cello', 'violoncello', 'contrabass', 'double bass', 'kontrabass', 'flute', 'flauto', 'piccolo', 'oboe', 'clarinet', 'bassoon', 'fagott', 'horn', 'corno', 'trumpet',...` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_isNonKeyboardPart` | internal | `L35` | `7` | `(midiProgram, partName) -> bool` | H-05: Reject non-keyboard strings/vocal/wind/brass parts from contaminating solo_piano DNA. |
| `_routePianoStaff` | internal | `L45` | `9` | `(instIds, avgPitch, staffNum, partName, midiProgram) -> InstrumentSpec \| None` | - |
| `_gmProgramFamily` | internal | `L62` | `7` | `(midiProgram) -> str \| None` | - |
| `_matchPresetByPartName` | internal | `L78` | `8` | `(partName, preset) -> InstrumentSpec \| None` | - |
| `_nearestByMidpoint` | internal | `L90` | `1` | `(cands, avgPitch) -> InstrumentSpec` | - |
| `_fallbackStringsTranscription` | internal | `L94` | `7` | `(avgPitch, preset) -> InstrumentSpec \| None` | - |
| `_mapInstrumentForExternal` | internal | `L102` | `14` | `(midiProgram, avgPitch, preset, staffNum, partName, *, allowStringsTranscription) -> Instrum...` | Strict external part-to-preset mapper (B8 + H-05: zero cross-family or non-keyboard contamination). |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [46. Song DNA Solver & DNA Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) | Next: [48. BYOK Zero-Audio-Egress Contract](48-BYOK-Zero-Audio-Egress-Contract.md)
