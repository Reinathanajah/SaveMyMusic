# 47. External Corpus Builder, Score Parsers & Anti-Leakage Filter

> ASAP/OpenScore ingestion (`CorpusBuilder.py`, `CorpusCatalog.py`, `ExternalFetcher.py`, `ScoreParsers.py`) and retrieval benchmarks (`Benchmark.py`).

## Zero-Leakage Real External Corpus Pipeline

Stage 3++ DNA universes are compiled strictly from real open-source musical scores (ASAP, OpenScore, Public Domain MusicXML/MIDI) and aligned Wikimedia live performances — never synthetic toy placeholders:

- **`ExternalFetcher.py` & `CorpusCatalog.py`**: Manages public-domain score manifests, downloads paired live concert audio, computes DTW score-to-audio bar alignment (`alignLiveAudioToScoreBars`), and enforces `isHeldOutPath` so blind benchmark pieces (e.g., Chopin Op. 25 No. 11 *Winter Wind*, Grieg *Mountain King*, Strauss *Don Juan*) are **strictly excluded** from every corpus and prior build.
- **`ScoreParsers.py`**: Parses `.musicxml`, compressed `.mxl` archives (reading `META-INF/container.xml`), and `.mid` files into normalized `CandidateNoteGraph` instances with automatic instrument folding onto target presets.
- **`CorpusBuilder.py`**: Orchestrates batched `MuseScore4.exe -j` rendering + forward lossy codec matching (`youtube_opus128` / `social_lossy_mix`) + `BarPacker` -> atomic `DNAUniverseStore.writeCompiledUniverse`.
- **`Benchmark.py`**: Evaluates retrieval latency, vEB exactness, and style classification precision/recall on unseen held-out test sets.

## Mathematical Formulations & Corpus Normalization Pipeline

`ScoreParsers.py`, `CorpusCatalog.py`, `ExternalFetcher.py`, and `CorpusBuilder.py` normalize heterogeneous `.musicxml`, `.mid`, and `.krn` scores into **key-invariant, tempo-normalized bar footprints** `f_m` before packing into `.smmdna` shards:

$$
p_{\text{rel}} = (p_{\text{midi}} - p_{\text{tonic}}) \bmod 12, \qquad \tau_{\text{rel}} = \frac{t - t_{\text{barStart}}}{t_{\text{barEnd}} - t_{\text{barStart}}} \in [0, 1)
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 5B: Stage 3++ vEB DNA**
- **Owned Tree Nodes**: `4` module(s) (`CorpusBuilder.py, CorpusCatalog.py, ExternalFetcher.py, ScoreParsers.py`)
- **Graphify Community Membership**: `Community 7`, `Community 22`, `Community 32`, `Community 42`, `Community 111`
- **Live AST Footprint**: `65` Graphify symbol nodes, `626` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_dna___init___py["__init__.py (8)"]
    UP_engine_Pipeline_py["Pipeline.py (4)"]
    UP_engine_dna_DNASolver_py["DNASolver.py (1)"]
    UP_engine_ropetree_OrchestrationPrior_py["OrchestrationPrior.py (1)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_dna_CorpusBuilder_py["CorpusBuilder.py"]
    OW_engine_dna_CorpusCatalog_py["CorpusCatalog.py"]
    OW_engine_dna_ExternalFetcher_py["ExternalFetcher.py"]
    OW_engine_dna_ScoreParsers_py["ScoreParsers.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (50)"]
    DN_engine_Config_py["Config.py (11)"]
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
  OW_engine_dna_CorpusBuilder_py --> DN_engine_dna_Schema_py
  OW_engine_dna_CorpusBuilder_py --> DN_engine_calibration_DeTailStore_py
  OW_engine_dna_CorpusBuilder_py --> DN_engine_ingress_FFmpegLoader_py
  OW_engine_dna_ExternalFetcher_py --> OW_engine_dna_CorpusCatalog_py
  UP_engine_ropetree_OrchestrationPrior_py --> OW_engine_dna_CorpusCatalog_py
  OW_engine_dna_CorpusCatalog_py --> DN_engine_Schema_py
  OW_engine_dna_CorpusCatalog_py --> DN_engine_Config_py
  OW_engine_dna_CorpusBuilder_py --> OW_engine_dna_ExternalFetcher_py
  UP_engine_dna___init___py --> OW_engine_dna_ExternalFetcher_py
  UP_engine_Pipeline_py --> OW_engine_dna_ExternalFetcher_py
  OW_engine_dna_ExternalFetcher_py --> DN_engine_ingress_FFmpegLoader_py
  OW_engine_dna_ExternalFetcher_py --> DN_engine_Config_py
  OW_engine_dna_ExternalFetcher_py --> DN_engine_Schema_py
  OW_engine_dna_CorpusBuilder_py --> OW_engine_dna_ScoreParsers_py
  OW_engine_dna_ScoreParsers_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/dna/__init__.py` | `8` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/Pipeline.py` | `4` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/dna/DNASolver.py` | `1` | [46-Song-DNA-Solver-And-DNA-Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) |
| `engine/ropetree/OrchestrationPrior.py` | `1` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `50` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/Config.py` | `11` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/dna/VEBUniverse.py` | `8` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/ingress/FFmpegLoader.py` | `8` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/calibration/DeTailStore.py` | `6` | [11-DeTailStore-And-Multi-Dynamic-Basis](11-DeTailStore-And-Multi-Dynamic-Basis.md) |
| `engine/dna/Schema.py` | `6` | [44-Sparse-VEB-Tree-And-Morton-Bitstrings](44-Sparse-VEB-Tree-And-Morton-Bitstrings.md) |
| `engine/ingress/CodecProfile.py` | `6` | [08-Social-Lossy-Codec-Profiles](08-Social-Lossy-Codec-Profiles.md) |
| `engine/dna/BarPacker.py` | `5` | [45-DNA-Universe-Store-And-Laplace-Shards](45-DNA-Universe-Store-And-Laplace-Shards.md) |
| `engine/calibration/MuseScoreOracle.py` | `4` | [09-MuseScore4-Batch-Oracle](09-MuseScore4-Batch-Oracle.md) |
| `engine/export/MusicXMLWriter.py` | `4` | [51-Note-Measure-And-Score-XML-Emitters](51-Note-Measure-And-Score-XML-Emitters.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_gate6_dna_scale.py` | `6` |
| `tests/test_real_world_blind_benchmarks.py` | `4` |
| `tests/test_s01_hygiene_bugs_polar.py` | `3` |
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
| `engine/dna/CorpusBuilder.py` | `engine.dna.CorpusBuilder` | `376` | `15` | `C32` | `201` | `0` | `0` | `2` / `11` |
| `engine/dna/CorpusCatalog.py` | `engine.dna.CorpusCatalog` | `200` | `10` | `C111` | `59` | `10` | `2` | `1` / `4` |
| `engine/dna/ExternalFetcher.py` | `engine.dna.ExternalFetcher` | `452` | `12` | `C111` | `201` | `0` | `0` | `5` / `14` |
| `engine/dna/ScoreParsers.py` | `engine.dna.ScoreParsers` | `433` | `15` | `C42` | `165` | `5` | `0` | `2` / `19` |

### `engine/dna/CorpusBuilder.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_findPairedLiveAudio` | internal | `L41` | `5` | `(scorePath) -> Path \| None` | Locate a paired live concert recording beside `score_path` (`<stem>_live.*`). |
| `_makeExemplarHint` | internal | `L50` | `5` | `(node, audioSource) -> str` | Create a compact, non-leaky stylistic hint string for Bagian C/D symbolic guidance. |
| `_scanRealScores` | internal | `L65` | `6` | `(directory) -> list[Path]` | - |
| `_parseScoreForCorpus` | internal | `L76` | `3` | `(fp, preset, maxBars) -> CandidateNoteGraph \| None` | - |
| `_finalizeCompiledUniverse` | internal | `L85` | `3` | `(compiledPairs, outDbPath, preset, codecProfile) -> UniverseManifest` | - |
| `compileDnaUniverse` | **public** | `L99` | `7` | `(preset, outDbPath, piecesPerStyle, barsPerPiece, codecProfile, scoresDir, calibrationStore,...` | 100% Real External-Corpus Blackbox Universe Compiler. |
| `_collectPieceSpecs` | internal | `L135` | `6` | `(scoreFiles, targetDir, preset, piecesPerStyle, barsPerPiece) -> list[tuple[str, str, Candid...` | - |
| `_renderAndPackPieces` | internal | `L157` | `13` | `(pieceSpecs, preset, codecProfile, calibrationStore, dynKey, ccfg, musescorePath, ffmpegPath...` | - |
| `_collectScaledSpecs` | internal | `L192` | `9` | `(scoreFiles, targetDir, preset, maxPerStyle, maxBars) -> tuple[list[tuple[str, str, Candidat...` | - |
| `_packLiveDtwRenders` | internal | `L220` | `14` | `(needRender, preset, calibrationStore, dynKey, ccfg, musescorePath, ffmpegPath) -> tuple[lis...` | - |
| `_loadCachedLiveBarSlices` | internal | `L269` | `8` | `(liveAudio, cacheJson, ccfg, ffmpegPath) -> dict[int, np.ndarray] \| None` | - |
| `_prepareLiveSpecs` | internal | `L288` | `7` | `(liveSpecs, maxBars) -> tuple[list[tuple[str, str, CandidateNoteGraph, Path, Path]], list[tu...` | - |
| `compileScaledDnaUniverse` | **public** | `L304` | `15` | `(preset, outDbPath, maxPerStyle, barsPerPiece, codecProfile, scoresDir, calibrationStore, mu...` | Gate 6 Large-Scale Real External-Corpus Blackbox Compiler (300-400+ real scores + live audio). |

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

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_extFromMedia` | internal | `L39` | `5` | `(url, mime) -> str` | - |
| `resolveWikimediaAudioUrl` | **public** | `L47` | `7` | `(wikiTitle, client) -> tuple[str \| None, str]` | Query Wikimedia Commons API for direct original audio URL and extension. |
| `_downloadFileCached` | internal | `L69` | `8` | `(url, dst, client, maxBytes) -> bool` | - |
| `_discoverOpenscoreMahlerMxl` | internal | `L95` | `6` | `(folderApiUrl, client) -> str \| None` | - |
| `_resolveLiveAudioForItem` | internal | `L108` | `9` | `(spec, styleDir, downloadLiveAudio, client) -> Path \| None` | - |
| `fetchRealExternalCorpus` | **public** | `L127` | `10` | `(corpusDir, piecesPerStyle, downloadLiveAudio, timeoutSec) -> list[DownloadedExternalItem]` | Download and cache real open-source classical & modern scores + live recordings. |
| `_resolveWikimediaBatch` | internal | `L163` | `12` | `(titles, client) -> dict[str, tuple[str, str]]` | Resolve Wikimedia Commons file titles in batches of 25 API calls. |
| `_appendScaledSpec` | internal | `L193` | `6` | `(specs, seenIds, perStyle, maxPerStyle, pieceId, styleLabel, composer, title, scoreUrl, scor...` | - |
| `_collectAsapSpecs` | internal | `L207` | `11` | `(client, specs, seen, perStyle, cap) -> None` | - |
| `_collectStringQuartetSpecs` | internal | `L225` | `10` | `(client, specs, seen, perStyle, cap) -> None` | - |
| `_liederPriority` | internal | `L244` | `7` | `(p) -> tuple[int, int, str]` | - |
| `_collectLiederSpecs` | internal | `L256` | `12` | `(client, specs, seen, perStyle, cap) -> None` | - |
| `_legacyLiveMatch` | internal | `L278` | `6` | `(spec, styleDir, legacyCache) -> Path \| None` | - |
| `_downloadWikiLive` | internal | `L288` | `5` | `(spec, styleDir, wikiResolved, wClient) -> Path \| None` | - |
| `_resolveScaledLivePath` | internal | `L300` | `6` | `(spec, styleDir, legacyCache, wikiResolved, wClient) -> Path \| None` | - |
| `_downloadScaledLiveAudios` | internal | `L314` | `9` | `(fetchedScores, wikiResolved, downloadLiveAudio, timeoutSec) -> list[DownloadedExternalItem]` | - |
| `fetchScaledExternalCorpus` | **public** | `L336` | `11` | `(corpusDir, maxPerStyle, downloadLiveAudio, maxWorkers, timeoutSec) -> list[DownloadedExtern...` | Gate 6 Scaled Real Open-Source Corpus Fetcher (ASAP + OpenScore StringQuartets + Lieder). |
| `fetchBlindBenchmarkAssets` | **public** | `L370` | `11` | `(benchmarkKey, outDir, timeoutSec) -> tuple[Path, Path]` | Download a strictly held-out real benchmark pair into `data/blind_benchmarks/`. |
| `alignLiveAudioToScoreBars` | **public** | `L400` | `5` | `(graph, scoreRefPcm, liveAudioPath, sampleRate, ffmpegPath, cqtCfg) -> dict[int, np.ndarray]` | Align a real live recording to a maestro score's bar grid using Chroma-CQT DTW. |

### `engine/dna/ScoreParsers.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `STYLE_CATALOG` | `L20` | `{'bach': ('baroque', 'Real Bach WTC counterpoint: stepwise diatonic polyphony, terraced dynamics, crisp Baroque phrasing'), 'mozart': ('classical', 'Real Mozart Sonatas & Fantasie: Galant balanced phrasing, Alberti cl...` |
| `_STYLE_EXPRESSION_WORD` | `L29` | `{'bach': 'semplice', 'mozart': 'grazioso', 'chopin': 'cantabile', 'liszt': 'con fuoco', 'mahler': 'espressivo', 'extended_modern': 'molto colorato'}` |
| `_STEP_TO_PC` | `L33` | `{'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}` |
| `_FIFTHS_TO_MAJOR_TONIC` | `L34` | `{-7: 'Cb', -6: 'Gb', -5: 'Db', -4: 'Ab', -3: 'Eb', -2: 'Bb', -1: 'F', 0: 'C', 1: 'G', 2: 'D', 3: 'A', 4: 'E', 5: 'B', 6: 'F#', 7: 'C#'}` |
| `_FIFTHS_TO_MINOR_TONIC` | `L35` | `{-7: 'Ab', -6: 'Eb', -5: 'Bb', -4: 'F', -3: 'C', -2: 'G', -1: 'D', 0: 'A', 1: 'E', 2: 'B', 3: 'F#', 4: 'C#', 5: 'G#', 6: 'D#', 7: 'A#'}` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_foldPitchToSpec` | internal | `L38` | `3` | `(pitch, spec) -> int` | - |
| `_dynFromVelocity` | internal | `L47` | `3` | `(vel) -> str` | - |
| `_velFromDyn` | internal | `L54` | `1` | `(dyn) -> int` | - |
| `_routePianoStaff` | internal | `L58` | `8` | `(instIds, avgPitch, staffNum, partName) -> InstrumentSpec` | - |
| `_mapInstrumentForExternal` | internal | `L67` | `10` | `(midiProgram, avgPitch, preset, staffNum, partName) -> InstrumentSpec` | - |
| `_inferStyleFromPath` | internal | `L86` | `8` | `(scorePath, rootDir) -> str` | - |
| `_loadMusicxmlRoot` | internal | `L100` | `12` | `(xmlPath) -> ET.Element \| None` | Load XML root from either uncompressed `.musicxml`/`.xml` or compressed `.mxl` ZIP. |
| `_safeFloat` | internal | `L118` | `4` | `(text, default) -> float` | - |
| `_parseXmlScoreHeader` | internal | `L125` | `15` | `(root) -> tuple[dict[str, int \| None], dict[str, str], float, int, int, int, str]` | - |
| `_collectMeasureTempos` | internal | `L150` | `6` | `(root, defaultBpm, maxBars) -> dict[int, float]` | - |
| `_extractNoteArticulation` | internal | `L166` | `9` | `(child, isGrace) -> str` | - |
| `_updateOpenWedge` | internal | `L182` | `6` | `(child, cursorSec, curDyn, openWedge, leadInstId, hairpins) -> tuple[str, float, str] \| None` | - |
| `_appendTempoWordCurve` | internal | `L203` | `6` | `(child, cursorSec, mBpm, mSpq, tsNum, tempoCurves) -> None` | - |
| `_handleXmlDirection` | internal | `L219` | `6` | `(child, cursorSec, mBpm, curDyn, openWedge, tsNum, leadInstId, hairpins, tempoCurves) -> tup...` | - |
| `_extractXmlNoteEntry` | internal | `L244` | `11` | `(child, pid, onsetSec, durSec, isGrace, curDyn, rawPartNotes, partStaffSets) -> None` | - |
| `_walkXmlMeasure` | internal | `L276` | `11` | `(measure, pid, mBpm, divisions, cursorSec, curDyn, openWedge, tsNum, leadInstId, hairpins, t...` | - |
| `_buildXmlNoteEvents` | internal | `L317` | `6` | `(rawPartNotes, partStaffSets, partPrograms, partNames, preset) -> list[NoteEvent]` | - |
| `parseExternalMusicxmlToGraph` | **public** | `L334` | `12` | `(xmlPath, preset, maxBars) -> CandidateNoteGraph \| None` | Parse a real `.musicxml`, `.xml`, or `.mxl` score into a CandidateNoteGraph. |
| `_collectMidiChannelEvents` | internal | `L374` | `6` | `(mid) -> tuple[float, int, int, dict[int, int], dict[int, list[tuple[int, float, float, int]]]]` | - |
| `_handleMidiChannelMsg` | internal | `L391` | `10` | `(msg, t, chProg, active, rawByCh) -> None` | - |
| `parseExternalMidiToGraph` | **public** | `L408` | `10` | `(midiPath, preset, maxBars) -> CandidateNoteGraph \| None` | Parse a real open-source `.mid`/`.midi` file into a CandidateNoteGraph aligned to `preset`. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [46. Song DNA Solver & DNA Bridge](46-Song-DNA-Solver-And-DNA-Bridge.md) | Next: [48. BYOK Zero-Audio-Egress Contract](48-BYOK-Zero-Audio-Egress-Contract.md)
