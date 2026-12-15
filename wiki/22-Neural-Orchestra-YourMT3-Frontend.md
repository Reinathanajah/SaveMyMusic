# 22. Neural Orchestra (YourMT3+ MoE) Frontend

> Multi-instrument Mixture-of-Experts neural transcription and preset slot mapping in `NeuralOrchestra.py`.

## Pretrained YourMT3+ Mixture-of-Experts Integration

For large multi-family ensembles (`full_orchestra`, `chamber_strings`) where dense tutti masking challenges pure CQT-NMF, `engine/spectral/NeuralOrchestra.py` integrates **YourMT3+ MoE** (`mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops`, checkpoint stored locally outside Git under `data/models/yourmt3/`).

### Key Pipeline Steps

1. **Lazy Checkpoint Provisioning (`ensureYourmt3Checkpoint`) & Keyed Cache (`_CACHED_YOURMT3_KEY`)**: Loads cached local `.ckpt` keyed strictly by `(resolvedPath, device)` without bloating Git, startup imports, or double-allocating weights in RAM when switching checkpoints (`b36_nops` vs `b80_ps2`).
   - **Gate 0-B Locked Winner (`S03`)**: **`b80_ps2`** (`mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b80_ps2/model.ckpt`, `epoch = 284`, `step = 320,000`) outperformed `b36_nops` across real live Bach BWV 1007 (`+0.0310` `dtw_88key_F1` on double-stop Sarabande, `+5.6..+5.8 pp` `GM 42` Cello purity) and aligned Kodály probes (`+0.0194` Scordatura `F1@100ms`, `+0.0140` Extended Techniques `F1@50ms`, `0` Piano bleed). Note: under extreme synthetic `±45c @ 6Hz` vibrato, `b80_ps2` routes `37.5%` of notes to `ch 11` (`Singing Voice`), requiring the multi-channel `{5, 4, 11, 7, 8, 0} + ch 12` harvest mask in `WP-N4` / `WP-C1`.
2. **Chunked Multi-Track Decoding (`RawMT3Note`)**: Produces frozen `RawMT3Note(gmProgram, isDrum, midiPitch, onsetSec, offsetSec, velocity)` events across General MIDI instrument programs.
3. **Preset-Constrained Family Mapping**: Projects GM programs and MIDI pitches strictly onto the active `InstrumentationPreset` instruments (respecting each instrument's `[midiMin, midiMax]` playable range, family affinity, and orchestral doubling priorities), handing the resulting `CandidateNoteGraph` directly into Stage 2 dynamic/conductor/RopeTree refinement.

## Mathematical Formulations & Mixture-of-Experts Multi-Instrument Decoding

`NeuralOrchestra.py` wraps **YourMT3+ (MoE Transformer)** to emit multi-track MIDI tokens `z_t = (time_t, program_t, pitch_t, vel_t)` mapped onto the active `InstrumentationPreset` via **instrument-family affinity projection** `Pi_P`:

$$
\hat{i}(z_t) = \arg\min_{i \in P} \Big\{ d_{\text{GM}}(\text{prog}(z_t),\, \text{prog}(i)) + \lambda_{\text{range}} \cdot \text{outOfRange}(p_t, [p_{\min}^{(i)}, p_{\max}^{(i)}]) \Big\}
$$

- **Hybrid Fusion**: When paired with `CQTNMF.py`, YourMT3+ acts as a **high-recall polyphonic proposal prior** while calibrated NMF enforces exact **MuseSounds timbre and range grounding**.
- **Gate 0-B Locked Checkpoint (`S03`/`S05`) & Immutable Cache (`_CACHED_YOURMT3_KEY`)**: Objective `PolarEvaluator` A/B (`ZERO pc_cosine`, native `264`-bin `HotSpectralDB`) locked **`b80_ps2`** (`epoch = 284`, `step = 320,000`, stored on `D:\SaveMyMusicModels\yourmt3\`) over `b36_nops` (`ms4_bach_prelude`: `mirOnF1 0.9458 vs 0.9319`, `ms4_bach_sarabande`: `dtw88F1 0.7206 vs 0.6992`, live Bach Sarabande: `dtw88F1 0.3964 vs 0.3654`, Kodály Scordatura: `dtw88F1 0.7601 vs 0.7264`, Kodály Ext. Tech: `mirOnF1 0.6316 vs 0.6176`, `+5.6..+20 pp` cleaner `GM 42` Cello identity). `_loadYourmt3Model` keys its single-slot cache by immutable **`(ckpt_sha256, adapter_sha256, device)`** so checkpoint/adapter swaps never collide or double RAM.
- **S05 (`WP-N4`) Direct `MT3_FULL_PLUS` (`R2`) & Routing Fixes (`NeuralOrchestraRouting.py`, `B3`, `B15`)**:
  - **R2 Direct Decode**: `NeuralOrchestra.py` delegates to `YourMT3CacheBridge.transcribeYourmt3WithCache` (`35`-trained `MT3_FULL_PLUS` canonical GM programs bypassing `gm_ext_plus` MIDI collapse, calibrated `512**-0.5` logits, per-`(b, c)` Token Grammar FSM, `fp16` `enc_raw` cache, `50%` solo stride, and temporal MoE entropy `H[B, 110]`).
  - **B3 Piano Concerto Routing**: When `hasPiano = True`, `GM 0..7` routes strictly to `pianoFamily` (`"keyboard"`), never falling through to `"strings"`.
  - **B15 Range, Dynamics & Duration Integrity**: Eliminated silent octave-folding (`_fitPitchToSpec` deleted; out-of-preset pitches are dropped cleanly -> `0` out-of-preset ghosts), replaced hardcoded `dynamic = "mf"` and `confidence = 0.88` with `_velocityToInitialDynamic(velocity)` and calibrated `exp(tokenLogProb)`, and synced `rawDurationSec = round(offsetSec - onsetSec, 4)` inside `_dedupeOverlappingNotes`.
- **O3A Real `PHENICX-Anechoic` Stereo ILD Gate (`G-O3.3` = `FAIL -> CUT`)**: Across all 4 real PHENICX pieces (`N = 7,309` multi-section notes, official `Roomsim` stereo IRs), unsupervised `80 ms` attack-frame ILD yielded only `+0.0053` (`< +0.02` threshold, `mozart -0.0177`, mirrored seating `-0.0094`, `mono = 0.0000`). Stereo ILD is cut from `WP-O3` (`keepStereo = False` stays canonical).

## Graphify Tree Observability

- **Architectural Layer**: **Layer 2: Spectral & Neural**
- **Owned Tree Nodes**: `2` module(s) (`NeuralOrchestra.py, NeuralOrchestraRouting.py`)
- **Graphify Community Membership**: `Community 1`, `Community 31`, `Community 32`, `Community 114`
- **Live AST Footprint**: `27` Graphify symbol nodes, `228` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_spectral_NeuralOrchestra_py["NeuralOrchestra.py"]
    OW_engine_spectral_NeuralOrchestraRouting_py["NeuralOrchestraRouting.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (29)"]
    DN_engine_coupled_YourMT3CacheBridge_py["YourMT3CacheBridge.py (5)"]
    DN_engine_spectral_PianoHandSplitter_py["PianoHandSplitter.py (4)"]
    DN_engine_coupled_StateTensor_py["StateTensor.py (2)"]
    DN_engine_neural_yourmt3_YourMT3Runner_py["YourMT3Runner.py (2)"]
    DN_engine_Config_py["Config.py (1)"]
  end
  OW_engine_spectral_NeuralOrchestraRouting_py --> OW_engine_spectral_NeuralOrchestra_py
  UP_engine_PipelineFrontend_py --> OW_engine_spectral_NeuralOrchestra_py
  OW_engine_spectral_NeuralOrchestra_py --> DN_engine_Schema_py
  OW_engine_spectral_NeuralOrchestra_py --> DN_engine_coupled_YourMT3CacheBridge_py
  OW_engine_spectral_NeuralOrchestra_py --> DN_engine_neural_yourmt3_YourMT3Runner_py
  OW_engine_spectral_NeuralOrchestra_py --> DN_engine_coupled_StateTensor_py
  OW_engine_spectral_NeuralOrchestra_py --> DN_engine_Config_py
  OW_engine_spectral_NeuralOrchestra_py --> OW_engine_spectral_NeuralOrchestraRouting_py
  OW_engine_spectral_NeuralOrchestraRouting_py --> DN_engine_Schema_py
  OW_engine_spectral_NeuralOrchestraRouting_py --> DN_engine_spectral_PianoHandSplitter_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/PipelineFrontend.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `29` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/coupled/YourMT3CacheBridge.py` | `5` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/spectral/PianoHandSplitter.py` | `4` | [21-Piano-Hand-Splitter-Viterbi-DP](21-Piano-Hand-Splitter-Viterbi-DP.md) |
| `engine/coupled/StateTensor.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/neural/yourmt3/YourMT3Runner.py` | `2` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/Config.py` | `1` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_s05_yourmt3_wpn4.py` | `6` |
| `tests/test_gate5_neural_orchestra.py` | `5` |
| `tests/test_yourmt3_loader_and_cache.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/spectral/NeuralOrchestra.py` | `engine.spectral.NeuralOrchestra` | `233` | `8` | `C32` | `104` | `6` | `1` | `4` / `3` |
| `engine/spectral/NeuralOrchestraRouting.py` | `engine.spectral.NeuralOrchestraRouting` | `347` | `13` | `C1` | `124` | `1` | `0` | `2` / `14` |

### `engine/spectral/NeuralOrchestra.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_B80_PS2_REL` | `L33` | `Path('mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b80_ps2') / 'model.ckpt'` |
| `_D_DRIVE_MODELS_DIR` | `L34` | `Path('D:/SaveMyMusicModels/yourmt3')` |
| `DEFAULT_YOURMT3_CKPT` | `L37` | `_D_DRIVE_MODELS_DIR / _B80_PS2_REL if (_D_DRIVE_MODELS_DIR / _B80_PS2_REL).exists() or Path('D:/').exists() else DATA_DIR / 'models' / 'yourmt3' / _B80_PS2_REL` |
| `_YOURMT3_HF_URL` | `L42` | `'https://huggingface.co/spaces/mimbres/YourMT3/resolve/main/amt/logs/2024/mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b80_ps2/checkpoints/model.ckpt'` |
| `_CACHED_YOURMT3` | `L47` | `None` |
| `_CACHED_YOURMT3_KEY` | `L48` | `None` |

#### Classes & Complete Data Contracts

##### `RawMT3Note(FrozenCamelModel)` (`L51`)

| Field | Type | Default |
|---|---|---|
| `gmProgram` | `int` | `-` |
| `isDrum` | `bool` | `-` |
| `midiPitch` | `int` | `-` |
| `onsetSec` | `float` | `-` |
| `offsetSec` | `float` | `-` |
| `velocity` | `int` | `-` |
| `channelId` | `int` | `-1` |
| `tokenLogProb` | `float \| None` | `None` |
| `confidence` | `float \| None` | `None` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `getCachedYourmt3Key` | **public** | `L63` | `1` | `() -> tuple[str, str, str] \| None` | Return active immutable `(ckpt_sha256, adapter_sha256, device)` cache key, or None if cold. |
| `ensureYourmt3Checkpoint` | **public** | `L68` | `5` | `(ckptPath) -> Path` | Ensure the pretrained YourMT3+ MoE checkpoint exists locally (downloads once if missing). |
| `_loadYourmt3Model` | internal | `L85` | `3` | `(device, ckptPath, adapterPath) -> Any` | Load and cache in-repo YourMT3+ MoE keyed by immutable `(ckpt_sha256, adapter_sha256, device)`. |
| `_prepareYourmt3AudioAndRms` | internal | `L105` | `7` | `(audio, sampleRate) -> tuple[np.ndarray, np.ndarray, float]` | Resample mono audio to 16 kHz for YourMT3+ while keeping 44.1 kHz RMS dB for velocity calibration. |
| `_calibratedVelocityFromRms` | internal | `L128` | `1` | `(t0, t1, rmsDb, refPeakDb, sampleRate) -> int` | - |
| `transcribeOrchestraRawYourmt3` | **public** | `L135` | `8` | `(audio, sampleRate, minDurationSec, device, ckptPath, preset, stateTensor, useFsm, soloOverl...` | Transcribe multi-instrument audio using Gate 0-B `b80_ps2` YourMT3+ MoE (`35`-trained `MT3_FULL_PLUS` direct decode, `512**-0.5` logit sc... |
| `transcribeOrchestraNeural` | **public** | `L193` | `3` | `(audio, structure, preset, sampleRate, device, ckptPath, stateTensor, useFsm) -> CandidateNo...` | WP-N4 Multi-Instrument Orchestral Neural AMT Frontend (`b80_ps2` + `MT3_FULL_PLUS` direct decode + `512**-0.5` logit scale + Token Gramma... |

### `engine/spectral/NeuralOrchestraRouting.py`

> Family/tessitura preset routing for YourMT3+ notes (fixes B3 Piano routing & B15 range/dynamic/duration).

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_TESSITURA_CENTERS` | `L15` | `{'contrabass': 37.0, 'cello': 49.0, 'viola': 60.0, 'violin': 74.0, 'tuba': 38.0, 'trombone': 50.0, 'horn': 60.0, 'trumpet': 71.0, 'bassoon': 46.0, 'clarinet': 62.0, 'oboe': 69.0, 'flute': 79.0, 'timpani': 47.0}` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `confidenceFromLogProb` | **public** | `L32` | `2` | `(tokenLogProb) -> float` | Convert calibrated onset `tokenLogProb` (`512**-0.5` scaled) to bounded `[0.05, 0.999]` confidence. |
| `_gmFixedFamily` | internal | `L40` | `5` | `(gmProg) -> str \| None` | - |
| `_gmLoudClimaxFamily` | internal | `L52` | `13` | `(gmProg, midiPitch, velocity, hasPercussion) -> str \| None` | - |
| `_gmToTargetFamily` | internal | `L67` | `6` | `(gmProg, midiPitch, velocity, hasPiano, hasPercussion, pianoFamily) -> str` | Map YourMT3+ `MT3_FULL_PLUS` / GM program (0..127) cleanly onto SaveMyMusic orchestral families. |
| `_ifPlayable` | internal | `L92` | `3` | `(specById, instId, pitch) -> InstrumentSpec \| None` | - |
| `_specialGmChoice` | internal | `L99` | `13` | `(rn, quietSection, specById, gmExactMap) -> InstrumentSpec \| None` | Special orchestral realism rules strictly respecting playable `[midiMin, midiMax]` bounds. |
| `_registerStratifiedChoice` | internal | `L125` | `7` | `(p, specsLowToHigh, usedPitchInst) -> InstrumentSpec \| None` | Register-stratified assignment within playable `[midiMin, midiMax]` bounds ONLY. |
| `_assignFamilyClusterToSpecs` | internal | `L149` | `8` | `(cluster, familySpecs, gmExactMap, quietSection) -> list[tuple['RawMT3Note', InstrumentSpec]]` | Assign simultaneous notes onto playable `InstrumentSpec`s without octave-folding or pitch duplication. |
| `_findPlayableFamily` | internal | `L174` | `7` | `(fam, pitch, byFamily, fallbackFam) -> str \| None` | - |
| `_bucketNotesByFamily` | internal | `L189` | `8` | `(rawNotes, preset, byFamily) -> dict[str, list['RawMT3Note']]` | - |
| `_clusterSimultaneousOnsets` | internal | `L217` | `3` | `(fNotes) -> list[list['RawMT3Note']]` | Cluster simultaneous onsets within 40 ms (anchored to the first onset of each cluster). |
| `_resolveRawConfidence` | internal | `L234` | `3` | `(rn) -> float` | - |
| `_routeFamilyNotes` | internal | `L242` | `4` | `(fNotes, fSpecs, gmExactMap) -> list[NoteEvent]` | - |
| `_pruneMicroBleed` | internal | `L270` | `9` | `(routed, preset) -> list[NoteEvent]` | Drop isolated stray <=2-note brass/percussion micro-bleed on pieces > 30s. |
| `_dedupeOverlappingNotes` | internal | `L292` | `9` | `(routed) -> list[NoteEvent]` | Deduplicate identical `(instrumentId, midiPitch)` within 40 ms while syncing `rawDurationSec` (B15). |
| `mapYourmt3ToOrchestraPreset` | **public** | `L323` | `5` | `(rawNotes, preset) -> list[NoteEvent]` | Route raw multi-track YourMT3+ notes into `preset` instruments with: |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [21. Piano Hand Splitter (Viterbi DP)](21-Piano-Hand-Splitter-Viterbi-DP.md) | Next: [23. MIDI Seed Fusion](23-MIDI-Seed-Fusion.md)
