# 22. Neural Orchestra (YourMT3+ MoE) & Preset Routing

> Multi-instrument Mixture-of-Experts neural transcription (`NeuralOrchestra.py`) and strict GM-to-preset family/twin disambiguation (`NeuralOrchestraRouting.py`).

## Pretrained YourMT3+ Mixture-of-Experts Integration

For large multi-family ensembles (`full_orchestra`, `chamber_strings`), `engine/spectral/NeuralOrchestra.py` wraps **YourMT3+ MoE** (`b80_ps2`: `96,434,090` params — `20.63M` encoder, `25.84M` decoder, `18.87M` MoE experts, locked by Gate 0-B `S03`):

1. **Lazy Checkpoint Provisioning & Immutable Cache (`NeuralOrchestra.py`)**: Keys `_CACHED_YOURMT3` strictly by `(ckpt_sha256, adapter_sha256, device)` and delegates direct `MT3_FULL_PLUS` decoding to `YourMT3CacheBridge.transcribeYourmt3WithCache` (`512**-0.5` calibrated logits + per-`(b, c)` Token Grammar FSM + `50%` solo stride + MoE routing entropy).
2. **Preset-Constrained Family & Twin Routing (`NeuralOrchestraRouting.py`)**: Maps decoded `RawMT3Note` GM programs onto active preset instruments (`_gmToTargetFamily`, `_selectTwinSpec`, `_assignFamilyClusterToSpecs`) with strict `B3` piano-concerto keyboard routing, `B15` zero octave-folding out-of-range drop, and calibrated `confidenceFromLogProb`.

## Mathematical Formulations & Mixture-of-Experts Multi-Instrument Decoding

`NeuralOrchestra.py` and `NeuralOrchestraRouting.py` wrap **YourMT3+ (`YPTF.MoE+Multi`, `b80_ps2`: `96,434,090` params — `20.63M` encoder, `25.84M` decoder, `18.87M` MoE experts)** to decode multi-track MIDI tokens `z_t = (time_t, program_t, pitch_t, vel_t)` mapped onto the active `InstrumentationPreset` via **family-affinity & twin-instrument disambiguation** `Pi_P`:

$$
\hat{i}(z_t) = \arg\min_{i \in P} \Big\{ d_{\text{GM}}\big(\text{prog}(z_t),\, \text{prog}(i)\big) + \lambda_{\text{range}} \cdot \text{outOfRange}\big(p_t, [p_{\min}^{(i)}, p_{\max}^{(i)}]\big) \Big\}
$$

- **Gate 0-B Locked Checkpoint (`S03`/`S05`) & Immutable Cache (`_CACHED_YOURMT3_KEY`)**: Objective `PolarEvaluator` A/B (`ZERO pc_cosine`, native `264`-bin `HotSpectralDB`) locked **`b80_ps2`** (`epoch = 284`, `step = 320,000`) over `b36_nops` (`ms4_bach_prelude`: `mirOnF1 0.9458 vs 0.9319`, `ms4_bach_sarabande`: `dtw88F1 0.7206 vs 0.6992`, live Bach Sarabande: `dtw88F1 0.3964 vs 0.3654`, Kodály Scordatura: `dtw88F1 0.7601 vs 0.7264`, `+5.6..+20 pp` cleaner `GM 42` Cello identity). `_loadYourmt3Model` keys its single-slot cache by `(ckpt_sha256, adapter_sha256, device)`.
- **S05 (`WP-N4`) Direct `MT3_FULL_PLUS` (`R2`) & Routing Fixes (`NeuralOrchestraRouting.py`, `B3`, `B15`)**:
  - **R2 Direct Decode**: `YourMT3CacheBridge.transcribeYourmt3WithCache` runs `35`-trained `MT3_FULL_PLUS` canonical GM programs with calibrated `512**-0.5` logits, per-`(b, c)` Token Grammar FSM, `fp16` `enc_raw` cache, `50%` solo stride, and temporal MoE entropy `H[B, 110]`.
  - **B3 & B15**: When `hasPiano = True`, `GM 0..7` routes strictly to `"keyboard"`; out-of-preset pitches drop cleanly (`0` octave-folded ghosts); calibrated `exp(tokenLogProb)` replaces static `0.88` confidence; `rawDurationSec` stays synced in `_dedupeOverlappingNotes`.
- **O3A Real `PHENICX-Anechoic` Stereo ILD Gate (`G-O3.3` = `FAIL -> CUT`)**: Across `N = 7,309` real orchestral notes, `80 ms` attack-frame ILD yielded `+0.0053 < +0.02` (`mozart -0.0177`, mirrored `-0.0094`). Stereo ILD is permanently cut (`keepStereo = False`).

## Graphify Tree Observability

- **Architectural Layer**: **Layer 2: Spectral & Neural**
- **Owned Tree Nodes**: `2` module(s) (`NeuralOrchestra.py, NeuralOrchestraRouting.py`)
- **Graphify Community Membership**: `Community 1`, `Community 9`, `Community 13`, `Community 209`
- **Live AST Footprint**: `38` Graphify symbol nodes, `349` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (4)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_spectral_NeuralOrchestra_py["NeuralOrchestra.py"]
    OW_engine_spectral_NeuralOrchestraRouting_py["NeuralOrchestraRouting.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (29)"]
    DN_engine_coupled_YourMT3CacheBridge_py["YourMT3CacheBridge.py (5)"]
    DN_engine_ingress_FFmpegLoader_py["FFmpegLoader.py (3)"]
    DN_engine_coupled_StateTensor_py["StateTensor.py (2)"]
    DN_engine_neural_yourmt3_YourMT3Runner_py["YourMT3Runner.py (2)"]
    DN_engine_Config_py["Config.py (1)"]
  end
  UP_engine_PipelineFrontend_py --> OW_engine_spectral_NeuralOrchestra_py
  OW_engine_spectral_NeuralOrchestraRouting_py --> OW_engine_spectral_NeuralOrchestra_py
  OW_engine_spectral_NeuralOrchestra_py --> DN_engine_Schema_py
  OW_engine_spectral_NeuralOrchestra_py --> DN_engine_coupled_YourMT3CacheBridge_py
  OW_engine_spectral_NeuralOrchestra_py --> DN_engine_ingress_FFmpegLoader_py
  OW_engine_spectral_NeuralOrchestra_py --> DN_engine_neural_yourmt3_YourMT3Runner_py
  OW_engine_spectral_NeuralOrchestra_py --> DN_engine_coupled_StateTensor_py
  OW_engine_spectral_NeuralOrchestra_py --> DN_engine_Config_py
  OW_engine_spectral_NeuralOrchestra_py --> OW_engine_spectral_NeuralOrchestraRouting_py
  OW_engine_spectral_NeuralOrchestraRouting_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/PipelineFrontend.py` | `4` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `29` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/coupled/YourMT3CacheBridge.py` | `5` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/ingress/FFmpegLoader.py` | `3` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/coupled/StateTensor.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/neural/yourmt3/YourMT3Runner.py` | `2` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/Config.py` | `1` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |
| `engine/SchemaBase.py` | `1` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/spectral/PianoHandSplitter.py` | `1` | [21-Piano-Hand-Splitter-Viterbi-DP](21-Piano-Hand-Splitter-Viterbi-DP.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_orchestra_routing_unit.py` | `33` |
| `tests/test_neural_orchestra_unit.py` | `10` |
| `tests/test_s05_yourmt3_wpn4.py` | `6` |
| `tests/test_yourmt3_loader_and_cache.py` | `3` |
| `tests/test_cli_contracts.py` | `2` |
| `tests/test_yourmt3_runner_unit.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/spectral/NeuralOrchestra.py` | `engine.spectral.NeuralOrchestra` | `320` | `15` | `C9` | `170` | `6` | `1` | `4` / `8` |
| `engine/spectral/NeuralOrchestraRouting.py` | `engine.spectral.NeuralOrchestraRouting` | `449` | `14` | `C1` | `179` | `2` | `0` | `2` / `19` |

### `engine/spectral/NeuralOrchestra.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_B80_PS2_REL` | `L41` | `Path('mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b80_ps2') / 'model.ckpt'` |
| `_YOURMT3_HF_URL` | `L42` | `'https://huggingface.co/spaces/mimbres/YourMT3/resolve/main/amt/logs/2024/mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b80_ps2/checkpoints/model.ckpt'` |
| `DEFAULT_YOURMT3_CKPT` | `L56` | `_resolveDefaultYourmt3Ckpt()` |
| `_YOURMT3_CACHE_LOCK` | `L58` | `threading.Lock()` |
| `_CACHED_YOURMT3` | `L59` | `None` |
| `_CACHED_YOURMT3_KEY` | `L60` | `None` |

#### Classes & Complete Data Contracts

##### `RawMT3Note(FrozenCamelModel)` (`L63`)

| Field | Type | Default |
|---|---|---|
| `gmProgram` | `int` | `Field(ge=0, le=127)` |
| `isDrum` | `bool` | `-` |
| `midiPitch` | `int` | `Field(ge=0, le=127)` |
| `onsetSec` | `float` | `Field(ge=0.0)` |
| `offsetSec` | `float` | `Field(gt=0.0)` |
| `velocity` | `int` | `Field(ge=1, le=127)` |
| `channelId` | `int` | `-1` |
| `tokenLogProb` | `float \| None` | `None` |
| `confidence` | `float \| None` | `Field(default=None, ge=0.0, le=1.0)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateSpan` | internal | `L75` | `2` | `() -> RawMT3Note` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_resolveDefaultYourmt3Ckpt` | internal | `L48` | `2` | `() -> Path` | Resolve portable default YourMT3+ checkpoint via `SMM_YOURMT3_CKPT` or `DATA_DIR/models/yourmt3`. |
| `getCachedYourmt3Key` | **public** | `L81` | `1` | `() -> tuple[str, str, str] \| None` | Return active immutable `(ckptSha256, adapterSha256, device)` cache key, or None if cold. |
| `_fileSha256` | internal | `L87` | `2` | `(path) -> str` | - |
| `_downloadCheckpointAtomic` | internal | `L95` | `6` | `(ckptPath, expectedSha256) -> Path` | Download default YourMT3+ checkpoint via unique `.part` temp file with streaming SHA-256 verification. |
| `ensureYourmt3Checkpoint` | **public** | `L118` | `8` | `(ckptPath, expectedSha256) -> Path` | Ensure YourMT3+ checkpoint exists locally without overwriting custom checkpoints, with atomic temp & SHA-256. |
| `_requireAdapterFile` | internal | `L137` | `3` | `(adapterPath) -> None` | - |
| `_loadYourmt3Model` | internal | `L142` | `6` | `(device, ckptPath, adapterPath) -> Any` | Thread-safe load & cache of YourMT3+ MoE keyed by immutable `(ckptSha256, adapterSha256, device)`. |
| `_toMonoFiniteFloat32` | internal | `L171` | `6` | `(audio) -> np.ndarray` | Convert 1D or 2D (`(N, C)` or `(C, N)`) audio safely to finite mono `float32`. |
| `_prepareYourmt3AudioAndRms` | internal | `L184` | `4` | `(audio, sampleRate) -> tuple[np.ndarray, np.ndarray, float]` | Resample mono audio to 16 kHz for YourMT3+ via shared `prepareAudio16kForYourmt3` parity helper. |
| `_calibratedVelocityFromRms` | internal | `L201` | `7` | `(t0, t1, rmsDb, refPeakDb, sampleRate) -> int` | - |
| `transcribeOrchestraRawYourmt3` | **public** | `L214` | `15` | `(audio, sampleRate, minDurationSec, device, ckptPath, preset, stateTensor, useFsm, soloOverl...` | Transcribe multi-instrument audio using Gate 0-B `b80_ps2` YourMT3+ MoE with NaN & EOF guards. |
| `transcribeOrchestraNeural` | **public** | `L281` | `3` | `(audio, structure, preset, sampleRate, device, ckptPath, stateTensor, useFsm, adapterPath) -...` | WP-N4 Multi-Instrument Orchestral Neural AMT Frontend (`b80_ps2` + Token Grammar FSM + cache). |

### `engine/spectral/NeuralOrchestraRouting.py`

> Family/tessitura preset routing for YourMT3+ notes (fixes B3 Piano routing & B15 range/dynamic/duration).

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_TESSITURA_CENTERS` | `L15` | `{'contrabass': 37.0, 'cello': 49.0, 'viola': 60.0, 'violin': 74.0, 'tuba': 38.0, 'trombone': 50.0, 'horn': 60.0, 'trumpet': 71.0, 'bassoon': 46.0, 'clarinet': 62.0, 'oboe': 69.0, 'flute': 79.0, 'timpani': 47.0}` |
| `_FAMILY_FALLBACK_ORDER` | `L32` | `{'strings': 0, 'woodwinds': 1, 'brass': 2, 'keyboard': 3, 'percussion': 4}` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `confidenceFromLogProb` | **public** | `L41` | `3` | `(tokenLogProb) -> float` | Convert calibrated onset `tokenLogProb` (`512**-0.5` scaled) to bounded `[0.05, 0.999]` confidence. |
| `_gmFixedFamily` | internal | `L52` | `9` | `(gmProg) -> str \| None` | - |
| `_gmLoudClimaxFamily` | internal | `L68` | `12` | `(gmProg, midiPitch, velocity, hasPercussion) -> str \| None` | - |
| `_gmToTargetFamily` | internal | `L80` | `7` | `(gmProg, midiPitch, velocity, hasPiano, hasPercussion, pianoFamily) -> str` | Map YourMT3+ / GM program (0..127) cleanly onto SaveMyMusic orchestral families. |
| `_ifPlayable` | internal | `L101` | `3` | `(specById, instId, pitch) -> InstrumentSpec \| None` | - |
| `_hasIntervalOverlap` | internal | `L108` | `3` | `(spans, onsetSec, offsetSec) -> bool` | - |
| `_selectTwinSpec` | internal | `L112` | `14` | `(playable, pitch, usedPitchInst, onsetSec, offsetSec) -> InstrumentSpec` | Distribute twin-GM specs (piano_rh/piano_lh split or divisi/unison twin instruments). |
| `_matchExactGmSpecs` | internal | `L135` | `8` | `(gmProgram, pitch, specById, gmExactMap, usedPitchInst, onsetSec, offsetSec) -> InstrumentSp...` | Resolve exact GM match across single or twin instruments. |
| `_specialGmChoice` | internal | `L157` | `12` | `(rn, quietSection, specById, gmExactMap, usedPitchInst) -> InstrumentSpec \| None` | Orchestral GM routing respecting exact playable matches (no Clarinet/Trumpet/Piccolo register theft). |
| `_extractOccupiedInstIds` | internal | `L184` | `10` | `(usedPitchInst, p, onsetSec, offsetSec) -> tuple[set[str], set[str]]` | - |
| `_registerStratifiedChoice` | internal | `L197` | `9` | `(p, specsLowToHigh, usedPitchInst, onsetSec, offsetSec) -> InstrumentSpec \| None` | Register-stratified assignment within playable bounds filtering occupied `(instId, pitch)` slots. |
| `_rankNoteConfidence` | internal | `L221` | `5` | `(rn) -> float` | - |
| `_assignFamilyClusterToSpecs` | internal | `L229` | `8` | `(cluster, familySpecs, gmExactMap, quietSection) -> list[tuple['RawMT3Note', InstrumentSpec]]` | Assign simultaneous notes top-down (no voice-crossing), tie-broken by `(-conf, -dur)`, keeping <=40ms tremolo. |
| `_findPlayableFamily` | internal | `L261` | `10` | `(fam, pitch, byFamily, fallbackFam) -> str \| None` | Deterministic family selection independent of JSON dict insertion order. |
| `_bucketNotesByFamily` | internal | `L277` | `8` | `(rawNotes, preset, byFamily) -> dict[str, list['RawMT3Note']]` | - |
| `_clusterSimultaneousOnsets` | internal | `L305` | `4` | `(fNotes) -> list[list['RawMT3Note']]` | Cluster simultaneous onsets within 40 ms without mutating caller input (safe on empty list). |
| `_resolveRawConfidence` | internal | `L324` | `4` | `(rn) -> float` | - |
| `_routeFamilyNotes` | internal | `L333` | `4` | `(fNotes, fSpecs, gmExactMap) -> list[NoteEvent]` | - |
| `_pruneMicroBleed` | internal | `L361` | `14` | `(routed, preset) -> list[NoteEvent]` | Drop isolated stray <=2-note brass/percussion micro-bleed on >30s pieces while protecting ff climaxes. |
| `_dedupeOverlappingNotes` | internal | `L392` | `11` | `(routed) -> list[NoteEvent]` | Deduplicate identical `(instrumentId, midiPitch)` within 40 ms without mutating caller input (B15). |
| `mapYourmt3ToOrchestraPreset` | **public** | `L425` | `5` | `(rawNotes, preset) -> list[NoteEvent]` | Route raw multi-track YourMT3+ notes into `preset` instruments with: |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [21. Piano Hand Splitter (Viterbi DP)](21-Piano-Hand-Splitter-Viterbi-DP.md) | Next: [23. MIDI Seed Fusion](23-MIDI-Seed-Fusion.md)
