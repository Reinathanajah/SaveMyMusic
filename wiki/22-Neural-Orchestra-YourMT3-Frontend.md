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
- **Gate 0-B Locked Checkpoint (`S03`) & Keyed Cache (`_CACHED_YOURMT3_KEY`)**: Objective `PolarEvaluator` A/B (`ZERO pc_cosine`, native `264`-bin `HotSpectralDB`) locked **`b80_ps2`** (`epoch = 284`, `step = 320,000`) over `b36_nops` (`ms4_bach_prelude`: `mirOnF1 0.9458 vs 0.9319`, `ms4_bach_sarabande`: `dtw88F1 0.7206 vs 0.6992`, live Bach Sarabande: `dtw88F1 0.3964 vs 0.3654`, Kodály Scordatura: `dtw88F1 0.7601 vs 0.7264`, Kodály Ext. Tech: `mirOnF1 0.6316 vs 0.6176`, `+5.6..+20 pp` cleaner `GM 42` Cello identity). `_loadYourmt3Model` keys its single-slot cache by `(resolvedPath, device)` so switching checkpoints never collides or doubles RAM. Under extreme synthetic `±45c @ 6Hz` vibrato, `b80_ps2` routes `37.5%` of notes to `ch 11` (`Singing Voice`), making the `{5, 4, 11, 7, 8, 0} + ch 12` harvest mask mandatory in `WP-N4`/`WP-C1`.
- **O3A Real `PHENICX-Anechoic` Stereo ILD Gate (`G-O3.3` = `FAIL -> CUT`)**: Across all 4 real PHENICX pieces (`N = 7,309` multi-section notes, official `Roomsim` stereo IRs), unsupervised `80 ms` attack-frame ILD yielded only `+0.0053` (`< +0.02` threshold, `mozart -0.0177`, mirrored seating `-0.0094`, `mono = 0.0000`). Stereo ILD is cut from `WP-O3` (`keepStereo = False` stays canonical).

## Graphify Tree Observability

- **Architectural Layer**: **Layer 2: Spectral & Neural**
- **Owned Tree Nodes**: `1` module(s) (`NeuralOrchestra.py`)
- **Graphify Community Membership**: `Community 11`, `Community 69`, `Community 124`
- **Live AST Footprint**: `21` Graphify symbol nodes, `155` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (3)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_spectral_NeuralOrchestra_py["NeuralOrchestra.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (25)"]
    DN_engine_neural_yourmt3_YourMT3Runner_py["YourMT3Runner.py (2)"]
    DN_engine_Config_py["Config.py (1)"]
  end
  UP_engine_PipelineFrontend_py --> OW_engine_spectral_NeuralOrchestra_py
  OW_engine_spectral_NeuralOrchestra_py --> DN_engine_Schema_py
  OW_engine_spectral_NeuralOrchestra_py --> DN_engine_neural_yourmt3_YourMT3Runner_py
  OW_engine_spectral_NeuralOrchestra_py --> DN_engine_Config_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/PipelineFrontend.py` | `3` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `25` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/neural/yourmt3/YourMT3Runner.py` | `2` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/Config.py` | `1` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_gate5_neural_orchestra.py` | `7` |
| `tests/test_yourmt3_loader_and_cache.py` | `2` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/spectral/NeuralOrchestra.py` | `engine.spectral.NeuralOrchestra` | `493` | `14` | `C11` | `155` | `5` | `1` | `4` / `13` |

### `engine/spectral/NeuralOrchestra.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `DEFAULT_YOURMT3_CKPT` | `L15` | `DATA_DIR / 'models' / 'yourmt3' / 'mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops' / 'last.ckpt'` |
| `_YOURMT3_HF_URL` | `L22` | `'https://huggingface.co/spaces/mimbres/YourMT3/resolve/main/amt/logs/2024/mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops/checkpoints/last.ckpt'` |
| `_CACHED_YOURMT3` | `L27` | `None` |
| `_CACHED_YOURMT3_KEY` | `L28` | `None` |
| `_TESSITURA_CENTERS` | `L207` | `{'contrabass': 37.0, 'cello': 49.0, 'viola': 60.0, 'violin': 74.0, 'tuba': 38.0, 'trombone': 50.0, 'horn': 60.0, 'trumpet': 71.0, 'bassoon': 46.0, 'clarinet': 62.0, 'oboe': 69.0, 'flute': 79.0, 'timpani': 47.0}` |

#### Classes & Complete Data Contracts

##### `RawMT3Note(FrozenCamelModel)` (`L31`)

| Field | Type | Default |
|---|---|---|
| `gmProgram` | `int` | `-` |
| `isDrum` | `bool` | `-` |
| `midiPitch` | `int` | `-` |
| `onsetSec` | `float` | `-` |
| `offsetSec` | `float` | `-` |
| `velocity` | `int` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `ensureYourmt3Checkpoint` | **public** | `L40` | `5` | `(ckptPath) -> Path` | Ensure the pretrained YourMT3+ MoE checkpoint exists locally (downloads once if missing). |
| `_loadYourmt3Model` | internal | `L57` | `3` | `(device, ckptPath) -> Any` | Load and cache in-repo YourMT3+ MoE (`engine.neural.yourmt3`) from local `.ckpt`. |
| `transcribeOrchestraRawYourmt3` | **public** | `L73` | `14` | `(audio, sampleRate, minDurationSec, device, ckptPath) -> list[RawMT3Note]` | Transcribe multi-instrument orchestral audio using pretrained YourMT3+ MoE (YPTF.MoE+Multi). |
| `_gmFixedFamily` | internal | `L152` | `5` | `(gmProg) -> str \| None` | - |
| `_gmLoudClimaxFamily` | internal | `L164` | `13` | `(gmProg, midiPitch, velocity, hasPercussion) -> str \| None` | - |
| `_gmToTargetFamily` | internal | `L183` | `4` | `(gmProg, midiPitch, velocity, hasPiano, hasPercussion) -> str` | Map YourMT3+ `mc13` / General MIDI program (0..127) cleanly onto SaveMyMusic orchestral families. |
| `_fitPitchToSpec` | internal | `L224` | `3` | `(p, spec) -> int` | Clamp gently into the instrument's physical playable bounds by octave if needed. |
| `_specialGmChoice` | internal | `L234` | `13` | `(rn, quietSection, specById, gmExactMap) -> InstrumentSpec \| None` | Special orchestral realism rules for YourMT3+ GM classes: |
| `_registerStratifiedChoice` | internal | `L258` | `7` | `(p, specsLowToHigh, usedPitchInst) -> InstrumentSpec` | Register-stratified assignment within family (handles String Ensemble GM 48/49, Brass Section GM 61, etc.). |
| `_assignFamilyClusterToSpecs` | internal | `L286` | `6` | `(cluster, familySpecs, gmExactMap, quietSection) -> list[tuple[RawMT3Note, InstrumentSpec]]` | Assign a simultaneous cluster of notes belonging to one orchestral family onto playable preset `InstrumentSpec`s with zero pitch duplicat... |
| `_bucketNotesByFamily` | internal | `L318` | `6` | `(rawNotes, preset, byFamily) -> dict[str, list[RawMT3Note]]` | - |
| `_clusterSimultaneousOnsets` | internal | `L340` | `3` | `(fNotes) -> list[list[RawMT3Note]]` | Cluster simultaneous onsets within 40 ms (anchored to the first onset of each cluster). |
| `_routeFamilyNotes` | internal | `L357` | `4` | `(fNotes, fSpecs, gmExactMap) -> list[NoteEvent]` | - |
| `_pruneMicroBleed` | internal | `L383` | `9` | `(routed, preset) -> list[NoteEvent]` | Prune isolated micro-bleed tracks: if a heavy brass/timpani instrument has < 3 notes total across an entire > 30s piece (and is NOT an op... |
| `_dedupeOverlappingNotes` | internal | `L408` | `8` | `(routed) -> list[NoteEvent]` | Deduplicate overlapping identical (instrumentId, midiPitch) notes within 40 ms. |
| `mapYourmt3ToOrchestraPreset` | **public** | `L428` | `5` | `(rawNotes, preset) -> list[NoteEvent]` | Route raw multi-track YourMT3+ notes into `preset` instruments with: |
| `transcribeOrchestraNeural` | **public** | `L457` | `3` | `(audio, structure, preset, sampleRate, device, ckptPath) -> CandidateNoteGraph` | Gate 5 Multi-Instrument Orchestral Neural AMT Frontend: |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [21. Piano Hand Splitter (Viterbi DP)](21-Piano-Hand-Splitter-Viterbi-DP.md) | Next: [23. MIDI Seed Fusion](23-MIDI-Seed-Fusion.md)
