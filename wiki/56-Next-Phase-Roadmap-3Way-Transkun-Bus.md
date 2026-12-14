# 56. Next-Phase Roadmap: 3-Way Fused Transkun Neural Bus

> Architectural lessons from purged post-hoc components and the next-phase 3-way fused SaveMyMusic <-> Transkun Semi-CRF feedback bus.

## Why Post-Hoc Wrappers Were Purged

Before entering the next development phase, empirical evaluation across blind virtuoso benchmarks (Chopin *Winter Wind* by Kissin, Volodos *Turkish March*, Yuja Wang *Flight of the Bumblebee*) exposed two dead-end patterns that have now been **cleanly purged from the repository**:

1. **Removed: Standalone Post-Hoc `MusicAIAdapter` (`engine/ml/`, `engine/training/`)**: Training an isolated 56-shard classifier after transcription suffered majority-class collapse (`0.7358` static accuracy), remained blind to audio spectra and Transkun's internal logits, and yielded `0%` improvement on real concert recordings.
2. **Removed: Post-Transkun `catch_and_grab.py` / `hybrid_merger.py`**: Crudely pasting NMF-detected peaks onto Transkun's finished output lacked neural onset/offset/velocity calibration and introduced persistent ghost notes (such as doubled right-hand notes on Bar 5 of *Winter Wind*).

## Next-Phase Architecture: 3-Way Fused Von Neumann Bus

Instead of a one-way `Transkun -> SaveMyMusic` waterfall, the next development phase fuses SaveMyMusic's physical, structural, and musical-DNA signals **directly back into Transkun's internal Semi-CRF scoring and decoding path** (excluding BYOK, which retains its independent symbolic musicologist role):

```mermaid
flowchart TB
  Audio["Audio PCM + Hall RT60 + Unwrapped Tuning"] --> TK["Transkun V2 Feature Extractor & Transformer Context"]
  TK --> CRF["Neural Semi-CRF Interval Scorer & Viterbi Decoder"]
  CRF --> SMM["SaveMyMusic Physical & Structural Bus"]
  SMM --> B1["Branch 1: HotSpectralDB + MultiDynamicBasis Hall Residual & Phase Coherence"]
  SMM --> B2["Branch 2: Beat/Meter Phase, Hand Ergonomics & Populis Anchor Priors"]
  SMM --> B3["Branch 3: Stage 3++ vEB Song DNA Harmonic/Chromatic Manifold"]
  B1 -- "Score bias delta_S(pitch, t0, t1)" --> CRF
  B2 -- "Transition & onset-phase bias" --> CRF
  B3 -- "Harmonic plausibility prior" --> CRF
  CRF --> Out["Fused Note & Pedal Posterior -> Engraving & Optional BYOK"]
```

### Key Research & Engineering Milestones

1. **Direct Semi-CRF Logit Injection (`ModelTransformer` / `NeuralSemiCRFInterval`)**: Map SaveMyMusic's physical residual surplus/deficit (`HotSpectralDB`), carry-in reverb suppression (`BusPhysics`), and Populis motif corroboration directly onto Transkun's internal interval score matrix **prior** to Viterbi decoding — eliminating ghost-note doubling at the source rather than patching notes afterwards.
2. **Head-to-Head Subsystem Mapping**: Pair individual SaveMyMusic features with their corresponding neural internal layers (e.g., `HallReverb` & tuning alignment before framewise Mel/CQT extraction; `DualClockBus` residual gradients guiding Semi-CRF span pruning; `PianoHandSplitter` & `VoiceAllocator` coupling with interval offsets).
3. **Orchestral Generalization**: Apply the exact same bidirectional bus coupling pattern to multi-instrument `YourMT3+` MoE decoding for full-orchestra concert recordings.

## Mathematical Formulations & Gate-0 Empirical Truth Audit (`WP-N1b / S02`: Pass-2 Linear $\Delta S$ = `NO-GO`)

Before building production Pass-2 Semi-CRF logit-injection loops, **Gate 0 (`S02`)** tested bounded length-invariant nat-scale LLR injection directly on `NeuralSemiCRFInterval.score` (zero weight edits to `2.0.pt`, **bit-exact parity** `maxDiff = 0.00e+00` vs `TransKun.transcribe()` at $\Delta S = 0$, with `backbone.useGradientCheckpoint = False` and `HotSpectralDB` `hop=256` features) across **4 real piano benchmarks** (`30s` Kissin *Winter Wind* Bar 5, `30s` Yuja Wang *Bumblebee*, `ASAP` Chopin Op. 10 No. 1, `ASAP` Bach BWV 866) and **12 configurations** ($\Psi_{A3}, \Psi_{\text{ovt}}, \Psi_{\text{tail}} \in [-4.0, +3.0]$ nats strictly on $e \ge b + 1$):

| Benchmark Clip | Baseline `mirOnF1` | Baseline `mirOffF1` | Baseline `dtw88KeyF1` | Best $\Delta S$ `dOnF1` | Best $\Delta S$ `dDtw88` | Combined `C8/C9` `dOnF1` | Gate-0 Outcome (`>+0.01`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Kissin 30s** (*Bar 5 `D7`*) | `0.8399` | `0.6042` | `0.7635` | `+0.0077` *(`-0.0093` bag88)* | `+0.0032` | `-0.0010` / `+0.0041` | **FAIL** (`0/9` `D7` suppressed) |
| **Yuja Wang 30s** (*24.3 nps*) | `0.6004` | `0.5303` | `0.5214` | `+0.0010` *(`F2`: `-0.0022`)* | `+0.0052` | `-0.0078` / `-0.0080` | **FAIL** (`90%` $S_0 \le -6.97$) |
| **ASAP Chopin Op. 10 No. 1** | `0.9870` | `0.9125` | `0.7510` | `+0.0018` *(`+1` TP, `0` FP)* | `+0.0022` | `-0.0096` / `-0.0151` | **FAIL** (`0` FP base, `7` FN) |
| **ASAP Bach Fugue BWV 866** | `0.9927` | `0.6960` | `0.8268` | `0.0000` | `0.0000` | `0.0000` / `-0.0019` | **FAIL** (`0` FP base, `4` FN) |

- **Physical & Architectural Proofs Locked by Gate 0**:
  - **Kissin Bar 5 `D7(98)` is Physically Struck**: Measured `S_0_max = +4.798 nats`, `SNR_local = +17.88 dB`, `atkJumpDb = +25.98 dB`. Track A (`KissinRecovered.mscz`) MUST keep it; Track B (`KissinUrtext.mscz`, 6-Gate Arbitrator in `WP-U1`) removes verified lockstep split-key slips.
  - **Yuja `>22 nps` Bottleneck is Upstream `Backbone.downConv` (`8x` Stride = `185.76 ms`/token)**: `90%` of high-flux short intervals ($L \in \{1, 2, 3\}$) sit at $S_0 \le -6.97$ nats (median `-19.7`); aggressive positive boosts drop `mirEvalOnsetF1` by `-0.0022..-0.0107`. Only `Gate P-ESC -> WP-FT-A1` (`PixelUnshuffle` skip + LoRA) can fix `8x` compression if later needed.
  - **Frozen-Nuisance `r_CQT_frozen` ROB Validated**: `BusPhysics` frozen-nuisance residual strongly tracks transcription quality:

$$
\rho_{\text{Spearman}}(\Delta r_{\text{CQT}}^{\text{frozen}},\; \Delta \text{dtw88KeyF1}) = -0.8167 \;\; (p < 10^{-6},\; n = 36), \qquad \rho_{\text{Spearman}}(\Delta r_{\text{CQT}}^{\text{frozen}},\; \Delta \text{mirOnF1}) = -0.5859 \;\; (p = 0.0106,\; n = 18)
$$

- **Locked Architectural Pivot (`Gate 0 = NO-GO`)**: Cancel Pass-2 `TranskunSemiCRFController` $\Delta S$ loops in `WP-N2`; **merge `WP-N3` into `WP-N2` (`First End Read`)** focusing on calibrated `P_onset(±1)` (`forward_backwardOld`), `T5` posterior fusion (`pVelocity` `"mse"`, `ofValue` + `5.8ms` onset, dual `acousticOffsetSec`/`notatedOffsetSec` targeting the `mirOffF1` gap), `8s` stitching fixes (`ModelTransformer.py:781,813`), and the validated **4-Gate Frozen-Nuisance ROB** (`BusPhysics`/`BusInnerSolver`), while **YourMT3+ FSM decoding (`WP-N4`)**, **Fast DNA (`WP-U2`)**, and **Solo Cello (`WP-C1`)** proceed in parallel.
- **S04 (`WP-N2`) Live Coupled Core (`StateTensor.py` + `TranskunCacheBridge.py`)**:
  - **`StateTensor.openRun(...)` (`engine/coupled/StateTensor.py`)**: Run-local channel carrier backed by auto-cleaned `np.memmap` scratch on `D:\` (`0` temp leak, preserving `WP1-1` cross-run byte-determinism) with **Single-Writer SSA slot ownership** (`SINGLE_WRITER_OWNERS`) and `float32` `hTarget_pre_up` (`[1, 90, 256, T_down]`, `~8.11 MB/seg`) / `float16` YourMT3+ `enc_raw` storage.
  - **`TranskunCacheBridge.py` (`0.00e+00` Score Parity & Calibrated `P_onset(±1)`)**: Captures `hTarget_pre_up` (`fp32`) via `model.backbone.upConv1dSkip.register_forward_pre_hook` strictly inside `try...finally: hook.remove()`, disables `backbone.useGradientCheckpoint = False` in eval, keys `_CACHED_TRANSKUN` by `(ckpt_sha256, adapter_sha256, device)`, and computes calibrated `P_onset(±1)` on active tracks grouped by `forcedStartPos` via zero-NaN `forward_backwardOld`:

$$
P_{\text{onset}}(\pm 1) = \operatorname{clip}\!\left(\sum_{|b' - b| \le 1,\; e' \ge b'} \frac{\partial \log Z}{\partial S[e', b', k]},\; 0,\; 1\right)
$$

  - **Bug `B2` Fixed & Channel `R3` Resurrected**: Static `0.92/0.88` confidences removed from `NeuralPiano.py` and `PianoHandSplitter.py` in favor of calibrated `P_onset(±1)`; `OrchestrationPrior` (`R3`) is wired from `PipelineFrontend.py` -> `NeuralPiano.transcribeSoloPianoNeural` -> `splitPianoHandsDp`.
- **S05 (`WP-N4`) YourMT3+ Core (`YourMT3LogitController.py` + `YourMT3CacheBridge.py`)**:
  - **Calibrated `512**-0.5` Logit Scale (`t5mod_helper.py:85,108`)**: Inference multiplies `dec_hs` by `d_model**-0.5` prior to `lm_head` when `tie_word_embeddings = True`, matching `YourMT3.forward()` within **`maxAbsDiff = 2.00e-05 < 1e-4`** (eliminating the `22.63x` inference overheating bug) and yielding finite calibrated onset `tokenLogProb`.
  - **Per-`(b, c)` Token Grammar FSM (`YourMT3LogitController.py`)**: Hooked at BOTH Step 0 (`L86`) and Step `t > 0` (`L109`) preserving YourMT3+'s `program -> velocity -> pitch` ordering, guaranteeing `0` `Err/Note off without note on`, `0` `Err/Missing tie`, `0` `Err/Shift out of range`, and `0` out-of-preset ghosts while restricting `gm_plus` active channels safely (`{0,4,5,7,8,11,12}` solo strings preserving `ch 11` vibrato + `ch 12` snap; `{0,4,5,11}` chamber strings; `{0,2,4,5,6,7,8,9}` full orchestra).
  - **Pre-`pre_decoder` `fp16` Cache, `50%` Solo Stride & MoE Entropy Hook (`YourMT3CacheBridge.py`)**: Caches active-channel latent pairs `[1, 110, 2*C_active, 128]` in `float16` inside `StateTensor.storeYourmt3EncRaw`, decodes `50%` overlapping solo stride (`1.024s` hop) via tie-preserving Even/Odd grids, and taps all `6` temporal `MixtralSparseMoeBlock` layers strictly inside `try...finally: hook.remove()` to compute per-frame routing entropy:

$$
H_{b, t} = -rac{1}{K} \sum_{k=1}^{K} \sum_{e=1}^{8} p_{b, k, t, e} \log\!ig(p_{b, k, t, e} + \epsilonig) \in \mathbb{R}^{B 	imes 110}
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 2.5: Coupled 3-Way Bus**
- **Owned Tree Nodes**: `5` module(s) (`StateTensor.py, TranskunCacheBridge.py, YourMT3CacheBridge.py, YourMT3LogitController.py, __init__.py`)
- **Graphify Community Membership**: `Community 4`, `Community 32`, `Community 39`, `Community 47`, `Community 86`
- **Live AST Footprint**: `65` Graphify symbol nodes, `561` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_Pipeline_py["Pipeline.py (7)"]
    UP_engine_spectral_NeuralOrchestra_py["NeuralOrchestra.py (7)"]
    UP_engine_spectral_NeuralPiano_py["NeuralPiano.py (5)"]
    UP_engine_synthesis_BusOuterLoop_py["BusOuterLoop.py (3)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (2)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_coupled_StateTensor_py["StateTensor.py"]
    OW_engine_coupled_TranskunCacheBridge_py["TranskunCacheBridge.py"]
    OW_engine_coupled_YourMT3CacheBridge_py["YourMT3CacheBridge.py"]
    OW_engine_coupled_YourMT3LogitController_py["YourMT3LogitController.py"]
    OW_engine_coupled___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_neural_yourmt3_YourMT3Runner_py["YourMT3Runner.py (13)"]
    DN_engine_Schema_py["Schema.py (9)"]
    DN_engine_neural_transkun_Data_py["Data.py (9)"]
    DN_engine_neural_transkun_CRF_NeuralSemiCRFInterval_py["NeuralSemiCRFInterval.py (6)"]
    DN_engine_neural_transkun_Util_py["Util.py (3)"]
    DN_engine_neural_yourmt3_model_ff_layer_py["ff_layer.py (3)"]
  end
  OW_engine_coupled_YourMT3CacheBridge_py --> OW_engine_coupled_StateTensor_py
  OW_engine_coupled_TranskunCacheBridge_py --> OW_engine_coupled_StateTensor_py
  UP_engine_Pipeline_py --> OW_engine_coupled_StateTensor_py
  OW_engine_coupled___init___py --> OW_engine_coupled_StateTensor_py
  UP_engine_synthesis_BusOuterLoop_py --> OW_engine_coupled_StateTensor_py
  UP_engine_PipelineFrontend_py --> OW_engine_coupled_StateTensor_py
  UP_engine_spectral_NeuralOrchestra_py --> OW_engine_coupled_StateTensor_py
  UP_engine_spectral_NeuralPiano_py --> OW_engine_coupled_StateTensor_py
  OW_engine_coupled___init___py --> OW_engine_coupled_TranskunCacheBridge_py
  UP_engine_spectral_NeuralPiano_py --> OW_engine_coupled_TranskunCacheBridge_py
  OW_engine_coupled_TranskunCacheBridge_py --> DN_engine_neural_transkun_Data_py
  OW_engine_coupled_TranskunCacheBridge_py --> DN_engine_neural_transkun_CRF_NeuralSemiCRFInterval_py
  OW_engine_coupled_TranskunCacheBridge_py --> DN_engine_neural_transkun_Util_py
  OW_engine_coupled___init___py --> OW_engine_coupled_YourMT3CacheBridge_py
  UP_engine_spectral_NeuralOrchestra_py --> OW_engine_coupled_YourMT3CacheBridge_py
  OW_engine_coupled_YourMT3CacheBridge_py --> DN_engine_neural_yourmt3_YourMT3Runner_py
  OW_engine_coupled_YourMT3CacheBridge_py --> DN_engine_neural_yourmt3_model_ff_layer_py
  OW_engine_coupled_YourMT3CacheBridge_py --> DN_engine_Schema_py
  OW_engine_coupled_YourMT3CacheBridge_py --> OW_engine_coupled_YourMT3LogitController_py
  OW_engine_coupled___init___py --> OW_engine_coupled_YourMT3LogitController_py
  OW_engine_coupled_YourMT3LogitController_py --> DN_engine_Schema_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Pipeline.py` | `7` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/spectral/NeuralOrchestra.py` | `7` | [22-Neural-Orchestra-YourMT3-Frontend](22-Neural-Orchestra-YourMT3-Frontend.md) |
| `engine/spectral/NeuralPiano.py` | `5` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |
| `engine/synthesis/BusOuterLoop.py` | `3` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/PipelineFrontend.py` | `2` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/neural/yourmt3/YourMT3Runner.py` | `13` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/Schema.py` | `9` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/neural/transkun/Data.py` | `9` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/CRF/NeuralSemiCRFInterval.py` | `6` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/Util.py` | `3` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/yourmt3/model/ff_layer.py` | `3` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |
| `engine/neural/yourmt3/config/vocabulary.py` | `1` | [58-Vendored-YourMT3-MoE-Architecture](58-Vendored-YourMT3-MoE-Architecture.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_s05_yourmt3_wpn4.py` | `16` |
| `tests/test_s04_statetensor_transkun_rob.py` | `13` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/coupled/StateTensor.py` | `engine.coupled.StateTensor` | `220` | `6` | `C86` | `114` | `2` | `6` | `0` / `2` |
| `engine/coupled/TranskunCacheBridge.py` | `engine.coupled.TranskunCacheBridge` | `407` | `11` | `C39` | `120` | `0` | `1` | `4` / `5` |
| `engine/coupled/YourMT3CacheBridge.py` | `engine.coupled.YourMT3CacheBridge` | `426` | `14` | `C47` | `156` | `2` | `1` | `6` / `6` |
| `engine/coupled/YourMT3LogitController.py` | `engine.coupled.YourMT3LogitController` | `338` | `13` | `C4` | `144` | `4` | `4` | `2` / `8` |
| `engine/coupled/__init__.py` | `engine.coupled` | `35` | `0` | `C47` | `27` | `0` | `0` | `0` / `0` |

### `engine/coupled/StateTensor.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `SINGLE_WRITER_OWNERS` | `L15` | `{'audioMeta': 'Pipeline.ingress', 'hotSpectralDb': 'HotSpectralDB', 'transkunCache': 'TranskunCacheBridge', 'yourmt3Cache': 'YourMT3CacheBridge', 'posteriors': 'NeuralFrontend', 'beatClockLedger': 'BeatTracker', 'moti...` |
| `DEFAULT_SCRATCH_DIR` | `L28` | `Path('D:/SaveMyMusicScratch/state_tensor')` |

#### Classes & Complete Data Contracts

##### `TranskunSegmentCacheEntry` (`L32`)

| Field | Type | Default |
|---|---|---|
| `segIdx` | `int` | `-` |
| `memmapKey` | `str` | `-` |
| `shape` | `tuple[int, int, int, int]` | `-` |
| `nFrames` | `int` | `-` |
| `beginTimeSec` | `float` | `-` |
| `forcedStartPos` | `tuple[int, ...]` | `-` |

##### `NotePosteriorRecord` (`L42`)

| Field | Type | Default |
|---|---|---|
| `midiPitch` | `int` | `-` |
| `onsetSec` | `float` | `-` |
| `offsetSec` | `float` | `-` |
| `acousticOffsetSec` | `float` | `-` |
| `notatedOffsetSec` | `float` | `-` |
| `pOnset` | `float` | `-` |
| `pActive` | `float` | `-` |
| `hBound` | `float` | `-` |
| `s0Nat` | `float` | `-` |
| `velocityMean` | `float` | `-` |

##### `FrozenBarNuisance` (`L56`)

| Field | Type | Default |
|---|---|---|
| `measureNumber` | `int` | `-` |
| `startSec` | `float` | `-` |
| `endSec` | `float` | `-` |
| `alphaDry` | `float` | `-` |
| `betaHall` | `float` | `-` |
| `betaCarry` | `float` | `-` |
| `eqTiltDb` | `float` | `-` |
| `baselineResidual` | `float` | `-` |
| `carryIn` | `np.ndarray` | `-` |
| `carryOut` | `np.ndarray` | `-` |
| `diag0` | `np.ndarray \| None` | `None` |

##### `BeatClockLedger` (`L71`)

| Field | Type | Default |
|---|---|---|
| `barBounds` | `list[tuple[int, float, float]]` | `field(default_factory=list)` |
| `beatTimesSec` | `list[float]` | `field(default_factory=list)` |
| `downbeatBeatIndices` | `list[int]` | `field(default_factory=list)` |
| `totalMeasuresA` | `int \| None` | `None` |

##### `MotifLedger` (`L79`)

| Field | Type | Default |
|---|---|---|
| `barFeats16` | `np.ndarray \| None` | `None` |
| `ssm` | `np.ndarray \| None` | `None` |

##### `StateTensor` (`L99`) — Lean run-local channel carrier (`StateTensor Z`) with auto-cleaned `np.memmap` scratch.

| Field | Type | Default |
|---|---|---|
| `runId` | `str` | `-` |
| `sampleRate` | `int` | `44100` |
| `durationSec` | `float` | `0.0` |
| `leadInSec` | `float` | `0.0` |
| `tuningCents` | `float` | `0.0` |
| `codecBandwidthHz` | `float` | `22050.0` |
| `primaryArchetype` | `str` | `'hammered_plucked_poly'` |
| `tempDir` | `Path \| None` | `None` |
| `transkunSegments` | `dict[int, TranskunSegmentCacheEntry]` | `field(default_factory=dict)` |
| `yourmt3Segments` | `dict[int, str]` | `field(default_factory=dict)` |
| `posteriors` | `list[NotePosteriorRecord]` | `field(default_factory=list)` |
| `beatClock` | `BeatClockLedger \| None` | `None` |
| `motifLedger` | `MotifLedger \| None` | `None` |
| `busBaseline` | `dict[int, FrozenBarNuisance]` | `field(default_factory=dict)` |
| `slots` | `dict[str, Any]` | `field(default_factory=dict)` |
| `_writtenSlots` | `dict[str, str]` | `field(default_factory=dict, repr=False)` |
| `_memmaps` | `dict[str, np.memmap]` | `field(default_factory=dict, repr=False)` |
| `_tmpHandle` | `tempfile.TemporaryDirectory[str] \| None` | `field(default=None, repr=False)` |
| `_closed` | `bool` | `field(default=False, repr=False)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `openRun` | **public** | `L124` | `3` | `(runId, sampleRate, durationSec, leadInSec, tuningCents, codecBandwidthHz, primaryArche...` | Open run-local StateTensor backed by an auto-cleaned memmap directory on `D:\`. |
| `commitSlot` | **public** | `L152` | `4` | `(slot, writer, value) -> None` | Enforce single-writer SSA ownership on canonical StateTensor slots (fail-loud on WAW). |
| `allocateMemmap` | **public** | `L164` | `3` | `(name, shape, dtype) -> np.memmap` | - |
| `storeTranskunPreUp` | **public** | `L172` | `5` | `(segIdx, hPreUp, nFrames, beginTimeSec, forcedStartPos) -> TranskunSegmentCacheEntry` | Store `hTarget_pre_up` strictly in `float32` (`[1, 90, 256, T_down]`, ~8.11 MB/seg). |
| `loadTranskunPreUp` | **public** | `L191` | `1` | `(segIdx) -> np.ndarray` | - |
| `storeYourmt3EncRaw` | **public** | `L194` | `3` | `(segIdx, encRaw) -> str` | Store pre-`pre_decoder` YourMT3+ active latent pairs strictly in `float16`. |
| `loadYourmt3EncRaw` | **public** | `L206` | `1` | `(segIdx) -> np.ndarray` | - |
| `close` | **public** | `L209` | `6` | `() -> None` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_resolveScratchBase` | internal | `L84` | `4` | `(scratchRoot) -> Path \| None` | - |
| `_closeMemmapHandle` | internal | `L91` | `2` | `(mm) -> None` | - |

### `engine/coupled/TranskunCacheBridge.py`

#### Classes & Complete Data Contracts

##### `SegmentDecodeBundle` (`L22`) — Single-segment First-End-Read output: decoded notes, `hTarget_pre_up` (fp32), and calibrated posteriors.

| Field | Type | Default |
|---|---|---|
| `notes` | `list[Note]` | `-` |
| `lastPos` | `list[int]` | `-` |
| `hPreUp` | `np.ndarray` | `-` |
| `nFrames` | `int` | `-` |
| `posteriorsByNoteId` | `dict[int, tuple[float, float, float, float, float]]` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_zeroUpperTriangle` | internal | `L32` | `1` | `(score) -> torch.Tensor` | Ensure upper triangle `e < b` is strictly `0.0` (never `-inf`, avoiding `(-inf)*0 = NaN`). |
| `_applyBoundedDeltaScore` | internal | `L39` | `2` | `(score, deltaScore) -> torch.Tensor` | Apply optional `Delta S` strictly on `e >= b + 1` (never diagonal `(j, j)` or upper triangle). |
| `reconstructScoresFromPreUp` | **public** | `L54` | `8` | `(model, hPreUp, nFrames, dirtySyms, deltaScore) -> tuple[torch.Tensor, torch.Tensor, torch.T...` | Reconstruct `(S_sub, S_skip_sub, ctx_sub)` directly from cached `float32` `hTarget_pre_up` `[1, nSym, D, T_down]` using `backbone.upConv1... |
| `computeCalibratedIntervalPosteriors` | **public** | `L100` | `11` | `(score, noiseScore, intervalsByTrack, forcedStartPos) -> dict[tuple[int, int, int], tuple[fl...` | Compute exact calibrated `(P_onset(+-1), P_active, H_bound, s0_nat)` for decoded intervals using `forward_backwardOld` strictly on active... |
| `_decodeAttributesAndBuildNotes` | internal | `L160` | `9` | `(model, ctxBatch, path, lastFrameIdx, posteriors, velocityCriterion) -> tuple[list[Note], li...` | Decode Transkun velocity & continuous sub-frame offset attributes and attach calibrated posteriors. |
| `extractSegmentWithPreUpCache` | **public** | `L238` | `6` | `(model, framesBatch, forcedStartPos, lastFrameIdx, computeMarginals, deltaScore, velocityCri...` | Execute 1x Transkun segment forward pass, capturing `hTarget_pre_up [1, 90, 256, T_down]` (fp32) via a `register_forward_pre_hook` guarde... |
| `_mergeSegmentNotes` | internal | `L300` | `6` | `(eventsByType, segNotes, beginTime) -> None` | Shift segment notes by `beginTime` and merge incomplete notes across 8s boundaries. |
| `_eventsToPosteriorRecords` | internal | `L322` | `3` | `(eventsAll) -> list[NotePosteriorRecord]` | - |
| `transcribeWithCacheAndPosteriors` | **public** | `L341` | `11` | `(model, x, stateTensor, computeMarginals, deltaScoreBySeg, velocityCriterion) -> tuple[list[...` | First-End-Read Transkun V2 transcription with exact `TransKun.transcribe()` parity (`< 1e-5` when `deltaScoreBySeg` is None/zeros), `hTar... |

### `engine/coupled/YourMT3CacheBridge.py`

> YourMT3+ fp16 `enc_raw` cache bridge, MoE entropy hook `H[B, 110]`, 50% solo stride & FSM decode.

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_SHA256_STAT_CACHE` | `L28` | `{}` |
| `_LOG_EPS` | `L29` | `1e-12` |

#### Classes & Complete Data Contracts

##### `YourMT3DecodeResult` (`L33`) — Full WP-N4 YourMT3+ decode output: 35-trained direct notes, FSM errors, MoE entropy `H[N, 110]`.

| Field | Type | Default |
|---|---|---|
| `notes` | `list[DecodedMT3Note]` | `-` |
| `errCounter` | `Counter[str]` | `-` |
| `activeChannels` | `list[int]` | `-` |
| `startSecs` | `list[float]` | `-` |
| `hopFraction` | `float` | `-` |
| `moeEntropy` | `np.ndarray` | `-` |
| `encRawBySeg` | `list[np.ndarray]` | `-` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `computeFileSha256` | **public** | `L45` | `5` | `(path) -> str` | Compute streamed SHA-256 digest cached by `(resolvedPath, size, mtime_ns)`. |
| `buildYourmt3CacheKey` | **public** | `L67` | `2` | `(ckptPath, device, adapterPath) -> tuple[str, str, str]` | Immutable `(ckpt_sha256, adapter_sha256, device)` cache key preventing stale checkpoint collisions. |
| `_findTemporalMoeBlocks` | internal | `L80` | `5` | `(model) -> list[MixtralSparseMoeBlock]` | - |
| `captureTemporalMoeEntropy` | **public** | `L92` | `8` | `(model) -> Iterator[list[np.ndarray]]` | Attach read-only `register_forward_hook` on the temporal `MixtralSparseMoeBlock` layers, reducing `[B*K*T, E]` router logits immediately... |
| `_sliceActiveEncRawLatents` | internal | `L127` | `2` | `(encRaw, activeChannels, groupSize) -> torch.FloatTensor` | Slice pre-`pre_decoder` `[B, T=110, K=26, D=128]` to `[B, 110, 2*C_active, 128]`. |
| `_groupSizeForModel` | internal | `L140` | `3` | `(model) -> int` | - |
| `encodeBatchWithMoeEntropy` | **public** | `L146` | `2` | `(model, batchAudio, activeChannels) -> tuple[np.ndarray, np.ndarray]` | Encode one batch `[B, 1, input_frames]` -> `(encRawActiveFp16 [B, 110, 2*C_act, 128], H [B, 110])`. |
| `decodeFromCachedEncRaw` | **public** | `L170` | `7` | `(runner, encRawActiveFp16, activeChannels, slotConstraints, useFsm, applyTiedScaling, acoust...` | Reconstruct `enc_hs` from cached `fp16` active `enc_raw` (`[B, 110, 2*C_act, 128]`), apply calibrated `512**-0.5` scaling + optional per-... |
| `_mergeOverlappingStrideNotes` | internal | `L223` | `13` | `(notes, mergeWindowSec) -> list[DecodedMT3Note]` | Merge duplicate cross-window / cross-channel pitch hits produced by 50% overlapping solo stride. |
| `_recordYourmt3Posteriors` | internal | `L258` | `6` | `(stateTensor, notes) -> None` | - |
| `_decodeEvenOddOverlapGrids` | internal | `L279` | `6` | `(runner, predTokenBatches, predLpBatches, startSecs, slotChannelIds, audioEndSec) -> tuple[l...` | Decode 50% overlapping stride (`hopFraction=0.5`) as two continuous non-overlapping 2.048s grids (Even `[0, 2, 4, ...]` and Odd `[1, 3, 5... |
| `transcribeYourmt3WithCache` | **public** | `L315` | `14` | `(runner, audio16k, sr, preset, stateTensor, useFsm, soloOverlapStride, activeChannelsOverrid...` | Full WP-N4 YourMT3+ transcription: |

### `engine/coupled/YourMT3LogitController.py`

> Per-(b, c) YourMT3+ Token Grammar FSM, preset constraints, and safe `gm_plus` channel selection.

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `TRAINED_MT3_FULL_PLUS_PROGRAMS` | `L13` | `frozenset((int(progs[0]) for name, progs in MT3_FULL_PLUS.items() if name != 'Singing Voice (chorus)'))` |
| `_NEG_INF` | `L19` | `-1000000000.0` |
| `_SOLO_CHANNELS_BY_FAMILY` | `L21` | `{'strings': (0, 4, 5, 7, 8, 11, 12), 'woodwinds': (0, 5, 7, 8, 11, 12), 'brass': (0, 2, 5, 6, 9, 11, 12), 'keyboard': (0, 1, 2, 5)}` |
| `_ENSEMBLE_CHANNELS_BY_FAMILY` | `L28` | `{'keyboard': (0,), 'strings': (5,), 'brass': (6,), 'woodwinds': (7, 8), 'percussion': (5,)}` |

#### Classes & Complete Data Contracts

##### `CodecTokenLayout` (`L38`) — Resolved `FastCodec` token ID spans read dynamically from `TaskManager`.

| Field | Type | Default |
|---|---|---|
| `vocabSize` | `int` | `-` |
| `padId` | `int` | `-` |
| `eosId` | `int` | `-` |
| `unkId` | `int` | `-` |
| `shiftStart` | `int` | `-` |
| `shiftEnd` | `int` | `-` |
| `pitchStart` | `int` | `-` |
| `pitchEnd` | `int` | `-` |
| `velOffId` | `int` | `-` |
| `velOnId` | `int` | `-` |
| `tieId` | `int` | `-` |
| `progStart` | `int` | `-` |
| `progEnd` | `int` | `-` |
| `drumStart` | `int` | `-` |
| `drumEnd` | `int` | `-` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `fromTaskManager` | **public** | `L58` | `2` | `(taskManager) -> CodecTokenLayout` | - |

##### `SlotConstraint` (`L91`) — Hard decoding constraints for one active Multi-T5 channel slot (supports `ch 5` fan-out).

| Field | Type | Default |
|---|---|---|
| `channelId` | `int` | `-` |
| `allowedPrograms` | `frozenset[int]` | `-` |
| `pitchMin` | `int` | `-` |
| `pitchMax` | `int` | `-` |
| `allowDrum` | `bool` | `False` |

##### `_SeqFsmState` (`L102`)

| Field | Type | Default |
|---|---|---|
| `inTie` | `bool` | `True` |
| `shiftTick` | `int` | `0` |
| `prog` | `int \| None` | `None` |
| `vel` | `int \| None` | `None` |
| `activePairs` | `set[tuple[int, int]]` | `field(default_factory=set)` |
| `finished` | `bool` | `False` |

##### `YourMT3GrammarFsmController` (`L274`) — Stateful per-`(b, slot)` Token Grammar & Preset Constraint Controller hooked at BOTH Step 0 (`t5mod_helper:L86`) and Step `t > 0` (`t5mod_helper:L109`).

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L280` | `4` | `(layout, slotConstraints, batchSize, maxLength, acousticBias) -> None` | - |
| `_allowedTokenIdsForState` | internal | `L298` | `4` | `(st, slot, stepIdx) -> list[int]` | - |
| `processLogits` | **public** | `L307` | `11` | `(logits, stepIdx) -> torch.FloatTensor` | Apply strict per-`(b, slot)` grammar + preset range mask (and optional ON-only acoustic bias). |
| `updateState` | **public** | `L332` | `4` | `(selectedIds, _logits, _stepIdx) -> None` | Advance per-`(b, slot)` FSM state after token selection at Step 0 or Step `t > 0`. |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_ensembleChannelsForPreset` | internal | `L111` | `11` | `(preset) -> set[int]` | - |
| `selectActiveChannelsForPreset` | **public** | `L127` | `7` | `(preset, numChannels) -> list[int]` | Select safe `gm_plus` 13-channel indices for `preset`: |
| `_programsInChannel` | internal | `L149` | `4` | `(channelId, program2channelVocab) -> frozenset[int]` | - |
| `_presetRangeAndDrumFlag` | internal | `L157` | `9` | `(preset) -> tuple[int, int, bool]` | - |
| `buildPresetSlotConstraints` | **public** | `L167` | `5` | `(preset, taskManager, activeChannels, customSlots) -> list[SlotConstraint]` | Build per-slot `(channelId, allowedPrograms, [pitchMin, pitchMax], allowDrum)` constraints. |
| `_allowedTieTokenIds` | internal | `L194` | `5` | `(st, slot, lay) -> list[int]` | - |
| `_allowedMelodicBodyIds` | internal | `L206` | `10` | `(st, slot, lay) -> list[int]` | - |
| `_allowedBodyTokenIds` | internal | `L222` | `3` | `(st, slot, lay) -> list[int]` | - |
| `_advanceSingleState` | internal | `L234` | `13` | `(st, tok, lay) -> None` | - |
| `_applyAcousticBiasRow` | internal | `L257` | `6` | `(biasTensor, b, s, st, slot, lay, acousticBias) -> None` | - |

### `engine/coupled/__init__.py`

> Coupled 3-Way Bus shared state, neural cache bridges, and verification utilities.

**Package Re-Exports**:

- From `engine.coupled.StateTensor`: `SINGLE_WRITER_OWNERS`, `BeatClockLedger`, `FrozenBarNuisance`, `MotifLedger`, `NotePosteriorRecord`, `StateTensor`, `TranskunSegmentCacheEntry`
- From `engine.coupled.TranskunCacheBridge`: `SegmentDecodeBundle`, `computeCalibratedIntervalPosteriors`, `extractSegmentWithPreUpCache`, `reconstructScoresFromPreUp`, `transcribeWithCacheAndPosteriors`
- From `engine.coupled.YourMT3CacheBridge`: `YourMT3DecodeResult`, `buildYourmt3CacheKey`, `captureTemporalMoeEntropy`, `decodeFromCachedEncRaw`, `encodeBatchWithMoeEntropy`, `transcribeYourmt3WithCache`
- From `engine.coupled.YourMT3LogitController`: `TRAINED_MT3_FULL_PLUS_PROGRAMS`, `CodecTokenLayout`, `SlotConstraint`, `YourMT3GrammarFsmController`, `buildPresetSlotConstraints`, `selectActiveChannelsForPreset`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [55. Testing Suite & Real-Oracle Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) | Next: [57. Vendored Transkun V2 Architecture & Semi-CRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md)
