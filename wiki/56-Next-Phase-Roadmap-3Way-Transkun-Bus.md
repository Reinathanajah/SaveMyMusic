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

## Graphify Tree Observability

- **Architectural Layer**: **Layer 2.5: Coupled 3-Way Bus**
- **Owned Tree Nodes**: `3` module(s) (`StateTensor.py, TranskunCacheBridge.py, __init__.py`)
- **Graphify Community Membership**: `Community 39`, `Community 86`
- **Live AST Footprint**: `29` Graphify symbol nodes, `231` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_Pipeline_py["Pipeline.py (7)"]
    UP_engine_spectral_NeuralPiano_py["NeuralPiano.py (5)"]
    UP_engine_synthesis_BusOuterLoop_py["BusOuterLoop.py (3)"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (2)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_coupled_StateTensor_py["StateTensor.py"]
    OW_engine_coupled_TranskunCacheBridge_py["TranskunCacheBridge.py"]
    OW_engine_coupled___init___py["__init__.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_neural_transkun_Data_py["Data.py (9)"]
    DN_engine_neural_transkun_CRF_NeuralSemiCRFInterval_py["NeuralSemiCRFInterval.py (6)"]
    DN_engine_neural_transkun_Util_py["Util.py (3)"]
  end
  OW_engine_coupled_TranskunCacheBridge_py --> OW_engine_coupled_StateTensor_py
  UP_engine_Pipeline_py --> OW_engine_coupled_StateTensor_py
  OW_engine_coupled___init___py --> OW_engine_coupled_StateTensor_py
  UP_engine_synthesis_BusOuterLoop_py --> OW_engine_coupled_StateTensor_py
  UP_engine_PipelineFrontend_py --> OW_engine_coupled_StateTensor_py
  UP_engine_spectral_NeuralPiano_py --> OW_engine_coupled_StateTensor_py
  OW_engine_coupled___init___py --> OW_engine_coupled_TranskunCacheBridge_py
  UP_engine_spectral_NeuralPiano_py --> OW_engine_coupled_TranskunCacheBridge_py
  OW_engine_coupled_TranskunCacheBridge_py --> DN_engine_neural_transkun_Data_py
  OW_engine_coupled_TranskunCacheBridge_py --> DN_engine_neural_transkun_CRF_NeuralSemiCRFInterval_py
  OW_engine_coupled_TranskunCacheBridge_py --> DN_engine_neural_transkun_Util_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Pipeline.py` | `7` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/spectral/NeuralPiano.py` | `5` | [20-Neural-Piano-Transkun-Frontend](20-Neural-Piano-Transkun-Frontend.md) |
| `engine/synthesis/BusOuterLoop.py` | `3` | [41-Bus-Outer-MS4-Loop-And-Residual-Evaluator](41-Bus-Outer-MS4-Loop-And-Residual-Evaluator.md) |
| `engine/PipelineFrontend.py` | `2` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/neural/transkun/Data.py` | `9` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/CRF/NeuralSemiCRFInterval.py` | `6` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |
| `engine/neural/transkun/Util.py` | `3` | [57-Vendored-Transkun-V2-Architecture-And-SemiCRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_s04_statetensor_transkun_rob.py` | `13` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/coupled/StateTensor.py` | `engine.coupled.StateTensor` | `217` | `6` | `C86` | `97` | `2` | `6` | `0` / `2` |
| `engine/coupled/TranskunCacheBridge.py` | `engine.coupled.TranskunCacheBridge` | `407` | `11` | `C39` | `120` | `0` | `1` | `4` / `5` |
| `engine/coupled/__init__.py` | `engine.coupled` | `19` | `0` | `C39` | `14` | `0` | `0` | `0` / `0` |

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
| `close` | **public** | `L206` | `6` | `() -> None` | - |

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

### `engine/coupled/__init__.py`

> Coupled 3-Way Bus shared state, neural cache bridges, and verification utilities.

**Package Re-Exports**:

- From `engine.coupled.StateTensor`: `SINGLE_WRITER_OWNERS`, `BeatClockLedger`, `FrozenBarNuisance`, `MotifLedger`, `NotePosteriorRecord`, `StateTensor`, `TranskunSegmentCacheEntry`
- From `engine.coupled.TranskunCacheBridge`: `SegmentDecodeBundle`, `computeCalibratedIntervalPosteriors`, `extractSegmentWithPreUpCache`, `reconstructScoresFromPreUp`, `transcribeWithCacheAndPosteriors`

---

**Navigation:** [Wiki Home](Home.md) | Prev: [55. Testing Suite & Real-Oracle Verification](55-Testing-Suite-And-Real-Oracle-Verification.md) | Next: [57. Vendored Transkun V2 Architecture & Semi-CRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md)
