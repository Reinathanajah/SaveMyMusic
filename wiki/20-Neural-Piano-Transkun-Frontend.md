# 20. Neural Piano (Transkun V2 Semi-CRF) & T5a/T5b Adapter

> CPU/GPU solo piano transcription with 440 Hz tuning roundtrip, sustain/una-corda extraction (`NeuralPiano.py`), and zero-init `downConvSkip (9,5)` + LoRA adapter (`TranskunAdapter.py`).

## Transkun V2 Transformer + Neural Semi-CRF Integration (`NeuralPiano.py`)

When `isSoloPianoPreset(preset)` detects a 2-staff Grand Piano preset (`piano_rh` + `piano_lh`), `engine/spectral/NeuralPiano.py` runs **Transkun V2** (`13,613,711` base params, `sr = 44100`, `hop = 1024`, `90` tracks = `88` keys + `CC64` sustain + `CC67` una corda) via `TranskunCacheBridge.transcribeWithCacheAndPosteriors`:
- **440 Hz Concert Tuning Roundtrip (`P4D-04`)**: Whenever `abs(tuningCents) >= 6.0`, resamples audio **1x** via `soxr` to `A4 = 440 Hz` and maps decoded note/pedal timestamps back by `1 / ratio` (zero extra inference passes; works generically for `415 Hz`, `432 Hz`, and `444+ Hz` grands).
- **Dereverb Anti-Double-Damping (`P4D-22`)**: Sets `alreadyDereverbedFraction = alphaSub` on temporary dereverbed profiles.

## Trainable Adapter & GPU Multi-Task Readiness (`TranskunAdapter.py`)

`engine/spectral/TranskunAdapter.py` implements `LoraLinear`, `LoraMatrixDelta`, `attachDownConvSkip` (zero-initialized centered `(9, 5)` Conv2d residual skip bridging the `8x` temporal `downConv` bottleneck), and `attachTranskunTrainableAdapter` (`2,000,769` trainable params across `downConvSkip`, `upConv1dSkip`, and `encoderLayers[4..5]` LoRA `rank=8, alpha=16`), verified live on `HEAD 7134099` (`scripts/TrainTranskunAdapter.py --smoke-test`: `zeroInitMaxAbsDiff = 0.0`, `mergeScoreRelDiff = 1.03e-6`, `48/48` finite LoRA gradients).

## Mathematical Formulations & Transkun V2 Semi-CRF + Track-2 `T5a/T5b` Adapter

`NeuralPiano.py` and `TranskunAdapter.py` wrap **Transkun V2 (`13,613,711` base params, `sr=44100`, `hop=1024`, `nTarget=90`)**, modeling each key/pedal as an independent Semi-Markov CRF over interval sequences `y = {(s_j, e_j, state_j)}`:

$$
P(y \mid x) = \frac{1}{Z(x)} \exp\!\left( \sum_{j} \Big[ \psi_{\text{emit}}(x, s_j, e_j, \text{state}_j) + \psi_{\text{trans}}(\text{state}_{j-1}, \text{state}_j) \Big] \right)
$$

- **Generic A4=440 Hz Tuning Roundtrip (`P4D-04`)**: Whenever `|tuningCents| >= 6.0`, `transcribeSoloPianoNeural` resamples **1x** via `soxr` to `A4 = 440 Hz` (`r = 2^{tuningCents/1200}`) and rescales decoded note/pedal timestamps by `1 / r` (`0` extra inference passes); causal dereverb propagates `alreadyDereverbedFraction = alphaSub` onto the temporary profile (`P4D-22`).
- **Track-2 `T5a/T5b` Zero-Init `downConvSkip (9, 5)` + `encoderLayers[4..5]` LoRA (`TranskunAdapter.py`)**: Adds a zero-initialized centered residual skip convolution across the `8x` temporal `downConv` bottleneck plus low-rank adapters (`rank = 8`, `alpha = 16`, `2,000,769` trainable / `14,498,703` total params, `8.01 MB` `.safetensors`, live smoke-test `zeroInitMaxAbsDiff = 0.0`, `mergeScoreRelDiff = 1.03e-6`):

$$
W' = W_0 + \frac{\alpha}{r}\, B A, \qquad h_{\text{down}} = \operatorname{downConv}(x) + \operatorname{Conv2d}_{9 \times 5}^{(0)}(x)
$$

- **Exact Single-DP Full-Sequence Semi-CRF Forward KL Anchor & LBFGS `S0` Calibration (`scripts/TrainTranskunAdapter.py`)**: Prevents catastrophic forgetting on clean MAESTRO passages while calibrating onset margins to exact `StateTensor.normalizeCalibratedS0` parity (`fp32` Semi-CRF mandatory; `bf16` Backbone only on L4/A100/G4):

$$
D_{\text{KL}}\!\big(P_{\text{ref}} \,\|\, P_{\text{cur}}\big) = \sum_{e \ge b} \mu_{\text{ref}}(e, b)\big(S_{\text{ref}}(e, b) - S_{\text{cur}}(e, b)\big) + \sum_{t} \nu_{\text{ref}}(t)\big(S_{\text{skip,ref}}(t) - S_{\text{skip,cur}}(t)\big) + \log Z_{\text{cur}} - \log Z_{\text{ref}}
$$

$$
\tilde{S}_0 = \frac{S_0^{\text{raw}} - b_{S_0}}{T_{S_0}}, \qquad \mathcal{L}_{\text{T5}} = \mathcal{L}_{\text{Semi-CRF}} + 0.35\, D_{\text{KL}}\!\big(P_{\text{ref}} \,\|\, P_{\text{cur}}\big)
$$

## Graphify Tree Observability

- **Architectural Layer**: **Layer 2: Spectral & Neural**
- **Owned Tree Nodes**: `2` module(s) (`NeuralPiano.py, TranskunAdapter.py`)
- **Graphify Community Membership**: `Community 13`, `Community 62`, `Community 136`, `Community 174`, `Community 196`
- **Live AST Footprint**: `53` Graphify symbol nodes, `573` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_PipelineFrontend_py["PipelineFrontend.py (6)"]
    UP_engine_coupled_CoupledGraphRunner_py["CoupledGraphRunner.py (3)"]
    UP_engine_spectral_PianoHandSplitter_py["PianoHandSplitter.py (1)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_spectral_NeuralPiano_py["NeuralPiano.py"]
    OW_engine_spectral_TranskunAdapter_py["TranskunAdapter.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_Schema_py["Schema.py (12)"]
    DN_engine_ingress_HallReverb_py["HallReverb.py (6)"]
    DN_engine_coupled_DomainFusionContract_py["DomainFusionContract.py (3)"]
    DN_engine_coupled_TranskunCacheBridge_py["TranskunCacheBridge.py (3)"]
    DN_engine_spectral_PianoHandSplitter_py["PianoHandSplitter.py (3)"]
    DN_engine_SchemaBase_py["SchemaBase.py (2)"]
  end
  UP_engine_PipelineFrontend_py --> OW_engine_spectral_NeuralPiano_py
  UP_engine_coupled_CoupledGraphRunner_py --> OW_engine_spectral_NeuralPiano_py
  UP_engine_spectral_PianoHandSplitter_py --> OW_engine_spectral_NeuralPiano_py
  OW_engine_spectral_NeuralPiano_py --> DN_engine_Schema_py
  OW_engine_spectral_NeuralPiano_py --> DN_engine_ingress_HallReverb_py
  OW_engine_spectral_NeuralPiano_py --> DN_engine_coupled_DomainFusionContract_py
  OW_engine_spectral_NeuralPiano_py --> DN_engine_coupled_TranskunCacheBridge_py
  OW_engine_spectral_NeuralPiano_py --> DN_engine_spectral_PianoHandSplitter_py
  OW_engine_spectral_NeuralPiano_py --> DN_engine_SchemaBase_py
  OW_engine_spectral_NeuralPiano_py --> OW_engine_spectral_TranskunAdapter_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/PipelineFrontend.py` | `6` | [02-Pipeline-Orchestration](02-Pipeline-Orchestration.md) |
| `engine/coupled/CoupledGraphRunner.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/spectral/PianoHandSplitter.py` | `1` | [21-Piano-Hand-Splitter-Viterbi-DP](21-Piano-Hand-Splitter-Viterbi-DP.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/Schema.py` | `12` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/ingress/HallReverb.py` | `6` | [07-Hall-Reverb-And-Concert-Tuning](07-Hall-Reverb-And-Concert-Tuning.md) |
| `engine/coupled/DomainFusionContract.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/coupled/TranskunCacheBridge.py` | `3` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/spectral/PianoHandSplitter.py` | `3` | [21-Piano-Hand-Splitter-Viterbi-DP](21-Piano-Hand-Splitter-Viterbi-DP.md) |
| `engine/SchemaBase.py` | `2` | [05-Schema-And-CamelModel-IR](05-Schema-And-CamelModel-IR.md) |
| `engine/coupled/StateTensor.py` | `2` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/ingress/FFmpegLoader.py` | `2` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |
| `engine/ropetree/OrchestrationPrior.py` | `2` | [43-Orchestration-Prior-And-Hybrid-Refiner](43-Orchestration-Prior-And-Hybrid-Refiner.md) |
| `engine/Config.py` | `1` | [04-Configuration-And-Presets](04-Configuration-And-Presets.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_neural_piano_unit.py` | `29` |
| `tests/test_s04_statetensor_transkun_rob.py` | `15` |
| `tests/test_t5a_transkun_adapter_preflight.py` | `12` |
| `tests/test_cp4d_w1_p0_safety_and_tuning.py` | `11` |
| `tests/test_piano_hand_splitter_unit.py` | `10` |
| `tests/test_w4d2_07_spectral_and_articulation.py` | `9` |
| `tests/test_wave2_t2_t3_t5a_bugfixes.py` | `8` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `6` |
| `tests/test_cpu_trainer_bugfixes.py` | `5` |
| `tests/test_sprint7_hand_articulation_populis_key.py` | `5` |
| `tests/test_cp5_1_cpu_polish.py` | `4` |
| `tests/test_t3_neural_hand_prior.py` | `4` |
| `tests/test_gate0_transkun_semicrf_parity.py` | `3` |
| `tests/test_s01_hygiene_bugs_polar.py` | `3` |
| `tests/test_s09_5a_forensic_repairs.py` | `3` |
| `tests/test_sprint5_structural_bass_and_phaselock.py` | `3` |
| `tests/test_w2_chord_ssot_and_grid_cascade.py` | `3` |
| `tests/test_wp1_stateless_dual_sphere.py` | `3` |
| `tests/test_wp3_dual_clock_bus.py` | `3` |
| `tests/test_w4d2_01_fusion_contract_and_ssa.py` | `1` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/spectral/NeuralPiano.py` | `engine.spectral.NeuralPiano` | `442` | `13` | `C174` | `405` | `8` | `2` | `5` / `19` |
| `engine/spectral/TranskunAdapter.py` | `engine.spectral.TranskunAdapter` | `350` | `14` | `C62` | `168` | `4` | `2` | `5` / `12` |

### `engine/spectral/NeuralPiano.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_CACHED_TRANSKUN` | `L29` | `None` |
| `_CACHED_TRANSKUN_KEY` | `L30` | `None` |
| `_TRANSKUN_CACHE_LOCK` | `L31` | `threading.Lock()` |
| `_FILE_SHA256_CACHE` | `L32` | `{}` |
| `_MAX_SHA256_CACHE` | `L33` | `256` |
| `_NON_PIANO_KEYS` | `L34` | `('harpsichord', 'organ', 'celesta', 'accordion', 'synth', 'clav')` |
| `_HAND_HINTS` | `L35` | `('rh', 'lh', 'right', 'left', 'treble', 'bass', 'upper', 'lower')` |
| `_CC_TO_PEDAL` | `L36` | `{64: 'sustain', 66: 'sostenuto', 67: 'una_corda'}` |

#### Classes & Complete Data Contracts

##### `RawPianoNote(FrozenCamelModel)` (`L44`)

| Field | Type | Default |
|---|---|---|
| `midiPitch` | `int` | `Field(ge=21, le=108)` |
| `onsetSec` | `float` | `Field(ge=0.0)` |
| `offsetSec` | `float` | `Field(gt=0.0)` |
| `velocity` | `int` | `Field(ge=1, le=127)` |
| `confidence` | `float \| None` | `Field(default=None, ge=0.0, le=1.0)` |
| `pActive` | `float \| None` | `Field(default=None, ge=0.0, le=1.0)` |
| `boundaryEntropy` | `float \| None` | `Field(default=None, ge=0.0)` |
| `s0Nat` | `float \| None` | `None` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateSpan` | internal | `L55` | `7` | `() -> 'RawPianoNote'` | - |

##### `PedalSpan(FrozenCamelModel)` (`L64`)

| Field | Type | Default |
|---|---|---|
| `ccNumber` | `Literal[64, 66, 67]` | `-` |
| `startSec` | `float` | `Field(ge=0.0)` |
| `endSec` | `float` | `Field(gt=0.0)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateSpan` | internal | `L70` | `4` | `() -> 'PedalSpan'` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_normalizeDeviceKey` | internal | `L39` | `2` | `(device) -> str` | - |
| `_computeFileSha256` | internal | `L76` | `5` | `(path) -> str` | Compute streamed SHA-256 digest cached with bounded LRU-like FIFO eviction. |
| `getCachedTranskunKey` | **public** | `L97` | `1` | `() -> tuple[str, str, str] \| None` | Return active `(ckptSha256, adapterSha256, device)` cache key, or None if cold. |
| `_resolveTranskunWeightPath` | internal | `L102` | `6` | `(pkgDir) -> Path` | Locate gitignored Transkun 2.0 weights in `data/models/transkun/` with venv fallback. |
| `_instantiateTranskunFromMeta` | internal | `L116` | `8` | `(confPath, weightPath, adapterPath, device) -> Any` | - |
| `_loadTranskunModel` | internal | `L131` | `8` | `(device, weightPath, adapterPath) -> tuple[Any, int]` | Load and cache in-repo Transkun 2.0 keyed by `(ckptSha256, adapterSha256, normalizedDevice)`. |
| `_prepareMonoPianoAudio` | internal | `L155` | `9` | `(audio, sampleRate) -> np.ndarray` | Validate sampleRate & finiteness and downmix stereo `(2, N)` / `(N, 2)` to contiguous `float32`. |
| `_safeOptFloat` | internal | `L174` | `5` | `(val, lo, hi) -> float \| None` | - |
| `_rawEventToNoteOrPedal` | internal | `L183` | `9` | `(ev, minDurationSec, minVelocity) -> tuple[RawPianoNote \| None, PedalSpan \| None]` | - |
| `_popNearestPosterior` | internal | `L200` | `6` | `(byPitch, midiPitch, onsetSec, tolSec) -> Any \| None` | - |
| `_syncFilteredPosteriors` | internal | `L212` | `11` | `(rawEvents, rawPosteriors, minDurationSec, minVelocity, stateTensor) -> tuple[list[RawPianoN...` | Filter raw Transkun events and synchronize `stateTensor.posteriors` 1-to-1 with kept notes. |
| `transcribePianoRawTranskun` | **public** | `L235` | `5` | `(audio, sampleRate, minDurationSec, minVelocity, device, stateTensor, adapterPath, computeMa...` | Transcribe unified 88-key piano using Transkun 2.0 with clean stereo downmix, clip-only norm & synced posteriors. |
| `_resampleAudioForTuning` | internal | `L263` | `4` | `(yF32, sampleRate, tuningCents) -> tuple[np.ndarray, float]` | - |
| `_rescaleViewNotes` | internal | `L274` | `2` | `(notes, invRatio) -> list[RawPianoNote]` | - |
| `_rescaleTuningOutputs` | internal | `L282` | `5` | `(notes, pedals, stateTensor, invRatio) -> tuple[list[RawPianoNote], list[PedalSpan]]` | - |
| `_runTunedRawTranskun` | internal | `L296` | `4` | `(audio, sampleRate, device, stateTensor, adapterPath, tuningCents) -> tuple[list[RawPianoNot...` | - |
| `_runDereverbView3` | internal | `L309` | `3` | `(yWork, sampleRate, hallRt60Sec, ratio, device, stateTensor, adapterPath) -> tuple[list[RawP...` | - |
| `_unpackPrecomputedMultiview` | internal | `L325` | `5` | `(precomputedViews) -> tuple[dict[int, list[RawPianoNote]], list[PedalSpan]]` | - |
| `transcribePianoPhysicsMultiview` | **public** | `L335` | `13` | `(audio, sampleRate, tuningCents, hallRt60Sec, device, enableMultiview, precomputedViews, sta...` | - |
| `isSoloPianoPreset` | **public** | `L367` | `13` | `(preset) -> bool` | Return True only when the preset represents a single solo acoustic piano (1 or 2 RH/LH staves). |
| `_clampPedalSpans` | internal | `L386` | `3` | `(pedals, maxDur) -> list[PedalSpan]` | - |
| `_pedalSpansToEvents` | internal | `L390` | `4` | `(pedals, maxDur) -> list[PedalEvent]` | - |
| `_buildSingleStaffPianoNotes` | internal | `L395` | `5` | `(rawNotes, singleId, maxDur) -> list[NoteEvent]` | - |
| `transcribeSoloPianoNeural` | **public** | `L411` | `11` | `(audio, structure, preset, sampleRate, device, prior, stateTensor, adapterPath, tuningCents)...` | Gate 1 Solo Piano Neural AMT Frontend preserving full `StructureMap` timing, 440Hz tuning & pedal events. |

### `engine/spectral/TranskunAdapter.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_CAL_SCALAR_KEYS` | `L11` | `{'s0_temperature': 's0Temperature', 's0Temperature': 's0Temperature', 's0_bias': 's0Bias', 's0Bias': 's0Bias'}` |
| `_ADAPTER_META_KEYS` | `L17` | `frozenset({'arch_meta', 'adapter_meta', 'use_down_conv_skip', 'useDownConvSkip'})` |
| `_LEGACY_UNSUPPORTED_PREFIX` | `L23` | `'backbone.upConv1dPixelShuffle.'` |
| `_MHA_PARAM_NAMES` | `L24` | `('q_proj_weight', 'k_proj_weight', 'v_proj_weight')` |

#### Classes & Complete Data Contracts

##### `LoraMatrixDelta(nn.Module)` (`L27`) — Training-time low-rank delta `(alpha / rank) * (lora_B @ lora_A)` for raw `nn.Parameter` projections.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L30` | `6` | `(rows, cols, rank, alpha) -> None` | - |
| `forward` | **public** | `L42` | `1` | `(baseWeight) -> torch.Tensor` | - |

##### `LoraLinear(nn.Module)` (`L48`) — Training-time LoRA wrapper around a frozen `nn.Linear` preserving exact merge parity.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L51` | `5` | `(base, rank, alpha) -> None` | - |
| `forward` | **public** | `L66` | `1` | `(x) -> torch.Tensor` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `inferDownConvSkipSpec` | **public** | `L73` | `6` | `(model) -> tuple[int, int, tuple[int, int]]` | Derive exact `(inChannels, outChannels, (strideT, strideF))` directly from `backbone.downConv`. |
| `_centeredKernelForStride` | internal | `L90` | `3` | `(stride) -> tuple[int, int]` | - |
| `attachDownConvSkip` | **public** | `L94` | `6` | `(model, device, bias, kernelSize) -> nn.Conv2d` | Attach zero-initialized centered `Conv2d` residual skip `(9, 5)` (or explicit `kernelSize`) onto `model.backbone`. |
| `_attachLoraToBlock` | internal | `L114` | `8` | `(block, rank, alpha) -> None` | - |
| `_unfreezeModule` | internal | `L141` | `3` | `(mod) -> None` | - |
| `attachTranskunTrainableAdapter` | **public** | `L148` | `14` | `(model, *, loraRank, loraAlpha, loraLayerIndices, trainDownConvSkip, trainUpConvSkip, trainS...` | Freeze base Transkun weights and attach zero-init `downConvSkip` + LoRA on selected encoder layers. |
| `_collectModuleTensors` | internal | `L183` | `3` | `(mod, prefix, out) -> None` | - |
| `extractTranskunAdapterStateDict` | **public** | `L190` | `13` | `(model, *, s0Temperature, s0Bias) -> dict[str, torch.Tensor]` | Extract compact `fp32` CPU adapter state dict (`downConvSkip`, LoRA pairs, unfrozen heads, calibration). |
| `_loadAdapterPayload` | internal | `L227` | `8` | `(adapterPath, device) -> dict[str, Any]` | - |
| `_resolveLoraKeys` | internal | `L243` | `3` | `(pref, payload) -> tuple[str, str, str]` | - |
| `_extractLoraAlpha` | internal | `L251` | `4` | `(val, pref) -> float` | - |
| `_validateLoraMatrices` | internal | `L258` | `7` | `(pref, matA, matB, adapterPath) -> int` | - |
| `_mergeOneLoraPair` | internal | `L266` | `10` | `(pref, payload, modelState, adapterPath) -> tuple[set[str], str]` | - |
| `_applyCalScalarKey` | internal | `L286` | `6` | `(model, key, tensor, adapterPath) -> bool` | - |
| `_configureDownConvSkip` | internal | `L297` | `11` | `(model, payload, device, adapterPath) -> None` | - |
| `_copyDirectAdapterTensor` | internal | `L322` | `6` | `(k, tensor, modelState, loraTargets, adapterPath) -> None` | - |
| `applyTranskunAdapter` | **public** | `L334` | `9` | `(model, adapterPath, device, payload) -> None` | Fail-loud Transkun adapter loader supporting `backbone.downConvSkip`, LoRA (Linear/Parameter), direct deltas & calibration. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [19. Phase-Invariant CQT & Supervised NMF](19-Phase-Invariant-CQT-And-Supervised-NMF.md) | Next: [21. Piano Hand Splitter (Viterbi DP)](21-Piano-Hand-Splitter-Viterbi-DP.md)
