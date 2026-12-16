# 57. Vendored Transkun V2 Architecture & Semi-CRF Core

> In-repo **Transkun V2** PyTorch Transformer + Neural Semi-CRF source tree (`engine/neural/transkun/`) owned directly by SaveMyMusic for **3-Way Fused Bus** control without external `site-packages` coupling.

## Provenance, Weights & State-Dict Lock

SaveMyMusic vendors the lean runtime core of **Transkun v2.0.1** (MIT License, Copyright Yujia Yan; `engine/neural/transkun/LICENSE` & `PROVENANCE.md`) directly inside `engine/neural/transkun/`:

- **Zero External Package Dependency**: `engine/spectral/NeuralPiano.py` loads `engine.neural.transkun.ModelTransformer.TransKun` directly via `engine/neural/transkun/pretrained/2.0.conf`.
- **Gitignored Weights**: The `56.4 MB` binary checkpoint `2.0.pt` stays strictly gitignored at `data/models/transkun/2.0.pt` (with automatic fallback to `.venv` if present).
- **Exact `state_dict` Preservation**: PyTorch `nn.Module` attribute names (`encoder`, `crf`, `velocityPredictor`, etc.) are intentionally preserved verbatim so `2.0.pt` loads with **100% tensor key parity** while giving SaveMyMusic full white-box access to internal logits and Semi-CRF scoring.

```mermaid
flowchart LR
  Audio["44.1 kHz Mono PCM"] --> Mel["229-Mel Filterbank + Overlap Segments (16s / hop 8s)"]
  Mel --> FT["6x Frequency-Time Transformer Attention (LayersTransformer.py)"]
  FT --> Scorer["Inner-Product Pairwise Interval Scorer (ModelTransformer.py)"]
  Scorer --> CRF["NeuralSemiCRFInterval Viterbi Decoding (CRF/NeuralSemiCRFInterval.py)"]
  CRF --> Out["88-Key Notes + Sustain/Una-Corda Pedals -> NeuralPiano.py"]
```

## Mathematical Formulations & In-Repo Transkun V2 Semi-CRF Internals

`engine/neural/transkun/` owns the complete **Transkun V2 Transformer + Neural Semi-CRF** architecture directly inside SaveMyMusic (`ModelTransformer.py`, `LayersTransformer.py`, `CRF/NeuralSemiCRFInterval.py`). For audio `x` at `fs = 44100 Hz` (`windowSize = 4096`, `hopSize = 1024`, `n_mels = 229`, `6` frequency-time attention layers, `nHead = 8`), the inner-product interval scorer computes pairwise segment potentials `S(i, j, k)` over start frame `i`, end frame `j`, and key `k in {1, ..., 88}`:

$$
S(i, j, k) = \big\langle \mathbf{q}_{\text{start}}(i, k),\; \mathbf{k}_{\text{end}}(j, k) \big\rangle + b_{\text{dur}}(j - i, k)
$$

- **Exact Neural Semi-CRF Forward-Backward & Viterbi Path Decoding (`NeuralSemiCRFInterval.py`)**: Over all valid non-overlapping note/rest interval partitions `y` of sequence length `T`, the **log-partition function** `log Z(x)` and **optimal decoded sequence** `y*` satisfy:

$$
\log Z(x) = \log \sum_{y \in \mathcal{Y}(T)} \exp\!\left( \sum_{(s, e, c) \in y} \big[ S(s, e, c) + A(c_{\text{prev}} \to c) \big] \right), \qquad y^* = \arg\max_{y \in \mathcal{Y}(T)} \Phi_{\text{SemiCRF}}(y \mid x)
$$

- **State-Dict Parity & Gate-0 `NO-GO` Invariants (`S02`)**: All PyTorch `nn.Module` attribute names in `engine/neural/transkun/` stay verbatim so gitignored `data/models/transkun/2.0.pt` loads with **100% parameter alignment** (`targetMIDIPitch = [-64, -67, 21..108]`, `90` tracks). Verified by `tests/test_gate0_transkun_semicrf_parity.py` (`Delta S = 0` bit-exact `0.00e+00` diff vs `TransKun.transcribe()`, bit-exact dirty-symbol `viterbiBackward` slicing, zero-NaN `forward_backwardOld` with `0.0` upper triangle). Following Gate-0 `NO-GO` (see [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md)), Transkun V2 runs as **1× `First End Read`** (`backbone.useGradientCheckpoint = False`, `P_onset(±1)` + `T5` fusion + `8s` stitching).

## Graphify Tree Observability

- **Architectural Layer**: **Vendored Neural: Transkun V2 Semi-CRF**
- **Owned Tree Nodes**: `12` module(s) (`NeuralSemiCRFInterval.py, __init__.py, Data.py, Evaluation.py, LayersTransformer.py, Layers_ablation.py, ModelTransformer.py, SyncBN.py, Util.py, __init__.py, __init__.py, transcribe.py`)
- **Graphify Community Membership**: `Community 17`, `Community 27`, `Community 35`, `Community 68`, `Community 74`, `Community 81`, `Community 88`, `Community 93`, `Community 104`, `Community 117`, `Community 125`, `Community 126`, `Community 127`, `Community 128`, `Community 131`
- **Live AST Footprint**: `170` Graphify symbol nodes, `684` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_coupled_TranskunCacheBridge_py["TranskunCacheBridge.py (19)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_neural_transkun_CRF_NeuralSemiCRFInterval_py["NeuralSemiCRFInterval.py"]
    OW_engine_neural_transkun_CRF___init___py["__init__.py"]
    OW_engine_neural_transkun_Data_py["Data.py"]
    OW_engine_neural_transkun_Evaluation_py["Evaluation.py"]
    OW_engine_neural_transkun_LayersTransformer_py["LayersTransformer.py"]
    OW_engine_neural_transkun_Layers_ablation_py["Layers_ablation.py"]
    OW_engine_neural_transkun_ModelTransformer_py["ModelTransformer.py"]
    OW_engine_neural_transkun_SyncBN_py["SyncBN.py"]
    OW_engine_neural_transkun_Util_py["Util.py"]
    OW_engine_neural_transkun___init___py["__init__.py"]
    OW_engine_neural_transkun_pretrained___init___py["__init__.py"]
    OW_engine_neural_transkun_transcribe_py["transcribe.py"]
  end
  UP_engine_coupled_TranskunCacheBridge_py --> OW_engine_neural_transkun_CRF_NeuralSemiCRFInterval_py
  OW_engine_neural_transkun_CRF___init___py --> OW_engine_neural_transkun_CRF_NeuralSemiCRFInterval_py
  OW_engine_neural_transkun_ModelTransformer_py --> OW_engine_neural_transkun_CRF___init___py
  UP_engine_coupled_TranskunCacheBridge_py --> OW_engine_neural_transkun_Data_py
  OW_engine_neural_transkun_ModelTransformer_py --> OW_engine_neural_transkun_Data_py
  OW_engine_neural_transkun_transcribe_py --> OW_engine_neural_transkun_Data_py
  OW_engine_neural_transkun_Evaluation_py --> OW_engine_neural_transkun_Data_py
  OW_engine_neural_transkun_ModelTransformer_py --> OW_engine_neural_transkun_Evaluation_py
  OW_engine_neural_transkun_ModelTransformer_py --> OW_engine_neural_transkun_LayersTransformer_py
  OW_engine_neural_transkun_ModelTransformer_py --> OW_engine_neural_transkun_Layers_ablation_py
  OW_engine_neural_transkun_Layers_ablation_py --> OW_engine_neural_transkun_SyncBN_py
  OW_engine_neural_transkun_ModelTransformer_py --> OW_engine_neural_transkun_Util_py
  OW_engine_neural_transkun_LayersTransformer_py --> OW_engine_neural_transkun_Util_py
  OW_engine_neural_transkun_Layers_ablation_py --> OW_engine_neural_transkun_Util_py
  UP_engine_coupled_TranskunCacheBridge_py --> OW_engine_neural_transkun_Util_py
  OW_engine_neural_transkun_transcribe_py --> OW_engine_neural_transkun_Util_py
  OW_engine_neural_transkun_Evaluation_py --> OW_engine_neural_transkun___init___py
  OW_engine_neural_transkun_ModelTransformer_py --> OW_engine_neural_transkun___init___py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/coupled/TranskunCacheBridge.py` | `19` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Downstream Dependencies & Callees (`engine/`)

- **Leaf foundation module**: depends only on Python stdlib / scientific libraries (`numpy`, `scipy`, `librosa`, `pydantic`).

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `14` |
| `tests/test_gate0_transkun_semicrf_parity.py` | `8` |
| `tests/test_s04_statetensor_transkun_rob.py` | `3` |
| `tests/test_s08_t5_stitching_r8.py` | `3` |
| `tests/test_s09_5a_forensic_repairs.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/neural/transkun/CRF/NeuralSemiCRFInterval.py` | `engine.neural.transkun.CRF.NeuralSemiCRFInterval` | `626` | `9` | `C17` | `92` | `0` | `2` | `7` / `0` |
| `engine/neural/transkun/CRF/__init__.py` | `engine.neural.transkun.CRF` | `1` | `0` | `C17` | `3` | `0` | `0` | `0` / `0` |
| `engine/neural/transkun/Data.py` | `engine.neural.transkun.Data` | `1108` | `11` | `C68` | `205` | `0` | `6` | `20` / `0` |
| `engine/neural/transkun/Evaluation.py` | `engine.neural.transkun.Evaluation` | `348` | `26` | `C88` | `51` | `0` | `0` | `11` / `1` |
| `engine/neural/transkun/LayersTransformer.py` | `engine.neural.transkun.LayersTransformer` | `897` | `9` | `C125` | `93` | `0` | `9` | `0` / `0` |
| `engine/neural/transkun/Layers_ablation.py` | `engine.neural.transkun.Layers_ablation` | `242` | `6` | `C27` | `47` | `0` | `4` | `0` / `0` |
| `engine/neural/transkun/ModelTransformer.py` | `engine.neural.transkun.ModelTransformer` | `938` | `30` | `C127` | `73` | `0` | `2` | `0` / `0` |
| `engine/neural/transkun/SyncBN.py` | `engine.neural.transkun.SyncBN` | `164` | `12` | `C81` | `39` | `0` | `5` | `0` / `0` |
| `engine/neural/transkun/Util.py` | `engine.neural.transkun.Util` | `178` | `4` | `C126` | `64` | `0` | `3` | `5` / `0` |
| `engine/neural/transkun/__init__.py` | `engine.neural.transkun` | `0` | `0` | `C88` | `2` | `0` | `0` | `0` / `0` |
| `engine/neural/transkun/pretrained/__init__.py` | `engine.neural.transkun.pretrained` | `0` | `0` | `C104` | `0` | `0` | `0` | `0` / `0` |
| `engine/neural/transkun/transcribe.py` | `engine.neural.transkun.transcribe` | `95` | `3` | `C93` | `15` | `0` | `0` | `2` / `0` |

### `engine/neural/transkun/CRF/NeuralSemiCRFInterval.py`

#### Classes & Complete Data Contracts

##### `ComputeLogZFasterGrad(torch.autograd.Function)` (`L463`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `forward` | **public** | `L466` | `1` | `(ctx, score, noiseScore) -> Any` | - |
| `backward` | **public** | `L473` | `1` | `(ctx, grad_output) -> Any` | - |

##### `NeuralSemiCRFInterval` (`L557`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L558` | `1` | `(score, noiseScore) -> Any` | The output layer for multiple tracks of non-overlapping intervals arguments: |
| `decode` | **public** | `L571` | `2` | `(forcedStartPos, forward) -> Any` | - |
| `evalPath` | **public** | `L578` | `1` | `(intervals) -> Any` | compute the unnormalized score |
| `computeLogZ` | **public** | `L584` | `2` | `(noBackward) -> Any` | compute the log normalization factor |
| `logProb` | **public** | `L591` | `1` | `(intervals, noBackward) -> Any` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `viterbiBackward` | **public** | `L13` | `8` | `(score, noiseScore, forcedStartPos) -> Any` | - |
| `viterbi` | **public** | `L107` | `8` | `(score, noiseScore, forcedStartPos) -> Any` | - |
| `computeLogZ` | **public** | `L207` | `2` | `(score, noiseScore) -> Any` | - |
| `forward_backwardOld` | **public** | `L250` | `3` | `(score, noiseScore) -> Any` | - |
| `forward_backward` | **public** | `L377` | `2` | `(score, noiseScore) -> Any` | - |
| `evalPathSlow` | **public** | `L483` | `3` | `(intervals, score, noiseScore) -> Any` | - |
| `evalPath` | **public** | `L512` | `9` | `(intervals, score, noiseScore) -> Any` | - |

### `engine/neural/transkun/CRF/__init__.py`

**Package Re-Exports**:

- From `.NeuralSemiCRFInterval`: `NeuralSemiCRFInterval`

### `engine/neural/transkun/Data.py`

#### Classes & Complete Data Contracts

##### `Note` (`L20`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L21` | `1` | `(start, end, pitch, velocity, hasOnset, hasOffset) -> Any` | - |
| `__repr__` | **public** | `L29` | `1` | `() -> Any` | - |

##### `DatasetMaestro` (`L448`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L449` | `3` | `(datasetPath, datasetAnnotationPicklePath) -> Any` | - |
| `__getstate__` | **public** | `L475` | `1` | `() -> Any` | - |
| `__setstate__` | **public** | `L478` | `1` | `(d) -> Any` | - |
| `getSample` | **public** | `L483` | `2` | `(idx, normalize) -> Any` | - |
| `getPath` | **public** | `L505` | `1` | `(idx) -> Any` | - |
| `fetchData` | **public** | `L519` | `9` | `(idx, begin, end, audioNormalize, notesStrictlyContained) -> Any` | - |
| `sampleSlice` | **public** | `L568` | `2` | `(durationInSecond, audioNormalize, notesStrictlyContained) -> Any` | - |

##### `AugmentatorPitchShiftOnly` (`L607`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L608` | `1` | `(sampleRate, pitchShiftRange, byPassProb) -> Any` | - |
| `__call__` | **public** | `L618` | `4` | `(x) -> Any` | - |

##### `Augmentator` (`L643`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L644` | `1` | `(sampleRate, pitchShiftRange, reverbRange, reverbRoomScale, reverbPreDelay, freqRange1,...` | - |
| `__call__` | **public** | `L675` | `11` | `(x) -> Any` | - |

##### `AugmentatorAudiomentations` (`L739`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L740` | `3` | `(sampleRate, pitchShiftRange, eqDBRange, snrRange, convIRFolder, noiseFolder) -> Any` | - |
| `__call__` | **public** | `L796` | `3` | `(x) -> Any` | - |

##### `DatasetMaestroIterator(torch.utils.data.Dataset)` (`L837`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L838` | `6` | `(dataset, hopSizeInSecond, chunkSizeInSecond, audioNormalize, notesStrictlyContained, d...` | - |
| `__len__` | **public** | `L890` | `1` | `() -> Any` | - |
| `__getitem__` | **public** | `L893` | `3` | `(idx) -> Any` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `parseControlChangeSwitch` | **public** | `L32` | `9` | `(ccSeq, controlNumber, onThreshold, endT) -> Any` | - |
| `parseEventAll` | **public** | `L76` | `8` | `(notesList, ccList, supportedCC, extendSustainPedal, pedal_ext_offset) -> Any` | - |
| `extendPedal` | **public** | `L130` | `7` | `(note_events, pedal_events) -> Any` | - |
| `resolveOverlapping` | **public** | `L170` | `9` | `(note_events) -> Any` | - |
| `validateNotes` | **public** | `L218` | `3` | `(notes) -> Any` | - |
| `createIndexEvents` | **public** | `L231` | `3` | `(eventList) -> Any` | - |
| `querySingleInterval` | **public** | `L242` | `1` | `(start, end, index) -> Any` | - |
| `createDataset` | **public** | `L251` | `2` | `(datasetPath, extendPedal) -> Any` | - |
| `parseMIDIFile` | **public** | `L296` | `1` | `(midiPath, extendSustainPedal, pedal_ext_offset) -> Any` | - |
| `createDatasetMaestro` | **public** | `L307` | `3` | `(datasetPath, datasetMetaJsonPath, extendSustainPedal) -> Any` | - |
| `createDatasetMaestroCSV` | **public** | `L343` | `3` | `(datasetPath, datasetMetaCSVPath, extendSustainPedal) -> Any` | - |
| `readAudioSlice` | **public** | `L380` | `9` | `(audioPath, begin, end, normalize, targetFs) -> Any` | - |
| `writeMidi` | **public** | `L418` | `3` | `(notes, resolution) -> Any` | - |
| `sampleFromRange` | **public** | `L588` | `3` | `(valRange, log, triangular) -> Any` | - |
| `collate_fn` | **public** | `L920` | `1` | `(batch) -> Any` | - |
| `collate_fn_batching` | **public** | `L923` | `6` | `(batch) -> Any` | - |
| `collate_fn_randmized_len` | **public** | `L941` | `4` | `(batch) -> Any` | - |
| `midiToKeyNumber` | **public** | `L963` | `1` | `(midiNumber) -> Any` | - |
| `prepareIntervalsNoQuantize` | **public** | `L968` | `4` | `(notes, targetPitch) -> Any` | - |
| `prepareIntervals` | **public** | `L1022` | `9` | `(notes, hopSizeInSecond, targetPitch, maxFrameIdx) -> Any` | - |

### `engine/neural/transkun/Evaluation.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_listOfListToTuple` | internal | `L7` | `2` | `(nested_list) -> Any` | - |
| `compareBracket` | **public** | `L10` | `1` | `(intervalEst, intervalGT) -> Any` | - |
| `intersectTwoInterval` | **public** | `L21` | `1` | `(intervalA, intervalB) -> Any` | - |
| `findIntersectListOfIntervals` | **public** | `L26` | `7` | `(listA, listB) -> Any` | - |
| `computeIntervalLengthSum` | **public** | `L50` | `5` | `(intervals, countZero) -> Any` | - |
| `compareFramewise` | **public** | `L67` | `1` | `(intervalEst, intervalGT, countZero) -> Any` | - |
| `midi_to_freq` | **public** | `L79` | `2` | `(midi) -> Any` | - |
| `getSpan` | **public** | `L86` | `2` | `(eventList) -> Any` | - |
| `computeFrameScore` | **public** | `L91` | `2` | `(estimated, gt, eventTypes) -> Any` | - |
| `compareMatchedDeviations` | **public** | `L132` | `2` | `(estimated, gt, splitPedal) -> Any` | - |
| `compareTranscription` | **public** | `L160` | `6` | `(estimated, gt, splitPedal, computeDeviations, **kwargs) -> Any` | - |
| `prepareDataForEvaluation` | **public** | `L296` | `26` | `(notes, ccList, splitPedal) -> Any` | - |

### `engine/neural/transkun/LayersTransformer.py`

#### Classes & Complete Data Contracts

##### `RMSNorm(nn.Module)` (`L12`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L13` | `1` | `(eps) -> Any` | - |
| `forward` | **public** | `L17` | `1` | `(x) -> Any` | - |

##### `TiedDropout(nn.Module)` (`L22`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L23` | `1` | `(dropoutProb, axis) -> Any` | - |
| `forward` | **public** | `L28` | `2` | `(x) -> Any` | - |

##### `LearnableSpatialPositionEmbedding(nn.Module)` (`L40`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L41` | `1` | `(embedSize, coordDim, gamma, dropoutProb) -> Any` | - |
| `_reset_parameters` | internal | `L58` | `1` | `() -> Any` | - |
| `forward` | **public** | `L66` | `1` | `(*coords) -> Any` | - |
| `forwardWithCoordVec` | **public** | `L78` | `1` | `(coord) -> Any` | - |

##### `ResBlock(nn.Module)` (`L88`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L89` | `1` | `(module, size, prenorm, dropoutProb) -> Any` | - |
| `forward` | **public** | `L98` | `1` | `(x, *args) -> Any` | - |

##### `SelfAttnWrapper(nn.Module)` (`L101`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L102` | `1` | `(module) -> Any` | - |
| `forward` | **public** | `L106` | `1` | `(x) -> Any` | - |

##### `MultiHeadAttentionKernel(nn.Module)` (`L119`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L120` | `4` | `(embed_dim, num_heads, dropout, k_dim, v_dim, fourierSize, kernel, hiddenFactor) -> Any` | - |
| `_reset_parameters` | internal | `L157` | `1` | `() -> Any` | - |
| `forward` | **public** | `L162` | `4` | `(query, key, value) -> Any` | - |

##### `BasicBlock(nn.Module)` (`L193`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L194` | `6` | `(inputSize, num_heads, fourierSize, hiddenFactor, hiddenFactorAttn, approxKernels, enab...` | - |
| `forward` | **public** | `L306` | `9` | `(x, mem, crossAttn) -> Any` | - |

##### `ScaledInnerProductIntervalScorer(nn.Module)` (`L381`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L382` | `2` | `(size, expansionFactor, dropoutProb, withScoreEps, lengthScaling) -> Any` | - |
| `forward` | **public** | `L403` | `4` | `(ctx) -> Any` | - |

##### `Backbone(nn.Module)` (`L444`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L445` | `4` | `(inputSize, baseSize, posEmbedInitGamma, nHead, fourierSize, hiddenFactor, hiddenFactor...` | - |
| `forward` | **public** | `L570` | `7` | `(x, outputIndices) -> Any` | - |

### `engine/neural/transkun/Layers_ablation.py`

#### Classes & Complete Data Contracts

##### `ConvBlock_ablation(nn.Module)` (`L11`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L12` | `5` | `(inputSize, outputSize, hiddenSize, kernelSize, stride, dropoutProb) -> Any` | - |
| `forward` | **public** | `L57` | `1` | `(x) -> Any` | - |

##### `SimpleRNN(nn.Module)` (`L73`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L75` | `1` | `(inputSize, hiddenSize, outputSize, nLayers, dropoutProb) -> Any` | - |
| `forward` | **public** | `L82` | `2` | `(x) -> Any` | - |

##### `ScoreMatrixPostProcessor(nn.Module)` (`L94`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L95` | `1` | `(nTarget, nHidden, dropoutProb) -> Any` | - |
| `forward` | **public** | `L106` | `2` | `(S) -> Any` | - |

##### `PairwiseFeatureBatch(nn.Module)` (`L116`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L117` | `3` | `(inputSize, outputSize, dropoutProb, lengthScaling, postConv, disableUnitary, hiddenSiz...` | - |
| `computeChunk` | **public** | `L159` | `1` | `(x, x_cum, x_sqr_cum, x_cube_cum, idxA, idxB) -> Any` | - |
| `computeSkipScore` | **public** | `L181` | `1` | `(x) -> Any` | - |
| `forward` | **public** | `L188` | `6` | `(x, nBlock) -> Any` | - |

### `engine/neural/transkun/ModelTransformer.py`

#### Classes & Complete Data Contracts

##### `ModelConfig` (`L17`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L18` | `1` | `() -> Any` | - |
| `__repr__` | **public** | `L63` | `1` | `() -> Any` | - |

##### `TransKun(torch.nn.Module)` (`L69`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L71` | `2` | `(conf) -> Any` | - |
| `getDevice` | **public** | `L146` | `1` | `() -> Any` | - |
| `processFramesBatch` | **public** | `L151` | `2` | `(framesBatch) -> Any` | - |
| `log_prob` | **public** | `L228` | `9` | `(xBatch, notesBatch, pedalMask) -> Any` | - |
| `computeStatsMIREVAL` | **public** | `L346` | `2` | `(xBatch, notesBatch) -> Any` | - |
| `computeStats` | **public** | `L400` | `12` | `(xBatch, notesBatch) -> Any` | - |
| `fetchIntervalFeaturesBatch` | **public** | `L526` | `4` | `(ctxBatch, intervalsBatch) -> Any` | - |
| `transcribeFrames` | **public** | `L568` | `22` | `(framesBatch, forcedStartPos, velocityCriteron, onsetBound, lastFrameIdx) -> Any` | - |
| `transcribe` | **public** | `L760` | `30` | `(x, stepInSecond, segmentSizeInSecond, discardSecondHalf, mergeIncompleteEvent) -> Any` | - |

### `engine/neural/transkun/SyncBN.py`

#### Classes & Complete Data Contracts

##### `AllReduce_autograd_enabled(torch.autograd.Function)` (`L12`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `forward` | **public** | `L14` | `1` | `(ctx, input) -> Any` | - |
| `backward` | **public** | `L20` | `1` | `(ctx, grad_output) -> Any` | - |

##### `_SynchronizedBatchNorm(_BatchNorm)` (`L28`) — Synchronized BatchNorm align with pytorch 1.2 batchnorm syntax.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L42` | `1` | `(num_features, eps, momentum, affine, track_running_stats) -> Any` | - |
| `forward` | **public** | `L56` | `12` | `(inputs) -> Any` | - |

##### `SynchronizedBatchNorm1d(_SynchronizedBatchNorm)` (`L146`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_check_input_dim` | internal | `L147` | `3` | `(inputs) -> Any` | - |

##### `SynchronizedBatchNorm2d(_SynchronizedBatchNorm)` (`L153`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_check_input_dim` | internal | `L154` | `2` | `(inputs) -> Any` | - |

##### `SynchronizedBatchNorm3d(_SynchronizedBatchNorm)` (`L160`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_check_input_dim` | internal | `L161` | `2` | `(inputs) -> Any` | - |

### `engine/neural/transkun/Util.py`

#### Classes & Complete Data Contracts

##### `GaussianWindows(nn.Module)` (`L47`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L48` | `1` | `(n, nWin) -> Any` | - |
| `get` | **public** | `L62` | `1` | `() -> Any` | - |

##### `Spectrum(nn.Module)` (`L78`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L79` | `2` | `(windowSize, nExtraWins, log) -> Any` | - |
| `forward` | **public** | `L101` | `3` | `(frames) -> Any` | - |

##### `MelSpectrum(nn.Module)` (`L126`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L127` | `1` | `(windowSize, f_min, f_max, n_mels, fs, nExtraWins, log, eps, toMono) -> Any` | - |
| `forward` | **public** | `L151` | `4` | `(frames) -> Any` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `computeParamSize` | **public** | `L8` | `2` | `(module) -> Any` | - |
| `checkpointByPass` | **public** | `L15` | `1` | `(f, *args) -> Any` | - |
| `checkpointSequentialByPass` | **public** | `L18` | `1` | `(f, n, *args) -> Any` | - |
| `makeFrame` | **public** | `L21` | `2` | `(x, hopSize, windowSize, leftPaddingHalfFrame) -> Any` | - |
| `listToIdx` | **public** | `L173` | `3` | `(l) -> Any` | - |

### `engine/neural/transkun/__init__.py`

**Package Initializer**: Marks `engine.neural.transkun` as a clean Python subpackage with `0` side-effect imports.

### `engine/neural/transkun/pretrained/__init__.py`

**Package Initializer**: Marks `engine.neural.transkun.pretrained` as a clean Python subpackage with `0` side-effect imports.

### `engine/neural/transkun/transcribe.py`

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `readAudio` | **public** | `L10` | `2` | `(path, normalize) -> Any` | - |
| `main` | **public** | `L20` | `3` | `() -> Any` | - |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [56. Next-Phase Roadmap: 3-Way Transkun Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) | Next: [58. Vendored YourMT3+ MoE Architecture](58-Vendored-YourMT3-MoE-Architecture.md)
