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
- **Graphify Community Membership**: `Community 22`, `Community 27`, `Community 31`, `Community 53`, `Community 102`, `Community 104`, `Community 118`, `Community 130`, `Community 154`, `Community 175`, `Community 202`
- **Live AST Footprint**: `189` Graphify symbol nodes, `967` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_coupled_TranskunCacheBridge_py["TranskunCacheBridge.py (24)"]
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
  OW_engine_neural_transkun_Layers_ablation_py --> OW_engine_neural_transkun_Util_py
  UP_engine_coupled_TranskunCacheBridge_py --> OW_engine_neural_transkun_Util_py
  OW_engine_neural_transkun_transcribe_py --> OW_engine_neural_transkun_Util_py
  OW_engine_neural_transkun_Evaluation_py --> OW_engine_neural_transkun___init___py
  OW_engine_neural_transkun_ModelTransformer_py --> OW_engine_neural_transkun___init___py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/coupled/TranskunCacheBridge.py` | `24` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |

### Downstream Dependencies & Callees (`engine/`)

- **Leaf foundation module**: depends only on Python stdlib / scientific libraries (`numpy`, `scipy`, `librosa`, `pydantic`).

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_semicrf_hardening.py` | `28` |
| `tests/test_transkun_data_unit.py` | `23` |
| `tests/test_transkun_model_unit.py` | `19` |
| `tests/test_s14a_oracle_gap_and_transkun_fixes.py` | `16` |
| `tests/test_transkun_layers_unit.py` | `16` |
| `tests/test_gate0_transkun_semicrf_parity.py` | `12` |
| `tests/test_t5a_transkun_adapter_preflight.py` | `12` |
| `tests/test_wave2_t2_t3_t5a_bugfixes.py` | `7` |
| `tests/test_transkun_cache_bridge_unit.py` | `6` |
| `tests/test_s04_statetensor_transkun_rob.py` | `3` |
| `tests/test_s08_t5_stitching_r8.py` | `3` |
| `tests/test_s09_5a_forensic_repairs.py` | `3` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/neural/transkun/CRF/NeuralSemiCRFInterval.py` | `engine.neural.transkun.CRF.NeuralSemiCRFInterval` | `433` | `12` | `C27` | `177` | `0` | `2` | `6` / `8` |
| `engine/neural/transkun/CRF/__init__.py` | `engine.neural.transkun.CRF` | `1` | `0` | `C53` | `3` | `0` | `0` | `0` / `0` |
| `engine/neural/transkun/Data.py` | `engine.neural.transkun.Data` | `874` | `13` | `C102` | `282` | `0` | `6` | `20` / `2` |
| `engine/neural/transkun/Evaluation.py` | `engine.neural.transkun.Evaluation` | `348` | `26` | `C53` | `54` | `0` | `0` | `11` / `1` |
| `engine/neural/transkun/LayersTransformer.py` | `engine.neural.transkun.LayersTransformer` | `473` | `10` | `C31` | `128` | `0` | `9` | `0` / `1` |
| `engine/neural/transkun/Layers_ablation.py` | `engine.neural.transkun.Layers_ablation` | `242` | `6` | `C118` | `47` | `0` | `4` | `0` / `0` |
| `engine/neural/transkun/ModelTransformer.py` | `engine.neural.transkun.ModelTransformer` | `550` | `15` | `C53` | `146` | `2` | `2` | `0` / `8` |
| `engine/neural/transkun/SyncBN.py` | `engine.neural.transkun.SyncBN` | `164` | `12` | `C154` | `39` | `0` | `5` | `0` / `0` |
| `engine/neural/transkun/Util.py` | `engine.neural.transkun.Util` | `178` | `4` | `C175` | `74` | `0` | `3` | `5` / `0` |
| `engine/neural/transkun/__init__.py` | `engine.neural.transkun` | `0` | `0` | `C53` | `2` | `0` | `0` | `0` / `0` |
| `engine/neural/transkun/pretrained/__init__.py` | `engine.neural.transkun.pretrained` | `0` | `0` | `C104` | `0` | `0` | `0` | `0` / `0` |
| `engine/neural/transkun/transcribe.py` | `engine.neural.transkun.transcribe` | `95` | `3` | `C102` | `15` | `0` | `0` | `2` / `0` |

### `engine/neural/transkun/CRF/NeuralSemiCRFInterval.py`

#### Classes & Complete Data Contracts

##### `ComputeLogZFasterGrad(torch.autograd.Function)` (`L315`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `forward` | **public** | `L318` | `1` | `(ctx, score, noiseScore) -> Any` | - |
| `backward` | **public** | `L325` | `3` | `(ctx, grad_output) -> Any` | - |

##### `NeuralSemiCRFInterval` (`L391`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L392` | `1` | `(score, noiseScore) -> Any` | Output layer for multiple tracks of non-overlapping intervals. |
| `decode` | **public** | `L402` | `10` | `(forcedStartPos, forward) -> Any` | - |
| `evalPath` | **public** | `L421` | `1` | `(intervals) -> Any` | Compute the unnormalized path score. |
| `computeLogZ` | **public** | `L425` | `5` | `(noBackward) -> Any` | Compute log partition function; avoids backward tensor allocation under no_grad. |
| `logProb` | **public** | `L432` | `1` | `(intervals, noBackward) -> Any` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_validateShapes` | internal | `L12` | `7` | `(score, noiseScore) -> Tuple[int, int]` | - |
| `_validateForcedPos` | internal | `L24` | `7` | `(forcedStartPos, nBatch, lo, hi) -> Optional[List[int]]` | - |
| `_viterbiBackwardCore` | internal | `L37` | `12` | `(score, noiseScore, forcedStartPos) -> Any` | - |
| `viterbiBackward` | **public** | `L100` | `1` | `(score, noiseScore, forcedStartPos) -> Any` | - |
| `_viterbiCore` | internal | `L107` | `12` | `(score, noiseScore, forcedStartPos) -> Any` | - |
| `viterbi` | **public** | `L170` | `1` | `(score, noiseScore, forcedStartPos) -> Any` | - |
| `_computeLogZCore` | internal | `L177` | `4` | `(score, noiseScore) -> Any` | - |
| `computeLogZ` | **public** | `L205` | `1` | `(score, noiseScore) -> Any` | - |
| `_forwardBackwardOldCore` | internal | `L211` | `5` | `(score, noiseScore) -> Any` | - |
| `forward_backwardOld` | **public** | `L260` | `1` | `(score, noiseScore) -> Any` | - |
| `_forwardBackwardCore` | internal | `L266` | `4` | `(score, noiseScore) -> Any` | - |
| `forward_backward` | **public** | `L310` | `1` | `(score, noiseScore) -> Any` | - |
| `_validateTrackIntervals` | internal | `L335` | `12` | `(curList, T) -> None` | - |
| `evalPath` | **public** | `L356` | `12` | `(intervals, score, noiseScore) -> Any` | - |

### `engine/neural/transkun/CRF/__init__.py`

**Package Re-Exports**:

- From `.NeuralSemiCRFInterval`: `NeuralSemiCRFInterval`

### `engine/neural/transkun/Data.py`

#### Classes & Complete Data Contracts

##### `Note` (`L17`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L18` | `1` | `(start, end, pitch, velocity, hasOnset, hasOffset) -> Any` | - |
| `__repr__` | **public** | `L26` | `1` | `() -> Any` | - |

##### `DatasetMaestro` (`L361`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L362` | `3` | `(datasetPath, datasetAnnotationPicklePath) -> Any` | - |
| `__getstate__` | **public** | `L373` | `1` | `() -> Any` | - |
| `__setstate__` | **public** | `L376` | `1` | `(d) -> Any` | - |
| `getSample` | **public** | `L379` | `2` | `(idx, normalize) -> Any` | - |
| `getPath` | **public** | `L390` | `1` | `(idx) -> Any` | - |
| `fetchData` | **public** | `L394` | `11` | `(idx, begin, end, audioNormalize, notesStrictlyContained) -> Any` | - |
| `sampleSlice` | **public** | `L424` | `2` | `(durationInSecond, audioNormalize, notesStrictlyContained) -> Any` | - |

##### `AugmentatorPitchShiftOnly` (`L463`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L464` | `1` | `(sampleRate, pitchShiftRange, byPassProb) -> Any` | - |
| `__call__` | **public** | `L474` | `4` | `(x) -> Any` | - |

##### `Augmentator` (`L495`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L496` | `1` | `(sampleRate, pitchShiftRange, reverbRange, reverbRoomScale, reverbPreDelay, freqRange1,...` | - |
| `__call__` | **public** | `L527` | `11` | `(x) -> Any` | - |

##### `AugmentatorAudiomentations` (`L587`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L588` | `5` | `(sampleRate, pitchShiftRange, eqDBRange, snrRange, convIRFolder, noiseFolder) -> Any` | - |
| `__call__` | **public** | `L640` | `4` | `(x) -> Any` | - |

##### `DatasetMaestroIterator(torch.utils.data.Dataset)` (`L662`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L663` | `6` | `(dataset, hopSizeInSecond, chunkSizeInSecond, audioNormalize, notesStrictlyContained, d...` | - |
| `__len__` | **public** | `L715` | `1` | `() -> Any` | - |
| `__getitem__` | **public** | `L718` | `4` | `(idx) -> Any` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `parseControlChangeSwitch` | **public** | `L29` | `11` | `(ccSeq, controlNumber, onThreshold, endT) -> Any` | - |
| `parseEventAll` | **public** | `L61` | `13` | `(notesList, ccList, supportedCC, extendSustainPedal, pedal_ext_offset) -> Any` | - |
| `extendPedal` | **public** | `L111` | `11` | `(note_events, pedal_events) -> Any` | - |
| `resolveOverlapping` | **public** | `L155` | `6` | `(note_events) -> Any` | - |
| `validateNotes` | **public** | `L175` | `5` | `(notes) -> Any` | - |
| `createIndexEvents` | **public** | `L188` | `3` | `(eventList) -> Any` | - |
| `querySingleInterval` | **public** | `L199` | `1` | `(start, end, index) -> Any` | - |
| `_normalizePcmArray` | internal | `L208` | `3` | `(arr) -> np.ndarray` | - |
| `createDataset` | **public** | `L217` | `3` | `(datasetPath, extendPedal) -> Any` | - |
| `parseMIDIFile` | **public** | `L239` | `2` | `(midiPath, extendSustainPedal, pedal_ext_offset) -> Any` | - |
| `_loadMaestroEntries` | internal | `L259` | `3` | `(datasetPath, entries, extendSustainPedal) -> Any` | - |
| `createDatasetMaestro` | **public** | `L283` | `1` | `(datasetPath, datasetMetaJsonPath, extendSustainPedal) -> Any` | - |
| `createDatasetMaestroCSV` | **public** | `L289` | `1` | `(datasetPath, datasetMetaCSVPath, extendSustainPedal) -> Any` | - |
| `readAudioSlice` | **public** | `L295` | `13` | `(audioPath, begin, end, normalize, targetFs) -> Any` | - |
| `writeMidi` | **public** | `L340` | `3` | `(notes, resolution) -> Any` | - |
| `sampleFromRange` | **public** | `L444` | `3` | `(valRange, log, triangular) -> Any` | - |
| `collate_fn` | **public** | `L733` | `1` | `(batch) -> Any` | - |
| `collate_fn_batching` | **public** | `L736` | `8` | `(batch) -> Any` | - |
| `collate_fn_randmized_len` | **public** | `L752` | `5` | `(batch) -> Any` | - |
| `midiToKeyNumber` | **public** | `L777` | `1` | `(midiNumber) -> Any` | - |
| `prepareIntervalsNoQuantize` | **public** | `L782` | `6` | `(notes, targetPitch) -> Any` | - |
| `prepareIntervals` | **public** | `L809` | `12` | `(notes, hopSizeInSecond, targetPitch, maxFrameIdx) -> Any` | - |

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

##### `RMSNorm(nn.Module)` (`L9`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L10` | `2` | `(eps) -> Any` | - |
| `forward` | **public** | `L16` | `3` | `(x) -> Any` | - |

##### `TiedDropout(nn.Module)` (`L25`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L26` | `1` | `(dropoutProb, axis) -> Any` | - |
| `forward` | **public** | `L31` | `2` | `(x) -> Any` | - |

##### `LearnableSpatialPositionEmbedding(nn.Module)` (`L40`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L41` | `2` | `(embedSize, coordDim, gamma, dropoutProb) -> Any` | - |
| `_reset_parameters` | internal | `L57` | `1` | `() -> Any` | - |
| `forward` | **public** | `L61` | `2` | `(*coords) -> Any` | - |
| `forwardWithCoordVec` | **public** | `L70` | `1` | `(coord) -> Any` | - |

##### `ResBlock(nn.Module)` (`L77`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L78` | `1` | `(module, size, prenorm, dropoutProb) -> Any` | - |
| `forward` | **public** | `L85` | `1` | `(x, *args) -> Any` | - |

##### `SelfAttnWrapper(nn.Module)` (`L89`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L90` | `1` | `(module) -> Any` | - |
| `forward` | **public** | `L94` | `3` | `(x) -> Any` | - |

##### `MultiHeadAttentionKernel(nn.Module)` (`L108`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L109` | `5` | `(embed_dim, num_heads, dropout, k_dim, v_dim, fourierSize, kernel, hiddenFactor) -> Any` | - |
| `_reset_parameters` | internal | `L139` | `1` | `() -> Any` | - |
| `_effectiveWeight` | internal | `L144` | `3` | `(name) -> Any` | - |
| `forward` | **public** | `L151` | `4` | `(query, key, value) -> Any` | - |

##### `BasicBlock(nn.Module)` (`L185`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L186` | `6` | `(inputSize, num_heads, fourierSize, hiddenFactor, hiddenFactorAttn, approxKernels, enab...` | - |
| `forward` | **public** | `L234` | `10` | `(x, mem, crossAttn) -> Any` | - |

##### `ScaledInnerProductIntervalScorer(nn.Module)` (`L278`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L279` | `6` | `(size, expansionFactor, dropoutProb, withScoreEps, lengthScaling) -> Any` | - |
| `forward` | **public** | `L296` | `6` | `(ctx) -> Any` | - |

##### `Backbone(nn.Module)` (`L326`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L327` | `5` | `(inputSize, baseSize, posEmbedInitGamma, nHead, fourierSize, hiddenFactor, hiddenFactor...` | - |
| `_applyDownConvSkip` | internal | `L415` | `4` | `(downSkip, hIn, tDown, fDown) -> Any` | - |
| `forward` | **public** | `L428` | `6` | `(x, outputIndices) -> Any` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_makeFnnResBlock` | internal | `L172` | `1` | `(inputSize, fnnHiddenSize, dropoutProb) -> Any` | - |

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

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_MIN_NORM_STD` | `L14` | `0.001` |
| `_MIN_NOTE_DUR_SEC` | `L15` | `0.001` |

#### Classes & Complete Data Contracts

##### `ModelConfig` (`L18`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L19` | `1` | `() -> Any` | - |
| `__repr__` | **public** | `L47` | `1` | `() -> Any` | - |

##### `TransKun(torch.nn.Module)` (`L227`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L230` | `2` | `(conf) -> Any` | - |
| `getDevice` | **public** | `L290` | `2` | `() -> Any` | - |
| `processFramesBatch` | **public** | `L294` | `4` | `(framesBatch) -> Any` | - |
| `log_prob` | **public** | `L322` | `5` | `(xBatch, notesBatch, pedalMask) -> Any` | - |
| `computeStatsMIREVAL` | **public** | `L364` | `3` | `(xBatch, notesBatch) -> Any` | - |
| `computeStats` | **public** | `L379` | `15` | `(xBatch, notesBatch) -> Any` | - |
| `fetchIntervalFeaturesBatch` | **public** | `L426` | `6` | `(ctxBatch, intervalsBatch) -> Any` | - |
| `transcribeFrames` | **public** | `L449` | `14` | `(framesBatch, forcedStartPos, velocityCriteron, onsetBound, lastFrameIdx) -> Any` | - |
| `transcribe` | **public** | `L493` | `13` | `(x, stepInSecond, segmentSizeInSecond, discardSecondHalf, mergeIncompleteEvent) -> Any` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_decodeVelocityFromProbs` | internal | `L54` | `5` | `(pVelocity, velocityCriteron, device) -> torch.Tensor` | - |
| `_prepareBatchIntervals` | internal | `L71` | `10` | `(notesBatch, hopSec, targetMIDIPitch, maxFrameIdx) -> Any` | - |
| `_applyPedalMask` | internal | `L83` | `8` | `(logProb, targetMIDIPitch, pedalMask) -> torch.Tensor` | - |
| `_stitchPedalEvent` | internal | `L97` | `9` | `(e, eventsList, fromPrevSeg) -> bool` | - |
| `_stitchNoteEvent` | internal | `L120` | `10` | `(e, eventsList, fromPrevSeg) -> bool` | - |
| `_mergeSegmentEvents` | internal | `L146` | `9` | `(curEvents, beginTime, origDurationSec, segIdx, mergeIncompleteEvent, eventsByType, lastSegB...` | - |
| `_buildNotesFromDecoded` | internal | `L180` | `10` | `(intervalsBatch, targetMIDIPitch, velList, ofValList, ofPresList, frameDur, lastFrameIdx) ->...` | - |
| `_resolveTranscribeWindow` | internal | `L219` | `6` | `(stepInSecond, segmentSizeInSecond, defaultStep, defaultSeg) -> tuple[float, float]` | - |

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
