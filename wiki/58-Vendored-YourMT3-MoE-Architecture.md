# 58. Vendored YourMT3+ MoE Architecture (`YPTF.MoE+Multi`)

> In-repo Lightning-free **YourMT3+ MoE** multi-instrument orchestral transcription stack (`engine/neural/yourmt3/`) plus SaveMyMusic's native `YourMT3Runner.py`, eliminating external `mt3_infer` dependency.

## Provenance, Weights & Native Runner

SaveMyMusic vendors the clean PyTorch-Lightning-free core of **YourMT3+** (Taegyun Kwon et al., `https://github.com/mimbres/yourmt3` & `https://huggingface.co/spaces/mimbres/YourMT3`, `LICENSE` & `PROVENANCE.md` preserved inside `engine/neural/yourmt3/`) paired with our native bridge `engine/neural/yourmt3/YourMT3Runner.py`:

- **Zero `mt3_infer` / `pytorch_lightning` Runtime Dependency**: `engine/spectral/NeuralOrchestra.py` loads `engine.neural.yourmt3.model.ymt3.YourMT3` directly through `loadYourmt3Native` (`YourMT3Runner.py`) and `lightning_shim.py`.
- **Gitignored Checkpoints (`b36_nops` & Gate 0-B Winner `b80_ps2`)**: Pretrained MoE checkpoints (`561.5 MB` `b36_nops/last.ckpt` and `759.0 MB` Gate 0-B winner `b80_ps2/model.ckpt`, `epoch = 284`, `step = 320,000`) stay strictly gitignored (stored on `D:\` for `b80_ps2`). `inference_loader.py` strips training-only `pitchshift.*` augmentation buffers (`8` keys in `b80_ps2`) prior to `model.load_state_dict(..., strict=True)`, guaranteeing **100% strict `655/655` inference weight parity**.
- **Exact `state_dict` Preservation**: PyTorch `nn.Module` submodules (`PerceiverTF`, `RoPE`, `MoE` 8-expert Top-2 feed-forward layers, `Multi-T5` 13-channel decoder) preserve verbatim checkpoint parameter names while unlocking direct orchestral logit & cross-attention intervention in future phases.

```mermaid
flowchart LR
  Audio["16 kHz Mono Audio"] --> Seg["Fixed input_frames Slicing (YourMT3Runner.py)"]
  Seg --> Enc["PerceiverTF + RoPE + Top-2 Sparse MoE (perceiver_mod.py, ff_layer.py)"]
  Enc --> Dec["13-Channel Multi-T5 Autoregressive Decoder (t5mod.py, ymt3.py)"]
  Dec --> Detok["TaskManager Detokenizer + Tie Merger (task_manager.py, event2note.py)"]
  Detok --> Out["Multi-Track GM Notes -> NeuralOrchestra.py"]
```

## Mathematical Formulations & In-Repo YourMT3+ (`YPTF.MoE+Multi`) Internals

`engine/neural/yourmt3/` owns the complete Lightning-free **YourMT3+ MoE** orchestral transcription stack (`model/ymt3.py`, `model/perceiver_mod.py`, `model/ff_layer.py`, `model/t5mod.py`, `model/RoPE/RoPE.py`, `utils/task_manager.py`, and native bridge `YourMT3Runner.py`). Audio resampled to `16 kHz` is sliced into fixed `input_frames` segments and encoded via **PerceiverTF latents** with **Rotary Position Embeddings (RoPE)** and **Top-2 Sparse Mixture-of-Experts (`N = 8` experts, `k = 2`)**:

$$
\text{MoE}(\mathbf{h}) = \sum_{e \in \operatorname{TopK}(G(\mathbf{h}),\, k=2)} \frac{\exp(G(\mathbf{h})_e)}{\sum_{j \in \operatorname{TopK}} \exp(G(\mathbf{h})_j)} \, E_e(\mathbf{h})
$$

- **Multi-Channel Autoregressive T5 Decoding (`mc13_full_plus_256`)**: Across `C = 13` parallel instrument decoding channels, the Multi-T5 decoder emits quantized **shift / program / pitch / tie tokens** `z_{c, t}` autoregressively:

$$
P(z_{c, 1:L} \mid \mathbf{H}_{\text{enc}}) = \prod_{t=1}^{L} \operatorname{softmax}\!\Big( W_{\text{LM}} \, \text{Dec}_c\big(z_{c, <t},\, \mathbf{H}_{\text{enc}}\big) \Big)_{z_{c,t}}
$$

- **Direct Orchestral Control Surface (`S05 / WP-N4`)**: `t5mod_helper.py` dynamically sizes channels from `encoder_hidden_states.shape[1]` (`L61`), applies calibrated `d_model**-0.5` (`512**-0.5`) scaling at `L85` & `L108` (`maxAbsDiff = 2.00e-05 < 1e-4` vs `YourMT3.forward()`), hooks `logit_processor` & `on_step_selected` at BOTH Step 0 and Step `t > 0`, and returns exact `tokenLogProb`. `ymt3.py` splits `encode_audio`, bit-exact channel-sliced `project_enc_raw`, and `decode_from_enc_hs` while keeping all `nn.Module` attributes 100% verbatim. `event2note.py` preserves EOF active notes and `> 10s` drones, and `YourMT3Runner.py` adds `preprocessWithStride` (`50%` solo stride) and `decodeDirect` (35-trained `MT3_FULL_PLUS` bypassing `gm_ext_plus` collapse).
- **Checkpoint Loading & CLI Purity (`S02`/`S03`)**: `inference_loader.py` strips training-only `pitchshift.*` augmentation buffers (`8` keys in Gate 0-B winner `b80_ps2`) prior to `model.load_state_dict(..., strict=True)` (`655/655` exact inference parameters) and routes all loader status logs strictly to `sys.stderr` to preserve clean `savemymusic recover` JSON stdout.

## Graphify Tree Observability

- **Architectural Layer**: **Vendored Neural: YourMT3+ MoE**
- **Owned Tree Nodes**: `38` module(s) (`__init__.py, YourMT3Runner.py, __init__.py, __init__.py, config.py, data_presets.py, task.py, vocabulary.py, inference_loader.py, RoPE.py, __init__.py, __init__.py, conformer_helper.py, conformer_mod.py, conv_block.py, ff_layer.py, lightning_shim.py, lm_head.py, ops.py, perceiver_helper.py, perceiver_mod.py, pitchshift_layer.py, positional_encoding.py, projection_layer.py, spectrogram.py, t5mod.py, t5mod_helper.py, ymt3.py, __init__.py, audio.py, event2note.py, event_codec.py, midi.py, note2event.py, note_event_dataclasses.py, task_manager.py, tokenizer.py, utils.py`)
- **Graphify Community Membership**: `Community 4`, `Community 11`, `Community 22`, `Community 44`, `Community 53`, `Community 57`, `Community 59`, `Community 60`, `Community 61`, `Community 62`, `Community 63`, `Community 64`, `Community 76`, `Community 80`, `Community 84`, `Community 87`, `Community 94`, `Community 103`, `Community 108`, `Community 109`, `Community 111`, `Community 126`, `Community 128`, `Community 134`, `Community 137`, `Community 148`, `Community 152`, `Community 159`, `Community 174`, `Community 175`, `Community 200`, `Community 203`
- **Live AST Footprint**: `432` Graphify symbol nodes, `2660` incident edges, **`0` circular imports**

### Directed Graphify Dependency Lineage

```mermaid
flowchart LR
  subgraph Upstream["Upstream Callers"]
    UP_engine_coupled_YourMT3CacheBridge_py["YourMT3CacheBridge.py (19)"]
    UP_engine_spectral_NeuralOrchestra_py["NeuralOrchestra.py (2)"]
  end
  subgraph Owned["This Wiki Page Scope"]
    OW_engine_neural___init___py["__init__.py"]
    OW_engine_neural_yourmt3_YourMT3Runner_py["YourMT3Runner.py"]
    OW_engine_neural_yourmt3___init___py["__init__.py"]
    OW_engine_neural_yourmt3_config___init___py["__init__.py"]
    OW_engine_neural_yourmt3_config_config_py["config.py"]
    OW_engine_neural_yourmt3_config_data_presets_py["data_presets.py"]
    OW_engine_neural_yourmt3_config_task_py["task.py"]
    OW_engine_neural_yourmt3_config_vocabulary_py["vocabulary.py"]
    OW_engine_neural_yourmt3_inference_loader_py["inference_loader.py"]
    OW_engine_neural_yourmt3_model_RoPE_RoPE_py["RoPE.py"]
    OW_engine_neural_yourmt3_model_RoPE___init___py["__init__.py"]
    OW_engine_neural_yourmt3_model___init___py["__init__.py"]
    OW_engine_neural_yourmt3_model_conformer_helper_py["conformer_helper.py"]
    OW_engine_neural_yourmt3_model_conformer_mod_py["conformer_mod.py"]
    OW_engine_neural_yourmt3_model_conv_block_py["conv_block.py"]
    OW_engine_neural_yourmt3_model_ff_layer_py["ff_layer.py"]
    OW_engine_neural_yourmt3_model_lightning_shim_py["lightning_shim.py"]
    OW_engine_neural_yourmt3_model_lm_head_py["lm_head.py"]
    OW_engine_neural_yourmt3_model_ops_py["ops.py"]
    OW_engine_neural_yourmt3_model_perceiver_helper_py["perceiver_helper.py"]
    OW_engine_neural_yourmt3_model_perceiver_mod_py["perceiver_mod.py"]
    OW_engine_neural_yourmt3_model_pitchshift_layer_py["pitchshift_layer.py"]
    OW_engine_neural_yourmt3_model_positional_encoding_py["positional_encoding.py"]
    OW_engine_neural_yourmt3_model_projection_layer_py["projection_layer.py"]
    OW_engine_neural_yourmt3_model_spectrogram_py["spectrogram.py"]
    OW_engine_neural_yourmt3_model_t5mod_py["t5mod.py"]
    OW_engine_neural_yourmt3_model_t5mod_helper_py["t5mod_helper.py"]
    OW_engine_neural_yourmt3_model_ymt3_py["ymt3.py"]
    OW_engine_neural_yourmt3_utils___init___py["__init__.py"]
    OW_engine_neural_yourmt3_utils_audio_py["audio.py"]
    OW_engine_neural_yourmt3_utils_event2note_py["event2note.py"]
    OW_engine_neural_yourmt3_utils_event_codec_py["event_codec.py"]
    OW_engine_neural_yourmt3_utils_midi_py["midi.py"]
    OW_engine_neural_yourmt3_utils_note2event_py["note2event.py"]
    OW_engine_neural_yourmt3_utils_note_event_dataclasses_py["note_event_dataclasses.py"]
    OW_engine_neural_yourmt3_utils_task_manager_py["task_manager.py"]
    OW_engine_neural_yourmt3_utils_tokenizer_py["tokenizer.py"]
    OW_engine_neural_yourmt3_utils_utils_py["utils.py"]
  end
  subgraph Downstream["Downstream Dependencies"]
    DN_engine_ingress_FFmpegLoader_py["FFmpegLoader.py (3)"]
  end
  UP_engine_coupled_YourMT3CacheBridge_py --> OW_engine_neural_yourmt3_YourMT3Runner_py
  UP_engine_spectral_NeuralOrchestra_py --> OW_engine_neural_yourmt3_YourMT3Runner_py
  OW_engine_neural_yourmt3_YourMT3Runner_py --> DN_engine_ingress_FFmpegLoader_py
  OW_engine_neural_yourmt3_model_ymt3_py --> OW_engine_neural_yourmt3_config_config_py
  OW_engine_neural_yourmt3_model_spectrogram_py --> OW_engine_neural_yourmt3_config_config_py
  OW_engine_neural_yourmt3_utils_task_manager_py --> OW_engine_neural_yourmt3_config_config_py
  OW_engine_neural_yourmt3_utils_utils_py --> OW_engine_neural_yourmt3_config_config_py
  OW_engine_neural_yourmt3_utils_task_manager_py --> OW_engine_neural_yourmt3_config_task_py
  OW_engine_neural_yourmt3_config_data_presets_py --> OW_engine_neural_yourmt3_config_vocabulary_py
  OW_engine_neural_yourmt3_config_task_py --> OW_engine_neural_yourmt3_config_vocabulary_py
  OW_engine_neural_yourmt3_utils_utils_py --> OW_engine_neural_yourmt3_config_vocabulary_py
  OW_engine_neural_yourmt3_YourMT3Runner_py --> OW_engine_neural_yourmt3_config_vocabulary_py
  OW_engine_neural_yourmt3_YourMT3Runner_py --> OW_engine_neural_yourmt3_inference_loader_py
  OW_engine_neural_yourmt3_model_positional_encoding_py --> OW_engine_neural_yourmt3_model_RoPE_RoPE_py
  OW_engine_neural_yourmt3_model_ymt3_py --> OW_engine_neural_yourmt3_model_conformer_helper_py
  OW_engine_neural_yourmt3_model_conformer_mod_py --> OW_engine_neural_yourmt3_model_conformer_helper_py
  OW_engine_neural_yourmt3_model_ymt3_py --> OW_engine_neural_yourmt3_model_conformer_mod_py
  OW_engine_neural_yourmt3_model_ymt3_py --> OW_engine_neural_yourmt3_model_conv_block_py
  OW_engine_neural_yourmt3_model_perceiver_mod_py --> OW_engine_neural_yourmt3_model_ff_layer_py
  OW_engine_neural_yourmt3_model_t5mod_py --> OW_engine_neural_yourmt3_model_ff_layer_py
  UP_engine_coupled_YourMT3CacheBridge_py --> OW_engine_neural_yourmt3_model_ff_layer_py
  OW_engine_neural_yourmt3_model_ymt3_py --> OW_engine_neural_yourmt3_model_lightning_shim_py
  OW_engine_neural_yourmt3_model_ymt3_py --> OW_engine_neural_yourmt3_model_lm_head_py
  OW_engine_neural_yourmt3_model_ff_layer_py --> OW_engine_neural_yourmt3_model_ops_py
  OW_engine_neural_yourmt3_model_perceiver_mod_py --> OW_engine_neural_yourmt3_model_ops_py
  OW_engine_neural_yourmt3_model_spectrogram_py --> OW_engine_neural_yourmt3_model_ops_py
  OW_engine_neural_yourmt3_model_projection_layer_py --> OW_engine_neural_yourmt3_model_ops_py
  OW_engine_neural_yourmt3_model_t5mod_py --> OW_engine_neural_yourmt3_model_ops_py
  OW_engine_neural_yourmt3_model_perceiver_mod_py --> OW_engine_neural_yourmt3_model_perceiver_helper_py
  OW_engine_neural_yourmt3_model_ymt3_py --> OW_engine_neural_yourmt3_model_perceiver_helper_py
  OW_engine_neural_yourmt3_model_ymt3_py --> OW_engine_neural_yourmt3_model_perceiver_mod_py
  OW_engine_neural_yourmt3_model_conformer_mod_py --> OW_engine_neural_yourmt3_model_positional_encoding_py
  OW_engine_neural_yourmt3_model_perceiver_mod_py --> OW_engine_neural_yourmt3_model_positional_encoding_py
  OW_engine_neural_yourmt3_model_t5mod_py --> OW_engine_neural_yourmt3_model_positional_encoding_py
  OW_engine_neural_yourmt3_model_ymt3_py --> OW_engine_neural_yourmt3_model_projection_layer_py
  OW_engine_neural_yourmt3_model_ymt3_py --> OW_engine_neural_yourmt3_model_spectrogram_py
  OW_engine_neural_yourmt3_model_ymt3_py --> OW_engine_neural_yourmt3_model_t5mod_py
  OW_engine_neural_yourmt3_model_t5mod_helper_py --> OW_engine_neural_yourmt3_model_t5mod_py
  OW_engine_neural_yourmt3_model_ymt3_py --> OW_engine_neural_yourmt3_model_t5mod_helper_py
  OW_engine_neural_yourmt3_inference_loader_py --> OW_engine_neural_yourmt3_model_ymt3_py
  OW_engine_neural_yourmt3_YourMT3Runner_py --> OW_engine_neural_yourmt3_utils_audio_py
  OW_engine_neural_yourmt3_utils_tokenizer_py --> OW_engine_neural_yourmt3_utils_event2note_py
  OW_engine_neural_yourmt3_YourMT3Runner_py --> OW_engine_neural_yourmt3_utils_event2note_py
  OW_engine_neural_yourmt3_utils_utils_py --> OW_engine_neural_yourmt3_utils_event2note_py
  OW_engine_neural_yourmt3_utils_tokenizer_py --> OW_engine_neural_yourmt3_utils_event_codec_py
  OW_engine_neural_yourmt3_YourMT3Runner_py --> OW_engine_neural_yourmt3_utils_event_codec_py
  OW_engine_neural_yourmt3_utils_utils_py --> OW_engine_neural_yourmt3_utils_midi_py
  OW_engine_neural_yourmt3_utils_midi_py --> OW_engine_neural_yourmt3_utils_note2event_py
  OW_engine_neural_yourmt3_utils_event2note_py --> OW_engine_neural_yourmt3_utils_note2event_py
  OW_engine_neural_yourmt3_utils_task_manager_py --> OW_engine_neural_yourmt3_utils_note2event_py
  OW_engine_neural_yourmt3_utils_tokenizer_py --> OW_engine_neural_yourmt3_utils_note2event_py
  OW_engine_neural_yourmt3_utils_utils_py --> OW_engine_neural_yourmt3_utils_note2event_py
  OW_engine_neural_yourmt3_YourMT3Runner_py --> OW_engine_neural_yourmt3_utils_note2event_py
  OW_engine_neural_yourmt3_utils_note2event_py --> OW_engine_neural_yourmt3_utils_note_event_dataclasses_py
  OW_engine_neural_yourmt3_utils_event2note_py --> OW_engine_neural_yourmt3_utils_note_event_dataclasses_py
  OW_engine_neural_yourmt3_utils_tokenizer_py --> OW_engine_neural_yourmt3_utils_note_event_dataclasses_py
  OW_engine_neural_yourmt3_utils_task_manager_py --> OW_engine_neural_yourmt3_utils_note_event_dataclasses_py
  OW_engine_neural_yourmt3_utils_event_codec_py --> OW_engine_neural_yourmt3_utils_note_event_dataclasses_py
  OW_engine_neural_yourmt3_utils_utils_py --> OW_engine_neural_yourmt3_utils_note_event_dataclasses_py
  OW_engine_neural_yourmt3_utils_midi_py --> OW_engine_neural_yourmt3_utils_note_event_dataclasses_py
  OW_engine_neural_yourmt3_config_task_py --> OW_engine_neural_yourmt3_utils_note_event_dataclasses_py
  OW_engine_neural_yourmt3_model_ymt3_py --> OW_engine_neural_yourmt3_utils_task_manager_py
  OW_engine_neural_yourmt3_inference_loader_py --> OW_engine_neural_yourmt3_utils_task_manager_py
  OW_engine_neural_yourmt3_utils_task_manager_py --> OW_engine_neural_yourmt3_utils_tokenizer_py
  OW_engine_neural_yourmt3_utils_utils_py --> OW_engine_neural_yourmt3_utils_tokenizer_py
  OW_engine_neural_yourmt3_YourMT3Runner_py --> OW_engine_neural_yourmt3_utils_utils_py
  OW_engine_neural_yourmt3_config_data_presets_py --> OW_engine_neural_yourmt3_utils_utils_py
  OW_engine_neural_yourmt3_model_ymt3_py --> OW_engine_neural_yourmt3_utils_utils_py
  OW_engine_neural_yourmt3_utils_task_manager_py --> OW_engine_neural_yourmt3_utils_utils_py
  OW_engine_neural_yourmt3_inference_loader_py --> OW_engine_neural_yourmt3_utils_utils_py
```

### Upstream Callers & Importers (`engine/`)

| Caller Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/coupled/YourMT3CacheBridge.py` | `19` | [56-Next-Phase-Roadmap-3Way-Transkun-Bus](56-Next-Phase-Roadmap-3Way-Transkun-Bus.md) |
| `engine/spectral/NeuralOrchestra.py` | `2` | [22-Neural-Orchestra-YourMT3-Frontend](22-Neural-Orchestra-YourMT3-Frontend.md) |

### Downstream Dependencies & Callees (`engine/`)

| Dependency Module | Graphify Edges | Owning Wiki Page |
|---|---:|---|
| `engine/ingress/FFmpegLoader.py` | `3` | [06-FFmpeg-Audio-Ingress-And-Lead-In](06-FFmpeg-Audio-Ingress-And-Lead-In.md) |

### Verifying Test Suites (`tests/`)

| Test Suite | Graphify Reference Edges |
|---|---:|
| `tests/test_yourmt3_runner_unit.py` | `28` |
| `tests/test_event2note_unit.py` | `23` |
| `tests/test_s05_yourmt3_wpn4.py` | `12` |
| `tests/test_ymt3_model_unit.py` | `10` |
| `tests/test_inference_loader_unit.py` | `9` |
| `tests/test_lightning_shim_unit.py` | `7` |
| `tests/test_t5mod_helper_unit.py` | `7` |
| `tests/test_yourmt3_cache_bridge_unit.py` | `6` |
| `tests/test_yourmt3_loader_and_cache.py` | `6` |

## Complete Module & Symbol Tree (Zero-Truncation AST)

| Module Path | Import Path | LOC | Max CC | Community | Edges | Constants | Classes | Functions (Pub / Int) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `engine/neural/__init__.py` | `engine.neural` | `1` | `0` | `C103` | `1` | `0` | `0` | `0` / `0` |
| `engine/neural/yourmt3/YourMT3Runner.py` | `engine.neural.yourmt3.YourMT3Runner` | `463` | `12` | `C84` | `221` | `0` | `2` | `2` / `13` |
| `engine/neural/yourmt3/__init__.py` | `engine.neural.yourmt3` | `0` | `0` | `C148` | `2` | `0` | `0` | `0` / `0` |
| `engine/neural/yourmt3/config/__init__.py` | `engine.neural.yourmt3.config` | `0` | `0` | `C53` | `1` | `0` | `0` | `0` / `0` |
| `engine/neural/yourmt3/config/config.py` | `engine.neural.yourmt3.config.config` | `196` | `0` | `C53` | `7` | `1` | `0` | `0` / `0` |
| `engine/neural/yourmt3/config/data_presets.py` | `engine.neural.yourmt3.config.data_presets` | `811` | `0` | `C63` | `6` | `0` | `0` | `0` / `0` |
| `engine/neural/yourmt3/config/task.py` | `engine.neural.yourmt3.config.task` | `119` | `0` | `C22` | `4` | `0` | `0` | `0` / `0` |
| `engine/neural/yourmt3/config/vocabulary.py` | `engine.neural.yourmt3.config.vocabulary` | `384` | `0` | `C63` | `6` | `17` | `0` | `0` / `0` |
| `engine/neural/yourmt3/inference_loader.py` | `engine.neural.yourmt3.inference_loader` | `317` | `15` | `C175` | `97` | `3` | `0` | `2` / `10` |
| `engine/neural/yourmt3/model/RoPE/RoPE.py` | `engine.neural.yourmt3.model.RoPE.RoPE` | `306` | `8` | `C59` | `129` | `0` | `1` | `8` / `0` |
| `engine/neural/yourmt3/model/RoPE/__init__.py` | `engine.neural.yourmt3.model.RoPE` | `0` | `0` | `C108` | `0` | `0` | `0` | `0` / `0` |
| `engine/neural/yourmt3/model/__init__.py` | `engine.neural.yourmt3.model` | `0` | `0` | `C53` | `1` | `0` | `0` | `0` / `0` |
| `engine/neural/yourmt3/model/conformer_helper.py` | `engine.neural.yourmt3.model.conformer_helper` | `169` | `9` | `C203` | `27` | `0` | `2` | `0` / `0` |
| `engine/neural/yourmt3/model/conformer_mod.py` | `engine.neural.yourmt3.model.conformer_mod` | `434` | `21` | `C62` | `76` | `0` | `5` | `0` / `0` |
| `engine/neural/yourmt3/model/conv_block.py` | `engine.neural.yourmt3.model.conv_block` | `217` | `4` | `C152` | `84` | `0` | `4` | `6` / `0` |
| `engine/neural/yourmt3/model/ff_layer.py` | `engine.neural.yourmt3.model.ff_layer` | `206` | `6` | `C126` | `71` | `0` | `4` | `1` / `0` |
| `engine/neural/yourmt3/model/lightning_shim.py` | `engine.neural.yourmt3.model.lightning_shim` | `125` | `8` | `C44` | `70` | `0` | `1` | `0` / `3` |
| `engine/neural/yourmt3/model/lm_head.py` | `engine.neural.yourmt3.model.lm_head` | `40` | `2` | `C200` | `18` | `0` | `1` | `0` / `0` |
| `engine/neural/yourmt3/model/ops.py` | `engine.neural.yourmt3.model.ops` | `111` | `6` | `C53` | `47` | `0` | `0` | `7` / `0` |
| `engine/neural/yourmt3/model/perceiver_helper.py` | `engine.neural.yourmt3.model.perceiver_helper` | `290` | `14` | `C4` | `40` | `0` | `3` | `0` / `0` |
| `engine/neural/yourmt3/model/perceiver_mod.py` | `engine.neural.yourmt3.model.perceiver_mod` | `859` | `24` | `C4` | `142` | `0` | `7` | `0` / `0` |
| `engine/neural/yourmt3/model/pitchshift_layer.py` | `engine.neural.yourmt3.model.pitchshift_layer` | `550` | `6` | `C109` | `32` | `0` | `1` | `1` / `0` |
| `engine/neural/yourmt3/model/positional_encoding.py` | `engine.neural.yourmt3.model.positional_encoding` | `288` | `8` | `C62` | `99` | `0` | `4` | `2` / `0` |
| `engine/neural/yourmt3/model/projection_layer.py` | `engine.neural.yourmt3.model.projection_layer` | `343` | `15` | `C134` | `94` | `0` | `5` | `4` / `0` |
| `engine/neural/yourmt3/model/spectrogram.py` | `engine.neural.yourmt3.model.spectrogram` | `225` | `4` | `C159` | `48` | `0` | `2` | `2` / `0` |
| `engine/neural/yourmt3/model/t5mod.py` | `engine.neural.yourmt3.model.t5mod` | `678` | `42` | `C64` | `139` | `0` | `5` | `0` / `0` |
| `engine/neural/yourmt3/model/t5mod_helper.py` | `engine.neural.yourmt3.model.t5mod_helper` | `288` | `14` | `C80` | `114` | `3` | `0` | `1` / `11` |
| `engine/neural/yourmt3/model/ymt3.py` | `engine.neural.yourmt3.model.ymt3` | `483` | `14` | `C57` | `176` | `5` | `1` | `0` / `5` |
| `engine/neural/yourmt3/utils/__init__.py` | `engine.neural.yourmt3.utils` | `0` | `0` | `C61` | `1` | `0` | `0` | `0` / `0` |
| `engine/neural/yourmt3/utils/audio.py` | `engine.neural.yourmt3.utils.audio` | `309` | `7` | `C87` | `58` | `0` | `0` | `8` / `0` |
| `engine/neural/yourmt3/utils/event2note.py` | `engine.neural.yourmt3.utils.event2note` | `389` | `15` | `C61` | `118` | `5` | `0` | `3` / `9` |
| `engine/neural/yourmt3/utils/event_codec.py` | `engine.neural.yourmt3.utils.event_codec` | `297` | `8` | `C137` | `47` | `0` | `1` | `0` / `0` |
| `engine/neural/yourmt3/utils/midi.py` | `engine.neural.yourmt3.utils.midi` | `423` | `45` | `C63` | `51` | `1` | `0` | `5` / `0` |
| `engine/neural/yourmt3/utils/note2event.py` | `engine.neural.yourmt3.utils.note2event` | `761` | `26` | `C60` | `112` | `3` | `0` | `16` / `0` |
| `engine/neural/yourmt3/utils/note_event_dataclasses.py` | `engine.neural.yourmt3.utils.note_event_dataclasses` | `85` | `5` | `C61` | `140` | `0` | `5` | `0` / `0` |
| `engine/neural/yourmt3/utils/task_manager.py` | `engine.neural.yourmt3.utils.task_manager` | `398` | `6` | `C22` | `90` | `3` | `1` | `0` / `0` |
| `engine/neural/yourmt3/utils/tokenizer.py` | `engine.neural.yourmt3.utils.tokenizer` | `410` | `11` | `C22` | `139` | `0` | `3` | `0` / `0` |
| `engine/neural/yourmt3/utils/utils.py` | `engine.neural.yourmt3.utils.utils` | `499` | `12` | `C63` | `152` | `0` | `1` | `18` / `0` |

### `engine/neural/__init__.py`

> In-repo vendored neural AMT architectures (Transkun V2 + YourMT3+ MoE) for direct 3-Way Bus fusion.

**Package Initializer**: Marks `engine.neural` as a clean Python subpackage with `0` side-effect imports.

### `engine/neural/yourmt3/YourMT3Runner.py`

> SaveMyMusic native inference runner for in-repo vendored YourMT3+ (`engine.neural.yourmt3`).

#### Classes & Complete Data Contracts

##### `DecodedMT3Note` (`L33`) — Direct 35-trained `MT3_FULL_PLUS` note preserving channel identity and onset `tokenLogProb`.

| Field | Type | Default |
|---|---|---|
| `gmProgram` | `int` | `-` |
| `isDrum` | `bool` | `-` |
| `midiPitch` | `int` | `-` |
| `onsetSec` | `float` | `-` |
| `offsetSec` | `float` | `-` |
| `channelId` | `int` | `-` |
| `tokenLogProb` | `float \| None` | `None` |

##### `YourMT3NativeRunner` (`L276`) — In-repo PyTorch inference wrapper around `engine.neural.yourmt3.model.ymt3.YourMT3`.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L279` | `3` | `(model, device, batchSize, adapterPath) -> None` | - |
| `preprocessWithStride` | **public** | `L294` | `11` | `(audio, sr, hopFraction, applyQuietGain) -> tuple[torch.Tensor, list[float]]` | Resample mono/stereo audio to model `sampleRate` via shared parity helper and slice at `hopFraction * input_frames`. |
| `preprocess` | **public** | `L330` | `1` | `(audio, sr) -> torch.Tensor` | Resample audio to model `sampleRate` and slice into fixed `input_frames` segments. |
| `forward` | **public** | `L336` | `2` | `(features) -> list[np.ndarray]` | Run batched autoregressive YourMT3+ MoE decoding over segmented audio tensors. |
| `decodeDirect` | **public** | `L344` | `8` | `(predTokenArr, startSecs, channelIds, tokenLogProbs, audioEndSec) -> tuple[list[Decoded...` | Directly detokenize multi-channel YourMT3+ predictions into 35-trained `MT3_FULL_PLUS` notes (bypassing `gm_ext_plus` MIDI collapse) with... |
| `decode` | **public** | `L399` | `7` | `(predTokenArr) -> mido.MidiFile` | Detokenize multi-channel YourMT3+ predictions into a multi-track `mido.MidiFile` (`MT3_FULL_PLUS`). |
| `transcribe` | **public** | `L431` | `1` | `(audio, sr) -> mido.MidiFile` | End-to-end audio -> segmented tensor -> YourMT3+ forward -> decoded `mido.MidiFile`. |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_taskNameFromHyperParams` | internal | `L45` | `11` | `(hparams) -> str \| None` | - |
| `_isTorchArchiveFile` | internal | `L63` | `6` | `(ckpt) -> bool` | - |
| `resolveYourmt3TaskName` | **public** | `L73` | `5` | `(checkpointPath) -> str` | Resolve YourMT3+ task configuration directly from `.ckpt` `hyper_parameters`. |
| `_scanTieSection` | internal | `L86` | `6` | `(tokens, nTok, codec) -> tuple[int, int \| None]` | Advance past tie section; return `(-1, None)` if malformed (shift before tie or EOS). |
| `_recordOnsetLogProb` | internal | `L100` | `6` | `(ev, lp, curSec, tps, progState, velState, out) -> None` | - |
| `_codecMaxShiftTicks` | internal | `L118` | `2` | `(codec) -> int \| None` | - |
| `_isValidShiftTick` | internal | `L126` | `3` | `(val, maxShift) -> bool` | - |
| `_extractOnsetLogProbs` | internal | `L130` | `10` | `(tokens, logProbs, codec, startSec, tps) -> dict[_LogProbKey, tuple[float, float]]` | Map `(isDrum, program, pitch, onsetTick)` -> `(curSec, logProb)`. |
| `_collectChannelLogProbs` | internal | `L164` | `9` | `(chTokens, chLogProbs, startSecs, codec, tps) -> dict[_LogProbKey, list[tuple[float, float]]]` | - |
| `_popBestLogProb` | internal | `L193` | `2` | `(lpMap, key, onsetSec) -> float \| None` | - |
| `_toMonoContiguousFloat32` | internal | `L205` | `7` | `(audio) -> np.ndarray` | - |
| `_normalizeTokenBatches` | internal | `L219` | `12` | `(predTokenArr, tokenLogProbs) -> tuple[list[np.ndarray], list[np.ndarray] \| None]` | - |
| `_addIntCounts` | internal | `L246` | `2` | `(dst, src) -> None` | - |
| `_resolveDecodeMeta` | internal | `L251` | `10` | `(audioCfg, startSecs, audioEndSec, totalSegments, channelIds, nSlots, tps) -> tuple[list[flo...` | - |
| `loadYourmt3Native` | **public** | `L438` | `8` | `(checkpointPath, device, taskName, batchSize, adapterPath) -> YourMT3NativeRunner` | Load an in-repo `YourMT3` model from local `.ckpt` using `engine.neural.yourmt3`. |

### `engine/neural/yourmt3/__init__.py`

**Package Initializer**: Marks `engine.neural.yourmt3` as a clean Python subpackage with `0` side-effect imports.

### `engine/neural/yourmt3/config/__init__.py`

**Package Initializer**: Marks `engine.neural.yourmt3.config` as a clean Python subpackage with `0` side-effect imports.

### `engine/neural/yourmt3/config/config.py`

> config.py

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `T5_BASE_CFG` | `L144` | `{'google/t5-v1_1-small': {'architectures': ['T5ForConditionalGeneration'], 'd_ff': 1024, 'd_kv': 64, 'decoder_start_token_id': 0, 'dense_act_fn': 'gelu_new', 'eos_token_id': 1, 'feed_forward_proj': 'gated-gelu', 'init...` |

### `engine/neural/yourmt3/config/data_presets.py`

> data.py:

**Package Re-Exports**:

- From `engine.neural.yourmt3.config.vocabulary`: `*`
- From `engine.neural.yourmt3.config.vocabulary`: `drum_vocab_presets`, `program_vocab_presets`
- From `engine.neural.yourmt3.utils.utils`: `deduplicate_splits`, `merge_splits`, `merge_vocab`

### `engine/neural/yourmt3/config/task.py`

> task.py

**Package Re-Exports**:

- From `engine.neural.yourmt3.config.vocabulary`: `*`
- From `engine.neural.yourmt3.utils.note_event_dataclasses`: `Event`

### `engine/neural/yourmt3/config/vocabulary.py`

> vocabulary.py Vocabulary for instrument classes. Vocabulary can be used as train_vocab

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `PIANO_SOLO_CLASS` | `L42` | `{'Piano': np.arange(0, 8)}` |
| `GUITAR_SOLO_CLASS` | `L46` | `{'Guitar': np.arange(24, 32)}` |
| `SINGING_SOLO_CLASS` | `L50` | `{'Singing Voice': [100, 101]}` |
| `SINGING_CHORUS_SEP_CLASS` | `L54` | `{'Singing Voice': [100], 'Singing Voice (chorus)': [101]}` |
| `BASS_SOLO_CLASS` | `L59` | `{'Bass': np.arange(32, 40)}` |
| `MUSICNET_INSTR_CLASS` | `L63` | `{'Piano': np.arange(0, 8), 'Strings': np.arange(40, 52), 'Winds': np.arange(64, 80)}` |
| `GM_INSTR_CLASS` | `L69` | `{'Piano': np.arange(0, 8), 'Chromatic Percussion': np.arange(8, 16), 'Organ': np.arange(16, 24), 'Guitar': np.arange(24, 32), 'Bass': np.arange(32, 40), 'Strings': np.arange(40, 56), 'Brass': np.arange(56, 64), 'Reed'...` |
| `GM_INSTR_CLASS_PLUS` | `L85` | `GM_INSTR_CLASS.copy()` |
| `GM_INSTR_EXT_CLASS` | `L88` | `{'Acoustic Piano': [0, 1, 3, 6, 7], 'Electric Piano': [2, 4, 5], 'Chromatic Percussion': np.arange(8, 16), 'Organ': np.arange(16, 24), 'Guitar (clean)': np.arange(24, 28), 'Guitar (distortion)': [30, 28, 29, 31], 'Bas...` |
| `GM_INSTR_EXT_CLASS_PLUS` | `L103` | `GM_INSTR_EXT_CLASS.copy()` |
| `GM_INSTR_FULL` | `L107` | `{'Acoustic Grand Piano': [0], 'Bright Acoustic Piano': [1], 'Electric Grand Piano': [2], 'Honky-tonk Piano': [3], 'Electric Piano 1': [4], 'Electric Piano 2': [5], 'Harpsichord': [6], 'Clavinet': [7], 'Celesta': [8], ...` |
| `MT3_FULL` | `L238` | `{'Acoustic Piano': [0, 1, 3, 6, 7], 'Electric Piano': [2, 4, 5], 'Chromatic Percussion': np.arange(8, 16), 'Organ': np.arange(16, 24), 'Acoustic Guitar': np.arange(24, 26), 'Clean Electric Guitar': np.arange(26, 29), ...` |
| `MT3_FULL_PLUS` | `L275` | `MT3_FULL.copy()` |
| `ENST_DRUM_NOTES` | `L279` | `{'bd': [36], 'sd': [38], 'sweep': [0], 'sticks': [1], 'rs': [2], 'cs': [37], 'chh': [42], 'ohh': [46], 'cb': [56], 'c': [3], 'lmt': [47], 'mt': [48], 'mtr': [58], 'lt': [45], 'ltr': [50], 'lft': [41], 'rc': [51], 'ch'...` |
| `EGMD_DRUM_NOTES` | `L302` | `{'Kick Drum': [36], 'Snare X-stick': [37], 'Snare Drum': [38], 'Closed Hi-Hat': [42, 44, 22], 'Open Hi-Hat': [46, 26], 'Cowbell': [56], 'High Floor Tom': [43], 'Low Floor Tom': [41], 'Low Tom': [45], 'Low-Mid Tom': [4...` |
| `GM_DRUM_NOTES` | `L326` | `{'Kick Drum': [36, 35], 'Snare X-stick': [37, 2], 'Snare Drum': [38, 40], 'Closed Hi-Hat': [42, 44, 22], 'Open Hi-Hat': [46, 26], 'Cowbell': [56], 'High Floor Tom': [43], 'Low Floor Tom': [41], 'Low Tom': [45], 'Low-M...` |
| `KICK_SNARE_HIHAT` | `L349` | `{'Kick Drum': [36, 35], 'Snare Drum': [38, 40], 'Hi-Hat': [42, 44, 46, 22, 26]}` |

### `engine/neural/yourmt3/inference_loader.py`

> Inference-only model loader for YourMT3.

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LOGGER` | `L31` | `logging.getLogger(__name__)` |
| `_UNPICKLE_ALIAS_LOCK` | `L32` | `threading.Lock()` |
| `_WRAPPER_PREFIXES` | `L33` | `('module.', '_orig_mod.')` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_checkpoint_unpickling_module_alias` | internal | `L37` | `10` | `() -> Iterator[None]` | Thread-safely alias 'utils' -> engine.neural.yourmt3.utils for unpickling and clean all `utils.*` leaks. |
| `strip_training_state_dict_keys` | **public** | `L61` | `6` | `(state_dict) -> dict[str, torch.Tensor]` | Strip DDP (`module.`), `torch.compile` (`_orig_mod.`), and training-only `pitchshift.*` keys. |
| `_verify_sha256` | internal | `L79` | `4` | `(path, expected_sha256) -> None` | - |
| `_validate_finite_weights` | internal | `L93` | `5` | `(state_dict) -> None` | - |
| `_init_output_vocab` | internal | `L100` | `6` | `(model, write_output_vocab) -> None` | - |
| `_load_adapter_payload` | internal | `L117` | `8` | `(adapter_path, device) -> dict[str, object]` | - |
| `_extract_lora_alpha` | internal | `L139` | `7` | `(raw_alpha, rank, pref) -> float` | - |
| `_resolve_lora_matrices` | internal | `L153` | `11` | `(pref, payload, tgt, adapter_path) -> tuple[torch.Tensor, torch.Tensor, str, str]` | - |
| `_merge_one_lora_pair` | internal | `L173` | `7` | `(pref, payload, model_state, adapter_path) -> tuple[set[str], str]` | - |
| `_apply_yourmt3_adapter_meta` | internal | `L196` | `15` | `(model, payload, device) -> set[str]` | - |
| `_apply_yourmt3_adapter` | internal | `L221` | `12` | `(model, adapter_path, device) -> None` | - |
| `load_model_for_inference` | **public** | `L249` | `10` | `(checkpoint_path, device, task_name, expected_sha256, adapter_path) -> YourMT3` | Load YourMT3 model from checkpoint for inference only. |

### `engine/neural/yourmt3/model/RoPE/RoPE.py`

> rotary_embedding.py - Rotary Embedding based on https://github.com/lucidrains/rotary-embedding-torch

#### Classes & Complete Data Contracts

##### `RotaryEmbedding(Module)` (`L64`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L66` | `7` | `(dim, custom_freqs, freqs_for, theta, max_freq, num_freqs, learned_freq, use_xpos, xpos...` | - |
| `device` | **public** | `L133` | `1` | `() -> Any` | - |
| `tmp_store` | **public** | `L136` | `1` | `(key, value) -> Any` | - |
| `get_seq_pos` | **public** | `L139` | `1` | `(seq_len, device, dtype, offset) -> Any` | - |
| `rotate_queries_or_keys` | **public** | `L142` | `3` | `(t, seq_dim, offset, freq_seq_len) -> Any` | - |
| `rotate_queries_with_cached_keys` | **public** | `L162` | `1` | `(q, k, seq_dim, offset) -> Any` | - |
| `rotate_queries_and_keys` | **public** | `L175` | `2` | `(q, k, seq_dim) -> Any` | - |
| `get_scale` | **public** | `L198` | `7` | `(t, seq_len, offset) -> Any` | - |
| `get_axial_freqs` | **public** | `L221` | `3` | `(*dims) -> Any` | - |
| `forward` | **public** | `L243` | `8` | `(t, seq_len, offset) -> Any` | - |
| `apply_rotary_custom` | **public** | `L270` | `3` | `(t) -> Any` | Apply rotary embeddings to queries and keys, if k is None, only q is rotated. |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `exists` | **public** | `L13` | `1` | `(val) -> Any` | - |
| `default` | **public** | `L17` | `2` | `(val, d) -> Any` | - |
| `broadcat` | **public** | `L22` | `1` | `(tensors, dim) -> Any` | - |
| `rotate_half` | **public** | `L28` | `1` | `(x) -> Any` | - |
| `apply_rotary_emb` | **public** | `L36` | `2` | `(freqs, t, start_index, scale, seq_dim) -> Any` | Applies rotary embedding for pixels. |
| `apply_learned_rotations` | **public** | `L54` | `2` | `(rotations, t, start_index, freq_ranges) -> Any` | - |
| `test_rotary_embedding_lang` | **public** | `L281` | `1` | `() -> Any` | - |
| `test_rotary_embedding_pixel` | **public** | `L294` | `1` | `() -> Any` | - |

### `engine/neural/yourmt3/model/RoPE/__init__.py`

**Package Initializer**: Marks `engine.neural.yourmt3.model.RoPE` as a clean Python subpackage with `0` side-effect imports.

### `engine/neural/yourmt3/model/__init__.py`

**Package Initializer**: Marks `engine.neural.yourmt3.model` as a clean Python subpackage with `0` side-effect imports.

### `engine/neural/yourmt3/model/conformer_helper.py`

#### Classes & Complete Data Contracts

##### `ConformerYMT3Config(PretrainedConfig)` (`L18`) — This is the configuration class to store the configuration of a [`ConformerYMT3Encoder`]. It is used to instantiate an ConformerYMT3Encoder according to the specified arguments, defining the model architecture.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L92` | `1` | `(d_model, num_layers, num_heads, intermediate_size, hidden_act, dropout_rate, layerdrop...` | - |

##### `ConformerYMT3PreTrainedModel(PreTrainedModel)` (`L136`) — An abstract class to handle weights initialization and a simple interface for downloading and loading pretrained models.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_init_weights` | internal | `L147` | `9` | `(module) -> Any` | Initialize the weights |
| `_set_gradient_checkpointing` | internal | `L167` | `2` | `(module, value) -> Any` | - |

### `engine/neural/yourmt3/model/conformer_mod.py`

> conformer_mod.py -- Conformer encoder variant for YourMT3.

#### Classes & Complete Data Contracts

##### `ConformerYMT3FeedForward(nn.Module)` (`L31`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L33` | `2` | `(config) -> Any` | - |
| `forward` | **public** | `L46` | `1` | `(hidden_states) -> Any` | - |

##### `ConformerYMT3ConvolutionModule(nn.Module)` (`L56`) — Convolution block used in the conformer block

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L59` | `2` | `(config) -> Any` | - |
| `forward` | **public** | `L94` | `1` | `(hidden_states) -> Any` | - |

##### `ConformerYMT3SelfAttention(nn.Module)` (`L116`) — Construct a ConformerSelfAttention object.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L121` | `2` | `(config) -> Any` | - |
| `forward` | **public** | `L143` | `6` | `(hidden_states, attention_mask, relative_position_embeddings, output_attentions) -> Tup...` | - |
| `_apply_rotary_embedding` | internal | `L202` | `1` | `(hidden_states, relative_position_embeddings) -> Any` | - |
| `_apply_relative_embeddings` | internal | `L221` | `1` | `(query, key, relative_position_embeddings) -> Any` | - |

##### `ConformerYMT3EncoderLayer(nn.Module)` (`L260`) — Conformer block based on https://arxiv.org/abs/2005.08100.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L263` | `1` | `(config) -> Any` | - |
| `forward` | **public** | `L285` | `1` | `(hidden_states, attention_mask, relative_position_embeddings, output_attentions) -> Any` | - |

##### `ConformerYMT3Encoder(nn.Module)` (`L327`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L329` | `4` | `(config) -> Any` | - |
| `forward` | **public** | `L346` | `21` | `(inputs_embeds, attention_mask, output_attentions, output_hidden_states, return_dict) -...` | - |

### `engine/neural/yourmt3/model/conv_block.py`

#### Classes & Complete Data Contracts

##### `Res2DAVPBlock(nn.Module)` (`L38`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L40` | `2` | `(in_channels, out_channels, kernel_size, avp_kernel_size, activation) -> Any` | Convolutional residual block modified fromr bytedance/music_source_separation. |
| `init_weights` | **public** | `L59` | `4` | `() -> Any` | - |
| `forward` | **public** | `L65` | `2` | `(x) -> Any` | - |

##### `PreEncoderBlockRes3B(nn.Module)` (`L74`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L76` | `3` | `(in_channels, out_channels, kernel_size, avp_kernerl_size, activation) -> Any` | Pre-Encoder with 3 Res2DAVPBlocks. |
| `forward` | **public** | `L85` | `2` | `(x) -> Any` | - |

##### `PreEncoderBlockHFTT(nn.Module)` (`L106`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L108` | `1` | `(margin_pre, margin_post) -> None` | Pre-Encoder with hFT-Transformer-like convolutions. |
| `forward` | **public** | `L116` | `1` | `(x) -> torch.Tensor` | - |

##### `PreEncoderBlockRes3BHFTT(nn.Module)` (`L144`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L146` | `1` | `(margin_pre, margin_post) -> None` | Pre-Encoder with hFT-Transformer-like convolutions. |
| `forward` | **public** | `L160` | `1` | `(x) -> torch.Tensor` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `init_layer` | **public** | `L17` | `3` | `(layer) -> None` | Initialize a Linear or Convolutional layer. |
| `init_bn` | **public** | `L24` | `1` | `(bn) -> None` | Initialize a Batchnorm layer. |
| `act` | **public** | `L32` | `1` | `(x, activation) -> torch.Tensor` | Activation function. |
| `test_res3b` | **public** | `L92` | `1` | `() -> Any` | - |
| `test_hftt` | **public** | `L126` | `1` | `() -> Any` | - |
| `test_res3b_hftt` | **public** | `L171` | `1` | `() -> Any` | - |

### `engine/neural/yourmt3/model/ff_layer.py`

> ff_layer.py This module contains the implementation of the feedforward layers.

#### Classes & Complete Data Contracts

##### `MixtralBlockSparseTop2MLP(nn.Module)` (`L49`) — The Gated Multilayer Perceptron (GMLP) used in Mixtral of Experts (MoE).

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L55` | `1` | `(config, input_size, widening_factor) -> Any` | - |
| `forward` | **public** | `L65` | `1` | `(hidden_states) -> torch.Tensor` | - |

##### `MixtralSparseMoeBlock(nn.Module)` (`L71`) — This implementation is strictly equivalent to standard MoE with full capacity (no

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L83` | `2` | `(config, input_size, widening_factor) -> Any` | - |
| `forward` | **public** | `L96` | `3` | `(hidden_states) -> torch.Tensor` | - |

##### `MLP(nn.Module)` (`L142`) — A Standard Transformer-style dense module to follow attention.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L145` | `2` | `(config, input_size, widening_factor) -> Any` | - |
| `forward` | **public** | `L155` | `1` | `(hidden_states) -> Tuple[torch.Tensor, Any]` | - |

##### `SimpleGMLP(nn.Module)` (`L162`) — A Simple Gated Multilayer Perceptron (aka. 'gmlp'), without the spatial gating mechanism.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L172` | `1` | `(config, input_size, widening_factor) -> Any` | - |
| `forward` | **public** | `L184` | `1` | `(hidden_states) -> torch.Tensor` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `get_ff_layer` | **public** | `L193` | `6` | `(config, input_size, widening_factor) -> Any` | - |

### `engine/neural/yourmt3/model/lightning_shim.py`

> lightning_shim.py -- inference-only replacement for pytorch_lightning.LightningModule.

#### Classes & Complete Data Contracts

##### `LightningModuleShim(nn.Module)` (`L65`) — Minimal drop-in base class replacing pytorch_lightning.LightningModule.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L73` | `1` | `() -> None` | - |
| `_first_live_tensor` | internal | `L78` | `3` | `() -> torch.Tensor \| None` | - |
| `device` | **public** | `L86` | `2` | `() -> torch.device` | - |
| `dtype` | **public** | `L93` | `4` | `() -> torch.dtype` | - |
| `to` | **public** | `L101` | `4` | `(*args, **kwargs) -> Self` | - |
| `cuda` | **public** | `L115` | `2` | `(device) -> Self` | - |
| `cpu` | **public** | `L122` | `1` | `() -> Self` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_resolve_device` | internal | `L22` | `4` | `(device_arg) -> torch.device \| None` | - |
| `_extract_to_targets` | internal | `L31` | `8` | `(args, kwargs) -> tuple[torch.device \| None, torch.dtype \| None]` | Parse device and dtype from standard `nn.Module.to(*args, **kwargs)` arguments. |
| `_normalize_cuda_device` | internal | `L49` | `8` | `(device) -> torch.device` | Validate and resolve a CUDA target device before delegating to `super().cuda()`. |

### `engine/neural/yourmt3/model/lm_head.py`

> lm_head.py

#### Classes & Complete Data Contracts

##### `LMHead(nn.Module)` (`L16`) — Language Model Head with tied weights.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L19` | `1` | `(decoder_config, init_factor, tie_word_embeddings) -> Any` | - |
| `_init_weights` | internal | `L29` | `2` | `() -> Any` | - |
| `forward` | **public** | `L33` | `2` | `(decoder_hs) -> torch.FloatTensor` | - |

### `engine/neural/yourmt3/model/ops.py`

> op.py

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `get_layer_norm` | **public** | `L21` | `2` | `(dim, layer_norm_type, layer_norm_eps) -> Any` | Get layer normalization layer. |
| `check_all_elements_equal` | **public** | `L38` | `1` | `(x) -> bool` | - |
| `minmax_normalize` | **public** | `L42` | `1` | `(x, eps) -> torch.FloatTensor` | Min-max normalization: |
| `count_parameters` | **public** | `L59` | `4` | `(model) -> Any` | - |
| `adjust_b_to_gcd` | **public** | `L65` | `6` | `(a, b, min_gcd) -> Any` | Adjust the value of b to ensure the GCD(a, b) is at least min_gcd with minimum change to b. |
| `optional_compiler_disable` | **public** | `L101` | `2` | `(func) -> Any` | - |
| `optional_compiler_dynamic` | **public** | `L110` | `1` | `(func) -> Any` | - |

### `engine/neural/yourmt3/model/perceiver_helper.py`

#### Classes & Complete Data Contracts

##### `PerceiverTFConfig(PretrainedConfig)` (`L22`) — This is the configuration class to store the configuration of a [`PerceiverTF`]. It is used to instantiate an Perceiver model according to the specified arguments, defining the model architecture. Instantiating a

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L126` | `1` | `(num_latents, d_latents, d_model, kv_dim, num_blocks, num_self_attention_heads, num_cro...` | - |

##### `PerceiverTFPreTrainedModel(PreTrainedModel)` (`L208`) — An abstract class to handle weights initialization and a simple interface for downloading and loading pretrained models.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_init_weights` | internal | `L218` | `14` | `(module) -> Any` | Initialize the weights |

##### `MoEModelOutputWithCrossAttentions(ModelOutput)` (`L254`) — Base class for model's outputs, with potential hidden states and attentions.

| Field | Type | Default |
|---|---|---|
| `last_hidden_state` | `torch.FloatTensor` | `None` |
| `hidden_states` | `Optional[Tuple[torch.FloatTensor]]` | `None` |
| `attentions` | `Optional[Tuple[torch.FloatTensor]]` | `None` |
| `cross_attentions` | `Optional[Tuple[torch.FloatTensor]]` | `None` |
| `router_logits` | `Optional[Tuple[torch.FloatTensor]]` | `None` |

### `engine/neural/yourmt3/model/perceiver_mod.py`

> perceiver_mod.py Implementation of the PerceiverTF encoder with:

#### Classes & Complete Data Contracts

##### `PerceiverEmbeddings(nn.Module)` (`L37`) — Construct the latent embeddings sharable with token embeddings in the decoder.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L40` | `2` | `(config, shared_emb) -> Any` | - |
| `forward` | **public** | `L48` | `1` | `(batch_size) -> Any` | - |

##### `PerceiverTFTrainablePE(nn.Module)` (`L52`) — Construct the trainable absolute positional embeddings.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L55` | `5` | `(position_encoding_type, max_t, k, d) -> None` | - |
| `forward` | **public** | `L75` | `5` | `() -> Any` | - |

##### `PerceiverAlibiSelfAttention(nn.Module)` (`L91`) — Multi-headed {cross, self}-attention + Alibi/Rotary positional bias/emb:

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L99` | `9` | `(config, is_cross_attention, qk_channels, v_channels, num_heads, q_dim, kv_dim, rotary_...` | - |
| `transpose_for_scores` | **public** | `L161` | `1` | `(x, channels_per_head) -> Any` | - |
| `forward` | **public** | `L166` | `8` | `(hidden_states, attention_mask, head_mask, inputs, inputs_mask, output_attentions) -> T...` | - |

##### `PerceiverAlibiAttention(nn.Module)` (`L244`) — Attention module, including a dense block + Alibi : modified from PerceiverAttention in modeling_perceiver.py to support Alibi positional bias

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L250` | `9` | `(config, is_cross_attention, qk_channels, v_channels, num_heads, q_dim, kv_dim, use_que...` | - |
| `prune_heads` | **public** | `L296` | `2` | `(heads) -> Any` | - |
| `forward` | **public** | `L313` | `2` | `(hidden_states, attention_mask, head_mask, inputs, inputs_mask, output_attentions) -> T...` | - |

##### `PerceiverAlibiLayer(nn.Module)` (`L344`) — Construct a single PerceiverTF layer with:

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L352` | `1` | `(config, is_cross_attention, qk_channels, v_channels, num_heads, q_dim, kv_dim, widenin...` | - |
| `forward` | **public** | `L381` | `1` | `(hidden_states, attention_mask, head_mask, inputs, inputs_mask, output_attentions) -> T...` | - |
| `feed_forward_chunk` | **public** | `L414` | `1` | `(attention_output) -> Any` | - |

##### `PerceiverTFEncoderBlock(nn.Module)` (`L420`) — Construct a single block of PerceiverTF encoder:

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L428` | `7` | `(config, kv_dim, sca_use_query_residual, rotary_emb_sca, rotary_emb_latent, rotary_emb_...` | - |
| `forward` | **public** | `L499` | `23` | `(hidden_states, inputs, inputs_mask, local_attention_mask, temporal_attention_mask, loc...` | Inputs: |

##### `PerceiverTFEncoder(PerceiverTFPreTrainedModel)` (`L653`) — PerceiverTFEncoder is an encoder model based on the Perceiver and Spectral Cross Attention (SCA).

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L670` | `5` | `(config, sca_use_query_residual, shared_emb) -> Any` | - |
| `get_input_embeddings` | **public** | `L729` | `1` | `() -> Any` | - |
| `set_input_embeddings` | **public** | `L732` | `1` | `(value) -> Any` | - |
| `forward` | **public** | `L737` | `2` | `(**kwargs) -> Any` | - |
| `_forward_no_compile` | internal | `L743` | `1` | `(**kwargs) -> Any` | - |
| `_forward_compile` | internal | `L747` | `1` | `(**kwargs) -> Any` | - |
| `_forward` | internal | `L750` | `24` | `(inputs, inputs_embeds, inputs_mask, local_attention_mask, temporal_attention_mask, loc...` | - |

### `engine/neural/yourmt3/model/pitchshift_layer.py`

> pitchshift.py

#### Classes & Complete Data Contracts

##### `PitchShiftLayer(nn.Module)` (`L29`) — Applying batch-wise pitch-shift to time-domain audio signals.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L40` | `3` | `(pshift_range, resample_source_fs, strecth_n_fft, win_length, hopLength, window, beta,...` | - |
| `_initialize_pshifters` | internal | `L77` | `6` | `(expected_input_shape, device) -> None` | - |
| `calculate_frame_gaps` | **public** | `L109` | `3` | `() -> Dict[int, float]` | Calculate the expected gap between the original and the stretched audio. |
| `forward` | **public** | `L124` | `4` | `(x, semitone) -> torch.Tensor` | Args: |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `test_resampler_sinewave` | **public** | `L139` | `1` | `() -> Any` | - |

### `engine/neural/yourmt3/model/positional_encoding.py`

> positional_encoding.py

#### Classes & Complete Data Contracts

##### `AlibiPositionalBias(nn.Module)` (`L15`) — Alibi Positional Bias for Transformer Attention : modified to support trainalbe slope similar to "little bird" paper, based on

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L34` | `2` | `(heads, total_heads, trainable_slope, trainable_slope_init, **kwargs) -> None` | - |
| `reset_parameters` | **public** | `L55` | `3` | `() -> None` | - |
| `get_bias` | **public** | `L62` | `1` | `(i, j, device) -> Any` | - |
| `_get_slopes` | internal | `L69` | `3` | `(heads) -> Any` | - |
| `pad_at_dim` | **public** | `L84` | `2` | `(t, pad, dim, value) -> Any` | - |
| `device` | **public** | `L90` | `2` | `() -> Any` | - |
| `forward` | **public** | `L96` | `8` | `(i, j) -> Any` | Args: |

##### `FixedSinusoidalPositionalEmbedding(nn.Embedding)` (`L139`) — Sinusoidal Absolute Positional Embeddings (APE) of any length.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L147` | `1` | `(num_positions, embedding_dim, padding_idx) -> Any` | - |
| `_init_weight` | internal | `L152` | `4` | `(out) -> Any` | Identical to the XLM create_sinusoidal_embeddings except features are not interleaved. The cos features are in the 2nd half of the vector... |
| `forward` | **public** | `L168` | `1` | `(seq_len, past_key_values_length) -> Any` | `input_ids_shape` is expected to be [bsz x seqlen]. |

##### `Wav2Vec2ConformerRotaryPositionalEmbedding(nn.Module)` (`L177`) — Rotary positional embedding Reference : https://blog.eleuther.ai/rotary-embeddings/ Paper: https://arxiv.org/pdf/2104.09864.pdf

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L182` | `1` | `(config) -> Any` | - |
| `forward` | **public** | `L192` | `3` | `(hidden_states) -> Any` | - |

##### `Wav2Vec2ConformerRelPositionalEmbedding(nn.Module)` (`L209`) — Relative positional encoding module.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L212` | `1` | `(config) -> Any` | - |
| `extend_pe` | **public** | `L219` | `5` | `(x) -> Any` | - |
| `forward` | **public** | `L248` | `1` | `(hidden_states) -> Any` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `get_rotary_emb` | **public** | `L260` | `4` | `(d_by_head, freqs_for, partial_pe, learned_freq) -> Any` | - |
| `test_rotary_embedding_lang` | **public** | `L278` | `1` | `() -> Any` | - |

### `engine/neural/yourmt3/model/projection_layer.py`

> projection_layer.py

#### Classes & Complete Data Contracts

##### `GroupLinearFlatten(nn.Module)` (`L23`) — Implements a grouped linear layer with a flattened output.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L53` | `1` | `(in_features, flatten_out_features, num_groups, use_bmm) -> Any` | - |
| `reset_parameters` | **public** | `L67` | `1` | `() -> Any` | - |
| `forward` | **public** | `L70` | `2` | `(input) -> Any` | - |

##### `MultiChannelLinearProjection(nn.Module)` (`L106`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L108` | `2` | `(in_ch, in_dim, out_ch, out_dim) -> Any` | - |
| `attach_channel_residual` | **public** | `L127` | `2` | `() -> nn.Linear` | - |
| `forward` | **public** | `L135` | `2` | `(x) -> Any` | Args: |

##### `FlattenMLP(nn.Module)` (`L173`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L175` | `4` | `(in_features, flatten_out_features, num_groups, hidden_dim, activation) -> Any` | - |
| `forward` | **public** | `L197` | `1` | `(x) -> Any` | - |

##### `LinearProjection(nn.Module)` (`L202`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L204` | `1` | `(in_features, flatten_out_features, num_groups) -> Any` | - |
| `forward` | **public** | `L211` | `1` | `(x) -> Any` | - |

##### `DepthwiseConvProjection(nn.Module)` (`L218`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L220` | `1` | `(in_features, flatten_out_features, num_groups, depth) -> Any` | - |
| `forward` | **public** | `L231` | `1` | `(x) -> Any` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `get_multi_channel_projection_layer` | **public** | `L150` | `2` | `(input_shape, output_shape, proj_type) -> nn.Module` | This function returns one of the projection layers for multi-channel models. |
| `test_multi_channel_linear_projection` | **public** | `L161` | `1` | `() -> Any` | - |
| `get_projection_layer` | **public** | `L244` | `15` | `(input_shape, output_shape, proj_type) -> nn.Module` | This function returns one of the projection layers defined below. |
| `test_projection_layers` | **public** | `L306` | `1` | `() -> Any` | - |

### `engine/neural/yourmt3/model/spectrogram.py`

> spectrogram.py

#### Classes & Complete Data Contracts

##### `Melspectrogram(nn.Module)` (`L64`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L66` | `3` | `(audio_backend, sampleRate, n_fft, hopLength, f_min, f_max, n_mels, eps, **kwargs) -> Any` | Log-Melspectrogram Args: |
| `forward` | **public** | `L119` | `3` | `(x) -> torch.Tensor` | Args: |

##### `Spectrogram(nn.Module)` (`L145`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L147` | `3` | `(audio_backend, n_fft, hopLength, eps, **kwargs) -> Any` | Log-Magnitude Spectrogram Args: |
| `forward` | **public** | `L182` | `3` | `(x) -> torch.Tensor` | Args: |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `optional_compiler_disable` | **public** | `L52` | `2` | `(func) -> Any` | - |
| `get_spectrogram_layer_from_audio_cfg` | **public** | `L200` | `4` | `(audio_cfg) -> Tuple[nn.Module, Tuple[int]]` | Get mel-/spectrogram layer from config. |

### `engine/neural/yourmt3/model/t5mod.py`

> t5mod.py -- YMT3's T5 variants, adapted from HuggingFace's modeling_t5.py.

#### Classes & Complete Data Contracts

##### `T5BlockYMT3(nn.Module)` (`L52`) — T5 Block, modified to allow using different types of FF layers.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L55` | `4` | `(config, has_relative_attention_bias) -> Any` | - |
| `forward` | **public** | `L76` | `16` | `(hidden_states, attention_mask, position_bias, encoder_hidden_states, encoder_attention...` | - |

##### `T5StackYMT3(T5PreTrainedModel)` (`L193`) — T5Stack, modified for YMT3 with:

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L199` | `5` | `(config) -> Any` | - |
| `forward` | **public** | `L230` | `42` | `(inputs_embeds, attention_mask, encoder_hidden_states, encoder_attention_mask, head_mas...` | - |

##### `T5EncoderYMT3(T5PreTrainedModel)` (`L409`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L412` | `4` | `(encoder_config, config) -> Any` | - |
| `forward` | **public** | `L436` | `2` | `(**kwargs) -> Any` | - |
| `_forward_no_compile` | internal | `L442` | `1` | `(**kwargs) -> Any` | - |
| `_forward_compile` | internal | `L446` | `1` | `(**kwargs) -> Any` | - |
| `_forward` | internal | `L449` | `5` | `(attention_mask, head_mask, inputs_embeds, output_attentions, output_hidden_states, ret...` | - |

##### `T5DecoderYMT3(T5PreTrainedModel)` (`L480`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L482` | `4` | `(decoder_config, config) -> Any` | - |
| `forward` | **public** | `L505` | `2` | `(**kwargs) -> Any` | - |
| `_forward_no_compile` | internal | `L511` | `1` | `(**kwargs) -> Any` | - |
| `_forward_compile` | internal | `L515` | `1` | `(**kwargs) -> Any` | - |
| `_forward` | internal | `L518` | `8` | `(inputs_embeds, attention_mask, encoder_attention_mask, cross_attn_head_mask, head_mask...` | - |

##### `MultiChannelT5Decoder(T5PreTrainedModel)` (`L566`)

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L568` | `4` | `(decoder_config, config) -> Any` | - |
| `forward` | **public** | `L593` | `2` | `(**kwargs) -> Any` | - |
| `_forward_no_compile` | internal | `L599` | `1` | `(**kwargs) -> Any` | - |
| `_forward_compile` | internal | `L603` | `1` | `(**kwargs) -> Any` | - |
| `_forward` | internal | `L606` | `7` | `(inputs_embeds, attention_mask, encoder_attention_mask, cross_attn_head_mask, head_mask...` | - |

### `engine/neural/yourmt3/model/t5mod_helper.py`

> t5mod_helper.py — Autoregressive task-conditioned decoder loop for YourMT3.

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_LOGGER` | `L23` | `logging.getLogger(__name__)` |
| `_DEFAULT_MAX_LENGTH` | `L24` | `1024` |
| `_TIED_EMBED_EXPONENT` | `L25` | `-0.5` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_compute_scaled_logits` | internal | `L28` | `5` | `(lm_head, dec_hs, apply_tied_scaling) -> torch.FloatTensor` | Apply `d_model**-0.5` pre-LMHead scaling when tied scaling is active to match `YourMT3.forward()`. |
| `_safe_argmax` | internal | `L43` | `1` | `(logits) -> torch.LongTensor` | Compute argmax along the vocab dimension without letting NaN entries hijack selection. |
| `_gather_selected_log_probs` | internal | `L49` | `1` | `(logits, selected_ids) -> torch.FloatTensor` | Compute exact per-token log-probabilities from calibrated pre-processor logits. |
| `_validate_generate_inputs` | internal | `L59` | `8` | `(decoder_type, encoder_hidden_states, eos_id, pad_id, decoder_start_token_id) -> tuple[int,...` | Validate decoder_type, encoder tensor rank, and special token IDs upfront. |
| `_prepare_prefix_and_input` | internal | `L87` | `5` | `(prefix_ids, batch_dims, decoder_start_token_id, device) -> tuple[Optional[torch.LongTensor]...` | Build `<bos>` or `<bos> + prefix_ids` on `device` without dropping the final prefix token. |
| `_run_decoder_step` | internal | `L103` | `5` | `(decoder, embed_tokens, dec_input_ids, encoder_hidden_states, past_key_values) -> tuple[torc...` | Execute one cached decoder forward step and enforce non-None `past_key_values`. |
| `_select_and_mask_step` | internal | `L127` | `6` | `(lm_head, step_hs, step_idx, apply_tied_scaling, logit_processor, on_step_selected, return_t...` | Project logits, score pre-processor log-probs, mask finished sequences via `torch.where`, then notify callback. |
| `_cache_seq_len` | internal | `L158` | `5` | `(past_key_values) -> int` | - |
| `_empty_result` | internal | `L166` | `2` | `(batch_dims, device, return_token_log_probs) -> Union[torch.LongTensor, Tuple[torch.LongTens...` | - |
| `_should_stop` | internal | `L177` | `3` | `(stop_at_eos, eos_id, unfinished) -> bool` | - |
| `_init_generation_buffers` | internal | `L181` | `5` | `(batch_dims, max_length, prefix, eos_id, return_token_log_probs, device) -> tuple[torch.Long...` | - |
| `task_cond_dec_generate` | **public** | `L204` | `14` | `(decoder, decoder_type, embed_tokens, lm_head, encoder_hidden_states, shift_right_fn, prefix...` | Generate token sequences via task-conditioned autoregressive decoding. |

### `engine/neural/yourmt3/model/ymt3.py`

> YourMT3 model: multi-task music transcription Transformer.

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `_VALID_ENCODERS` | `L58` | `('t5', 'perceiver-tf', 'conformer')` |
| `_VALID_DECODERS` | `L59` | `('t5', 'multi-t5')` |
| `_NONE_STRINGS` | `L60` | `(None, 'none', 'None', '0')` |
| `_MAX_POS_HEADROOM` | `L61` | `10` |
| `_PAD_IGNORE_INDEX` | `L62` | `-100` |

#### Classes & Complete Data Contracts

##### `YourMT3(LightningModuleShim)` (`L193`) — YourMT3 multi-task music transcription Transformer (inference-only LightningModuleShim).

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L196` | `10` | `(audio_cfg, model_cfg, shared_cfg, pretrained, task_manager, eval_subtask_key, eval_voc...` | - |
| `_init_midi_vocab` | internal | `L264` | `4` | `(write_output_dir, write_output_vocab) -> None` | - |
| `set_encoder_decoder` | **public** | `L275` | `7` | `() -> None` | Instantiate encoder, decoder, and `shift_right_fn` from `self.model_cfg`. |
| `forward` | **public** | `L301` | `6` | `(x, target_tokens, **kwargs) -> Dict[str, torch.Tensor]` | Teacher-forced forward pass returning `{'logits': ..., 'loss': ...}` without all-PAD NaN. |
| `encode_audio` | **public** | `L333` | `9` | `(x, task_tokens) -> torch.FloatTensor` | Run spectrogram -> pre_encoder -> encoder and return pre-`pre_decoder` `enc_raw`. |
| `_project_multi_channel` | internal | `L351` | `14` | `(proj, enc_raw, active_channels) -> torch.FloatTensor` | - |
| `project_enc_raw` | **public** | `L382` | `8` | `(enc_raw, active_channels) -> torch.FloatTensor` | Project pre-`pre_decoder` `enc_raw` (`[B, T, K, D]`) into decoder `enc_hs` (`[B, C_act, T, D]`). |
| `decode_from_enc_hs` | **public** | `L398` | `7` | `(enc_hs, task_tokens, max_token_length, logit_processor, on_step_selected, return_token...` | Run cached autoregressive decoding directly from projected `enc_hs` (`[B, C_act, T, D]`). |
| `inference` | **public** | `L436` | `1` | `(x, task_tokens, max_token_length, **kwargs) -> torch.Tensor` | Run cached autoregressive decoding from audio batch `x` (`(B, 1, T)`). |
| `inference_file` | **public** | `L450` | `11` | `(bsz, audio_segments, note_token_array, task_token_array) -> Tuple[List[np.ndarray], Op...` | Run batched autoregressive inference over segmented audio without retaining autograd graphs. |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_resolve_pre_types` | internal | `L65` | `8` | `(model_cfg, encoder_type, decoder_type) -> tuple[Optional[str], Optional[str]]` | - |
| `_build_pre_encoder` | internal | `L83` | `4` | `(pre_encoder_type, model_cfg, spec_output_shape) -> tuple[nn.Sequential, Tuple[int, ...]]` | - |
| `_resolve_auto_dims` | internal | `L110` | `12` | `(model_cfg, encoder_type, encoder_config, decoder_config, pre_enc_output_shape, task_manager...` | - |
| `_build_pre_decoder` | internal | `L151` | `8` | `(encoder_type, decoder_type, pre_decoder_type, encoder_config, decoder_config, pre_enc_outpu...` | - |
| `_codec_token_id` | internal | `L187` | `2` | `(task_manager, attr, default) -> int` | - |

### `engine/neural/yourmt3/utils/__init__.py`

**Package Initializer**: Marks `engine.neural.yourmt3.utils` as a clean Python subpackage with `0` side-effect imports.

### `engine/neural/yourmt3/utils/audio.py`

> audio.py

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `load_audio_file` | **public** | `L20` | `7` | `(filename, seg_start_sec, seg_length_sec, fs, dtype) -> np.ndarray` | Load audio file and return the segment of audio. |
| `get_audio_file_info` | **public** | `L57` | `2` | `(filename) -> Tuple[int, int, int]` | Get audio file info. |
| `get_segments_from_numpy_array` | **public** | `L81` | `2` | `(arr, slice_length, start_frame_indices, dtype) -> np.ndarray` | Get random audio slices from numpy array. |
| `slice_padded_array` | **public** | `L106` | `3` | `(x, slice_length, slice_hop, pad) -> np.ndarray` | Slices the input array into overlapping windows based on the given slice length and slice hop. |
| `slice_padded_array_for_subbatch` | **public** | `L134` | `5` | `(x, slice_length, slice_hop, pad, sub_batch_size, dtype) -> np.ndarray` | Slices the input array into overlapping windows based on the given slice length and slice hop, and pads it to make the output divisible b... |
| `pitch_shift_audio` | **public** | `L178` | `5` | `(src_audio_file, min_pitch_shift, max_pitch_shift, random_microshift_range) -> Any` | Pitch shift audio file using the Sox command-line tool. |
| `write_wav_file` | **public** | `L235` | `2` | `(filename, x, samplerate) -> None` | Write a mono PCM WAV file from a NumPy array of audio samples. |
| `guess_onset_offset_by_amp_envelope` | **public** | `L277` | `2` | `(x, fs, onset_threshold, offset_threshold, frame_size) -> Any` | Guess onset/offset from audio signal x |

### `engine/neural/yourmt3/utils/event2note.py`

> event2note.py:

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `MINIMUM_OFFSET_SEC` | `L28` | `0.01` |
| `_DRUM_PROGRAM` | `L29` | `128` |
| `_DEFAULT_TPS` | `L30` | `100` |
| `_DEFAULT_MAX_NOTE_DURATION_SEC` | `L31` | `16.0` |
| `DECODING_ERR_TYPES` | `L33` | `['decoding_time', 'Err/Missing prg in tie', 'Err/Missing tie', 'Err/Shift out of range', 'Err/Missing prg', 'Err/Missing vel', 'Err/Note off without note on', 'Err/Multi-tie type 1', 'Err/Multi-tie type 2', 'Err/Unkno...` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `_append_unique_activity` | internal | `L51` | `2` | `(last_activity, key) -> None` | - |
| `_collect_tie_events` | internal | `L56` | `7` | `(events, error_counter) -> Tuple[Optional[int], Optional[int], List[NoteEvent], List[Tuple[i...` | - |
| `_handle_pitch_event` | internal | `L82` | `7` | `(pitch, program_state, velocity_state, event_time, note_events, last_activity) -> None` | - |
| `_process_main_event` | internal | `L106` | `14` | `(e, state, start_tick, tps, note_events, last_activity, max_shift_ticks) -> bool` | Process one post-tie event; returns True if EOS reached. |
| `event2note_event` | **public** | `L148` | `12` | `(events, start_time, sort, tps, max_shift_ticks) -> Tuple[List[NoteEvent], List[NoteEvent],...` | Convert raw codec `Event` stream to `(note_events, tie_note_events, last_activity, error_counter)`. |
| `_drop_zero_duration_glitches` | internal | `L186` | `15` | `(note_events) -> List[NoteEvent]` | Drop same-tick ON->OFF 0ms glitches (when no prior note was open) while preserving true legato OFF->ON. |
| `_apply_note_event` | internal | `L209` | `9` | `(ne, active_note_events, notes) -> None` | - |
| `_close_active_notes` | internal | `L244` | `9` | `(active_note_events, notes, end_time, max_note_duration_sec, error_counter) -> None` | - |
| `_clamp_notes_to_end_time` | internal | `L271` | `8` | `(notes, end_time) -> List[Note]` | - |
| `note_event2note` | **public** | `L286` | `12` | `(note_events, tie_note_events, sort, fix_offset, trim_overlap, end_time, max_note_duration_s...` | Convert `NoteEvent` sequence to validated `Note` objects without mutating caller's input list. |
| `_has_early_reonset` | internal | `L335` | `6` | `(nes, key, off_time) -> bool` | - |
| `merge_zipped_note_events_and_ties_to_notes` | **public** | `L342` | `14` | `(zipped_note_events_and_ties, force_note_off_missing_tie, fix_offset, end_time, max_note_dur...` | Merge multi-segment `(note_events, tie_note_events, last_activity, start_time)` tuples into `Note`s. |

### `engine/neural/yourmt3/utils/event_codec.py`

> event_codec.py: Encodes and decodes events to/from indices 🚀 Improvements:

#### Classes & Complete Data Contracts

##### `FastCodec` (`L28`) — Fast Encoding and decoding Event.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L31` | `8` | `(special_tokens, max_shift_steps, event_ranges, program_vocabulary, drum_vocabulary, ex...` | Initializes the FastCodec object. |
| `num_classes` | **public** | `L99` | `1` | `() -> int` | - |
| `_create_inverse_vocab_program` | internal | `L102` | `3` | `(vocab) -> Any` | - |
| `_create_inverse_vocab_drum` | internal | `L107` | `3` | `(vocab) -> Any` | - |
| `encode_event` | **public** | `L112` | `6` | `(event) -> int` | Encode an event to an index. |
| `event_type_range` | **public** | `L127` | `2` | `(event_type) -> Tuple[int, int]` | Return [min_id, max_id] for an event type. |
| `decode_event_index` | **public** | `L134` | `3` | `(index) -> Event` | Decode an event index to an Event. |

### `engine/neural/yourmt3/utils/midi.py`

> midi.py MIDI <-> Note

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `DRUM_PROGRAM` | `L64` | `128` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `find_channel_of_track_name` | **public** | `L67` | `8` | `(midi_file, track_name_keywords) -> Optional[int]` | - |
| `midi2note` | **public** | `L87` | `45` | `(file, binary_velocity, ch_9_as_drum, force_all_drum, force_all_program_to, track_name_to_pr...` | - |
| `note_event2midi` | **public** | `L229` | `22` | `(note_events, output_file, velocity, ticks_per_beat, tempo, singing_program_mapping, singing...` | Converts a list of Note instances to a MIDI file. |
| `get_pitch_range_from_midi` | **public** | `L343` | `2` | `(midi_file) -> Tuple[int, int]` | Returns the pitch range of a MIDI file. |
| `pitch_shift_midi` | **public** | `L357` | `7` | `(src_midi_file, min_pitch_shift, max_pitch_shift, write_midi_file, write_notes_file, write_n...` | Pitch shifts a MIDI file and write it as MIDI. |

### `engine/neural/yourmt3/utils/note2event.py`

> note2event.py Note tools:

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `DRUM_OFFSET_TIME` | `L68` | `0.01` |
| `MINIMUM_OFFSET_TIME` | `L69` | `0.01` |
| `DRUM_PROGRAM` | `L70` | `128` |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `mix_notes` | **public** | `L73` | `5` | `(notes_to_mix, sort, trim_overlap, fix_offset) -> List[Note]` | mix_notes: |
| `validate_notes` | **public** | `L108` | `12` | `(notes, minimum_offset, fix) -> List[Note]` | validate and fix unrealistic notes |
| `trim_overlapping_notes` | **public** | `L134` | `13` | `(notes, sort) -> List[Note]` | Trim overlapping notes and dropping zero-length notes. |
| `sort_notes` | **public** | `L166` | `2` | `(notes) -> List[Note]` | Sort notes by increasing order of onsets, and at the same timing, by increasing order of program and pitch. |
| `notes2pc_notes` | **public** | `L173` | `2` | `(notes, note_offset) -> List[Note]` | Convert a list of Note instances to a list of Pitch Class Set (PCS) instances. |
| `extract_program_from_notes` | **public** | `L182` | `3` | `(notes) -> Set[int]` | Extract program numbers from a list of Note instances. |
| `extract_notes_selected_by_programs` | **public** | `L191` | `4` | `(notes, programs, sort) -> List[Note]` | Extract notes selected by program numbers from a list of Note instances. |
| `note2note_event` | **public** | `L217` | `14` | `(notes, sort, return_activity) -> List[NoteEvent]` | note2note_event: |
| `slice_note_events_and_ties` | **public** | `L276` | `18` | `(note_events, start_time, end_time, tidyup) -> Tuple[List[NoteEvent], List[NoteEvent], int]` | Extracts a specific subsequence of note events and tie note events for the first note event in the subsequence. |
| `slice_multiple_note_events_and_ties_to_bundle` | **public** | `L364` | `2` | `(note_events, start_times, duration_sec, tidyup) -> NoteEventListsBundle` | Extracts N subsequence of note events and tie-note events by taking a list of N start_time and a list of N end_time. |
| `mix_note_event_lists_bundle` | **public** | `L386` | `6` | `(note_event_lists_bundle_to_mix, sort, start_time_to_zero, use_deepcopy) -> NoteEventListsBu...` | Mixes a tuple of many lists of NoteEvent instances into a single list of NoteEvent instances. This processes 'note_events1 + note_events2... |
| `pitch_shift_note_events` | **public** | `L453` | `7` | `(note_events, semitone, use_deepcopy) -> List[NoteEvent]` | Apply pitch shift to NoteEvent instances: |
| `separate_by_subunit_programs_from_note_event_lists_bundle` | **public** | `L481` | `26` | `(source_note_event_lists_bundle, subunit_programs, start_time_to_zero, sort) -> NoteEventLis...` | - |
| `separate_channel_by_program_group_from_note_event_lists_bundle` | **public** | `L535` | `19` | `(source_note_event_lists_bundle, num_program_groups, program2channel_vocab, start_time_to_ze...` | Args: |
| `note_event2event` | **public** | `L632` | `19` | `(note_events, tie_note_events, start_time, tps, sort) -> List[Event]` | note_event2event: |
| `check_event_len_from_bundle` | **public** | `L724` | `9` | `(note_events_dic_a, note_events_dic_b, max_len, fast_check) -> bool` | Check if the total length of events converted from note_events_dic exceeds the max length. |

### `engine/neural/yourmt3/utils/note_event_dataclasses.py`

#### Classes & Complete Data Contracts

##### `Note` (`L23`)

| Field | Type | Default |
|---|---|---|
| `is_drum` | `bool` | `-` |
| `program` | `int` | `-` |
| `onset` | `float` | `-` |
| `offset` | `float` | `-` |
| `pitch` | `int` | `-` |
| `velocity` | `int` | `-` |

##### `NoteEvent` (`L33`)

| Field | Type | Default |
|---|---|---|
| `is_drum` | `bool` | `-` |
| `program` | `int` | `-` |
| `time` | `Optional[float]` | `-` |
| `velocity` | `int` | `-` |
| `pitch` | `int` | `-` |
| `activity` | `Optional[Set[int]]` | `field(default_factory=set)` |

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `equals_except` | **public** | `L41` | `5` | `(note_event, *excluded_attrs) -> bool` | Check if two NoteEvent instances are equal EXCEPT for the specified attributes. |
| `equals_only` | **public** | `L52` | `4` | `(note_event, *included_attrs) -> bool` | Check if two NoteEvent instances are equal for the specified attributes. |

##### `NoteEventListsBundle(TypedDict)` (`L64`) — NoteEventListsBundle:

| Field | Type | Default |
|---|---|---|
| `note_events` | `List[List[NoteEvent]]` | `-` |
| `tie_note_events` | `List[List[NoteEvent]]` | `-` |
| `start_times` | `List[float]` | `-` |

##### `EventRange` (`L76`)

| Field | Type | Default |
|---|---|---|
| `type` | `str` | `-` |
| `min_value` | `int` | `-` |
| `max_value` | `int` | `-` |

##### `Event` (`L83`)

| Field | Type | Default |
|---|---|---|
| `type` | `str` | `-` |
| `value` | `int` | `-` |

### `engine/neural/yourmt3/utils/task_manager.py`

#### Module Constants

| Constant | Line | Value / Annotation |
|---|---:|---|
| `SINGING_PROGRAM` | `L19` | `100` |
| `DRUM_PROGRAM` | `L20` | `128` |
| `UNANNOTATED_PROGRAM` | `L21` | `129` |

#### Classes & Complete Data Contracts

##### `TaskManager` (`L55`) — The TaskManager class manages tasks for training. It is initialized with a task name and retrieves the corresponding configuration from the task_cfg dictionary defined in config/task.py.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L84` | `5` | `(task_name, max_shift_steps, debug_mode) -> Any` | Initializes a TaskManager object with the specified task name. |
| `set_eval_task_prefix` | **public** | `L145` | `4` | `() -> None` | Sets the evaluation task prefix for the task. |
| `get_eval_subtask_prefix_dict` | **public** | `L166` | `1` | `() -> dict` | - |
| `get_tokenizer` | **public** | `L169` | `1` | `() -> NoteEventTokenizer` | Returns the tokenizer instance associated with the task. |
| `set_tokenizer` | **public** | `L178` | `1` | `() -> None` | Initializes the tokenizer using the NoteEventTokenizer class with the appropriate parameters. |
| `tokenize_task_and_note_events_batch` | **public** | `L194` | `2` | `(programs_segments, has_unannotated_segments, note_event_segments, subunit_programs_seg...` | Tokenizes a batch of note events into a batch of encoded tokens. |
| `tokenize_note_events_batch` | **public** | `L251` | `6` | `(note_event_segments, start_time_to_zero, sort) -> np.ndarray` | Tokenizes a batch of note events into a batch of encoded tokens. |
| `tokenize_note_events` | **public** | `L291` | `1` | `(note_events, tie_note_events, start_time, **kwargs) -> List[int]` | (Deprecated) Tokenizes a sequence of note events into a sequence of encoded tokens. |
| `tokenize_task_events` | **public** | `L328` | `6` | `(programs, has_unannotated) -> List[int]` | Tokenizes a sequence of programs into a sequence of encoded tokens. Used for training. |
| `detokenize` | **public** | `L346` | `1` | `(tokens, start_time, return_events) -> Union[Tuple[List[NoteEvent], List[NoteEvent]], T...` | Decodes a sequence of tokens into note events, ignoring specific token IDs. |
| `detokenize_list_batches` | **public** | `L366` | `1` | `(list_batch_tokens, list_start_times, return_events) -> Union[Tuple[List[List[Tuple[Lis...` | Decodes a list of variable size batches of token array to a list of zipped note_events and tie_note_events. |

### `engine/neural/yourmt3/utils/tokenizer.py`

> tokenizer.py: Encodes and decodes events to/from tokens.

#### Classes & Complete Data Contracts

##### `EventTokenizerBase(ABC)` (`L23`) — A base class for encoding and decoding events to and from tokens.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L28` | `6` | `(base_codec, special_tokens, extra_tokens, max_shift_steps, program_vocabulary, drum_vo...` | Initializes the EventTokenizerBase object. |
| `_encode` | internal | `L80` | `2` | `(events) -> List[int]` | - |
| `_decode` | internal | `L83` | `2` | `(tokens) -> List[Event]` | - |
| `encode` | **public** | `L87` | `1` | `() -> Any` | Encode your custom events to tokens. |
| `decode` | **public** | `L92` | `1` | `() -> Any` | Decode your custom tokens to events. |

##### `EventTokenizer(EventTokenizerBase)` (`L97`) — Eencoding and decoding events to and from tokens.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L102` | `1` | `(base_codec, special_tokens, extra_tokens, max_shift_steps, program_vocabulary, drum_vo...` | Initializes the EventTokenizerBase object. |
| `encode` | **public** | `L129` | `1` | `(events) -> Any` | Encode your custom events to tokens. |
| `decode` | **public** | `L133` | `1` | `(tokens) -> Any` | Decode your custom tokens to events. |

##### `NoteEventTokenizer(EventTokenizerBase)` (`L138`) — Encodes and decodes note events to/from tokens.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L141` | `6` | `(base_codec, max_length, tps, sort_note_event, special_tokens, extra_tokens, max_shift_...` | Initializes the TaskEventNoteTokenizer object. |
| `_decode` | internal | `L201` | `1` | `(tokens) -> Any` | - |
| `encode` | **public** | `L205` | `1` | `(note_events, tie_note_events, start_time) -> List[int]` | Encodes note events and tie note events to tokens. |
| `encode_plus` | **public** | `L220` | `11` | `(note_events, tie_note_events, start_times, add_special_tokens, max_length, pad_to_max_...` | Encodes note events and tie note info to padded tokens. |
| `encode_task` | **public** | `L264` | `3` | `(task_events, max_length) -> List[int]` | - |
| `decode` | **public** | `L277` | `8` | `(tokens, start_time, return_events) -> Union[Tuple[List[NoteEvent], List[NoteEvent]], T...` | Decodes a sequence of tokens into note events. |
| `decode_batch` | **public** | `L314` | `6` | `(batch_tokens, start_times, return_events) -> Union[Tuple[List[Tuple[List[NoteEvent], L...` | Decodes a batch of tokens to note_events and tie_note_events. |
| `decode_list_batches` | **public** | `L357` | `6` | `(list_batch_tokens, list_start_times, return_events) -> Union[Tuple[List[List[Tuple[Lis...` | Decodes a list of variable-size batches of token array to a list of zipped note_events and tie_note_events. |

### `engine/neural/yourmt3/utils/utils.py`

> utils.py -- grab-bag of YourMT3 inference/IO helpers.

#### Classes & Complete Data Contracts

##### `Timer` (`L222`) — A simple timer class to measure elapsed time.

| Method | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `__init__` | **public** | `L233` | `1` | `() -> None` | - |
| `start` | **public** | `L237` | `1` | `() -> None` | - |
| `stop` | **public** | `L240` | `1` | `() -> None` | - |
| `elapsed_time` | **public** | `L243` | `3` | `() -> float` | - |
| `print_elapsed_time` | **public** | `L250` | `2` | `(message) -> float` | - |
| `reset` | **public** | `L261` | `1` | `() -> None` | - |
| `__enter__` | **public** | `L265` | `1` | `() -> 'Timer'` | - |
| `__exit__` | **public** | `L269` | `1` | `(exc_type, exc_val, exc_tb) -> None` | - |

#### All Functions (Public API + Internal Helpers)

| Function | Visibility | Line | CC | Signature | Summary |
|---|---|---:|---:|---|---|
| `get_checksum` | **public** | `L43` | `3` | `(file_path, buffer_size) -> str` | - |
| `download_and_extract` | **public** | `L54` | `9` | `(data_home, url, remove_tar_file, check_sum, zenodo_token) -> None` | - |
| `create_inverse_vocab` | **public** | `L97` | `3` | `(vocab) -> Dict` | - |
| `create_program2channel_vocab` | **public** | `L105` | `6` | `(program_vocab, drum_program, force_assign_13_ch) -> Any` | Create a direct map for programs to indices, instrument groups, and primary programs. |
| `write_model_output_as_npy` | **public** | `L157` | `1` | `(data, output_dir, track_id) -> Any` | - |
| `write_model_output_as_midi` | **public** | `L164` | `5` | `(notes, output_dir, track_id, output_inverse_vocab, output_dir_suffix) -> None` | - |
| `write_err_cnt_as_json` | **public** | `L196` | `4` | `(track_id, output_dir, output_dir_suffix, note_err_cnt, note_event_err_cnt) -> Any` | - |
| `merge_file_lists` | **public** | `L273` | `3` | `(file_lists) -> Dict[int, Any]` | Merge file lists from different datasets, and return a reindexed dictionary of file list. |
| `merge_splits` | **public** | `L285` | `8` | `(splits, dataset_name) -> Dict[int, Any]` | merge_splits: |
| `reindex_file_list_keys` | **public** | `L320` | `2` | `(file_list) -> Dict[int, Any]` | Reindex file list keys from 0 to total count. |
| `remove_ids_from_file_list` | **public** | `L328` | `10` | `(file_list, selected_ids, reindex) -> Dict[int, Any]` | Remove selected ids from file list. |
| `deduplicate_splits` | **public** | `L354` | `12` | `(split_a, split_b, dataset_name, reindex) -> Dict[int, Any]` | Remove overlapping splits in file_list A with splits from file_list B, and return a reindexed dictionary of files. |
| `merge_vocab` | **public** | `L401` | `4` | `(vocab_list) -> Dict[str, Any]` | Merge file lists from different datasets, and return a reindexed dictionary of file list. |
| `assert_note_events_almost_equal` | **public** | `L412` | `4` | `(actual_note_events, predicted_note_events, ignore_time, ignore_activity, delta) -> Any` | Asserts that the given lists of Note instances are equal up to a small floating-point tolerance, similar to `assertAlmostEqual` of `unitt... |
| `str2bool` | **public** | `L449` | `3` | `(v) -> Any` | Converts a string value to a boolean value. |
| `freq_to_midi` | **public** | `L470` | `1` | `(freq) -> Any` | - |
| `dict_iterator` | **public** | `L474` | `3` | `(d) -> Any` | This function is used to iterate over a dictionary of lists. |
| `extend_dict` | **public** | `L483` | `2` | `(dict1, dict2) -> None` | Extends the lists in dict1 with the corresponding lists in dict2. |

---

**Navigation:** [Wiki Home](Home.md) | Prev: [57. Vendored Transkun V2 Architecture & Semi-CRF](57-Vendored-Transkun-V2-Architecture-And-SemiCRF.md)
