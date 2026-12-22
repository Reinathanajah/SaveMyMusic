# Copyright 2024 The YourMT3 Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Please see the details in the LICENSE file.
"""YourMT3 model: multi-task music transcription Transformer.

Defines the YourMT3 nn.Module (spectrogram frontend -> pre-encoder ->
T5/PerceiverTF/Conformer encoder -> T5/multi-T5 decoder -> LM head, per
model_cfg) and its forward/encode_audio/project_enc_raw/decode_from_enc_hs/
inference/inference_file methods.

Reads: model/lightning_shim.py, model/t5mod.py, model/perceiver_mod.py,
model/conformer_mod.py, config/config.py, utils/task_manager.py.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange
from torch.nn import CrossEntropyLoss
from transformers import T5Config

from engine.neural.yourmt3.config.config import T5_BASE_CFG
from engine.neural.yourmt3.config.config import audio_cfg as default_audio_cfg
from engine.neural.yourmt3.config.config import model_cfg as default_model_cfg
from engine.neural.yourmt3.config.config import shared_cfg as default_shared_cfg
from engine.neural.yourmt3.model.conformer_helper import ConformerYMT3Config
from engine.neural.yourmt3.model.conformer_mod import ConformerYMT3Encoder
from engine.neural.yourmt3.model.conv_block import (
    PreEncoderBlockHFTT,
    PreEncoderBlockRes3B,
    PreEncoderBlockRes3BHFTT,
)
from engine.neural.yourmt3.model.lightning_shim import LightningModuleShim
from engine.neural.yourmt3.model.lm_head import LMHead
from engine.neural.yourmt3.model.perceiver_helper import PerceiverTFConfig
from engine.neural.yourmt3.model.perceiver_mod import PerceiverTFEncoder
from engine.neural.yourmt3.model.projection_layer import (
    MultiChannelLinearProjection,
    get_multi_channel_projection_layer,
    get_projection_layer,
)
from engine.neural.yourmt3.model.spectrogram import get_spectrogram_layer_from_audio_cfg
from engine.neural.yourmt3.model.t5mod import MultiChannelT5Decoder, T5DecoderYMT3, T5EncoderYMT3
from engine.neural.yourmt3.model.t5mod_helper import task_cond_dec_generate
from engine.neural.yourmt3.utils.task_manager import TaskManager
from engine.neural.yourmt3.utils.utils import create_inverse_vocab

_VALID_ENCODERS = ("t5", "perceiver-tf", "conformer")
_VALID_DECODERS = ("t5", "multi-t5")
_NONE_STRINGS = (None, "none", "None", "0")
_MAX_POS_HEADROOM = 10
_PAD_IGNORE_INDEX = -100


def _resolve_pre_types(model_cfg: Dict[str, Any], encoder_type: str, decoder_type: str) -> tuple[Optional[str], Optional[str]]:
    pre_enc = model_cfg["pre_encoder_type"]
    if pre_enc == "default":
        pre_enc = (model_cfg.get("pre_encoder_type_default") or {}).get(encoder_type)
    elif pre_enc in _NONE_STRINGS:
        pre_enc = None
    model_cfg["pre_encoder_type"] = pre_enc

    pre_dec = model_cfg["pre_decoder_type"]
    if pre_dec == "default":
        enc_defaults = (model_cfg.get("pre_decoder_type_default") or {}).get(encoder_type) or {}
        pre_dec = enc_defaults.get(decoder_type)
    elif pre_dec in _NONE_STRINGS:
        pre_dec = None
    model_cfg["pre_decoder_type"] = pre_dec
    return pre_enc, pre_dec


def _build_pre_encoder(
    pre_encoder_type: Optional[str],
    model_cfg: Dict[str, Any],
    spec_output_shape: Tuple[int, int],
) -> tuple[nn.Sequential, Tuple[int, ...]]:
    pre_encoder = nn.Sequential()
    if pre_encoder_type in ("conv", "conv1d_t", "conv1d_f"):
        kernel_map = {"conv": (3, 3), "conv1d_t": (3, 1), "conv1d_f": (1, 3)}
        pre_encoder.append(
            PreEncoderBlockRes3B(
                1,
                model_cfg["conv_out_channels"],
                kernel_size=kernel_map[pre_encoder_type],
                avp_kernerl_size=(1, 2),
                activation="relu",
            )
        )
        return pre_encoder, (spec_output_shape[0], spec_output_shape[1] // 8, model_cfg["conv_out_channels"])
    if pre_encoder_type == "hftt":
        pre_encoder.append(PreEncoderBlockHFTT())
        return pre_encoder, (spec_output_shape[0], spec_output_shape[1], 128)
    if pre_encoder_type == "res3b_hftt":
        pre_encoder.append(PreEncoderBlockRes3BHFTT())
        return pre_encoder, (spec_output_shape[0], spec_output_shape[1] // 8, 128)
    return pre_encoder, spec_output_shape


def _resolve_auto_dims(
    model_cfg: Dict[str, Any],
    encoder_type: str,
    encoder_config: Dict[str, Any],
    decoder_config: Dict[str, Any],
    pre_enc_output_shape: Tuple[int, ...],
    task_manager: TaskManager,
) -> None:
    if model_cfg["d_feat"] == "auto":
        use_ch = encoder_type == "perceiver-tf" and encoder_config["attention_to_channel"] is True
        model_cfg["d_feat"] = pre_enc_output_shape[-2] if use_ch else pre_enc_output_shape[-1]

    if encoder_type == "perceiver-tf" and isinstance(encoder_config["d_model"], str):
        if encoder_config["d_model"] == "q":
            encoder_config["d_model"] = encoder_config["d_latent"]
        elif encoder_config["d_model"] == "kv":
            encoder_config["d_model"] = model_cfg["d_feat"]
        else:
            raise ValueError(f"Unknown d_model: {encoder_config['d_model']}")

    if model_cfg["vocab_size"] == "auto":
        model_cfg["vocab_size"] = task_manager.num_tokens

    if model_cfg["num_max_positions"] == "auto":
        base_len = max(
            int(model_cfg["feat_length"]),
            int(model_cfg["event_length"]),
            int(task_manager.max_total_token_length),
        )
        model_cfg["num_max_positions"] = base_len + int(task_manager.max_task_token_length) + _MAX_POS_HEADROOM
    elif not isinstance(model_cfg["num_max_positions"], int):
        raise ValueError(f"num_max_positions must be int or 'auto', got {model_cfg['num_max_positions']!r}")

    if encoder_type in ("t5", "conformer"):
        encoder_config["num_max_positions"] = model_cfg["num_max_positions"]
    else:
        encoder_config["num_max_positions"] = model_cfg["feat_length"]
    decoder_config["num_max_positions"] = model_cfg["num_max_positions"]
    encoder_config["vocab_size"] = decoder_config["vocab_size"] = model_cfg["vocab_size"]


def _build_pre_decoder(
    encoder_type: str,
    decoder_type: str,
    pre_decoder_type: Optional[str],
    encoder_config: Dict[str, Any],
    decoder_config: Dict[str, Any],
    pre_enc_output_shape: Tuple[int, ...],
) -> tuple[nn.Sequential, Dict[str, Tuple[int, ...]]]:
    pre_decoder = nn.Sequential()
    shapes: Dict[str, Tuple[int, ...]] = {}
    if encoder_type == "perceiver-tf" and decoder_type == "t5":
        t = pre_enc_output_shape[0]
        enc_shape = (t, encoder_config["num_latents"], encoder_config["d_latent"])
        dec_shape = (t, decoder_config["d_model"])
        pre_decoder.append(get_projection_layer(input_shape=enc_shape, output_shape=dec_shape, proj_type=pre_decoder_type))
        shapes = {
            "pre_encoder_output_shape": pre_enc_output_shape,
            "encoder_output_shape": enc_shape,
            "decoder_input_shape": dec_shape,
        }
        return pre_decoder, shapes
    if encoder_type in ("t5", "conformer") and decoder_type == "t5":
        return pre_decoder, shapes
    if encoder_type == "perceiver-tf" and decoder_type == "multi-t5":
        if encoder_config["num_latents"] % decoder_config["num_channels"] != 0:
            raise ValueError("num_latents must be divisible by num_channels for multi-t5")
        latent_dim = encoder_config.get("d_latent", encoder_config["d_model"])
        enc_shape = (encoder_config["num_latents"], latent_dim)
        dec_shape = (decoder_config["num_channels"], decoder_config["d_model"])
        pre_decoder.append(
            get_multi_channel_projection_layer(input_shape=enc_shape, output_shape=dec_shape, proj_type=pre_decoder_type)
        )
        return pre_decoder, shapes
    raise NotImplementedError(f"Encoder type {encoder_type} and decoder type {decoder_type} is not implemented yet.")


def _codec_token_id(task_manager: Any, attr: str, default: int) -> int:
    codec = getattr(getattr(task_manager, "tokenizer", None), "codec", None)
    val = getattr(codec, attr, None)
    return int(val) if isinstance(val, int) else default


class YourMT3(LightningModuleShim):
    """YourMT3 multi-task music transcription Transformer (inference-only LightningModuleShim)."""

    def __init__(
        self,
        audio_cfg: Optional[Dict] = None,
        model_cfg: Optional[Dict] = None,
        shared_cfg: Optional[Dict] = None,
        pretrained: bool = False,
        task_manager: Optional[TaskManager] = None,
        eval_subtask_key: Optional[str] = "default",
        eval_vocab: Optional[Dict] = None,
        eval_drum_vocab: Optional[Dict] = None,
        write_output_dir: Optional[str] = None,
        write_output_vocab: Optional[Dict] = None,
        onset_tolerance: float = 0.05,
        test_pitch_shift_layer: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        _ = (eval_subtask_key, eval_vocab, eval_drum_vocab, onset_tolerance, kwargs)
        if pretrained is True:
            raise NotImplementedError("Pretrained model is not supported in this version.")
        if test_pitch_shift_layer is not None:
            raise NotImplementedError("test_pitch_shift_layer is not supported in inference-only builds.")
        self.test_pitch_shift_layer = None

        model_cfg = copy.deepcopy(default_model_cfg if model_cfg is None else model_cfg)
        audio_cfg = copy.deepcopy(default_audio_cfg if audio_cfg is None else audio_cfg)
        shared_cfg = copy.deepcopy(default_shared_cfg if shared_cfg is None else shared_cfg)

        self.spectrogram, spec_output_shape = get_spectrogram_layer_from_audio_cfg(audio_cfg)
        model_cfg["feat_length"] = spec_output_shape[0]

        self.task_manager = TaskManager() if task_manager is None else task_manager
        self.max_total_token_length = self.task_manager.max_total_token_length
        self.use_task_cond_encoder = bool(model_cfg["use_task_conditional_encoder"])
        self.use_task_cond_decoder = bool(model_cfg["use_task_conditional_decoder"])

        self.encoder_type = model_cfg["encoder_type"]
        self.decoder_type = model_cfg["decoder_type"]
        if self.encoder_type not in _VALID_ENCODERS:
            raise ValueError(f"Unsupported encoder_type: {self.encoder_type!r}")
        if self.decoder_type not in _VALID_DECODERS:
            raise ValueError(f"Unsupported decoder_type: {self.decoder_type!r}")

        encoder_config = model_cfg["encoder"][self.encoder_type]
        decoder_config = model_cfg["decoder"][self.decoder_type]
        self.pre_encoder_type, self.pre_decoder_type = _resolve_pre_types(model_cfg, self.encoder_type, self.decoder_type)
        self.pre_encoder, pre_enc_shape = _build_pre_encoder(self.pre_encoder_type, model_cfg, spec_output_shape)
        _resolve_auto_dims(model_cfg, self.encoder_type, encoder_config, decoder_config, pre_enc_shape, self.task_manager)

        self.pre_decoder, shapes = _build_pre_decoder(
            self.encoder_type, self.decoder_type, self.pre_decoder_type, encoder_config, decoder_config, pre_enc_shape
        )
        for attr_name, shape_val in shapes.items():
            setattr(self, attr_name, shape_val)

        self.audio_cfg = audio_cfg
        self.model_cfg = model_cfg
        self.shared_cfg = shared_cfg

        self.encoder: Any = None
        self.decoder: Any = None
        self.lm_head = LMHead(decoder_config, 1.0, model_cfg["tie_word_embeddings"])
        self.embed_tokens = nn.Embedding(decoder_config["vocab_size"], decoder_config["d_model"])
        self.embed_tokens.weight.data.normal_(mean=0.0, std=1.0)
        self.shift_right_fn: Any = None
        self.set_encoder_decoder()
        self._init_midi_vocab(write_output_dir, write_output_vocab)

    def _init_midi_vocab(self, write_output_dir: Optional[str], write_output_vocab: Optional[Dict]) -> None:
        if write_output_dir is None and write_output_vocab is None:
            return
        if write_output_vocab is None:
            from engine.neural.yourmt3.config.vocabulary import program_vocab_presets

            self.midi_output_vocab = program_vocab_presets["mt3_full_plus"]
        else:
            self.midi_output_vocab = copy.deepcopy(write_output_vocab)
        self.midi_output_inverse_vocab = create_inverse_vocab(self.midi_output_vocab)

    def set_encoder_decoder(self) -> None:
        """Instantiate encoder, decoder, and `shift_right_fn` from `self.model_cfg`."""
        t5_basename = self.model_cfg["t5_basename"]
        if t5_basename in T5_BASE_CFG:
            t5_config = T5Config(**T5_BASE_CFG[t5_basename])
        else:
            t5_config = T5Config.from_pretrained(t5_basename)

        if self.encoder_type == "t5":
            self.encoder = T5EncoderYMT3(self.model_cfg["encoder"]["t5"], t5_config)
        elif self.encoder_type == "perceiver-tf":
            perceivertf_config = PerceiverTFConfig()
            perceivertf_config.update(self.model_cfg["encoder"]["perceiver-tf"])
            self.encoder = PerceiverTFEncoder(perceivertf_config)
        elif self.encoder_type == "conformer":
            conformer_config = ConformerYMT3Config()
            conformer_config.update(self.model_cfg["encoder"]["conformer"])
            self.encoder = ConformerYMT3Encoder(conformer_config)

        if self.decoder_type == "t5":
            self.decoder = T5DecoderYMT3(self.model_cfg["decoder"]["t5"], t5_config)
        elif self.decoder_type == "multi-t5":
            self.decoder = MultiChannelT5Decoder(self.model_cfg["decoder"]["multi-t5"], t5_config)

        self.shift_right_fn = self.decoder._shift_right

    def forward(
        self,
        x: torch.FloatTensor,
        target_tokens: torch.LongTensor,
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        """Teacher-forced forward pass returning `{'logits': ..., 'loss': ...}` without all-PAD NaN."""
        _ = kwargs
        x = self.pre_encoder(self.spectrogram(x))
        enc_hs = self.pre_decoder(self.encoder(inputs_embeds=x)["last_hidden_state"])

        labels = target_tokens
        if self.decoder_type == "t5" and labels.dim() == 3 and labels.shape[1] == 1:
            labels = labels.squeeze(1)

        dec_input_ids = self.shift_right_fn(labels)
        dec_inputs_embeds = self.embed_tokens(dec_input_ids)
        dec_hs, _ = self.decoder(inputs_embeds=dec_inputs_embeds, encoder_hidden_states=enc_hs, return_dict=False)

        if self.model_cfg["tie_word_embeddings"] is True:
            dec_hs = dec_hs * (self.model_cfg["decoder"][self.decoder_type]["d_model"] ** -0.5)

        logits = self.lm_head(dec_hs)
        pad_id = _codec_token_id(self.task_manager, "pad_id", 0)
        masked_labels = labels.masked_fill(labels == pad_id, value=_PAD_IGNORE_INDEX)
        if bool((masked_labels != _PAD_IGNORE_INDEX).any().item()):
            loss_fct = CrossEntropyLoss(ignore_index=_PAD_IGNORE_INDEX)
            loss = loss_fct(logits.reshape(-1, logits.size(-1)), masked_labels.reshape(-1))
        else:
            loss = logits.sum() * 0.0
        return {"logits": logits, "loss": loss}

    def encode_audio(
        self,
        x: torch.FloatTensor,
        task_tokens: Optional[torch.LongTensor] = None,
    ) -> torch.FloatTensor:
        """Run spectrogram -> pre_encoder -> encoder and return pre-`pre_decoder` `enc_raw`."""
        x = self.pre_encoder(self.spectrogram(x))
        if task_tokens is not None and task_tokens.numel() > 0 and self.use_task_cond_encoder is True:
            task_embed = self.embed_tokens(task_tokens.to(device=x.device, dtype=torch.long))
            if x.dim() == 3 and task_embed.dim() == 4 and task_embed.shape[1] == 1:
                task_embed = task_embed.squeeze(1)
            if x.dim() != task_embed.dim() or x.shape[-1] != task_embed.shape[-1]:
                raise ValueError(
                    f"Task-conditioned encoder mismatch: x shape {tuple(x.shape)} vs task_embed shape {tuple(task_embed.shape)}"
                )
            x = torch.cat([task_embed, x], dim=1)
        return self.encoder(inputs_embeds=x)["last_hidden_state"]

    def _project_multi_channel(
        self,
        proj: nn.Module,
        enc_raw: torch.FloatTensor,
        active_channels: Optional[List[int]],
    ) -> torch.FloatTensor:
        group_sz = int(getattr(proj, "in_ch_per_group", 0))
        if group_sz <= 0 or enc_raw.dim() != 4 or int(enc_raw.shape[2]) % group_sz != 0:
            raise ValueError(
                f"enc_raw shape {tuple(enc_raw.shape)} channel dim must be divisible by in_ch_per_group={group_sz}"
            )
        total_ch = int(enc_raw.shape[2]) // group_sz
        if active_channels is None:
            if type(proj) is MultiChannelLinearProjection:
                grouped = rearrange(enc_raw, "b t (c1 c2) d -> b c1 t (c2 d)", c1=total_ch, c2=group_sz)
                return proj.linear(grouped)
            return proj(enc_raw)
        if len(active_channels) == 0:
            out_dim = int(getattr(proj, "out_dim", int(enc_raw.shape[-1]) * group_sz))
            return enc_raw.new_empty((enc_raw.shape[0], 0, enc_raw.shape[1], out_dim))
        ch_list = [int(ch) for ch in active_channels]
        if any(ch < 0 or ch >= total_ch for ch in ch_list):
            raise IndexError(f"active_channels {ch_list} out of bounds for total_ch={total_ch}")
        if type(proj) is MultiChannelLinearProjection:
            latent_idx = [i for ch in ch_list for i in range(ch * group_sz, (ch + 1) * group_sz)]
            sliced = enc_raw.index_select(dim=2, index=torch.tensor(latent_idx, dtype=torch.long, device=enc_raw.device))
            grouped = rearrange(sliced, "b t (c1 c2) d -> b c1 t (c2 d)", c1=len(ch_list), c2=group_sz)
            return proj.linear(grouped)
        enc_hs = proj(enc_raw)
        return enc_hs.index_select(dim=1, index=torch.tensor(ch_list, dtype=torch.long, device=enc_hs.device))

    def project_enc_raw(
        self,
        enc_raw: torch.FloatTensor,
        active_channels: Optional[List[int]] = None,
    ) -> torch.FloatTensor:
        """Project pre-`pre_decoder` `enc_raw` (`[B, T, K, D]`) into decoder `enc_hs` (`[B, C_act, T, D]`)."""
        if self.decoder_type == "multi-t5" and len(self.pre_decoder) == 1 and hasattr(self.pre_decoder[0], "in_ch_per_group"):
            return self._project_multi_channel(self.pre_decoder[0], enc_raw, active_channels)
        enc_hs = self.pre_decoder(enc_raw)
        if active_channels is not None and enc_hs.dim() == 4:
            if len(active_channels) == 0:
                return enc_hs.new_empty((enc_hs.shape[0], 0, enc_hs.shape[2], enc_hs.shape[3]))
            idx = torch.tensor([int(c) for c in active_channels], dtype=torch.long, device=enc_hs.device)
            enc_hs = enc_hs.index_select(dim=1, index=idx)
        return enc_hs

    def decode_from_enc_hs(
        self,
        enc_hs: torch.FloatTensor,
        task_tokens: Optional[torch.LongTensor] = None,
        max_token_length: Optional[int] = None,
        logit_processor: Optional[Any] = None,
        on_step_selected: Optional[Any] = None,
        return_token_log_probs: bool = False,
        apply_tied_scaling: bool = True,
    ) -> Any:
        """Run cached autoregressive decoding directly from projected `enc_hs` (`[B, C_act, T, D]`)."""
        if max_token_length is None:
            max_token_length = self.max_total_token_length
        prefix_ids = task_tokens if self.use_task_cond_decoder else None
        effective_tied = bool(apply_tied_scaling and self.model_cfg.get("tie_word_embeddings", True))
        res = task_cond_dec_generate(
            decoder=self.decoder,
            decoder_type=self.decoder_type,
            embed_tokens=self.embed_tokens,
            lm_head=self.lm_head,
            encoder_hidden_states=enc_hs,
            shift_right_fn=self.shift_right_fn,
            prefix_ids=prefix_ids,
            max_length=max_token_length,
            eos_id=_codec_token_id(self.task_manager, "eos_id", 1),
            pad_id=_codec_token_id(self.task_manager, "pad_id", 0),
            logit_processor=logit_processor,
            on_step_selected=on_step_selected,
            apply_tied_scaling=effective_tied,
            return_token_log_probs=return_token_log_probs,
        )
        if return_token_log_probs:
            pred_ids, pred_lps = res
            if pred_ids.dim() == 2:
                pred_ids, pred_lps = pred_ids.unsqueeze(1), pred_lps.unsqueeze(1)
            return pred_ids, pred_lps
        return res.unsqueeze(1) if res.dim() == 2 else res

    def inference(
        self,
        x: torch.FloatTensor,
        task_tokens: Optional[torch.LongTensor] = None,
        max_token_length: Optional[int] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Run cached autoregressive decoding from audio batch `x` (`(B, 1, T)`)."""
        _ = kwargs
        enc_raw = self.encode_audio(x, task_tokens=task_tokens)
        enc_hs = self.project_enc_raw(enc_raw)
        return self.decode_from_enc_hs(enc_hs=enc_hs, task_tokens=task_tokens, max_token_length=max_token_length)

    @torch.inference_mode()
    def inference_file(
        self,
        bsz: int,
        audio_segments: torch.FloatTensor,
        note_token_array: Optional[torch.LongTensor] = None,
        task_token_array: Optional[torch.LongTensor] = None,
    ) -> Tuple[List[np.ndarray], Optional[torch.Tensor]]:
        """Run batched autoregressive inference over segmented audio without retaining autograd graphs."""
        if bsz <= 0:
            raise ValueError(f"bsz must be > 0, got {bsz}")
        n_items = int(audio_segments.shape[0])
        if n_items == 0:
            return [], None
        if note_token_array is not None and int(note_token_array.shape[0]) != n_items:
            raise ValueError(f"note_token_array length {note_token_array.shape[0]} != n_items {n_items}")

        pred_token_array_file: List[np.ndarray] = []
        loss_acc: Optional[torch.Tensor] = None
        has_task = task_token_array is not None and task_token_array.numel() > 0

        for i in range(0, n_items, bsz):
            x = audio_segments[i : i + bsz].to(self.device)
            task_tokens = task_token_array[i : i + bsz].to(self.device) if has_task else None
            preds = self.inference(x, task_tokens).detach().cpu().numpy()
            if len(preds) != len(x):
                raise ValueError(f"preds: {len(preds)}, x: {len(x)}")
            pred_token_array_file.append(preds)

            if note_token_array is not None:
                target_tokens = note_token_array[i : i + bsz].to(self.device)
                batch_loss = self(x, target_tokens)["loss"] * (x.shape[0] / n_items)
                loss_acc = batch_loss if loss_acc is None else loss_acc + batch_loss

        return pred_token_array_file, loss_acc
