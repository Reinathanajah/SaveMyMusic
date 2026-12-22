# Copyright 2024 The YourMT3 Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Please see the details in the LICENSE file.
"""t5mod_helper.py — Autoregressive task-conditioned decoder loop for YourMT3."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

if TYPE_CHECKING:
    from engine.neural.yourmt3.model.t5mod import MultiChannelT5Decoder, T5DecoderYMT3

_LOGGER = logging.getLogger(__name__)
_DEFAULT_MAX_LENGTH = 1024
_TIED_EMBED_EXPONENT = -0.5


def _compute_scaled_logits(
    lm_head: nn.Module,
    dec_hs: torch.FloatTensor,
    apply_tied_scaling: bool,
) -> torch.FloatTensor:
    """Apply `d_model**-0.5` pre-LMHead scaling when tied scaling is active to match `YourMT3.forward()`."""
    tied_flag = getattr(lm_head, "tie_word_embeddings", None)
    if apply_tied_scaling and (tied_flag is True or tied_flag is None):
        d_model = float(getattr(lm_head, "d_model", dec_hs.shape[-1]))
        if d_model <= 0.0:
            raise ValueError(f"lm_head d_model must be > 0, got {d_model}")
        dec_hs = dec_hs * (d_model ** _TIED_EMBED_EXPONENT)
    return lm_head(dec_hs)


def _safe_argmax(logits: torch.FloatTensor) -> torch.LongTensor:
    """Compute argmax along the vocab dimension without letting NaN entries hijack selection."""
    safe = torch.where(torch.isnan(logits), torch.full_like(logits, float("-inf")), logits)
    return safe.argmax(dim=-1)


def _gather_selected_log_probs(
    logits: torch.FloatTensor,
    selected_ids: torch.LongTensor,
) -> torch.FloatTensor:
    """Compute exact per-token log-probabilities from calibrated pre-processor logits."""
    safe = torch.where(torch.isnan(logits), torch.full_like(logits, float("-inf")), logits)
    log_probs = F.log_softmax(safe.float(), dim=-1)
    return log_probs.gather(-1, selected_ids.unsqueeze(-1)).squeeze(-1)


def _validate_generate_inputs(
    decoder_type: str,
    encoder_hidden_states: torch.FloatTensor,
    eos_id: Optional[int],
    pad_id: Optional[int],
    decoder_start_token_id: Optional[int],
) -> tuple[int, ...]:
    """Validate decoder_type, encoder tensor rank, and special token IDs upfront."""
    if decoder_type == "t5":
        if encoder_hidden_states.dim() != 3:
            raise ValueError(f"decoder_type='t5' requires 3D encoder_hidden_states, got {encoder_hidden_states.dim()}D")
        batch_dims: tuple[int, ...] = (int(encoder_hidden_states.shape[0]),)
    elif decoder_type == "multi-t5":
        if encoder_hidden_states.dim() != 4:
            raise ValueError(
                f"decoder_type='multi-t5' requires 4D encoder_hidden_states, got {encoder_hidden_states.dim()}D"
            )
        batch_dims = (int(encoder_hidden_states.shape[0]), int(encoder_hidden_states.shape[1]))
    else:
        raise ValueError(f"decoder_type {decoder_type} is not supported.")

    if eos_id is not None and pad_id is None:
        raise ValueError("If `eos_id` is defined, `pad_id` must also be defined.")
    if decoder_start_token_id is None:
        raise ValueError("`decoder_start_token_id` must not be None.")
    return batch_dims


def _prepare_prefix_and_input(
    prefix_ids: Optional[torch.LongTensor],
    batch_dims: tuple[int, ...],
    decoder_start_token_id: int,
    device: torch.device,
) -> tuple[Optional[torch.LongTensor], torch.LongTensor, int]:
    """Build `<bos>` or `<bos> + prefix_ids` on `device` without dropping the final prefix token."""
    bos = torch.full((*batch_dims, 1), decoder_start_token_id, dtype=torch.long, device=device)
    if prefix_ids is None or prefix_ids.numel() == 0:
        return None, bos, 0
    prefix = prefix_ids.to(device=device, dtype=torch.long)
    if prefix.dim() != len(batch_dims) + 1 or tuple(prefix.shape[:-1]) != batch_dims:
        raise ValueError(f"prefix_ids shape {tuple(prefix.shape)} incompatible with batch dims {batch_dims}")
    return prefix, torch.cat((bos, prefix), dim=-1), int(prefix.shape[-1])


def _run_decoder_step(
    decoder: Any,
    embed_tokens: nn.Embedding,
    dec_input_ids: torch.LongTensor,
    encoder_hidden_states: torch.FloatTensor,
    past_key_values: Any,
) -> tuple[torch.FloatTensor, Any]:
    """Execute one cached decoder forward step and enforce non-None `past_key_values`."""
    dec_inputs_embeds = embed_tokens(dec_input_ids)
    kwargs: dict[str, Any] = {
        "inputs_embeds": dec_inputs_embeds,
        "encoder_hidden_states": encoder_hidden_states,
        "use_cache": True,
        "return_dict": False,
    }
    if past_key_values is not None:
        kwargs["past_key_values"] = past_key_values
    out = decoder(**kwargs)
    if not isinstance(out, tuple) or len(out) < 2 or out[1] is None:
        raise RuntimeError("Decoder did not return valid `past_key_values` with `use_cache=True`.")
    dec_hs, new_pkv = out[0], out[1]
    return dec_hs[..., -1:, :], new_pkv


def _select_and_mask_step(
    lm_head: nn.Module,
    step_hs: torch.FloatTensor,
    step_idx: int,
    apply_tied_scaling: bool,
    logit_processor: Optional[Callable[[torch.FloatTensor, int], torch.FloatTensor]],
    on_step_selected: Optional[Callable[[torch.LongTensor, torch.FloatTensor, int], None]],
    return_token_log_probs: bool,
    unfinished: torch.LongTensor,
    eos_id: Optional[int],
    pad_id: Optional[int],
) -> tuple[torch.LongTensor, Optional[torch.FloatTensor], torch.LongTensor]:
    """Project logits, score pre-processor log-probs, mask finished sequences via `torch.where`, then notify callback."""
    raw_logits = _compute_scaled_logits(lm_head, step_hs, apply_tied_scaling)
    proc_logits = logit_processor(raw_logits, step_idx) if logit_processor is not None else raw_logits
    step_ids = _safe_argmax(proc_logits)
    step_lps = _gather_selected_log_probs(raw_logits, step_ids) if return_token_log_probs else None

    next_unfinished = unfinished
    if eos_id is not None:
        active = unfinished.bool()
        step_ids = torch.where(active, step_ids, torch.full_like(step_ids, int(pad_id)))
        if step_lps is not None:
            step_lps = torch.where(active, step_lps, torch.zeros_like(step_lps))
        next_unfinished = unfinished * step_ids.ne(eos_id).long()

    if on_step_selected is not None:
        on_step_selected(step_ids, proc_logits, step_idx)
    return step_ids, step_lps, next_unfinished


def _cache_seq_len(past_key_values: Any) -> int:
    if hasattr(past_key_values, "get_seq_length"):
        return int(past_key_values.get_seq_length())
    if isinstance(past_key_values, (tuple, list)) and past_key_values and isinstance(past_key_values[0], (tuple, list)):
        return int(past_key_values[0][0].shape[2])
    return 0


def _empty_result(
    batch_dims: tuple[int, ...],
    device: torch.device,
    return_token_log_probs: bool,
) -> Union[torch.LongTensor, Tuple[torch.LongTensor, torch.FloatTensor]]:
    empty_ids = torch.empty((*batch_dims, 0), dtype=torch.long, device=device)
    if return_token_log_probs:
        return empty_ids, torch.empty((*batch_dims, 0), dtype=torch.float32, device=device)
    return empty_ids


def _should_stop(stop_at_eos: bool, eos_id: Optional[int], unfinished: torch.LongTensor) -> bool:
    return bool(stop_at_eos and eos_id is not None and (unfinished == 0).all().item())


def _init_generation_buffers(
    batch_dims: tuple[int, ...],
    max_length: int,
    prefix: Optional[torch.LongTensor],
    eos_id: Optional[int],
    return_token_log_probs: bool,
    device: torch.device,
) -> tuple[torch.LongTensor, Optional[torch.FloatTensor], torch.LongTensor, int]:
    out_ids = torch.empty((*batch_dims, max_length), dtype=torch.long, device=device)
    out_lps = torch.empty((*batch_dims, max_length), dtype=torch.float32, device=device) if return_token_log_probs else None
    unfinished = torch.ones((*batch_dims, 1), dtype=torch.long, device=device)
    if prefix is None:
        return out_ids, out_lps, unfinished, 0
    prefix_len = int(prefix.shape[-1])
    out_ids[..., :prefix_len] = prefix
    if out_lps is not None:
        out_lps[..., :prefix_len] = 0.0
    if eos_id is not None:
        unfinished = (~prefix.eq(eos_id).any(dim=-1, keepdim=True)).long()
    return out_ids, out_lps, unfinished, prefix_len


@torch.inference_mode()
def task_cond_dec_generate(
    decoder: Union[T5DecoderYMT3, MultiChannelT5Decoder],
    decoder_type: Literal["t5", "multi-t5"],
    embed_tokens: nn.Embedding,
    lm_head: nn.Module,
    encoder_hidden_states: torch.FloatTensor,
    shift_right_fn: Optional[Callable] = None,
    prefix_ids: Optional[torch.LongTensor] = None,
    max_length: int = _DEFAULT_MAX_LENGTH,
    stop_at_eos: bool = True,
    eos_id: Optional[int] = 1,
    pad_id: Optional[int] = 0,
    decoder_start_token_id: Optional[int] = 0,
    debug: bool = False,
    logit_processor: Optional[Callable[[torch.FloatTensor, int], torch.FloatTensor]] = None,
    on_step_selected: Optional[Callable[[torch.LongTensor, torch.FloatTensor, int], None]] = None,
    apply_tied_scaling: bool = True,
    return_token_log_probs: bool = False,
) -> Union[torch.LongTensor, Tuple[torch.LongTensor, torch.FloatTensor]]:
    """
    Generate token sequences via task-conditioned autoregressive decoding.

    Args:
        decoder: `T5DecoderYMT3` or `MultiChannelT5Decoder` instance.
        decoder_type: `"t5"` (3D encoder hidden states) or `"multi-t5"` (4D).
        embed_tokens: Decoder token embedding layer.
        lm_head: Language model projection head.
        encoder_hidden_states: `(B, T, D)` for `"t5"` or `(B, C, T, D)` for `"multi-t5"`.
        shift_right_fn: Preserved for caller signature compatibility.
        prefix_ids: Optional `(B, L_p)` or `(B, C, L_p)` conditioning prefix tokens.
        max_length: Maximum total output sequence length including prefix.
        stop_at_eos: Stop early once every active sequence in the batch has emitted `eos_id`.
        eos_id: End-of-sequence token ID (`None` disables EOS stopping/masking).
        pad_id: Padding token ID (required whenever `eos_id` is not `None`).
        decoder_start_token_id: Initial `<bos>` token ID.
        debug: Emit per-step cache length diagnostics via `logging`.
        logit_processor: Optional callback `(logits, step_idx) -> logits` applied before selection.
        on_step_selected: Optional callback `(step_ids, logits, step_idx)` invoked after PAD masking.
        apply_tied_scaling: Apply `d_model**-0.5` pre-LMHead scaling to match `YourMT3.forward()`.
        return_token_log_probs: When `True`, return `(pred_ids, pred_log_probs)` from raw pre-processor logits.

    Returns:
        `pred_ids` of shape `(B, L)` or `(B, C, L)`, or `(pred_ids, pred_log_probs)` when `return_token_log_probs=True`.
    """
    _ = shift_right_fn
    device = encoder_hidden_states.device
    batch_dims = _validate_generate_inputs(decoder_type, encoder_hidden_states, eos_id, pad_id, decoder_start_token_id)
    if max_length <= 0 or any(dim == 0 for dim in batch_dims):
        return _empty_result(batch_dims, device, return_token_log_probs)

    prefix, dec_input_ids, prefix_len = _prepare_prefix_and_input(
        prefix_ids, batch_dims, int(decoder_start_token_id), device
    )
    if prefix is not None and prefix_len >= max_length:
        trimmed = prefix[..., :max_length]
        if return_token_log_probs:
            return trimmed, torch.zeros(trimmed.shape, dtype=torch.float32, device=device)
        return trimmed

    out_ids, out_lps, unfinished, pos = _init_generation_buffers(
        batch_dims, max_length, prefix, eos_id, return_token_log_probs, device
    )
    past_key_values: Any = None
    for step_idx in range(max_length - prefix_len):
        if debug and step_idx > 0:
            _LOGGER.debug("step=%d pkv_len=%d pos=%d", step_idx, _cache_seq_len(past_key_values), pos)
        step_hs, past_key_values = _run_decoder_step(
            decoder, embed_tokens, dec_input_ids, encoder_hidden_states, past_key_values
        )
        step_ids, step_lps, unfinished = _select_and_mask_step(
            lm_head, step_hs, step_idx, apply_tied_scaling, logit_processor, on_step_selected,
            return_token_log_probs, unfinished, eos_id, pad_id,
        )
        out_ids[..., pos : pos + 1] = step_ids
        if out_lps is not None and step_lps is not None:
            out_lps[..., pos : pos + 1] = step_lps
        pos += 1
        dec_input_ids = step_ids
        if _should_stop(stop_at_eos, eos_id, unfinished):
            break

    final_ids = out_ids[..., :pos]
    if out_lps is not None:
        return final_ids, out_lps[..., :pos]
    return final_ids
