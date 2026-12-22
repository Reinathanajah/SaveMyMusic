from __future__ import annotations

import ast
import math
import pathlib
from typing import Any

import pytest
import torch
import torch.nn as nn

from engine.neural.yourmt3.model.t5mod_helper import (
    _compute_scaled_logits,
    task_cond_dec_generate,
)


class _DummyDecoder(nn.Module):
    """Minimal autoregressive dummy decoder tracking `inputs_embeds`, `use_cache`, and `past_key_values`."""

    def __init__(self, vocab_size: int = 16, d_model: int = 8, return_cache: bool = True) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.return_cache = return_cache
        self.received_use_cache: list[Any] = []
        self.received_seq_lens: list[int] = []
        self.received_token_ids: list[torch.Tensor] = []

    def forward(
        self,
        inputs_embeds: torch.FloatTensor,
        encoder_hidden_states: torch.FloatTensor,
        past_key_values: Any = None,
        use_cache: Any = None,
        return_dict: bool = False,
    ) -> tuple[torch.FloatTensor, Any]:
        self.received_use_cache.append(use_cache)
        self.received_seq_lens.append(int(inputs_embeds.shape[-2]))
        # Decode exact token IDs encoded by identity-like embed_tokens[:, 0]
        self.received_token_ids.append(inputs_embeds[..., 0].long().detach().clone())

        prev_len = int(past_key_values[0][0].shape[2]) if past_key_values is not None else 0
        new_len = prev_len + int(inputs_embeds.shape[-2])
        bsz = int(encoder_hidden_states.shape[0])
        pkv = ((torch.zeros(bsz, 1, new_len, self.d_model, device=inputs_embeds.device),),) if self.return_cache else None
        # Hidden state encodes step index so deterministic lm_head can emit predictable tokens
        hs = torch.zeros_like(inputs_embeds)
        hs[..., 0] = float(new_len)
        return hs, pkv


class _ScriptedLMHead(nn.Module):
    """Returns scripted per-step logits `[B, (C,) T, V]` for deterministic unit testing."""

    def __init__(self, step_logits: list[torch.Tensor], tie_word_embeddings: bool = False, d_model: int = 8) -> None:
        super().__init__()
        self.step_logits = step_logits
        self.tie_word_embeddings = tie_word_embeddings
        self.d_model = d_model
        self.call_idx = 0

    def forward(self, dec_hs: torch.FloatTensor) -> torch.FloatTensor:
        idx = min(self.call_idx, len(self.step_logits) - 1)
        self.call_idx += 1
        base = self.step_logits[idx].to(device=dec_hs.device, dtype=dec_hs.dtype)
        # Broadcast to dec_hs prefix shape `(..., T, V)`
        target_shape = (*dec_hs.shape[:-1], base.shape[-1])
        return base.expand(target_shape).clone()


def _make_identity_embed(vocab_size: int = 16, d_model: int = 8) -> nn.Embedding:
    emb = nn.Embedding(vocab_size, d_model)
    with torch.no_grad():
        emb.weight.zero_()
        emb.weight[:, 0] = torch.arange(vocab_size, dtype=torch.float32)
    return emb


def _shift_right_t5(input_ids: torch.LongTensor) -> torch.LongTensor:
    shifted = input_ids.new_zeros(input_ids.shape)
    shifted[..., 1:] = input_ids[..., :-1]
    return shifted


def test_fx81_prefix_ids_preserves_tokens_feeds_last_token_exact_length_and_eos() -> None:
    """[FX81.1 / F-01] prefix_ids preserves verbatim prefix, feeds ALL prefix tokens (incl. last), exact max_length, and EOS."""
    vocab, d_model = 16, 8
    emb = _make_identity_embed(vocab, d_model)
    enc = torch.zeros(1, 4, d_model)

    # Scripted logits always pick token 9
    logits9 = torch.full((1, 1, vocab), -5.0)
    logits9[0, 0, 9] = 5.0
    dec = _DummyDecoder(vocab, d_model)
    lm = _ScriptedLMHead([logits9])

    prefix = torch.tensor([[5, 6, 7]], dtype=torch.long)
    out = task_cond_dec_generate(
        decoder=dec,
        decoder_type="t5",
        embed_tokens=emb,
        lm_head=lm,
        encoder_hidden_states=enc,
        shift_right_fn=_shift_right_t5,
        prefix_ids=prefix,
        max_length=6,
        stop_at_eos=True,
        eos_id=1,
        pad_id=0,
        decoder_start_token_id=0,
    )
    # 1) Decoder Step 0 MUST have received [<bos>=0, 5, 6, 7] (last token 7 NOT dropped!)
    assert dec.received_token_ids[0][0].tolist() == [0, 5, 6, 7], f"Last prefix token dropped: {dec.received_token_ids[0]}"
    # 2) Output MUST preserve original prefix [5, 6, 7] verbatim + exact length 6
    assert out.shape == (1, 6), f"Off-by-one length: got {out.shape}, expected (1, 6)"
    assert out[0, :3].tolist() == [5, 6, 7], f"Prefix overwritten by argmax: {out[0].tolist()}"
    assert out[0, 3:].tolist() == [9, 9, 9]

    # 3) EOS already present inside prefix_ids MUST mark sequence finished immediately (no runaway tokens!)
    decEos = _DummyDecoder(vocab, d_model)
    lmEos = _ScriptedLMHead([logits9])
    prefixWithEos = torch.tensor([[1, 5, 6]], dtype=torch.long)
    outEos = task_cond_dec_generate(
        decoder=decEos,
        decoder_type="t5",
        embed_tokens=emb,
        lm_head=lmEos,
        encoder_hidden_states=enc,
        shift_right_fn=_shift_right_t5,
        prefix_ids=prefixWithEos,
        max_length=6,
        stop_at_eos=True,
        eos_id=1,
        pad_id=0,
    )
    # Must stop immediately after Step 0 and pad generated position (not emit token 9s!)
    assert 9 not in outEos[0].tolist(), f"EOS in prefix_ids ignored; emitted runaway tokens: {outEos[0].tolist()}"


def test_fx81_pre_processor_logprob_no_nan_inf_mask_nan_argmax_and_callback_order() -> None:
    """[FX81.2 / F-02, F-05] Pre-processor tokenLogProb, no -inf*0=NaN, NaN-safe argmax, and post-mask on_step_selected."""
    vocab, d_model = 8, 8
    emb = _make_identity_embed(vocab, d_model)
    enc = torch.zeros(2, 4, d_model)

    # Step 0: batch 0 emits EOS (1), batch 1 emits token 3 (with NaN at index 2 that MUST NOT hijack argmax!)
    step0 = torch.tensor([
        [[0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        [[1.0, 0.0, float("nan"), 5.0, 0.0, 0.0, 0.0, 0.0]],
    ])
    # Step 1: batch 0 is ALREADY finished, and raw logits give -inf everywhere except token 4 (or all -inf on token 4 -> -inf log_prob)
    # Batch 1 emits token 5 with moderate raw probability (~0.25), while logit_processor boosts token 5 by +50 (FSM/bias)
    step1 = torch.tensor([
        [[float("-inf")] * vocab],
        [[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]],
    ])
    # Step 2: batch 1 emits EOS (1)
    step2 = torch.tensor([
        [[0.0] * vocab],
        [[0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
    ])

    def _fsm_processor(logits: torch.FloatTensor, step_idx: int) -> torch.FloatTensor:
        if step_idx == 1:
            # Simulate FSM masking everything except token 5 with -1e9
            masked = torch.full_like(logits, -1e9)
            masked[..., 5] = logits[..., 5]
            return masked
        return logits

    callback_tokens: list[tuple[int, list[int]]] = []

    def _on_selected(step_ids: torch.LongTensor, _logits: torch.FloatTensor, step_idx: int) -> None:
        callback_tokens.append((step_idx, step_ids.squeeze(-1).tolist()))

    dec = _DummyDecoder(vocab, d_model)
    lm = _ScriptedLMHead([step0, step1, step2])

    pred_ids, pred_lps = task_cond_dec_generate(
        decoder=dec,
        decoder_type="t5",
        embed_tokens=emb,
        lm_head=lm,
        encoder_hidden_states=enc,
        shift_right_fn=_shift_right_t5,
        max_length=3,
        stop_at_eos=True,
        eos_id=1,
        pad_id=0,
        logit_processor=_fsm_processor,
        on_step_selected=_on_selected,
        return_token_log_probs=True,
    )

    # 1) NaN at index 2 on Step 0 batch 1 MUST NOT hijack argmax -> selects token 3, with finite log_prob
    assert pred_ids[1, 0].item() == 3, f"NaN hijacked argmax: got token {pred_ids[1, 0].item()}"
    assert math.isfinite(pred_lps[1, 0].item()), f"Non-finite log_prob on NaN-guarded row: {pred_lps[1, 0].item()}"

    # 2) Finished batch 0 at Step 1 had -inf logits: masked log_prob MUST be finite 0.0 (NO -inf*0=NaN!)
    assert pred_ids[0, 1].item() == 0
    assert pred_lps[0, 1].item() == 0.0 and not math.isnan(pred_lps[0, 1].item()), (
        f"IEEE-754 -inf*0=NaN leaked into finished sequence log_prob: {pred_lps[0, 1].item()}"
    )

    # 3) Batch 1 at Step 1: log_prob MUST be computed from RAW pre-processor logits, NOT post-FSM (~0.0)!
    expected_raw_lp = float(torch.log_softmax(step1[1, 0], dim=-1)[5].item())
    assert abs(pred_lps[1, 1].item() - expected_raw_lp) < 1e-5, (
        f"tokenLogProb double-counted/inflated by logit_processor: got {pred_lps[1, 1].item()}, expected {expected_raw_lp}"
    )

    # 4) on_step_selected MUST be called AFTER PAD masking: at step 1, finished batch 0 must report pad_id=0, NOT token 5!
    step1_cb = dict(callback_tokens)[1]
    assert step1_cb[0] == 0, f"on_step_selected ran BEFORE PAD masking: batch 0 saw {step1_cb[0]} instead of pad_id=0"


def test_fx81_guards_empty_bc_rank_use_cache_d_model_and_mccabe_cc() -> None:
    """[FX81.3 / F-03, F-04, H-01..H-04] Guards B=0/C=0/rank/max_length/pad_id, use_cache=True, d_model>0, & CC<=15."""
    vocab, d_model = 8, 8
    emb = _make_identity_embed(vocab, d_model)
    lm = _ScriptedLMHead([torch.zeros(1, 1, vocab)])

    # 1) B == 0 and C == 0 return empty tensors cleanly without RuntimeError
    dec = _DummyDecoder(vocab, d_model)
    out_b0, lp_b0 = task_cond_dec_generate(
        decoder=dec, decoder_type="t5", embed_tokens=emb, lm_head=lm,
        encoder_hidden_states=torch.zeros(0, 4, d_model), shift_right_fn=_shift_right_t5,
        max_length=5, return_token_log_probs=True,
    )
    assert out_b0.shape == (0, 0) and lp_b0.shape == (0, 0)

    out_c0 = task_cond_dec_generate(
        decoder=dec, decoder_type="multi-t5", embed_tokens=emb, lm_head=lm,
        encoder_hidden_states=torch.zeros(2, 0, 4, d_model), shift_right_fn=_shift_right_t5,
        max_length=5,
    )
    assert out_c0.shape == (2, 0, 0)

    # 2) Wrong rank (3D passed to multi-t5) raises ValueError instead of misinterpreting T as channels
    with pytest.raises(ValueError, match="4D"):
        task_cond_dec_generate(
            decoder=dec, decoder_type="multi-t5", embed_tokens=emb, lm_head=lm,
            encoder_hidden_states=torch.zeros(2, 110, d_model), shift_right_fn=_shift_right_t5,
            max_length=4,
        )

    # 3) max_length <= 0 returns empty without calling decoder; pad_id=None with eos_id=1 raises upfront
    dec_zero = _DummyDecoder(vocab, d_model)
    out_ml0 = task_cond_dec_generate(
        decoder=dec_zero, decoder_type="t5", embed_tokens=emb, lm_head=lm,
        encoder_hidden_states=torch.zeros(1, 4, d_model), shift_right_fn=_shift_right_t5,
        max_length=0,
    )
    assert out_ml0.shape == (1, 0) and len(dec_zero.received_use_cache) == 0

    with pytest.raises(ValueError, match="pad_id"):
        task_cond_dec_generate(
            decoder=dec, decoder_type="t5", embed_tokens=emb, lm_head=lm,
            encoder_hidden_states=torch.zeros(1, 4, d_model), shift_right_fn=_shift_right_t5,
            max_length=2, eos_id=1, pad_id=None,
        )

    # 4) Must pass use_cache=True and fail loud if decoder returns past_key_values=None (no memoryless hallucination!)
    dec_ok = _DummyDecoder(vocab, d_model, return_cache=True)
    task_cond_dec_generate(
        decoder=dec_ok, decoder_type="t5", embed_tokens=emb, lm_head=lm,
        encoder_hidden_states=torch.zeros(1, 4, d_model), shift_right_fn=_shift_right_t5,
        max_length=3, stop_at_eos=False,
    )
    assert dec_ok.received_use_cache == [True, True, True]

    dec_nocache = _DummyDecoder(vocab, d_model, return_cache=False)
    with pytest.raises(RuntimeError, match="past_key_values"):
        task_cond_dec_generate(
            decoder=dec_nocache, decoder_type="t5", embed_tokens=emb, lm_head=lm,
            encoder_hidden_states=torch.zeros(1, 4, d_model), shift_right_fn=_shift_right_t5,
            max_length=3, stop_at_eos=False,
        )

    # 5) _compute_scaled_logits validates d_model > 0 and honors apply_tied_scaling=True on both LMHead and nn.Linear
    bad_head = nn.Linear(d_model, vocab, bias=False)
    bad_head.tie_word_embeddings = True  # type: ignore[attr-defined]
    bad_head.d_model = 0  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="d_model"):
        _compute_scaled_logits(bad_head, torch.ones(1, 1, d_model), apply_tied_scaling=True)

    plain_lin = nn.Linear(d_model, vocab, bias=False)
    with torch.no_grad():
        plain_lin.weight.fill_(1.0)
    hs = torch.ones(1, 1, d_model)
    scaled = _compute_scaled_logits(plain_lin, hs, apply_tied_scaling=True)
    unscaled = _compute_scaled_logits(plain_lin, hs, apply_tied_scaling=False)
    assert torch.allclose(scaled, unscaled * (d_model ** -0.5), atol=1e-6)

    # 6) McCabe CC <= 15 for EVERY function in t5mod_helper.py & uses inference_mode
    src = pathlib.Path("engine/neural/yourmt3/model/t5mod_helper.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    cc_nodes = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.With, ast.AsyncWith, ast.IfExp, ast.comprehension)
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            cc = 1 + sum(1 for c in ast.walk(fn) if isinstance(c, cc_nodes)) + sum(
                len(c.values) - 1 for c in ast.walk(fn) if isinstance(c, ast.BoolOp)
            )
            assert cc <= 15, f"{fn.name} McCabe CC={cc} exceeds 15"
    assert "@torch.inference_mode()" in src
