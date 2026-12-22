from __future__ import annotations

import ast
import copy
import inspect
import math
import pathlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from einops import rearrange

from engine.neural.yourmt3.config import config as ymt3_cfg
from engine.neural.yourmt3.model import ymt3 as ymt3_mod
from engine.neural.yourmt3.model.ymt3 import YourMT3


class _NormMultiChannelProj(nn.Module):
    """Custom multi-channel projection with LayerNorm inside forward() to catch proj.linear bypass."""

    def __init__(self, in_ch: int = 4, in_dim: int = 8, out_ch: int = 2, out_dim: int = 16) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.in_dim = in_dim
        self.out_ch = out_ch
        self.out_dim = out_dim
        self.in_ch_per_group = in_ch // out_ch
        self.linear_in_ch = out_ch
        self.linear = nn.Linear(in_dim * self.in_ch_per_group, out_dim, bias=False)
        self.norm = nn.LayerNorm(out_dim)
        self.forward_called = False

    def forward(self, x: torch.FloatTensor) -> torch.FloatTensor:
        self.forward_called = True
        grouped = rearrange(x, "b t (c1 c2) d -> b c1 t (c2 d)", c1=self.linear_in_ch, c2=self.in_ch_per_group)
        return self.norm(self.linear(grouped))


def _make_stub_ymt3(decoder_type: str = "multi-t5", vocab_size: int = 16, d_model: int = 8) -> YourMT3:
    """Create a minimal YourMT3 instance without constructing heavy T5/Perceiver stacks."""
    m = YourMT3.__new__(YourMT3)
    nn.Module.__init__(m)
    m._device = torch.device("cpu")
    m._dtype = torch.float32
    m.decoder_type = decoder_type
    m.encoder_type = "perceiver-tf" if decoder_type == "multi-t5" else "t5"
    m.use_task_cond_encoder = True
    m.use_task_cond_decoder = False
    m.test_pitch_shift_layer = None
    m.max_total_token_length = 16
    m.task_manager = SimpleNamespace(
        max_total_token_length=16,
        max_task_token_length=4,
        num_tokens=vocab_size,
        tokenizer=SimpleNamespace(codec=SimpleNamespace(pad_id=0, eos_id=1)),
    )
    m.model_cfg = {
        "tie_word_embeddings": False,
        "decoder": {decoder_type: {"d_model": d_model}},
    }
    m.spectrogram = nn.Identity()
    m.pre_encoder = nn.Identity()
    m.embed_tokens = nn.Embedding(vocab_size, d_model)
    m.lm_head = nn.Linear(d_model, vocab_size, bias=False)
    m.pre_decoder = nn.Sequential()
    return m


def test_fx82_deepcopy_default_cfg_no_mutable_task_manager_and_num_max_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    """[FX82.1 / F-01, F-02] Deepcopies default_model_cfg, uses task_manager=None default, and avoids num_max_positions truncation."""
    # 1) task_manager default MUST be None (not an eager mutable TaskManager() instance!)
    sig = inspect.signature(YourMT3.__init__)
    assert sig.parameters["task_manager"].default is None, (
        f"Mutable TaskManager() default still evaluated at import time: {sig.parameters['task_manager'].default!r}"
    )

    # 2) Instantiating YourMT3(model_cfg=None) MUST NOT mutate global default_model_cfg
    snapshotBefore = copy.deepcopy(ymt3_cfg.model_cfg)
    monkeypatch.setattr(YourMT3, "set_encoder_decoder", lambda self: setattr(self, "shift_right_fn", lambda x: x))

    fakeTm = SimpleNamespace(max_total_token_length=300, max_task_token_length=16, num_tokens=64)
    tinyAudio = copy.deepcopy(ymt3_cfg.audio_cfg)
    model = YourMT3(audio_cfg=tinyAudio, model_cfg=None, shared_cfg=None, task_manager=fakeTm)

    assert ymt3_cfg.model_cfg == snapshotBefore, "Global default_model_cfg was mutated in-place!"
    assert model.model_cfg["decoder"][model.decoder_type]["num_max_positions"] >= 300, (
        "decoder num_max_positions was truncated below max_total_token_length!"
    )


def test_fx82_project_enc_raw_validation_empty_channels_and_calls_proj_forward() -> None:
    """[FX82.2 / F-04] project_enc_raw checks divisibility, handles active_channels=[], and invokes proj.forward()."""
    m = _make_stub_ymt3(decoder_type="multi-t5")
    proj = _NormMultiChannelProj(in_ch=4, in_dim=8, out_ch=2, out_dim=16)
    m.pre_decoder = nn.Sequential(proj)

    # 1) Non-divisible enc_raw.shape[2] % group_sz != 0 raises ValueError
    with pytest.raises(ValueError, match="divisible"):
        m.project_enc_raw(torch.randn(1, 5, 3, 8))

    # 2) active_channels=[] returns empty (B, 0, T, out_dim) cleanly
    emptyOut = m.project_enc_raw(torch.randn(2, 5, 4, 8), active_channels=[])
    assert emptyOut.shape == (2, 0, 5, 16)

    # 3) Custom projection with LayerNorm MUST run proj.forward() (NOT bypass via proj.linear!)
    encRaw = torch.randn(1, 5, 4, 8)
    expected = proj(encRaw)
    proj.forward_called = False
    actual = m.project_enc_raw(encRaw)
    assert proj.forward_called, "project_enc_raw bypassed proj.forward() via proj.linear!"
    assert torch.allclose(actual, expected, atol=1e-6)


def test_fx82_forward_no_multi_t5_squeeze_no_all_pad_nan_and_inference_file_guards() -> None:
    """[FX82.2 / F-03, F-06] forward() keeps multi-t5 3D, avoids all-PAD NaN loss; inference_file() uses inference_mode & guards."""
    m = _make_stub_ymt3(decoder_type="multi-t5", vocab_size=16, d_model=8)
    seenLabelShapes: list[tuple[int, ...]] = []

    def _shift(labels: torch.LongTensor) -> torch.LongTensor:
        seenLabelShapes.append(tuple(labels.shape))
        return labels

    m.shift_right_fn = _shift
    m.encoder = lambda inputs_embeds: {"last_hidden_state": inputs_embeds}
    m.decoder = lambda inputs_embeds, encoder_hidden_states, return_dict=False: (inputs_embeds, None)

    # 1) multi-t5 with C=1 MUST NOT squeeze (B, 1, N) -> (B, N), and all-PAD labels MUST produce finite 0.0 loss (NO NaN!)
    x = torch.randn(2, 1, 4, 8)
    allPad = torch.zeros(2, 1, 5, dtype=torch.long)
    out = m.forward(x, allPad)
    assert seenLabelShapes[-1] == (2, 1, 5), f"multi-t5 labels wrongly squeezed to {seenLabelShapes[-1]}"
    assert math.isfinite(float(out["loss"].item())), f"All-PAD batch produced NaN/Inf loss: {out['loss']}"

    # 2) encode_audio raises clear ValueError when 4D x collides with 3D task_tokens
    with pytest.raises(ValueError):
        m.encode_audio(torch.randn(2, 4, 6, 8), task_tokens=torch.ones(2, 3, dtype=torch.long))

    # 3) inference_file guards bsz <= 0, n_items == 0 -> ([], None), and runs in inference_mode (no autograd leak!)
    with pytest.raises(ValueError, match="bsz"):
        m.inference_file(0, torch.zeros(1, 1, 4))
    with pytest.raises(ValueError, match="bsz"):
        m.inference_file(-2, torch.zeros(1, 1, 4))

    predsEmpty, lossEmpty = m.inference_file(4, torch.zeros(0, 1, 4))
    assert predsEmpty == [] and lossEmpty is None, f"Empty inference_file returned {(predsEmpty, lossEmpty)}"

    # Verify no autograd graph retained on loss in inference_file
    m.inference = lambda xb, task_tokens=None: torch.zeros(xb.shape[0], 1, 5, dtype=torch.long)  # type: ignore[method-assign]
    preds, loss = m.inference_file(2, torch.randn(2, 1, 4, 8), note_token_array=torch.ones(2, 1, 5, dtype=torch.long))
    assert len(preds) == 1
    assert loss is not None and not loss.requires_grad and loss.grad_fn is None, "Autograd graph leaked in inference_file()!"


def test_fx82_hygiene_dead_imports_dead_vars_loc_and_mccabe_cc() -> None:
    """[FX82.3 / H-01, M-01, M-02] Prunes 12 dead imports + x_ps_concat, LOC <= 550, and MAX_CC <= 15."""
    src = pathlib.Path("engine/neural/yourmt3/model/ymt3.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    loc = len(src.splitlines())
    assert loc <= 550, f"ymt3.py LOC={loc} exceeds 550"
    assert "x_ps_concat" not in src, "Dead variable x_ps_concat still present"

    importedNames: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            importedNames.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            importedNames.update(a.name for a in node.names)

    deadImports = {
        "os", "Union", "Counter", "torchaudio", "PitchShiftLayer", "Note",
        "mix_notes", "merge_zipped_note_events_and_ties_to_notes",
        "DECODING_ERR_TYPES", "write_model_output_as_midi",
        "write_err_cnt_as_json", "Timer",
    }
    remaining = sorted(deadImports & importedNames)
    assert remaining == [], f"Dead imports still present in ymt3.py: {remaining}"

    cc_nodes = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.With, ast.AsyncWith, ast.IfExp, ast.comprehension)
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            cc = 1 + sum(1 for c in ast.walk(fn) if isinstance(c, cc_nodes)) + sum(
                len(c.values) - 1 for c in ast.walk(fn) if isinstance(c, ast.BoolOp)
            )
            assert cc <= 15, f"{fn.name} McCabe CC={cc} exceeds 15"


def test_rf4w_02_project_enc_raw_presliced_channels_active_none() -> None:
    """[RF4W-02] project_enc_raw(presliced_enc_raw, active_channels=None) must support C_act < linear_in_ch."""
    from engine.neural.yourmt3.model.projection_layer import MultiChannelLinearProjection
    from engine.neural.yourmt3.model.ymt3 import YourMT3

    proj = MultiChannelLinearProjection(in_dim=8, out_dim=16, in_ch=26, out_ch=13)
    m = object.__new__(YourMT3)
    torch.nn.Module.__init__(m)
    m.decoder_type = "multi-t5"
    m.pre_decoder = torch.nn.Sequential(proj)
    presliced = torch.randn(2, 5, 16, 8)  # 8 active channels * 2 = 16 != 26
    out = m.project_enc_raw(presliced, active_channels=None)
    assert out.shape == (2, 8, 5, 16) and torch.isfinite(out).all()

