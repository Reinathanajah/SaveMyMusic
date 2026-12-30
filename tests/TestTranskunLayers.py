from __future__ import annotations

import ast
import inspect
import pathlib

import pytest
import torch
import torch.nn as nn

from engine.neural.transkun.LayersTransformer import (
    Backbone,
    BasicBlock,
    LearnableSpatialPositionEmbedding,
    MultiHeadAttentionKernel,
    RMSNorm,
    ScaledInnerProductIntervalScorer,
    SelfAttnWrapper,
    TiedDropout,
)


def test_fx76_rmsnorm_fp16_bf16_no_overflow_and_fp32_parity() -> None:
    """[FX76.1 / F-05] RMSNorm promotes fp16/bf16 variance to fp32 so |x|=300 never overflows to 0.0/NaN."""
    norm = RMSNorm(eps=1e-6)
    x32 = torch.tensor([[300.0, -300.0, 150.0, -150.0]], dtype=torch.float32)
    ref = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    assert torch.allclose(norm(x32), ref, atol=1e-6)

    for dt in (torch.float16, torch.bfloat16):
        xLow = x32.to(dt)
        yLow = norm(xLow)
        assert yLow.dtype == dt
        assert torch.isfinite(yLow).all(), f"RMSNorm({dt}) produced Inf/NaN"
        assert float(yLow.abs().max().item()) > 0.5, f"RMSNorm({dt}) underflowed/collapsed to zero: {yLow}"
        assert torch.allclose(yLow.float(), ref, atol=1e-2)


def test_fx76_dtype_preservation_and_self_attn_wrapper_no_cross_batch_leak() -> None:
    """[FX76.1 / F-05, F-06] TiedDropout & LearnableSpatialPositionEmbedding respect dtype; SelfAttnWrapper isolates batch."""
    # 1) TiedDropout preserves float16/bfloat16 (no silent fp32 upcast)
    td = TiedDropout(0.1, axis=-2)
    td.train()
    for dt in (torch.float16, torch.bfloat16):
        x = torch.ones((2, 4, 8), dtype=dt)
        y = td(x)
        assert y.dtype == dt, f"TiedDropout upcast {dt} to {y.dtype}"

    # 2) LearnableSpatialPositionEmbedding matches module dtype (float64 & float16) without RuntimeError
    for dt in (torch.float64, torch.float16):
        pos = LearnableSpatialPositionEmbedding(embedSize=8, coordDim=2, gamma=10.0).to(dtype=dt)
        c0 = torch.arange(3, dtype=torch.long)
        c1 = torch.arange(4, dtype=torch.long)
        outGrid = pos(c0, c1)
        assert outGrid.dtype == dt and outGrid.shape == (3, 4, 8)
        outVec = pos.forwardWithCoordVec(torch.zeros((5, 2), dtype=torch.float32))
        assert outVec.dtype == dt and outVec.shape == (5, 8)

    # 3) SelfAttnWrapper MUST NOT leak across batch items for both batch_first=False and batch_first=True
    torch.manual_seed(76)
    for batchFirst in (False, True):
        mha = nn.MultiheadAttention(embed_dim=8, num_heads=2, batch_first=batchFirst)
        mha.eval()
        wrapper = SelfAttnWrapper(mha)
        for shape in ((2, 5, 8), (2, 3, 5, 8)):
            xA = torch.randn(shape)
            xB = xA.clone()
            xB[1] = torch.randn_like(xB[1]) * 50.0  # drastically perturb batch item 1
            outA = wrapper(xA)
            outB = wrapper(xB)
            assert outA.shape == shape
            diff0 = float((outA[0] - outB[0]).abs().max().item())
            assert diff0 < 1e-6, f"Cross-batch leak ({shape}, batch_first={batchFirst}): diff={diff0}"


def test_fx76_scorer_no_diag_embed_with_score_eps_and_fractional_expansion() -> None:
    """[FX76.2 / F-02, H-01] Scorer matches exact reference, supports withScoreEps=True & fractional expansionFactor, avoids diag_embed."""
    torch.manual_seed(762)
    N, P, T, D = 2, 4, 16, 12
    ctx = torch.randn((N, P, T, D), requires_grad=True)

    # 1) Exact parity against reference math for linear, sqrt, and none + autograd backward works cleanly
    for scaling in ("linear", "sqrt", "none"):
        scorer = ScaledInnerProductIntervalScorer(size=D, expansionFactor=2, lengthScaling=scaling)
        ctxClone = ctx.detach().clone().requires_grad_(True)
        S, b = scorer(ctxClone)
        assert S.shape == (T, T, N, P) and S.is_contiguous()
        assert b.shape == (T - 1, N, P) and b.is_contiguous()
        # Reference calculation
        q, k, diag = scorer.map(ctxClone).split([D * 2, D * 2, 1], dim=-1)
        q = q / (q.shape[-1] ** 0.5)
        refS = torch.einsum("iped, ipbd->ipeb", q, k)
        idx = torch.arange(T)
        lenEb = (idx.unsqueeze(-1) - idx.unsqueeze(0)).abs()
        if scaling == "linear":
            refS = refS * lenEb
        elif scaling == "sqrt":
            refS = refS * lenEb.float().sqrt()
        refS = (refS + torch.diag_embed(diag.squeeze(-1))).permute(2, 3, 0, 1).contiguous()
        assert torch.allclose(S, refS, atol=1e-5)
        (S.sum() + b.sum()).backward()
        assert ctxClone.grad is not None and torch.isfinite(ctxClone.grad).all()

    # 2) withScoreEps=True MUST NOT crash split_with_sizes RuntimeError and produces non-zero grad to b
    scorerEps = ScaledInnerProductIntervalScorer(size=D, expansionFactor=1, withScoreEps=True)
    ctxEps = torch.randn((N, P, T, D), requires_grad=True)
    SEps, bEps = scorerEps(ctxEps)
    assert SEps.shape == (T, T, N, P) and bEps.shape == (T - 1, N, P)
    bEps.sum().backward()
    assert ctxEps.grad is not None and float(ctxEps.grad.abs().sum().item()) > 0.0

    # 3) Fractional expansionFactor (e.g. 0.25 with size=12 -> innerDim=3) MUST NOT crash TypeError
    scorerFrac = ScaledInnerProductIntervalScorer(size=12, expansionFactor=0.25)
    SFrac, bFrac = scorerFrac(torch.randn((1, 2, 6, 12)))
    assert SFrac.shape == (6, 6, 1, 2) and bFrac.shape == (5, 1, 2)

    # 4) Verify diag_embed is NOT used in ScaledInnerProductIntervalScorer.forward (saves ~2.75 GB peak VRAM)
    src = inspect.getsource(ScaledInnerProductIntervalScorer.forward)
    assert "diag_embed" not in src, "ScaledInnerProductIntervalScorer.forward still allocates full diag_embed"


def test_fx76_no_mutable_defaults_no_eq_none_and_no_broken_main() -> None:
    """[FX76.3 / H-06, M-01, L-01] Immutable defaults, `is None`, and broken `__main__` deleted."""
    sigBlock = inspect.signature(BasicBlock.__init__)
    assert not isinstance(sigBlock.parameters["approxKernels"].default, list)
    assert not isinstance(sigBlock.parameters["enabled"].default, list)

    sigBackbone = inspect.signature(Backbone.__init__)
    assert not isinstance(sigBackbone.parameters["enabledAttn"].default, list)

    p = pathlib.Path("engine/neural/transkun/LayersTransformer.py")
    src = p.read_text(encoding="utf-8")
    assert "IntervalScorerIPOD_V2" not in src, "Broken __main__ block still present"
    assert "BackboneFinalV2" not in src, "Broken __main__ block still present"
    assert "== None" not in src, "Found `== None` comparison instead of `is None`"

    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            if isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__":
                pytest.fail("Dead __main__ block should be removed")

    # Backbone forward works cleanly in float64 without dtype mismatch in posEmbed
    bb = Backbone(inputSize=6, baseSize=8, posEmbedInitGamma=1.0, nHead=2, nLayers=1, enabledAttn=("F", "T")).double()
    x64 = torch.randn((1, 16, 16, 6), dtype=torch.float64)
    y64 = bb(x64, outputIndices=torch.arange(4))
    assert y64.dtype == torch.float64 and y64.shape == (1, 4, 16, 8)
