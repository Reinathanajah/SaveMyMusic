from __future__ import annotations

import pytest
import torch

from engine.neural.transkun.CRF.NeuralSemiCRFInterval import (
    NeuralSemiCRFInterval,
    forward_backward,
    forward_backwardOld,
    viterbi,
    viterbiBackward,
)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_fx73_forward_backward_fp16_bf16_fp32_stability_and_marginals_bounded(dtype: torch.dtype) -> None:
    """[FX73.1 / F-01] forward_backward & forward_backwardOld promote fp16/bf16 accumulation to fp32 with 0<=grad<=1."""
    gen = torch.Generator().manual_seed(73)
    tLen, nBatch = 691, 2
    rawScore = torch.randn((tLen, tLen, nBatch), generator=gen, dtype=torch.float32) * 1.5 - 0.5
    trilMask = torch.tril(torch.ones((tLen, tLen), dtype=torch.bool), diagonal=0).unsqueeze(-1)
    score = torch.where(trilMask, rawScore, torch.full_like(rawScore, float("-inf"))).to(dtype)
    noise = (torch.randn((tLen - 1, nBatch), generator=gen, dtype=torch.float32) * 0.5).to(dtype)

    for fn in (forward_backward, forward_backwardOld):
        logZ, grad, gradNoise = fn(score, noise)
        assert logZ.dtype == dtype
        assert grad.dtype == dtype
        assert gradNoise.dtype == dtype
        assert torch.isfinite(logZ).all(), f"{fn.__name__} ({dtype}) produced non-finite logZ"
        assert torch.isfinite(grad).all(), f"{fn.__name__} ({dtype}) produced Inf/NaN grad"
        assert torch.isfinite(gradNoise).all(), f"{fn.__name__} ({dtype}) produced Inf/NaN gradNoise"
        assert float(grad.min().item()) >= 0.0
        assert float(grad.max().item()) <= 1.0, f"{fn.__name__} ({dtype}) grad overflowed >1.0: {grad.max().item()}"
        assert float(gradNoise.min().item()) >= 0.0
        assert float(gradNoise.max().item()) <= 1.0, f"{fn.__name__} ({dtype}) gradNoise overflowed >1.0: {gradNoise.max().item()}"
        upperMask = ~trilMask.expand_as(grad)
        assert float(grad[upperMask].abs().max().item()) == 0.0


def test_fx73_decode_forced_start_pos_parity_and_no_oob_hallucination() -> None:
    """[FX73.2 / F-02] decode(forward=True) & decode(forward=False) share START-anchored forcedStartPos & reject OOB hallucinations."""
    gen = torch.Generator().manual_seed(732)
    tLen, nBatch = 24, 4
    rawScore = torch.randn((tLen, tLen, nBatch), generator=gen, dtype=torch.float32) * 2.0 + 0.5
    trilMask = torch.tril(torch.ones((tLen, tLen), dtype=torch.bool), diagonal=0).unsqueeze(-1)
    score = torch.where(trilMask, rawScore, torch.full_like(rawScore, float("-inf")))
    noise = torch.randn((tLen - 1, nBatch), generator=gen, dtype=torch.float32) * 0.5
    crf = NeuralSemiCRFInterval(score, noise)

    # 1) forcedStartPos=[0]*B with forward=True MUST match forward=False (not return empty [[], ...])
    zeros = [0] * nBatch
    assert crf.decode(forcedStartPos=zeros, forward=True) == crf.decode(forcedStartPos=zeros, forward=False)
    assert any(len(p) > 0 for p in crf.decode(forcedStartPos=zeros, forward=True))

    # 2) Interior anchors: decode(forward=True) == decode(forward=False), every interval b >= start
    anchors = [4, 7, 11, 2]
    fwdPath = crf.decode(forcedStartPos=anchors, forward=True)
    bwdPath = crf.decode(forcedStartPos=anchors, forward=False)
    assert fwdPath == bwdPath
    for k, start in enumerate(anchors):
        assert all(b >= start for b, _ in fwdPath[k])

    # 3) OOB boundary hallucination check: positive diagonal at T-1 / 0 must NOT hallucinate on forcedStartPos=T / -1
    scoreDiag = torch.zeros((6, 6, 2), dtype=torch.float32)
    scoreDiag[5, 5, :] = 5.0
    scoreDiag[0, 0, :] = 5.0
    noiseZero = torch.zeros((5, 2), dtype=torch.float32)
    assert viterbiBackward(scoreDiag, noiseZero, forcedStartPos=[6, 6]) == [[], []]
    assert viterbi(scoreDiag, noiseZero, forcedStartPos=[-1, -1]) == [[], []]
    assert NeuralSemiCRFInterval(scoreDiag, noiseZero).decode(forcedStartPos=[6, 6], forward=True) == [[], []]


def test_fx73_viterbi_nan_guard_blocks_ghost_intervals() -> None:
    """[FX73.3 / F-03] Single NaN cell in score/noiseScore must NOT hijack viterbi or viterbiBackward into ghost intervals."""
    tLen, nBatch = 8, 2
    score = torch.zeros((tLen, tLen, nBatch), dtype=torch.float32)
    noise = torch.zeros((tLen - 1, nBatch), dtype=torch.float32)
    score[3, 1, 0] = float("nan")
    score[5, 5, 1] = float("nan")  # diagonal NaN must not produce (-inf)*0 = NaN

    for fn in (viterbi, viterbiBackward):
        out = fn(score, noise)
        assert out == [[], []], f"{fn.__name__} emitted NaN-hijacked ghost intervals: {out}"

    # NaN in noiseScore must also not crash or hallucinate non-zero intervals
    noiseNan = noise.clone()
    noiseNan[2, 0] = float("nan")
    scoreClean = torch.full((tLen, tLen, nBatch), -2.0, dtype=torch.float32)
    scoreClean[4, 2, 0] = 3.0  # valid finite interval bypasses NaN skip at t=2
    for fn in (viterbi, viterbiBackward):
        out = fn(scoreClean, noiseNan)
        assert (2, 4) in out[0], f"{fn.__name__} failed to bypass NaN noiseScore via valid finite interval: {out}"


def test_fx74_eval_path_non_contiguous_and_interval_validation() -> None:
    """[FX74.1 / F-04] evalPath supports non-contiguous tensors and rejects reversed, OOB, duplicate & overlapping intervals."""
    from engine.neural.transkun.CRF.NeuralSemiCRFInterval import evalPath

    gen = torch.Generator().manual_seed(741)
    tLen, nBatch = 8, 2
    # Create genuinely non-contiguous score via transpose(0, 1)
    scoreNonContig = torch.randn((tLen, tLen, nBatch), generator=gen, dtype=torch.float32).transpose(0, 1)
    assert not scoreNonContig.is_contiguous()
    noise = torch.randn((tLen - 1, nBatch), generator=gen, dtype=torch.float32)
    validIntervals = [[(0, 2), (2, 2), (2, 5)], [(1, 4), (6, 6)]]

    resNonContig = evalPath(validIntervals, scoreNonContig, noise)
    resContig = evalPath(validIntervals, scoreNonContig.contiguous(), noise)
    assert torch.allclose(resNonContig, resContig, atol=1e-6)

    # Reversed interval (i > j) reads upper triangle -> must raise ValueError
    with pytest.raises(ValueError):
        evalPath([[(3, 1)], []], scoreNonContig.contiguous(), noise)
    # OOB negative or >= T -> must raise ValueError
    with pytest.raises(ValueError):
        evalPath([[(-1, 2)], []], scoreNonContig.contiguous(), noise)
    with pytest.raises(ValueError):
        evalPath([[(0, tLen)], []], scoreNonContig.contiguous(), noise)
    # Overlapping or duplicate intervals (could produce logProb > 0) -> must raise ValueError
    with pytest.raises(ValueError):
        evalPath([[(0, 3), (2, 5)], []], scoreNonContig.contiguous(), noise)
    with pytest.raises(ValueError):
        evalPath([[(0, 2), (0, 2)], []], scoreNonContig.contiguous(), noise)
    with pytest.raises(ValueError):
        evalPath([[(0, 4), (2, 2)], []], scoreNonContig.contiguous(), noise)


def test_fx74_edge_lengths_t0_t1_empty_intervals_and_float64_viterbi() -> None:
    """[FX74.1 / F-05, F-06] Handle T=1 & empty intervals cleanly, reject T=0/bad shapes with ValueError, keep float64."""
    from engine.neural.transkun.CRF.NeuralSemiCRFInterval import computeLogZ, evalPath

    # 1) T=1 succeeds cleanly across all entrypoints
    s1 = torch.tensor([[[2.5, -1.0]]], dtype=torch.float32)  # [1, 1, 2]
    n1 = torch.zeros((0, 2), dtype=torch.float32)  # [0, 2]
    crf1 = NeuralSemiCRFInterval(s1, n1)
    assert crf1.decode(forward=True) == [[(0, 0)], []]
    assert crf1.decode(forward=False) == [[(0, 0)], []]
    lz1 = crf1.computeLogZ(noBackward=True)
    assert lz1.shape == (2,) and torch.isfinite(lz1).all()
    assert evalPath([[], []], s1, n1).shape == (2,)
    assert evalPath([], s1, n1).shape == (2,)

    # 2) T=0 and mismatched noiseScore shapes raise ValueError (NOT raw AssertionError / IndexError)
    s0 = torch.zeros((0, 0, 2), dtype=torch.float32)
    n0 = torch.zeros((0, 2), dtype=torch.float32)
    with pytest.raises(ValueError):
        NeuralSemiCRFInterval(s0, n0)
    with pytest.raises(ValueError):
        viterbi(s0, n0)
    with pytest.raises(ValueError):
        computeLogZ(s0, n0)
    # Mismatched noiseScore shape (6, 2) or broadcast (4, 1) for T=5, nBatch=2 -> ValueError
    s5 = torch.zeros((5, 5, 2), dtype=torch.float32)
    with pytest.raises(ValueError):
        viterbiBackward(s5, torch.zeros((6, 2)))
    with pytest.raises(ValueError):
        viterbi(s5, torch.zeros((4, 1)))

    # 3) float64 precision in viterbi/viterbiBackward (200.0 + 1e-8 beats 200.0; not truncated to float32!)
    s64 = torch.full((4, 4, 1), -100.0, dtype=torch.float64)
    n64 = torch.full((3, 1), -100.0, dtype=torch.float64)
    s64[1, 0, 0] = 100.0 + 1e-8
    s64[3, 1, 0] = 100.0
    s64[3, 0, 0] = 200.0
    assert viterbi(s64, n64) == [[(0, 1), (1, 3)]]
    assert viterbiBackward(s64, n64) == [[(0, 1), (1, 3)]]


def test_fx74_no_grad_compute_logz_avoids_backward_path_and_python_o_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """[FX74.2 / H-01, H-04] computeLogZ under torch.no_grad skips forward_backward; validation survives python -O."""
    import importlib
    import subprocess
    import sys

    crfMod = importlib.import_module("engine.neural.transkun.CRF.NeuralSemiCRFInterval")

    tLen, nBatch = 10, 2
    score = torch.randn((tLen, tLen, nBatch), dtype=torch.float32, requires_grad=True)
    noise = torch.randn((tLen - 1, nBatch), dtype=torch.float32, requires_grad=True)
    crf = NeuralSemiCRFInterval(score, noise)

    calledFast = []
    origFast = crfMod.computeLogZFasterGrad

    def _spyFast(*args, **kwargs):
        calledFast.append(True)
        return origFast(*args, **kwargs)

    monkeypatch.setattr(crfMod, "computeLogZFasterGrad", _spyFast)
    with torch.no_grad():
        lzNoGrad = crf.computeLogZ(noBackward=False)
    assert calledFast == [], "computeLogZ called heavy computeLogZFasterGrad inside torch.no_grad()"
    assert torch.allclose(lzNoGrad, crfMod.computeLogZ(score.detach(), noise.detach()), atol=1e-5)

    # Validation must remain active under `python -O` (not stripped by `assert`)
    code = (
        "import torch; "
        "from engine.neural.transkun.CRF.NeuralSemiCRFInterval import viterbi; "
        "raised = False\n"
        "try:\n"
        "    viterbi(torch.zeros(4, 4, 2), torch.zeros(3, 1))\n"
        "except ValueError:\n"
        "    raised = True\n"
        "assert raised, 'shape validation bypassed under -O'"
    )
    proc = subprocess.run([sys.executable, "-O", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"python -O check failed: {proc.stderr or proc.stdout}"


def test_rf2b2_25_viterbi_t345_fp16_matches_fp32_without_overflow() -> None:
    """[RF2B2-25] viterbi & viterbiBackward must upcast fp16/bf16 to fp32 so T=345 avoids fp16 ULP/overflow path drift."""
    tLen, nBatch = 345, 2
    score32 = torch.full((tLen, tLen, nBatch), -1000.0, dtype=torch.float32)
    noise32 = torch.full((tLen - 1, nBatch), 15.0, dtype=torch.float32)  # cumulative ~5160 where fp16 ULP=4.0, bf16 ULP=32.0
    score32[14, 10, 0] = 60.5    # beats 4 noise steps (60.0) by +0.5
    score32[335, 330, 1] = 75.5  # beats 5 noise steps (75.0) by +0.5

    refFwd = viterbi(score32, noise32)
    refBwd = viterbiBackward(score32, noise32)
    assert refFwd == [[(10, 14)], [(330, 335)]]
    assert refBwd == refFwd

    for dtype in (torch.float16, torch.bfloat16):
        sLow, nLow = score32.to(dtype), noise32.to(dtype)
        assert viterbi(sLow, nLow) == refFwd, f"viterbi({dtype}) diverged from fp32 at T=345"
        assert viterbiBackward(sLow, nLow) == refBwd, f"viterbiBackward({dtype}) diverged from fp32 at T=345"




def test_semicrf_dirty_slice_and_zero_delta_bit_exact_parity() -> None:
    """Verify non-zero noise, forward==backward, mixed deltaS, dirty-symbol slice parity, and -inf upper triangle."""
    gen = torch.Generator().manual_seed(42)
    tLen, nSym = 32, 12
    rawScore = torch.randn((tLen, tLen, nSym), generator=gen, dtype=torch.float32) * 2.0 - 1.5
    trilIncMask = torch.tril(torch.ones((tLen, tLen), dtype=torch.bool), diagonal=0).unsqueeze(-1)
    trilStrictMask = torch.tril(torch.ones((tLen, tLen), dtype=torch.bool), diagonal=-1).unsqueeze(-1)
    score = torch.where(trilIncMask, rawScore, torch.full_like(rawScore, float("-inf")))
    noise = torch.randn((tLen - 1, nSym), generator=gen, dtype=torch.float32) * 1.5
    forcedStarts = [0, 2, 0, 1, 0, 3, 0, 0, 2, 0, 1, 0]

    crfBase = NeuralSemiCRFInterval(score, noise)
    assert crfBase.decode(forcedStartPos=None, forward=True) == crfBase.decode(forcedStartPos=None, forward=False)

    basePath = crfBase.decode(forcedStartPos=forcedStarts, forward=False)
    zeroPath = NeuralSemiCRFInterval(score + torch.zeros_like(score), noise).decode(forcedStartPos=forcedStarts, forward=False)
    assert basePath == zeroPath

    dirtySyms = [2, 5, 9]
    deltaS = torch.zeros_like(score)
    for k in dirtySyms:
        mixedRand = torch.rand((tLen, tLen), generator=gen, dtype=torch.float32) * 3.0 - 1.5
        deltaS[:, :, k] = torch.where(trilStrictMask[:, :, 0], mixedRand, torch.zeros((tLen, tLen)))

    crfPerturbed = NeuralSemiCRFInterval(score + deltaS, noise)
    assert crfPerturbed.decode(forcedStartPos=None, forward=True) == crfPerturbed.decode(forcedStartPos=None, forward=False)

    fullPath = crfPerturbed.decode(forcedStartPos=forcedStarts, forward=False)
    subPath = viterbiBackward(
        (score + deltaS)[:, :, dirtySyms],
        noise[:, dirtySyms],
        forcedStartPos=[forcedStarts[k] for k in dirtySyms],
    )
    mergedPath = [list(p) for p in basePath]
    for locIdx, symK in enumerate(dirtySyms):
        mergedPath[symK] = subPath[locIdx]
    assert mergedPath == fullPath

    logZ, gradScore, gradNoise = forward_backwardOld(score, noise)
    assert torch.isfinite(logZ).all() and torch.isfinite(gradScore).all() and torch.isfinite(gradNoise).all()
    assert torch.all(gradScore[~trilIncMask.expand_as(gradScore)] == 0.0)
    assert torch.all(logZ >= crfBase.evalPath(crfBase.decode(forcedStartPos=None, forward=False)) - 1e-4)


def test_semicrf_asymmetric_forced_start_pos_contract() -> None:
    """viterbiBackward is start-anchored (b >= anchor) while raw viterbi is end-anchored (e <= anchor)."""
    gen = torch.Generator().manual_seed(101)
    tLen, nSym = 24, 6
    rawScore = torch.randn((tLen, tLen, nSym), generator=gen, dtype=torch.float32) * 2.0 + 0.5
    trilMask = torch.tril(torch.ones((tLen, tLen), dtype=torch.bool), diagonal=0).unsqueeze(-1)
    score = torch.where(trilMask, rawScore, torch.full_like(rawScore, float("-inf")))
    noise = torch.randn((tLen - 1, nSym), generator=gen, dtype=torch.float32) * 0.5

    assert viterbiBackward(score, noise, forcedStartPos=None) == viterbiBackward(score, noise, forcedStartPos=[0] * nSym)
    assert viterbi(score, noise, forcedStartPos=None) == viterbi(score, noise, forcedStartPos=[tLen - 1] * nSym)

    anchors = [6, 8, 10, 12, 7, 9]
    bwdSuffix = viterbiBackward(score, noise, forcedStartPos=anchors)
    fwdPrefix = viterbi(score, noise, forcedStartPos=anchors)
    assert any(len(s) > 0 for s in bwdSuffix) and any(len(s) > 0 for s in fwdPrefix)
    for k, anchor in enumerate(anchors):
        assert all(b >= anchor for b, _ in bwdSuffix[k])
        assert all(e <= anchor for _, e in fwdPrefix[k])
    assert bwdSuffix != fwdPrefix
