from __future__ import annotations

import pytest
import torch

from engine.neural.transkun.CRF.NeuralSemiCRFInterval import (
    NeuralSemiCRFInterval,
    forward_backwardOld,
    viterbi,
    viterbiBackward,
)
from engine.spectral.NeuralPiano import _loadTranskunModel


def test_semicrf_dirty_slice_and_zero_delta_bit_exact_parity() -> None:
    """Verify Gate-0 invariants: non-zero noise, forward==backward, mixed deltaS, and real -inf upper triangle."""
    gen = torch.Generator().manual_seed(42)
    tLen, nSym = 32, 12
    rawScore = torch.randn((tLen, tLen, nSym), generator=gen, dtype=torch.float32) * 2.0 - 1.5
    # Strict upper triangle (begin > end) carries real -inf (never masked to 0.0 to hide NaN bugs)
    trilIncMask = torch.tril(torch.ones((tLen, tLen), dtype=torch.bool), diagonal=0).unsqueeze(-1)
    trilStrictMask = torch.tril(torch.ones((tLen, tLen), dtype=torch.bool), diagonal=-1).unsqueeze(-1)
    score = torch.where(trilIncMask, rawScore, torch.full_like(rawScore, float("-inf")))
    # Non-zero random transition noise exercises rest/non-note Semi-CRF graph transitions
    noise = torch.randn((tLen - 1, nSym), generator=gen, dtype=torch.float32) * 1.5
    forcedStarts = [0, 2, 0, 1, 0, 3, 0, 0, 2, 0, 1, 0]

    # Full-sequence forward vs backward Viterbi parity under non-zero noise
    crfBase = NeuralSemiCRFInterval(score, noise)
    fwdBasePath = crfBase.decode(forcedStartPos=None, forward=True)
    bwdBasePath = crfBase.decode(forcedStartPos=None, forward=False)
    assert fwdBasePath == bwdBasePath, "decode(forward=True) diverged from decode(forward=False) on base score"

    basePath = crfBase.decode(forcedStartPos=forcedStarts, forward=False)
    zeroDelta = torch.zeros_like(score)
    zeroPath = NeuralSemiCRFInterval(score + zeroDelta, noise).decode(forcedStartPos=forcedStarts, forward=False)
    assert basePath == zeroPath, "Delta S = 0 perturbed decoded Semi-CRF path"

    # Inject mixed-sign bounded Delta S in [-1.5, +1.5] strictly on e >= b + 1 for dirty symbols
    dirtySyms = [2, 5, 9]
    deltaS = torch.zeros_like(score)
    for k in dirtySyms:
        mixedRand = torch.rand((tLen, tLen), generator=gen, dtype=torch.float32) * 3.0 - 1.5
        deltaS[:, :, k] = torch.where(trilStrictMask[:, :, 0], mixedRand, torch.zeros((tLen, tLen)))

    crfPerturbed = NeuralSemiCRFInterval(score + deltaS, noise)
    assert crfPerturbed.decode(forcedStartPos=None, forward=True) == crfPerturbed.decode(
        forcedStartPos=None, forward=False
    ), "decode(forward=True) diverged from decode(forward=False) after mixed-sign deltaS"

    fullPath = crfPerturbed.decode(forcedStartPos=forcedStarts, forward=False)
    subPath = viterbiBackward(
        (score + deltaS)[:, :, dirtySyms],
        noise[:, dirtySyms],
        forcedStartPos=[forcedStarts[k] for k in dirtySyms],
    )
    mergedPath = [list(p) for p in basePath]
    for locIdx, symK in enumerate(dirtySyms):
        mergedPath[symK] = subPath[locIdx]

    assert mergedPath == fullPath, "Dirty-symbol slice decoding diverged from full-matrix decoding"

    # Verify forward_backwardOld emits zero NaNs/Infs with real -inf upper triangle and satisfies logZ >= bestPath
    logZ, gradScore, gradNoise = forward_backwardOld(score, noise)
    assert torch.isfinite(logZ).all(), f"Non-finite logZ under -inf upper triangle: {logZ}"
    assert torch.isfinite(gradScore).all(), "Non-finite gradScore (e.g. (-inf)*0=NaN) under -inf upper triangle"
    assert torch.isfinite(gradNoise).all(), "Non-finite gradNoise under -inf upper triangle"
    upperMask = ~trilIncMask.expand_as(gradScore)
    assert torch.all(gradScore[upperMask] == 0.0), "Upper-triangle gradScore must be identically zero"
    bestPathScore = crfBase.evalPath(bwdBasePath)
    assert torch.all(logZ >= bestPathScore - 1e-4), (
        f"Partition function logZ < optimal Viterbi path score: {logZ} vs {bestPathScore}"
    )


def test_semicrf_asymmetric_forced_start_pos_contract() -> None:
    """
    [RF19 / R8-05] Document & verify the asymmetric `forcedStartPos` contract in vendored Semi-CRF:
      - `viterbiBackward` (`forward=False`) is START-anchored: backtracking walks forward from
        `j = forcedStartPos[k]` to `T - 1`, constraining every interval `(b, e)` to `b >= forcedStartPos[k]`.
        Default `None` is equivalent to `[0] * nSym`.
      - `viterbi` (`forward=True`) is END-anchored: backtracking walks backward from
        `j = forcedStartPos[k]` down to `0`, constraining every interval `(b, e)` to `e <= forcedStartPos[k]`.
        Default `None` is equivalent to `[T - 1] * nSym`.
    """
    gen = torch.Generator().manual_seed(101)
    tLen, nSym = 24, 6
    rawScore = torch.randn((tLen, tLen, nSym), generator=gen, dtype=torch.float32) * 2.0 + 0.5
    trilMask = torch.tril(torch.ones((tLen, tLen), dtype=torch.bool), diagonal=0).unsqueeze(-1)
    score = torch.where(trilMask, rawScore, torch.full_like(rawScore, float("-inf")))
    noise = torch.randn((tLen - 1, nSym), generator=gen, dtype=torch.float32) * 0.5

    # Default boundary equivalence
    assert viterbiBackward(score, noise, forcedStartPos=None) == viterbiBackward(score, noise, forcedStartPos=[0] * nSym)
    assert viterbi(score, noise, forcedStartPos=None) == viterbi(score, noise, forcedStartPos=[tLen - 1] * nSym)

    # Asymmetric interior anchors: start-anchored suffix vs end-anchored prefix
    anchors = [6, 8, 10, 12, 7, 9]
    bwdSuffix = viterbiBackward(score, noise, forcedStartPos=anchors)
    fwdPrefix = viterbi(score, noise, forcedStartPos=anchors)
    assert any(len(s) > 0 for s in bwdSuffix) and any(len(s) > 0 for s in fwdPrefix)
    for k, anchor in enumerate(anchors):
        assert all(b >= anchor for b, _ in bwdSuffix[k]), f"viterbiBackward violated start-anchor {anchor}: {bwdSuffix[k]}"
        assert all(e <= anchor for _, e in fwdPrefix[k]), f"viterbi violated end-anchor {anchor}: {fwdPrefix[k]}"
    assert bwdSuffix != fwdPrefix, "Asymmetric start-anchored vs end-anchored decoding must yield distinct suffix/prefix spans"


@pytest.mark.live_weights
def test_transkun_2_0_state_dict_and_symbol_layout_contract() -> None:
    """Verify vendored Transkun 2.0 loads 2.0.pt with verbatim nn.Module attributes and 90-track layout."""
    model, fs = _loadTranskunModel("cpu")
    assert fs == 44100
    assert len(model.targetMIDIPitch) == 90
    assert model.targetMIDIPitch[:2] == [-64, -67]
    assert model.targetMIDIPitch[2:] == list(range(21, 109))
    for attr in ("framewiseFeatureExtractor", "backbone", "scorer", "velocityPredictor", "refinedOFPredictor"):
        assert hasattr(model, attr), f"Missing verbatim nn.Module attribute: {attr}"
