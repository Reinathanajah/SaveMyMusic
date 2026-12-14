from __future__ import annotations

import torch

from engine.neural.transkun.CRF.NeuralSemiCRFInterval import (
    NeuralSemiCRFInterval,
    forward_backwardOld,
    viterbiBackward,
)
from engine.spectral.NeuralPiano import _loadTranskunModel


def test_semicrf_dirty_slice_and_zero_delta_bit_exact_parity() -> None:
    """Verify Gate-0 invariants: Delta S = 0 and dirty-symbol slicing are bit-exact in NeuralSemiCRFInterval."""
    gen = torch.Generator().manual_seed(42)
    tLen, nSym = 32, 12
    score = torch.randn((tLen, tLen, nSym), generator=gen, dtype=torch.float32) * 2.0 - 1.5
    # Upper triangle must stay 0.0 (never -inf, preventing (-inf)*0 = NaN in forward_backwardOld)
    trilMask = torch.tril(torch.ones((tLen, tLen), dtype=torch.bool), diagonal=-1).unsqueeze(-1)
    score = torch.where(trilMask, score, torch.zeros_like(score))
    noise = torch.zeros((tLen - 1, nSym), dtype=torch.float32)
    forcedStarts = [0, 2, 0, 1, 0, 3, 0, 0, 2, 0, 1, 0]

    basePath = NeuralSemiCRFInterval(score, noise).decode(forcedStartPos=forcedStarts, forward=False)
    zeroDelta = torch.zeros_like(score)
    zeroPath = NeuralSemiCRFInterval(score + zeroDelta, noise).decode(forcedStartPos=forcedStarts, forward=False)
    assert basePath == zeroPath

    # Inject bounded Delta S strictly on e >= b + 1 for a subset of dirty symbols
    dirtySyms = [2, 5, 9]
    deltaS = torch.zeros_like(score)
    for k in dirtySyms:
        deltaS[:, :, k] = torch.where(trilMask[:, :, 0], torch.full((tLen, tLen), 0.75), torch.zeros((tLen, tLen)))

    fullPath = NeuralSemiCRFInterval(score + deltaS, noise).decode(forcedStartPos=forcedStarts, forward=False)
    subPath = viterbiBackward(
        (score + deltaS)[:, :, dirtySyms],
        noise[:, dirtySyms],
        forcedStartPos=[forcedStarts[k] for k in dirtySyms],
    )
    mergedPath = [list(p) for p in basePath]
    for locIdx, symK in enumerate(dirtySyms):
        mergedPath[symK] = subPath[locIdx]

    assert mergedPath == fullPath

    # Verify forward_backwardOld emits zero NaNs with 0.0 upper triangle
    logZ, gradScore, gradNoise = forward_backwardOld(score, noise)
    assert torch.isfinite(logZ).all()
    assert torch.isfinite(gradScore).all()
    assert torch.isfinite(gradNoise).all()


def test_transkun_2_0_state_dict_and_symbol_layout_contract() -> None:
    """Verify vendored Transkun 2.0 loads 2.0.pt with verbatim nn.Module attributes and 90-track layout."""
    model, fs = _loadTranskunModel("cpu")
    assert fs == 44100
    assert len(model.targetMIDIPitch) == 90
    assert model.targetMIDIPitch[:2] == [-64, -67]
    assert model.targetMIDIPitch[2:] == list(range(21, 109))
    for attr in ("framewiseFeatureExtractor", "backbone", "scorer", "velocityPredictor", "refinedOFPredictor"):
        assert hasattr(model, attr), f"Missing verbatim nn.Module attribute: {attr}"
