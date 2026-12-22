from __future__ import annotations

import ast
import pathlib

import pytest
import torch

from engine.neural.transkun.Data import Note
from engine.neural.transkun.ModelTransformer import ModelConfig, TransKun


def _makeMiniModel() -> TransKun:
    cfg = ModelConfig()
    cfg.n_mels = 32
    cfg.hopSize = 512
    cfg.windowSize = 1024
    cfg.fs = 16000
    cfg.nExtraWins = 1
    cfg.baseSize = 8
    cfg.nHead = 2
    cfg.nLayers = 1
    cfg.hiddenFactor = 1
    cfg.scoringExpansionFactor = 1
    cfg.velocityPredictorHiddenSize = 16
    cfg.refinedOFPredictorHiddenSize = 16
    cfg.segmentHopSizeInSecond = 1.0
    cfg.segmentSizeInSecond = 2.0
    model = TransKun(cfg)
    model.eval()
    return model


def test_fx77_silence_no_90db_boost_no_post_eof_segment_and_no_grad(monkeypatch: pytest.MonkeyPatch) -> None:
    """[FX77.1 / F-01, H-01] Floor norm blocks +90dB hiss boost, transcribe skips post-EOF segments & uses @torch.no_grad."""
    model = _makeMiniModel()

    # 1) processFramesBatch must NOT amplify -90 dBFS room hiss (std=3e-5) to std~1.0 (+90 dB)
    seenStd: list[float] = []
    hook = model.framewiseFeatureExtractor.register_forward_pre_hook(
        lambda _mod, inp: seenStd.append(float(inp[0].std().item()))
    )
    torch.manual_seed(77)
    hissFrames = torch.randn((1, 1, 16, model.windowSize)) * 3e-5  # ~-90 dBFS
    model.processFramesBatch(hissFrames)
    hook.remove()
    assert len(seenStd) == 1
    assert seenStd[0] < 0.35, f"Silence/hiss was over-amplified to std={seenStd[0]:.4f}"

    # 2) transcribe must run under torch.no_grad() (0 autograd graph leak) and skip post-EOF zero-pad segments
    gradStates: list[bool] = []
    origTF = model.transcribeFrames

    def _spyTF(framesBatch, *args, **kwargs):
        gradStates.append(torch.is_grad_enabled())
        return origTF(framesBatch, *args, **kwargs)

    monkeypatch.setattr(model, "transcribeFrames", _spyTF)
    # 1.2s audio with step=1.0s, segment=2.0s => padTimeBegin=1.0s; segments at beginTime=-1.0, 0.0, 1.0 (NOT >= 1.2!)
    audio = torch.zeros((int(1.2 * model.fs), 1), dtype=torch.float32, requires_grad=True)
    events = model.transcribe(audio, stepInSecond=1.0, segmentSizeInSecond=2.0)
    assert gradStates and all(g is False for g in gradStates), f"transcribe leaked autograd: {gradStates}"
    # With 1.2s audio, step=1.0s, pad=1.0s => total padded 3.2s; old code ran 4 segs (i=0,1,2,3 -> beginTime=2.0 > 1.2!)
    assert len(gradStates) <= 3, f"Executed post-EOF phantom zero-pad segment(s): {len(gradStates)} calls"
    assert all(e.end <= 1.2 + 1e-4 for e in events)


def test_fx77_velocity_int_clamped_drop_sub_1ms_ghost_and_computestats_pedal_exclusion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[FX77.2 / F-05, F-06] velocity is int in [1,127], <1ms ghosts dropped, and computeStats excludes pedals."""
    model = _makeMiniModel()
    nSym = len(model.targetMIDIPitch)
    nFrame = 12
    frames = torch.zeros((1, 1, nFrame, model.windowSize), dtype=torch.float32)

    # Stub processFramesBatch to emit:
    # - pitch 60 (idx=41): valid interval (2, 6) AND degenerate singleton (8, 8)
    # Force velocityPredictor logits to peak at class 0 (tests clamping 0 -> 1 & mse int cast!)
    class _FakeCrf:
        def decode(self, forcedStartPos=None, forward=False):
            paths = [[] for _ in range(nSym)]
            paths[60 - 19] = [(2, 6), (8, 8)]
            return paths

    fakeCtx = torch.zeros((1, nSym, nFrame, model.conf.baseSize * model.conf.scoringExpansionFactor))
    monkeypatch.setattr(model, "processFramesBatch", lambda fb: (_FakeCrf(), fakeCtx))
    with torch.no_grad():
        for m in model.velocityPredictor.modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.zero_()
                m.bias.zero_()
        model.velocityPredictor[-1].bias[0] = 20.0  # forces argmax=0 and mse~0.0
        for m in model.refinedOFPredictor.modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.zero_()
                m.bias.zero_()

    for crit in ("hamming", "mse", "match", "mae"):
        notesBatch, _ = model.transcribeFrames(frames, velocityCriteron=crit)
        notes = notesBatch[0]
        assert len(notes) == 1, f"Expected sub-1ms singleton (8,8) dropped, got {notes}"
        assert isinstance(notes[0].velocity, int), f"velocity ({crit}) was {type(notes[0].velocity)}, expected int"
        assert 1 <= notes[0].velocity <= 127, f"velocity ({crit}) out of [1, 127]: {notes[0].velocity}"
        assert (notes[0].end - notes[0].start) >= 1e-3

    # computeStats MUST exclude pedal tracks (-64, -67) from seVelocityForced and framewise counts
    xAudio = torch.zeros((1, int(0.5 * model.fs), 1), dtype=torch.float32)
    pedalOnlyGt = [[Note(start=0.05, end=0.35, pitch=-64, velocity=127)]]
    # Restore real processFramesBatch? No, fakeCtx has same shape; use matching nFrame from makeFrame
    from engine.neural.transkun.Util import makeFrame

    nFReal = makeFrame(xAudio.transpose(-1, -2), model.hopSize, model.windowSize).shape[-2]
    fakeCtx2 = torch.zeros((1, nSym, nFReal, model.conf.baseSize * model.conf.scoringExpansionFactor))
    monkeypatch.setattr(model, "processFramesBatch", lambda fb: (_FakeCrf(), fakeCtx2))
    stats = model.computeStats(xAudio, pedalOnlyGt)
    assert stats["seVelocityForced"] == pytest.approx(0.0, abs=1e-6), f"Pedal velocity poisoned seVelocityForced: {stats}"
    assert stats["nGTFramewise"] == 0, f"Pedal track was NOT excluded from framewise GT: {stats}"


def test_fx77_left_pad_pedal_hijack_non_contiguous_get_device_and_import_hygiene(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[FX77.3 / F-02, M-01, M-03, M-06, L-02] No t<0 pedal hijack, syncopated pedal preserved, getDevice safe, no star-imports."""
    model = _makeMiniModel()

    # 1) Left-pad hallucination at t<0 MUST NOT pull a real pedal at t=0.05s back to t=0.0,
    #    and two syncopated pedals within the same segment (gap 50ms <= 80ms) MUST NOT be merged!
    callCount = [0]

    def _fakeTranscribeFrames(framesBatch, forcedStartPos=None, velocityCriteron="hamming", onsetBound=None, lastFrameIdx=None):
        idx = callCount[0]
        callCount[0] += 1
        if idx == 0:
            # beginTime = -1.0s:
            # - hallucination at local [0.20, 0.80] => global [-0.80, -0.20] (strictly t < 0!)
            # - real pedal 1 at local [1.05, 1.40] => global [0.05, 0.40]
            # - real pedal 2 at local [1.45, 1.80] => global [0.45, 0.80] (syncopated 50ms gap in SAME segment!)
            evs = [
                Note(start=0.20, end=0.80, pitch=-64, velocity=127, hasOnset=True, hasOffset=True),
                Note(start=1.05, end=1.40, pitch=-64, velocity=127, hasOnset=True, hasOffset=True),
                Note(start=1.45, end=1.80, pitch=-64, velocity=127, hasOnset=True, hasOffset=True),
            ]
            return [evs], [0] * len(model.targetMIDIPitch)
        return [[]], [0] * len(model.targetMIDIPitch)

    monkeypatch.setattr(model, "transcribeFrames", _fakeTranscribeFrames)
    audio = torch.zeros((int(1.0 * model.fs), 1), dtype=torch.float32)
    out = model.transcribe(audio, stepInSecond=1.0, segmentSizeInSecond=2.0)
    pedals = [n for n in out if n.pitch == -64]
    assert len(pedals) == 2, f"Syncopated pedals were wrongly merged or left-pad hallucination kept: {pedals}"
    assert pedals[0].start == pytest.approx(0.05, abs=1e-4), f"Left-pad hallucination hijacked pedal start: {pedals[0]}"

    # 2) getDevice() must NOT crash StopIteration on an empty/parameterless module
    emptyModel = object.__new__(TransKun)
    torch.nn.Module.__init__(emptyModel)
    assert emptyModel.getDevice() == torch.device("cpu")

    # 3) Explicit imports (0 star-imports), no hardcoded Linux __main__ path
    src = pathlib.Path("engine/neural/transkun/ModelTransformer.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    starImports = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names)
    ]
    assert starImports == [], f"Wildcard star-imports still present at lines: {starImports}"
    assert "/data/maestro/" not in src, "Hardcoded Linux __main__ dataset path still present"


def test_rf2b2_27_28_stitch_pedal_gap_closes_offset_and_log_prob_fp16_bf16(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[RF2B2-27/28] Cross-segment pedal gap >80ms closes prior hasOffset, & log_prob supports fp16/bf16 scatter_add."""
    from engine.neural.transkun.CRF.NeuralSemiCRFInterval import NeuralSemiCRFInterval
    from engine.neural.transkun.ModelTransformer import _stitchPedalEvent
    from engine.neural.transkun.Util import makeFrame

    # RF2B2-27: cross-segment pedal with hasOffset=False followed by new pedal >80ms later must close lastE.hasOffset=True
    prevPed = Note(start=0.20, end=1.00, pitch=-64, velocity=127, hasOnset=True, hasOffset=False)
    nextPed = Note(start=1.20, end=1.80, pitch=-64, velocity=127, hasOnset=True, hasOffset=True)
    eventsList = [prevPed]
    handled = _stitchPedalEvent(nextPed, eventsList, fromPrevSeg=True)
    assert handled is False
    assert prevPed.hasOffset is True, "Prior unclosed pedal left hasOffset=False after >80ms cross-segment gap"

    # RF2B2-28: TransKun.log_prob must cast (logProbVel + logProbOF + logProbOFPres) to logProb.dtype for fp16 & bf16
    model = _makeMiniModel()
    nSym = len(model.targetMIDIPitch)
    xAudio = torch.zeros((1, int(0.5 * model.fs), 1), dtype=torch.float32)
    nFrame = makeFrame(xAudio.transpose(-1, -2), model.hopSize, model.windowSize).shape[-2]
    notesBatch = [[Note(start=0.05, end=0.30, pitch=60, velocity=80)]]
    trilMask = torch.tril(torch.ones((nFrame, nFrame), dtype=torch.bool)).unsqueeze(-1)
    baseScore = torch.where(trilMask, torch.zeros((nFrame, nFrame, nSym)), torch.full((nFrame, nFrame, nSym), float("-inf")))
    baseNoise = torch.zeros((nFrame - 1, nSym))
    fakeCtx = torch.zeros((1, nSym, nFrame, model.conf.baseSize * model.conf.scoringExpansionFactor), dtype=torch.float32)

    for dtype in (torch.float16, torch.bfloat16):
        crf = NeuralSemiCRFInterval(baseScore.to(dtype), baseNoise.to(dtype))
        monkeypatch.setattr(model, "processFramesBatch", lambda fb, _c=crf: (_c, fakeCtx))
        lp = model.log_prob(xAudio, notesBatch)
        assert lp.dtype == dtype and torch.isfinite(lp).all()

