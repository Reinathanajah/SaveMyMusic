from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

import engine.coupled.TranskunCacheBridge as tcb
from engine.coupled.TranskunCacheBridge import (
    _decodeAttributesAndBuildNotes,
    _extractSegmentFrameMarginS0,
    _mergeSegmentNotes,
    computeCalibratedIntervalPosteriors,
    extractSegmentWithPreUpCache,
    reconstructScoresFromPreUp,
    transcribeWithCacheAndPosteriors,
)
from engine.neural.transkun.Data import Note


class _FakeCrf:
    def __init__(self, score: torch.Tensor, noiseScore: torch.Tensor) -> None:
        self.score = score
        self.noiseScore = noiseScore


class _MockBackbone(nn.Module):
    def __init__(self, dim: int = 4) -> None:
        super().__init__()
        self.upsampleProjOnly = True
        self.upConv1dSkip = nn.Conv1d(dim, dim, kernel_size=1)
        self.upConv1d = nn.Conv1d(dim, dim, kernel_size=1)


class _MockTranskunModel(nn.Module):
    """Pure-PyTorch lightweight Transkun stub (zero 2.0.pt weight loading)."""

    def __init__(
        self,
        *,
        fs: int = 44100,
        hopSize: int = 1024,
        windowSize: int = 2048,
        segSec: float = 16.0,
        hopSec: float = 8.0,
        dim: int = 4,
        fixedScore: torch.Tensor | None = None,
        fixedNoise: torch.Tensor | None = None,
        ofPresBias: float = 2.0,
        velLogitsOverride: torch.Tensor | None = None,
        ofRawOverride: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.fs = fs
        self.hopSize = hopSize
        self.windowSize = windowSize
        self.segmentSizeInSecond = segSec
        self.segmentHopSizeInSecond = hopSec
        self.targetMIDIPitch = list(range(21, 109)) + [-64, -67]
        self.useInnerProductScorer = True
        self.backbone = _MockBackbone(dim=dim)
        self.dim = dim
        self.fixedScore = fixedScore
        self.fixedNoise = fixedNoise
        self.ofPresBias = ofPresBias
        self.velLogitsOverride = velLogitsOverride
        self.ofRawOverride = ofRawOverride
        self.callBeginTimes: list[int] = []

    def scorer(self, ctxSub: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # ctxSub: [B, nSel, T, D]
        nBatch, nSel, tLen, _ = ctxSub.shape
        s = torch.zeros((tLen, tLen, nBatch, nSel), dtype=ctxSub.dtype, device=ctxSub.device)
        sSkip = torch.zeros((tLen - 1, nBatch, nSel), dtype=ctxSub.dtype, device=ctxSub.device)
        return s, sSkip

    def processFramesBatch(self, framesBatch: torch.Tensor) -> tuple[_FakeCrf, torch.Tensor]:
        nFrame = int(framesBatch.shape[-2])
        self.callBeginTimes.append(nFrame)
        nSym = len(self.targetMIDIPitch)
        hPre = torch.zeros((nSym, self.dim, nFrame), dtype=torch.float32)
        up = self.backbone.upConv1dSkip(hPre)
        ctxBatch = up.unsqueeze(0).permute(0, 1, 3, 2)  # [1, nSym, T, D]
        if self.fixedScore is not None and self.fixedNoise is not None:
            score = self.fixedScore[:nFrame, :nFrame, :].clone()
            noise = self.fixedNoise[: nFrame - 1, :].clone()
        else:
            score = torch.full((nFrame, nFrame, nSym), -12.0, dtype=torch.float32)
            noise = torch.zeros((nFrame - 1, nSym), dtype=torch.float32)
        return _FakeCrf(score, noise), ctxBatch

    def fetchIntervalFeaturesBatch(
        self, ctxBatch: torch.Tensor, pathBatch: list[list[list[tuple[int, int]]]]
    ) -> tuple[torch.Tensor, torch.Tensor, None, None]:
        nTotal = sum(len(p) for p in pathBatch[0])
        ctxA = torch.zeros((nTotal, self.dim), dtype=ctxBatch.dtype, device=ctxBatch.device)
        ctxB = torch.zeros((nTotal, self.dim), dtype=ctxBatch.dtype, device=ctxBatch.device)
        return ctxA, ctxB, None, None

    def velocityPredictor(self, attrIn: torch.Tensor) -> torch.Tensor:
        if self.velLogitsOverride is not None:
            return self.velLogitsOverride
        n = int(attrIn.shape[0])
        logits = torch.full((n, 128), -8.0, dtype=attrIn.dtype, device=attrIn.device)
        logits[:, 80] = 6.0
        return logits

    def refinedOFPredictor(self, attrIn: torch.Tensor) -> torch.Tensor:
        n = int(attrIn.shape[0])
        if self.ofRawOverride is not None:
            ofRaw = self.ofRawOverride
        else:
            ofRaw = torch.zeros((n, 2), dtype=attrIn.dtype, device=attrIn.device)
        ofPres = torch.full((n, 2), float(self.ofPresBias), dtype=attrIn.dtype, device=attrIn.device)
        return torch.cat([ofRaw, ofPres], dim=-1)


def test_fx149_1a_stitching_s0_sustained_duration_not_truncated() -> None:
    """[FX149.1|FATAL] _extractSegmentFrameMarginS0 must not truncate sustained notes (>371ms / 16 frames)."""
    nFrame = 90  # ~2.09 s at 1024/44100
    nSym = 90
    model = SimpleNamespace(targetMIDIPitch=list(range(21, 109)) + [-64, -67])
    scoreRaw = torch.full((nFrame, nFrame, nSym), -20.0, dtype=torch.float32)
    noiseScore = torch.zeros((nFrame - 1, nSym), dtype=torch.float32)

    # C4 (MIDI 60 -> symIdx 39) sustained 65 frames (~1.51 s >> 16 frames = 371 ms)
    symC4 = 60 - 21
    scoreRaw[70, 5, symC4] = 12.0
    frameS0 = _extractSegmentFrameMarginS0(model, scoreRaw, noiseScore)
    assert float(frameS0[symC4, 5]) >= 10.0, (
        f"Sustained 1.51s note S0 truncated by maxDurFrames=16: got {float(frameS0[symC4, 5]):.2f}"
    )


def test_fx149_1b_stitching_score_eff_parity_and_hbound_zero_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    """[FX149.1|FATAL] Posteriors/frameS0 use scoreEff (same as path), hBound=1.0 on bSum<=1e-9 or NaN, and batched FB."""
    nFrame = 12
    nSym = 90
    symC4 = 60 - 21
    scoreRaw = torch.full((nFrame, nFrame, nSym), -8.0, dtype=torch.float32)
    noiseScore = torch.zeros((nFrame - 1, nSym), dtype=torch.float32)
    deltaScore = torch.zeros((nFrame, nFrame, nSym), dtype=torch.float32)
    deltaScore[6, 2, symC4] = 18.0  # scoreEff[6, 2, symC4] = +10.0

    mockModel = _MockTranskunModel(fixedScore=scoreRaw, fixedNoise=noiseScore)
    framesBatch = torch.zeros((1, nFrame, 2048), dtype=torch.float32)
    bundle = extractSegmentWithPreUpCache(mockModel, framesBatch, deltaScore=deltaScore, computeMarginals=True)

    c4Notes = [n for n in bundle.notes if n.pitch == 60]
    assert len(c4Notes) == 1, f"Expected deltaScore-promoted C4 note, got {c4Notes}"
    assert float(c4Notes[0].pOnset) >= 0.85 and float(c4Notes[0].s0Nat) >= 9.0, (
        f"Posterior computed on scoreRaw instead of scoreEff: pOnset={c4Notes[0].pOnset}, s0Nat={c4Notes[0].s0Nat}"
    )
    assert bundle.frameS0 is not None and float(bundle.frameS0[symC4, 2]) >= 9.0

    # Zero-mass marginal (bSum <= 1e-9) and NaN must return hBound=1.0 (maximum uncertainty, NEVER 0.0!)
    zeroScore = torch.full((10, 10, 2), -45.0, dtype=torch.float32)
    zeroNoise = torch.full((9, 2), 6.0, dtype=torch.float32)
    postZero = computeCalibratedIntervalPosteriors(zeroScore, zeroNoise, [[(2, 6)], []], [0, 0])
    assert postZero[(0, 2, 6)][2] == 1.0, f"Zero-mass bSum returned fake certainty hBound={postZero[(0, 2, 6)][2]}"

    nanScore = zeroScore.clone()
    nanScore[6, 2, 0] = float("nan")
    postNan = computeCalibratedIntervalPosteriors(nanScore, zeroNoise, [[(2, 6)], []], [0, 0])
    assert postNan[(0, 2, 6)][2] == 1.0, f"NaN marginal returned fake certainty hBound={postNan[(0, 2, 6)][2]}"

    # Batched forward_backwardOld across distinct forcedStartPos matches exact per-track reference
    torch.manual_seed(7)
    sMulti = torch.randn((14, 14, 4), dtype=torch.float32) * 0.6 - 1.5
    nMulti = torch.randn((13, 4), dtype=torch.float32) * 0.3
    ivsMulti = [[(1, 5)], [(3, 8)], [(5, 10)], [(6, 12)]]
    startsMulti = [0, 2, 4, 5]
    refOut: dict[tuple[int, int, int], tuple[float, float, float, float]] = {}
    for k in range(4):
        subIvs = [[] for _ in range(4)]
        subIvs[k] = ivsMulti[k]
        refOut.update(computeCalibratedIntervalPosteriors(sMulti, nMulti, subIvs, startsMulti))

    fbCalls = 0
    origFb = tcb.forward_backwardOld

    def _countingFb(s: torch.Tensor, n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nonlocal fbCalls
        fbCalls += 1
        return origFb(s, n)

    monkeypatch.setattr(tcb, "forward_backwardOld", _countingFb)
    batchedOut = computeCalibratedIntervalPosteriors(sMulti, nMulti, ivsMulti, startsMulti)
    assert fbCalls == 1, f"Expected 1 batched forward_backwardOld call, got {fbCalls}"
    for key, refVal in refOut.items():
        gotVal = batchedOut[key]
        assert all(abs(a - b) < 1e-4 for a, b in zip(gotVal, refVal)), f"Batched mismatch on {key}: {gotVal} vs {refVal}"


def test_fx149_2a_stitching_last_frame_idx_off_by_one_and_chronological_merge() -> None:
    """[FX149.2|FATAL] Clamp off-by-1 lastFrameIdx to nFrame-1 and preserve chronological order & sustained length in merge."""
    nFrame = 10
    nSym = 90
    symC4 = 60 - 21
    score = torch.full((nFrame, nFrame, nSym), -12.0, dtype=torch.float32)
    noise = torch.zeros((nFrame - 1, nSym), dtype=torch.float32)
    score[nFrame - 1, 2, symC4] = 15.0  # Sustained note reaching exact right boundary e = nFrame - 1

    mockModel = _MockTranskunModel(fixedScore=score, fixedNoise=noise, ofPresBias=-3.0)
    framesBatch = torch.zeros((1, nFrame, 2048), dtype=torch.float32)
    # Pass off-by-1 lastFrameIdx=nFrame (like round(segSize/hopSize) when off-by-1)
    bundle = extractSegmentWithPreUpCache(mockModel, framesBatch, lastFrameIdx=nFrame, computeMarginals=True)
    c4Notes = [n for n in bundle.notes if n.pitch == 60]
    assert len(c4Notes) == 1 and c4Notes[0].hasOffset is False, (
        f"Off-by-1 lastFrameIdx forced hasOffset=True on right-boundary sustained note: {c4Notes}"
    )

    # _mergeSegmentNotes chronological preservation when earlier onset arrives in later segment
    eventsByType: dict[int, list[Note]] = defaultdict(list)
    _mergeSegmentNotes(eventsByType, [Note(5.00, 7.00, 60, 80, hasOnset=True, hasOffset=True)], beginTime=0.0)
    _mergeSegmentNotes(eventsByType, [Note(4.50, 5.10, 60, 80, hasOnset=True, hasOffset=True)], beginTime=0.0)
    starts = [n.start for n in eventsByType[60]]
    assert starts == sorted(starts), f"Chronological order broken after merge: {eventsByType[60]}"
    assert eventsByType[60][0].end <= eventsByType[60][1].start + 1e-9

    # Same-onset shorter re-decode within 45ms must NOT shorten an existing longer note
    eventsByType2: dict[int, list[Note]] = defaultdict(list)
    _mergeSegmentNotes(eventsByType2, [Note(5.00, 7.00, 60, 80, hasOnset=True, hasOffset=True)], beginTime=0.0)
    _mergeSegmentNotes(eventsByType2, [Note(5.01, 5.40, 60, 82, hasOnset=True, hasOffset=True)], beginTime=0.0)
    assert len(eventsByType2[60]) == 1 and eventsByType2[60][0].end >= 7.00, (
        f"Shorter re-decode truncated sustained note: {eventsByType2[60]}"
    )


def test_fx149_2b_stitching_right_zero_pad_loop_stops_at_audio_end() -> None:
    """[FX149.2|FATAL] Segment loop stops before right zero-padding and skips empty audio."""
    # fs=100, hopSize=10, windowSize=20, segSec=1.6 (160), hopSec=0.8 (80), padSamples=80
    # Real audio 0.8s (80 samples) -> real audio spans xPad[80..160).
    # seg 0: i=0 (beginTime=-0.8), seg 1: i=80 (beginTime=0.0). i=160 (beginTime=+0.8) is 100% right zero-padding!
    mockModel = _MockTranskunModel(fs=100, hopSize=10, windowSize=20, segSec=1.6, hopSec=0.8)
    x = torch.zeros((80, 1), dtype=torch.float32)
    transcribeWithCacheAndPosteriors(mockModel, x, stateTensor=None, computeMarginals=False)
    assert len(mockModel.callBeginTimes) == 2, (
        f"Segment loop ran into right zero-padding: executed {len(mockModel.callBeginTimes)} segments instead of 2"
    )

    # Empty audio must execute 0 forward passes
    mockEmpty = _MockTranskunModel(fs=100, hopSize=10, windowSize=20, segSec=1.6, hopSec=0.8)
    evsEmpty, recsEmpty = transcribeWithCacheAndPosteriors(mockEmpty, torch.zeros((0, 1)), computeMarginals=False)
    assert evsEmpty == [] and recsEmpty == [] and len(mockEmpty.callBeginTimes) == 0


def test_fx149_3a_stitching_reconstruct_preup_and_pvel_nan_shape_guards() -> None:
    """[FX149.3|HIGH] Guard shape/NaN in reconstructScoresFromPreUp, deltaScore, pVel, and ContinuousBernoulli."""
    mockModel = _MockTranskunModel(dim=4)
    goodPre = np.zeros((1, 90, 4, 10), dtype=np.float32)

    # NaN in hPreUp
    nanPre = goodPre.copy()
    nanPre[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        reconstructScoresFromPreUp(mockModel, nanPre, nFrames=10)

    # Empty, duplicate, and OOB dirtySyms
    for badSyms in ([], [2, 2], [-1], [90]):
        with pytest.raises(ValueError):
            reconstructScoresFromPreUp(mockModel, goodPre, nFrames=10, dirtySyms=badSyms)

    # nFrames > available upsampled frames
    with pytest.raises(ValueError):
        reconstructScoresFromPreUp(mockModel, goodPre, nFrames=15)

    # Mismatched or NaN deltaScore
    with pytest.raises(ValueError):
        reconstructScoresFromPreUp(mockModel, goodPre, nFrames=10, dirtySyms=[0, 1], deltaScore=torch.zeros((10, 10, 90)))
    nanDelta = torch.zeros((10, 10, 2), dtype=torch.float32)
    nanDelta[5, 2, 0] = float("nan")
    with pytest.raises(ValueError):
        reconstructScoresFromPreUp(mockModel, goodPre, nFrames=10, dirtySyms=[0, 1], deltaScore=nanDelta)

    # NaN / bad-class logitsVel and NaN ofRaw in _decodeAttributesAndBuildNotes
    ctxBatch = torch.zeros((1, 90, 10, 4), dtype=torch.float32)
    path: list[list[tuple[int, int]]] = [[] for _ in range(90)]
    path[39] = [(2, 5)]

    badVelClassModel = _MockTranskunModel(velLogitsOverride=torch.zeros((1, 64), dtype=torch.float32))
    with pytest.raises(ValueError):
        _decodeAttributesAndBuildNotes(badVelClassModel, ctxBatch, path, 9, {})

    nanVelModel = _MockTranskunModel(velLogitsOverride=torch.full((1, 128), float("nan"), dtype=torch.float32))
    with pytest.raises(ValueError):
        _decodeAttributesAndBuildNotes(nanVelModel, ctxBatch, path, 9, {})

    nanOfModel = _MockTranskunModel(ofRawOverride=torch.full((1, 2), float("nan"), dtype=torch.float32))
    with pytest.raises(ValueError):
        _decodeAttributesAndBuildNotes(nanOfModel, ctxBatch, path, 9, {})


def test_fx149_3b_stitching_resolve_overlapping_preserves_posterior_attrs(monkeypatch: pytest.MonkeyPatch) -> None:
    """[FX149.3|HIGH] Posterior attributes survive even when resolveOverlapping returns cloned Note instances."""
    nFrame = 17
    nSym = 90
    symC4 = 60 - 21
    score = torch.full((nFrame, nFrame, nSym), -12.0, dtype=torch.float32)
    noise = torch.zeros((nFrame - 1, nSym), dtype=torch.float32)
    score[13, 10, symC4] = 14.0  # Real audio region after 8-frame pad

    mockModel = _MockTranskunModel(
        fs=100, hopSize=10, windowSize=20, segSec=1.6, hopSec=0.8, fixedScore=score, fixedNoise=noise
    )

    def _cloningResolveOverlapping(noteEvents: list[Note]) -> list[Note]:
        # Simulate cloning implementation that strips monkey-patched dynamic attributes
        clones = [Note(n.start, n.end, n.pitch, n.velocity, n.hasOnset, n.hasOffset) for n in noteEvents]
        return tcb.resolveOverlapping.__wrapped__(clones) if hasattr(tcb.resolveOverlapping, "__wrapped__") else sorted(
            [c for c in clones if c.start < c.end], key=lambda c: (c.start, c.end, c.pitch)
        )

    monkeypatch.setattr(tcb, "resolveOverlapping", _cloningResolveOverlapping)
    x = torch.zeros((80, 1), dtype=torch.float32)
    eventsAll, records = transcribeWithCacheAndPosteriors(mockModel, x, stateTensor=None, computeMarginals=True)
    assert len(eventsAll) >= 1 and len(records) >= 1
    assert records[0].s0Nat >= 12.0 and records[0].pOnset >= 0.85, (
        f"Posterior attrs lost across cloning resolveOverlapping: {records[0]}"
    )


def test_rf2b4_16_17_continuation_preserves_onset_attrs_and_chronological_dedup_clamp() -> None:
    """[RF2B4-16|17] Continuation keeps dstEv onset attrs (combines pActive); seam dedup keeps hasOffset & clamps."""
    # RF2B4-16: continuation segment must NOT overwrite onset-anchored attrs on dstEv
    evOn = Note(0.50, 8.00, 60, 82, hasOnset=True, hasOffset=False)
    evOn.pOnset, evOn.pActive, evOn.hBound = 0.94, 0.90, 0.12
    evOn.s0Nat, evOn.velocityMean, evOn.velocityEntropy = 11.5, 82.0, 0.45

    evCont = Note(0.00, 2.00, 60, 40, hasOnset=False, hasOffset=True)
    evCont.pOnset, evCont.pActive, evCont.hBound = 0.05, 0.70, 0.99
    evCont.s0Nat, evCont.velocityMean, evCont.velocityEntropy = -3.0, 40.0, 3.80

    byType: dict[int, list[Note]] = defaultdict(list)
    _mergeSegmentNotes(byType, [evOn], beginTime=0.0)
    _mergeSegmentNotes(byType, [evCont], beginTime=8.0)
    assert len(byType[60]) == 1
    stitched = byType[60][0]
    assert stitched.end == pytest.approx(10.0) and stitched.hasOffset is True
    assert stitched.pOnset == pytest.approx(0.94)
    assert stitched.s0Nat == pytest.approx(11.5)
    assert stitched.velocityMean == pytest.approx(82.0)
    assert stitched.velocityEntropy == pytest.approx(0.45)
    assert stitched.hBound == pytest.approx(0.12)
    assert 0.70 < stitched.pActive < 0.90

    # RF2B4-17a: seam dedup within 45ms preserves hasOffset=True when lastEv had hasOffset=True
    byType2: dict[int, list[Note]] = defaultdict(list)
    _mergeSegmentNotes(byType2, [Note(5.00, 7.00, 60, 80, hasOnset=True, hasOffset=True)], beginTime=0.0)
    _mergeSegmentNotes(byType2, [Note(5.02, 6.20, 60, 81, hasOnset=True, hasOffset=False)], beginTime=0.0)
    assert len(byType2[60]) == 1 and byType2[60][0].hasOffset is True and byType2[60][0].end >= 7.00

    # RF2B4-17b: out-of-order chronological insert dedups <=45ms against neighbor & clamps prev.end <= ev.start
    byType3: dict[int, list[Note]] = defaultdict(list)
    _mergeSegmentNotes(byType3, [Note(2.00, 3.50, 60, 80, hasOnset=True, hasOffset=True)], beginTime=0.0)
    _mergeSegmentNotes(byType3, [Note(5.00, 6.00, 60, 80, hasOnset=True, hasOffset=True)], beginTime=0.0)
    _mergeSegmentNotes(byType3, [Note(2.02, 3.80, 60, 81, hasOnset=True, hasOffset=False)], beginTime=0.0)
    assert len(byType3[60]) == 2, f"Out-of-order <=45ms duplicate not deduped: {byType3[60]}"
    assert byType3[60][0].hasOffset is True and byType3[60][0].end == pytest.approx(3.80)

    byType4: dict[int, list[Note]] = defaultdict(list)
    _mergeSegmentNotes(byType4, [Note(2.00, 3.00, 60, 80, hasOnset=True, hasOffset=True)], beginTime=0.0)
    _mergeSegmentNotes(byType4, [Note(5.00, 6.00, 60, 80, hasOnset=True, hasOffset=True)], beginTime=0.0)
    _mergeSegmentNotes(byType4, [Note(2.50, 4.00, 60, 80, hasOnset=True, hasOffset=True)], beginTime=0.0)
    assert byType4[60][0].end <= byType4[60][1].start


def test_b5_02b_down_conv_skip_and_s0_calibration_in_state_tensor(tmp_path) -> None:
    """[T5a / B5-02b] downConvSkip keeps upConv1dSkip hook intact & persists s0Temperature/s0Bias in StateTensor."""
    from engine.coupled.StateTensor import StateTensor
    from engine.spectral.NeuralPiano import _applyTranskunAdapter

    class _DownSkipBackbone(nn.Module):
        def __init__(self, dim: int = 4) -> None:
            super().__init__()
            self.upsampleProjOnly = True
            self.downConv = nn.Sequential(
                nn.ConstantPad2d((2, 1, 4, 3), value=0.0),
                nn.Conv2d(2, 4, 3, padding=1, stride=(2, 1)),
                nn.Conv2d(4, dim, 3, padding=1, stride=(2, 2)),
                nn.Conv2d(dim, dim, 3, padding=1, stride=(2, 2)),
            )
            self.upConv1dSkip = nn.Conv1d(dim, dim, kernel_size=1)

    model = _MockTranskunModel(segSec=1.0, hopSec=0.5, dim=4)
    model.backbone = _DownSkipBackbone(dim=4)

    def _procDownSkip(framesBatch: torch.Tensor):
        nFrame = int(framesBatch.shape[-2])
        nSym = len(model.targetMIDIPitch)
        hPre = torch.zeros((nSym, model.dim, nFrame), dtype=torch.float32)
        up = model.backbone.upConv1dSkip(hPre)
        ctxBatch = up.unsqueeze(0).permute(0, 1, 3, 2)
        score = torch.full((nFrame, nFrame, nSym), -12.0, dtype=torch.float32)
        noise = torch.zeros((nFrame - 1, nSym), dtype=torch.float32)
        return _FakeCrf(score, noise), ctxBatch

    model.processFramesBatch = _procDownSkip  # type: ignore[method-assign]

    calAdapter = tmp_path / "cal_adapter.pt"
    torch.save(
        {
            "backbone.downConvSkip.weight": torch.zeros((4, 2, 8, 4)),
            "backbone.downConvSkip.bias": torch.zeros((4,)),
            "s0_temperature": torch.tensor(1.35),
            "s0_bias": torch.tensor(-0.25),
        },
        calAdapter,
    )
    _applyTranskunAdapter(model, calAdapter, "cpu")
    assert hasattr(model.backbone, "downConvSkip")
    assert getattr(model, "s0Temperature", None) == pytest.approx(1.35)
    assert getattr(model, "s0Bias", None) == pytest.approx(-0.25)

    x = torch.zeros((44100, 1), dtype=torch.float32)
    with StateTensor.openRun("b5_02b_downskip", sampleRate=44100, durationSec=1.0, scratchRoot=tmp_path) as z:
        transcribeWithCacheAndPosteriors(model=model, x=x, stateTensor=z, computeMarginals=False, timeScale=1.0)
        assert z.s0Temperature == pytest.approx(1.35)
        assert z.s0Bias == pytest.approx(-0.25)
        assert z.transkunTimeScale == pytest.approx(1.0)
        seg0 = z.loadTranskunPreUp(0)
        sSub, sSkip, _ = reconstructScoresFromPreUp(model, seg0, z.transkunSegments[0].nFrames)
        assert sSub.ndim == 3 and sSkip.ndim == 2
        assert len(model.backbone.upConv1dSkip._forward_pre_hooks) == 0

