from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from engine.coupled.StateTensor import NotePosteriorRecord, StateTensor
from engine.neural.transkun.CRF.NeuralSemiCRFInterval import NeuralSemiCRFInterval, forward_backwardOld
from engine.neural.transkun.Data import Note, resolveOverlapping
from engine.neural.transkun.Util import makeFrame

_POSTERIOR_ATTRS: tuple[str, ...] = ("pOnset", "pActive", "hBound", "s0Nat", "velocityMean", "velocityEntropy")
_MASK_NEG_SCORE = -1e4
_VEL_NUM_BINS = 128


@dataclass
class SegmentDecodeBundle:
    """Single-segment First-End-Read output: decoded notes, `hPreUp` (fp32), posteriors, and `frameS0`."""

    notes: list[Note]
    lastPos: list[int]
    hPreUp: np.ndarray  # [1, nSym=90, D=256, tDown] float32
    nFrames: int
    posteriorsByNoteId: dict[int, tuple[float, float, float, float, float]]
    frameS0: np.ndarray | None = None  # [88, nFrames] float16 onset margin S0 - sum(noise)


def _zeroUpperTriangle(score: torch.Tensor) -> torch.Tensor:
    """Ensure upper triangle `e < b` is strictly `0.0` (never `-inf`, avoiding `(-inf)*0 = NaN`)."""
    tLen = score.shape[0]
    trilMask = torch.tril(torch.ones((tLen, tLen), dtype=torch.bool, device=score.device))
    return torch.where(trilMask.unsqueeze(-1), score, torch.zeros_like(score))


def _applyBoundedDeltaScore(score: torch.Tensor, deltaScore: torch.Tensor | None) -> torch.Tensor:
    """Apply optional `Delta S` strictly on `e >= b + 1` after validating shape and finiteness."""
    if score.ndim != 3 or score.shape[0] != score.shape[1]:
        raise ValueError(f"Expected score shape [T, T, nSym], got {tuple(score.shape)}")
    base = _zeroUpperTriangle(score)
    if deltaScore is None:
        return base
    if tuple(deltaScore.shape) != tuple(base.shape):
        raise ValueError(f"deltaScore shape {tuple(deltaScore.shape)} does not match score shape {tuple(base.shape)}")
    deltaDev = deltaScore.to(device=base.device, dtype=base.dtype)
    if not bool(torch.all(torch.isfinite(deltaDev))):
        raise ValueError("deltaScore contains non-finite values (NaN or Inf)")
    strictLower = torch.tril(torch.ones((base.shape[0], base.shape[0]), dtype=torch.bool, device=base.device), diagonal=-1)
    return base + torch.where(strictLower.unsqueeze(-1), deltaDev, torch.zeros_like(base))


def _modelDevice(model: Any) -> torch.device:
    params = list(model.parameters()) if hasattr(model, "parameters") else []
    return params[0].device if params else torch.device("cpu")


def _validateDirtySyms(dirtySyms: list[int], nSym: int) -> list[int]:
    if not dirtySyms:
        raise ValueError("dirtySyms must be non-empty when provided")
    out = [int(s) for s in dirtySyms]
    if len(set(out)) != len(out) or any(s < 0 or s >= nSym for s in out):
        raise ValueError(f"dirtySyms contains duplicate or out-of-range indices for nSym={nSym}: {dirtySyms}")
    return out


def _resolveUpSkipModule(model: Any) -> Any:
    bb = model.backbone
    return bb.upConv1dPixelShuffle if (getattr(bb, "usePixelUnshuffleSkip", False) or hasattr(bb, "upConv1dPixelShuffle")) else bb.upConv1dSkip


def reconstructScoresFromPreUp(
    model: Any, hPreUp: np.ndarray | torch.Tensor, nFrames: int,
    dirtySyms: list[int] | None = None, deltaScore: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reconstruct `(sSub, sSkipSub, ctxSub)` from cached `float32` `hPreUp` (`< 1e-5` parity when `deltaScore=0`)."""
    if int(nFrames) < 1:
        raise ValueError(f"nFrames must be >= 1, got {nFrames}")
    device = _modelDevice(model)
    hTensor = hPreUp.to(device=device, dtype=torch.float32) if isinstance(hPreUp, torch.Tensor) else torch.from_numpy(np.asarray(hPreUp, dtype=np.float32)).to(device=device)
    if hTensor.ndim == 3:
        hTensor = hTensor.unsqueeze(0)
    if hTensor.ndim != 4 or hTensor.shape[0] != 1 or not bool(torch.all(torch.isfinite(hTensor))):
        raise ValueError(f"Expected finite hPreUp shape [1, nSym, D, tDown], got {tuple(hTensor.shape)}")
    if dirtySyms is not None:
        symIdx = torch.tensor(_validateDirtySyms(dirtySyms, int(hTensor.shape[1])), dtype=torch.long, device=device)
        hTensor = hTensor.index_select(dim=1, index=symIdx)

    nBatch, nSel = int(hTensor.shape[0]), int(hTensor.shape[1])
    hFlat = hTensor.flatten(0, 1)
    upSkip = _resolveUpSkipModule(model)
    with torch.no_grad():
        up = upSkip(hFlat) if model.backbone.upsampleProjOnly else (model.backbone.upConv1d(hFlat) + upSkip(hFlat))
        if int(up.shape[-1]) < int(nFrames):
            raise ValueError(f"Upsampled length {int(up.shape[-1])} < requested nFrames {int(nFrames)}")
        ctxSub = up.unflatten(0, (nBatch, nSel))[..., : int(nFrames)].permute(0, 1, 3, 2)
        if model.useInnerProductScorer:
            sSub, sSkipSub = model.scorer(ctxSub)
        else:
            sSub, sSkipSub = model.scorer(model.scorerProj(ctxSub.permute(2, 0, 1, 3).flatten(-2, -1)), 10240)
        sSub3 = _applyBoundedDeltaScore(sSub.flatten(-2, -1) if sSub.ndim == 4 else sSub, deltaScore)
        sSkip2 = sSkipSub.flatten(-2, -1) if sSkipSub.ndim == 3 else sSkipSub
    return sSub3, sSkip2, ctxSub


def _intervalBoundaryEntropy(gradTrack: torch.Tensor, bLoc: int, eLoc: int, relStart: int, tEff: int) -> float:
    """Compute local boundary entropy strictly over valid lower-triangle cells; returns 1.0 on zero/NaN."""
    bLo, bHi = max(relStart, bLoc - 1), min(tEff - 1, bLoc + 1)
    eLo, eHi = max(relStart, eLoc - 1), min(tEff - 1, eLoc + 1)
    sub = gradTrack[eLo : eHi + 1, bLo : bHi + 1]
    eGrid = torch.arange(eLo, eHi + 1, device=sub.device).unsqueeze(1)
    bGrid = torch.arange(bLo, bHi + 1, device=sub.device).unsqueeze(0)
    validVals = sub[eGrid >= bGrid]
    if validVals.numel() == 0 or not bool(torch.all(torch.isfinite(validVals))):
        return 1.0
    block = validVals.clamp(min=0.0)
    bSum = float(block.sum().item())
    if not math.isfinite(bSum) or bSum <= 1e-9:
        return 1.0
    q = block / bSum
    hBound = float((-(q * torch.log(q.clamp(min=1e-12))).sum()).clamp(min=0.0).item())
    return hBound if math.isfinite(hBound) else 1.0


def _collectTrackPosteriors(
    scoreClean: torch.Tensor, gradTrack: torch.Tensor, gradNoiseTrack: torch.Tensor,
    symK: int, intervals: list[tuple[int, int]], fMin: int, relStart: int, tEff: int,
    out: dict[tuple[int, int, int], tuple[float, float, float, float]],
) -> None:
    for b, e in intervals:
        rawS0 = float(scoreClean[e, b, symK].item())
        s0Nat = rawS0 if math.isfinite(rawS0) else 0.0
        bLoc = max(relStart, min(tEff - 1, b - fMin))
        eLoc = max(bLoc, min(tEff - 1, e - fMin))
        bLo, bHi = max(relStart, bLoc - 1), min(tEff - 1, bLoc + 1)
        rawPOn = float(gradTrack[relStart:, bLo : bHi + 1].sum().clamp(0.0, 1.0).item())
        pOnset = rawPOn if math.isfinite(rawPOn) else 0.5
        if eLoc > bLoc:
            rawNoise = float(gradNoiseTrack[bLoc:eLoc].mean().clamp(0.0, 1.0).item())
            pActive = float(max(0.0, min(1.0, 1.0 - rawNoise))) if math.isfinite(rawNoise) else 0.5
        else:
            pActive = pOnset
        out[(symK, b, e)] = (pOnset, pActive, _intervalBoundaryEntropy(gradTrack, bLoc, eLoc, relStart, tEff), s0Nat)


def _prepareBatchedFbInputs(
    scoreClean: torch.Tensor, noiseScore: torch.Tensor,
    activeSyms: list[int], clampedStarts: list[int], fMin: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    idxTensor = torch.tensor(activeSyms, dtype=torch.long, device=scoreClean.device)
    sBatch = scoreClean[fMin:, fMin:, :].index_select(dim=2, index=idxTensor).clone()
    nBatch = noiseScore[fMin:, :].index_select(dim=1, index=idxTensor).clone()
    for locIdx, f0 in enumerate(clampedStarts):
        relStart = f0 - fMin
        if relStart > 0:
            nBatch[:relStart, locIdx] = 0.0
            sBatch[:, :relStart, locIdx] = _MASK_NEG_SCORE
    return sBatch, nBatch


def computeCalibratedIntervalPosteriors(
    score: torch.Tensor,
    noiseScore: torch.Tensor,
    intervalsByTrack: list[list[tuple[int, int]]],
    forcedStartPos: list[int] | None = None,
) -> dict[tuple[int, int, int], tuple[float, float, float, float]]:
    """Compute exact calibrated `(pOnset, pActive, hBound, s0Nat)` using a single batched `forward_backwardOld`."""
    if score.ndim != 3 or score.shape[0] != score.shape[1]:
        raise ValueError(f"Expected score shape [T, T, nSym], got {tuple(score.shape)}")
    tLen, _, nSym = score.shape
    starts = list(forcedStartPos) if forcedStartPos is not None else [0] * nSym
    if len(starts) != nSym:
        raise ValueError(f"forcedStartPos length ({len(starts)}) must equal nSym ({nSym})")
    activeSyms = [k for k, ivs in enumerate(intervalsByTrack) if ivs]
    out: dict[tuple[int, int, int], tuple[float, float, float, float]] = {}
    if not activeSyms or tLen < 2:
        return out

    clampedStarts = [max(0, min(tLen - 2, int(starts[k]))) for k in activeSyms]
    fMin = min(clampedStarts)
    tEff = tLen - fMin
    if tEff < 2:
        return out

    scoreClean = _zeroUpperTriangle(score)
    with torch.no_grad():
        sBatch, nBatch = _prepareBatchedFbInputs(scoreClean, noiseScore, activeSyms, clampedStarts, fMin)
        _, grad, gradNoise = forward_backwardOld(sBatch, nBatch)
        for locIdx, (symK, f0) in enumerate(zip(activeSyms, clampedStarts)):
            _collectTrackPosteriors(
                scoreClean, grad[:, :, locIdx], gradNoise[:, locIdx],
                symK, intervalsByTrack[symK], fMin, f0 - fMin, tEff, out,
            )
        del grad, gradNoise, sBatch, nBatch
    return out


def _predictValidatedVelAndOffsets(
    model: Any, attrIn: torch.Tensor, velocityCriterion: str,
) -> tuple[list[Any], list[float], list[float], list[list[float]], list[list[bool]]]:
    logitsVel = model.velocityPredictor(attrIn)
    if logitsVel.shape[-1] != _VEL_NUM_BINS or not bool(torch.all(torch.isfinite(logitsVel))):
        raise ValueError(f"Invalid velocityPredictor logits: shape={tuple(logitsVel.shape)}, finite check failed")
    pVel = F.softmax(logitsVel, dim=-1)
    wBins = torch.arange(_VEL_NUM_BINS, device=attrIn.device, dtype=pVel.dtype)
    velMeanTensor = (pVel * wBins).sum(-1)
    velEntTensor = (-(pVel * torch.log(pVel.clamp(min=1e-12))).sum(-1) / math.log(float(_VEL_NUM_BINS))).clamp(0.0, 1.0)
    velTensor = velMeanTensor if velocityCriterion == "mse" else torch.argmax(pVel, dim=-1)

    ofRaw, ofPresRaw = model.refinedOFPredictor(attrIn).chunk(2, dim=-1)
    if not (bool(torch.all(torch.isfinite(ofRaw))) and bool(torch.all(torch.isfinite(ofPresRaw)))):
        raise ValueError("Non-finite refinedOFPredictor outputs (NaN or Inf)")
    ofVal = torch.clamp((torch.distributions.ContinuousBernoulli(logits=ofRaw).mean - 0.5) / 0.99, -0.5, 0.5)
    if not bool(torch.all(torch.isfinite(ofVal))):
        raise ValueError("ContinuousBernoulli produced non-finite sub-frame offsets")
    return (
        velTensor.detach().cpu().tolist(), velMeanTensor.detach().cpu().tolist(),
        velEntTensor.detach().cpu().tolist(), ofVal.detach().cpu().tolist(), (ofPresRaw > 0).detach().cpu().tolist(),
    )


def _decodeAttributesAndBuildNotes(
    model: Any, ctxBatch: torch.Tensor, path: list[list[tuple[int, int]]], lastFrameIdx: int,
    posteriors: dict[tuple[int, int, int], tuple[float, float, float, float]], velocityCriterion: str = "hamming",
) -> tuple[list[Note], list[int], dict[int, tuple[float, float, float, float, float]]]:
    """Decode Transkun velocity & continuous sub-frame offset attributes and attach calibrated posteriors."""
    if sum(len(p) for p in path) == 0:
        return [], [0] * len(path), {}
    ctxA, ctxB, _, _ = model.fetchIntervalFeaturesBatch(ctxBatch, [path])
    velList, velMeanList, velEntList, ofList, presList = _predictValidatedVelAndOffsets(
        model, torch.cat([ctxA, ctxB, ctxA * ctxB], dim=-1), velocityCriterion
    )
    frameDur = float(model.hopSize) / float(model.fs)
    notes, lastP, postById, nCount = [], [], {}, 0

    for j, eventType in enumerate(model.targetMIDIPitch):
        isPedal = int(eventType) < 0
        lastEnd, curLastP = 0.0, 0
        for b, e in path[j]:
            curOff = ofList[nCount]
            start = max((b + curOff[0]) * frameDur, lastEnd)
            end = max((e + curOff[1]) * frameDur, start + 1e-8)
            lastEnd = end
            hasOn = (b > 0) or bool(presList[nCount][0])
            hasOff = (e < lastFrameIdx) or bool(presList[nCount][1])
            pOn, pAct, hBnd, s0 = posteriors.get((j, b, e), (0.5, 0.5, 1.0, 0.0))
            vMean = 0.0 if isPedal else float(velMeanList[nCount])
            vEnt = 0.0 if isPedal else float(velEntList[nCount])
            curNote = Note(start=start, end=end, pitch=eventType, velocity=velList[nCount], hasOnset=hasOn, hasOffset=hasOff)
            curNote.pOnset, curNote.pActive, curNote.hBound = pOn, pAct, hBnd
            curNote.s0Nat, curNote.velocityMean, curNote.velocityEntropy = s0, vMean, vEnt
            notes.append(curNote)
            postById[id(curNote)] = (pOn, pAct, hBnd, s0, vMean)
            if hasOff:
                curLastP = e
            nCount += 1
        lastP.append(curLastP)

    notes.sort(key=lambda n: (n.start, n.end, n.pitch))
    return notes, lastP, postById


def _extractSegmentFrameMarginS0(
    model: Any, scoreEff: torch.Tensor, noiseScore: torch.Tensor, maxDurFrames: int | None = None,
) -> np.ndarray:
    """H-08: Compute full-duration `[88, T]` Semi-CRF onset margin `max_L (S[b+L, b] - sum noise)` using `p2sym`."""
    nFrame = int(scoreEff.shape[0])
    out = np.full((88, nFrame), -30.0, dtype=np.float16)
    if nFrame < 2:
        return out
    p2sym = {int(mp): idx for idx, mp in enumerate(model.targetMIDIPitch)}
    presentPairs = [(p - 21, p2sym[p]) for p in range(21, 109) if p in p2sym]
    maxL = (nFrame - 1) if maxDurFrames is None else min(int(maxDurFrames), nFrame - 1)
    if not presentPairs or maxL < 1:
        return out

    keySlots = [pair[0] for pair in presentPairs]
    idxT = torch.tensor([pair[1] for pair in presentPairs], dtype=torch.long, device=scoreEff.device)
    sSel, nSel = scoreEff.index_select(dim=2, index=idxT), noiseScore.index_select(dim=1, index=idxT)
    cumN = torch.cat([nSel.new_zeros((1, len(presentPairs))), torch.cumsum(nSel, dim=0)], dim=0)
    best = torch.full((nFrame, len(presentPairs)), -30.0, dtype=sSel.dtype, device=sSel.device)
    negFloor = torch.tensor(-30.0, dtype=sSel.dtype, device=sSel.device)

    for b0 in range(0, nFrame - 1, 64):
        b1, eHi = min(nFrame - 1, b0 + 64), min(nFrame, min(nFrame - 1, b0 + 64) + maxL)
        mBlk = sSel[b0 + 1 : eHi, b0:b1, :] - (cumN[b0 + 1 : eHi, None, :] - cumN[None, b0:b1, :])
        span = torch.arange(b0 + 1, eHi, device=sSel.device).unsqueeze(1) - torch.arange(b0, b1, device=sSel.device).unsqueeze(0)
        valid = ((span >= 1) & (span <= maxL)).unsqueeze(-1) & torch.isfinite(mBlk)
        best[b0:b1, :] = torch.where(valid, mBlk, negFloor).max(dim=0).values

    out[keySlots, :] = best.clamp(-30.0, 30.0).transpose(0, 1).detach().cpu().numpy().astype(np.float16)
    return out


def _mergeSegmentFrameS0(fullS0: np.ndarray, segS0: np.ndarray | None, beginTimeSec: float, hopSec: float) -> None:
    if segS0 is None or hopSec <= 0.0:
        return
    g0 = int(round(beginTimeSec / hopSec))
    srcLo, dstLo = max(0, -g0), max(0, g0)
    span = min(int(segS0.shape[1]) - srcLo, fullS0.shape[1] - dstLo)
    if span > 0:
        fullS0[:, dstLo : dstLo + span] = np.maximum(fullS0[:, dstLo : dstLo + span], segS0[:, srcLo : srcLo + span])


def extractSegmentWithPreUpCache(
    model: Any, framesBatch: torch.Tensor, forcedStartPos: list[int] | None = None,
    lastFrameIdx: int | None = None, computeMarginals: bool = True,
    deltaScore: torch.Tensor | None = None, velocityCriterion: str = "hamming",
) -> SegmentDecodeBundle:
    """Execute 1x Transkun forward pass capturing `hPreUp` (fp32) via `try...finally` hook and scoring on `scoreEff`."""
    nFrame = int(framesBatch.shape[-2])
    effLastFrame = (nFrame - 1) if lastFrameIdx is None else min(nFrame - 1, int(lastFrameIdx))
    captured: list[torch.Tensor] = []

    def _preUpHook(_mod: Any, inputs: tuple[Any, ...]) -> None:
        if inputs and isinstance(inputs[0], torch.Tensor):
            captured.append(inputs[0].detach().to(dtype=torch.float32).cpu())

    hook = _resolveUpSkipModule(model).register_forward_pre_hook(_preUpHook)
    try:
        with torch.no_grad():
            crfBatch, ctxBatch = model.processFramesBatch(framesBatch)
    finally:
        hook.remove()
    if not captured:
        raise RuntimeError("Transkun upsample skip forward_pre_hook failed to capture hTarget_pre_up")

    rawPre = captured[0]
    nSym = len(model.targetMIDIPitch)
    hPreUp = rawPre.view(1, nSym, int(rawPre.shape[1]), int(rawPre.shape[2])).numpy().astype(np.float32, copy=False)
    scoreEff = _applyBoundedDeltaScore(crfBatch.score, deltaScore)
    noiseScore = crfBatch.noiseScore
    with torch.no_grad():
        frameS0 = _extractSegmentFrameMarginS0(model, scoreEff, noiseScore)
        path = NeuralSemiCRFInterval(scoreEff, noiseScore).decode(forcedStartPos=forcedStartPos, forward=False)
        posteriors = computeCalibratedIntervalPosteriors(scoreEff, noiseScore, path, forcedStartPos) if computeMarginals else {}
        notes, lastP, postById = _decodeAttributesAndBuildNotes(
            model, ctxBatch, path, effLastFrame, posteriors, velocityCriterion
        )
    return SegmentDecodeBundle(notes=notes, lastPos=lastP, hPreUp=hPreUp, nFrames=nFrame, posteriorsByNoteId=postById, frameS0=frameS0)


def _mergePedalSegmentEvent(track: list[Note], ev: Note) -> None:
    """Coalesce continuous CC64/CC67 pedal spans across 8s seams without stub force-close."""
    if track:
        lastEv = track[-1]
        if not ev.hasOnset:
            if ev.start <= lastEv.end + 0.08:
                lastEv.hasOffset, lastEv.end = ev.hasOffset, max(lastEv.end, ev.end)
            return
        if ev.start <= lastEv.end + 0.08:
            if ev.end >= lastEv.end:
                lastEv.end, lastEv.hasOffset = ev.end, ev.hasOffset
            else:
                lastEv.hasOffset = bool(lastEv.hasOffset or ev.hasOffset)
            return
    if ev.hasOnset:
        track.append(ev)


def _insertNoteChronological(track: list[Note], ev: Note) -> None:
    """Insert an out-of-order earlier note while keeping `track` strictly chronological and non-overlapping."""
    insIdx = len(track)
    while insIdx > 0 and track[insIdx - 1].start > ev.start:
        insIdx -= 1
    for nbIdx in (insIdx - 1, insIdx):
        if 0 <= nbIdx < len(track) and abs(ev.start - track[nbIdx].start) <= 0.045:
            nb = track[nbIdx]
            ev.end = max(ev.end, nb.end)
            ev.hasOffset = bool(ev.hasOffset or nb.hasOffset)
            if nbIdx + 1 < len(track):
                ev.end = min(ev.end, track[nbIdx + 1].start)
            track[nbIdx] = ev
            return
    if insIdx < len(track):
        ev.end = min(ev.end, track[insIdx].start)
    if ev.end <= ev.start:
        return
    if insIdx > 0 and track[insIdx - 1].end > ev.start:
        track[insIdx - 1].end = min(track[insIdx - 1].end, ev.start)
        track[insIdx - 1].hasOffset = True
    track.insert(insIdx, ev)


def _mergeContinuationAttrs(dstEv: Note, srcEv: Note) -> None:
    if not hasattr(srcEv, "pActive"):
        return
    srcPa = float(getattr(srcEv, "pActive"))
    if not hasattr(dstEv, "pActive"):
        setattr(dstEv, "pActive", srcPa)
        return
    wDst, wSrc = max(1e-3, float(dstEv.end) - float(dstEv.start)), max(1e-3, float(srcEv.end) - float(srcEv.start))
    setattr(dstEv, "pActive", (wDst * float(getattr(dstEv, "pActive")) + wSrc * srcPa) / (wDst + wSrc))


def _mergePitchedSegmentEvent(track: list[Note], ev: Note) -> None:
    if not track:
        if ev.hasOnset:
            track.append(ev)
        return
    lastEv = track[-1]
    if not ev.hasOnset:
        if ev.start <= lastEv.end + 0.050:
            _mergeContinuationAttrs(lastEv, ev)
            lastEv.hasOffset, lastEv.end = ev.hasOffset, max(ev.end, lastEv.end)
        elif not lastEv.hasOffset:
            lastEv.hasOffset = True
        return
    if abs(ev.start - lastEv.start) <= 0.045:
        ev.end = max(ev.end, lastEv.end)
        ev.hasOffset = bool(ev.hasOffset or lastEv.hasOffset)
        track[-1] = ev
        return
    if ev.start < lastEv.start - 0.045:
        _insertNoteChronological(track, ev)
        return
    if ev.start < lastEv.end:
        lastEv.end = max(lastEv.start + 0.015, ev.start)
        lastEv.hasOffset = True
    elif not lastEv.hasOffset:
        lastEv.hasOffset = True
    track.append(ev)


def _mergeSegmentNotes(eventsByType: dict[int, list[Note]], segNotes: list[Note], beginTime: float) -> None:
    """Shift segment notes by `beginTime` and stitch 8s boundaries preserving chronology and sustained spans."""
    for ev in segNotes:
        ev.start = max(ev.start + beginTime, 0.0)
        ev.end = max(ev.end + beginTime, ev.start)
        if ev.pitch < 0:
            _mergePedalSegmentEvent(eventsByType[ev.pitch], ev)
        else:
            _mergePitchedSegmentEvent(eventsByType[ev.pitch], ev)


def _resolveOverlappingPreservingPosteriors(rawEvents: list[Note]) -> list[Note]:
    """Run `resolveOverlapping` while guaranteeing dynamic posterior attributes survive note cloning."""
    attrById: dict[int, dict[str, float]] = {}
    attrByKey: dict[tuple[int, float], dict[str, float]] = {}
    for ev in rawEvents:
        snap = {a: float(getattr(ev, a)) for a in _POSTERIOR_ATTRS if hasattr(ev, a)}
        if snap:
            attrById[id(ev)] = snap
            attrByKey[(int(ev.pitch), round(float(ev.start), 4))] = snap
    resolved = resolveOverlapping(rawEvents)
    for ev in resolved:
        snap = attrById.get(id(ev)) or attrByKey.get((int(ev.pitch), round(float(ev.start), 4)))
        if snap:
            for attr, val in snap.items():
                if not hasattr(ev, attr):
                    setattr(ev, attr, val)
    return resolved


def _eventsToPosteriorRecords(eventsAll: list[Note]) -> list[NotePosteriorRecord]:
    records: list[NotePosteriorRecord] = []
    for ev in eventsAll:
        if not (21 <= int(ev.pitch) <= 108):
            continue
        s, e = float(ev.start), float(ev.end)
        if not (math.isfinite(s) and math.isfinite(e)) or e <= s:
            continue
        records.append(NotePosteriorRecord(
            midiPitch=int(ev.pitch), onsetSec=s, offsetSec=e, acousticOffsetSec=e, notatedOffsetSec=e,
            pOnset=float(getattr(ev, "pOnset", 0.5)), pActive=float(getattr(ev, "pActive", 0.5)),
            hBound=float(getattr(ev, "hBound", 1.0)), s0Nat=float(getattr(ev, "s0Nat", 0.0)),
            velocityMean=float(getattr(ev, "velocityMean", float(ev.velocity))),
            velocityEntropy=float(getattr(ev, "velocityEntropy", 0.0)),
        ))
    return records


def _closeAndClampTrackEvents(eventsByType: dict[int, list[Note]], audioDurationSec: float) -> list[Note]:
    rawClosed: list[Note] = []
    for evList in eventsByType.values():
        if evList:
            evList[-1].hasOffset = True
        for n in evList:
            if n.hasOffset and n.start < audioDurationSec:
                n.end = min(n.end, audioDurationSec)
                if n.end > n.start:
                    rawClosed.append(n)
    return rawClosed


def _recordSegmentState(
    stateTensor: StateTensor | None, fullFrameS0: np.ndarray | None, segIdx: int, bundle: SegmentDecodeBundle, beginTime: float, startPos: list[int], hopSec: float,
) -> None:
    if stateTensor is None:
        return
    stateTensor.storeTranskunPreUp(segIdx=segIdx, hPreUp=bundle.hPreUp, nFrames=bundle.nFrames, beginTimeSec=beginTime, forcedStartPos=startPos)
    if fullFrameS0 is not None:
        _mergeSegmentFrameS0(fullFrameS0, bundle.frameS0, beginTime, hopSec)


def transcribeWithCacheAndPosteriors(
    model: Any, x: torch.Tensor, stateTensor: StateTensor | None = None,
    computeMarginals: bool = True, deltaScoreBySeg: dict[int, torch.Tensor] | None = None,
    velocityCriterion: str = "hamming", timeScale: float = 1.0,
) -> tuple[list[Note], list[NotePosteriorRecord]]:
    """First-End-Read Transkun V2 transcription with `< 1e-5` parity, `hPreUp` caching, and calibrated posteriors."""
    if x.ndim != 2 or int(x.shape[1]) < 1 or not bool(torch.all(torch.isfinite(x))):
        raise ValueError(f"Expected finite 2D audio tensor [nSamples, nChannels], got shape={tuple(x.shape)}")
    nRawSamples = int(x.shape[0])
    if nRawSamples == 0:
        return [], []

    stepInSecond, segmentSizeInSecond = float(model.segmentHopSizeInSecond), float(model.segmentSizeInSecond)
    audioDurationSec = float(nRawSamples) / float(model.fs)
    padTimeBegin = segmentSizeInSecond - stepInSecond
    padSamples = math.ceil(padTimeBegin * model.fs)
    effPadSec = float(padSamples) / float(model.fs)
    xPad = F.pad(x.transpose(-1, -2), (padSamples, padSamples))
    nSample = int(xPad.shape[-1])

    eventsByType: dict[int, list[Note]] = defaultdict(list)
    startPos = [math.floor(padTimeBegin * model.fs / model.hopSize)] * len(model.targetMIDIPitch)
    stepSize = math.ceil(stepInSecond * model.fs / model.hopSize) * model.hopSize
    segmentSize = math.ceil(segmentSizeInSecond * model.fs)
    hopSec = float(model.hopSize) / float(model.fs)
    totalFramesTk = max(1, int(math.ceil(float(nRawSamples) / float(model.hopSize))) + 2)
    fullFrameS0 = np.full((88, totalFramesTk), -30.0, dtype=np.float16) if stateTensor is not None else None

    for segIdx, i in enumerate(range(0, padSamples + nRawSamples, stepSize)):
        beginTime = float(i) / float(model.fs) - effPadSec
        curSlice = xPad[:, i : min(i + segmentSize, nSample)]
        if curSlice.shape[-1] < segmentSize:
            curSlice = F.pad(curSlice, (0, segmentSize - curSlice.shape[-1]))
        curFrames = makeFrame(curSlice, model.hopSize, model.windowSize)
        deltaSeg = deltaScoreBySeg.get(segIdx) if deltaScoreBySeg is not None else None
        bundle = extractSegmentWithPreUpCache(
            model, curFrames.unsqueeze(0), startPos, min(int(curFrames.shape[-2]) - 1, round(segmentSize / model.hopSize)),
            computeMarginals, deltaSeg, velocityCriterion,
        )
        _recordSegmentState(stateTensor, fullFrameS0, segIdx, bundle, beginTime, startPos, hopSec)
        startPos = [max(k - int(stepSize / model.hopSize), 0) for k in bundle.lastPos]
        _mergeSegmentNotes(eventsByType, bundle.notes, beginTime)

    eventsAll = _resolveOverlappingPreservingPosteriors(_closeAndClampTrackEvents(eventsByType, audioDurationSec))
    records = _eventsToPosteriorRecords(eventsAll)
    if stateTensor is not None:
        stateTensor.posteriors, stateTensor.transkunFrameS0, stateTensor.transkunHopSec = records, fullFrameS0, hopSec
        stateTensor.transkunTimeScale, stateTensor.s0Temperature, stateTensor.s0Bias = float(timeScale), float(getattr(model, "s0Temperature", 1.0)), float(getattr(model, "s0Bias", 0.0))
    return eventsAll, records
