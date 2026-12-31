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
    notes: list[Note]
    lastPos: list[int]
    frameS0: np.ndarray | None = None


def _zeroUpperTriangle(score: torch.Tensor) -> torch.Tensor:
    tLen = score.shape[0]
    trilMask = torch.tril(torch.ones((tLen, tLen), dtype=torch.bool, device=score.device))
    return torch.where(trilMask.unsqueeze(-1), score, torch.zeros_like(score))


def _intervalBoundaryEntropy(gradTrack: torch.Tensor, bLoc: int, eLoc: int, relStart: int, tEff: int) -> float:
    bLo = max(relStart, bLoc - 1)
    bHi = min(tEff - 1, bLoc + 1)
    eLo = max(relStart, eLoc - 1)
    eHi = min(tEff - 1, eLoc + 1)
    sub = gradTrack[eLo : eHi + 1, bLo : bHi + 1]
    eGrid = torch.arange(eLo, eHi + 1, device=sub.device).unsqueeze(1)
    bGrid = torch.arange(bLo, bHi + 1, device=sub.device).unsqueeze(0)
    validVals = sub[eGrid >= bGrid]
    if validVals.numel() == 0:
        return 1.0
    if not bool(torch.all(torch.isfinite(validVals))):
        raise ValueError("Non-finite marginal gradient values in _intervalBoundaryEntropy")
    block = validVals.clamp(min=0.0)
    bSum = float(block.sum().item())
    if not math.isfinite(bSum):
        raise ValueError(f"Non-finite marginal sum in _intervalBoundaryEntropy: {bSum}")
    if bSum <= 1e-9:
        return 1.0
    q = block / bSum
    hBound = float((-(q * torch.log(q.clamp(min=1e-12))).sum()).clamp(min=0.0).item())
    if not math.isfinite(hBound):
        raise ValueError(f"Non-finite boundary entropy: {hBound}")
    return hBound


def computeCalibratedIntervalPosteriors(
    score: torch.Tensor, noiseScore: torch.Tensor,
    intervalsByTrack: list[list[tuple[int, int]]], forcedStartPos: list[int] | None = None,
) -> dict[tuple[int, int, int], tuple[float, float, float, float]]:
    if score.ndim != 3 or score.shape[0] != score.shape[1]:
        raise ValueError(f"Expected score shape [T, T, nSym], got {tuple(score.shape)}")
    if not bool(torch.all(torch.isfinite(score))) or not bool(torch.all(torch.isfinite(noiseScore))):
        raise ValueError("Non-finite score or noiseScore passed to computeCalibratedIntervalPosteriors")
    tLen, _, nSym = score.shape
    starts = list(forcedStartPos) if forcedStartPos is not None else [0] * nSym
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
        idxTensor = torch.tensor(activeSyms, dtype=torch.long, device=scoreClean.device)
        sBatch = scoreClean[fMin:, fMin:, :].index_select(dim=2, index=idxTensor).clone()
        nBatch = noiseScore[fMin:, :].index_select(dim=1, index=idxTensor).clone()
        for locIdx, f0 in enumerate(clampedStarts):
            relStart = f0 - fMin
            if relStart > 0:
                nBatch[:relStart, locIdx] = 0.0
                sBatch[:, :relStart, locIdx] = _MASK_NEG_SCORE
        _, grad, gradNoise = forward_backwardOld(sBatch, nBatch)
        for locIdx, (symK, f0) in enumerate(zip(activeSyms, clampedStarts)):
            relStart = f0 - fMin
            gTrack = grad[:, :, locIdx]
            gnTrack = gradNoise[:, locIdx]
            for b, e in intervalsByTrack[symK]:
                s0Nat = float(scoreClean[e, b, symK].item())
                bLoc = max(relStart, min(tEff - 1, b - fMin))
                eLoc = max(relStart, min(tEff - 1, e - fMin))
                bLo = max(relStart, bLoc - 1)
                bHi = min(tEff - 1, bLoc + 1)
                pOnset = float(gTrack[relStart:, bLo : bHi + 1].sum().clamp(0.0, 1.0).item())
                if not (math.isfinite(s0Nat) and math.isfinite(pOnset)):
                    raise ValueError(f"Non-finite interval posterior for track {symK} ({b}, {e})")
                pActive = float(max(0.0, min(1.0, 1.0 - float(gnTrack[bLoc:eLoc].mean().clamp(0.0, 1.0).item())))) if eLoc > bLoc else pOnset
                out[(symK, b, e)] = (pOnset, pActive, _intervalBoundaryEntropy(gTrack, bLoc, eLoc, relStart, tEff), s0Nat)
    return out


def _decodeAttributesAndBuildNotes(
    model: Any, ctxBatch: torch.Tensor, path: list[list[tuple[int, int]]], lastFrameIdx: int,
    posteriors: dict[tuple[int, int, int], tuple[float, float, float, float]], velocityCriterion: str = "hamming",
) -> tuple[list[Note], list[int]]:
    if sum(len(p) for p in path) == 0:
        return [], [0] * len(path)
    ctxA, ctxB, _, _ = model.fetchIntervalFeaturesBatch(ctxBatch, [path])
    attrIn = torch.cat([ctxA, ctxB, ctxA * ctxB], dim=-1)
    logitsVel = model.velocityPredictor(attrIn)
    if logitsVel.ndim < 2 or int(logitsVel.shape[-1]) != _VEL_NUM_BINS or not bool(torch.all(torch.isfinite(logitsVel))):
        raise ValueError(f"Invalid velocity logits: shape={tuple(logitsVel.shape)}, finite={bool(torch.all(torch.isfinite(logitsVel)))}")
    pVel = F.softmax(logitsVel, dim=-1)
    velMeanT = (pVel * torch.arange(_VEL_NUM_BINS, device=attrIn.device, dtype=pVel.dtype)).sum(-1)
    velEntT = (-(pVel * torch.log(pVel.clamp(min=1e-12))).sum(-1) / math.log(float(_VEL_NUM_BINS))).clamp(0.0, 1.0)
    velList = (velMeanT if velocityCriterion == "mse" else torch.argmax(pVel, dim=-1)).detach().cpu().tolist()
    velMeanList = velMeanT.detach().cpu().tolist()
    velEntList = velEntT.detach().cpu().tolist()
    ofRaw, ofPresRaw = model.refinedOFPredictor(attrIn).chunk(2, dim=-1)
    if not bool(torch.all(torch.isfinite(ofRaw))):
        raise ValueError("refinedOFPredictor produced non-finite onset/offset refinement logits")
    ofList = torch.clamp((torch.distributions.ContinuousBernoulli(logits=ofRaw).mean - 0.5) / 0.99, -0.5, 0.5).detach().cpu().tolist()
    presList = (ofPresRaw > 0).detach().cpu().tolist()

    frameDur = float(model.hopSize) / float(model.fs)
    notes: list[Note] = []
    lastP: list[int] = []
    nCount = 0
    for j, eventType in enumerate(model.targetMIDIPitch):
        isPedal = int(eventType) < 0
        lastEnd = 0.0
        curLastP = 0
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
            curNote.pOnset = pOn
            curNote.pActive = pAct
            curNote.hBound = hBnd
            curNote.s0Nat = s0
            curNote.velocityMean = vMean
            curNote.velocityEntropy = vEnt
            notes.append(curNote)
            if hasOff:
                curLastP = e
            nCount += 1
        lastP.append(curLastP)
    notes.sort(key=lambda n: (n.start, n.end, n.pitch))
    return notes, lastP


def _extractSegmentFrameMarginS0(
    model: Any, scoreEff: torch.Tensor, noiseScore: torch.Tensor,
) -> np.ndarray:
    """Compute `[88, T]` Semi-CRF onset margin `max_L (S[b+L, b] - sum noise)`."""
    nFrame = int(scoreEff.shape[0])
    out = np.full((88, nFrame), -30.0, dtype=np.float16)
    if nFrame < 2:
        return out
    p2sym = {int(mp): idx for idx, mp in enumerate(model.targetMIDIPitch)}
    presentPairs = [(p - 21, p2sym[p]) for p in range(21, 109) if p in p2sym]
    maxL = nFrame - 1
    if not presentPairs or maxL < 1:
        return out
    keySlots = [pair[0] for pair in presentPairs]
    idxT = torch.tensor([pair[1] for pair in presentPairs], dtype=torch.long, device=scoreEff.device)
    sSel = scoreEff.index_select(dim=2, index=idxT)
    nSel = noiseScore.index_select(dim=1, index=idxT)
    cumN = torch.cat([nSel.new_zeros((1, len(presentPairs))), torch.cumsum(nSel, dim=0)], dim=0)
    best = torch.full((nFrame, len(presentPairs)), -30.0, dtype=sSel.dtype, device=sSel.device)
    negFloor = torch.tensor(-30.0, dtype=sSel.dtype, device=sSel.device)
    for b0 in range(0, nFrame - 1, 64):
        b1 = min(nFrame - 1, b0 + 64)
        eHi = min(nFrame, b1 + maxL)
        mBlk = sSel[b0 + 1 : eHi, b0:b1, :] - (cumN[b0 + 1 : eHi, None, :] - cumN[None, b0:b1, :])
        span = torch.arange(b0 + 1, eHi, device=sSel.device).unsqueeze(1) - torch.arange(b0, b1, device=sSel.device).unsqueeze(0)
        valid = ((span >= 1) & (span <= maxL)).unsqueeze(-1) & torch.isfinite(mBlk)
        best[b0:b1, :] = torch.where(valid, mBlk, negFloor).max(dim=0).values
    out[keySlots, :] = best.clamp(-30.0, 30.0).transpose(0, 1).detach().cpu().numpy().astype(np.float16)
    return out


def extractSegmentWithPreUpCache(
    model: Any, framesBatch: torch.Tensor, forcedStartPos: list[int] | None = None,
    lastFrameIdx: int | None = None, computeMarginals: bool = True, velocityCriterion: str = "hamming",
) -> SegmentDecodeBundle:
    """Execute 1x Transkun forward pass without allocating dead 195MB hPreUp copies."""
    nFrame = int(framesBatch.shape[-2])
    effLastFrame = (nFrame - 1) if lastFrameIdx is None else min(nFrame - 1, int(lastFrameIdx))
    with torch.no_grad():
        crfBatch, ctxBatch = model.processFramesBatch(framesBatch)
        scoreEff = _zeroUpperTriangle(crfBatch.score)
        noiseScore = crfBatch.noiseScore
        frameS0 = _extractSegmentFrameMarginS0(model, scoreEff, noiseScore)
        path = NeuralSemiCRFInterval(scoreEff, noiseScore).decode(forcedStartPos=forcedStartPos, forward=False)
        posteriors = computeCalibratedIntervalPosteriors(scoreEff, noiseScore, path, forcedStartPos) if computeMarginals else {}
        notes, lastP = _decodeAttributesAndBuildNotes(model, ctxBatch, path, effLastFrame, posteriors, velocityCriterion)
    return SegmentDecodeBundle(notes=notes, lastPos=lastP, frameS0=frameS0)


def _mergeSegmentNotes(eventsByType: dict[int, list[Note]], segNotes: list[Note], beginTime: float) -> None:
    for ev in segNotes:
        ev.start = max(ev.start + beginTime, 0.0)
        ev.end = max(ev.end + beginTime, ev.start)
        track = eventsByType[ev.pitch]
        if ev.pitch < 0:
            if track and ev.start <= track[-1].end + 0.08:
                track[-1].end = max(track[-1].end, ev.end)
                track[-1].hasOffset = bool(ev.hasOffset if (not ev.hasOnset or ev.end >= track[-1].end) else (track[-1].hasOffset or ev.hasOffset))
            elif ev.hasOnset:
                track.append(ev)
            continue
        if not track:
            if ev.hasOnset:
                track.append(ev)
            continue
        lastEv = track[-1]
        if not ev.hasOnset:
            if ev.start <= lastEv.end + 0.050:
                oldDur = max(1e-4, float(lastEv.end) - float(lastEv.start))
                newEnd = max(lastEv.end, ev.end)
                extDur = max(0.0, float(newEnd) - float(lastEv.end))
                if hasattr(lastEv, "pActive") and hasattr(ev, "pActive") and extDur > 0.0:
                    lastEv.pActive = (oldDur * float(lastEv.pActive) + extDur * float(ev.pActive)) / (oldDur + extDur)
                lastEv.hasOffset = ev.hasOffset
                lastEv.end = newEnd
            else:
                lastEv.hasOffset = True
            continue
        if abs(ev.start - lastEv.start) <= 0.045:
            if not ev.hasOffset or lastEv.hasOffset:
                ev.end = max(ev.end, lastEv.end)
            ev.hasOffset = bool(ev.hasOffset or lastEv.hasOffset)
            track[-1] = ev
        elif ev.start < lastEv.start - 0.045:
            insIdx = len(track)
            while insIdx > 0 and track[insIdx - 1].start > ev.start:
                insIdx -= 1
            dupIdx = next((k for k in (insIdx - 1, insIdx) if 0 <= k < len(track) and abs(ev.start - track[k].start) <= 0.045), -1)
            if dupIdx >= 0:
                nbr = track[dupIdx]
                if not ev.hasOffset or nbr.hasOffset:
                    ev.end = max(ev.end, nbr.end)
                ev.hasOffset = bool(ev.hasOffset or nbr.hasOffset)
                track[dupIdx] = ev
                continue
            if insIdx < len(track):
                ev.end = min(ev.end, track[insIdx].start)
            if ev.end > ev.start:
                if insIdx > 0 and track[insIdx - 1].end > ev.start:
                    track[insIdx - 1].end = min(track[insIdx - 1].end, ev.start)
                    track[insIdx - 1].hasOffset = True
                track.insert(insIdx, ev)
        else:
            if ev.start < lastEv.end:
                lastEv.end = max(lastEv.start + 0.015, ev.start)
            lastEv.hasOffset = True
            track.append(ev)


def _resolveOverlappingPreservingPosteriors(rawEvents: list[Note]) -> list[Note]:
    attrById = {id(ev): {a: float(getattr(ev, a)) for a in _POSTERIOR_ATTRS if hasattr(ev, a)} for ev in rawEvents}
    attrByKey = {(int(ev.pitch), round(float(ev.start), 4)): attrById[id(ev)] for ev in rawEvents if attrById[id(ev)]}
    resolved = resolveOverlapping(rawEvents)
    for ev in resolved:
        snap = attrById.get(id(ev)) or attrByKey.get((int(ev.pitch), round(float(ev.start), 4)))
        if snap:
            for attr, val in snap.items():
                if not hasattr(ev, attr):
                    setattr(ev, attr, val)
    return resolved


def transcribeWithCacheAndPosteriors(
    model: Any, x: torch.Tensor, stateTensor: StateTensor | None = None,
    computeMarginals: bool = True, velocityCriterion: str = "hamming", timeScale: float = 1.0,
) -> tuple[list[Note], list[NotePosteriorRecord]]:
    if x.ndim != 2 or int(x.shape[1]) < 1 or not bool(torch.all(torch.isfinite(x))):
        raise ValueError(f"Expected finite 2D audio tensor [nSamples, nChannels], got shape={tuple(x.shape)}")
    nRawSamples = int(x.shape[0])
    if nRawSamples == 0:
        return [], []
    stepInSecond = float(model.segmentHopSizeInSecond)
    segmentSizeInSecond = float(model.segmentSizeInSecond)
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

    for i in range(0, padSamples + nRawSamples, stepSize):
        beginTime = float(i) / float(model.fs) - effPadSec
        curSlice = xPad[:, i : min(i + segmentSize, nSample)]
        if curSlice.shape[-1] < segmentSize:
            curSlice = F.pad(curSlice, (0, segmentSize - curSlice.shape[-1]))
        curFrames = makeFrame(curSlice, model.hopSize, model.windowSize)
        bundle = extractSegmentWithPreUpCache(
            model, curFrames.unsqueeze(0), startPos, min(int(curFrames.shape[-2]) - 1, round(segmentSize / model.hopSize)),
            computeMarginals, velocityCriterion,
        )
        if fullFrameS0 is not None and bundle.frameS0 is not None and hopSec > 0.0:
            g0 = int(round(beginTime / hopSec))
            srcLo = max(0, -g0)
            dstLo = max(0, g0)
            span = min(int(bundle.frameS0.shape[1]) - srcLo, fullFrameS0.shape[1] - dstLo)
            if span > 0:
                fullFrameS0[:, dstLo : dstLo + span] = np.maximum(fullFrameS0[:, dstLo : dstLo + span], bundle.frameS0[:, srcLo : srcLo + span])
        startPos = [max(k - int(stepSize / model.hopSize), 0) for k in bundle.lastPos]
        _mergeSegmentNotes(eventsByType, bundle.notes, beginTime)

    rawClosed: list[Note] = []
    for evList in eventsByType.values():
        if evList:
            evList[-1].hasOffset = True
        for n in evList:
            if n.hasOffset and n.start < audioDurationSec:
                n.end = min(n.end, audioDurationSec)
                if n.end > n.start:
                    rawClosed.append(n)
    eventsAll = _resolveOverlappingPreservingPosteriors(rawClosed)
    records = [
        NotePosteriorRecord(
            midiPitch=int(ev.pitch), onsetSec=float(ev.start), offsetSec=float(ev.end),
            acousticOffsetSec=float(ev.end), notatedOffsetSec=float(ev.end),
            pOnset=float(getattr(ev, "pOnset", 0.5)), pActive=float(getattr(ev, "pActive", 0.5)),
            hBound=float(getattr(ev, "hBound", 1.0)), s0Nat=float(getattr(ev, "s0Nat", 0.0)),
            velocityMean=float(getattr(ev, "velocityMean", float(ev.velocity))),
            velocityEntropy=float(getattr(ev, "velocityEntropy", 0.0)),
        )
        for ev in eventsAll
        if 21 <= int(ev.pitch) <= 108 and math.isfinite(float(ev.start)) and math.isfinite(float(ev.end)) and float(ev.end) > float(ev.start)
    ]
    if stateTensor is not None:
        stateTensor.posteriors = records
        stateTensor.transkunFrameS0 = fullFrameS0
        stateTensor.transkunHopSec = hopSec
        stateTensor.transkunTimeScale = float(timeScale)
        stateTensor.s0Temperature = float(getattr(model, "s0Temperature", 1.0))
        stateTensor.s0Bias = float(getattr(model, "s0Bias", 0.0))
    return eventsAll, records
