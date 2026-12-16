from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from engine.coupled.StateTensor import NotePosteriorRecord, StateTensor
from engine.neural.transkun.CRF.NeuralSemiCRFInterval import (
    NeuralSemiCRFInterval,
    forward_backwardOld,
)
from engine.neural.transkun.Data import Note, resolveOverlapping
from engine.neural.transkun.Util import makeFrame


@dataclass
class SegmentDecodeBundle:
    """Single-segment First-End-Read output: decoded notes, `hTarget_pre_up` (fp32), posteriors, and `frameS0`."""

    notes: list[Note]
    lastPos: list[int]
    hPreUp: np.ndarray  # [1, nSym=90, D=256, T_down] float32
    nFrames: int
    posteriorsByNoteId: dict[int, tuple[float, float, float, float, float]]
    frameS0: np.ndarray | None = None  # [88, nFrames] float16 onset margin S0 - sum(noise)


def _zeroUpperTriangle(score: torch.Tensor) -> torch.Tensor:
    """Ensure upper triangle `e < b` is strictly `0.0` (never `-inf`, avoiding `(-inf)*0 = NaN`)."""
    tLen = score.shape[0]
    trilMask = torch.tril(torch.ones((tLen, tLen), dtype=torch.bool, device=score.device))
    return torch.where(trilMask.unsqueeze(-1), score, torch.zeros_like(score))


def _applyBoundedDeltaScore(score: torch.Tensor, deltaScore: torch.Tensor | None) -> torch.Tensor:
    """Apply optional `Delta S` strictly on `e >= b + 1` (never diagonal `(j, j)` or upper triangle)."""
    base = _zeroUpperTriangle(score)
    if deltaScore is None:
        return base
    tLen = base.shape[0]
    strictLower = torch.tril(torch.ones((tLen, tLen), dtype=torch.bool, device=base.device), diagonal=-1)
    deltaMasked = torch.where(
        strictLower.unsqueeze(-1),
        deltaScore.to(device=base.device, dtype=base.dtype),
        torch.zeros_like(base),
    )
    return base + deltaMasked


def reconstructScoresFromPreUp(
    model: Any,
    hPreUp: np.ndarray | torch.Tensor,
    nFrames: int,
    dirtySyms: list[int] | None = None,
    deltaScore: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Reconstruct `(S_sub, S_skip_sub, ctx_sub)` directly from cached `float32` `hTarget_pre_up`
    `[1, nSym, D, T_down]` using `backbone.upConv1dSkip` + `scorer` (`< 1e-5` parity when `deltaScore=0`).
    """
    device = next(model.parameters()).device
    hTensor = (
        hPreUp.to(device=device, dtype=torch.float32)
        if isinstance(hPreUp, torch.Tensor)
        else torch.from_numpy(np.asarray(hPreUp, dtype=np.float32)).to(device=device)
    )
    if hTensor.ndim == 3:
        hTensor = hTensor.unsqueeze(0)
    if hTensor.ndim != 4 or hTensor.shape[0] != 1:
        raise ValueError(f"Expected hPreUp shape [1, nSym, D, T_down], got {tuple(hTensor.shape)}")

    if dirtySyms is not None:
        symIdx = torch.tensor(dirtySyms, dtype=torch.long, device=device)
        hTensor = hTensor.index_select(dim=1, index=symIdx)

    nBatch, nSel = int(hTensor.shape[0]), int(hTensor.shape[1])
    hFlat = hTensor.flatten(0, 1)  # [nBatch * nSel, D, T_down]

    with torch.no_grad():
        if not model.backbone.upsampleProjOnly:
            up = model.backbone.upConv1d(hFlat) + model.backbone.upConv1dSkip(hFlat)
        else:
            up = model.backbone.upConv1dSkip(hFlat)
        # Preserve exact `Backbone.forward` non-contiguous permute layout for bit-exact `0.0` GEMM parity.
        ctxSub = up.unflatten(0, (nBatch, nSel))[..., : int(nFrames)].permute(0, 1, 3, 2)
        if model.useInnerProductScorer:
            sSub, sSkipSub = model.scorer(ctxSub)
        else:
            ctxScore = ctxSub.permute(2, 0, 1, 3).flatten(-2, -1)
            sSub, sSkipSub = model.scorer(model.scorerProj(ctxScore), 10240)
        sSub = _applyBoundedDeltaScore(sSub.flatten(-2, -1), deltaScore)
        sSkipSub = sSkipSub.flatten(-2, -1)
    return sSub, sSkipSub, ctxSub


def computeCalibratedIntervalPosteriors(
    score: torch.Tensor,
    noiseScore: torch.Tensor,
    intervalsByTrack: list[list[tuple[int, int]]],
    forcedStartPos: list[int] | None = None,
) -> dict[tuple[int, int, int], tuple[float, float, float, float]]:
    """
    Compute exact calibrated `(P_onset(+-1), P_active, H_bound, s0_nat)` for decoded intervals
    using `forward_backwardOld` strictly on active tracks grouped by `forcedStartPos[k]`.
    Upper triangle is kept at `0.0` (zero NaN) and `[T, T, M]` marginals are freed immediately.
    """
    tLen, _, nSym = score.shape
    starts = list(forcedStartPos) if forcedStartPos is not None else [0] * nSym
    groupsByStart: dict[int, list[int]] = defaultdict(list)
    for k, ivs in enumerate(intervalsByTrack):
        if ivs:
            f0 = max(0, min(tLen - 2, int(starts[k])))
            groupsByStart[f0].append(k)

    out: dict[tuple[int, int, int], tuple[float, float, float, float]] = {}
    if not groupsByStart:
        return out

    scoreClean = _zeroUpperTriangle(score)
    with torch.no_grad():
        for f0, symList in groupsByStart.items():
            idxTensor = torch.tensor(symList, dtype=torch.long, device=scoreClean.device)
            sSlice = scoreClean[f0:, f0:, :].index_select(dim=2, index=idxTensor).contiguous()
            nSlice = noiseScore[f0:, :].index_select(dim=1, index=idxTensor).contiguous()
            tEff = int(sSlice.shape[0])
            if tEff < 2:
                continue
            _, grad, gradNoise = forward_backwardOld(sSlice, nSlice)
            for locIdx, symK in enumerate(symList):
                for b, e in intervalsByTrack[symK]:
                    s0Nat = float(scoreClean[e, b, symK].item())
                    bLoc = max(0, min(tEff - 1, b - f0))
                    eLoc = max(bLoc, min(tEff - 1, e - f0))
                    bLo = max(0, bLoc - 1)
                    bHi = min(tEff - 1, bLoc + 1)
                    pOnset = float(grad[:, bLo : bHi + 1, locIdx].sum().clamp(0.0, 1.0).item())
                    if eLoc > bLoc:
                        noiseMean = float(gradNoise[bLoc:eLoc, locIdx].mean().clamp(0.0, 1.0).item())
                        pActive = float(max(0.0, min(1.0, 1.0 - noiseMean)))
                    else:
                        pActive = pOnset
                    eLo = max(0, eLoc - 1)
                    eHi = min(tEff - 1, eLoc + 1)
                    block = grad[eLo : eHi + 1, bLo : bHi + 1, locIdx].reshape(-1).clamp(min=0.0)
                    bSum = float(block.sum().item())
                    if bSum > 1e-9:
                        q = block / bSum
                        hBound = float((-(q * torch.log(q.clamp(min=1e-12))).sum()).clamp(min=0.0).item())
                    else:
                        hBound = 0.0
                    out[(symK, b, e)] = (pOnset, pActive, hBound, s0Nat)
            del grad, gradNoise, sSlice, nSlice
    return out


def _decodeAttributesAndBuildNotes(
    model: Any,
    ctxBatch: torch.Tensor,
    path: list[list[tuple[int, int]]],
    lastFrameIdx: int,
    posteriors: dict[tuple[int, int, int], tuple[float, float, float, float]],
    velocityCriterion: str = "hamming",
) -> tuple[list[Note], list[int], dict[int, tuple[float, float, float, float, float]]]:
    """Decode Transkun velocity & continuous sub-frame offset attributes and attach calibrated posteriors."""
    nIntervalsAll = sum(len(p) for p in path)
    if nIntervalsAll == 0:
        return [], [0] * len(path), {}

    device = ctxBatch.device
    ctxA, ctxB, _, _ = model.fetchIntervalFeaturesBatch(ctxBatch, [path])
    attrIn = torch.cat([ctxA, ctxB, ctxA * ctxB], dim=-1)

    logitsVel = model.velocityPredictor(attrIn)
    pVel = F.softmax(logitsVel, dim=-1)
    wBins = torch.arange(128, device=device, dtype=pVel.dtype)
    velMeanTensor = (pVel * wBins).sum(-1)
    velEntTensor = (-(pVel * torch.log(pVel.clamp(min=1e-12))).sum(-1) / math.log(128.0)).clamp(0.0, 1.0)
    if velocityCriterion == "mse":
        velTensor = velMeanTensor
    else:
        velTensor = torch.argmax(pVel, dim=-1)

    ofRaw, ofPresRaw = model.refinedOFPredictor(attrIn).chunk(2, dim=-1)
    ofDist = torch.distributions.ContinuousBernoulli(logits=ofRaw)
    ofVal = torch.clamp((ofDist.mean - 0.5) / 0.99, -0.5, 0.5)
    ofPres = ofPresRaw > 0

    velList = velTensor.detach().cpu().tolist()
    velMeanList = velMeanTensor.detach().cpu().tolist()
    velEntList = velEntTensor.detach().cpu().tolist()
    ofList = ofVal.detach().cpu().tolist()
    presList = ofPres.detach().cpu().tolist()

    frameDur = float(model.hopSize) / float(model.fs)
    notes: list[Note] = []
    lastP: list[int] = []
    postById: dict[int, tuple[float, float, float, float, float]] = {}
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
            pOn, pAct, hBnd, s0 = posteriors.get((j, b, e), (0.5, 0.5, 0.0, 0.0))
            vMean = 0.0 if isPedal else float(velMeanList[nCount])
            vEnt = 0.0 if isPedal else float(velEntList[nCount])
            curNote = Note(
                start=start,
                end=end,
                pitch=eventType,
                velocity=velList[nCount],
                hasOnset=hasOn,
                hasOffset=hasOff,
            )
            curNote.pOnset = pOn
            curNote.pActive = pAct
            curNote.hBound = hBnd
            curNote.s0Nat = s0
            curNote.velocityMean = vMean
            curNote.velocityEntropy = vEnt
            notes.append(curNote)
            postById[id(curNote)] = (pOn, pAct, hBnd, s0, vMean)
            if hasOff:
                curLastP = e
            nCount += 1
        lastP.append(curLastP)

    notes.sort(key=lambda n: (n.start, n.end, n.pitch))
    return notes, lastP, postById


def _extractSegmentFrameMarginS0(
    model: Any,
    scoreRaw: torch.Tensor,
    noiseScore: torch.Tensor,
    maxDurFrames: int = 16,
) -> np.ndarray:
    """H-08: Compute exact `[88, T]` Semi-CRF onset margin `max_L (S_0[b+L, b] - sum noise)` using exact `p2sym`."""
    nFrame = int(scoreRaw.shape[0])
    p2sym = {int(mp): idx for idx, mp in enumerate(model.targetMIDIPitch)}
    symIdx88 = [p2sym[p] for p in range(21, 109)]
    idxT = torch.tensor(symIdx88, dtype=torch.long, device=scoreRaw.device)
    s88 = scoreRaw.index_select(dim=2, index=idxT)  # [T, T, 88]
    n88 = noiseScore.index_select(dim=1, index=idxT)  # [T-1, 88]
    cumN = torch.cat([n88.new_zeros((1, 88)), torch.cumsum(n88, dim=0)], dim=0)  # [T, 88]
    best = torch.full((nFrame, 88), -30.0, dtype=s88.dtype, device=s88.device)
    maxL = min(int(maxDurFrames), max(0, nFrame - 1))
    for durL in range(1, maxL + 1):
        bIdx = torch.arange(nFrame - durL, device=s88.device)
        mL = s88[bIdx + durL, bIdx, :] - (cumN[bIdx + durL, :] - cumN[bIdx, :])
        best[: nFrame - durL, :] = torch.maximum(best[: nFrame - durL, :], mL)
    return best.clamp(-30.0, 30.0).transpose(0, 1).detach().cpu().numpy().astype(np.float16)


def _mergeSegmentFrameS0(
    fullS0: np.ndarray,
    segS0: np.ndarray | None,
    beginTimeSec: float,
    hopSec: float,
) -> None:
    if segS0 is None or hopSec <= 0.0:
        return
    nF = int(segS0.shape[1])
    g0 = int(round(beginTimeSec / hopSec))
    srcLo = max(0, -g0)
    dstLo = max(0, g0)
    span = min(nF - srcLo, fullS0.shape[1] - dstLo)
    if span > 0:
        fullS0[:, dstLo : dstLo + span] = np.maximum(
            fullS0[:, dstLo : dstLo + span],
            segS0[:, srcLo : srcLo + span],
        )


def extractSegmentWithPreUpCache(
    model: Any,
    framesBatch: torch.Tensor,
    forcedStartPos: list[int] | None = None,
    lastFrameIdx: int | None = None,
    computeMarginals: bool = True,
    deltaScore: torch.Tensor | None = None,
    velocityCriterion: str = "hamming",
) -> SegmentDecodeBundle:
    """
    Execute 1x Transkun segment forward pass, capturing `hTarget_pre_up [1, 90, 256, T_down]` (fp32)
    via a `register_forward_pre_hook` guarded by mandatory `try...finally: hook.remove()`.
    """
    nFrame = int(framesBatch.shape[-2])
    effLastFrame = (nFrame - 1) if lastFrameIdx is None else int(lastFrameIdx)
    captured: list[torch.Tensor] = []

    def _preUpHook(_mod: Any, inputs: tuple[Any, ...]) -> None:
        if inputs and isinstance(inputs[0], torch.Tensor):
            captured.append(inputs[0].detach().to(dtype=torch.float32).cpu())

    hook = model.backbone.upConv1dSkip.register_forward_pre_hook(_preUpHook)
    try:
        with torch.no_grad():
            crfBatch, ctxBatch = model.processFramesBatch(framesBatch)
    finally:
        hook.remove()

    if not captured:
        raise RuntimeError("Transkun upConv1dSkip forward_pre_hook failed to capture hTarget_pre_up")

    rawPre = captured[0]  # [nBatch * nSym, D, T_down]
    nSym = len(model.targetMIDIPitch)
    hPreUp = rawPre.view(1, nSym, int(rawPre.shape[1]), int(rawPre.shape[2])).numpy().astype(np.float32, copy=False)

    scoreRaw = crfBatch.score
    noiseScore = crfBatch.noiseScore
    scoreEff = _applyBoundedDeltaScore(scoreRaw, deltaScore)
    with torch.no_grad():
        frameS0 = _extractSegmentFrameMarginS0(model, scoreRaw, noiseScore)
        path = NeuralSemiCRFInterval(scoreEff, noiseScore).decode(forcedStartPos=forcedStartPos, forward=False)
        posteriors = (
            computeCalibratedIntervalPosteriors(scoreRaw, noiseScore, path, forcedStartPos)
            if computeMarginals
            else {}
        )
        notes, lastP, postById = _decodeAttributesAndBuildNotes(
            model=model,
            ctxBatch=ctxBatch,
            path=path,
            lastFrameIdx=effLastFrame,
            posteriors=posteriors,
            velocityCriterion=velocityCriterion,
        )
    return SegmentDecodeBundle(
        notes=notes,
        lastPos=lastP,
        hPreUp=hPreUp,
        nFrames=nFrame,
        posteriorsByNoteId=postById,
        frameS0=frameS0,
    )


def _mergePedalSegmentEvent(track: list[Note], ev: Note) -> None:
    """Coalesce continuous CC64/CC67 pedal spans across 8s seams without 45ms truncation or stub force-close."""
    if track:
        lastEv = track[-1]
        if not ev.hasOnset:
            if ev.start <= lastEv.end + 0.08:
                lastEv.hasOffset = ev.hasOffset
                lastEv.end = max(lastEv.end, ev.end)
            return
        if ev.start <= lastEv.end + 0.08:
            if ev.end >= lastEv.end:
                lastEv.end = ev.end
                lastEv.hasOffset = ev.hasOffset
            else:
                lastEv.hasOffset = bool(lastEv.hasOffset or ev.hasOffset)
            return
    if ev.hasOnset:
        track.append(ev)


def _mergeSegmentNotes(
    eventsByType: dict[int, list[Note]],
    segNotes: list[Note],
    beginTime: float,
) -> None:
    """Shift segment notes by `beginTime` and stitch 8s boundaries without destructive L813 overwrites."""
    for ev in segNotes:
        ev.start = max(ev.start + beginTime, 0.0)
        ev.end = max(ev.end + beginTime, ev.start)
        if ev.pitch < 0:
            _mergePedalSegmentEvent(eventsByType[ev.pitch], ev)
            continue
        if eventsByType[ev.pitch]:
            lastEv = eventsByType[ev.pitch][-1]
            if not ev.hasOnset:
                if ev.start <= lastEv.end + 0.050:
                    lastEv.hasOffset = ev.hasOffset
                    lastEv.end = max(ev.end, lastEv.end)
                continue
            if ev.start < lastEv.end:
                if abs(ev.start - lastEv.start) <= 0.045:
                    if not ev.hasOffset:
                        ev.end = max(ev.end, lastEv.end)
                    eventsByType[ev.pitch][-1] = ev
                else:
                    lastEv.end = max(lastEv.start + 0.015, ev.start)
                    lastEv.hasOffset = True
                    eventsByType[ev.pitch].append(ev)
                continue
            if not lastEv.hasOffset:
                lastEv.hasOffset = True
        if ev.hasOnset:
            eventsByType[ev.pitch].append(ev)


def _eventsToPosteriorRecords(eventsAll: list[Note]) -> list[NotePosteriorRecord]:
    return [
        NotePosteriorRecord(
            midiPitch=int(ev.pitch),
            onsetSec=float(ev.start),
            offsetSec=float(ev.end),
            acousticOffsetSec=float(ev.end),
            notatedOffsetSec=float(ev.end),
            pOnset=float(getattr(ev, "pOnset", 0.5)),
            pActive=float(getattr(ev, "pActive", 0.5)),
            hBound=float(getattr(ev, "hBound", 0.0)),
            s0Nat=float(getattr(ev, "s0Nat", 0.0)),
            velocityMean=float(getattr(ev, "velocityMean", float(ev.velocity))),
            velocityEntropy=float(getattr(ev, "velocityEntropy", 0.0)),
        )
        for ev in eventsAll
        if 21 <= int(ev.pitch) <= 108
    ]


def transcribeWithCacheAndPosteriors(
    model: Any,
    x: torch.Tensor,
    stateTensor: StateTensor | None = None,
    computeMarginals: bool = True,
    deltaScoreBySeg: dict[int, torch.Tensor] | None = None,
    velocityCriterion: str = "hamming",
) -> tuple[list[Note], list[NotePosteriorRecord]]:
    """
    First-End-Read Transkun V2 transcription with exact `TransKun.transcribe()` parity (`< 1e-5`
    when `deltaScoreBySeg` is None/zeros), `hTarget_pre_up` (fp32) caching into `StateTensor`,
    and calibrated per-note `P_onset(+-1)` / `P_active` / `H_bound` / un-gated `S_0` posteriors.
    """
    stepInSecond = float(model.segmentHopSizeInSecond)
    segmentSizeInSecond = float(model.segmentSizeInSecond)
    xT = x.transpose(-1, -2)
    padTimeBegin = segmentSizeInSecond - stepInSecond
    padSamples = math.ceil(padTimeBegin * model.fs)
    xPad = F.pad(xT, (padSamples, padSamples))
    nSample = int(xPad.shape[-1])

    eventsByType: dict[int, list[Note]] = defaultdict(list)
    startFrameIdx = math.floor(padTimeBegin * model.fs / model.hopSize)
    startPos = [startFrameIdx] * len(model.targetMIDIPitch)
    stepSize = math.ceil(stepInSecond * model.fs / model.hopSize) * model.hopSize
    segmentSize = math.ceil(segmentSizeInSecond * model.fs)
    lastFrameIdx = round(segmentSize / model.hopSize)
    hopSec = float(model.hopSize) / float(model.fs)
    totalFramesTk = max(1, int(math.ceil(float(x.shape[0]) / float(model.hopSize))) + 2)
    fullFrameS0 = np.full((88, totalFramesTk), -30.0, dtype=np.float16) if stateTensor is not None else None

    for segIdx, i in enumerate(range(0, nSample, stepSize)):
        j = min(i + segmentSize, nSample)
        beginTime = float(i) / float(model.fs) - padTimeBegin
        curSlice = xPad[:, i:j]
        if curSlice.shape[-1] < segmentSize:
            curSlice = F.pad(curSlice, (0, segmentSize - curSlice.shape[-1]))
        curFrames = makeFrame(curSlice, model.hopSize, model.windowSize)
        deltaSeg = deltaScoreBySeg.get(segIdx) if deltaScoreBySeg is not None else None

        bundle = extractSegmentWithPreUpCache(
            model=model,
            framesBatch=curFrames.unsqueeze(0),
            forcedStartPos=startPos,
            lastFrameIdx=lastFrameIdx,
            computeMarginals=computeMarginals,
            deltaScore=deltaSeg,
            velocityCriterion=velocityCriterion,
        )
        if stateTensor is not None:
            stateTensor.storeTranskunPreUp(
                segIdx=segIdx,
                hPreUp=bundle.hPreUp,
                nFrames=bundle.nFrames,
                beginTimeSec=beginTime,
                forcedStartPos=startPos,
            )
            if fullFrameS0 is not None:
                _mergeSegmentFrameS0(fullFrameS0, bundle.frameS0, beginTime, hopSec)

        startPos = [max(k - int(stepSize / model.hopSize), 0) for k in bundle.lastPos]
        _mergeSegmentNotes(eventsByType, bundle.notes, beginTime)

    for evList in eventsByType.values():
        if evList:
            evList[-1].hasOffset = True

    eventsAll = resolveOverlapping([n for n in sum(eventsByType.values(), []) if n.hasOffset])
    records = _eventsToPosteriorRecords(eventsAll)
    if stateTensor is not None:
        stateTensor.posteriors = records
        stateTensor.transkunFrameS0 = fullFrameS0
        stateTensor.transkunHopSec = hopSec
    return eventsAll, records
