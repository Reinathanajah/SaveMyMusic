from collections import defaultdict
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import CRF
from .Data import Note, prepareIntervals, resolveOverlapping
from .Evaluation import compareBracket, compareFramewise, compareTranscription
from .LayersTransformer import Backbone, ScaledInnerProductIntervalScorer
from .Util import MelSpectrum, listToIdx, makeFrame

_MIN_NORM_STD = 1e-3
_MIN_NOTE_DUR_SEC = 1e-3


class ModelConfig:
    def __init__(self):
        self.f_min = 30
        self.f_max = 8000
        self.n_mels = 229
        self.segmentHopSizeInSecond = 8
        self.segmentSizeInSecond = 16
        self.hopSize = 1024
        self.windowSize = 4096
        self.fs = 44100
        self.nExtraWins = 5
        self.baseSize = 40
        self.downsampleF = True
        self.posEmbedInitGamma = 1
        self.nHead = 4
        self.fourierSize = 64
        self.nLayers = 6
        self.enabledAttn = ["F", "T"]
        self.hiddenFactorAttn = 1
        self.hiddenFactor = 4
        self.velocityPredictorHiddenSize = 512
        self.refinedOFPredictorHiddenSize = 512
        self.scoringExpansionFactor = 4
        self.useInnerProductScorer = True
        self.scoreDropoutProb = 0.1
        self.contextDropoutProb = 0.1
        self.velocityDropoutProb = 0.1
        self.refinedOFDropoutProb = 0.1

    def __repr__(self):
        return repr(self.__dict__)


Config = ModelConfig


def _decodeVelocityFromProbs(pVelocity: torch.Tensor, velocityCriteron: str, device: torch.device) -> torch.Tensor:
    if velocityCriteron == "mse":
        w = torch.arange(128, device=device, dtype=pVelocity.dtype)
        return (pVelocity * w).sum(-1)
    if velocityCriteron == "match":
        w = torch.arange(128, device=device, dtype=pVelocity.dtype)
        utility = ((w.unsqueeze(1) - w.unsqueeze(0)).abs() < (0.1 * 128)).to(dtype=pVelocity.dtype)
        return torch.argmax(pVelocity @ utility, dim=-1)
    if velocityCriteron == "hamming":
        return torch.argmax(pVelocity, dim=-1)
    if velocityCriteron == "mae":
        tmp = (pVelocity.cumsum(-1) - 0.5) > 0
        w2 = torch.arange(128, 0.0, -1, device=device)
        return torch.argmax(tmp * w2, dim=-1)
    raise ValueError(f"Unrecognized criterion: {velocityCriteron}")


def _prepareBatchIntervals(notesBatch, hopSec: float, targetMIDIPitch: list[int], maxFrameIdx: int):
    intervalsBatch, velocityBatch, ofRefinedGTBatch, ofPresenceGTBatch = [], [], [], []
    for notes in notesBatch:
        data = prepareIntervals(notes, hopSec, targetMIDIPitch, maxFrameIdx=maxFrameIdx)
        intervalsBatch.append(data["intervals"])
        velocityBatch.extend(v for track in data["velocity"] for v in track)
        ofRefinedGTBatch.extend(r for track in data["endPointRefine"] for r in track)
        ofPresenceGTBatch.extend(p for track in data["endPointPresence"] for p in track)
    intervalsFlat = [track for sample in intervalsBatch for track in sample]
    return intervalsBatch, intervalsFlat, velocityBatch, ofRefinedGTBatch, ofPresenceGTBatch


def _applyPedalMask(logProb: torch.Tensor, targetMIDIPitch: list[int], pedalMask: torch.Tensor) -> torch.Tensor:
    pedalIndices = [idx for idx, mp in enumerate(targetMIDIPitch) if int(mp) < 0]
    if not pedalIndices:
        return logProb
    pm = pedalMask.to(device=logProb.device, dtype=logProb.dtype)
    if pm.ndim == 1:
        pm = pm.unsqueeze(-1)
    if pm.ndim != 2 or (pm.shape[1] != 1 and pm.shape[1] < len(pedalIndices)):
        raise ValueError(f"Invalid pedalMask shape {tuple(pm.shape)} for {len(pedalIndices)} pedals")
    out = logProb.clone()
    out[:, pedalIndices] = out[:, pedalIndices] * pm[:, : len(pedalIndices)]
    return out


def _stitchPedalEvent(e: Note, eventsList: list[Note], fromPrevSeg: bool) -> bool:
    if not eventsList:
        return False
    if not fromPrevSeg:
        return not e.hasOnset
    lastE = eventsList[-1]
    if not e.hasOnset:
        if e.start <= lastE.end + 0.08:
            lastE.hasOffset = e.hasOffset
            lastE.end = max(lastE.end, e.end)
        return True
    if e.start <= lastE.end + 0.08:
        if e.end >= lastE.end:
            lastE.end = e.end
            lastE.hasOffset = e.hasOffset
        else:
            lastE.hasOffset = bool(lastE.hasOffset or e.hasOffset)
        return True
    if not lastE.hasOffset:
        lastE.hasOffset = True
    return False


def _stitchNoteEvent(e: Note, eventsList: list[Note], fromPrevSeg: bool) -> bool:
    if not eventsList:
        return False
    lastE = eventsList[-1]
    if not e.hasOnset:
        if fromPrevSeg and e.start <= lastE.end + 0.050:
            lastE.hasOffset = e.hasOffset
            lastE.end = max(e.end, lastE.end)
        return True
    if not fromPrevSeg:
        return False
    if e.start < lastE.end:
        if abs(e.start - lastE.start) <= 0.045:
            if not e.hasOffset:
                e.end = max(e.end, lastE.end)
            eventsList[-1] = e
        else:
            lastE.end = max(lastE.start + 0.015, e.start)
            lastE.hasOffset = True
            eventsList.append(e)
        return True
    if not lastE.hasOffset:
        lastE.hasOffset = True
    return False


def _mergeSegmentEvents(
    curEvents: list[Note],
    beginTime: float,
    origDurationSec: float,
    segIdx: int,
    mergeIncompleteEvent: bool,
    eventsByType: dict[int, list[Note]],
    lastSegByType: dict[int, int],
) -> None:
    for e in curEvents:
        e.start += beginTime
        e.end += beginTime
        # Discard hallucinations strictly inside left zero-padding (t < 0) or past original EOF
        if e.end <= 0.0 or e.start >= origDurationSec:
            continue
        e.start = max(e.start, 0.0)
        e.end = min(e.end, origDurationSec)
        if e.end - e.start < _MIN_NOTE_DUR_SEC:
            continue
        if mergeIncompleteEvent:
            fromPrevSeg = lastSegByType.get(e.pitch, -1) < segIdx
            handled = (
                _stitchPedalEvent(e, eventsByType[e.pitch], fromPrevSeg)
                if e.pitch < 0
                else _stitchNoteEvent(e, eventsByType[e.pitch], fromPrevSeg)
            )
            if handled:
                lastSegByType[e.pitch] = segIdx
                continue
        if e.hasOnset:
            eventsByType[e.pitch].append(e)
            lastSegByType[e.pitch] = segIdx


def _buildNotesFromDecoded(
    intervalsBatch,
    targetMIDIPitch: list[int],
    velList: list,
    ofValList: list,
    ofPresList: list,
    frameDur: float,
    lastFrameIdx: int,
) -> tuple[list[list[Note]], list[int]]:
    notes: list[list[Note]] = [[] for _ in range(len(intervalsBatch))]
    lastP: list[int] = []
    nCount = 0
    for idx, curIntervals in enumerate(intervalsBatch):
        for j, eventType in enumerate(targetMIDIPitch):
            lastEnd = 0.0
            curLastP = 0
            for aInterval in curIntervals[j]:
                if aInterval[0] < 0:
                    raise ValueError(f"Negative decoded interval start: {aInterval}")
                curVel = int(max(1, min(127, int(round(float(velList[nCount]))))))
                curOff = ofValList[nCount]
                start = max((aInterval[0] + curOff[0]) * frameDur, lastEnd)
                end = (aInterval[1] + curOff[1]) * frameDur
                hasOnset = (aInterval[0] > 0) or bool(ofPresList[nCount][0])
                hasOffset = (aInterval[1] < lastFrameIdx) or bool(ofPresList[nCount][1])
                nCount += 1
                if end - start < _MIN_NOTE_DUR_SEC:
                    continue
                lastEnd = end
                notes[idx].append(
                    Note(start=start, end=end, pitch=eventType, velocity=curVel, hasOnset=hasOnset, hasOffset=hasOffset)
                )
                if hasOffset:
                    curLastP = aInterval[1]
            lastP.append(curLastP)
        notes[idx].sort(key=lambda x: (x.start, x.end, x.pitch))
    return notes, lastP


def _resolveTranscribeWindow(stepInSecond, segmentSizeInSecond, defaultStep, defaultSeg) -> tuple[float, float]:
    stepSec = defaultStep if stepInSecond is None else stepInSecond
    segSec = defaultSeg if segmentSizeInSecond is None else segmentSizeInSecond
    if stepSec <= 0 or segSec <= 0 or stepSec > segSec:
        raise ValueError(f"Invalid stepInSecond={stepSec} / segmentSizeInSecond={segSec}")
    return stepSec, segSec


class TransKun(torch.nn.Module):
    Config = ModelConfig

    def __init__(self, conf):
        super().__init__()
        self.conf = conf
        self.hopSize = conf.hopSize
        self.windowSize = conf.windowSize
        self.fs = conf.fs
        self.segmentSizeInSecond = conf.segmentSizeInSecond
        self.segmentHopSizeInSecond = conf.segmentHopSizeInSecond

        self.framewiseFeatureExtractor = MelSpectrum(
            conf.windowSize,
            f_min=conf.f_min,
            f_max=conf.f_max,
            n_mels=conf.n_mels,
            fs=conf.fs,
            nExtraWins=conf.nExtraWins,
            log=True,
            toMono=True,
        )
        self.targetMIDIPitch = [-64, -67] + list(range(21, 108 + 1))

        self.useInnerProductScorer = conf.useInnerProductScorer
        if self.useInnerProductScorer:
            self.scorer = ScaledInnerProductIntervalScorer(
                conf.baseSize * conf.scoringExpansionFactor, 1, dropoutProb=conf.scoreDropoutProb
            )
        else:
            from .Layers_ablation import PairwiseFeatureBatch
            projIn = int(round(len(self.targetMIDIPitch) * conf.baseSize * conf.scoringExpansionFactor))
            self.scorerProj = nn.Linear(projIn, 512)
            self.scorer = PairwiseFeatureBatch(512, outputSize=len(self.targetMIDIPitch))

        attrIn = conf.baseSize * 3 * conf.scoringExpansionFactor
        self.velocityPredictor = nn.Sequential(
            nn.Linear(attrIn, conf.velocityPredictorHiddenSize),
            nn.GELU(),
            nn.Dropout(conf.velocityDropoutProb),
            nn.Linear(conf.velocityPredictorHiddenSize, 128),
        )
        self.refinedOFPredictor = nn.Sequential(
            nn.Linear(attrIn, conf.refinedOFPredictorHiddenSize),
            nn.GELU(),
            nn.Dropout(conf.refinedOFDropoutProb),
            nn.Linear(conf.refinedOFPredictorHiddenSize, 4),
        )
        self.backbone = Backbone(
            inputSize=self.framewiseFeatureExtractor.nChannel,
            baseSize=conf.baseSize,
            posEmbedInitGamma=conf.posEmbedInitGamma,
            nHead=conf.nHead,
            fourierSize=conf.fourierSize,
            hiddenFactor=conf.hiddenFactor,
            hiddenFactorAttn=conf.hiddenFactorAttn,
            expansionFactor=conf.scoringExpansionFactor,
            nLayers=conf.nLayers,
            dropoutProb=conf.contextDropoutProb,
            enabledAttn=conf.enabledAttn,
            downsampleF=conf.downsampleF,
        )

    def getDevice(self):
        param = next(self.parameters(), None)
        return param.device if param is not None else torch.device("cpu")

    def processFramesBatch(self, framesBatch):
        if framesBatch.ndim == 3:
            framesBatch = framesBatch.unsqueeze(1)
        if framesBatch.ndim != 4:
            raise ValueError(f"Expected 3D or 4D framesBatch, got shape {tuple(framesBatch.shape)}")

        nBatch = framesBatch.shape[0]
        # Noise-floor clamp prevents +90 dB hiss amplification on silent/tacet segments
        framesBatchMean = torch.mean(framesBatch, dim=[1, 2, 3], keepdim=True)
        framesBatchStd = torch.std(framesBatch, dim=[1, 2, 3], keepdim=True)
        framesBatch = (framesBatch - framesBatchMean) / torch.clamp(framesBatchStd, min=_MIN_NORM_STD)

        featuresBatch = self.framewiseFeatureExtractor(framesBatch).contiguous()
        nChannel = featuresBatch.shape[1]
        featuresBatch = featuresBatch.reshape(nBatch * nChannel, *featuresBatch.shape[-3:])

        targetIdx = torch.tensor(self.targetMIDIPitch, device=featuresBatch.device)
        ctx = self.backbone(featuresBatch, outputIndices=targetIdx)

        if self.useInnerProductScorer:
            S_batch, S_skip_batch = self.scorer(ctx)
        else:
            ctxScore = ctx.permute(2, 0, 1, 3).flatten(-2, -1)
            S_batch, S_skip_batch = self.scorer(self.scorerProj(ctxScore), 10240)

        crf = CRF.NeuralSemiCRFInterval(S_batch.flatten(-2, -1), S_skip_batch.flatten(-2, -1))
        return crf, ctx

    def log_prob(self, xBatch, notesBatch, pedalMask=None):
        nBatch = xBatch.shape[0]
        xBatch = xBatch.transpose(-1, -2)
        device = xBatch.device

        framesBatch = makeFrame(xBatch, self.hopSize, self.windowSize)
        nFrame = framesBatch.shape[-2]
        crfBatch, ctxBatch = self.processFramesBatch(framesBatch)

        intervalsBatch, intervalsFlat, velocityBatch, ofRefinedGTBatch, ofPresenceGTBatch = _prepareBatchIntervals(
            notesBatch, self.hopSize / self.fs, self.targetMIDIPitch, nFrame - 1
        )
        if len(intervalsFlat) != nBatch * len(self.targetMIDIPitch):
            raise ValueError("intervalsBatch track count mismatch with nBatch * nSymbols")

        logProb = (crfBatch.evalPath(intervalsFlat) - crfBatch.computeLogZ()).reshape(nBatch, -1)

        if sum(len(t) for t in intervalsFlat) > 0:
            ctxA, ctxB, symIdx, scatterIdx = self.fetchIntervalFeaturesBatch(ctxBatch, intervalsBatch)
            attributeInput = torch.cat([ctxA, ctxB, ctxA * ctxB], dim=-1)

            logitsVelocity = F.log_softmax(self.velocityPredictor(attributeInput), dim=-1)
            velT = torch.tensor(velocityBatch, dtype=torch.long, device=device).clamp(0, 127)
            logProbVel = torch.gather(logitsVelocity, dim=-1, index=velT.unsqueeze(-1)).squeeze(-1)
            targetPitchesT = torch.tensor(self.targetMIDIPitch, dtype=torch.long, device=device)
            logProbVel = logProbVel * (targetPitchesT[symIdx] >= 0).to(dtype=logProbVel.dtype)

            ofRefTarget = torch.tensor(ofRefinedGTBatch, device=device, dtype=torch.float).clamp(-0.5, 0.5) * 0.99 + 0.5
            ofPresT = torch.tensor(ofPresenceGTBatch, device=device, dtype=torch.float)
            ofValue, ofPresence = self.refinedOFPredictor(attributeInput).chunk(2, dim=-1)
            logProbOF = torch.distributions.ContinuousBernoulli(logits=ofValue).log_prob(ofRefTarget).sum(-1)
            logProbOFPres = torch.distributions.Bernoulli(logits=ofPresence).log_prob(ofPresT).sum(-1)

            logProb = logProb.reshape(-1).scatter_add(
                -1, scatterIdx, (logProbVel + logProbOF + logProbOFPres).to(dtype=logProb.dtype)
            )

        logProb = logProb.reshape(nBatch, -1)
        if pedalMask is not None:
            logProb = _applyPedalMask(logProb, self.targetMIDIPitch, pedalMask)
        return logProb

    def computeStatsMIREVAL(self, xBatch, notesBatch):
        framesBatch = makeFrame(xBatch.transpose(-1, -2), self.hopSize, self.windowSize)
        notesEstBatch, _ = self.transcribeFrames(framesBatch)
        if len(notesBatch) != len(notesEstBatch):
            raise ValueError("notesBatch length mismatch with transcribed batch")

        nEstTotal, nGTTotal, nCorrectTotal = 0, 0, 0.0
        for est, gt in zip(notesEstBatch, notesBatch):
            metrics = compareTranscription(est, gt)
            _, r, _, _ = metrics["note+offset"]
            nEstTotal += metrics["nEst"]
            nGTTotal += metrics["nGT"]
            nCorrectTotal += r * metrics["nGT"]
        return {"nGT": nGTTotal, "nEst": nEstTotal, "nCorrect": nCorrectTotal}

    def computeStats(self, xBatch, notesBatch):
        nBatch = xBatch.shape[0]
        xBatch = xBatch.transpose(-1, -2)
        device = xBatch.device

        framesBatch = makeFrame(xBatch, self.hopSize, self.windowSize)
        crfBatch, ctxBatch = self.processFramesBatch(framesBatch)
        path = crfBatch.decode()

        intervalsBatch, intervalsFlat, velocityBatch, ofRefinedGTBatch, _ = _prepareBatchIntervals(
            notesBatch, self.hopSize / self.fs, self.targetMIDIPitch, framesBatch.shape[-2] - 1
        )
        if len(intervalsFlat) != nBatch * len(self.targetMIDIPitch) or len(path) != len(intervalsFlat):
            raise ValueError("Decoded path / ground-truth track count mismatch in computeStats")

        statsAll = [compareBracket(l1, l2) for l1, l2 in zip(path, intervalsFlat)]
        noteTrackMask = [int(mp) >= 0 for mp in self.targetMIDIPitch] * nBatch
        statsFw = [compareFramewise(l1, l2) for l1, l2, isNote in zip(path, intervalsFlat, noteTrackMask) if isNote]

        baseStats = {
            "nGT": sum(s[0] for s in statsAll),
            "nEst": sum(s[1] for s in statsAll),
            "nCorrect": sum(s[2] for s in statsAll),
            "nGTFramewise": sum(s[0] for s in statsFw),
            "nEstFramewise": sum(s[1] for s in statsFw),
            "nCorrectFramewise": sum(s[2] for s in statsFw),
            "seVelocityForced": 0.0,
            "seOFForced": 0.0,
        }
        if sum(len(t) for t in intervalsFlat) == 0:
            return baseStats

        ctxA, ctxB, symIdx, _ = self.fetchIntervalFeaturesBatch(ctxBatch, intervalsBatch)
        attributeInput = torch.cat([ctxA, ctxB, ctxA * ctxB], dim=-1)

        pVelocity = F.softmax(self.velocityPredictor(attributeInput), dim=-1)
        velocity = (pVelocity * torch.arange(128, device=device, dtype=pVelocity.dtype)).sum(-1)
        ofValue, _ = self.refinedOFPredictor(attributeInput).chunk(2, dim=-1)
        ofValue = torch.clamp((torch.distributions.ContinuousBernoulli(logits=ofValue).mean - 0.5) / 0.99, -0.5, 0.5)

        velT = torch.tensor(velocityBatch, dtype=velocity.dtype, device=device)
        ofRefT = torch.tensor(ofRefinedGTBatch, device=device, dtype=ofValue.dtype).clamp(-0.5, 0.5)
        isNoteMask = (torch.tensor(self.targetMIDIPitch, dtype=torch.long, device=device)[symIdx] >= 0).to(velocity.dtype)
        baseStats["seVelocityForced"] = ((velocity - velT).pow(2) * isNoteMask).sum().item()
        baseStats["seOFForced"] = (ofValue - ofRefT).pow(2).sum().item()
        return baseStats

    def fetchIntervalFeaturesBatch(self, ctxBatch, intervalsBatch):
        ctxAAll, ctxBAll, symIdxAll, scatterIdxAll = [], [], [], []
        device = ctxBatch.device
        T, nSym = ctxBatch.shape[-2], len(self.targetMIDIPitch)

        for idx, curIntervals in enumerate(intervalsBatch):
            flatIntervals = [iv for track in curIntervals for iv in track]
            if flatIntervals:
                symIdx = torch.tensor(listToIdx(curIntervals), dtype=torch.long, device=device)
                symIdxAll.append(symIdx)
                scatterIdxAll.append(idx * nSym + symIdx)
                indices = torch.tensor(flatIntervals, dtype=torch.long, device=device)
                ctxFlat = ctxBatch[idx].reshape(-1, ctxBatch.shape[-1])
                ctxAAll.append(ctxFlat.index_select(dim=0, index=indices[:, 0] + symIdx * T))
                ctxBAll.append(ctxFlat.index_select(dim=0, index=indices[:, 1] + symIdx * T))

        if not ctxAAll:
            emptyFeat = ctxBatch.new_zeros((0, ctxBatch.shape[-1]))
            emptyIdx = torch.zeros(0, dtype=torch.long, device=device)
            return emptyFeat, emptyFeat, emptyIdx, emptyIdx
        return torch.cat(ctxAAll, 0), torch.cat(ctxBAll, 0), torch.cat(symIdxAll, 0), torch.cat(scatterIdxAll, 0)

    @torch.no_grad()
    def transcribeFrames(
        self,
        framesBatch,
        forcedStartPos=None,
        velocityCriteron="hamming",
        onsetBound=None,
        lastFrameIdx=None,
    ):
        device = framesBatch.device
        nBatch = framesBatch.shape[0]
        crfBatch, ctxBatch = self.processFramesBatch(framesBatch)
        nSymbols = len(self.targetMIDIPitch)
        lastFrameIdx = (framesBatch.shape[-2] - 1) if lastFrameIdx is None else lastFrameIdx

        path = crfBatch.decode(forcedStartPos=forcedStartPos, forward=False)
        if nSymbols * nBatch != len(path):
            raise ValueError("Decoded path count mismatch with nSymbols * nBatch")
        if onsetBound is not None:
            path = [[e for e in track if e[0] < onsetBound] for track in path]

        nIntervalsAll = sum(len(track) for track in path)
        intervalsBatch = [path[idx * nSymbols : (idx + 1) * nSymbols] for idx in range(nBatch)]
        if nIntervalsAll == 0:
            return [[] for _ in range(nBatch)], [0 for _ in range(len(path))]

        ctxA, ctxB, _, _ = self.fetchIntervalFeaturesBatch(ctxBatch, intervalsBatch)
        attributeInput = torch.cat([ctxA, ctxB, ctxA * ctxB], dim=-1)

        pVelocity = F.softmax(self.velocityPredictor(attributeInput), dim=-1)
        velocity = _decodeVelocityFromProbs(pVelocity, velocityCriteron, device)
        ofValue, ofPresence = self.refinedOFPredictor(attributeInput).chunk(2, dim=-1)
        ofValue = torch.clamp((torch.distributions.ContinuousBernoulli(logits=ofValue).mean - 0.5) / 0.99, -0.5, 0.5)

        velList = velocity.cpu().detach().tolist()
        ofValList = ofValue.cpu().detach().tolist()
        ofPresList = (ofPresence > 0).cpu().detach().tolist()
        if len(velList) != nIntervalsAll or len(ofValList) != nIntervalsAll:
            raise ValueError("Attribute prediction count mismatch with decoded intervals")

        return _buildNotesFromDecoded(
            intervalsBatch, self.targetMIDIPitch, velList, ofValList, ofPresList, self.hopSize / self.fs, lastFrameIdx
        )

    @torch.no_grad()
    def transcribe(
        self,
        x,
        stepInSecond=None,
        segmentSizeInSecond=None,
        discardSecondHalf=False,
        mergeIncompleteEvent=True,
    ):
        stepSec, segSec = _resolveTranscribeWindow(
            stepInSecond, segmentSizeInSecond, self.segmentHopSizeInSecond, self.segmentSizeInSecond
        )
        if x.ndim == 1:
            x = x.unsqueeze(-1)
        x = x.transpose(-1, -2)
        origDurationSec = x.shape[-1] / float(self.fs)
        if origDurationSec <= 0.0:
            return []

        padTimeBegin = segSec - stepSec
        padSamples = math.ceil(padTimeBegin * self.fs)
        x = F.pad(x, (padSamples, padSamples))
        nSample = x.shape[-1]

        eventsByType: dict[int, list[Note]] = defaultdict(list)
        lastSegByType: dict[int, int] = {}
        startPos = [math.floor(padTimeBegin * self.fs / self.hopSize)] * len(self.targetMIDIPitch)
        stepSize = math.ceil(stepSec * self.fs / self.hopSize) * self.hopSize
        segmentSize = math.ceil(segSec * self.fs)
        onsetBound = (stepSize // self.hopSize) if discardSecondHalf else None
        lastFrameIdx = round(segmentSize / self.hopSize)

        for segIdx, i in enumerate(range(0, nSample, stepSize)):
            beginTime = (i - padSamples) / float(self.fs)
            if beginTime >= origDurationSec:
                break
            curSlice = x[:, i : min(i + segmentSize, nSample)]
            if curSlice.shape[-1] < segmentSize:
                curSlice = F.pad(curSlice, (0, segmentSize - curSlice.shape[-1]))

            curFrames = makeFrame(curSlice, self.hopSize, self.windowSize)
            curEvents, lastP = self.transcribeFrames(
                curFrames.unsqueeze(0),
                forcedStartPos=startPos,
                velocityCriteron="hamming",
                onsetBound=onsetBound,
                lastFrameIdx=lastFrameIdx,
            )
            startPos = [max(k - int(stepSize / self.hopSize), 0) for k in lastP]
            _mergeSegmentEvents(
                curEvents[0], beginTime, origDurationSec, segIdx, mergeIncompleteEvent, eventsByType, lastSegByType
            )

        for eventList in eventsByType.values():
            if eventList:
                eventList[-1].hasOffset = True

        eventsAll = [n for eventList in eventsByType.values() for n in eventList if n.hasOffset]
        return resolveOverlapping(eventsAll)
