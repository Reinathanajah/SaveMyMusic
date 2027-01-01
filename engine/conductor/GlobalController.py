"""Phrase-dynamics, hidden tempo/dynamic waves, and voicing velocity shaper across all presets."""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d

from engine.conductor.ChordClusterSSOT import clusterNotesByOnset
from engine.conductor.RoutingPolicy import planFeatureRouting
from engine.coupled.PosteriorAttributeFuser import fuseVelocityA9A20, indexPosteriorsByPitch, matchPosteriorRecord
from engine.coupled.StateTensor import StateTensor
from engine.ingress.FFmpegLoader import toMonoFiniteFloat32
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent
from engine.structure.BeatTracker import mapTimeToFractionalBeat
from engine.synthesis.PhraseDynamics import (
    _ABSOLUTE_REF_FLOOR_DB,
    _DYN_LEVELS,
    _SOLO_MELODIC_REF_FLOOR_DB,
    _blendRmsAndVelocityRank,
    _extractUnaCordaSpans,
    _globalRmsDb,
    _resolveEffectiveRefFloorDb,
    _rmsWindowAndHop,
    estimatePhraseDynamics,
)

__all__ = [
    "runGlobalController",
]


def _flagGroupTopVoices(indices: list[int], notes: list[NoteEvent], out: list[bool]) -> None:
    ordered = sorted(indices, key=lambda i: (notes[i].onsetSec, -notes[i].midiPitch))
    for cluster in clusterNotesByOnset(ordered, windowSec=0.032, onsetKey=lambda i: notes[i].onsetSec):
        maxPitch = max(notes[i].midiPitch for i in cluster)
        for i in cluster:
            if notes[i].midiPitch == maxPitch:
                out[i] = True


def _flagTopVoiceNotes(notes: list[NoteEvent], isMultiInst: bool = False) -> list[bool]:
    isTopVoice = [False] * len(notes)
    if not notes:
        return isTopVoice
    if isMultiInst:
        byInst: dict[str, list[int]] = {}
        for idx, n in enumerate(notes):
            byInst.setdefault(n.instrumentId, []).append(idx)
        for idxs in byInst.values():
            _flagGroupTopVoices(idxs, notes, isTopVoice)
    else:
        _flagGroupTopVoices(list(range(len(notes))), notes, isTopVoice)
    return isTopVoice


def _noteVoicingDelta(instrumentId: str, isTop: bool, isTwoHandPiano: bool) -> float:
    if isTwoHandPiano:
        if isTop:
            return 3.0
        return 1.0 if instrumentId.endswith("_rh") else 0.0
    return 2.0 if isTop else 0.0


def _noteBeatIndex(
    onsetSec: float,
    beatStarts: np.ndarray,
    beatSpans: list[tuple[float, float]],
    maxIdx: int,
) -> int:
    if not beatSpans or maxIdx < 0:
        return 0
    kBeat = max(0, min(maxIdx, int(np.searchsorted(beatStarts, onsetSec, side="right")) - 1))
    if kBeat + 1 < len(beatSpans):
        bT0, bT1 = beatSpans[kBeat]
        if onsetSec >= bT1 - 0.045 * max(0.05, bT1 - bT0):
            kBeat = min(maxIdx, kBeat + 1)
    return kBeat


def _validateBeatSpansAndRms(beatSpans: list[tuple[float, float]], smoothBeatRmsDb: np.ndarray) -> None:
    if not np.all(np.isfinite(smoothBeatRmsDb)):
        raise ValueError("Non-finite value in smoothBeatRmsDb")
    prevStart = -math.inf
    for t0, t1 in beatSpans:
        if not (math.isfinite(t0) and math.isfinite(t1)) or t1 < t0 or t0 < prevStart:
            raise ValueError(f"beatSpans must be finite and monotonically non-decreasing, got ({t0}, {t1})")
        prevStart = t0


def _shapeConnectedNoteVelocities(
    ergNotes: list[NoteEvent],
    beatSpans: list[tuple[float, float]],
    smoothBeatRmsDb: np.ndarray,
    isTwoHandPiano: bool,
    stateTensor: StateTensor | None = None,
    nPresetInstruments: int = 1,
) -> list[NoteEvent]:
    if not ergNotes:
        return []
    if not beatSpans or smoothBeatRmsDb.size == 0:
        raise ValueError("beatSpans and smoothBeatRmsDb must be non-empty when shaping notes")
    _validateBeatSpansAndRms(beatSpans, smoothBeatRmsDb)
    maxBeatIdx = min(len(beatSpans), int(smoothBeatRmsDb.size)) - 1
    bP06 = float(np.percentile(smoothBeatRmsDb, 6))
    rawSpan = float(np.percentile(smoothBeatRmsDb, 95)) - bP06
    spanTrust = float(np.clip(rawSpan / 18.0, 0.0, 1.0))
    relSpan = max(6.0, rawSpan)
    beatStarts = np.array([s[0] for s in beatSpans[: maxBeatIdx + 1]], dtype=np.float64)
    isTopVoice = _flagTopVoiceNotes(ergNotes, isMultiInst=(not isTwoHandPiano) and nPresetInstruments > 1)
    postIdx = (
        indexPosteriorsByPitch(stateTensor.posteriors)
        if (stateTensor is not None and stateTensor.posteriors)
        else None
    )

    finalNotes: list[NoteEvent] = []
    isMultiEnsemble = (not isTwoHandPiano) and nPresetInstruments > 1
    for idxN, n in enumerate(ergNotes):
        rawV = float(n.rawVelocity if n.rawVelocity is not None else n.velocity)
        voicingDelta = _noteVoicingDelta(n.instrumentId, isTopVoice[idxN], isTwoHandPiano)
        if isMultiEnsemble:
            vFinal = int(round(float(np.clip(rawV + voicingDelta, 24.0, 125.0))))
            finalNotes.append(n.model_copy(update={"velocity": vFinal}))
            continue
        kBeat = _noteBeatIndex(n.onsetSec, beatStarts, beatSpans, maxBeatIdx)
        bT0, bT1 = beatSpans[kBeat]
        frac = float(np.clip((n.onsetSec - bT0) / max(0.05, bT1 - bT0), 0.0, 1.0))
        nxtK = min(maxBeatIdx, kBeat + 1)
        eDb = float((1.0 - frac) * smoothBeatRmsDb[kBeat] + frac * smoothBeatRmsDb[nxtK])
        absNorm = float(np.clip((eDb + 48.0) / 36.0, 0.0, 1.0))
        relNorm = float(np.clip((eDb - bP06) / relSpan, 0.0, 1.0))
        acousticTarget = 32.0 + 88.0 * ((1.0 - 0.5 * spanTrust) * absNorm + 0.5 * spanTrust * relNorm)
        rec = matchPosteriorRecord(n.midiPitch, float(n.onsetSec), postIdx) if postIdx is not None else None
        vFinal = fuseVelocityA9A20(rawV, acousticTarget, voicingDelta, rec)
        finalNotes.append(n.model_copy(update={"velocity": vFinal}))
    return finalNotes


def _measureBeatSpansAndRms(
    audio: np.ndarray,
    sampleRate: int,
    beatTimesSec: list[float],
    durationSec: float,
    tempoBpm: float,
) -> tuple[list[tuple[float, float]], np.ndarray]:
    spb = 60.0 / max(20.0, float(tempoBpm))
    if len(beatTimesSec) >= 2:
        spans = [
            (float(beatTimesSec[i]), max(float(beatTimesSec[i]) + 0.05, float(beatTimesSec[i + 1])))
            for i in range(len(beatTimesSec) - 1)
        ]
        lastEnd = max(spans[-1][1], float(durationSec))
        if lastEnd > float(beatTimesSec[-1]) + 0.05:
            spans.append((float(beatTimesSec[-1]), lastEnd))
    else:
        nBeats = max(1, int(round(max(spb, float(durationSec)) / spb)))
        spans = [(k * spb, min(max(spb, float(durationSec)), (k + 1) * spb)) for k in range(nBeats)]
    mono = toMonoFiniteFloat32(audio).astype(np.float64, copy=False)
    rmsDb = np.full(len(spans), -48.0, dtype=np.float64)
    nSamp = len(mono)
    for k, (t0, t1) in enumerate(spans):
        s0 = max(0, min(nSamp, int(round(t0 * sampleRate))))
        s1 = max(s0 + 1, min(nSamp, int(round(t1 * sampleRate))))
        if s0 < nSamp and s1 > s0:
            rms = float(np.sqrt(np.mean(mono[s0:s1] ** 2)))
            rmsDb[k] = 20.0 * float(np.log10(max(rms, 1e-6)))
    return spans, rmsDb


def _regimeCutBeats(
    regimeBoundariesSec: list[float] | None,
    beatTimesSec: list[float],
    tempoBpm: float,
    nBeats: int,
) -> list[int]:
    cuts: set[int] = {0, nBeats}
    spb = 60.0 / max(20.0, float(tempoBpm))
    for tSec in regimeBoundariesSec or ():
        if not math.isfinite(float(tSec)):
            continue
        bPos = mapTimeToFractionalBeat(float(tSec), beatTimesSec, tempoBpm) if len(beatTimesSec) >= 2 else float(tSec) / spb
        bIdx = int(round(bPos))
        if 0 < bIdx < nBeats:
            cuts.add(bIdx)
    return sorted(cuts)


def _smoothConnectedBeatTempos(rawBpms: list[float], cuts: list[int], sigmaBeats: float = 1.4) -> list[float]:
    """Smooth hidden per-beat rubato tempos per regime while conserving segment wall-clock duration."""
    if len(rawBpms) < 3:
        return [round(float(np.clip(x, 24.0, 260.0)), 2) for x in rawBpms]
    rawArr = np.clip(np.asarray(rawBpms, dtype=np.float64), 24.0, 260.0)
    outArr = rawArr.copy()
    for ci in range(len(cuts) - 1):
        a = cuts[ci]
        b = cuts[ci + 1]
        segLen = b - a
        if segLen <= 2:
            continue
        segRaw = rawArr[a:b]
        logSeg = np.log(segRaw)
        logSm = gaussian_filter1d(logSeg, sigma=min(sigmaBeats, max(0.8, 0.35 * segLen)), mode="nearest")
        cand = np.clip(np.exp(0.80 * logSm + 0.20 * logSeg), 24.0, 260.0)
        rawDur = float(np.sum(60.0 / segRaw))
        candDur = float(np.sum(60.0 / cand))
        if candDur > 1e-6 and rawDur > 1e-6:
            cand = np.clip(cand * (candDur / rawDur), 24.0, 260.0)
        outArr[a:b] = cand
    return [round(float(x), 2) for x in outArr]


def _smoothBeatRmsWave(beatRmsDb: np.ndarray, cuts: list[int], sigmaBeats: float = 0.85) -> np.ndarray:
    if beatRmsDb.size < 3:
        return beatRmsDb.copy()
    out = beatRmsDb.copy()
    for ci in range(len(cuts) - 1):
        a = cuts[ci]
        b = cuts[ci + 1]
        segLen = b - a
        if segLen <= 2:
            continue
        out[a:b] = gaussian_filter1d(beatRmsDb[a:b], sigma=min(sigmaBeats, max(0.6, 0.30 * segLen)), mode="nearest")
    return out


def _measureBeatP85RmsDb(
    rmsDb: np.ndarray,
    sampleRate: int,
    hopLen: int,
    beatSpans: list[tuple[float, float]],
) -> np.ndarray:
    nFrames = len(rmsDb)
    out = np.full(len(beatSpans), -66.0, dtype=np.float64)
    if nFrames == 0:
        return out
    for k, (t0, t1) in enumerate(beatSpans):
        f0 = max(0, min(nFrames - 1, int(round(t0 * sampleRate / hopLen))))
        f1 = max(f0 + 1, min(nFrames, int(round(t1 * sampleRate / hopLen))))
        seg = rmsDb[f0:f1]
        if seg.size > 0:
            out[k] = float(np.percentile(seg, 85))
    return out


def _computeHiddenBeatDynamics(
    audio: np.ndarray,
    sampleRate: int,
    beatSpans: list[tuple[float, float]],
    notes: list[NoteEvent],
    cuts: list[int],
    baseFloorDb: float,
    hysteresisRanks: float = 0.72,
    unaCordaSpans: list[tuple[float, float]] | None = None,
) -> list[str]:
    """Compute beat-level invisible playback dynamics (`<dynamics print-object="no">`) on the exact PhraseDynamics rank scale."""
    nBeats = len(beatSpans)
    if nBeats == 0:
        return []
    hasAudio, frameRmsDb, refPeakDb = _globalRmsDb(audio, sampleRate=sampleRate)
    if not hasAudio:
        return []
    _, hopLen = _rmsWindowAndHop(sampleRate)
    beatP85Db = _measureBeatP85RmsDb(frameRmsDb, sampleRate, hopLen, beatSpans)
    smoothDb = _smoothBeatRmsWave(beatP85Db, cuts)
    bStarts = np.asarray([s[0] for s in beatSpans], dtype=np.float64)
    bEnds = np.asarray([s[1] for s in beatSpans], dtype=np.float64)
    beatRawVels: list[list[int]] = [[] for _ in range(nBeats)]
    allRawVels: list[int] = []
    for n in notes:
        rv = int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity)
        allRawVels.append(rv)
        k0 = max(0, int(np.searchsorted(bEnds, float(n.onsetSec), side="right")))
        k1 = min(nBeats, int(np.searchsorted(bStarts, float(n.offsetSec), side="left")))
        for k in range(k0, k1):
            beatRawVels[k].append(rv)
    if not allRawVels or not any(beatRawVels):
        return []
    velArr = np.asarray(allRawVels, dtype=np.float64)
    hasVelRange = len(velArr) >= 2 and (
        float(np.std(velArr)) >= 6.0 or (float(np.percentile(velArr, 95)) - float(np.percentile(velArr, 5))) >= 16.0
    )
    effRefFloorDb = _resolveEffectiveRefFloorDb(baseFloorDb, refPeakDb, frameRmsDb, hasAudio=True)
    effectiveRefDb = max(refPeakDb, effRefFloorDb)
    cutSet = set(cuts)
    maxRank = len(_DYN_LEVELS) - 1
    out: list[str] = []
    curRank: int | None = None
    for k in range(nBeats):
        bVels = beatRawVels[k]
        if not bVels or smoothDb[k] <= -66.0:
            out.append(_DYN_LEVELS[curRank] if curRank is not None else "mf")
            continue
        rmsRank = float(np.clip((float(smoothDb[k]) - effectiveRefDb + 24.5) / 3.5, 0.0, float(maxRank)))
        if hasVelRange:
            bVel = float(np.percentile(bVels, 75))
            velRank = float(np.clip((bVel - 20.0) / 14.0, 0.0, float(maxRank)))
            rawRank = _blendRmsAndVelocityRank(rmsRank, velRank)
        else:
            rawRank = rmsRank
        tMid = 0.5 * (beatSpans[k][0] + beatSpans[k][1])
        if unaCordaSpans and any(s0 - 0.04 <= tMid <= e0 + 0.04 for s0, e0 in unaCordaSpans):
            rawRank = max(0.0, rawRank - 1.5)
        candRank = max(0, min(maxRank, int(math.floor(rawRank + 0.5))))
        if curRank is None or k in cutSet:
            curRank = candRank
        elif candRank != curRank and abs(rawRank - float(curRank)) >= hysteresisRanks:
            curRank = candRank
        out.append(_DYN_LEVELS[curRank])
    return out


def runGlobalController(
    graph: CandidateNoteGraph,
    audio: np.ndarray,
    preset: InstrumentationPreset,
    sampleRate: int = 44100,
    stateTensor: StateTensor | None = None,
) -> CandidateNoteGraph:
    """Phrase-dynamics, hidden beat tempo/dynamic waves, and voicing velocity shaper for all presets."""
    if graph.timeSigDen <= 0 or graph.timeSigNum <= 0:
        raise ValueError(f"Invalid time signature {graph.timeSigNum}/{graph.timeSigDen}")
    dynNotes = estimatePhraseDynamics(
        notes=graph.notes,
        audio=audio,
        preset=preset,
        sampleRate=sampleRate,
        tempoBpm=graph.tempoBpm,
        timeSigNum=graph.timeSigNum,
        timeSigDen=graph.timeSigDen,
        beatTimesSec=graph.beatTimesSec or None,
        pedals=graph.pedals or None,
    )
    beatSpans, beatRmsDb = _measureBeatSpansAndRms(
        audio, sampleRate, graph.beatTimesSec, graph.durationSec, graph.tempoBpm
    )
    cuts = _regimeCutBeats(graph.regimeBoundariesSec, graph.beatTimesSec, graph.tempoBpm, len(beatSpans))
    smoothBeatRmsDb = _smoothBeatRmsWave(beatRmsDb, cuts)
    isSoloTwoStaff = len(preset.instruments) == 2 and {i.id for i in preset.instruments} == {"piano_rh", "piano_lh"}
    shapedNotes = _shapeConnectedNoteVelocities(
        dynNotes,
        beatSpans,
        smoothBeatRmsDb,
        isSoloTwoStaff,
        stateTensor=stateTensor,
        nPresetInstruments=(1 if isSoloTwoStaff else len(preset.instruments)),
    )
    counts = {inst.id: 0 for inst in preset.instruments}
    for n in shapedNotes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    rawBeatTempos = [float(np.clip(60.0 / max(0.10, t1 - t0), 24.0, 260.0)) for t0, t1 in beatSpans]
    beatTemposBpm = _smoothConnectedBeatTempos(rawBeatTempos, cuts)
    isSoloMelodic = planFeatureRouting(preset).ensembleTier == "tier_1a_solo_melodic"
    baseFloorDb = _SOLO_MELODIC_REF_FLOOR_DB if isSoloMelodic else _ABSOLUTE_REF_FLOOR_DB
    isMultiEnsemble = (not isSoloTwoStaff) and len(preset.instruments) > 1
    unaSpans = _extractUnaCordaSpans(graph.pedals) if isSoloTwoStaff else None
    beatDynamics = (
        []
        if isMultiEnsemble
        else _computeHiddenBeatDynamics(
            audio, sampleRate, beatSpans, shapedNotes, cuts, baseFloorDb, unaCordaSpans=unaSpans,
        )
    )
    return graph.model_copy(
        update={
            "notes": shapedNotes,
            "notesPerInstrument": counts,
            "beatTemposBpm": beatTemposBpm,
            "beatDynamics": beatDynamics,
        }
    )
