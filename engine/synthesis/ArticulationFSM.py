from __future__ import annotations

import bisect
import math
from pathlib import Path

import numpy as np

from engine.calibration.VoiceAllocator import assignDuplicateTailVoices
from engine.conductor.ChordClusterSSOT import clusterNotesByOnset
from engine.conductor.RoutingPolicy import ArchetypePhysicsProfile, isPedaledInstrumentId, resolvePresetPhysics
from engine.Config import SynthesisConfig
from engine.Schema import ArticulationType, InstrumentationPreset, NoteEvent, PedalEvent, SlurActionType
from engine.structure.BarGridSSOT import localSpbAt
from engine.synthesis.NeuralArticulationPrior import (
    DEFAULT_ARTICULATION_PRIOR_MODEL_PATH,
    classBayesFactorLlr,
    extractClusterArticulationFeatures,
    predictArticulationAndSlurProbs,
)

_CHORD_CLUSTER_SEC: float = 0.042
_MIN_MEASURED_IOI_SEC: float = 0.045


def _isReleaseUnderSustain(cOnset: float, cDur: float, sustainSpans: list[tuple[float, float]]) -> bool:
    """
    Return True when an active causal `CC64` sustain pedal bridges the note's release `tRel`.
    Never treats releases occurring before pedal depression as pedaled; handles flutter pedals `< 0.05s`.
    """
    tRel = cOnset + cDur
    if not math.isfinite(tRel):
        return False
    for s0, e0 in sustainSpans:
        if s0 > tRel + 0.025:
            break
        upper = e0 if (e0 - s0) < 0.05 else (e0 - 0.02)
        if s0 <= tRel <= upper:
            return True
        if s0 <= cOnset + 0.10 and s0 <= tRel + 0.025 and e0 > tRel + 0.05:
            return True
    return False


def _rawDuration(n: NoteEvent) -> float:
    raw = float(n.rawDurationSec) if n.rawDurationSec is not None else float(n.durationSec)
    if not math.isfinite(raw) or raw < 0.0:
        raise ValueError(f"Non-finite or negative note duration: {raw!r}")
    return raw


def _rawVelocity(n: NoteEvent) -> int:
    return int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity)


def _isPedalSuppressedStaccato(
    cDur: float, cVel: int, ioi: float, effAccentVel: int, underSustain: bool
) -> bool:
    """Suppress spurious staccato on pedaled legatissimo unless sharp martellato or crisp detached attack."""
    if not underSustain or ioi < _MIN_MEASURED_IOI_SEC:
        return False
    isCrisp = (cDur <= 0.10 and cVel >= effAccentVel - 4) or (cDur <= 0.065 and cVel >= effAccentVel - 12)
    return not isCrisp


def _isAccentVelocity(
    cVel: int, prevVel: int | None, localMedVel: float | None, effAccentVel: int,
    deltaPrev: int, deltaMed: float, localMadVel: float | None = None,
) -> bool:
    if prevVel is None:
        return False
    if cVel >= effAccentVel:
        return cVel >= prevVel + deltaPrev or (localMedVel is not None and cVel >= localMedVel + deltaMed)
    if localMedVel is None or cVel < 55:
        return False
    scale = max(4.0, 1.4826 * float(localMadVel or 0.0))
    zScore = (float(cVel) - float(localMedVel)) / scale
    if zScore >= 2.6 and cVel >= localMedVel + deltaMed and cVel >= prevVel + max(10, deltaPrev - 4):
        return True
    return (
        cVel >= 80
        and zScore >= 2.0
        and cVel >= localMedVel + max(10.0, 0.75 * deltaMed)
        and cVel >= prevVel + max(12, deltaPrev - 2)
    )


def _staccatoKind(
    cDur: float, cVel: int, ratio: float, effAccentVel: int, secPerBeat: float, underSustain: bool
) -> ArticulationType:
    if (not underSustain) and cDur <= min(0.065, 0.16 * secPerBeat) and ratio <= 0.22 and cVel >= max(72, effAccentVel - 25):
        return "staccatissimo"
    return "staccato"


def _isCrossHandMelodicAccent(
    cVel: int, ioi: float | None, cDur: float, secPerBeat: float,
    crossRef: tuple[float, float, int, float] | None,
) -> bool:
    if crossRef is None or cVel < 55:
        return False
    medOther, madOther, countOther, pieceP85 = crossRef
    if countOther < 4 or cVel < pieceP85:
        return False
    if not ((ioi is None or ioi >= 0.65 * secPerBeat) or cDur >= 0.65 * secPerBeat):
        return False
    return float(cVel) >= medOther + max(22.0, 2.8 * madOther)


def _classifyMeasuredIoi(
    cDur: float, cVel: int, prevVel: int | None, ioi: float, effAccentVel: int, secPerBeat: float,
    cfg: SynthesisConfig, underSustain: bool = False, localMedVel: float | None = None,
    localMadVel: float | None = None, crossRef: tuple[float, float, int, float] | None = None,
    profile: ArchetypePhysicsProfile | None = None,
) -> ArticulationType:
    if cDur <= 1e-4:
        return "none"
    ratio = cDur / ioi
    stacMaxDur = max(0.26, 0.55 * secPerBeat)
    allowStac = True if profile is None else profile.allowStaccato
    allowLeg = True if profile is None else profile.allowLegatoSlur
    stacRatioCap = min(0.42 if profile is None else profile.staccatoRatioMax, cfg.staccatoRatioMax)
    legMin = cfg.legatoRatioMin if profile is None else min(profile.legatoRatioMin, cfg.legatoRatioMin)
    accDelta = 16 if profile is None else profile.accentVelDeltaMin
    crossAcc = _isCrossHandMelodicAccent(cVel, ioi, cDur, secPerBeat, crossRef)
    if allowStac and ratio <= stacRatioCap and cDur <= stacMaxDur and ioi >= _MIN_MEASURED_IOI_SEC:
        if crossAcc and underSustain:
            return "accent"
        if _isPedalSuppressedStaccato(cDur, cVel, ioi, effAccentVel, underSustain):
            return "none"
        return _staccatoKind(cDur, cVel, ratio, effAccentVel, secPerBeat, underSustain)
    if crossAcc or _isAccentVelocity(cVel, prevVel, localMedVel, effAccentVel, accDelta, float(accDelta - 2), localMadVel=localMadVel):
        return "accent"
    if allowLeg and legMin <= ratio <= cfg.legatoRatioMax and ioi >= _MIN_MEASURED_IOI_SEC:
        return "legato"
    if allowLeg and (not underSustain) and cfg.tenutoRatioMin <= ratio < legMin and ioi >= max(0.26, 0.45 * secPerBeat):
        return "tenuto"
    return "none"


def _classifyUnmeasuredIoi(
    cDur: float, cVel: int, prevVel: int | None, effAccentVel: int, secPerBeat: float,
    underSustain: bool = False, localMedVel: float | None = None, localMadVel: float | None = None,
    crossRef: tuple[float, float, int, float] | None = None,
    profile: ArchetypePhysicsProfile | None = None,
) -> ArticulationType:
    if cDur <= 1e-4:
        return "none"
    allowStac = True if profile is None else profile.allowStaccato
    accDelta = 16 if profile is None else profile.accentVelDeltaMin
    if _isCrossHandMelodicAccent(cVel, None, cDur, secPerBeat, crossRef) or _isAccentVelocity(
        cVel, prevVel, localMedVel, effAccentVel, accDelta + 2, float(accDelta), localMadVel=localMadVel
    ):
        return "accent"
    if allowStac and not underSustain and cDur <= min(0.14, 0.22 * secPerBeat):
        return _staccatoKind(cDur, cVel, 0.20, effAccentVel, secPerBeat, underSustain=False)
    return "none"


def _classifyClusterArticulation(
    cDur: float, cVel: int, prevVel: int | None, ioi: float | None, effAccentVel: int, secPerBeat: float,
    maxPhraseIoi: float, cfg: SynthesisConfig, underSustain: bool = False, localMedVel: float | None = None,
    localMadVel: float | None = None, crossRef: tuple[float, float, int, float] | None = None,
    profile: ArchetypePhysicsProfile | None = None,
) -> ArticulationType:
    accDelta = 16 if profile is None else profile.accentVelDeltaMin
    if ioi is not None and ioi < _MIN_MEASURED_IOI_SEC:
        if _isAccentVelocity(cVel, prevVel, localMedVel, effAccentVel, accDelta + 4, float(accDelta + 2), localMadVel=localMadVel):
            return "accent"
        return "none"
    if ioi is not None and 1e-4 < ioi <= maxPhraseIoi:
        return _classifyMeasuredIoi(
            cDur, cVel, prevVel, ioi, effAccentVel, secPerBeat, cfg,
            underSustain=underSustain, localMedVel=localMedVel, localMadVel=localMadVel,
            crossRef=crossRef, profile=profile,
        )
    return _classifyUnmeasuredIoi(
        cDur, cVel, prevVel, effAccentVel, secPerBeat,
        underSustain=underSustain, localMedVel=localMedVel, localMadVel=localMadVel,
        crossRef=crossRef, profile=profile,
    )


def _effectiveClusterDuration(
    cOnset: float,
    cDurRaw: float,
    hallPad: float,
    spans: list[tuple[float, float]],
) -> tuple[float, bool]:
    """Smoothly compensate unpedaled raw duration for hall reverb tail smear (no 0.12s cliff)."""
    underSustain = _isReleaseUnderSustain(cOnset, cDurRaw, spans) if spans else False
    if hallPad > 0.0 and not underSustain and cDurRaw > 0.08:
        ramp = min(1.0, (cDurRaw - 0.08) / 0.08)
        return max(0.035, cDurRaw - hallPad * ramp), False
    return cDurRaw, underSustain


def _leadIndex(grp: list[NoteEvent]) -> int:
    """Select cluster lead deterministically by highest pitch (immune to upward chord rolls)."""
    return max(range(len(grp)), key=lambda idx: (grp[idx].midiPitch, -grp[idx].onsetSec))


def _clusterRawOnsetAndDur(
    grp: list[NoteEvent],
    lead: NoteEvent,
    acousticOffByKey: dict[tuple[str, int, float], float] | None = None,
) -> tuple[float, float]:
    cOnset = min(float(x.onsetSec) for x in grp)
    def _noteDur(x: NoteEvent) -> float:
        if acousticOffByKey is not None:
            acOff = acousticOffByKey.get((x.instrumentId, int(x.midiPitch), round(float(x.onsetSec), 4)))
            if acOff is not None and math.isfinite(acOff) and acOff > float(x.onsetSec) + 1e-4:
                return max(1e-4, acOff - float(x.onsetSec))
        return _rawDuration(x)
    leadDur = _noteDur(lead)
    maxDur = max(_noteDur(x) for x in grp)
    cDurRaw = leadDur if (maxDur - leadDur >= 0.25 and leadDur <= 0.40 * maxDur) else maxDur
    return cOnset, cDurRaw


def _articulateCluster(
    grp: list[NoteEvent], leadIdx: int, cOnset: float, cDur: float, underSustain: bool,
    nxtOnset: float | None, prevVel: int | None, effAccentVel: int, secPerBeat: float, maxPhraseIoi: float,
    cfg: SynthesisConfig, localMedVel: float | None = None, localMadVel: float | None = None,
    crossRef: tuple[float, float, int, float] | None = None,
    profile: ArchetypePhysicsProfile | None = None,
) -> tuple[list[NoteEvent], int | None]:
    cVel = max(_rawVelocity(x) for x in grp)
    ioi = (nxtOnset - cOnset) if nxtOnset is not None else None
    articulation = _classifyClusterArticulation(
        cDur, cVel, prevVel, ioi, effAccentVel, secPerBeat, maxPhraseIoi, cfg,
        underSustain=underSustain, localMedVel=localMedVel, localMadVel=localMadVel,
        crossRef=crossRef, profile=profile,
    )
    outGrp: list[NoteEvent] = []
    for idxG, note in enumerate(grp):
        if note.ornamentId is not None or note.articulation not in ("none", ""):
            outGrp.append(note.model_copy())
        else:
            newArt: ArticulationType = articulation if idxG == leadIdx else "none"
            outGrp.append(note.model_copy(update={"articulation": newArt}))
    nextPrevVel: int | None = None if (ioi is None or ioi > maxPhraseIoi) else cVel
    return outGrp, nextPrevVel


def _medianOfSorted(vals: list[float]) -> float:
    mid = len(vals) // 2
    return vals[mid] if len(vals) % 2 == 1 else 0.5 * (vals[mid - 1] + vals[mid])


def _localVelocityStats(clusterVels: list[int], idx: int) -> tuple[float | None, float | None]:
    lo = max(0, idx - 4)
    hi = min(len(clusterVels), idx + 5)
    nbr = sorted(float(clusterVels[j]) for j in range(lo, hi) if j != idx)
    if not nbr:
        return None, None
    med = _medianOfSorted(nbr)
    devs = sorted(abs(v - med) for v in nbr)
    return med, _medianOfSorted(devs)


def _suppressIsolatedLegatoIslands(
    artClusters: list[list[NoteEvent]],
    origArts: list[list[str]],
    clusterOnsets: list[float],
    localSpbs: list[float],
) -> None:
    nCl = len(artClusters)
    isLeg = [any(n.articulation == "legato" for n in grp) for grp in artClusters]
    for i in range(nCl):
        if not isLeg[i]:
            continue
        prevLeg = i > 0 and isLeg[i - 1]
        nextLeg = (i + 1) < nCl and isLeg[i + 1]
        if prevLeg or nextLeg:
            continue
        ioiPrev = (clusterOnsets[i] - clusterOnsets[i - 1]) if i > 0 else 9.9
        ioiNext = (clusterOnsets[i + 1] - clusterOnsets[i]) if (i + 1) < nCl else 9.9
        if min(ioiPrev, ioiNext) < 0.45 * localSpbs[i]:
            artClusters[i] = [
                (n.model_copy(update={"articulation": "none"}) if (n.articulation == "legato" and oa in ("none", "")) else n)
                for n, oa in zip(artClusters[i], origArts[i])
            ]


def _extractClusterStats(clusters: list[list[NoteEvent]]) -> tuple[list[int], list[float], list[list[str]]]:
    vels = [max(_rawVelocity(x) for x in grp) for grp in clusters]
    onsets = [min(float(x.onsetSec) for x in grp) for grp in clusters]
    arts = [[n.articulation for n in grp] for grp in clusters]
    return vels, onsets, arts


def _buildOtherStaffVelIndex(
    voiced: list[NoteEvent],
) -> tuple[dict[str, tuple[list[float], list[int]]], float]:
    allVels = sorted(_rawVelocity(n) for n in voiced)
    p85 = float(allVels[int(0.85 * (len(allVels) - 1))]) if allVels else 85.0
    byPhys: dict[str, list[NoteEvent]] = {}
    for n in voiced:
        byPhys.setdefault(_physicalInstrumentKey(n.instrumentId), []).append(n)
    out: dict[str, tuple[list[float], list[int]]] = {}
    for pNotes in byPhys.values():
        insts = {n.instrumentId for n in pNotes}
        if len(insts) < 2:
            continue
        for iid in insts:
            others = sorted((float(n.onsetSec), _rawVelocity(n)) for n in pNotes if n.instrumentId != iid)
            out[iid] = ([t for t, _ in others], [v for _, v in others])
    return out, p85


def _crossHandVelocityRef(
    tSec: float, localSpb: float, otherIdx: tuple[list[float], list[int]] | None, pieceP85: float,
) -> tuple[float, float, int, float] | None:
    if otherIdx is None:
        return None
    ts, vs = otherIdx
    lo = bisect.bisect_left(ts, tSec - 1.5 * localSpb)
    hi = bisect.bisect_right(ts, tSec + 1.5 * localSpb)
    win = sorted(float(v) for v in vs[lo:hi])
    if len(win) < 4:
        return None
    med = _medianOfSorted(win)
    mad = _medianOfSorted(sorted(abs(v - med) for v in win))
    return med, mad, len(win), pieceP85


def _applyNeuralArticulationAndSlurs(
    artClusters: list[list[NoteEvent]],
    origArts: list[list[str]],
    clusterOnsets: list[float],
    clusterDurs: list[float],
    clusterPitches: list[float],
    clusterVels: list[int],
    clusterCards: list[int],
    clusterSustain: list[bool],
    localSpbs: list[float],
    profile: ArchetypePhysicsProfile | None,
    articulationPriorPath: Path | None,
) -> None:
    """Fuse E-H8 Articulation/Marcato/Slur-Phrase Dilated-TCN posteriors onto real concert streams (`N >= 8`)."""
    nCl = len(artClusters)
    if articulationPriorPath is None or nCl < 8:
        return
    onArr = np.asarray(clusterOnsets, dtype=np.float64)
    spbArr = np.asarray(localSpbs, dtype=np.float64)
    beatPhases = (onArr / np.maximum(0.15, spbArr)) % 1.0
    feats = extractClusterArticulationFeatures(
        onArr,
        np.asarray(clusterDurs, dtype=np.float64),
        np.asarray(clusterPitches, dtype=np.float64),
        np.asarray(clusterVels, dtype=np.float64),
        np.asarray(clusterCards, dtype=np.float64),
        np.asarray([1.0 if s else 0.0 for s in clusterSustain], dtype=np.float64),
        beatPhases,
        spbArr,
    )
    pred = predictArticulationAndSlurProbs(feats, modelPath=articulationPriorPath)
    if pred is None:
        return
    artProbs, slurProbs, w = pred
    allowStac = True if profile is None else profile.allowStaccato
    allowLeg = True if profile is None else profile.allowLegatoSlur

    # 1. Refine articulations + unlock MuseScore marcato (`strong_accent`) using calibrated posteriors + physical agreement
    for i in range(nCl):
        leadIdx = _leadIndex(artClusters[i])
        lead = artClusters[i][leadIdx]
        if lead.ornamentId is not None or origArts[i][leadIdx] not in ("none", ""):
            continue
        curArt = lead.articulation
        ioi = (clusterOnsets[i + 1] - clusterOnsets[i]) if (i + 1 < nCl) else None
        ratio = (clusterDurs[i] / ioi) if (ioi is not None and ioi >= _MIN_MEASURED_IOI_SEC) else 0.5
        newArt: ArticulationType = curArt
        if (
            curArt == "accent"
            and clusterVels[i] >= 112
            and float(artProbs[i, 5]) >= 0.25
            and classBayesFactorLlr(artProbs, i, 5, w.artLogPriors) > classBayesFactorLlr(artProbs, i, 4, w.artLogPriors)
        ):
            newArt = "strong_accent"
        elif i > 0 and curArt == "none" and float(artProbs[i, 4]) >= 0.45:
            locMed, _ = _localVelocityStats(clusterVels, i)
            if locMed is not None and clusterVels[i] >= locMed + 12.0 and clusterVels[i] >= clusterVels[i - 1] + 10:
                newArt = "accent"
        elif allowStac and not clusterSustain[i]:
            if curArt == "staccato" and float(artProbs[i, 2]) >= 0.35 and float(artProbs[i, 2]) > float(artProbs[i, 1]) and ratio <= 0.26:
                newArt = "staccatissimo"
            elif curArt == "none" and float(artProbs[i, 1]) >= 0.55 and ratio <= 0.52 and clusterDurs[i] <= 0.28:
                newArt = "staccato"
            elif curArt == "none" and float(artProbs[i, 3]) >= 0.35 and 0.66 <= ratio <= 0.96:
                newArt = "tenuto"
        if newArt != curArt:
            artClusters[i][leadIdx] = lead.model_copy(update={"articulation": newArt})

    # 2. Decode multi-note phrase slurs (`slurAction`: start / continue / stop) allowing accent/tenuto inside slurs
    if not allowLeg:
        return
    inSlur = False
    phraseStart = -1
    actions: list[SlurActionType] = ["none"] * nCl
    for i in range(nCl):
        lead = artClusters[i][_leadIndex(artClusters[i])]
        gapPrev = (clusterOnsets[i] - clusterOnsets[i - 1]) if i > 0 else 9.9
        if inSlur and (gapPrev > 1.8 * localSpbs[i] or lead.articulation == "staccatissimo"):
            if i - 1 > phraseStart:
                actions[i - 1] = "stop"
            else:
                actions[phraseStart] = "none"
            inSlur = False
        pInside = float(slurProbs[i, 1])
        pStart = float(slurProbs[i, 2])
        wantStart = pStart >= 0.38 and lead.articulation != "staccatissimo"
        wantInside = (pInside >= 0.52 or lead.articulation == "legato") and lead.articulation not in ("staccato", "staccatissimo")
        if wantStart:
            if inSlur:
                if i - 1 > phraseStart:
                    actions[i - 1] = "stop"
                else:
                    actions[phraseStart] = "none"
            actions[i] = "start"
            inSlur = True
            phraseStart = i
        elif inSlur:
            if wantInside:
                actions[i] = "continue"
            else:
                if i - 1 > phraseStart:
                    actions[i - 1] = "stop"
                else:
                    actions[phraseStart] = "none"
                inSlur = False
        elif wantInside and (i + 1 < nCl) and (clusterOnsets[i + 1] - clusterOnsets[i]) <= 1.5 * localSpbs[i]:
            actions[i] = "start"
            inSlur = True
            phraseStart = i
    if inSlur:
        if nCl - 1 > phraseStart:
            actions[nCl - 1] = "stop"
        else:
            actions[phraseStart] = "none"
    for i, act in enumerate(actions):
        if act != "none":
            leadIdx = _leadIndex(artClusters[i])
            artClusters[i][leadIdx] = artClusters[i][leadIdx].model_copy(update={"slurAction": act})


def _articulateStream(
    seq: list[NoteEvent], effAccentVel: int, secPerBeat: float, maxPhraseIoi: float, cfg: SynthesisConfig,
    hallRt60Sec: float = 0.0, sustainSpans: list[tuple[float, float]] | None = None,
    beatTimesSec: list[float] | None = None, otherStaffIdx: tuple[list[float], list[int]] | None = None,
    pieceP85: float = 80.0, beatsPerBar: int = 4,
    acousticOffByKey: dict[tuple[str, int, float], float] | None = None,
    profile: ArchetypePhysicsProfile | None = None,
    articulationPriorPath: Path | None = DEFAULT_ARTICULATION_PRIOR_MODEL_PATH,
) -> list[NoteEvent]:
    if not seq:
        return []
    ordered = sorted(seq, key=lambda x: (x.onsetSec, -x.midiPitch, -x.offsetSec))
    clusters = clusterNotesByOnset(ordered, windowSec=_CHORD_CLUSTER_SEC)
    clusterVels, clusterOnsets, origArts = _extractClusterStats(clusters)
    hallPad = min(0.085, 0.045 * max(0.0, float(hallRt60Sec) - 0.8)) if hallRt60Sec > 0.8 else 0.0
    spans = sustainSpans or []
    useLocalBeats = beatTimesSec is not None and len(beatTimesSec) >= 2
    bpbF = float(max(1, int(beatsPerBar)))
    prevVel: int | None = None
    artClusters: list[list[NoteEvent]] = []
    localSpbs: list[float] = []
    clusterDurs: list[float] = []
    clusterPitches: list[float] = []
    clusterCards: list[int] = []
    clusterSustain: list[bool] = []
    for i, grp in enumerate(clusters):
        nxtOnset = clusterOnsets[i + 1] if i + 1 < len(clusters) else None
        localSpb = localSpbAt(clusterOnsets[i], beatTimesSec, secPerBeat, minSpb=0.18, maxSpb=2.50, clamp=True)
        localSpbs.append(localSpb)
        locMaxIoi = (bpbF * localSpb) if useLocalBeats else maxPhraseIoi
        localMedVel, localMadVel = _localVelocityStats(clusterVels, i)
        crossRef = _crossHandVelocityRef(clusterOnsets[i], localSpb, otherStaffIdx, pieceP85)
        leadIdx = _leadIndex(grp)
        lead = grp[leadIdx]
        cOn, cDurRaw = _clusterRawOnsetAndDur(grp, lead, acousticOffByKey=acousticOffByKey)
        cDurEff, underSus = _effectiveClusterDuration(cOn, cDurRaw, hallPad, spans)
        clusterDurs.append(cDurEff)
        clusterPitches.append(float(lead.midiPitch))
        clusterCards.append(len(grp))
        clusterSustain.append(underSus)
        artGrp, prevVel = _articulateCluster(
            grp, leadIdx, cOn, cDurEff, underSus, nxtOnset, prevVel, effAccentVel, localSpb, locMaxIoi, cfg,
            localMedVel=localMedVel, localMadVel=localMadVel, crossRef=crossRef, profile=profile,
        )
        artClusters.append(artGrp)
    _suppressIsolatedLegatoIslands(artClusters, origArts, clusterOnsets, localSpbs)
    _applyNeuralArticulationAndSlurs(
        artClusters, origArts, clusterOnsets, clusterDurs, clusterPitches,
        clusterVels, clusterCards, clusterSustain, localSpbs, profile, articulationPriorPath,
    )
    return [n for grp in artClusters for n in grp]


def _physicalInstrumentKey(instrumentId: str) -> str:
    low = instrumentId.lower()
    for suf in ("_lh", "_rh"):
        if low.endswith(suf):
            return low[: -len(suf)]
    return low


def _calibrateVelocityThreshold(vels: list[int], cfg: SynthesisConfig, pct: float) -> int:
    s = sorted(vels)
    if len(s) >= 2 and (s[-1] - s[0]) < 16:
        return 128
    if len(s) >= 12:
        return max(cfg.accentVelocityMin, s[int(pct * (len(s) - 1))])
    return cfg.accentVelocityMin


def _perInstrumentAccentThresholds(voiced: list[NoteEvent], cfg: SynthesisConfig) -> dict[str, int]:
    """Calibrate per-staff accent threshold when staff has >= 12 notes (prevents loud RH blinding LH accents)."""
    velsByInst: dict[str, list[int]] = {}
    velsByPhys: dict[str, list[int]] = {}
    for n in voiced:
        v = _rawVelocity(n)
        velsByInst.setdefault(n.instrumentId, []).append(v)
        velsByPhys.setdefault(_physicalInstrumentKey(n.instrumentId), []).append(v)
    physThresholds = {k: _calibrateVelocityThreshold(v, cfg, 0.92) for k, v in velsByPhys.items()}
    return {
        instId: (
            _calibrateVelocityThreshold(vels, cfg, 0.88)
            if len(vels) >= 12
            else physThresholds[_physicalInstrumentKey(instId)]
        )
        for instId, vels in velsByInst.items()
    }


def _extractValidSustainSpans(pedals: list[PedalEvent] | None) -> list[tuple[float, float]]:
    spans: list[tuple[float, float]] = []
    for p in pedals or []:
        if str(p.pedalType).lower() != "sustain":
            continue
        s0 = float(p.startSec)
        e0 = float(p.endSec)
        if math.isfinite(s0) and math.isfinite(e0) and e0 > s0:
            spans.append((s0, e0))
    spans.sort(key=lambda x: (x[0], x[1]))
    return spans


def applyArticulationFsm(
    notes: list[NoteEvent],
    tempoBpm: float = 100.0,
    synthCfg: SynthesisConfig | None = None,
    hallRt60Sec: float = 0.0,
    pedals: list[PedalEvent] | None = None,
    beatTimesSec: list[float] | None = None,
    beatsPerBar: int = 4,
    acousticOffsetsSec: tuple[float, ...] | list[float] | None = None,
    preset: InstrumentationPreset | None = None,
    articulationPriorPath: Path | None = DEFAULT_ARTICULATION_PRIOR_MODEL_PATH,
) -> list[NoteEvent]:
    """Two-step Articulation & Voice Assignment FSM with continuous duty-ratio IOI >= 45ms and optional T5 acoustic offsets."""
    if not math.isfinite(tempoBpm) or tempoBpm <= 0.0:
        raise ValueError(f"tempoBpm must be finite and > 0, got {tempoBpm!r}")
    if not math.isfinite(hallRt60Sec) or hallRt60Sec < 0.0:
        raise ValueError(f"hallRt60Sec must be finite and >= 0, got {hallRt60Sec!r}")
    if not notes:
        return []

    cfg = synthCfg or SynthesisConfig()
    secPerBeat = 60.0 / max(20.0, float(tempoBpm))
    maxPhraseIoi = float(max(1, int(beatsPerBar))) * secPerBeat
    acousticOffByKey: dict[tuple[str, int, float], float] | None = None
    if acousticOffsetsSec is not None:
        if len(acousticOffsetsSec) != len(notes):
            raise ValueError(f"acousticOffsetsSec length ({len(acousticOffsetsSec)}) must match notes ({len(notes)})")
        acousticOffByKey = {}
        for n, acOff in zip(notes, acousticOffsetsSec):
            acVal = float(acOff)
            if not math.isfinite(acVal):
                raise ValueError(f"Non-finite acoustic offset: {acOff!r}")
            acousticOffByKey[(n.instrumentId, int(n.midiPitch), round(float(n.onsetSec), 4))] = acVal

    copied = [n.model_copy() for n in notes]
    voiced = assignDuplicateTailVoices(
        copied, tempoBpm=tempoBpm,
        beatTimesSec=beatTimesSec, beatsPerBar=beatsPerBar,
    )
    accentByInst = _perInstrumentAccentThresholds(voiced, cfg)
    otherStaffIdxByInst, pieceP85 = _buildOtherStaffVelIndex(voiced)
    sustainSpans = _extractValidSustainSpans(pedals)

    streams: dict[tuple[str, int], list[NoteEvent]] = {}
    for n in voiced:
        streams.setdefault((n.instrumentId, n.voice), []).append(n)

    physicsByInst = resolvePresetPhysics(preset)
    result: list[NoteEvent] = []
    for (instId, _), seq in streams.items():
        instSpans = sustainSpans if isPedaledInstrumentId(instId) else []
        result.extend(
            _articulateStream(
                seq, accentByInst.get(instId, cfg.accentVelocityMin), secPerBeat, maxPhraseIoi, cfg,
                hallRt60Sec=float(hallRt60Sec), sustainSpans=instSpans, beatTimesSec=beatTimesSec,
                otherStaffIdx=otherStaffIdxByInst.get(instId), pieceP85=pieceP85,
                beatsPerBar=beatsPerBar, acousticOffByKey=acousticOffByKey,
                profile=physicsByInst.get(instId),
                articulationPriorPath=articulationPriorPath,
            )
        )

    result.sort(key=lambda n: (n.onsetSec, n.instrumentId, n.voice, -n.midiPitch, -n.offsetSec))
    return result
