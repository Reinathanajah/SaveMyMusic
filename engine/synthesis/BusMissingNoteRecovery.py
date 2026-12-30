from __future__ import annotations

import math
from typing import Any

import numpy as np

from engine.Config import CQTConfig
from engine.coupled.DomainFusionContract import _estimateNotesSplitMidpoint
from engine.Schema import InstrumentationPreset, NoteEvent
from engine.synthesis.BusModels import _InnerSolveResult, resolveInstrumentPitchBounds
from engine.synthesis.BusPhysics import _midiToCqtBin


def _secToFrames(sec: float, fsec: float, minFrames: int = 1) -> int:
    if not math.isfinite(fsec) or fsec <= 0.0:
        raise ValueError(f"Frame duration fsec must be positive and finite, got {fsec!r}")
    return max(minFrames, int(round(sec / fsec)))


def _instrumentPitchBounds(instrumentId: str, preset: InstrumentationPreset | None) -> tuple[int, int]:
    return resolveInstrumentPitchBounds(instrumentId, preset, rejectUnknownWithPreset=True)


def _computePitchHarmonicComb(
    vSlice: np.ndarray,
    midiPitch: int,
    cqtCfg: CQTConfig,
) -> float:
    """Measure Nyquist-normalized H1+H2+H3 harmonic-comb ratio `[0, 1]` on a `[F, T]` CQT slice."""
    F, T = vSlice.shape
    if T == 0 or F == 0:
        return 0.0
    if not np.all(np.isfinite(vSlice)):
        return 0.0
    prof = np.mean(vSlice, axis=1)
    peak = float(np.max(prof))
    if not math.isfinite(peak) or peak < 1e-8:
        return 0.0
    nyquistHz = 0.5 * float(cqtCfg.sampleRate)
    f0Hz = 440.0 * (2.0 ** ((float(midiPitch) - 69.0) / 12.0))
    b0 = _midiToCqtBin(midiPitch, cqtCfg)
    halfOct = max(6, int(round(0.5 * float(cqtCfg.binsPerOctave))))
    score, wTot = 0.0, 0.0
    for hIdx, hW in ((1, 0.55), (2, 0.30), (3, 0.15)):
        if float(hIdx) * f0Hz > nyquistHz:
            continue
        hb = int(round(b0 + float(cqtCfg.binsPerOctave) * math.log2(hIdx)))
        if 0 <= hb < F:
            hEnergy = float(np.max(prof[max(0, hb - 1) : min(F, hb + 2)]))
            regPeak = float(np.max(prof[max(0, hb - halfOct) : min(F, hb + halfOct + 1)]))
            ratio = (hEnergy / (regPeak + 1e-9)) if hEnergy >= 0.03 * peak else (hEnergy / (peak + 1e-9))
            score += hW * min(1.0, ratio)
            wTot += hW
    if wTot <= 1e-6:
        return 0.0
    return float(np.clip(score / wTot, 0.0, 1.0))


def _passesEnergyJumpGate(
    obsExtNorm: np.ndarray, eIdx: int, preWin: int, fluxT: float, addFluxMin: float,
) -> bool:
    if not (preWin <= eIdx < len(obsExtNorm)):
        return True
    preSlice = obsExtNorm[max(0, eIdx - preWin) : eIdx]
    postSlice = obsExtNorm[eIdx : min(len(obsExtNorm), eIdx + preWin + 1)]
    if len(preSlice) == 0 or len(postSlice) == 0:
        return True
    preMin = float(np.min(preSlice)) + 1e-9
    preRef = float(obsExtNorm[eIdx - preWin]) + 1e-9
    postPk = float(np.max(postSlice))
    minJump = 0.98 if fluxT >= max(addFluxMin, 0.35) else 1.02
    return postPk >= minJump * preMin and postPk >= 0.85 * preRef


def _framePassesOnsetGate(
    ctx: Any,
    t: int,
    barFlux: np.ndarray,
    obsBarFrameNorm: np.ndarray,
    obsExtNorm: np.ndarray,
    prePad: int,
    obsEnergyFloor: float,
) -> bool:
    fluxT = float(barFlux[t])
    if not math.isfinite(fluxT) or fluxT < float(ctx.config.addFluxMin):
        return False
    leftFlux = float(barFlux[t - 1]) if t > 0 else 0.0
    rightFlux = float(barFlux[t + 1]) if (t + 1) < len(barFlux) else 0.0
    if not (fluxT >= leftFlux and fluxT >= rightFlux):
        return False
    bgHalf = _secToFrames(0.070, float(ctx.fsec), 2)
    bgFlux = float(np.median(barFlux[max(0, t - bgHalf) : min(ctx.tBar, t + bgHalf + 1)])) + 1e-4
    if fluxT / bgFlux < float(ctx.config.addFluxPeakRatioMin):
        return False
    preWin = _secToFrames(0.035, float(ctx.fsec), 1)
    if not _passesEnergyJumpGate(obsExtNorm, prePad + t, preWin, fluxT, float(ctx.config.addFluxMin)):
        return False
    obsT = float(obsBarFrameNorm[t])
    return math.isfinite(obsT) and obsT >= obsEnergyFloor


def _findMissingOnsetFrames(
    ctx: Any,
    barFlux: np.ndarray,
    obsBarFrameNorm: np.ndarray,
    obsExtNorm: np.ndarray,
    prePad: int,
    obsEnergyFloor: float,
    resFrameNorm: np.ndarray,
) -> list[tuple[float, int]]:
    candFrames: list[tuple[float, int]] = []
    for t in range(0, ctx.tBar):
        if not _framePassesOnsetGate(ctx, t, barFlux, obsBarFrameNorm, obsExtNorm, prePad, obsEnergyFloor):
            continue
        relRes = float(resFrameNorm[t]) / (float(obsBarFrameNorm[t]) + 1e-9)
        if math.isfinite(relRes) and relRes >= 0.28:
            candFrames.append(((relRes * relRes) * math.sqrt(max(1e-6, float(barFlux[t]))), t))
    candFrames.sort(reverse=True)
    nmsMin = _secToFrames(0.055, float(ctx.fsec), 3)
    maxNms = max(3, int(ctx.config.maxAddsPerBar))
    nmsFrames: list[tuple[float, int]] = []
    for scF, tF in candFrames:
        if all(abs(tF - prevT) >= nmsMin for _, prevT in nmsFrames):
            nmsFrames.append((scF, tF))
        if len(nmsFrames) >= maxNms:
            break
    return nmsFrames


def _hasReverbOrSympatheticBlock(
    notes: list[NoteEvent], recentPrevNotes: list[NoteEvent], rt60GuardSec: float,
    rProfNorm: float, colScore: float, pCand: int, onsetSec: float, obsJump: float, fluxVal: float,
) -> bool:
    inPrevReverb = any(
        (m.midiPitch == pCand or (pCand - m.midiPitch) in (12, 19, 24))
        and 0.0 < (onsetSec - m.offsetSec) <= rt60GuardSec
        for m in recentPrevNotes
    )
    if inPrevReverb and (obsJump < 1.45 or fluxVal < 0.45):
        return True
    isSympathetic = any(
        (pCand - m.midiPitch) in (12, 19, 24) and (m.onsetSec - 0.05) <= onsetSec <= (m.offsetSec + 0.60)
        for m in notes
    )
    return isSympathetic and colScore < 0.38 * rProfNorm


def _isBlockedByExistingOrReverb(
    notes: list[NoteEvent],
    recentPrevNotes: list[NoteEvent],
    rt60GuardSec: float,
    rProfNorm: float,
    colScore: float,
    pCand: int,
    onsetSec: float,
    obsJump: float,
    fluxVal: float,
    instId: str | None = None,
    preset: InstrumentationPreset | None = None,
) -> bool:
    loMidi, hiMidi = _instrumentPitchBounds(instId, preset) if instId is not None else (21, 108)
    if not (loMidi <= pCand <= hiMidi):
        return True
    if any(
        m.midiPitch == pCand
        and (instId is None or m.instrumentId == instId)
        and abs(m.onsetSec - onsetSec) <= 0.075
        for m in notes
    ):
        return True
    return _hasReverbOrSympatheticBlock(
        notes, recentPrevNotes, rt60GuardSec, rProfNorm, colScore, pCand, onsetSec, obsJump, fluxVal
    )


def _estimateMissingNoteDurationFrames(ctx: Any, rPos: np.ndarray, pCand: int, tPk: int) -> int:
    remFrames = max(1, ctx.tBar - tPk)
    minDurFrames = min(remFrames, _secToFrames(0.046, float(ctx.fsec), 2))
    bP = int(np.clip(_midiToCqtBin(pCand, ctx.cqtCfg), 0, ctx.F - 1))
    pitchEnv = np.max(rPos[max(0, bP - 1) : min(ctx.F, bP + 2), tPk:], axis=0)
    if len(pitchEnv) == 0:
        return min(remFrames, _secToFrames(0.18, float(ctx.fsec), 2))
    atkWin = min(len(pitchEnv), _secToFrames(0.046, float(ctx.fsec), 2))
    pkOff = int(np.argmax(pitchEnv[:atkWin]))
    pkE = float(pitchEnv[pkOff])
    if not math.isfinite(pkE) or pkE <= 1e-8:
        return min(remFrames, _secToFrames(0.18, float(ctx.fsec), 2))
    below = np.where(pitchEnv[pkOff:] < 0.28 * pkE)[0]
    if len(below) > 0:
        return min(remFrames, max(minDurFrames, pkOff + int(below[0]) + 1))
    return min(remFrames, _secToFrames(0.45, float(ctx.fsec), minDurFrames))


def _resolveCandidateInstrument(
    instId: str,
    pCand: int,
    pitchToTpl: dict[int, tuple[str, int]],
    preset: InstrumentationPreset | None,
) -> str:
    """Keep winning orchestral `instId`; only apply RH/LH hand split for solo piano."""
    if instId in ("piano_rh", "piano_lh"):
        return pitchToTpl.get(pCand, (instId, 0))[0]
    if preset is not None:
        lo, hi = _instrumentPitchBounds(instId, preset)
        if lo <= pCand <= hi:
            return instId
    return instId


def _estimateRecoveredVelocity(ctx: Any, notes: list[NoteEvent], rProfNorm: float) -> int:
    obsBarPeak = float(np.max(np.linalg.norm(ctx.weights[:, None] * ctx.vObsBar, axis=0))) if ctx.tBar > 0 else 0.0
    if obsBarPeak > 1e-6 and rProfNorm > 1e-6:
        return int(np.clip(round(48.0 + 58.0 * min(1.0, rProfNorm / obsBarPeak)), 40, 114))
    return int(np.clip(int(np.median([m.velocity for m in notes])) if notes else 80, 48, 108))


def _buildMissingNoteCandidate(
    ctx: Any,
    notes: list[NoteEvent],
    recentPrevNotes: list[NoteEvent],
    rt60GuardSec: float,
    rPos: np.ndarray,
    rProfNorm: float,
    colScore: float,
    instId: str,
    pCand: int,
    pitchToTpl: dict[int, tuple[str, int]],
    tPk: int,
    onsetSec: float,
    obsJump: float,
    fluxVal: float,
) -> tuple[NoteEvent, int] | None:
    if not (math.isfinite(rProfNorm) and math.isfinite(colScore) and math.isfinite(obsJump) and math.isfinite(fluxVal)):
        return None
    preset = getattr(ctx, "preset", None)
    targetInst = _resolveCandidateInstrument(instId, pCand, pitchToTpl, preset)
    if _isBlockedByExistingOrReverb(
        notes, recentPrevNotes, rt60GuardSec, rProfNorm, colScore, pCand, onsetSec, obsJump, fluxVal,
        instId=targetInst, preset=preset,
    ):
        return None
    durFrames = _estimateMissingNoteDurationFrames(ctx, rPos, pCand, tPk)
    tEndLoc = min(ctx.tBar, tPk + durFrames)
    coh = float(ctx.hotDb.pitchPhaseCoherence(pCand, ctx.barF0Global + tPk, ctx.barF0Global + tEndLoc))
    if not math.isfinite(coh) or coh < float(ctx.config.addPolarCohMin):
        return None
    if _computePitchHarmonicComb(rPos[:, tPk:tEndLoc], pCand, ctx.cqtCfg) < 0.25:
        return None
    maxEnd = (ctx.barEndSec + 0.25) if tPk >= ctx.tBar - 2 else ctx.barEndSec
    offsetSec = round(min(maxEnd, onsetSec + max(0.08, durFrames * float(ctx.fsec))), 4)
    if offsetSec <= onsetSec + 0.03:
        return None
    ampVel = _estimateRecoveredVelocity(ctx, notes, rProfNorm)
    cohUnit = max(0.0, min(1.0, coh))
    note = NoteEvent(
        instrumentId=targetInst, midiPitch=pCand, onsetSec=onsetSec, offsetSec=offsetSec,
        velocity=ampVel, rawVelocity=ampVel, rawDurationSec=round(offsetSec - onsetSec, 4),
        confidence=round(min(0.95, 0.50 + 0.45 * cohUnit), 4), source="hybrid_verified",
    )
    return note, tEndLoc


def _tryAcceptMissingNote(
    ctx: Any,
    notes: list[NoteEvent],
    cur: _InnerSolveResult,
    newNote: NoteEvent,
    tPk: int,
    tEndLoc: int,
) -> tuple[list[NoteEvent], _InnerSolveResult] | None:
    candList = sorted(
        notes + [newNote],
        key=lambda m: (float(m.onsetSec), int(m.midiPitch), m.instrumentId, int(m.voice)),
    )
    trial = ctx.evalCandidate(candList)
    busDrop = cur.finalResidual - trial.finalResidual
    nomDrop = cur.nominalResidual - trial.nominalResidual
    if not (math.isfinite(busDrop) and math.isfinite(nomDrop)) or busDrop <= 0.0:
        return None
    strongBarAdd = busDrop >= float(ctx.config.addBusDropMin) and nomDrop >= float(ctx.config.addNominalDropMin)
    strongLocalAdd = False
    if not strongBarAdd and busDrop >= 0.0025 and nomDrop >= 0.0015:
        trialMat = ctx.ensureMaterialized(trial)
        locDrop = ctx.localWindowResidual(cur.vHatUnweighted, tPk, tEndLoc) - ctx.localWindowResidual(
            trialMat.vHatUnweighted, tPk, tEndLoc
        )
        if math.isfinite(locDrop) and locDrop >= 0.14:
            strongLocalAdd = True
            trial = trialMat
    if strongBarAdd or strongLocalAdd:
        return candList, ctx.ensureMaterialized(trial)
    return None


def _buildPitchToTplMap(keysMf: list[tuple[str, int]], splitPitch: float = 60.0) -> dict[int, tuple[str, int]]:
    pitchToTpl: dict[int, tuple[str, int]] = {}
    for colI, (instId, pM) in enumerate(keysMf):
        if instId not in ("piano_rh", "piano_lh"):
            continue
        if pM not in pitchToTpl or (float(pM) < splitPitch and instId == "piano_lh") or (float(pM) >= splitPitch and instId == "piano_rh"):
            pitchToTpl[pM] = (instId, colI)
    return pitchToTpl


def _buildMultiDynamicTemplateBank(ctx: Any, wCol: np.ndarray) -> tuple[list[tuple[str, int]], np.ndarray, np.ndarray]:
    """Stack all available dynamic layers (`pp/mf/ff`) so soft/bright missing notes match their true timbre."""
    allKeys: list[tuple[str, int]] = []
    wMats: list[np.ndarray] = []
    scale = wCol * ctx.gainCurve[:, None]
    layers = getattr(ctx.multiBasis, "layers", None) or {}
    if layers:
        for _, (wS, keysL, _, _) in layers.items():
            if len(keysL) > 0 and wS.shape[1] == len(keysL):
                allKeys.extend(keysL)
                wMats.append(scale * wS)
    if not wMats:
        wSMf, keysMf, _, _ = ctx.multiBasis.primaryLayer
        return list(keysMf), scale * wSMf, np.sqrt(np.maximum(1e-10, np.sum((scale * wSMf) ** 2, axis=0)))
    wAll = np.concatenate(wMats, axis=1)
    return allKeys, wAll, np.sqrt(np.maximum(1e-10, np.sum(wAll * wAll, axis=0)))


def _prepareAddSearchArrays(ctx: Any, splitPitch: float = 60.0):
    fluxAll = np.asarray(ctx.hotDb.transientFlux, dtype=np.float64)
    fluxPos = fluxAll[np.isfinite(fluxAll) & (fluxAll > 0.0)]
    globalFluxRef = max(
        1e-6,
        float(np.percentile(fluxPos, 98)) if len(fluxPos) > 0 else 1.0,
        0.35 * (float(np.max(fluxPos)) if len(fluxPos) > 0 else 1.0),
    )
    fEnd = min(len(fluxAll), ctx.barF0Global + ctx.tBar)
    barFluxRaw = fluxAll[min(len(fluxAll), ctx.barF0Global) : fEnd]
    if len(barFluxRaw) < ctx.tBar:
        barFluxRaw = np.pad(barFluxRaw, (0, ctx.tBar - len(barFluxRaw)), mode="constant")
    barPos = barFluxRaw[np.isfinite(barFluxRaw) & (barFluxRaw > 0.0)]
    localFluxRef = float(np.max(barPos)) if len(barPos) > 0 else globalFluxRef
    fluxRef = max(1e-6, min(globalFluxRef, max(localFluxRef, 0.005 * globalFluxRef)))
    barFlux = barFluxRaw / fluxRef

    wCol = ctx.weights[:, None]
    obsBarNorm = np.linalg.norm(wCol * ctx.vObsBar, axis=0)
    prePadFrames = _secToFrames(0.070, float(ctx.fsec), 2)
    nTotFrames = ctx.hotDb.vCqt.shape[1]
    preG0 = max(0, min(nTotFrames, ctx.barF0Global - prePadFrames))
    extEnd = min(nTotFrames, ctx.barF0Global + ctx.tBar)
    obsExtNorm = (
        np.linalg.norm(wCol * ctx.hotDb.vCqt[:, preG0:extEnd], axis=0)
        if extEnd > preG0
        else np.zeros(0, dtype=np.float64)
    )
    obsSubRaw = np.linalg.norm(wCol * ctx.hotDb.vCqt[:, ::8], axis=0) if nTotFrames > 0 else np.zeros(0)
    obsSub = obsSubRaw[np.isfinite(obsSubRaw)]
    globalMax = float(np.max(obsSub)) if len(obsSub) > 0 else 0.0
    globalFloor = max(
        0.16 * ((float(np.percentile(obsSub, 85)) if len(obsSub) else 0.0) + 1e-9),
        0.12 * (globalMax + 1e-9),
    )
    obsBarFinite = obsBarNorm[np.isfinite(obsBarNorm)]
    localP85 = float(np.percentile(obsBarFinite, 85)) if len(obsBarFinite) > 0 else 0.0
    noiseFloor = 0.005 * max(globalMax, 1e-9)
    obsFloor = max(noiseFloor, min(globalFloor, max(0.20 * localP85, noiseFloor)))

    keysAll, wW, wWSqrt = _buildMultiDynamicTemplateBank(ctx, wCol)
    pitchToTpl = _buildPitchToTplMap(keysAll, splitPitch=splitPitch)
    return barFlux, wCol, obsBarNorm, obsExtNorm, ctx.barF0Global - preG0, obsFloor, keysAll, pitchToTpl, wW, wWSqrt


def _prioritizedCandidateCols(ctx: Any, scores: np.ndarray, keysMf: list[tuple[str, int]]) -> list[int]:
    baseTop = [int(c) for c in np.argsort(scores)[::-1][: max(3, min(8, len(keysMf)))]]
    probes = getattr(ctx, "dnaSiblingProbes", None) or ()
    hintPitches = {int(p) for pr in probes if isinstance(pr, dict) for p in pr.get("missingPitchesHint", ())}
    if not hintPitches:
        return baseTop
    hintCols = sorted((i for i, (_, pM) in enumerate(keysMf) if int(pM) in hintPitches), key=lambda i: float(scores[i]), reverse=True)
    return hintCols[:4] + baseTop


def _tryAddAtFrame(
    ctx: Any,
    notes: list[NoteEvent],
    cur: _InnerSolveResult,
    tPk: int,
    rPos: np.ndarray,
    rPosW: np.ndarray,
    barFlux: np.ndarray,
    obsExtNorm: np.ndarray,
    prePad: int,
    keysMf: list[tuple[str, int]],
    pitchToTpl: dict[int, tuple[str, int]],
    wW: np.ndarray,
    wWSqrt: np.ndarray,
    recentPrevNotes: list[NoteEvent],
    rt60GuardSec: float,
    addTrials: int,
    maxTrials: int = 6,
) -> tuple[list[NoteEvent], _InnerSolveResult, int, bool]:
    tWinEnd = min(ctx.tBar, tPk + _secToFrames(0.16, float(ctx.fsec), 4))
    rProf = np.mean(rPosW[:, tPk:tWinEnd], axis=1)
    rProfNorm = float(np.linalg.norm(rProf))
    scores = (wW.T @ rProf) / wWSqrt
    onsetSec = round(ctx.barStartSec + tPk * float(ctx.fsec), 4)
    eIdxPk = prePad + tPk
    jumpWin = _secToFrames(0.046, float(ctx.fsec), 2)
    obsJump = 2.0
    if 0 < eIdxPk < len(obsExtNorm):
        preSl = obsExtNorm[max(0, eIdxPk - jumpWin) : eIdxPk]
        if len(preSl) > 0:
            obsJump = float(obsExtNorm[eIdxPk]) / (float(np.min(preSl)) + 1e-9)
    triedKeys: set[tuple[str, int]] = set()
    for colI in _prioritizedCandidateCols(ctx, scores, keysMf):
        if addTrials >= maxTrials:
            break
        instId, pCand = keysMf[int(colI)]
        candKey = (instId, int(pCand))
        if candKey in triedKeys:
            continue
        triedKeys.add(candKey)
        built = _buildMissingNoteCandidate(
            ctx, notes, recentPrevNotes, rt60GuardSec, rPos, rProfNorm,
            float(scores[colI]), instId, pCand, pitchToTpl, tPk, onsetSec, obsJump, float(barFlux[tPk]),
        )
        if built is None:
            continue
        newNote, tEndLoc = built
        addTrials += 1
        accepted = _tryAcceptMissingNote(ctx, notes, cur, newNote, tPk, tEndLoc)
        if accepted is not None:
            return accepted[0], accepted[1], addTrials, True
    return notes, cur, addTrials, False


def _stage3MissingNoteRecovery(
    ctx: Any,
    notes: list[NoteEvent],
    cur: _InnerSolveResult,
    prevBarNotes: list[NoteEvent] | None,
) -> tuple[list[NoteEvent], _InnerSolveResult, int]:
    """Stage 3: Anti-reverb missing-note recovery (transient + polar gated)."""
    maxAdds = int(ctx.config.maxAddsPerBar)
    if maxAdds <= 0 or ctx.tBar < 6:
        return notes, cur, 0
    cur = ctx.ensureMaterialized(cur)
    splitPitch = _estimateNotesSplitMidpoint(notes) or 60.0
    barFlux, wCol, obsBarNorm, obsExtNorm, prePad, obsFloor, keysMf, pitchToTpl, wW, wWSqrt = (
        _prepareAddSearchArrays(ctx, splitPitch=splitPitch)
    )
    if len(keysMf) == 0:
        return notes, cur, 0
    recentPrevNotes = list(prevBarNotes or [])
    rt60GuardSec = max(0.80, 0.90 * float(ctx.hallProfile.rt60Sec))
    maxTrials = max(3, maxAdds * 2)
    addTrials, nAdded = 0, 0
    for _ in range(maxAdds):
        if addTrials >= maxTrials or cur.finalResidual < float(ctx.config.dirtyBarThreshold) * 0.75:
            break
        cur = ctx.ensureMaterialized(cur)
        rPos = np.maximum(0.0, ctx.vObsBar - cur.vHatUnweighted)
        rPosW = wCol * rPos
        nmsFrames = _findMissingOnsetFrames(
            ctx, barFlux, obsBarNorm, obsExtNorm, prePad, obsFloor, np.linalg.norm(rPosW, axis=0)
        )
        if not nmsFrames:
            break
        addedThisRound = False
        for _, tPk in nmsFrames:
            if addTrials >= maxTrials:
                break
            notes, cur, addTrials, addedThisRound = _tryAddAtFrame(
                ctx, notes, cur, tPk, rPos, rPosW, barFlux, obsExtNorm, prePad,
                keysMf, pitchToTpl, wW, wWSqrt, recentPrevNotes, rt60GuardSec, addTrials, maxTrials=maxTrials,
            )
            if addedThisRound:
                nAdded += 1
                break
        if not addedThisRound:
            break
    return notes, cur, nAdded
