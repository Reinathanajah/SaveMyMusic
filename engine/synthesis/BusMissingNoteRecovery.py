from __future__ import annotations

import math

import numpy as np

from engine.Schema import NoteEvent
from engine.synthesis.BusModels import _InnerSolveResult
from engine.synthesis.BusPhysics import _midiToCqtBin


def _computePitchHarmonicComb(
    vSlice: np.ndarray,
    midiPitch: int,
    cqtCfg,
) -> float:
    """Measure calibrated H1+H2+H3 harmonic-comb energy ratio `[0, 1]` on a CQT slice."""
    F, T = vSlice.shape
    if T == 0:
        return 0.0
    prof = np.mean(vSlice, axis=1)
    peak = float(np.max(prof))
    if peak < 1e-8:
        return 0.0
    b0 = _midiToCqtBin(midiPitch, cqtCfg)
    score = 0.0
    wTot = 0.0
    for hIdx, hW in ((1, 0.55), (2, 0.30), (3, 0.15)):
        hb = int(round(b0 + cqtCfg.binsPerOctave * math.log2(hIdx)))
        if 0 <= hb < F:
            lo = max(0, hb - 1)
            hi = min(F, hb + 2)
            score += hW * (float(np.max(prof[lo:hi])) / (peak + 1e-9))
            wTot += hW
    return float(np.clip(score / max(1e-6, wTot), 0.0, 1.0))


def _findMissingOnsetFrames(
    ctx,
    barFlux: np.ndarray,
    obsBarFrameNorm: np.ndarray,
    obsExtNorm: np.ndarray,
    prePad: int,
    obsEnergyFloor: float,
    resFrameNorm: np.ndarray,
) -> list[tuple[float, int]]:
    candFrames: list[tuple[float, int]] = []
    for t in range(1, ctx.tBar - 2):
        if not _framePassesOnsetGate(ctx, t, barFlux, obsBarFrameNorm, obsExtNorm, prePad, obsEnergyFloor):
            continue
        relRes = float(resFrameNorm[t]) / (float(obsBarFrameNorm[t]) + 1e-9)
        if relRes >= 0.28:
            candFrames.append(((relRes * relRes) * math.sqrt(max(1e-6, float(barFlux[t]))), t))
    candFrames.sort(reverse=True)
    nmsFrames: list[tuple[float, int]] = []
    for scF, tF in candFrames:
        if all(abs(tF - prevT) >= 8 for _, prevT in nmsFrames):
            nmsFrames.append((scF, tF))
        if len(nmsFrames) >= 3:
            break
    return nmsFrames


def _framePassesOnsetGate(
    ctx,
    t: int,
    barFlux: np.ndarray,
    obsBarFrameNorm: np.ndarray,
    obsExtNorm: np.ndarray,
    prePad: int,
    obsEnergyFloor: float,
) -> bool:
    if barFlux[t] < float(ctx.config.addFluxMin):
        return False
    if not (barFlux[t] >= barFlux[t - 1] and barFlux[t] >= barFlux[t + 1]):
        return False
    bgFlux = float(np.median(barFlux[max(0, t - 6) : min(ctx.tBar, t + 7)])) + 1e-4
    if float(barFlux[t]) / bgFlux < float(ctx.config.addFluxPeakRatioMin):
        return False
    eIdx = prePad + t
    if eIdx >= 3:
        preMin = float(np.min(obsExtNorm[max(0, eIdx - 3) : eIdx + 1])) + 1e-9
        preRef = float(obsExtNorm[eIdx - 3]) + 1e-9
        postPk = float(np.max(obsExtNorm[eIdx : min(len(obsExtNorm), eIdx + 4)]))
        if postPk < 1.09 * preMin or postPk < 0.94 * preRef:
            return False
    return obsBarFrameNorm[t] >= obsEnergyFloor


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
) -> bool:
    if not (21 <= pCand <= 108):
        return True
    if any(m.midiPitch == pCand and abs(m.onsetSec - onsetSec) <= 0.095 for m in notes):
        return True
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
    return isSympathetic and colScore < 0.55 * rProfNorm


def _estimateMissingNoteDurationFrames(ctx, rPos: np.ndarray, pCand: int, tPk: int) -> int:
    bP = int(np.clip(_midiToCqtBin(pCand, ctx.cqtCfg), 0, ctx.F - 1))
    pitchEnv = np.max(rPos[max(0, bP - 1) : min(ctx.F, bP + 2), tPk:], axis=0)
    pkE = float(np.max(pitchEnv[: min(4, len(pitchEnv))])) if len(pitchEnv) else 0.0
    if pkE <= 1e-8:
        return max(4, int(round(0.18 / ctx.fsec)))
    below = np.where(pitchEnv < 0.28 * pkE)[0]
    if len(below) > 0:
        return max(4, min(ctx.tBar - tPk, int(below[0]) + 1))
    return min(ctx.tBar - tPk, max(4, int(round(0.45 / ctx.fsec))))


def _buildMissingNoteCandidate(
    ctx,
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
    if _isBlockedByExistingOrReverb(
        notes, recentPrevNotes, rt60GuardSec, rProfNorm, colScore, pCand, onsetSec, obsJump, fluxVal
    ):
        return None
    durFrames = _estimateMissingNoteDurationFrames(ctx, rPos, pCand, tPk)
    tEndLoc = min(ctx.tBar, tPk + durFrames)
    coh = ctx.hotDb.pitchPhaseCoherence(pCand, ctx.barF0Global + tPk, ctx.barF0Global + tEndLoc)
    if coh < float(ctx.config.addPolarCohMin):
        return None
    if _computePitchHarmonicComb(ctx.vObsBar[:, tPk:tEndLoc], pCand, ctx.cqtCfg) < 0.25:
        return None
    offsetSec = round(min(ctx.barEndSec, onsetSec + max(0.08, durFrames * ctx.fsec)), 4)
    if offsetSec <= onsetSec + 0.03:
        return None
    velEst = int(np.clip(int(np.median([m.velocity for m in notes])) if notes else 80, 48, 108))
    note = NoteEvent(
        instrumentId=pitchToTpl.get(pCand, (instId, 0))[0],
        midiPitch=pCand,
        onsetSec=onsetSec,
        offsetSec=offsetSec,
        velocity=velEst,
        rawVelocity=velEst,
        confidence=round(min(0.95, 0.50 + 0.45 * coh), 4),
        source="hybrid_verified",
    )
    return note, tEndLoc


def _tryAcceptMissingNote(
    ctx,
    notes: list[NoteEvent],
    cur: _InnerSolveResult,
    newNote: NoteEvent,
    tPk: int,
    tEndLoc: int,
) -> tuple[list[NoteEvent], _InnerSolveResult] | None:
    candList = sorted(notes + [newNote], key=lambda m: (m.onsetSec, m.midiPitch))
    trial = ctx.evalCandidate(candList)
    busDrop = cur.finalResidual - trial.finalResidual
    nomDrop = cur.nominalResidual - trial.nominalResidual
    strongBarAdd = busDrop >= float(ctx.config.addBusDropMin) and nomDrop >= float(ctx.config.addNominalDropMin)
    strongLocalAdd = False
    if not strongBarAdd and busDrop >= 0.0025 and nomDrop >= 0.0015:
        trialMat = ctx.ensureMaterialized(trial)
        locDrop = ctx.localWindowResidual(cur.vHatUnweighted, tPk, tEndLoc) - ctx.localWindowResidual(
            trialMat.vHatUnweighted, tPk, tEndLoc
        )
        if locDrop >= 0.14:
            strongLocalAdd = True
            trial = trialMat
    if strongBarAdd or strongLocalAdd:
        return candList, ctx.ensureMaterialized(trial)
    return None


def _prepareAddSearchArrays(ctx):
    fluxAll = ctx.hotDb.transientFlux
    fluxPos = fluxAll[fluxAll > 0]
    fluxRef = max(
        1e-6,
        float(np.percentile(fluxPos, 98)) if len(fluxPos) > 0 else 1.0,
        0.35 * (float(np.max(fluxAll)) if len(fluxAll) > 0 else 1.0),
    )
    barFlux = fluxAll[ctx.barF0Global : min(len(fluxAll), ctx.barF0Global + ctx.tBar)] / fluxRef
    if len(barFlux) < ctx.tBar:
        barFlux = np.pad(barFlux, (0, ctx.tBar - len(barFlux)), mode="constant")
    wCol = ctx.weights[:, None]
    obsBarNorm = np.linalg.norm(wCol * ctx.vObsBar, axis=0)
    preG0 = max(0, ctx.barF0Global - 6)
    obsExtNorm = np.linalg.norm(
        wCol * ctx.hotDb.vCqt[:, preG0 : min(ctx.hotDb.vCqt.shape[1], ctx.barF0Global + ctx.tBar)], axis=0
    )
    obsSub = np.linalg.norm(wCol * ctx.hotDb.vCqt[:, ::8], axis=0)
    obsFloor = max(
        0.16 * ((float(np.percentile(obsSub, 85)) if len(obsSub) else 0.0) + 1e-9),
        0.12 * ((float(np.max(obsSub)) if len(obsSub) else 0.0) + 1e-9),
    )
    wSMf, keysMf, _, _ = ctx.multiBasis.primaryLayer
    pitchToTpl: dict[int, tuple[str, int]] = {}
    for colI, (instId, pM) in enumerate(keysMf):
        if pM not in pitchToTpl or (pM < 60 and instId == "piano_lh") or (pM >= 60 and instId == "piano_rh"):
            pitchToTpl[pM] = (instId, colI)
    wW = wCol * wSMf
    wWSqrt = np.sqrt(np.maximum(1e-10, np.sum(wW * wW, axis=0)))
    return barFlux, wCol, obsBarNorm, obsExtNorm, ctx.barF0Global - preG0, obsFloor, keysMf, pitchToTpl, wW, wWSqrt


def _tryAddAtFrame(
    ctx,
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
) -> tuple[list[NoteEvent], _InnerSolveResult, int, bool]:
    tWinEnd = min(ctx.tBar, tPk + max(4, int(round(0.16 / ctx.fsec))))
    rProf = np.mean(rPosW[:, tPk:tWinEnd], axis=1)
    rProfNorm = float(np.linalg.norm(rProf))
    scores = (wW.T @ rProf) / wWSqrt
    onsetSec = round(ctx.barStartSec + tPk * ctx.fsec, 4)
    eIdxPk = prePad + tPk
    obsJump = (
        float(obsExtNorm[eIdxPk]) / (float(np.min(obsExtNorm[max(0, eIdxPk - 4) : eIdxPk])) + 1e-9)
        if eIdxPk >= 2
        else 2.0
    )
    for colI in np.argsort(scores)[::-1][:3]:
        if addTrials >= 3:
            break
        instId, pCand = keysMf[int(colI)]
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
    ctx,
    notes: list[NoteEvent],
    cur: _InnerSolveResult,
    prevBarNotes: list[NoteEvent] | None,
) -> tuple[list[NoteEvent], _InnerSolveResult, int]:
    """Stage 3: Anti-reverb missing-note recovery (transient + polar gated)."""
    maxAdds = int(ctx.config.maxAddsPerBar)
    if maxAdds <= 0 or ctx.tBar < 6:
        return notes, cur, 0
    cur = ctx.ensureMaterialized(cur)
    barFlux, wCol, obsBarNorm, obsExtNorm, prePad, obsFloor, keysMf, pitchToTpl, wW, wWSqrt = (
        _prepareAddSearchArrays(ctx)
    )
    recentPrevNotes = list(prevBarNotes or [])
    rt60GuardSec = max(0.80, 0.90 * float(ctx.hallProfile.rt60Sec))
    addTrials = 0
    nAdded = 0
    for _ in range(maxAdds):
        if addTrials >= 3 or cur.finalResidual < float(ctx.config.dirtyBarThreshold) * 0.75:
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
            if addTrials >= 3:
                break
            notes, cur, addTrials, addedThisRound = _tryAddAtFrame(
                ctx, notes, cur, tPk, rPos, rPosW, barFlux, obsExtNorm, prePad,
                keysMf, pitchToTpl, wW, wWSqrt, recentPrevNotes, rt60GuardSec, addTrials,
            )
            if addedThisRound:
                nAdded += 1
                break
        if not addedThisRound:
            break
    return notes, cur, nAdded
