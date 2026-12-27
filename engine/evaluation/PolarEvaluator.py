from __future__ import annotations

import math

import librosa
import mir_eval
import numpy as np

from engine.evaluation.AudioFlowPolarEvaluator import AudioFlowPolarReport, evaluateAudioFlowPolar
from engine.Schema import CamelModel, NoteEvent, ResidualBar
from engine.spectral.HotSpectralDB import HotSpectralDB, MIDI_MAX_88, MIDI_MIN_88, N_KEYS_88


class PolarEvaluationReport(CamelModel):
    """Zero-illusion polar report (`dtw88KeyF1`, `mir_eval`, polar acoustic & MS4 residuals; NO `pc_cosine`)."""

    hasGroundTruth: bool = False
    predNoteCount: int = 0
    gtNoteCount: int = 0
    noteDensityRatio: float | None = None
    dtw88KeyPrecision: float | None = None
    dtw88KeyRecall: float | None = None
    dtw88KeyF1: float | None = None
    mirEvalOnsetPrecision: float | None = None
    mirEvalOnsetRecall: float | None = None
    mirEvalOnsetF1: float | None = None
    mirEvalOffsetPrecision: float | None = None
    mirEvalOffsetRecall: float | None = None
    mirEvalOffsetF1: float | None = None
    matchedOnsetMaeMs: float | None = None
    dtwTimeAligned: bool = False
    meanTonalSnrDb: float | None = None
    meanPhaseCoherence: float | None = None
    lowSnrNoteFraction: float | None = None
    meanAttackJumpDb: float | None = None
    tonalEnergyRecall: float | None = None
    polarResidualScore: float | None = None
    meanBarOuterResidual: float | None = None
    audioFlow: AudioFlowPolarReport | None = None


def buildPianoRoll88(
    notes: list[NoteEvent], frameSec: float = 0.05, totalDurationSec: float | None = None
) -> np.ndarray:
    """Rasterize valid `notes` onto an 88-key binary matrix `[88, T]` (`float32`, `MIDI 21..108`)."""
    if not math.isfinite(float(frameSec)) or float(frameSec) <= 0.0:
        raise ValueError(f"frameSec must be finite and > 0, got {frameSec!r}")
    valid = [
        n for n in notes
        if math.isfinite(float(n.onsetSec))
        and math.isfinite(float(n.offsetSec))
        and float(n.offsetSec) > max(0.0, float(n.onsetSec))
    ]
    if not valid:
        return np.zeros((N_KEYS_88, max(1, int(np.ceil((totalDurationSec or frameSec) / frameSec)))), dtype=np.float32)
    dur = max(max(float(n.offsetSec) for n in valid), float(totalDurationSec or 0.0), float(frameSec))
    nF = max(1, int(np.ceil(dur / frameSec)))
    roll = np.zeros((N_KEYS_88, nF), dtype=np.float32)
    for n in valid:
        if MIDI_MIN_88 <= n.midiPitch <= MIDI_MAX_88:
            f0 = max(0, min(nF - 1, int(round(max(0.0, float(n.onsetSec)) / frameSec))))
            f1 = max(f0 + 1, min(nF, int(round(float(n.offsetSec) / frameSec))))
            roll[n.midiPitch - MIDI_MIN_88, f0:f1] = 1.0
    return roll


def _scoreUniqueDtwFrames(rollP: np.ndarray, rollG: np.ndarray, wp: np.ndarray) -> tuple[float, float, float]:
    """Compute conservation-bounded P/R/F1 over unique `(pitch, frame)` cells (eliminates wp duplication illusion)."""
    pActive, gActive = rollP > 0.5, rollG > 0.5
    pSum, gSum = float(np.sum(pActive)), float(np.sum(gActive))
    if pSum <= 0.0 or gSum <= 0.0:
        return 0.0, 0.0, 0.0
    pIdx, gIdx = wp[:, 0].astype(np.intp), wp[:, 1].astype(np.intp)
    both = pActive[:, pIdx] & gActive[:, gIdx]
    matchedP = np.zeros_like(pActive, dtype=bool)
    matchedG = np.zeros_like(gActive, dtype=bool)
    rIdx, kIdx = np.nonzero(both)
    matchedP[rIdx, pIdx[kIdx]] = True
    matchedG[rIdx, gIdx[kIdx]] = True
    tp = float(np.sum(np.minimum(np.sum(matchedP, axis=1), np.sum(matchedG, axis=1))))
    prec = tp / pSum
    rec = tp / gSum
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return round(prec, 4), round(rec, 4), round(f1, 4)


def computeDtw88KeyMetrics(
    predNotes: list[NoteEvent], gtNotes: list[NoteEvent], frameSec: float = 0.05, bandRad: float = 0.25
) -> tuple[float, float, float, np.ndarray | None]:
    """Compute Sakoe-Chiba DTW-aligned 88-key unique-frame `(precision, recall, f1, warpingPath)`."""
    if not predNotes and not gtNotes:
        return 1.0, 1.0, 1.0, None
    if not predNotes or not gtNotes:
        return 0.0, 0.0, 0.0, None
    if not math.isfinite(float(bandRad)) or not (0.0 < float(bandRad) <= 1.0):
        raise ValueError(f"bandRad must be in (0, 1], got {bandRad!r}")
    rollP = buildPianoRoll88(predNotes, frameSec=frameSec)
    rollG = buildPianoRoll88(gtNotes, frameSec=frameSec)
    if float(np.sum(rollP > 0.5)) == 0.0 or float(np.sum(rollG > 0.5)) == 0.0:
        return 0.0, 0.0, 0.0, None
    tailZero = np.zeros((N_KEYS_88, 1), dtype=np.float32)
    rollP = np.hstack([rollP, tailZero])
    rollG = np.hstack([rollG, tailZero])
    featP = np.vstack([rollP.astype(np.float64), np.full((1, rollP.shape[1]), 1e-3, dtype=np.float64)])
    featG = np.vstack([rollG.astype(np.float64), np.full((1, rollG.shape[1]), 1e-3, dtype=np.float64)])
    nP, nG = int(rollP.shape[1]), int(rollG.shape[1])
    effBandRad = float(bandRad) if nP == nG else min(1.0, max(float(bandRad), abs(nP - nG) / float(max(nP, nG)) + 0.05))
    try:
        _, wp = librosa.sequence.dtw(
            X=featP, Y=featG, metric="cosine", global_constraints=True, band_rad=effBandRad
        )
    except librosa.ParameterError:
        _, wp = librosa.sequence.dtw(X=featP, Y=featG, metric="cosine")
    wp = wp[::-1]
    prec, rec, f1 = _scoreUniqueDtwFrames(rollP, rollG, wp)
    return prec, rec, f1, wp


def _warpNotesByDtwPath(notes: list[NoteEvent], wp: np.ndarray, frameSec: float) -> list[NoteEvent]:
    """Warp notes along strictly monotonic deduplicated `wp` (first-g for onsets, last-g for offsets, full tail)."""
    if wp.size == 0:
        return [n.model_copy() for n in notes]
    gFirstByP: dict[int, int] = {}
    gLastByP: dict[int, int] = {}
    for pRaw, gRaw in wp:
        pI, gI = int(pRaw), int(gRaw)
        if pI not in gFirstByP:
            gFirstByP[pI] = gI
        gLastByP[pI] = gI
    pKeys = sorted(gFirstByP.keys())
    pTimes = np.array([k * frameSec for k in pKeys] + [(pKeys[-1] + 1) * frameSec], dtype=np.float64)
    gFirst = np.maximum.accumulate(
        np.array([gFirstByP[k] * frameSec for k in pKeys] + [(gLastByP[pKeys[-1]] + 1) * frameSec], dtype=np.float64)
    )
    gLast = np.maximum.accumulate(
        np.array([gLastByP[k] * frameSec for k in pKeys] + [(gLastByP[pKeys[-1]] + 1) * frameSec], dtype=np.float64)
    )
    out: list[NoteEvent] = []
    for n in notes:
        t0 = float(np.interp(n.onsetSec, pTimes, gFirst))
        t1 = max(t0 + 0.02, float(np.interp(n.offsetSec, pTimes, gLast)))
        upd: dict[str, float] = {"onsetSec": t0, "offsetSec": t1}
        if n.rawDurationSec is not None:
            upd["rawDurationSec"] = round(t1 - t0, 6)
        out.append(n.model_copy(update=upd))
    return out


def _notesToMirEvalArrays(notes: list[NoteEvent]) -> tuple[np.ndarray, np.ndarray]:
    """Convert notes to validated `mir_eval` `(intervals, pitchesHz)`, filtering degenerate `offset <= onset`."""
    valid = [
        n for n in notes
        if math.isfinite(float(n.onsetSec))
        and math.isfinite(float(n.offsetSec))
        and float(n.onsetSec) >= 0.0
        and float(n.offsetSec) > float(n.onsetSec)
    ]
    if not valid:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    intervals = np.array([[float(n.onsetSec), float(n.offsetSec)] for n in valid], dtype=np.float64)
    pitchesHz = librosa.midi_to_hz(np.array([int(n.midiPitch) for n in valid], dtype=np.float64))
    return intervals, pitchesHz


def computeMirEvalMetrics(
    predNotes: list[NoteEvent],
    gtNotes: list[NoteEvent],
    onsetToleranceSec: float = 0.05,
    pitchToleranceCents: float = 50.0,
    offsetRatio: float = 0.2,
    offsetMinToleranceSec: float = 0.05,
) -> dict[str, float | None]:
    """Run exact `mir_eval.transcription` onset+pitch & offset evaluation (returns `None` MAE when 0 matches)."""
    refInt, refHz = _notesToMirEvalArrays(gtNotes)
    estInt, estHz = _notesToMirEvalArrays(predNotes)
    if len(refInt) == 0 and len(estInt) == 0:
        return {
            "onsetP": 1.0, "onsetR": 1.0, "onsetF1": 1.0,
            "offsetP": 1.0, "offsetR": 1.0, "offsetF1": 1.0, "onsetMaeMs": None,
        }
    if len(refInt) == 0 or len(estInt) == 0:
        return {
            "onsetP": 0.0, "onsetR": 0.0, "onsetF1": 0.0,
            "offsetP": 0.0, "offsetR": 0.0, "offsetF1": 0.0, "onsetMaeMs": None,
        }
    onP, onR, onF1, _ = mir_eval.transcription.precision_recall_f1_overlap(
        refInt, refHz, estInt, estHz, onset_tolerance=onsetToleranceSec, pitch_tolerance=pitchToleranceCents, offset_ratio=None
    )
    offP, offR, offF1, _ = mir_eval.transcription.precision_recall_f1_overlap(
        refInt, refHz, estInt, estHz, onset_tolerance=onsetToleranceSec, pitch_tolerance=pitchToleranceCents,
        offset_ratio=offsetRatio, offset_min_tolerance=offsetMinToleranceSec,
    )
    matched = mir_eval.transcription.match_notes(
        refInt, refHz, estInt, estHz, onset_tolerance=onsetToleranceSec, pitch_tolerance=pitchToleranceCents, offset_ratio=None
    )
    maeMs = round(float(np.mean([abs(estInt[j, 0] - refInt[i, 0]) * 1000.0 for i, j in matched])), 2) if matched else None
    return {
        "onsetP": round(float(onP), 4), "onsetR": round(float(onR), 4), "onsetF1": round(float(onF1), 4),
        "offsetP": round(float(offP), 4), "offsetR": round(float(offR), 4), "offsetF1": round(float(offF1), 4),
        "onsetMaeMs": maeMs,
    }


def _computeTonalEnergyRecall(predNotes: list[NoteEvent], hotDb: HotSpectralDB, snrGateDb: float) -> float | None:
    """Measure fraction of active high-SNR tonal energy in `hotDb` explained by `predNotes` (closes 1-note gaming)."""
    snrMat = getattr(hotDb, "pitchSnrDb", None)
    magMat = getattr(hotDb, "pitchMagH1", None)
    microFsec = float(getattr(hotDb, "microFrameDurationSec", 0.0) or 0.0)
    if snrMat is None or magMat is None or microFsec <= 0.0:
        return None
    if snrMat.ndim != 2 or magMat.shape != snrMat.shape or snrMat.shape[1] == 0:
        return None
    tonalMask = np.isfinite(snrMat) & (snrMat >= snrGateDb) & np.isfinite(magMat) & (magMat > 0.0)
    tonalEnergy = np.where(tonalMask, magMat.astype(np.float64), 0.0)
    totalEnergy = float(np.sum(tonalEnergy))
    if totalEnergy <= 1e-8:
        return None
    nP, nM = snrMat.shape
    predMask = np.zeros((nP, nM), dtype=bool)
    for n in predNotes:
        idx = int(n.midiPitch) - MIDI_MIN_88
        if not (0 <= idx < nP):
            continue
        m0 = max(0, min(nM - 1, int(round(max(0.0, float(n.onsetSec)) / microFsec)) - 1))
        m1 = max(m0 + 1, min(nM, int(round(max(0.0, float(n.offsetSec)) / microFsec)) + 1))
        predMask[idx, m0:m1] = True
        for hOff in (12, 19):
            if idx + hOff < nP:
                predMask[idx + hOff, m0:m1] = True
    coveredEnergy = float(np.sum(tonalEnergy[predMask]))
    return float(np.clip(coveredEnergy / totalEnergy, 0.0, 1.0))


def computePolarAcousticResidual(
    predNotes: list[NoteEvent], hotDb: HotSpectralDB, archetype: str = "hammered_plucked_poly"
) -> dict[str, float]:
    """Compute precision + tonal-recall acoustic residual from `HotSpectralDB` (per-note SNR clip & normalized weights)."""
    if not predNotes:
        return {"meanSnrDb": 0.0, "meanCoh": 0.0, "lowSnrFrac": 1.0, "meanAtkDb": 0.0, "tonalEnergyRecall": 0.0, "polarRes": 1.0}
    snrGateDb = 10.0 if archetype == "bowed_strings" else 6.0
    snrs, cohs, atks, snrDefs, cohDefs, lowFlags = [], [], [], [], [], []
    for n in predNotes:
        if MIDI_MIN_88 <= int(n.midiPitch) <= MIDI_MAX_88:
            coh, snrDb, _ = hotDb.pitchTonalMetrics(n.midiPitch, n.onsetSec, n.offsetSec, archetype=archetype)
            atk = hotDb.pitchAttackJumpDb(n.midiPitch, n.onsetSec)
        else:
            coh, snrDb, atk = 0.0, 0.0, 0.0
        sOk, cOk = math.isfinite(float(snrDb)), math.isfinite(float(coh))
        snrs.append(float(snrDb) if sOk else 0.0)
        cohs.append(float(coh) if cOk else 0.0)
        atks.append(float(atk) if math.isfinite(float(atk)) else 0.0)
        lowFlags.append((not sOk) or float(snrDb) < snrGateDb)
        snrDefs.append(1.0 if not sOk else float(np.clip(1.0 - (float(snrDb) / 20.0), 0.0, 1.0)))
        cohDefs.append(1.0 if not cOk else float(np.clip(1.0 - float(coh), 0.0, 1.0)))

    lowFrac, snrDef, cohDef = float(np.mean(lowFlags)), float(np.mean(snrDefs)), float(np.mean(cohDefs))
    if archetype == "bowed_strings":
        precRes = float(np.clip((0.45 / 0.80) * lowFrac + (0.35 / 0.80) * snrDef, 0.0, 1.0))
    else:
        precRes = float(np.clip(0.45 * lowFrac + 0.35 * snrDef + 0.20 * cohDef, 0.0, 1.0))

    tonalRec = _computeTonalEnergyRecall(predNotes, hotDb, snrGateDb)
    polarRes = float(np.clip(0.60 * precRes + 0.40 * (1.0 - tonalRec), 0.0, 1.0)) if tonalRec is not None else precRes
    return {
        "meanSnrDb": round(float(np.mean(snrs)), 2),
        "meanCoh": round(float(np.mean(cohs)), 4),
        "lowSnrFrac": round(lowFrac, 4),
        "meanAtkDb": round(float(np.mean(atks)), 2),
        "tonalEnergyRecall": round(tonalRec, 4) if tonalRec is not None else 1.0,
        "polarRes": round(polarRes, 4),
    }


def _computeOuterBarResidual(residualBars: list[ResidualBar] | None) -> float | None:
    if not residualBars:
        return None
    byMeasure: dict[int, float] = {}
    for rb in residualBars:
        if math.isfinite(float(rb.cqtResidual)):
            byMeasure[int(rb.measureNumber)] = float(rb.cqtResidual)
    return round(float(np.mean(list(byMeasure.values()))), 4) if byMeasure else None


def evaluatePolarTranscription(
    predNotes: list[NoteEvent],
    gtNotes: list[NoteEvent] | None = None,
    hotDb: HotSpectralDB | None = None,
    residualBars: list[ResidualBar] | None = None,
    archetype: str = "hammered_plucked_poly",
    dtwAlignForMirEval: bool = False,
    frameSec: float = 0.05,
    bandRad: float = 0.25,
    audioFlow: AudioFlowPolarReport | None = None,
) -> PolarEvaluationReport:
    """Unified zero-illusion polar evaluator (`dtw88KeyF1`, `mir_eval`, polar acoustic & MS4 residuals)."""
    hasGt = gtNotes is not None
    nPred, nGt = len(predNotes), len(gtNotes) if gtNotes is not None else 0
    densityRatio: float | None = None
    dtwP: float | None = None
    dtwR: float | None = None
    dtwF1: float | None = None
    mir: dict[str, float | None] = {
        "onsetP": None, "onsetR": None, "onsetF1": None,
        "offsetP": None, "offsetR": None, "offsetF1": None, "onsetMaeMs": None,
    }
    aligned = False
    if gtNotes is not None:
        densityRatio = 1.0 if (nPred == 0 and nGt == 0) else (round(nPred / float(nGt), 4) if nGt > 0 else None)
        dtwP, dtwR, dtwF1, wp = computeDtw88KeyMetrics(predNotes, gtNotes, frameSec=frameSec, bandRad=bandRad)
        aligned = bool(dtwAlignForMirEval and wp is not None)
        evalPred = _warpNotesByDtwPath(predNotes, wp, frameSec) if aligned and wp is not None else predNotes
        mir = computeMirEvalMetrics(evalPred, gtNotes)

    ac = computePolarAcousticResidual(predNotes, hotDb, archetype=archetype) if hotDb is not None else None
    acVal = (lambda k: ac[k]) if ac is not None else (lambda _k: None)
    return PolarEvaluationReport(
        hasGroundTruth=hasGt,
        predNoteCount=nPred,
        gtNoteCount=nGt,
        noteDensityRatio=densityRatio,
        dtw88KeyPrecision=dtwP,
        dtw88KeyRecall=dtwR,
        dtw88KeyF1=dtwF1,
        mirEvalOnsetPrecision=mir["onsetP"],
        mirEvalOnsetRecall=mir["onsetR"],
        mirEvalOnsetF1=mir["onsetF1"],
        mirEvalOffsetPrecision=mir["offsetP"],
        mirEvalOffsetRecall=mir["offsetR"],
        mirEvalOffsetF1=mir["offsetF1"],
        matchedOnsetMaeMs=mir["onsetMaeMs"],
        dtwTimeAligned=aligned,
        meanTonalSnrDb=acVal("meanSnrDb"),
        meanPhaseCoherence=acVal("meanCoh"),
        lowSnrNoteFraction=acVal("lowSnrFrac"),
        meanAttackJumpDb=acVal("meanAtkDb"),
        tonalEnergyRecall=acVal("tonalEnergyRecall"),
        polarResidualScore=acVal("polarRes"),
        meanBarOuterResidual=_computeOuterBarResidual(residualBars),
        audioFlow=audioFlow,
    )
