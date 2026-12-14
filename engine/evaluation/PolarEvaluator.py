from __future__ import annotations

import librosa
import mir_eval
import numpy as np

from engine.Schema import CamelModel, NoteEvent, ResidualBar
from engine.spectral.HotSpectralDB import HotSpectralDB, MIDI_MAX_88, MIDI_MIN_88, N_KEYS_88


class PolarEvaluationReport(CamelModel):
    """Zero-illusion polar report (`dtw_88key_F1`, `mir_eval`, polar acoustic & MS4 residuals; NO `pc_cosine`)."""

    predNoteCount: int = 0
    gtNoteCount: int = 0
    noteDensityRatio: float = 0.0
    dtw88KeyPrecision: float = 0.0
    dtw88KeyRecall: float = 0.0
    dtw88KeyF1: float = 0.0
    mirEvalOnsetPrecision: float = 0.0
    mirEvalOnsetRecall: float = 0.0
    mirEvalOnsetF1: float = 0.0
    mirEvalOffsetPrecision: float = 0.0
    mirEvalOffsetRecall: float = 0.0
    mirEvalOffsetF1: float = 0.0
    matchedOnsetMaeMs: float = 0.0
    dtwTimeAligned: bool = False
    meanTonalSnrDb: float | None = None
    meanPhaseCoherence: float | None = None
    lowSnrNoteFraction: float | None = None
    meanAttackJumpDb: float | None = None
    polarResidualScore: float | None = None
    meanBarOuterResidual: float | None = None


def buildPianoRoll88(
    notes: list[NoteEvent], frameSec: float = 0.05, totalDurationSec: float | None = None
) -> np.ndarray:
    """Rasterize `notes` onto an 88-key binary matrix `[88, T]` (`float32`, `MIDI 21..108`)."""
    if not notes:
        return np.zeros((N_KEYS_88, max(1, int(np.ceil((totalDurationSec or frameSec) / frameSec)))), dtype=np.float32)
    dur = max(max(float(n.offsetSec) for n in notes), float(totalDurationSec or 0.0), frameSec)
    nF = max(1, int(np.ceil(dur / frameSec)))
    roll = np.zeros((N_KEYS_88, nF), dtype=np.float32)
    for n in notes:
        if MIDI_MIN_88 <= n.midiPitch <= MIDI_MAX_88:
            f0 = max(0, min(nF - 1, int(round(n.onsetSec / frameSec))))
            f1 = max(f0 + 1, min(nF, int(round(n.offsetSec / frameSec))))
            roll[n.midiPitch - MIDI_MIN_88, f0:f1] = 1.0
    return roll


def computeDtw88KeyMetrics(
    predNotes: list[NoteEvent], gtNotes: list[NoteEvent], frameSec: float = 0.05, bandRad: float = 0.25
) -> tuple[float, float, float, np.ndarray | None]:
    """Compute DTW-aligned 88-key piano-roll `(precision, recall, f1, warpingPath)`."""
    if not predNotes or not gtNotes:
        return 0.0, 0.0, 0.0, None
    rollP = buildPianoRoll88(predNotes, frameSec=frameSec)
    rollG = buildPianoRoll88(gtNotes, frameSec=frameSec)
    featP = np.vstack([rollP, np.full((1, rollP.shape[1]), 1e-3, dtype=np.float32)])
    featG = np.vstack([rollG, np.full((1, rollG.shape[1]), 1e-3, dtype=np.float32)])
    _, wp = librosa.sequence.dtw(X=featP, Y=featG, metric="cosine", band_rad=bandRad)
    wp = wp[::-1]
    pAl, gAl = rollP[:, wp[:, 0]] > 0.5, rollG[:, wp[:, 1]] > 0.5
    tp, pSum, gSum = float(np.sum(pAl & gAl)), float(np.sum(pAl)), float(np.sum(gAl))
    prec = tp / pSum if pSum > 0.0 else 0.0
    rec = tp / gSum if gSum > 0.0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return round(prec, 4), round(rec, 4), round(f1, 4), wp


def _warpNotesByDtwPath(notes: list[NoteEvent], wp: np.ndarray, frameSec: float) -> list[NoteEvent]:
    pTimes = wp[:, 0].astype(np.float64) * frameSec
    gTimes = wp[:, 1].astype(np.float64) * frameSec
    out: list[NoteEvent] = []
    for n in notes:
        t0 = float(np.interp(n.onsetSec, pTimes, gTimes))
        t1 = max(t0 + 0.02, float(np.interp(n.offsetSec, pTimes, gTimes)))
        out.append(n.model_copy(update={"onsetSec": t0, "offsetSec": t1}))
    return out


def _notesToMirEvalArrays(notes: list[NoteEvent]) -> tuple[np.ndarray, np.ndarray]:
    if not notes:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    intervals = np.array([[float(n.onsetSec), float(n.offsetSec)] for n in notes], dtype=np.float64)
    pitchesHz = librosa.midi_to_hz(np.array([int(n.midiPitch) for n in notes], dtype=np.float64))
    return intervals, pitchesHz


def computeMirEvalMetrics(
    predNotes: list[NoteEvent],
    gtNotes: list[NoteEvent],
    onsetToleranceSec: float = 0.05,
    pitchToleranceCents: float = 50.0,
    offsetRatio: float = 0.2,
    offsetMinToleranceSec: float = 0.05,
) -> dict[str, float]:
    """Run exact `mir_eval.transcription` onset+pitch and onset+pitch+offset evaluation."""
    if not predNotes or not gtNotes:
        return {"onsetP": 0.0, "onsetR": 0.0, "onsetF1": 0.0, "offsetP": 0.0, "offsetR": 0.0, "offsetF1": 0.0, "onsetMaeMs": 0.0}
    refInt, refHz = _notesToMirEvalArrays(gtNotes)
    estInt, estHz = _notesToMirEvalArrays(predNotes)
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
    maeMs = float(np.mean([abs(estInt[j, 0] - refInt[i, 0]) * 1000.0 for i, j in matched])) if matched else 0.0
    return {
        "onsetP": round(float(onP), 4), "onsetR": round(float(onR), 4), "onsetF1": round(float(onF1), 4),
        "offsetP": round(float(offP), 4), "offsetR": round(float(offR), 4), "offsetF1": round(float(offF1), 4),
        "onsetMaeMs": round(maeMs, 2),
    }


def computePolarAcousticResidual(
    predNotes: list[NoteEvent], hotDb: HotSpectralDB, archetype: str = "hammered_plucked_poly"
) -> dict[str, float]:
    """Compute per-note polar acoustic grounding residual directly from `HotSpectralDB` (`hop=256`)."""
    if not predNotes:
        return {"meanSnrDb": 0.0, "meanCoh": 0.0, "lowSnrFrac": 1.0, "meanAtkDb": 0.0, "polarRes": 1.0}
    snrs, cohs, atks = [], [], []
    snrGateDb = 10.0 if archetype == "bowed_strings" else 6.0
    for n in predNotes:
        coh, snrDb, _ = hotDb.pitchTonalMetrics(n.midiPitch, n.onsetSec, n.offsetSec, archetype=archetype)
        snrs.append(snrDb)
        cohs.append(coh)
        atks.append(hotDb.pitchAttackJumpDb(n.midiPitch, n.onsetSec))
    meanSnr, meanCoh, meanAtk = float(np.mean(snrs)), float(np.mean(cohs)), float(np.mean(atks))
    lowFrac = float(np.mean([s < snrGateDb for s in snrs]))
    snrDef = float(np.clip(1.0 - (meanSnr / 20.0), 0.0, 1.0))
    cohDef = 0.0 if archetype == "bowed_strings" else float(np.clip(1.0 - meanCoh, 0.0, 1.0))
    polarRes = float(np.clip(0.45 * lowFrac + 0.35 * snrDef + 0.20 * cohDef, 0.0, 1.0))
    return {
        "meanSnrDb": round(meanSnr, 2), "meanCoh": round(meanCoh, 4),
        "lowSnrFrac": round(lowFrac, 4), "meanAtkDb": round(meanAtk, 2), "polarRes": round(polarRes, 4),
    }


def evaluatePolarTranscription(
    predNotes: list[NoteEvent],
    gtNotes: list[NoteEvent] | None = None,
    hotDb: HotSpectralDB | None = None,
    residualBars: list[ResidualBar] | None = None,
    archetype: str = "hammered_plucked_poly",
    dtwAlignForMirEval: bool = False,
    frameSec: float = 0.05,
) -> PolarEvaluationReport:
    """Unified zero-illusion polar evaluator (`dtw_88key_F1`, `mir_eval`, polar acoustic & MS4 residuals)."""
    nPred, nGt = len(predNotes), len(gtNotes) if gtNotes is not None else 0
    densityRatio = round(nPred / float(max(1, nGt)), 4) if gtNotes is not None else 0.0
    dtwP = dtwR = dtwF1 = 0.0
    mir = {"onsetP": 0.0, "onsetR": 0.0, "onsetF1": 0.0, "offsetP": 0.0, "offsetR": 0.0, "offsetF1": 0.0, "onsetMaeMs": 0.0}
    aligned = False
    if gtNotes is not None:
        dtwP, dtwR, dtwF1, wp = computeDtw88KeyMetrics(predNotes, gtNotes, frameSec=frameSec)
        aligned = bool(dtwAlignForMirEval and wp is not None)
        evalPred = _warpNotesByDtwPath(predNotes, wp, frameSec) if aligned and wp is not None else predNotes
        mir = computeMirEvalMetrics(evalPred, gtNotes)

    ac = computePolarAcousticResidual(predNotes, hotDb, archetype=archetype) if hotDb is not None else None
    outerRes = round(float(np.mean([rb.cqtResidual for rb in residualBars])), 4) if residualBars else None
    fields: dict[str, object] = {
        "predNoteCount": nPred, "gtNoteCount": nGt, "noteDensityRatio": densityRatio,
        "dtw88KeyPrecision": dtwP, "dtw88KeyRecall": dtwR, "dtw88KeyF1": dtwF1,
        "mirEvalOnsetPrecision": mir["onsetP"], "mirEvalOnsetRecall": mir["onsetR"], "mirEvalOnsetF1": mir["onsetF1"],
        "mirEvalOffsetPrecision": mir["offsetP"], "mirEvalOffsetRecall": mir["offsetR"], "mirEvalOffsetF1": mir["offsetF1"],
        "matchedOnsetMaeMs": mir["onsetMaeMs"], "dtwTimeAligned": aligned, "meanBarOuterResidual": outerRes,
    }
    if ac is not None:
        fields.update({
            "meanTonalSnrDb": ac["meanSnrDb"], "meanPhaseCoherence": ac["meanCoh"],
            "lowSnrNoteFraction": ac["lowSnrFrac"], "meanAttackJumpDb": ac["meanAtkDb"],
            "polarResidualScore": ac["polarRes"],
        })
    return PolarEvaluationReport(**fields)
