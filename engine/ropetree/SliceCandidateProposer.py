from __future__ import annotations

import math

import librosa
import numpy as np

from engine.Config import CQTConfig
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import InstrumentationPreset, NoteEvent, RopeSlice
from engine.spectral.HotSpectralDB import HotSpectralDB, MIDI_MAX_88, MIDI_MIN_88
from engine.spectral.PianoHandSplitter import _solveHandSplits


def _probeH1(
    vFull: np.ndarray,
    nB: int,
    fminHz: float,
    bpo: float,
    p: int,
    f0: int,
    f1: int,
) -> tuple[float, float]:
    """Return `(onsetDeltaH1, postMeanH1)` with `bpo`-scaled bin window and empty/NaN guards."""
    validGrid = vFull.ndim == 2 and nB > 0 and vFull.shape[0] >= nB and 0 <= f0 < f1 <= vFull.shape[1]
    if not (validGrid and fminHz > 0.0 and bpo > 0.0):
        return 0.0, 0.0
    fHz = float(librosa.midi_to_hz(p))
    b1 = max(0, min(nB - 1, int(round(bpo * math.log2(max(fHz / fminHz, 1e-6))))))
    halfW = max(0, int(bpo // 36))
    lo, hi = max(0, b1 - halfW), min(nB, b1 + halfW + 1)
    postSeg = vFull[lo:hi, f0:f1]
    if postSeg.size == 0 or not bool(np.all(np.isfinite(postSeg))):
        return 0.0, 0.0
    post = float(np.mean(np.max(postSeg, axis=0)))
    pre = 0.0
    if f0 > 0:
        preSeg = vFull[lo:hi, max(0, f0 - 3) : f0]
        if preSeg.size > 0 and bool(np.all(np.isfinite(preSeg))):
            pre = float(np.mean(np.max(preSeg, axis=0)))
    return max(0.0, post - 0.80 * pre), max(0.0, post)


def _diffH1(
    vFull: np.ndarray,
    nB: int,
    fminHz: float,
    bpo: float,
    p: int,
    f0: int,
    f1: int,
) -> float:
    return _probeH1(vFull, nB, fminHz, bpo, p, f0, f1)[0]


def _isGrandStaffPianoPreset(preset: InstrumentationPreset) -> bool:
    return {i.id for i in preset.instruments} == {"piano_rh", "piano_lh"}


def _proposeHandResplitCandidate(
    baseline: list[NoteEvent],
    preset: InstrumentationPreset,
    adaptedPrior: OrchestrationPrior,
    *,
    neuralPriorWeight: float | None = None,
    pedalIntervals: list[tuple[float, float]] | None = None,
    barBounds: list[tuple[int, float, float]] | None = None,
    barNodeHandPriors: dict[int, tuple[float, float]] | None = None,
) -> list[NoteEvent] | None:
    """Propose DNA-guided grand-staff hand resplit while preserving voice, Track-B red notes, and exact indices."""
    if not baseline or not _isGrandStaffPianoPreset(preset):
        return None
    copies = [n.model_copy() for n in baseline]
    idxById = {id(n): i for i, n in enumerate(copies)}
    trackA = sorted([n for n in copies if not n.isAdvisoryRedNote], key=lambda n: (n.onsetSec, n.midiPitch))
    if not trackA:
        return None
    clusters, splits = _solveHandSplits(
        trackA, clusterWindowSec=0.035, beamWidth=24, prior=adaptedPrior, lhId="piano_lh", rhId="piano_rh",
        neuralPriorWeight=neuralPriorWeight, pedalIntervals=pedalIntervals,
        barBounds=barBounds, barNodeHandPriors=barNodeHandPriors,
    )
    enriched = list(copies)
    changedHands = 0
    for cluster, k in zip(clusters, splits):
        for idxInC, nt in enumerate(cluster):
            newInst = "piano_lh" if idxInC < k else "piano_rh"
            if nt.instrumentId != newInst:
                changedHands += 1
                enriched[idxById[id(nt)]] = nt.model_copy(
                    update={"instrumentId": newInst, "source": "hybrid_verified"}
                )
    return enriched if changedHands > 0 else None


def _resolveSwapRange(n: NoteEvent, preset: InstrumentationPreset | None) -> tuple[int, int]:
    if preset is not None:
        for inst in preset.instruments:
            if inst.id == n.instrumentId:
                return max(MIDI_MIN_88, int(inst.midiMin)), min(MIDI_MAX_88, int(inst.midiMax))
    return MIDI_MIN_88, MIDI_MAX_88


def _hasSameInstPitchCollision(n: NoteEvent, npP: int, occupied: list[NoteEvent]) -> bool:
    return any(
        o is not n
        and o.instrumentId == n.instrumentId
        and abs(o.onsetSec - n.onsetSec) <= 0.065
        and o.midiPitch == npP
        for o in occupied
    )


def _isOvertoneOfChordTone(n: NoteEvent, npP: int, baseline: list[NoteEvent]) -> bool:
    return any(
        o is not n
        and not o.isAdvisoryRedNote
        and (npP - o.midiPitch) in (12, 19)
        and o.onsetSec <= n.onsetSec + 0.065
        and o.offsetSec > n.onsetSec + 0.02
        for o in baseline
    )


def _isOctaveUpOvertoneTrap(
    n: NoteEvent,
    vFull: np.ndarray,
    nB: int,
    fminHz: float,
    bpo: float,
    f0: int,
    f1: int,
    post0: float,
    coh0: float,
    postd: float,
    minDhd: float,
) -> bool:
    """Block +12 swap when fundamental H1 or odd harmonic H3 (+19) proves `n.midiPitch` is the true fundamental."""
    if post0 >= 0.12 * postd or coh0 >= 0.45:
        return True
    pH3 = n.midiPitch + 19
    if pH3 <= MIDI_MAX_88:
        _, postH3 = _probeH1(vFull, nB, fminHz, bpo, pH3, f0, f1)
        if postH3 >= 0.12 * postd and postH3 > minDhd:
            return True
    return False


def _resolveHotDbGrid(hotDb: HotSpectralDB, cqtCfg: CQTConfig) -> tuple[float, float, float]:
    fsec = float(hotDb.frameDurationSec) if float(hotDb.frameDurationSec) > 0.0 else float(cqtCfg.frameDurationSec)
    bpo = float(hotDb.binsPerOctave) if float(hotDb.binsPerOctave) > 0.0 else float(cqtCfg.binsPerOctave)
    fminMidi = int(hotDb.fminMidi) if hotDb.fminMidi > 0 else int(cqtCfg.fminMidi)
    return fsec, bpo, float(librosa.midi_to_hz(fminMidi))


def _extractSwapFrameWindow(
    n: NoteEvent,
    hotDb: HotSpectralDB,
    cqtCfg: CQTConfig,
) -> tuple[np.ndarray, int, int, float, float, float, int, int, float] | None:
    vFull = hotDb.vCqt
    if vFull.ndim != 2 or vFull.shape[0] <= 0 or vFull.shape[1] < 2:
        return None
    nB, tF = vFull.shape
    fsec, bpo, fminHz = _resolveHotDbGrid(hotDb, cqtCfg)
    if fsec <= 0.0 or bpo <= 0.0 or fminHz <= 0.0:
        return None
    if not math.isfinite(float(n.onsetSec)) or float(n.onsetSec) < 0.0:
        return None
    rawF0 = int(round(float(n.onsetSec) / fsec))
    if rawF0 >= tF - 1:
        return None
    f0 = max(0, rawF0)
    f1 = max(f0 + 2, min(tF, int(round(min(n.offsetSec, n.onsetSec + 0.12) / fsec))))
    winSeg = vFull[:, max(0, f0 - 3) : f1]
    if winSeg.size == 0 or not bool(np.all(np.isfinite(winSeg))):
        return None
    localMax = float(np.max(vFull[:, f0:f1]))
    if localMax <= 0.0:
        return None
    return vFull, nB, tF, fminHz, bpo, max(1e-4, 0.02 * localMax), f0, f1, localMax


def _evaluateSwapCandidateGain(
    n: NoteEvent,
    d: int,
    npP: int,
    baseline: list[NoteEvent],
    hotDb: HotSpectralDB,
    ctx: tuple[np.ndarray, int, int, float, float, float, int, int, float, float, float],
) -> float:
    vFull, nB, tF, fminHz, bpo, minDhd, f0, f1, post0, effBase, coh0 = ctx
    if d in (-1, 1, 12) and _isOvertoneOfChordTone(n, npP, baseline):
        return 0.0
    dhd, postd = _probeH1(vFull, nB, fminHz, bpo, npP, f0, f1)
    if d == 12 and _isOctaveUpOvertoneTrap(n, vFull, nB, fminHz, bpo, f0, f1, post0, coh0, postd, minDhd):
        return 0.0
    cohd = hotDb.pitchPhaseCoherence(npP, f0, min(tF, f0 + 5))
    if dhd >= 2.4 * (effBase + 1e-6) and dhd > minDhd and cohd >= 0.72 and cohd >= coh0 + 0.08:
        return dhd / (effBase + 1e-6)
    return 0.0


def _bestSpectralSwapPitch(
    n: NoteEvent,
    baseline: list[NoteEvent],
    hotDb: HotSpectralDB,
    cqtCfg: CQTConfig,
    preset: InstrumentationPreset | None = None,
    emitted: list[NoteEvent] | None = None,
) -> int:
    if n.isAdvisoryRedNote:
        return n.midiPitch
    pMin, pMax = _resolveSwapRange(n, preset)
    vRaw = int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity)
    if not (vRaw <= 58 and n.confidence < 0.85 and MIDI_MIN_88 <= n.midiPitch <= MIDI_MAX_88):
        return n.midiPitch
    win = _extractSwapFrameWindow(n, hotDb, cqtCfg)
    if win is None:
        return n.midiPitch
    vFull, nB, tF, fminHz, bpo, minDhd, f0, f1, _ = win
    dh0, post0 = _probeH1(vFull, nB, fminHz, bpo, n.midiPitch, f0, f1)
    effBase = max(dh0, 0.35 * post0)
    coh0 = hotDb.pitchPhaseCoherence(n.midiPitch, f0, min(tF, f0 + 5))
    occupied = list(baseline) + (list(emitted) if emitted else [])
    ctx = (vFull, nB, tF, fminHz, bpo, minDhd, f0, f1, post0, effBase, coh0)

    bestP, bestGain = n.midiPitch, 1.0
    for d in (-1, 1, -12, 12):
        npP = n.midiPitch + d
        if not (pMin <= npP <= pMax) or _hasSameInstPitchCollision(n, npP, occupied):
            continue
        gain = _evaluateSwapCandidateGain(n, d, npP, baseline, hotDb, ctx)
        if gain > bestGain:
            bestGain, bestP = gain, npP
    return bestP


def _proposeSpectralSwapCandidate(
    baseline: list[NoteEvent],
    hotDb: HotSpectralDB | None,
    vObsSlice: np.ndarray,
    cqtCfg: CQTConfig,
    preset: InstrumentationPreset | None = None,
) -> list[NoteEvent] | None:
    if hotDb is None or vObsSlice.ndim != 2 or vObsSlice.shape[1] < 6:
        return None
    swapped: list[NoteEvent] = []
    nSwaps = 0
    for n in baseline:
        bestP = _bestSpectralSwapPitch(n, baseline, hotDb, cqtCfg, preset=preset, emitted=swapped)
        if bestP != n.midiPitch:
            swapped.append(n.model_copy(update={"midiPitch": bestP, "source": "hybrid_verified"}))
            nSwaps += 1
        else:
            swapped.append(n.model_copy())
    return swapped if nSwaps > 0 else None


def _isLowConfGhostNote(n: NoteEvent) -> bool:
    if n.isAdvisoryRedNote:
        return False
    vRaw = int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity)
    durRaw = float(n.rawDurationSec) if n.rawDurationSec is not None else float(n.durationSec)
    return n.confidence < 0.35 and vRaw <= 44 and durRaw <= 0.06


def _proposeHybridSliceCandidates(
    sliceObj: RopeSlice,
    preset: InstrumentationPreset,
    adaptedPrior: OrchestrationPrior,
    vObsSlice: np.ndarray,
    cqtCfg: CQTConfig,
    hotDb: HotSpectralDB | None = None,
    *,
    neuralPriorWeight: float | None = None,
    pedalIntervals: list[tuple[float, float]] | None = None,
    barBounds: list[tuple[int, float, float]] | None = None,
    barNodeHandPriors: dict[int, tuple[float, float]] | None = None,
) -> list[tuple[str, list[NoteEvent]]]:
    """Generate DNA-adapted hybrid candidate refinements for one dirty RopeSlice (depth 3)."""
    baseline = [n.model_copy() for n in sliceObj.notes]
    cands: list[tuple[str, list[NoteEvent]]] = [("baseline", baseline)]
    if not baseline:
        return cands

    resplit = _proposeHandResplitCandidate(
        baseline, preset, adaptedPrior, neuralPriorWeight=neuralPriorWeight,
        pedalIntervals=pedalIntervals, barBounds=barBounds, barNodeHandPriors=barNodeHandPriors,
    )
    if resplit is not None:
        cands.append(("dna_prior_hand_resplit", resplit))

    pruned = [n.model_copy() for n in baseline if not _isLowConfGhostNote(n)]
    if len(pruned) < len(baseline) and len(pruned) >= max(1, int(0.85 * len(baseline))):
        cands.append(("low_conf_prune", pruned))

    swapped = _proposeSpectralSwapCandidate(baseline, hotDb, vObsSlice, cqtCfg, preset=preset)
    if swapped is not None:
        cands.append(("spectral_paired_swap_repair", swapped))
    return cands
