from __future__ import annotations

import math

import librosa
import numpy as np

from engine.Config import CQTConfig
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import InstrumentationPreset, NoteEvent, RopeSlice
from engine.spectral.EigenNewton import HotSpectralDB
from engine.spectral.NeuralPiano import RawPianoNote, isSoloPianoPreset, splitPianoHandsDp


def _diffH1(
    vFull: np.ndarray,
    nB: int,
    fminHz: float,
    bpo: float,
    p: int,
    f0: int,
    f1: int,
) -> float:
    fHz = float(librosa.midi_to_hz(p))
    b1 = max(0, min(nB - 1, int(round(bpo * math.log2(max(fHz / fminHz, 1e-6))))))
    lo, hi = max(0, b1 - 1), min(nB, b1 + 2)
    p0 = max(0, f0 - 3)
    post = float(np.mean(np.max(vFull[lo:hi, f0:f1], axis=0)))
    pre = float(np.mean(np.max(vFull[lo:hi, p0:f0], axis=0))) if f0 > 0 else 0.0
    return max(0.0, post - 0.80 * pre)


def _proposeHandResplitCandidate(
    baseline: list[NoteEvent],
    preset: InstrumentationPreset,
    adaptedPrior: OrchestrationPrior,
) -> list[NoteEvent] | None:
    if not isSoloPianoPreset(preset):
        return None
    rawSlice = [
        RawPianoNote(midiPitch=n.midiPitch, onsetSec=n.onsetSec, offsetSec=n.offsetSec, velocity=n.velocity)
        for n in baseline
    ]
    resplit = splitPianoHandsDp(rawSlice, rhId="piano_rh", lhId="piano_lh", prior=adaptedPrior)
    meta = {
        (n.midiPitch, round(n.onsetSec, 3)): (n.dynamic, n.articulation, n.confidence, n.rawVelocity, n.rawDurationSec)
        for n in baseline
    }
    origHands = {(n.midiPitch, round(n.onsetSec, 3)): n.instrumentId for n in baseline}
    enriched: list[NoteEvent] = []
    changedHands = 0
    for rn in resplit:
        k = (rn.midiPitch, round(rn.onsetSec, 3))
        dyn, art, cf, rv, rd = meta.get(k, (rn.dynamic, rn.articulation, rn.confidence, rn.rawVelocity, rn.rawDurationSec))
        if origHands.get(k) != rn.instrumentId:
            changedHands += 1
        enriched.append(
            rn.model_copy(
                update={"dynamic": dyn, "articulation": art, "confidence": cf, "rawVelocity": rv, "rawDurationSec": rd, "source": "hybrid_verified"}
            )
        )
    return enriched if changedHands > 0 else None


def _bestSpectralSwapPitch(
    n: NoteEvent,
    baseline: list[NoteEvent],
    hotDb: HotSpectralDB,
    cqtCfg: CQTConfig,
) -> int:
    vRaw = int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity)
    if not (vRaw <= 58 and n.confidence < 0.85 and 28 <= n.midiPitch <= 96):
        return n.midiPitch
    vFull = hotDb.vCqt
    nB, tF = vFull.shape
    fminHz = float(librosa.midi_to_hz(cqtCfg.fminMidi))
    bpo = float(cqtCfg.binsPerOctave)
    fsec = cqtCfg.frameDurationSec
    f0 = max(0, min(tF - 1, int(round(n.onsetSec / fsec))))
    f1 = max(f0 + 2, min(tF, int(round(min(n.offsetSec, n.onsetSec + 0.12) / fsec))))
    dh0 = _diffH1(vFull, nB, fminHz, bpo, n.midiPitch, f0, f1)
    coh0 = hotDb.pitchPhaseCoherence(n.midiPitch, f0, min(tF, f0 + 5))
    bestP, bestGain = n.midiPitch, 1.0
    for d in (-1, 1, -12, 12):
        npP = n.midiPitch + d
        if not (24 <= npP <= 104):
            continue
        if any(abs(o.onsetSec - n.onsetSec) <= 0.065 and o.midiPitch == npP for o in baseline):
            continue
        dhd = _diffH1(vFull, nB, fminHz, bpo, npP, f0, f1)
        cohd = hotDb.pitchPhaseCoherence(npP, f0, min(tF, f0 + 5))
        if dhd >= 2.4 * (dh0 + 1e-6) and dhd > 0.02 and cohd >= 0.72 and cohd >= coh0 + 0.08:
            gain = dhd / (dh0 + 1e-6)
            if gain > bestGain:
                bestGain, bestP = gain, npP
    return bestP


def _proposeSpectralSwapCandidate(
    baseline: list[NoteEvent],
    hotDb: HotSpectralDB | None,
    vObsSlice: np.ndarray,
    cqtCfg: CQTConfig,
) -> list[NoteEvent] | None:
    if hotDb is None or vObsSlice.shape[1] < 6:
        return None
    swapped: list[NoteEvent] = []
    nSwaps = 0
    for n in baseline:
        bestP = _bestSpectralSwapPitch(n, baseline, hotDb, cqtCfg)
        if bestP != n.midiPitch:
            swapped.append(n.model_copy(update={"midiPitch": bestP, "source": "hybrid_verified"}))
            nSwaps += 1
        else:
            swapped.append(n.model_copy())
    return swapped if nSwaps > 0 else None


def _proposeHybridSliceCandidates(
    sliceObj: RopeSlice,
    preset: InstrumentationPreset,
    adaptedPrior: OrchestrationPrior,
    vObsSlice: np.ndarray,
    wSustain: np.ndarray,
    keys: list[tuple[str, int]],
    cqtCfg: CQTConfig,
    hotDb: HotSpectralDB | None = None,
) -> list[tuple[str, list[NoteEvent]]]:
    """Generate DNA-adapted hybrid candidate refinements for one dirty RopeSlice (depth 3)."""
    _ = wSustain, keys
    baseline = [n.model_copy() for n in sliceObj.notes]
    cands: list[tuple[str, list[NoteEvent]]] = [("baseline", baseline)]
    if not baseline:
        return cands

    resplit = _proposeHandResplitCandidate(baseline, preset, adaptedPrior)
    if resplit is not None:
        cands.append(("dna_prior_hand_resplit", resplit))

    pruned = [
        n.model_copy()
        for n in baseline
        if not (n.confidence < 0.35 and n.velocity <= 44 and n.durationSec <= 0.06)
    ]
    if len(pruned) < len(baseline) and len(pruned) >= max(1, int(0.85 * len(baseline))):
        cands.append(("low_conf_prune", pruned))

    swapped = _proposeSpectralSwapCandidate(baseline, hotDb, vObsSlice, cqtCfg)
    if swapped is not None:
        cands.append(("spectral_paired_swap_repair", swapped))
    return cands
