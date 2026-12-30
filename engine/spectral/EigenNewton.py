from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import librosa
import numpy as np

from engine.calibration.DeTailStore import DeTailStore
from engine.Config import CQTConfig
from engine.coupled.DomainFusionContract import _estimateNotesSplitMidpoint
from engine.ingress.CodecProfile import CodecProfile, computeCodecCqtWeights
from engine.synthesis.BusModels import resolveRobCodecBandwidthHz
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent, ResidualBar
from engine.structure.BarGridSSOT import canonicalBarBoundsFromGraph
from engine.spectral.GaussNewtonSolver import (  # noqa: F401
    GaussNewtonAcousticSolution, _cqt3bandEqCurve, _fastProjectGraphBasis,
    applyGaussNewtonToMixTarget, optimizeContinuousAcousticsGaussNewton,
)
from engine.spectral.HotSpectralDB import HotSpectralDB, buildHotSpectralDb  # noqa: F401
from engine.spectral.EigenModels import (  # noqa: F401
    EigenAnomalyReport, MissingNoteEigenCandidate, PairedSwapEigenCandidate, SpuriousNoteEigenCandidate,
)


@dataclass
class _EigenContext:
    """Shared read-only spectral state for one eigen-anomaly audit."""

    hotDb: HotSpectralDB
    Vo: np.ndarray
    vPred: np.ndarray
    rSigned: np.ndarray
    nBins: int
    T: int
    wPitch: np.ndarray
    pitchHasCol: np.ndarray
    fsec: float
    fluxMed: float
    noiseFloor: float
    bpo: float
    fminHz: float
    codecBandwidthHz: float = 13500.0

    def midiBin(self, p: int) -> int:
        f0 = float(librosa.midi_to_hz(p))
        return max(0, min(self.nBins - 1, int(round(self.bpo * math.log2(max(f0 / self.fminHz, 1e-6))))))

    def hzBin(self, fHz: float) -> int:
        return int(round(self.bpo * math.log2(max(fHz / self.fminHz, 1e-6))))


def _buildPitchEigenmodes(
    keys: list[tuple[str, int]],
    wSustain: np.ndarray,
    weights: np.ndarray,
    nBins: int,
    recs: list | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite unit-L2 pitch eigenmode matrix W_pitch (nBins x 88) without register bias or double weights^2."""
    del weights, recs
    wPitch = np.zeros((max(0, nBins), 88), dtype=np.float64)
    pitchHasCol = np.zeros(88, dtype=bool)
    if nBins <= 0 or wSustain.size == 0:
        return wPitch, pitchHasCol
    nB = min(nBins, wSustain.shape[0])
    for colI, (_, p) in enumerate(keys):
        if 21 <= p <= 108 and colI < wSustain.shape[1]:
            vec = wSustain[:nB, colI].astype(np.float64)
            nrm = float(np.linalg.norm(vec))
            if nrm > 1e-8:
                wPitch[:nB, p - 21] += vec / nrm
                pitchHasCol[p - 21] = True
    colNorms = np.linalg.norm(wPitch, axis=0)
    valid = colNorms > 1e-8
    wPitch[:, valid] /= colNorms[valid]
    return wPitch, pitchHasCol


def _stratifyBarBounds(bounds: list[tuple[int, float, float]], effMax: int) -> list[ResidualBar]:
    chosen = [bounds[i] for i in sorted({int(i) for i in np.linspace(0, len(bounds) - 1, effMax, dtype=int)})] if len(bounds) > effMax else bounds
    return [ResidualBar(measureNumber=mNum, startSec=t0, endSec=t1, cqtResidual=0.5, confidence=0.5, flagged=True) for mNum, t0, t1 in chosen]


def _selectAuditBars(
    graph: CandidateNoteGraph, flaggedBars: list[ResidualBar] | None, maxBarsToAudit: int | None = None,
) -> list[ResidualBar]:
    """Select top flagged dirty bars with proportional cap `ceil(0.25*totalBars)` clipped to `[12, 60]`."""
    barsSrc = flaggedBars if flaggedBars is not None else graph.residualBars
    bounds = canonicalBarBoundsFromGraph(graph) if not barsSrc else []
    totalBars = len(barsSrc) if barsSrc else len(bounds)
    effMax = max(12, min(60, int(math.ceil(0.25 * max(1, totalBars))))) if maxBarsToAudit is None else int(maxBarsToAudit)
    if effMax <= 0:
        return []
    if not barsSrc:
        return _stratifyBarBounds(bounds, effMax) if bounds else []
    flaggedOnly = [b for b in barsSrc if b.flagged]
    if flaggedOnly:
        auditBars = sorted(flaggedOnly, key=lambda b: -b.cqtResidual)[:effMax]
    else:
        elevated = [b for b in barsSrc if b.cqtResidual >= 0.45]
        auditBars = sorted(elevated, key=lambda b: -b.cqtResidual)[: min(3, effMax)]
    auditBars.sort(key=lambda b: b.measureNumber)
    return auditBars


def _missingAlreadyProposed(
    candPitch: int,
    tOn: float,
    rb: ResidualBar,
    barNotesIndexed: list[tuple[int, NoteEvent]],
    missingCands: list[MissingNoteEigenCandidate],
) -> bool:
    """Skip if this pitch already exists within +-0.12s OR was already proposed within +-0.14s in this bar."""
    if any(abs(n.onsetSec - tOn) <= 0.12 and n.midiPitch == candPitch for _, n in barNotesIndexed):
        return True
    return any(
        c.measureNumber == rb.measureNumber and c.midiPitch == candPitch and abs(c.onsetSec - tOn) <= 0.14
        for c in missingCands
    )


def _isSympatheticOvertone(
    barNotesIndexed: list[tuple[int, NoteEvent]],
    candPitch: int,
    tOn: float,
) -> bool:
    """Candidate sits +12/+19/+24/+28/+31 above a loud (vel>=48), still-sounding active note."""
    return any(
        (int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity)) >= 48
        and n.onsetSec <= tOn + 0.04
        and n.offsetSec + 0.5 >= tOn
        and (candPitch - n.midiPitch) in (12, 19, 24, 28, 31)
        for _, n in barNotesIndexed
    )


def _harmonicCombHits(ctx: _EigenContext, candPitch: int, absF0: int, absF1: int, barPeak: float) -> float:
    """Weighted in-band H1+H2+H3 harmonic comb support normalized by available in-band weights (opens MIDI 105..108)."""
    hHits, availW = 0.0, 0.0
    f0Hz = float(librosa.midi_to_hz(candPitch))
    for hk, hw in ((1, 0.55), (2, 0.28), (3, 0.17)):
        bk = ctx.hzBin(f0Hz * hk)
        if 0 <= bk < ctx.nBins:
            availW += hw
            loB, hiB = max(0, bk - 1), min(ctx.nBins, bk + 2)
            valHk = float(np.mean(np.max(ctx.Vo[loB:hiB, absF0:absF1], axis=0)))
            if valHk > 0.14 * barPeak:
                hHits += hw
    return (hHits / availW) if availW > 1e-6 else 0.0


def _onsetSurplusDb(ctx: _EigenContext, candPitch: int, absF0: int, absF1: int, barPeak: float) -> float | None:
    """Fresh-attack surplus in dB over the prediction, or None when rejected by the onset/surplus guards."""
    bFund = ctx.midiBin(candPitch)
    loB, hiB = max(0, bFund - 1), min(ctx.nBins, bFund + 2)
    obsE = float(np.mean(ctx.Vo[loB:hiB, absF0:absF1])) + 1e-8
    preF0 = max(0, absF0 - 4)
    preE = float(np.mean(ctx.Vo[loB:hiB, preF0:absF0])) if absF0 > preF0 else 0.0
    # Differential onset guard: reject already-ringing pedal resonance tails (no fresh attack!)
    if max(0.0, obsE - 0.85 * preE) / barPeak < 0.06:
        return None
    predE = float(np.mean(ctx.vPred[loB:hiB, absF0:absF1])) + 1e-8
    surplusDb = float(np.clip(20.0 * math.log10(obsE / predE), 0.0, 24.0))
    return surplusDb if surplusDb >= 3.5 else None


_BOWED_STRING_TOKENS = ("violin", "viola", "cello", "contrabass", "double_bass", "strings")


def _isBowedStringInst(instId: str, preset: InstrumentationPreset | None = None) -> bool:
    if preset is not None and getattr(preset, "instruments", None):
        for spec in preset.instruments:
            if spec.id == instId:
                return spec.family == "strings" and "harp" not in spec.id.lower()
    low = instId.lower()
    return any(tok in low for tok in _BOWED_STRING_TOKENS)


def _queryPitchCoherence(
    ctx: _EigenContext, pitch: int, f0: int, f1: int, instId: str, preset: InstrumentationPreset | None = None
) -> float:
    if _isBowedStringInst(instId, preset):
        return float(ctx.hotDb.pitchPhaseCoherence(pitch, f0, f1, archetype="bowed_strings"))
    return float(ctx.hotDb.pitchPhaseCoherence(pitch, f0, f1))


def _suggestPianoHand(candPitch: int, barNotesIndexed: list[tuple[int, NoteEvent]] | None) -> str:
    ctxNotes = [n for _, n in barNotesIndexed] if barNotesIndexed else []
    splitPitch = _estimateNotesSplitMidpoint(ctxNotes) or 60.0
    return "piano_rh" if float(candPitch) >= splitPitch else "piano_lh"


def _suggestInstrument(
    preset: InstrumentationPreset, candPitch: int, barNotesIndexed: list[tuple[int, NoteEvent]] | None = None
) -> str:
    """Assign best playable preset instrument by register-adaptive split & tessitura (safe on empty presets)."""
    insts = getattr(preset, "instruments", None) or []
    if not insts:
        return "unknown"
    if {i.id for i in insts} == {"piano_rh", "piano_lh"}:
        return _suggestPianoHand(candPitch, barNotesIndexed)
    playable = [i for i in insts if i.midiMin <= candPitch <= i.midiMax] or list(insts)
    activeInsts = {n.instrumentId for _, n in (barNotesIndexed or ()) if abs(n.midiPitch - candPitch) <= 12}
    return min(playable, key=lambda i: abs(candPitch - 0.5 * (i.midiMin + i.midiMax)) - (4.0 if i.id in activeInsts else 0.0)).id


def _missingPriorAdjust(
    prior: OrchestrationPrior | None,
    suggInst: str,
    candPitch: int,
    tOn: float,
    barNotesIndexed: list[tuple[int, NoteEvent]],
) -> float:
    """R3: Mild bounded Bayesian voice-leading prior calibration for missing-note candidates."""
    if prior is None:
        return 0.0
    sameInst = [n for _, n in barNotesIndexed if n.instrumentId == suggInst]
    if not sameInst:
        return 0.0
    nearest = min(sameInst, key=lambda n: abs(n.onsetSec - tOn))
    lpVl = prior.logProbVoiceLeading(suggInst, abs(candPitch - nearest.midiPitch))
    return float(np.clip((lpVl + 3.5) * 0.025, -0.05, 0.05))


def _evalMissingPitchCandidate(
    ctx: _EigenContext, rb: ResidualBar, eProj: np.ndarray, bestPi: int, relF: int, winF: int,
    bf0: int, barPeak: float, barNotesIndexed: list[tuple[int, NoteEvent]],
    preset: InstrumentationPreset, missingCands: list[MissingNoteEigenCandidate],
    prior: OrchestrationPrior | None = None,
) -> MissingNoteEigenCandidate | None:
    """Evaluate one top-k pitch candidate inside `[relF, relF+winF)` aligned to its local attack onset."""
    candPitch = 21 + bestPi
    winSlice = eProj[bestPi, relF : relF + winF]
    pkAmp = float(np.max(winSlice)) if winSlice.size > 0 else 0.0
    pkOff = int(np.argmax(winSlice >= 0.70 * pkAmp)) if pkAmp > 0.0 else 0
    absF0 = min(ctx.T - 1, bf0 + relF + pkOff)
    absF1 = min(ctx.T, max(absF0 + 2, absF0 + winF))
    tOn, tOff = absF0 * ctx.fsec, min(rb.endSec, absF0 * ctx.fsec + max(0.14, winF * ctx.fsec))
    if _missingAlreadyProposed(candPitch, tOn, rb, barNotesIndexed, missingCands):
        return None
    fluxPeak = float(np.max(ctx.hotDb.transientFlux[max(0, absF0 - 2) : min(ctx.T, absF0 + 3)]))
    fluxRatio = fluxPeak / ctx.fluxMed
    if _isSympatheticOvertone(barNotesIndexed, candPitch, tOn) and fluxRatio < 1.85:
        return None
    suggInst = _suggestInstrument(preset, candPitch, barNotesIndexed)
    hHits = _harmonicCombHits(ctx, candPitch, absF0, absF1, barPeak)
    coh = _queryPitchCoherence(ctx, candPitch, absF0, absF1, suggInst, preset)
    if not (math.isfinite(coh) and math.isfinite(fluxRatio)) or hHits < 0.65 or coh < 0.52 or fluxRatio < 1.15:
        return None
    surplusDb = _onsetSurplusDb(ctx, candPitch, absF0, absF1, barPeak)
    if surplusDb is None:
        return None
    priorAdj = _missingPriorAdjust(prior, suggInst, candPitch, tOn, barNotesIndexed)
    conf = float(np.clip(0.35 * min(1.0, surplusDb / 12.0) + 0.35 * hHits + 0.30 * coh + priorAdj, 0.0, 0.99))
    return MissingNoteEigenCandidate(
        measureNumber=rb.measureNumber, onsetSec=round(tOn, 4), offsetSec=round(max(tOn + 0.10, tOff), 4),
        midiPitch=candPitch, suggestedInstrumentId=suggInst, surplusDb=round(surplusDb, 2),
        harmonicCombScore=round(hHits, 3), phaseCoherence=round(coh, 3),
        transientFluxRatio=round(fluxRatio, 2), confidence=round(conf, 3),
    )


def _evaluateMissingWindow(
    ctx: _EigenContext, rb: ResidualBar, eProj: np.ndarray, relF: int, winF: int, bf0: int, barPeak: float,
    barNotesIndexed: list[tuple[int, NoteEvent]], preset: InstrumentationPreset,
    missingCands: list[MissingNoteEigenCandidate], prior: OrchestrationPrior | None = None,
) -> MissingNoteEigenCandidate | None:
    subE = np.mean(eProj[:, relF : relF + winF], axis=1)
    topIdx = np.argsort(subE)[-3:][::-1]
    for pi in topIdx:
        bestPi = int(pi)
        if float(subE[bestPi]) < 3.5 * ctx.noiseFloor or not ctx.pitchHasCol[bestPi]:
            continue
        cand = _evalMissingPitchCandidate(
            ctx, rb, eProj, bestPi, relF, winF, bf0, barPeak, barNotesIndexed, preset, missingCands, prior=prior
        )
        if cand is not None:
            return cand
    return None


def _detectMissingInBar(
    ctx: _EigenContext, rb: ResidualBar, bf0: int, bf1: int, barNotesIndexed: list[tuple[int, NoteEvent]],
    preset: InstrumentationPreset, missingCands: list[MissingNoteEigenCandidate], prior: OrchestrationPrior | None = None,
) -> None:
    """A. Positive eigenmode surplus via compact ~140ms multi-windows (no 320ms smearing or single-argmax blindspot)."""
    rPos = np.maximum(ctx.rSigned[:, bf0:bf1], 0.0)
    eProj = ctx.wPitch.T @ rPos
    barPeak = float(np.max(ctx.Vo[:, bf0:bf1])) + 1e-8
    winF = max(4, int(round(0.14 / ctx.fsec)))
    stepF = max(2, winF // 2)
    barMissingCount = 0
    for relF in range(0, max(1, rPos.shape[1] - winF + 1), stepF):
        if barMissingCount >= 2:
            break
        cand = _evaluateMissingWindow(
            ctx, rb, eProj, relF, winF, bf0, barPeak, barNotesIndexed, preset, missingCands, prior=prior
        )
        if cand is not None:
            missingCands.append(cand)
            barMissingCount += 1


def _observedNoteEnergy(ctx: _EigenContext, n: NoteEvent, nf0: int, nf1: int) -> tuple[float, float, int, int]:
    """Fundamental H1 (and matching H2 for bass <= 48) observed & predicted energy in the identical harmonic domain."""
    bFund = ctx.midiBin(n.midiPitch)
    loB, hiB = max(0, bFund - 1), min(ctx.nBins, bFund + 2)
    obsH1 = float(np.mean(ctx.Vo[loB:hiB, nf0:nf1])) + 1e-8
    predH1 = float(np.mean(ctx.vPred[loB:hiB, nf0:nf1])) + 1e-8
    if n.midiPitch <= 48:
        bH2 = ctx.hzBin(2.0 * float(librosa.midi_to_hz(n.midiPitch)))
        if 0 <= bH2 < ctx.nBins:
            lo2, hi2 = max(0, bH2 - 1), min(ctx.nBins, bH2 + 2)
            obsH2 = float(np.mean(ctx.Vo[lo2:hi2, nf0:nf1])) + 1e-8
            predH2 = float(np.mean(ctx.vPred[lo2:hi2, nf0:nf1])) + 1e-8
            return max(obsH1, 0.75 * obsH2), max(predH1, 0.75 * predH2), loB, hiB
    return obsH1, predH1, loB, hiB


def _spuriousRefPeak(
    ctx: _EigenContext, midiPitch: int, bf0: int, bf1: int, barPeakObs: float,
) -> float:
    """Register-aware reference peak: avoids comparing treble strings against +25 dB louder bass chords."""
    if midiPitch < 76:
        return barPeakObs
    bTreble = ctx.midiBin(72)
    if bTreble >= ctx.nBins:
        return barPeakObs
    treblePeak = float(np.max(ctx.Vo[bTreble:, bf0:bf1])) + 1e-8
    return min(barPeakObs, max(treblePeak, 0.15 * barPeakObs))


def _codecProtectedTreble(midiPitch: int, codecProfile: CodecProfile, codecBandwidthHz: float) -> bool:
    if codecProfile == "none":
        return False
    f0Hz = 440.0 * (2.0 ** ((float(midiPitch) - 69.0) / 12.0))
    kneeHz = resolveRobCodecBandwidthHz(codecProfile, 44100)
    return (2.0 * f0Hz) > min(kneeHz, 0.25 * float(codecBandwidthHz))


def _evaluateSpuriousNote(
    ctx: _EigenContext, rb: ResidualBar, nIdx: int, n: NoteEvent, barPeakObs: float, codecProfile: CodecProfile,
) -> SpuriousNoteEigenCandidate | None:
    if _codecProtectedTreble(n.midiPitch, codecProfile, ctx.codecBandwidthHz):
        return None
    rawV = int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity)
    nf0 = max(0, min(ctx.T - 1, int(round(n.onsetSec / ctx.fsec))))
    nf1 = max(nf0 + 2, min(ctx.T, int(round(min(n.offsetSec, n.onsetSec + 0.18) / ctx.fsec))))
    obsE, predE, _, _ = _observedNoteEnergy(ctx, n, nf0, nf1)
    expectedFloor = max(predE, (float(rawV) / 90.0) * 0.14 * barPeakObs)
    h1Rel = obsE / barPeakObs
    deficitDb = float(np.clip(20.0 * math.log10(obsE / max(1e-8, expectedFloor)), -30.0, 12.0))
    coh = _queryPitchCoherence(ctx, n.midiPitch, nf0, nf1, n.instrumentId)
    if not (math.isfinite(coh) and math.isfinite(deficitDb) and math.isfinite(h1Rel)):
        return None
    if rawV >= 65:
        isGhost = deficitDb <= -12.0 and h1Rel < 0.02 and coh < 0.48
    else:
        isGhost = (deficitDb <= -10.0 and h1Rel < 0.03) or (deficitDb <= -6.0 and h1Rel < 0.08 and coh < 0.58)
    if not isGhost:
        return None
    conf = float(np.clip(
        0.45 * min(1.0, abs(deficitDb) / 18.0) + 0.30 * (1.0 - min(1.0, h1Rel / 0.12)) + 0.25 * (1.0 - coh), 0.0, 0.99,
    ))
    return SpuriousNoteEigenCandidate(
        noteIndex=nIdx, measureNumber=rb.measureNumber, instrumentId=n.instrumentId, midiPitch=n.midiPitch,
        onsetSec=round(n.onsetSec, 4), offsetSec=round(n.offsetSec, 4), velocity=rawV, deficitDb=round(deficitDb, 2),
        h1SupportRatio=round(h1Rel, 4), phaseCoherence=round(coh, 3), confidence=round(conf, 3),
    )


def _dedupSpuriousCandidates(cands: list[SpuriousNoteEigenCandidate]) -> list[SpuriousNoteEigenCandidate]:
    """Deduplicate cross-bar `+-50ms` duplicate `noteIndex` hits keeping the strongest acoustic evidence."""
    ordered = sorted(cands, key=lambda s: (-s.confidence, s.deficitDb, s.noteIndex))
    seen: set[int] = set()
    unique: list[SpuriousNoteEigenCandidate] = []
    for s in ordered:
        if s.noteIndex not in seen:
            seen.add(s.noteIndex)
            unique.append(s)
    return unique


def _detectSpuriousInBar(
    ctx: _EigenContext, rb: ResidualBar, bf0: int, bf1: int, barNotesIndexed: list[tuple[int, NoteEvent]],
    codecProfile: CodecProfile, spuriousCands: list[SpuriousNoteEigenCandidate],
) -> None:
    """B. Negative eigenmode deficit (likely false-positive ghost notes)."""
    barPeakObs = float(np.max(ctx.Vo[:, bf0:bf1])) + 1e-8
    for nIdx, n in barNotesIndexed:
        refPeak = _spuriousRefPeak(ctx, n.midiPitch, bf0, bf1, barPeakObs)
        cand = _evaluateSpuriousNote(ctx, rb, nIdx, n, refPeak, codecProfile)
        if cand is not None:
            spuriousCands.append(cand)


def _pairSwapCandidates(
    spuriousCands: list[SpuriousNoteEigenCandidate],
    missingCands: list[MissingNoteEigenCandidate],
) -> list[PairedSwapEigenCandidate]:
    """C. Pair simultaneous (spurious, missing) candidates at +-1 semitone or +-12 octave (1-to-1 per noteIndex)."""
    pairedSwaps: list[PairedSwapEigenCandidate] = []
    usedMiss: set[int] = set()
    for sp in _dedupSpuriousCandidates(spuriousCands):
        bestMi: int | None = None
        bestDt = 0.095
        for mi, mc in enumerate(missingCands):
            if mi in usedMiss or abs(mc.measureNumber - sp.measureNumber) > 1 or abs(mc.midiPitch - sp.midiPitch) not in (1, 12):
                continue
            dt = abs(mc.onsetSec - sp.onsetSec)
            if dt <= bestDt:
                bestDt, bestMi = dt, mi
        if bestMi is None:
            continue
        usedMiss.add(bestMi)
        mc = missingCands[bestMi]
        dp = abs(mc.midiPitch - sp.midiPitch)
        pairedSwaps.append(PairedSwapEigenCandidate(
            noteIndex=sp.noteIndex, measureNumber=sp.measureNumber, instrumentId=sp.instrumentId,
            fromPitch=sp.midiPitch, toPitch=mc.midiPitch, swapKind="semitone" if dp == 1 else "octave",
            onsetSec=sp.onsetSec, offsetSec=sp.offsetSec, surplusDb=mc.surplusDb, deficitDb=sp.deficitDb,
            coherenceDelta=round(mc.phaseCoherence - sp.phaseCoherence, 3),
            confidence=round(min(0.99, 0.5 * (sp.confidence + mc.confidence) + 0.12), 3),
        ))
    pairedSwaps.sort(key=lambda sw: (-sw.confidence, -sw.surplusDb))
    return pairedSwaps


def _buildEigenContext(
    hotDb: HotSpectralDB, cqtCfg: CQTConfig, gn: GaussNewtonAcousticSolution,
    vObs: np.ndarray, vDry: np.ndarray, vWet: np.ndarray, weights: np.ndarray,
    keys: list[tuple[str, int]], wSustain: np.ndarray, recs: list | None = None,
    codecBandwidthHz: float = 13500.0,
) -> _EigenContext:
    """Build EQ- and gain-aligned predicted spectrogram with NaN/T==0 guards & robust active noiseFloor."""
    nBins = min(vObs.shape[0], vDry.shape[0], vWet.shape[0], len(hotDb.cqtFreqsHz), len(weights))
    T = min(vObs.shape[1], vDry.shape[1], vWet.shape[1])
    wPitch, pitchHasCol = _buildPitchEigenmodes(keys, wSustain, weights, nBins, recs=recs)
    fminHz = float(librosa.midi_to_hz(cqtCfg.fminMidi))
    if nBins <= 0 or T <= 0:
        empty = np.zeros((max(0, nBins), max(0, T)), dtype=np.float64)
        return _EigenContext(
            hotDb=hotDb, Vo=empty, vPred=empty, rSigned=empty, nBins=max(0, nBins), T=max(0, T),
            wPitch=wPitch, pitchHasCol=pitchHasCol, fsec=hotDb.frameDurationSec, fluxMed=0.1,
            noiseFloor=1e-5, bpo=float(cqtCfg.binsPerOctave), fminHz=fminHz, codecBandwidthHz=float(codecBandwidthHz),
        )
    Vo = np.maximum(0.0, np.nan_to_num(np.asarray(vObs[:nBins, :T], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0))
    Vd = np.maximum(0.0, np.nan_to_num(np.asarray(vDry[:nBins, :T], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0))
    Vw = np.maximum(0.0, np.nan_to_num(np.asarray(vWet[:nBins, :T], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0))
    eq = _cqt3bandEqCurve(hotDb.cqtFreqsHz[:nBins], gn.lowShelfDb, gn.midGainDb, gn.trebleShelfDb)[:, None]
    scaleRef = float(np.mean(Vo)) + 1e-8
    vPred = scaleRef * eq * (np.maximum(0.0, gn.alphaDry * (Vd / (float(np.mean(Vd)) + 1e-8)) + gn.betaWet * (Vw / (float(np.mean(Vw)) + 1e-8))) ** gn.velocityGamma)
    rSigned = (Vo - vPred) * weights[:nBins, None]
    flux = hotDb.transientFlux
    posFlux = flux[np.isfinite(flux) & (flux > 0)] if flux.size > 0 else np.empty(0)
    fluxMed = max(1e-5, float(np.median(posFlux)) if posFlux.size > 0 else 0.1)
    posVo = Vo[Vo > 1e-7]
    noiseFloor = max(1e-5, 0.02 * float(np.median(posVo))) if posVo.size > 0 else 1e-5
    return _EigenContext(
        hotDb=hotDb, Vo=Vo, vPred=vPred, rSigned=rSigned, nBins=nBins, T=T, wPitch=wPitch, pitchHasCol=pitchHasCol,
        fsec=hotDb.frameDurationSec, fluxMed=fluxMed, noiseFloor=noiseFloor, bpo=float(cqtCfg.binsPerOctave),
        fminHz=fminHz, codecBandwidthHz=float(codecBandwidthHz),
    )


def _captureEigenPitchEnergy(ctx: _EigenContext) -> np.ndarray:
    """H-08: Compress `[nBins, T_cqt]` Vo & vPred into finite float16-safe `[2, 88, T_cqt]` (~3.3 MB)."""
    out = np.zeros((2, 88, max(0, ctx.T)), dtype=np.float16)
    if ctx.T <= 0 or ctx.nBins <= 0:
        return out
    for pi in range(88):
        b = ctx.midiBin(21 + pi)
        lo, hi = max(0, b - 1), min(ctx.nBins, b + 2)
        voM = np.nan_to_num(np.mean(ctx.Vo[lo:hi, :], axis=0), nan=0.0, posinf=65000.0, neginf=0.0)
        vpM = np.nan_to_num(np.mean(ctx.vPred[lo:hi, :], axis=0), nan=0.0, posinf=65000.0, neginf=0.0)
        out[0, pi, :] = np.clip(voM, 0.0, 65000.0).astype(np.float16)
        out[1, pi, :] = np.clip(vpM, 0.0, 65000.0).astype(np.float16)
    return out


def analyzeEigenAnomaliesAndGaussNewton(
    graph: CandidateNoteGraph, hotDb: HotSpectralDB, preset: InstrumentationPreset, store: DeTailStore,
    cqtCfg: CQTConfig, codecProfile: CodecProfile = "social_lossy_mix", prior: OrchestrationPrior | None = None,
    flaggedBars: list[ResidualBar] | None = None, maxBarsToAudit: int | None = None,
    vSynDryOverride: np.ndarray | None = None, vSynWetOverride: np.ndarray | None = None, stateTensor: Any | None = None,
) -> EigenAnomalyReport:
    """Unified Hot Spectral Eigenmode + Inner Gauss-Newton Acoustic Analyzer (Zero-Audio-Egress safe)."""
    if (vSynDryOverride is None) != (vSynWetOverride is None):
        raise ValueError("vSynDryOverride and vSynWetOverride must both be provided or both None")
    instIds = [i.id for i in preset.instruments]
    multiBasis = store.loadMultiDynamicBasis(
        presetName=preset.name, instrumentIds=instIds, codecProfile=codecProfile, cqtCfg=cqtCfg,
    )
    wSustain, keys, recs, wTail = multiBasis.primaryLayer
    empLoaded = store.loadCodecWeights(preset.name, codecProfile, cqtCfg=cqtCfg) if codecProfile != "none" else None
    weights = computeCodecCqtWeights(cqtCfg, codecProfile, empiricalWeights=empLoaded[0] if empLoaded else None)

    vObs = hotDb.vCqt
    if vSynDryOverride is not None and vSynWetOverride is not None:
        vDry, vWet = np.asarray(vSynDryOverride, dtype=np.float64), np.asarray(vSynWetOverride, dtype=np.float64)
    else:
        vDry, vWet = _fastProjectGraphBasis(graph.notes, vObs, wSustain, wTail, keys, cqtCfg, multiBasis=multiBasis, hallProfile=graph.hallProfile)

    gn = optimizeContinuousAcousticsGaussNewton(
        vObs=vObs, vSynDry=vDry, vSynWet=vWet, cqtFreqsHz=hotDb.cqtFreqsHz, codecWeights=weights,
    )
    codecBwHz = float(getattr(stateTensor, "codecBandwidthHz", None) or (0.5 * float(cqtCfg.sampleRate) if codecProfile == "none" else 13500.0))
    ctx = _buildEigenContext(hotDb, cqtCfg, gn, vObs, vDry, vWet, weights, keys, wSustain, recs=recs, codecBandwidthHz=codecBwHz)
    if stateTensor is not None:
        stateTensor.eigenPitchEnergy = _captureEigenPitchEnergy(ctx)
        stateTensor.eigenFrameSec = float(ctx.fsec)
    auditBars = _selectAuditBars(graph, flaggedBars, maxBarsToAudit) if (ctx.T > 0 and ctx.nBins > 0) else []

    missingCands: list[MissingNoteEigenCandidate] = []
    spuriousCands: list[SpuriousNoteEigenCandidate] = []
    for rb in auditBars:
        bf0 = max(0, min(ctx.T - 1, int(round(rb.startSec / ctx.fsec))))
        bf1 = max(bf0 + 4, min(ctx.T, int(round(rb.endSec / ctx.fsec))))
        barNotesIndexed = [
            (idx, n) for idx, n in enumerate(graph.notes) if rb.startSec - 0.05 <= n.onsetSec < rb.endSec + 0.05
        ]
        _detectMissingInBar(ctx, rb, bf0, bf1, barNotesIndexed, preset, missingCands, prior=prior)
        _detectSpuriousInBar(ctx, rb, bf0, bf1, barNotesIndexed, codecProfile, spuriousCands)

    editCap = max(4, min(16, int(math.ceil(0.02 * max(1, len(graph.notes))))))
    missingCands.sort(key=lambda c: (-c.confidence, -c.surplusDb))
    spuriousCands = _dedupSpuriousCandidates(spuriousCands)
    pairedSwaps = _pairSwapCandidates(spuriousCands, missingCands)
    return EigenAnomalyReport(
        gaussNewton=gn, missingNoteCandidates=missingCands[:editCap], spuriousNoteCandidates=spuriousCands[:editCap],
        pairedSwapCandidates=pairedSwaps[: min(12, editCap)], barsAudited=len(auditBars),
    )
