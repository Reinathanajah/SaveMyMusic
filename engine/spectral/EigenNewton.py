from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import librosa
import numpy as np
from pydantic import BaseModel, Field

from engine.calibration.DeTailStore import DeTailStore
from engine.Config import CQTConfig
from engine.ingress.CodecProfile import CodecProfile, computeCodecCqtWeights
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent, ResidualBar
from engine.spectral.GaussNewtonSolver import (  # noqa: F401  (re-exported public API)
    GaussNewtonAcousticSolution,
    _cqt3bandEqCurve,
    _fastProjectGraphBasis,
    applyGaussNewtonToMixTarget,
    optimizeContinuousAcousticsGaussNewton,
)
from engine.spectral.HotSpectralDB import HotSpectralDB, buildHotSpectralDb  # noqa: F401


from engine.spectral.EigenModels import (  # noqa: F401  (re-exported public API)
    EigenAnomalyReport,
    MissingNoteEigenCandidate,
    PairedSwapEigenCandidate,
    SpuriousNoteEigenCandidate,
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
) -> tuple[np.ndarray, np.ndarray]:
    """Composite unit-L2 pitch eigenmode matrix W_pitch (n_bins x 88) across all preset instruments."""
    wPitch = np.zeros((nBins, 88), dtype=np.float64)
    pitchHasCol = np.zeros(88, dtype=bool)
    for colI, (_, p) in enumerate(keys):
        if 21 <= p <= 108:
            vec = wSustain[:nBins, colI].astype(np.float64) * weights[:nBins]
            nrm = float(np.linalg.norm(vec))
            if nrm > 1e-8:
                wPitch[:, p - 21] += vec / nrm
                pitchHasCol[p - 21] = True
    colNorms = np.linalg.norm(wPitch, axis=0)
    valid = colNorms > 1e-8
    wPitch[:, valid] /= colNorms[valid]
    return wPitch, pitchHasCol


def _selectAuditBars(
    graph: CandidateNoteGraph,
    flaggedBars: list[ResidualBar] | None,
    maxBarsToAudit: int,
) -> list[ResidualBar]:
    """Select top dirty bars (or synthetic 4-beat bars across the duration if none supplied)."""
    barsSrc = flaggedBars if flaggedBars is not None else graph.residualBars
    if barsSrc:
        auditBars = sorted(barsSrc, key=lambda b: -b.cqtResidual)[:maxBarsToAudit]
        auditBars.sort(key=lambda b: b.measureNumber)
        return auditBars
    barS = max(1.0, graph.timeSigNum * 60.0 / max(20.0, graph.tempoBpm))
    nB = max(1, int(math.ceil(graph.durationSec / barS)))
    return [
        ResidualBar(
            measureNumber=m + 1,
            startSec=m * barS,
            endSec=min(graph.durationSec, (m + 1) * barS),
            cqtResidual=0.5,
            confidence=0.5,
            flagged=True,
        )
        for m in range(min(nB, maxBarsToAudit))
    ]


def _missingAlreadyProposed(
    candPitch: int,
    tOn: float,
    rb: ResidualBar,
    barNotesIndexed: list[tuple[int, NoteEvent]],
    missingCands: list[MissingNoteEigenCandidate],
) -> bool:
    """Skip if this pitch already exists within +-0.22s OR was already proposed in this bar."""
    exists = any(abs(n.onsetSec - tOn) <= 0.22 and n.midiPitch == candPitch for _, n in barNotesIndexed)
    if exists:
        return True
    return any(
        c.measureNumber == rb.measureNumber and c.midiPitch == candPitch and abs(c.onsetSec - tOn) <= 0.45
        for c in missingCands
    )


def _isSympatheticOvertone(
    barNotesIndexed: list[tuple[int, NoteEvent]],
    candPitch: int,
    tOn: float,
) -> bool:
    """Candidate sits +12/+19/+24/+28/+31 above a loud, still-sounding active note."""
    return any(
        n.onsetSec <= tOn + 0.04
        and n.offsetSec + 0.8 >= tOn
        and (candPitch - n.midiPitch) in (12, 19, 24, 28, 31)
        for _, n in barNotesIndexed
    )


def _harmonicCombHits(ctx: _EigenContext, candPitch: int, absF0: int, absF1: int, barPeak: float) -> float:
    """Weighted H1 + H2 + H3 harmonic comb support."""
    hHits = 0.0
    f0Hz = float(librosa.midi_to_hz(candPitch))
    for hk, hw in ((1, 0.55), (2, 0.28), (3, 0.17)):
        bk = ctx.hzBin(f0Hz * hk)
        if 0 <= bk < ctx.nBins:
            loB, hiB = max(0, bk - 1), min(ctx.nBins, bk + 2)
            valHk = float(np.mean(np.max(ctx.Vo[loB:hiB, absF0:absF1], axis=0)))
            if valHk > 0.14 * barPeak:
                hHits += hw
    return hHits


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


def _suggestInstrument(preset: InstrumentationPreset, candPitch: int) -> str:
    """Assign best playable preset instrument by pitch range (RH vs LH for piano)."""
    ids = {i.id for i in preset.instruments}
    if "piano_rh" in ids and "piano_lh" in ids:
        return "piano_rh" if candPitch >= 60 else "piano_lh"
    playable = [i for i in preset.instruments if i.midiMin <= candPitch <= i.midiMax]
    return playable[0].id if playable else preset.instruments[0].id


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


def _evaluateMissingWindow(
    ctx: _EigenContext,
    rb: ResidualBar,
    eProj: np.ndarray,
    relF: int,
    winF: int,
    bf0: int,
    barPeak: float,
    barNotesIndexed: list[tuple[int, NoteEvent]],
    preset: InstrumentationPreset,
    missingCands: list[MissingNoteEigenCandidate],
    prior: OrchestrationPrior | None = None,
) -> MissingNoteEigenCandidate | None:
    subE = np.mean(eProj[:, relF : relF + winF], axis=1)
    bestPi = int(np.argmax(subE))
    if float(subE[bestPi]) < 3.5 * ctx.noiseFloor or not ctx.pitchHasCol[bestPi]:
        return None
    candPitch = 21 + bestPi
    absF0 = bf0 + relF
    absF1 = min(ctx.T, absF0 + winF)
    tOn = absF0 * ctx.fsec
    tOff = min(rb.endSec, tOn + max(0.18, winF * ctx.fsec))
    if _missingAlreadyProposed(candPitch, tOn, rb, barNotesIndexed, missingCands):
        return None

    # Sympathetic-overtone guard unless there is a sharp local transient flux jump >= 1.85x median
    fluxPeak = float(np.max(ctx.hotDb.transientFlux[max(0, absF0 - 1) : min(ctx.T, absF0 + 3)]))
    fluxRatio = fluxPeak / ctx.fluxMed
    if _isSympatheticOvertone(barNotesIndexed, candPitch, tOn) and fluxRatio < 1.85:
        return None

    # Require strong H1 + H2 + H3 harmonic comb support AND sinusoidal phase coherence!
    hHits = _harmonicCombHits(ctx, candPitch, absF0, absF1, barPeak)
    coh = ctx.hotDb.pitchPhaseCoherence(candPitch, absF0, absF1)
    if hHits < 0.65 or coh < 0.52 or fluxRatio < 1.15:
        return None
    surplusDb = _onsetSurplusDb(ctx, candPitch, absF0, absF1, barPeak)
    if surplusDb is None:
        return None

    suggInst = _suggestInstrument(preset, candPitch)
    priorAdj = _missingPriorAdjust(prior, suggInst, candPitch, tOn, barNotesIndexed)
    conf = float(np.clip(0.35 * min(1.0, surplusDb / 12.0) + 0.35 * hHits + 0.30 * coh + priorAdj, 0.0, 0.99))
    return MissingNoteEigenCandidate(
        measureNumber=rb.measureNumber,
        onsetSec=round(tOn, 4),
        offsetSec=round(max(tOn + 0.12, tOff), 4),
        midiPitch=candPitch,
        suggestedInstrumentId=suggInst,
        surplusDb=round(surplusDb, 2),
        harmonicCombScore=round(hHits, 3),
        phaseCoherence=round(coh, 3),
        transientFluxRatio=round(fluxRatio, 2),
        confidence=round(conf, 3),
    )


def _detectMissingInBar(
    ctx: _EigenContext,
    rb: ResidualBar,
    bf0: int,
    bf1: int,
    barNotesIndexed: list[tuple[int, NoteEvent]],
    preset: InstrumentationPreset,
    missingCands: list[MissingNoteEigenCandidate],
    prior: OrchestrationPrior | None = None,
) -> None:
    """A. Positive eigenmode surplus (likely missing notes) via beat-scale sub-windows (~0.35s)."""
    rPos = np.maximum(ctx.rSigned[:, bf0:bf1], 0.0)
    eProj = ctx.wPitch.T @ rPos
    barPeak = float(np.max(ctx.Vo[:, bf0:bf1])) + 1e-8
    winF = max(6, int(round(0.32 / ctx.fsec)))
    stepF = max(4, winF // 2)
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
    """Fundamental H1 (and H2 for low bass notes <= 45 whose energy peaks at H2) observed energy."""
    bFund = ctx.midiBin(n.midiPitch)
    loB, hiB = max(0, bFund - 1), min(ctx.nBins, bFund + 2)
    obsH1 = float(np.mean(ctx.Vo[loB:hiB, nf0:nf1])) + 1e-8
    obsE = obsH1
    if n.midiPitch <= 48:
        bH2 = ctx.hzBin(2.0 * float(librosa.midi_to_hz(n.midiPitch)))
        if 0 <= bH2 < ctx.nBins:
            obsH2 = float(np.mean(ctx.Vo[max(0, bH2 - 1) : min(ctx.nBins, bH2 + 2), nf0:nf1])) + 1e-8
            obsE = max(obsH1, 0.75 * obsH2)
    return obsE, obsH1, loB, hiB


def _evaluateSpuriousNote(
    ctx: _EigenContext,
    rb: ResidualBar,
    nIdx: int,
    n: NoteEvent,
    barPeakObs: float,
    codecProfile: CodecProfile,
) -> SpuriousNoteEigenCandidate | None:
    # Use immutable `raw_velocity` anchor (NOT post-GlobalController shaped velocity!)
    # so soft neural ghosts are never hidden by dynamic phrasing boosts. On lossy social/YouTube
    # codecs, skip extreme treble (>= F#6 / MIDI 90) where codec HF rolloff attenuates piano fundamentals.
    if codecProfile != "none" and n.midiPitch >= 90:
        return None
    rawV = int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity)
    nf0 = max(0, min(ctx.T - 1, int(round(n.onsetSec / ctx.fsec))))
    nf1 = max(nf0 + 2, min(ctx.T, int(round(min(n.offsetSec, n.onsetSec + 0.18) / ctx.fsec))))
    obsE, _, loB, hiB = _observedNoteEnergy(ctx, n, nf0, nf1)
    predE = float(np.mean(ctx.vPred[loB:hiB, nf0:nf1])) + 1e-8
    # Expected minimum acoustic floor for a genuinely struck note (works across all 88 keys)
    expectedFloor = max(predE, (float(rawV) / 90.0) * 0.14 * barPeakObs)
    h1Rel = obsE / barPeakObs
    deficitDb = float(np.clip(20.0 * math.log10(obsE / max(1e-8, expectedFloor)), -30.0, 12.0))
    coh = ctx.hotDb.pitchPhaseCoherence(n.midiPitch, nf0, nf1)

    # Strict physical ghost proof (B7 fix: do NOT skip loud rawV>=65 acoustic-vacuum ghosts!)
    if rawV >= 65:
        isGhost = deficitDb <= -12.0 and h1Rel < 0.02 and coh < 0.48
    else:
        isGhost = (deficitDb <= -10.0 and h1Rel < 0.03) or (deficitDb <= -6.0 and h1Rel < 0.08 and coh < 0.58)
    if not isGhost:
        return None
    conf = float(
        np.clip(
            0.45 * min(1.0, abs(deficitDb) / 18.0) + 0.30 * (1.0 - min(1.0, h1Rel / 0.12)) + 0.25 * (1.0 - coh),
            0.0,
            0.99,
        )
    )
    return SpuriousNoteEigenCandidate(
        noteIndex=nIdx,
        measureNumber=rb.measureNumber,
        instrumentId=n.instrumentId,
        midiPitch=n.midiPitch,
        onsetSec=round(n.onsetSec, 4),
        offsetSec=round(n.offsetSec, 4),
        velocity=rawV,
        deficitDb=round(deficitDb, 2),
        h1SupportRatio=round(h1Rel, 4),
        phaseCoherence=round(coh, 3),
        confidence=round(conf, 3),
    )


def _detectSpuriousInBar(
    ctx: _EigenContext,
    rb: ResidualBar,
    bf0: int,
    bf1: int,
    barNotesIndexed: list[tuple[int, NoteEvent]],
    codecProfile: CodecProfile,
    spuriousCands: list[SpuriousNoteEigenCandidate],
) -> None:
    """B. Negative eigenmode deficit (likely false-positive ghost notes)."""
    barPeakObs = float(np.max(ctx.Vo[:, bf0:bf1])) + 1e-8
    for nIdx, n in barNotesIndexed:
        cand = _evaluateSpuriousNote(ctx, rb, nIdx, n, barPeakObs, codecProfile)
        if cand is not None:
            spuriousCands.append(cand)


def _pairSwapCandidates(
    spuriousCands: list[SpuriousNoteEigenCandidate],
    missingCands: list[MissingNoteEigenCandidate],
) -> list[PairedSwapEigenCandidate]:
    """C. Pair simultaneous (spurious, missing) candidates at +-1 semitone or +-12 octave into swap diagnostics."""
    pairedSwaps: list[PairedSwapEigenCandidate] = []
    usedMiss: set[int] = set()
    for sp in spuriousCands:
        bestMi: int | None = None
        bestDt = 0.095
        for mi, mc in enumerate(missingCands):
            if mi in usedMiss or mc.measureNumber != sp.measureNumber:
                continue
            if abs(mc.midiPitch - sp.midiPitch) not in (1, 12):
                continue
            dt = abs(mc.onsetSec - sp.onsetSec)
            if dt <= bestDt:
                bestDt = dt
                bestMi = mi
        if bestMi is None:
            continue
        usedMiss.add(bestMi)
        mc = missingCands[bestMi]
        dp = abs(mc.midiPitch - sp.midiPitch)
        pairedSwaps.append(
            PairedSwapEigenCandidate(
                noteIndex=sp.noteIndex,
                measureNumber=sp.measureNumber,
                instrumentId=sp.instrumentId,
                fromPitch=sp.midiPitch,
                toPitch=mc.midiPitch,
                swapKind="semitone" if dp == 1 else "octave",
                onsetSec=sp.onsetSec,
                offsetSec=sp.offsetSec,
                surplusDb=mc.surplusDb,
                deficitDb=sp.deficitDb,
                coherenceDelta=round(mc.phaseCoherence - sp.phaseCoherence, 3),
                confidence=round(min(0.99, 0.5 * (sp.confidence + mc.confidence) + 0.12), 3),
            )
        )
    pairedSwaps.sort(key=lambda sw: (-sw.confidence, -sw.surplusDb))
    return pairedSwaps


def _buildEigenContext(
    graph: CandidateNoteGraph,
    hotDb: HotSpectralDB,
    cqtCfg: CQTConfig,
    gn: GaussNewtonAcousticSolution,
    vObs: np.ndarray,
    vDry: np.ndarray,
    vWet: np.ndarray,
    weights: np.ndarray,
    keys: list[tuple[str, int]],
    wSustain: np.ndarray,
) -> _EigenContext:
    """Build EQ- and gain-aligned predicted spectrogram for clean physical residual extraction."""
    nBins = min(vObs.shape[0], vDry.shape[0], vWet.shape[0])
    T = min(vObs.shape[1], vDry.shape[1], vWet.shape[1])
    Vo = vObs[:nBins, :T]
    eq = _cqt3bandEqCurve(hotDb.cqtFreqsHz[:nBins], gn.lowShelfDb, gn.midGainDb, gn.trebleShelfDb)[:, None]
    scaleRef = float(np.mean(Vo)) + 1e-8
    vdN = vDry[:nBins, :T] / (float(np.mean(vDry[:nBins, :T])) + 1e-8)
    vwN = vWet[:nBins, :T] / (float(np.mean(vWet[:nBins, :T])) + 1e-8)
    vPred = scaleRef * eq * (np.maximum(0.0, gn.alphaDry * vdN + gn.betaWet * vwN) ** gn.velocityGamma)
    rSigned = (Vo - vPred) * weights[:nBins, None]
    wPitch, pitchHasCol = _buildPitchEigenmodes(keys, wSustain, weights, nBins)
    flux = hotDb.transientFlux
    fluxMed = max(1e-5, float(np.median(flux[flux > 0])) if np.any(flux > 0) else 0.1)
    return _EigenContext(
        hotDb=hotDb,
        Vo=Vo,
        vPred=vPred,
        rSigned=rSigned,
        nBins=nBins,
        T=T,
        wPitch=wPitch,
        pitchHasCol=pitchHasCol,
        fsec=hotDb.frameDurationSec,
        fluxMed=fluxMed,
        noiseFloor=float(np.percentile(Vo, 25)) + 1e-6,
        bpo=float(cqtCfg.binsPerOctave),
        fminHz=float(librosa.midi_to_hz(cqtCfg.fminMidi)),
    )


def _captureEigenPitchEnergy(ctx: _EigenContext) -> np.ndarray:
    """H-08: Compress `[nBins, T_cqt]` Vo & vPred into `float16[2, 88, T_cqt]` (~3.3 MB)."""
    out = np.zeros((2, 88, ctx.T), dtype=np.float16)
    for pi in range(88):
        b = ctx.midiBin(21 + pi)
        lo, hi = max(0, b - 1), min(ctx.nBins, b + 2)
        out[0, pi, :] = np.mean(ctx.Vo[lo:hi, :], axis=0).astype(np.float16)
        out[1, pi, :] = np.mean(ctx.vPred[lo:hi, :], axis=0).astype(np.float16)
    return out


def analyzeEigenAnomaliesAndGaussNewton(
    graph: CandidateNoteGraph,
    hotDb: HotSpectralDB,
    preset: InstrumentationPreset,
    store: DeTailStore,
    cqtCfg: CQTConfig,
    codecProfile: CodecProfile = "social_lossy_mix",
    prior: OrchestrationPrior | None = None,
    flaggedBars: list[ResidualBar] | None = None,
    maxBarsToAudit: int = 12,
    vSynDryOverride: np.ndarray | None = None,
    vSynWetOverride: np.ndarray | None = None,
    stateTensor: Any | None = None,
) -> EigenAnomalyReport:
    """
    Unified Hot `float64` Reassigned-DFT Eigenmode + Inner Gauss-Newton Acoustic Analyzer:
      1. Projects current graph onto calibrated MuseSounds Core `DeTailStore` basis (or uses
         actual MuseSounds rendered dry/wet CQT if provided).
      2. Runs Inner Continuous Gauss-Newton (TRF) optimizer to fit optimal
         `(alpha_dry, beta_wet, low/mid/treble EQ, velocity_gamma)` with 0 LLM tokens.
      3. Computes signed EQ-aligned spectral residual `R = V_obs - V_pred` across top dirty bars
         and projects onto calibrated harmonic eigenmodes + `float64` phase coherence to emit:
           - Ranked `missing_note_candidates` (surplus `+dB`, H1..H3 comb, transient jump, sympathetic guard)
           - Ranked `spurious_note_candidates` (deficit `-dB`, absent H1, low phase coherence)
      4. Ready for Zero-Audio-Egress Outer `deepseek-reasoner` symbolic patching!
    """
    instIds = [i.id for i in preset.instruments]
    multiBasis = store.loadMultiDynamicBasis(
        presetName=preset.name,
        instrumentIds=instIds,
        codecProfile=codecProfile,
    )
    wSustain, keys, _, wTail = multiBasis.primaryLayer
    empLoaded = store.loadCodecWeights(preset.name, codecProfile) if codecProfile != "none" else None
    empW = empLoaded[0] if empLoaded is not None else None
    weights = computeCodecCqtWeights(cqtCfg, codecProfile, empiricalWeights=empW)

    vObs = hotDb.vCqt
    if vSynDryOverride is not None and vSynWetOverride is not None:
        vDry = np.asarray(vSynDryOverride, dtype=np.float64)
        vWet = np.asarray(vSynWetOverride, dtype=np.float64)
    else:
        vDry, vWet = _fastProjectGraphBasis(
            graph.notes, vObs, wSustain, wTail, keys, cqtCfg, multiBasis=multiBasis
        )

    # 1. Inner Continuous Gauss-Newton Optimizer
    gn = optimizeContinuousAcousticsGaussNewton(
        vObs=vObs,
        vSynDry=vDry,
        vSynWet=vWet,
        cqtFreqsHz=hotDb.cqtFreqsHz,
        codecWeights=weights,
    )
    ctx = _buildEigenContext(graph, hotDb, cqtCfg, gn, vObs, vDry, vWet, weights, keys, wSustain)
    if stateTensor is not None and getattr(stateTensor, "eigenPitchEnergy", None) is None:
        stateTensor.eigenPitchEnergy = _captureEigenPitchEnergy(ctx)
        stateTensor.eigenFrameSec = float(ctx.fsec)
    auditBars = _selectAuditBars(graph, flaggedBars, maxBarsToAudit)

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

    missingCands.sort(key=lambda c: (-c.confidence, -c.surplusDb))
    spuriousCands.sort(key=lambda s: (-s.confidence, s.deficitDb))
    pairedSwaps = _pairSwapCandidates(spuriousCands, missingCands)

    return EigenAnomalyReport(
        gaussNewton=gn,
        missingNoteCandidates=missingCands[:16],
        spuriousNoteCandidates=spuriousCands[:16],
        pairedSwapCandidates=pairedSwaps[:12],
        barsAudited=len(auditBars),
    )
