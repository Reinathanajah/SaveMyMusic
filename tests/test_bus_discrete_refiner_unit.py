from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from engine.calibration.DeTailBasis import MultiDynamicBasis
from engine.Config import CQTConfig
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import DeTailRecord, InstrumentationPreset, InstrumentSpec, NoteEvent
from engine.spectral.HotSpectralDB import HotSpectralDB
from engine.synthesis.BusDiscreteRefiner import (
    _findWeakestGhostCandidate,
    _localSwapBandDrop,
    _rankSwapCandidates,
    _RefineContext,
    _stage1PairedSwaps,
)
from engine.synthesis.BusModels import DualClockBusConfig, _InnerSolveResult
from engine.synthesis.BusPhysics import (
    _buildBarFactors,
    _hallDecayPerBin,
    _makeEqGainCurve,
    _midiToCqtBin,
)


def _mkHall(rt60: float = 0.8) -> HallAcousticProfile:
    return HallAcousticProfile(rt60Sec=rt60, hfDampingRatio=0.75, tuningCents=0.0)


def _mkTpl(p: int, cqtCfg: CQTConfig) -> np.ndarray:
    v = np.zeros(cqtCfg.nBins, dtype=np.float64)
    b0 = _midiToCqtBin(p, cqtCfg)
    for mult, amp in ((1, 1.0), (2, 0.45), (3, 0.22)):
        hb = int(round(b0 + cqtCfg.binsPerOctave * math.log2(mult)))
        if 0 <= hb < cqtCfg.nBins:
            v[hb] = amp
    return v / (float(np.linalg.norm(v)) + 1e-9)


def _mkBasis(specs: list[tuple[str, int, float]], cqtCfg: CQTConfig) -> MultiDynamicBasis:
    wSCols, wTCols, keys, recs = [], [], [], []
    for inst, p, snorm in specs:
        u = _mkTpl(p, cqtCfg)
        wSCols.append(u)
        wTCols.append(u * 0.5)
        keys.append((inst, p))
        recs.append(
            DeTailRecord(
                instrumentId=inst, midiPitch=p, dynamic="mf",
                spectralCentroidHz=440.0, attackRms=0.1, sustainRms=0.1,
                sustainCqtNorm=snorm, tailDecaySec=0.45, harmonicRatios=[1.0, 0.5],
            )
        )
    wS = np.column_stack(wSCols).astype(np.float64)
    wT = np.column_stack(wTCols).astype(np.float64)
    keyMap = {k: i for i, k in enumerate(keys)}
    pitchMap: dict[int, int] = {}
    for i, (_, p) in enumerate(keys):
        pitchMap.setdefault(p, i)
    return MultiDynamicBasis(
        presetName="test_orch", codecProfile="none", synTuningBins=0.0,
        layers={"mf": (wS, keys, recs, wT)},
        keyMaps={"mf": keyMap}, pitchMaps={"mf": pitchMap},
        dynAnchors=(("mf", 86.0),),
    )


def _mkHotDb(
    vCqt: np.ndarray, cqtCfg: CQTConfig,
    snrDb: np.ndarray | None = None, d2Phi: np.ndarray | None = None,
) -> HotSpectralDB:
    F, nT = vCqt.shape
    nMicro = max(2, nT * 2)
    snr = snrDb if snrDb is not None else np.full((88, nMicro), 18.0, dtype=np.float32)
    d2 = d2Phi if d2Phi is not None else np.zeros((88, nMicro), dtype=np.float32)
    return HotSpectralDB(
        sampleRate=cqtCfg.sampleRate, hopLength=cqtCfg.hopLength,
        frameDurationSec=cqtCfg.frameDurationSec,
        microHopLength=256, microFrameDurationSec=256.0 / float(cqtCfg.sampleRate),
        tuningBins=0.0, vCqt=vCqt.astype(np.float32),
        cqtFreqsHz=np.zeros(F, dtype=np.float32),
        pitchMagH1=np.zeros((88, nMicro), dtype=np.float32),
        pitchMagH2=np.zeros((88, nMicro), dtype=np.float32),
        pitchSnrDb=snr.astype(np.float32), pitchD2PhiS4=d2.astype(np.float32),
        pitchAttackFlux=np.zeros((88, nMicro), dtype=np.float32),
        transientFlux=np.ones(max(1, nT), dtype=np.float32),
    )


def _mkCtx(
    vObs: np.ndarray, hotDb: HotSpectralDB, mb: MultiDynamicBasis,
    cqtCfg: CQTConfig, preset: InstrumentationPreset | None = None,
) -> _RefineContext:
    F, tBar = vObs.shape
    hall = _mkHall()
    gF, _ = _hallDecayPerBin(F, cqtCfg.frameDurationSec, hall.rt60Sec, hall.hfDampingRatio)
    w = np.ones(F, dtype=np.float64)
    vCarry = np.zeros((F, tBar), dtype=np.float64)
    kwargs = dict(
        barStartSec=0.0, barEndSec=max(0.1, tBar * cqtCfg.frameDurationSec), barF0Global=0,
        vObsBar=vObs.astype(np.float64), hotDb=hotDb, carryVecIn=np.zeros(F),
        weights=w, calGainCurve=w, multiBasis=mb, cqtCfg=cqtCfg, hallProfile=hall,
        config=DualClockBusConfig(), eqTilt=0.0, gammaF=gF, gainCurve=_makeEqGainCurve(F, 0.0),
        yW=w[:, None] * vObs.astype(np.float64), vCarryRaw=vCarry, vCarryW=vCarry, tplCache={},
    )
    if preset is not None:
        kwargs["preset"] = preset
    return _RefineContext(**kwargs)  # type: ignore[arg-type]


def test_no_circular_import_with_bus_inner_solver_and_direct_hot_spectral_db() -> None:
    src = Path("engine/synthesis/BusDiscreteRefiner.py").read_text(encoding="utf-8")
    assert "from engine.spectral.HotSpectralDB import HotSpectralDB" in src
    assert "EigenNewton" not in src

    tree = ast.parse(src)
    importedModules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            importedModules.append(node.module)
        elif isinstance(node, ast.Import):
            importedModules.extend(a.name for a in node.names)
    assert all("BusInnerSolver" not in mod for mod in importedModules), (
        f"Circular import to BusInnerSolver still present: {importedModules}"
    )


def test_masked_by_chord_does_not_protect_sympathetic_overtone_ghosts() -> None:
    cqtCfg = CQTConfig()
    F, tBar = cqtCfg.nBins, 80
    fsec = cqtCfg.frameDurationSec
    # Bass C2 (36) played alone -> H2 naturally excites C3 (48 = +12) with ~15% energy & ~0.69 coherence
    vObs = np.zeros((F, tBar), dtype=np.float64)
    vObs[:, 10:70] += _mkTpl(36, cqtCfg)[:, None] * 2.0
    snr = np.full((88, tBar * 2), 10.0, dtype=np.float32)
    d2 = np.full((88, tBar * 2), 0.65, dtype=np.float32)
    hot = _mkHotDb(vObs, cqtCfg, snrDb=snr, d2Phi=d2)
    mb = _mkBasis([("piano_lh", 36, 2.0), ("piano_lh", 48, 1.0), ("piano_lh", 49, 1.0)], cqtCfg)
    ctx = _mkCtx(vObs, hot, mb, cqtCfg)

    notes = [
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=10 * fsec, offsetSec=70 * fsec, velocity=86),
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=10 * fsec, offsetSec=70 * fsec, velocity=86),
    ]
    cur = ctx.evalCandidate(notes)
    cur.sFinal = np.array([1.0, 0.01])

    # Sympathetic +12 overtone ghost C3 (48) MUST NOT be protected by maskedByChord!
    candOvertone = _findWeakestGhostCandidate(ctx, notes, cur, set())
    assert candOvertone is not None and candOvertone[0] == 1

    # Also test moderate energy (obsRatio ~ 0.28, coh ~ 0.69, sFinal=0.08):
    # Non-overtone 49 IS protected, whereas sympathetic +12 overtone 48 with identical energy/coh is NOT!
    vObsStrong = np.zeros((F, tBar), dtype=np.float64)
    vObsStrong[:, 10:70] += _mkTpl(36, cqtCfg)[:, None] * 2.0
    b48, b49 = _midiToCqtBin(48, cqtCfg), _midiToCqtBin(49, cqtCfg)
    peakVal = float(np.max(vObsStrong))
    vObsStrong[max(0, b48 - 1) : min(F, b48 + 2), 10:70] = 0.30 * peakVal
    vObsStrong[max(0, b49 - 1) : min(F, b49 + 2), 10:70] = 0.30 * peakVal
    hotS = _mkHotDb(vObsStrong, cqtCfg, snrDb=snr, d2Phi=d2)
    ctxS = _mkCtx(vObsStrong, hotS, mb, cqtCfg)

    notesOv = [notes[0], NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=10 * fsec, offsetSec=70 * fsec, velocity=86)]
    curOv = ctxS.evalCandidate(notesOv)
    curOv.sFinal = np.array([1.0, 0.08])
    assert _findWeakestGhostCandidate(ctxS, notesOv, curOv, set()) is not None

    notesNonOv = [notes[0], NoteEvent(instrumentId="piano_lh", midiPitch=49, onsetSec=10 * fsec, offsetSec=70 * fsec, velocity=86)]
    curNonOv = ctxS.evalCandidate(notesNonOv)
    curNonOv.sFinal = np.array([1.0, 0.08])
    assert _findWeakestGhostCandidate(ctxS, notesNonOv, curNonOv, set()) is None


def test_nominal_vhat_gauge_invariant_and_local_swap_band_drop_narrow_harmonics() -> None:
    cqtCfg = CQTConfig()
    F, tBar = cqtCfg.nBins, 60
    vObs = _mkTpl(60, cqtCfg)[:, None] * np.ones((1, tBar))
    mb = _mkBasis([("piano_rh", 48, 1.0), ("piano_rh", 60, 1.0)], cqtCfg)
    ctx = _mkCtx(vObs, _mkHotDb(vObs, cqtCfg), mb, cqtCfg)
    n60 = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.5, velocity=86)]
    solA = ctx.evalCandidate(n60)
    # Exact bilinear gauge transform: (2*sFinal, 0.5*alphaDry, 0.5*betaHall)
    solB = _InnerSolveResult(
        sFinal=solA.sFinal * 2.0, sNominal=solA.sNominal.copy(),
        residualHistory=list(solA.residualHistory), nominalResidual=solA.nominalResidual,
        finalResidual=solA.finalResidual, alphaDry=solA.alphaDry * 0.5,
        betaHall=solA.betaHall * 0.5, betaCarry=solA.betaCarry, eqTiltDb=solA.eqTiltDb,
        itersExecuted=solA.itersExecuted, stopReason=solA.stopReason, stateSignFlips=0,
        vHatUnweighted=np.empty((0, 0)), vSurrDryTail=np.empty((0, 0)), carryOut=np.empty(0), fac=solA.fac,
    )
    vhA = ctx.nominalVHat(solA)
    vhB = ctx.nominalVHat(solB)
    assert np.allclose(vhA, vhB, rtol=1e-5, atol=1e-6)

    # Narrow per-harmonic _localSwapBandDrop on octave swap 48 -> 60:
    # Adding huge unrelated energy at intermediate F#3 (54) must NOT change _localSwapBandDrop!
    n48 = [NoteEvent(instrumentId="piano_rh", midiPitch=48, onsetSec=0.0, offsetSec=0.5, velocity=86)]
    sol48 = ctx.evalCandidate(n48)
    dropClean = _localSwapBandDrop(ctx, sol48, solA, 48, 60, 0, 40)

    vObsPolluted = vObs.copy()
    b54 = _midiToCqtBin(54, cqtCfg)
    vObsPolluted[max(0, b54 - 1) : min(F, b54 + 2), 0:40] += 50.0
    ctxPolluted = _mkCtx(vObsPolluted, _mkHotDb(vObsPolluted, cqtCfg), mb, cqtCfg)
    dropPolluted = _localSwapBandDrop(ctxPolluted, sol48, solA, 48, 60, 0, 40)
    assert dropPolluted == pytest.approx(dropClean, abs=1e-4)


def test_rank_swap_candidates_respects_preset_range_and_allows_orchestral_unison() -> None:
    cqtCfg = CQTConfig()
    F, tBar = cqtCfg.nBins, 80
    orchPreset = InstrumentationPreset(
        name="orch_test",
        instruments=[
            InstrumentSpec(
                id="violin", name="Violin", abbreviation="Vln.", family="strings",
                musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=103,
            ),
            InstrumentSpec(
                id="flute", name="Flute", abbreviation="Fl.", family="woodwinds",
                musicxmlSound="wind.flutes.flute", midiProgram=74, midiMin=60, midiMax=96,
            ),
        ],
    )

    # (a) Violin G3 (55) MUST NOT swap below midiMin=55 to F#3 (54)
    vObsOor = np.zeros((F, tBar), dtype=np.float64)
    vObsOor[:, 5:70] += _mkTpl(60, cqtCfg)[:, None] * 1.5
    vObsOor[:, 5:70] += _mkTpl(54, cqtCfg)[:, None] * 1.5
    mbOor = _mkBasis([("violin", 55, 1.0), ("violin", 54, 1.0), ("violin", 60, 1.0)], cqtCfg)
    snrOor = np.full((88, tBar * 2), 20.0, dtype=np.float32)
    snrOor[55 - 21, :] = -10.0
    ctxOor = _mkCtx(vObsOor, _mkHotDb(vObsOor, cqtCfg, snrDb=snrOor), mbOor, cqtCfg, preset=orchPreset)
    nVln = [
        NoteEvent(instrumentId="violin", midiPitch=60, onsetSec=0.05, offsetSec=0.8, velocity=86),
        NoteEvent(instrumentId="violin", midiPitch=55, onsetSec=0.05, offsetSec=0.8, velocity=86),
    ]
    curOor = ctxOor.evalCandidate(nVln)
    outOor, _, _ = _stage1PairedSwaps(ctxOor, list(nVln), curOor)
    assert outOor[1].midiPitch >= 55

    # (b) Cross-instrument orchestral unison (Flute=72, Violin=71 -> 72) MUST be allowed!
    vObsUni = np.zeros((F, tBar), dtype=np.float64)
    vObsUni[:, 10:70] += _mkTpl(72, cqtCfg)[:, None] * 2.5
    mbUni = _mkBasis([("flute", 72, 1.0), ("violin", 71, 1.0), ("violin", 72, 1.0)], cqtCfg)
    snrUni = np.full((88, tBar * 2), 20.0, dtype=np.float32)
    snrUni[71 - 21, :] = -10.0
    ctxUni = _mkCtx(vObsUni, _mkHotDb(vObsUni, cqtCfg, snrDb=snrUni), mbUni, cqtCfg, preset=orchPreset)
    notesUni = [
        NoteEvent(instrumentId="flute", midiPitch=72, onsetSec=0.1, offsetSec=0.7, velocity=86),
        NoteEvent(instrumentId="violin", midiPitch=71, onsetSec=0.1, offsetSec=0.7, velocity=86),
    ]
    rankedUni = _rankSwapCandidates(ctxUni, notesUni, 1, notesUni[1], vObsUni, 8, 60)
    assert any(pCand == 72 for _, _, _, pCand in rankedUni)

    # Same-instrument duplicate (Violin=72 already exists) MUST still be blocked!
    notesSameInst = [
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.1, offsetSec=0.7, velocity=86),
        NoteEvent(instrumentId="violin", midiPitch=71, onsetSec=0.1, offsetSec=0.7, velocity=86),
    ]
    rankedSame = _rankSwapCandidates(ctxUni, notesSameInst, 1, notesSameInst[1], vObsUni, 8, 60)
    assert all(pCand != 72 for _, _, _, pCand in rankedSame)


def test_eval_candidate_callback_di_without_bus_inner_solver() -> None:
    cqtCfg = CQTConfig()
    F, tBar = cqtCfg.nBins, 40
    vObs = _mkTpl(60, cqtCfg)[:, None] * np.ones((1, tBar))
    mb = _mkBasis([("piano_rh", 60, 1.0)], cqtCfg)
    n60 = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.4, velocity=86)]
    calls: list[int] = []
    ctx = _mkCtx(vObs, _mkHotDb(vObs, cqtCfg), mb, cqtCfg)
    baseline = ctx.evalCandidate(n60)

    def customSolver(candNotes: list[NoteEvent]) -> _InnerSolveResult:
        calls.append(len(candNotes))
        return baseline

    ctx.solveCandidateFn = customSolver
    res = ctx.evalCandidate(n60)
    assert calls == [1]
    assert res is baseline



def test_strict_monotonicity_stage1_and_stage2_rejects_uphill_regression() -> None:
    from engine.synthesis.BusDiscreteRefiner import _evaluateSwapTrial, _stage2GhostPruning

    cqtCfg = CQTConfig()
    F, tBar = cqtCfg.nBins, 50
    vObs = _mkTpl(60, cqtCfg)[:, None] * np.ones((1, tBar))
    mb = _mkBasis([("piano_rh", 60, 1.0), ("piano_rh", 61, 1.0), ("piano_lh", 30, 1.0)], cqtCfg)
    ctx = _mkCtx(vObs, _mkHotDb(vObs, cqtCfg), mb, cqtCfg)

    # (a) Stage 1 MUST reject uphill finalResidual regression beyond +0.004 masked swap tolerance (0.3000 -> 0.3050)
    n60 = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.4, velocity=86)]
    solCur = ctx.evalCandidate(n60)
    solCur.finalResidual, solCur.nominalResidual, solCur.sFinal = 0.3000, 0.4000, np.array([0.2])
    solWorse = ctx.evalCandidate(n60)
    solWorse.finalResidual, solWorse.nominalResidual, solWorse.sFinal = 0.3050, 0.3800, np.array([0.9])
    ctx.solveCandidateFn = lambda cand: solWorse
    assert _evaluateSwapTrial(ctx, n60, 0, solCur, 0.2, 61, cohC=0.80, obsBoost=2.5, nf0L=0, nf1L=35) is None

    # (b) Stage 2 MUST reject uphill finalResidual regression (0.3000 -> 0.3024)
    notes2 = [
        NoteEvent(instrumentId="piano_lh", midiPitch=30, onsetSec=0.05, offsetSec=0.4, velocity=86),
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.05, offsetSec=0.4, velocity=86),
    ]
    ctx2 = _mkCtx(vObs, _mkHotDb(vObs, cqtCfg, snrDb=np.full((88, tBar * 2), -10.0, dtype=np.float32)), mb, cqtCfg)
    solBase = ctx2.evalCandidate(notes2)
    solBase.finalResidual, solBase.nominalResidual, solBase.sFinal = 0.3000, 0.4000, np.array([0.05, 1.0])
    solUp = ctx2.evalCandidate(notes2[1:])
    solUp.finalResidual, solUp.nominalResidual = 0.3024, 0.3800
    ctx2.solveFactorsFn = lambda fac: solUp
    out2, _, pruned2 = _stage2GhostPruning(ctx2, list(notes2), solBase)
    assert pruned2 == 0 and len(out2) == 2


def test_symmetric_1_note_ghost_pruning_swap_protection_and_treble_pitch_check() -> None:
    from engine.synthesis.BusDiscreteRefiner import _stage2GhostPruning

    cqtCfg = CQTConfig()
    F, tBar = cqtCfg.nBins, 60
    vObs = _mkTpl(60, cqtCfg)[:, None] * np.ones((1, tBar))
    mb = _mkBasis([("piano_lh", 30, 1.0), ("piano_rh", 60, 1.0), ("piano_rh", 76, 1.0)], cqtCfg)
    hot = _mkHotDb(vObs, cqtCfg, snrDb=np.full((88, tBar * 2), -10.0, dtype=np.float32))
    ctx = _mkCtx(vObs, hot, mb, cqtCfg)

    def mockSolve(fac):
        n = len(fac.sNominal)
        res = {2: 0.50, 1: 0.35, 0: 0.05}[n]
        return _InnerSolveResult(
            sFinal=np.full(n, 0.05, dtype=np.float64), sNominal=np.ones(n, dtype=np.float64),
            residualHistory=[res], nominalResidual=res, finalResidual=res,
            alphaDry=0.5, betaHall=0.0, betaCarry=1.0, eqTiltDb=0.0, itersExecuted=1,
            stopReason="hysteresis_converged", stateSignFlips=0,
            vHatUnweighted=np.empty((0, 0)), vSurrDryTail=np.empty((0, 0)), carryOut=np.empty(0), fac=fac,
        )

    ctx.solveFactorsFn = mockSolve

    # (a) 1 lone ghost note MUST be pruned symmetrically (no len<2 block!) — even if cur.fac is None!
    n1 = [NoteEvent(instrumentId="piano_lh", midiPitch=30, onsetSec=0.05, offsetSec=0.5, velocity=86)]
    c1 = ctx.evalCandidate(n1)
    c1.fac = None  # also verify cur.fac=None does not silently skip Stage 2
    out1, _, p1 = _stage2GhostPruning(ctx, list(n1), c1)
    assert p1 == 1 and len(out1) == 0

    # (b) Note freshly swapped in Stage 1 (source="hybrid_verified") MUST NOT be pruned in Stage 2!
    nSwapped = [
        NoteEvent(instrumentId="piano_lh", midiPitch=30, onsetSec=0.05, offsetSec=0.5, velocity=86, source="hybrid_verified"),
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.05, offsetSec=0.5, velocity=86),
    ]
    cSw = ctx.evalCandidate(nSwapped)
    cSw.sFinal = np.array([0.05, 1.0])
    outSw, _, pSw = _stage2GhostPruning(ctx, list(nSwapped), cSw)
    assert pSw == 0 and len(outSw) == 2

    # (c) isClearTrebleGhost (nomDrop=0.002 < pruneNominalDropMin=0.012) must NOT fire on bass MIDI 30,
    #     but DOES fire on treble MIDI 76!
    def smallDropSolve(fac):
        n = len(fac.sNominal)
        res = 0.400 if n == 2 else 0.398  # nomDrop = 0.002 < 0.012, finalResidual strictly drops!
        return _InnerSolveResult(
            sFinal=np.array([0.05, 1.0])[:n], sNominal=np.ones(n),
            residualHistory=[res], nominalResidual=res, finalResidual=res,
            alphaDry=1.0, betaHall=0.0, betaCarry=0.0, eqTiltDb=0.0, itersExecuted=1,
            stopReason="hysteresis_converged", stateSignFlips=0,
            vHatUnweighted=np.empty((0, 0)), vSurrDryTail=np.empty((0, 0)), carryOut=np.empty(0), fac=fac,
        )

    ctxSmall = _mkCtx(vObs, hot, mb, cqtCfg)
    ctxSmall.solveFactorsFn = smallDropSolve
    nBass = [
        NoteEvent(instrumentId="piano_lh", midiPitch=30, onsetSec=0.05, offsetSec=0.5, velocity=86),
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.05, offsetSec=0.5, velocity=86),
    ]
    cBass = ctxSmall.evalCandidate(nBass)
    _, _, pBass = _stage2GhostPruning(ctxSmall, list(nBass), cBass)
    assert pBass == 0

    nTreble = [
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=0.05, offsetSec=0.5, velocity=86),
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.05, offsetSec=0.5, velocity=86),
    ]
    cTreble = ctxSmall.evalCandidate(nTreble)
    _, _, pTreble = _stage2GhostPruning(ctxSmall, list(nTreble), cTreble)
    assert pTreble == 1


def test_stage1_no_premature_break_no_starvation_and_checks_top2() -> None:
    cqtCfg = CQTConfig()
    F, tBar = cqtCfg.nBins, 100
    fsec = cqtCfg.frameDurationSec

    # (a) No premature break on stale weakOrder: note 1 jumps to 0.80 after note 0 swaps, note 2 (64->65) still swapped!
    vObs = np.zeros((F, tBar), dtype=np.float64)
    vObs[:, 5:35] += _mkTpl(61, cqtCfg)[:, None] * 2.0
    vObs[:, 40:70] += _mkTpl(65, cqtCfg)[:, None] * 2.0
    mb = _mkBasis([("piano_rh", p, 1.0) for p in (60, 61, 64, 65, 72)], cqtCfg)
    ctx = _mkCtx(vObs, _mkHotDb(vObs, cqtCfg), mb, cqtCfg)
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=5 * fsec, offsetSec=35 * fsec, velocity=86),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=5 * fsec, offsetSec=35 * fsec, velocity=86),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=40 * fsec, offsetSec=70 * fsec, velocity=86),
    ]
    curInit = ctx.evalCandidate(notes)
    curInit.sFinal = np.array([0.05, 0.10, 0.15])
    curInit.finalResidual, curInit.nominalResidual = 0.80, 0.80

    def fakeSolve(candNotes):
        pitches = [x.midiPitch for x in candNotes]
        res = ctx.evalFactors(
            _buildBarFactors(
                candNotes, 0.0, tBar, ctx.yW, ctx.weights, ctx.gainCurve, mb, cqtCfg,
                hallProfile=ctx.hallProfile, gammaF=ctx.gammaF,
            )
        )
        if pitches == [61, 72, 64]:
            res.sFinal = np.array([1.0, 0.80, 0.15])
            res.finalResidual, res.nominalResidual = 0.45, 0.45
        elif pitches == [61, 72, 65]:
            res.sFinal = np.array([1.0, 0.80, 1.0])
            res.finalResidual, res.nominalResidual = 0.15, 0.15
        return res

    ctx.solveCandidateFn = fakeSolve
    outNotes, _, nSw = _stage1PairedSwaps(ctx, list(notes), curInit)
    assert nSw == 2
    assert [n.midiPitch for n in outNotes] == [61, 72, 65]

    # (b) No weakOrder[:3] starvation: 3 unswappable ghosts + 4th wrong note (60->61) MUST be swapped!
    vObsSt = np.zeros((F, tBar), dtype=np.float64)
    vObsSt[:, 10:80] += _mkTpl(61, cqtCfg)[:, None] * 2.0
    mbSt = _mkBasis([("piano_rh", p, 1.0) for p in (30, 35, 40, 60, 61)], cqtCfg)
    snrSt = np.full((88, tBar * 2), -10.0, dtype=np.float32)
    snrSt[61 - 21, :] = 20.0
    ctxSt = _mkCtx(vObsSt, _mkHotDb(vObsSt, cqtCfg, snrDb=snrSt), mbSt, cqtCfg)
    notesSt = [
        NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=0.1, offsetSec=0.8, velocity=86)
        for p in (30, 35, 40, 60)
    ]
    curSt = ctxSt.evalCandidate(notesSt)
    curSt.sFinal = np.array([0.0, 0.0, 0.0, 0.05])
    outSt, _, nSwSt = _stage1PairedSwaps(ctxSt, list(notesSt), curSt)
    assert nSwSt == 1 and outSt[3].midiPitch == 61

    # (c) Top-2 candidates: ranked[0] fails trial while ranked[1] succeeds -> ranked[1] MUST be accepted!
    vObsTop2 = np.zeros((F, tBar), dtype=np.float64)
    vObsTop2[:, 10:80] += _mkTpl(61, cqtCfg)[:, None] * 1.5
    b72 = _midiToCqtBin(72, cqtCfg)
    vObsTop2[b72, 10:80] += 2.0  # makes ranked[0]=72 beat ranked[1]=61 on raw spike
    mbTop2 = _mkBasis([("piano_rh", p, 1.0) for p in (60, 61, 72)], cqtCfg)
    snrT2 = np.full((88, tBar * 2), 20.0, dtype=np.float32)
    snrT2[60 - 21, :] = -10.0
    ctxT2 = _mkCtx(vObsTop2, _mkHotDb(vObsTop2, cqtCfg, snrDb=snrT2), mbTop2, cqtCfg)
    nT2 = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.1, offsetSec=0.8, velocity=86)]
    curT2 = ctxT2.evalCandidate(nT2)
    curT2.sFinal = np.array([0.05])
    curT2.finalResidual, curT2.nominalResidual = 0.70, 0.70

    def solveTop2(candNotes):
        res = ctxT2.evalFactors(
            _buildBarFactors(
                candNotes, 0.0, tBar, ctxT2.yW, ctxT2.weights, ctxT2.gainCurve, mbTop2, cqtCfg,
                hallProfile=ctxT2.hallProfile, gammaF=ctxT2.gammaF,
            )
        )
        if candNotes[0].midiPitch == 72:
            res.finalResidual, res.nominalResidual = 0.75, 0.75  # ranked[0] rejected!
        else:
            res.finalResidual, res.nominalResidual = 0.20, 0.20  # ranked[1]=61 accepted!
        return res

    ctxT2.solveCandidateFn = solveTop2
    outT2, _, nSwT2 = _stage1PairedSwaps(ctxT2, list(nT2), curT2)
    assert nSwT2 == 1 and outT2[0].midiPitch == 61


def test_no_id_dedup_no_inplace_mutation_tbar0_nan_and_silent_window() -> None:
    from engine.synthesis.BusDiscreteRefiner import _stage2GhostPruning

    # (a) Zero id(...) calls in BusDiscreteRefiner.py
    src = Path("engine/synthesis/BusDiscreteRefiner.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    idCalls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "id"
    ]
    assert idCalls == [], "BusDiscreteRefiner must not use id(obj) for deduplication"

    cqtCfg = CQTConfig()
    F, tBar = cqtCfg.nBins, 50
    vObs = _mkTpl(60, cqtCfg)[:, None] * np.ones((1, tBar))
    mb = _mkBasis([("piano_rh", 60, 1.0)], cqtCfg)
    ctx = _mkCtx(vObs, _mkHotDb(vObs, cqtCfg), mb, cqtCfg)
    n60 = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.05, offsetSec=0.4, velocity=86)]

    # (b) ensureMaterialized MUST NOT mutate caller's solveCur in-place!
    callerSolve = ctx.evalCandidate(n60)
    assert callerSolve.vHatUnweighted.size == 0
    matSolve = ctx.ensureMaterialized(callerSolve)
    assert matSolve.vHatUnweighted.size > 0
    assert callerSolve.vHatUnweighted.size == 0

    # (c) tBar == 0 MUST NOT crash Stage 1 or Stage 2!
    vObs0 = np.zeros((F, 0), dtype=np.float64)
    ctx0 = _mkCtx(vObs0, _mkHotDb(vObs0, cqtCfg), mb, cqtCfg)
    c0 = ctx0.evalCandidate(n60)
    c0.sFinal = np.array([0.05])
    outS1, _, sw0 = _stage1PairedSwaps(ctx0, list(n60), c0)
    outS2, _, pr0 = _stage2GhostPruning(ctx0, list(n60), c0)
    assert sw0 == 0 and pr0 == 0 and len(outS1) == 1 and len(outS2) == 1

    # (d) NaN in vObsBar MUST NOT bypass protection in _findWeakestGhostCandidate!
    vObsNan = vObs.copy()
    vObsNan[0, 10] = float("nan")
    ctxNan = _mkCtx(vObsNan, _mkHotDb(vObs, cqtCfg), mb, cqtCfg)
    cNan = ctx.evalCandidate(n60)
    cNan.sFinal = np.array([0.05])
    assert _findWeakestGhostCandidate(ctxNan, n60, cNan, set()) is None

    # (e) localWindowResidual on silent window (vObs==0) with huge ghost vHat MUST return > 0.0 (not false 0.0!)
    vObsSil = np.zeros((F, tBar), dtype=np.float64)
    ctxSil = _mkCtx(vObsSil, _mkHotDb(vObsSil, cqtCfg), mb, cqtCfg)
    assert ctxSil.localWindowResidual(np.full((F, tBar), 5.0), 0, 10, 0, 20) > 0.5
    assert ctxSil.localWindowResidual(np.zeros((F, tBar)), 0, 10, 0, 20) == 0.0


def test_rf2b3_16_bdr_instrument_pitch_bounds_ssot_and_reject_unknown_with_preset() -> None:
    """[RF2B3-16] BDR uses SSOT pitch bounds (contrabassoon/english_horn) and rejects unknown instruments when preset is given."""
    from engine.Schema import InstrumentationPreset, InstrumentSpec
    import engine.synthesis.BusDiscreteRefiner as bdr

    assert bdr._instrumentPitchBounds("contrabassoon", None) == (22, 58)
    assert bdr._instrumentPitchBounds("english_horn", None) == (52, 81)
    assert bdr._instrumentPitchBounds("bass_clarinet", None) == (38, 84)
    soloVln = InstrumentationPreset(
        name="solo_violin",
        instruments=[
            InstrumentSpec(
                id="violin", name="Violin", abbreviation="Vln.", family="strings",
                musicxmlSound="strings.violin", midiProgram=41, clefSign="G", clefLine=2, midiMin=55, midiMax=93,
            )
        ],
    )
    assert bdr._instrumentPitchBounds("tuba", soloVln) == (1, 0)
    assert bdr._instrumentPitchBounds("violin", soloVln) == (55, 93)


def test_rf2b3_05_refine_dirty_bar_carryover_no_double_gain_curve() -> None:
    """[RF2B3-05] `_refineDirtyBarDiscrete` must use `weights[:, None] * vCarryRaw` (zero double EQ gainCurve)."""
    from engine.synthesis.BusDiscreteRefiner import _refineDirtyBarDiscrete
    from engine.synthesis.BusPhysics import _buildCarryoverMatrix, _hallDecayPerBin

    cqtCfg = CQTConfig()
    F, tBar = int(cqtCfg.nBins), 40
    hall = HallAcousticProfile(rt60Sec=1.2, wetDryRatio=0.35, hfDampingRatio=0.75)
    gammaF, _ = _hallDecayPerBin(F, cqtCfg.frameDurationSec, hall.rt60Sec, hall.hfDampingRatio)
    # Uniform carry-in vector already carrying Bar m-1 EQ; Bar m has eqTiltDb=+6.0 dB and pure carryover vObs=vCarryRaw
    carryIn = np.ones(F, dtype=np.float64)
    vCarryRaw = _buildCarryoverMatrix(carryIn, gammaF, tBar)
    vObs = vCarryRaw.copy()
    weights = np.ones(F, dtype=np.float64)
    calGain = np.ones(F, dtype=np.float64)
    mb = _mkBasis([("piano_rh", 76, 1.0)], cqtCfg)
    hot = _mkHotDb(vObs, cqtCfg, snrDb=np.full((88, tBar * 2), -12.0, dtype=np.float32))
    ghost = NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=0.05, offsetSec=0.35, velocity=86)
    initSolve = _InnerSolveResult(
        sFinal=np.array([0.02], dtype=np.float64),
        sNominal=np.ones(1, dtype=np.float64),
        residualHistory=[0.8],
        nominalResidual=0.8,
        finalResidual=0.8,
        alphaDry=0.0,
        betaHall=0.0,
        betaCarry=0.5,
        eqTiltDb=6.0,
        itersExecuted=1,
        stopReason="hysteresis_converged",
        stateSignFlips=0,
        vHatUnweighted=np.zeros((F, tBar), dtype=np.float64),
        vSurrDryTail=np.zeros((F, tBar), dtype=np.float64),
        carryOut=np.zeros(F, dtype=np.float64),
        fac=None,
    )

    _, matSolve, _, _, _ = _refineDirtyBarDiscrete(
        barNotes=[ghost],
        solveCur=initSolve,
        barStartSec=0.0,
        barEndSec=tBar * cqtCfg.frameDurationSec,
        barF0Global=0,
        vObsBar=vObs,
        hotDb=hot,
        carryVecIn=carryIn,
        weights=weights,
        calGainCurve=calGain,
        multiBasis=mb,
        cqtCfg=cqtCfg,
        hallProfile=hall,
        config=DualClockBusConfig(enableDiscreteRefinement=True, enableEqTilt=True),
    )
    assert matSolve.betaCarry == pytest.approx(1.0, abs=1e-4), f"Double EQ gain corrupted gamma={matSolve.betaCarry:.4f}"
    matRes = float(np.linalg.norm(vObs - matSolve.vHatUnweighted) / (np.linalg.norm(vObs) + 1e-9))
    assert matRes < 1e-6, f"Double EQ gain on vCarryW caused materialized_res={matRes:.6f}"


def test_ghp33_masked_swap_tolerance_accepts_within_004_and_rejects_above() -> None:
    """[GHP-33] Stage 1 restores +0.004 masked swap tolerance on nomDrop>=0.018 while still rejecting >+0.004."""
    from engine.synthesis.BusDiscreteRefiner import _evaluateSwapTrial

    cqtCfg = CQTConfig()
    F, tBar = cqtCfg.nBins, 50
    vObs = _mkTpl(60, cqtCfg)[:, None] * np.ones((1, tBar))
    mb = _mkBasis([("piano_rh", 60, 1.0), ("piano_rh", 61, 1.0)], cqtCfg)
    ctx = _mkCtx(vObs, _mkHotDb(vObs, cqtCfg), mb, cqtCfg)
    n60 = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.4, velocity=86)]
    solCur = ctx.evalCandidate(n60)
    solCur.finalResidual, solCur.nominalResidual, solCur.sFinal = 0.3000, 0.4000, np.array([0.2])

    solTol = ctx.evalCandidate(n60)
    solTol.finalResidual, solTol.nominalResidual, solTol.sFinal = 0.3039, 0.3800, np.array([0.9])
    ctx.solveCandidateFn = lambda cand: solTol
    assert _evaluateSwapTrial(ctx, n60, 0, solCur, 0.2, 61, cohC=0.80, obsBoost=2.5, nf0L=0, nf1L=35) is not None

    solOver = ctx.evalCandidate(n60)
    solOver.finalResidual, solOver.nominalResidual, solOver.sFinal = 0.3050, 0.3800, np.array([0.9])
    ctx.solveCandidateFn = lambda cand: solOver
    assert _evaluateSwapTrial(ctx, n60, 0, solCur, 0.2, 61, cohC=0.80, obsBoost=2.5, nf0L=0, nf1L=35) is None


def test_cp1a_r01_solve_factors_local_enforces_lnorm_banach_contraction() -> None:
    """[CP1A R-01] _solveFactorsLocal delegates to _solveFromFactors with lNorm spectral bound (identical parity)."""
    from engine.synthesis.BusGramSolver import _solveFactorsLocal, _solveFromFactors

    cqtCfg = CQTConfig()
    F, tBar = cqtCfg.nBins, 60
    vObs = (_mkTpl(60, cqtCfg) + _mkTpl(72, cqtCfg))[:, None] * np.ones((1, tBar))
    mb = _mkBasis([("piano_rh", 60, 1.0), ("piano_rh", 72, 1.0)], cqtCfg)
    ctx = _mkCtx(vObs, _mkHotDb(vObs, cqtCfg), mb, cqtCfg)
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.6, velocity=86),
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.6, velocity=86),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=0.6, velocity=86),
    ]
    fac = _buildBarFactors(
        notes, 0.0, tBar, ctx.yW, ctx.weights, ctx.gainCurve, mb, cqtCfg,
        hallProfile=ctx.hallProfile, gammaF=ctx.gammaF,
    )
    cfg = DualClockBusConfig(dampingLambda=0.5, operatorStepGamma=1.5, maxInnerIters=12)
    resLocal = _solveFactorsLocal(fac, ctx.yW, ctx.vCarryW, ctx.vCarryRaw, ctx.gainCurve, ctx.gammaF, cfg, 0.0)
    resCanon = _solveFromFactors(
        fac, ctx.yW, ctx.vCarryW, ctx.vCarryRaw, ctx.gainCurve, ctx.gammaF, cfg, 0.0, materializeSpec=False,
    )
    assert np.allclose(resLocal.sFinal, resCanon.sFinal, atol=1e-9)
    assert resLocal.finalResidual <= resLocal.nominalResidual + 1e-7
    assert resLocal.stateSignFlips == resCanon.stateSignFlips


