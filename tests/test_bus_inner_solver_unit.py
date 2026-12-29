from __future__ import annotations

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from engine.calibration.DeTailStore import DeTailStore, MultiDynamicBasis
from engine.Config import CQTConfig
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import DeTailRecord, NoteEvent
import engine.synthesis.BusInnerSolver as bis
from engine.synthesis.BusModels import (
    DualClockBusConfig,
    FrozenBarNuisanceState,
    RobGateVerdict,
    _InnerSolveResult,
)


def _buildBasis(dbPath: Path, cqtCfg: CQTConfig) -> MultiDynamicBasis:
    store = DeTailStore(dbPath)
    nBins = int(cqtCfg.nBins)
    items: list[tuple[DeTailRecord, np.ndarray, np.ndarray]] = []
    for pitch in (60, 67, 72):
        f0 = 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))
        baseBin = int(round((pitch - int(cqtCfg.fminMidi)) * (cqtCfg.binsPerOctave / 12.0)))
        vec = np.zeros(nBins, dtype=np.float32)
        for mult, amp in ((1, 1.0), (2, 0.45)):
            hb = int(round(baseBin + cqtCfg.binsPerOctave * math.log2(mult)))
            if 0 <= hb < nBins:
                vec[hb] = float(amp)
        vec /= float(np.linalg.norm(vec)) + 1e-9
        rec = DeTailRecord(
            instrumentId="piano_rh",
            midiPitch=pitch,
            dynamic="mf",
            sampleRate=cqtCfg.sampleRate,
            nCqtBins=nBins,
            spectralCentroidHz=f0 * 1.2,
            attackRms=0.2,
            sustainRms=0.15,
            sustainCqtNorm=1.0,
            tailDecaySec=0.35,
        )
        items.append((rec, vec, (vec * 0.6).astype(np.float32)))
    store.upsertMany("solo_piano", items)
    return store.loadMultiDynamicBasis("solo_piano", ["piano_rh"], codecProfile="none", cqtCfg=cqtCfg)


def test_empty_bar_result_returns_independent_s_final_and_s_nominal(tmp_path: Path) -> None:
    """`_emptyBarResult` must return distinct `sFinal` and `sNominal` arrays (no shared alias)."""
    cqtCfg = CQTConfig()
    F, T = int(cqtCfg.nBins), 20
    basis = _buildBasis(tmp_path / "empty_cal.sqlite", cqtCfg)
    hallProf = HallAcousticProfile(rt60Sec=0.4, wetDryRatio=0.1, hfDampingRatio=0.8)
    gammaF, hfCurve = bis._hallDecayPerBin(F, cqtCfg.frameDurationSec, hallProf.rt60Sec, hallProf.hfDampingRatio)
    fac = bis._buildBarFactors(
        barNotes=[], barStartSec=0.0, tBar=T, yW=np.zeros((F, T)),
        weights=np.ones(F), gainCurve=np.ones(F), multiBasis=basis, cqtCfg=cqtCfg,
        hallProfile=hallProf, gammaF=gammaF, hfCurve=hfCurve,
    )
    res = bis._emptyBarResult(
        fac=fac, yW=np.zeros((F, T)), vCarryW=np.zeros((F, T)), vCarryRaw=np.zeros((F, T)),
        gainCurve=np.ones(F), gammaF=gammaF, eqTiltDb=0.0,
    )
    assert res.sFinal is not res.sNominal


def test_capture_frozen_bar_nuisance_gauge_invariant_and_sets_baseline_jrob() -> None:
    """`captureFrozenBarNuisance` normalizes bilinear gauge `(k*s, alpha/k, beta/k)` and populates `baselineJRob`."""
    F, T = 32, 16
    vHat = np.ones((F, T), dtype=np.float64) * 0.5
    cal = np.ones(F, dtype=np.float64)
    carry = np.zeros(F, dtype=np.float64)

    solveUnit = _InnerSolveResult(
        sFinal=np.array([1.0, 1.0]), sNominal=np.array([1.0, 1.0]),
        residualHistory=[0.25, 0.20], nominalResidual=0.25, finalResidual=0.20,
        alphaDry=1.0, betaHall=0.30, betaCarry=0.10, eqTiltDb=0.0,
        itersExecuted=1, stopReason="hysteresis_converged", stateSignFlips=0,
        vHatUnweighted=vHat, vSurrDryTail=vHat, carryOut=carry,
    )
    solveScaled = _InnerSolveResult(
        sFinal=np.array([2.5, 2.5]), sNominal=np.array([1.0, 1.0]),
        residualHistory=[0.25, 0.20], nominalResidual=0.25, finalResidual=0.20,
        alphaDry=0.4, betaHall=0.12, betaCarry=0.10, eqTiltDb=0.0,
        itersExecuted=1, stopReason="hysteresis_converged", stateSignFlips=0,
        vHatUnweighted=vHat, vSurrDryTail=vHat, carryOut=carry,
    )

    fUnit = bis.captureFrozenBarNuisance(1, 0.0, 2.0, solveUnit, carry, cal)
    fScaled = bis.captureFrozenBarNuisance(1, 0.0, 2.0, solveScaled, carry, cal)
    assert fScaled.alphaDry == pytest.approx(fUnit.alphaDry, rel=1e-6)
    assert fScaled.betaHall == pytest.approx(fUnit.betaHall, rel=1e-6)
    assert fUnit.baselineJRob == pytest.approx(0.25, abs=1e-6)

    # Empty 0-frame vHat must NOT produce NaN diag0
    solveEmptyFrames = _InnerSolveResult(
        sFinal=np.array([1.0]), sNominal=np.array([1.0]),
        residualHistory=[0.1], nominalResidual=0.1, finalResidual=0.1,
        alphaDry=1.0, betaHall=0.1, betaCarry=0.0, eqTiltDb=0.0,
        itersExecuted=0, stopReason="empty_bar_carryover", stateSignFlips=0,
        vHatUnweighted=np.zeros((F, 0)), vSurrDryTail=np.zeros((F, 0)), carryOut=carry,
    )
    fEmpty = bis.captureFrozenBarNuisance(1, 0.0, 2.0, solveEmptyFrames, carry, cal)
    assert np.all(np.isfinite(fEmpty.diag0))


def test_run_inner_fast_bus_bar_forwards_rob_context_and_reuses_tpl_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`runInnerFastBusBar` forwards `preset`, `s0ByNoteKey`, `nextBarContext` to ROB and shares `tplCache`."""
    cqtCfg = CQTConfig()
    F, T = int(cqtCfg.nBins), 90
    basis = _buildBasis(tmp_path / "rob_fwd.sqlite", cqtCfg)
    hallProf = HallAcousticProfile(rt60Sec=0.4, wetDryRatio=0.1, hfDampingRatio=0.8)
    hotDb = SimpleNamespace(vCqt=np.ones((F, T), dtype=np.float64) * 0.5)
    weights = np.ones(F, dtype=np.float64)
    n0 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.05, offsetSec=0.60, velocity=86)
    n1 = NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=0.05, offsetSec=0.60, velocity=86)

    def _fakeRefine(**kwargs):
        cand = [n0]
        refSolve = _InnerSolveResult(
            sFinal=np.array([1.0]), sNominal=np.array([1.0]),
            residualHistory=[0.40, 0.15], nominalResidual=0.18, finalResidual=0.15,
            alphaDry=0.95, betaHall=0.15, betaCarry=0.05, eqTiltDb=0.0,
            itersExecuted=2, stopReason="hysteresis_converged", stateSignFlips=1,
            vHatUnweighted=np.zeros((F, T)), vSurrDryTail=np.zeros((F, T)),
            carryOut=np.zeros(F), fac=kwargs["solveCur"].fac,
        )
        return cand, refSolve, 1, 0, 0

    capturedRob: dict = {}

    def _fakeRob(**kwargs):
        capturedRob.update(kwargs)
        verdict = RobGateVerdict(
            committed=True, g1GlobalPass=True, g2NarrowbandPass=True,
            g3PlayabilityPass=True, g4CarryInPass=True,
            jRobBase=0.4, jRobSpec=0.2, deltaJRob=0.2,
            rCqtFrozenBase=0.4, rCqtFrozenSpec=0.2,
        )
        return verdict, np.zeros(F, dtype=np.float64)

    import engine.synthesis.BusDiscreteRefiner as bdr

    monkeypatch.setattr(bdr, "_refineDirtyBarDiscrete", _fakeRefine)
    monkeypatch.setattr(bis, "evaluateRob4Gate", _fakeRob)

    sentinelPreset = SimpleNamespace(name="solo_piano")
    sentinelS0 = {(60, 2): 4.5, (67, 2): -3.2}
    sentinelNext = ([n0], np.zeros((F, 10)), FrozenBarNuisanceState(
        measureNumber=2, startSec=1.0, endSec=2.0, alphaDry=1.0, betaHall=0.1,
        betaCarry=0.1, eqTiltDb=0.0, gainCurve=np.ones(F), carryIn=np.zeros(F),
        carryOut=np.zeros(F), diag0=np.ones(F), baselineResidual=0.2,
    ))
    sharedCache: dict = {}
    cfg = DualClockBusConfig(
        dirtyBarThreshold=0.05, enableDiscreteRefinement=True, enableEqTilt=False, enableFrozenRob=True
    )

    outNotes, trace, solveOut = bis.runInnerFastBusBar(
        barNotes=[n0, n1], measureNumber=1, barStartSec=0.0, barEndSec=1.0,
        hotDb=hotDb, multiBasis=basis, cqtCfg=cqtCfg, hallProfile=hallProf,
        weights=weights, config=cfg,
        preset=sentinelPreset, s0ByNoteKey=sentinelS0, nextBarContext=sentinelNext, tplCache=sharedCache,
    )
    assert capturedRob["preset"] is sentinelPreset
    assert capturedRob["s0ByNoteKey"] is sentinelS0
    assert capturedRob["nextBarContext"] is sentinelNext
    assert len(sharedCache) > 0

    # No Frankenstein trace: committed solve carries solveRef's history, iters, stopReason, signFlips, fac!
    assert len(outNotes) == 1
    assert solveOut.residualHistory == [0.40, 0.15]
    assert solveOut.itersExecuted == 2
    assert solveOut.stopReason == "hysteresis_converged"
    assert solveOut.stateSignFlips == 1
    assert solveOut.fac is not None
    assert trace.residualHistory[-1] == pytest.approx(trace.finalResidual, abs=1e-4)


def test_run_inner_fast_bus_bar_rollback_and_dirty_unfrozen_consistency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ROB rollback restores Pass-1 notes/trace cleanly; dirty bars with refinement off are not marked `frozen=True`."""
    cqtCfg = CQTConfig()
    F, T = int(cqtCfg.nBins), 90
    basis = _buildBasis(tmp_path / "rob_rb.sqlite", cqtCfg)
    hallProf = HallAcousticProfile(rt60Sec=0.4, wetDryRatio=0.1, hfDampingRatio=0.8)
    hotDb = SimpleNamespace(vCqt=np.ones((F, T), dtype=np.float64) * 0.5)
    weights = np.ones(F, dtype=np.float64)
    n0 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.05, offsetSec=0.60, velocity=86)
    n1 = NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=0.05, offsetSec=0.60, velocity=86)

    # Case 1: Dirty bar with enableDiscreteRefinement=False -> dirty=True, frozen=False
    cfgOff = DualClockBusConfig(dirtyBarThreshold=0.05, enableDiscreteRefinement=False, enableEqTilt=False)
    _, traceOff, _ = bis.runInnerFastBusBar(
        barNotes=[n0, n1], measureNumber=1, barStartSec=0.0, barEndSec=1.0,
        hotDb=hotDb, multiBasis=basis, cqtCfg=cqtCfg, hallProfile=hallProf, weights=weights, config=cfgOff,
    )
    assert traceOff.dirty is True
    assert traceOff.frozen is False

    # Case 2: ROB rejects refinement -> full rollback of notes & counts
    def _fakeRefine(**kwargs):
        refSolve = _InnerSolveResult(
            sFinal=np.array([1.0]), sNominal=np.array([1.0]),
            residualHistory=[0.10], nominalResidual=0.10, finalResidual=0.10,
            alphaDry=1.0, betaHall=0.1, betaCarry=0.0, eqTiltDb=0.0,
            itersExecuted=1, stopReason="hysteresis_converged", stateSignFlips=0,
            vHatUnweighted=np.zeros((F, T)), vSurrDryTail=np.zeros((F, T)), carryOut=np.zeros(F),
        )
        return [n0], refSolve, 1, 0, 0

    def _rejectRob(**kwargs):
        verdict = RobGateVerdict(
            committed=False, g1GlobalPass=False, g2NarrowbandPass=True,
            g3PlayabilityPass=True, g4CarryInPass=True,
            jRobBase=0.4, jRobSpec=0.45, deltaJRob=-0.05,
            rCqtFrozenBase=0.4, rCqtFrozenSpec=0.45, rejectReason="g1_insufficient_jrob_drop",
        )
        return verdict, np.zeros(F, dtype=np.float64)

    import engine.synthesis.BusDiscreteRefiner as bdr

    monkeypatch.setattr(bdr, "_refineDirtyBarDiscrete", _fakeRefine)
    monkeypatch.setattr(bis, "evaluateRob4Gate", _rejectRob)
    cfgRob = DualClockBusConfig(
        dirtyBarThreshold=0.05, enableDiscreteRefinement=True, enableEqTilt=False, enableFrozenRob=True
    )
    outRb, traceRb, solveRb = bis.runInnerFastBusBar(
        barNotes=[n0, n1], measureNumber=1, barStartSec=0.0, barEndSec=1.0,
        hotDb=hotDb, multiBasis=basis, cqtCfg=cqtCfg, hallProfile=hallProf, weights=weights, config=cfgRob,
    )
    assert len(outRb) == 2
    assert traceRb.noteCountAfter == 2
    assert traceRb.notesPruned == 0 and traceRb.notesSwapped == 0 and traceRb.notesAdded == 0
    assert traceRb.finalResidual == pytest.approx(solveRb.finalResidual, abs=1e-4)
    assert traceRb.residualHistory[-1] == pytest.approx(traceRb.finalResidual, abs=1e-4)


def test_spectral_input_nan_inf_and_shape_guards_fail_loud(tmp_path: Path) -> None:
    """NaN/Inf, mismatched vector lengths, and empty/out-of-range `hotDb` bars must raise `ValueError`."""
    cqtCfg = CQTConfig()
    F, T = int(cqtCfg.nBins), 40
    basis = _buildBasis(tmp_path / "guard_cal.sqlite", cqtCfg)
    hallProf = HallAcousticProfile(rt60Sec=0.4, wetDryRatio=0.1, hfDampingRatio=0.8)
    cfg = DualClockBusConfig(enableDiscreteRefinement=False, enableEqTilt=False)
    n0 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.05, offsetSec=0.4, velocity=86)

    badObs = np.ones((F, T), dtype=np.float64)
    badObs[0, 0] = float("nan")
    with pytest.raises(ValueError):
        bis._solveInnerKrasnoselskiiMann(
            [n0], 0.0, badObs, np.zeros(F), np.ones(F), np.ones(F), basis, cqtCfg, hallProf, cfg
        )

    badW = np.ones(F, dtype=np.float64)
    badW[1] = float("inf")
    with pytest.raises(ValueError):
        bis._solveInnerKrasnoselskiiMann(
            [n0], 0.0, np.ones((F, T)), np.zeros(F), badW, np.ones(F), basis, cqtCfg, hallProf, cfg
        )

    with pytest.raises(ValueError):
        bis._solveInnerKrasnoselskiiMann(
            [n0], 0.0, np.ones((F, T)), np.zeros(F - 1), np.ones(F), np.ones(F), basis, cqtCfg, hallProf, cfg
        )

    emptyHotDb = SimpleNamespace(vCqt=np.zeros((F, 0), dtype=np.float64))
    with pytest.raises(ValueError):
        bis.runInnerFastBusBar(
            [n0], 1, 0.0, 1.0, emptyHotDb, basis, cqtCfg, hallProf, np.ones(F), config=cfg
        )


def test_no_circular_bus_discrete_refiner_import_no_double_eq_and_cc_hygiene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify no top-level import of `BusDiscreteRefiner`, no double `_hallDecayPerBin` in EQ, and CC<=15 / camelCase."""
    srcPath = Path("engine/synthesis/BusInnerSolver.py")
    src = srcPath.read_text(encoding="utf-8")
    tree = ast.parse(src)

    # No top-level circular import of BusDiscreteRefiner
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "engine.synthesis.BusDiscreteRefiner":
            raise AssertionError("Top-level circular import of BusDiscreteRefiner still present!")

    # Naming hygiene: no G_11 / G_12 / G_22 / G_3 variables
    badNames = {"G_11", "G_12", "G_22", "G_3"}
    foundBad = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in badNames}
    assert not foundBad, f"Non-camelCase Gram locals remain: {foundBad}"

    # Complexity gate: every function CC <= 15
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            cc = (
                1
                + sum(isinstance(n, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.With, ast.IfExp, ast.comprehension)) for n in ast.walk(node))
                + sum(len(n.values) - 1 for n in ast.walk(node) if isinstance(n, ast.BoolOp))
            )
            assert cc <= 15, f"{node.name} has McCabe CC={cc} > 15"

    # _maybeApplyEqTilt must call _hallDecayPerBin at most ONCE (no double compute!)
    cqtCfg = CQTConfig()
    F, T = int(cqtCfg.nBins), 50
    basis = _buildBasis(tmp_path / "eq_once.sqlite", cqtCfg)
    hallProf = HallAcousticProfile(rt60Sec=0.4, wetDryRatio=0.1, hfDampingRatio=0.8)
    cfg = DualClockBusConfig(enableDiscreteRefinement=False, enableEqTilt=True, maxEqTiltDb=6.0)
    n0 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.05, offsetSec=0.45, velocity=86)
    n1 = NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.05, offsetSec=0.45, velocity=86)
    weights = np.ones(F, dtype=np.float64)
    cal = np.ones(F, dtype=np.float64)
    carry = np.zeros(F, dtype=np.float64)

    # Synthesize tilted observation (+4 dB)
    baseSolve = bis._solveInnerKrasnoselskiiMann(
        [n0, n1], 0.0, np.ones((F, T)) * 0.2, carry, weights, cal, basis, cqtCfg, hallProf, cfg
    )
    tiltedObs = bis._makeEqGainCurve(F, 4.0)[:, None] * (baseSolve.vHatUnweighted + 0.05)
    solve0 = bis._solveInnerKrasnoselskiiMann(
        [n0, n1], 0.0, tiltedObs, carry, weights, cal, basis, cqtCfg, hallProf, cfg
    )

    calls = 0
    origHallDecay = bis._hallDecayFromProfile

    def _countingHallDecay(*args, **kwargs):
        nonlocal calls
        calls += 1
        return origHallDecay(*args, **kwargs)

    monkeypatch.setattr(bis, "_hallDecayFromProfile", _countingHallDecay)
    bis._maybeApplyEqTilt(
        solve0, [n0, n1], 0.0, tiltedObs, carry, weights, cal, basis, cqtCfg, hallProf, cfg, {}
    )
    assert calls <= 1, f"_maybeApplyEqTilt computed _hallDecayFromProfile {calls} times (expected <= 1)"


def test_rf2b3_08_inner_solver_forwards_preset_and_guards_nonfinite_bar_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[RF2B3-08] Forward `preset` into `_refineDirtyBarDiscrete` and raise `ValueError` on `inf`/`nan` bar bounds."""
    from engine.Schema import InstrumentationPreset, InstrumentSpec
    from engine.spectral.HotSpectralDB import HotSpectralDB
    import engine.synthesis.BusDiscreteRefiner as bdr

    cqtCfg = CQTConfig()
    F, T = int(cqtCfg.nBins), 50
    fsec = float(cqtCfg.frameDurationSec)
    vObs = np.ones((F, T), dtype=np.float32) * 0.2
    nMicro = max(2, T * 2)
    hotDb = HotSpectralDB(
        sampleRate=cqtCfg.sampleRate, hopLength=cqtCfg.hopLength, frameDurationSec=fsec,
        microHopLength=256, microFrameDurationSec=256.0 / float(cqtCfg.sampleRate),
        tuningBins=0.0, vCqt=vObs, cqtFreqsHz=np.zeros(F, dtype=np.float32),
        pitchMagH1=np.zeros((88, nMicro), dtype=np.float32),
        pitchMagH2=np.zeros((88, nMicro), dtype=np.float32),
        pitchSnrDb=np.full((88, nMicro), 10.0, dtype=np.float32),
        pitchD2PhiS4=np.zeros((88, nMicro), dtype=np.float32),
        pitchAttackFlux=np.zeros((88, nMicro), dtype=np.float32),
        transientFlux=np.zeros(T, dtype=np.float32),
    )

    # [RF2B3-08b] Non-finite barEndSec/barStartSec MUST raise ValueError (not OverflowError!)
    with pytest.raises(ValueError):
        bis._sliceValidatedBarObs(hotDb, 0.0, float("inf"), fsec)
    with pytest.raises(ValueError):
        bis._sliceValidatedBarObs(hotDb, 0.0, float("nan"), fsec)
    with pytest.raises(ValueError):
        bis._sliceValidatedBarObs(hotDb, float("nan"), 1.0, fsec)

    # [RF2B3-08a] runInnerFastBusBar must forward `preset=soloVln` to `_refineDirtyBarDiscrete`
    soloVln = InstrumentationPreset(
        name="solo_violin",
        instruments=[
            InstrumentSpec(
                id="violin", name="Violin", abbreviation="Vln.", family="strings",
                musicxmlSound="strings.violin", midiProgram=41, clefSign="G", clefLine=2, midiMin=55, midiMax=93,
            )
        ],
    )
    basis = _buildBasis(tmp_path / "rf2b3_08.sqlite", cqtCfg)
    hallProf = HallAcousticProfile(rt60Sec=0.4, wetDryRatio=0.1, hfDampingRatio=0.8)
    weights = np.ones(F, dtype=np.float64)
    seenPresets: list[object] = []
    origRefine = bdr._refineDirtyBarDiscrete

    def _spyRefine(*args, **kwargs):
        seenPresets.append(kwargs.get("preset"))
        return origRefine(*args, **kwargs)

    monkeypatch.setattr(bdr, "_refineDirtyBarDiscrete", _spyRefine)
    notes = [
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.05, offsetSec=0.40, velocity=84),
        NoteEvent(instrumentId="violin", midiPitch=93, onsetSec=0.05, offsetSec=0.40, velocity=84),
    ]
    cfg = DualClockBusConfig(
        dirtyBarThreshold=0.05, enableDiscreteRefinement=True, enableFrozenRob=False, enableEqTilt=False,
    )
    outNotes, _, _ = bis.runInnerFastBusBar(
        barNotes=notes, measureNumber=1, barStartSec=0.0, barEndSec=T * fsec,
        hotDb=hotDb, multiBasis=basis, cqtCfg=cqtCfg, hallProfile=hallProf,
        weights=weights, config=cfg, preset=soloVln,
    )
    assert seenPresets == [soloVln], f"preset was not forwarded to _refineDirtyBarDiscrete: {seenPresets}"
    assert len(outNotes) > 0 and all(55 <= n.midiPitch <= 93 for n in outNotes), f"Violin swapped outside [55..93]: {outNotes}"
