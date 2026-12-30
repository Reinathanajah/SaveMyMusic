"""Fail-loud RED->GREEN verification suite for W4D2-11: Monotonic DualClockBus, Candidate Grid API, EigenNewton & Acyclic DAG."""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import engine.coupled.CoupledGraphRunner as runner_mod
import engine.synthesis.BusFeatureExtract as bfe_mod
import engine.synthesis.BusOuterLoop as outer_mod
from engine.calibration.DeTailBasis import MultiDynamicBasis
from engine.Config import CQTConfig, EngineConfig, loadPreset
from engine.coupled.CoupledGraphRunner import TWELVE_WAVE_SPECS, runCoupled12WaveGraph, validateTwelveWaveDag
from engine.coupled.StateTensor import SINGLE_WRITER_OWNERS, FrozenBarNuisance, StateTensor
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import CandidateNoteGraph, DeTailRecord, MixerSolution, NoteEvent, ResidualBar, StructureMap
from engine.spectral.EigenNewton import _EigenContext, _evaluateSpuriousNote, _selectAuditBars, _suggestInstrument
from engine.spectral.HotSpectralDB import HotSpectralDB
from engine.synthesis.BusFeatureExtract import extractBusCandidateGridFeatures
from engine.synthesis.BusInnerSolver import captureFrozenBarNuisance
from engine.synthesis.BusModels import BusBarTrace, DualClockBusConfig, RobConfig, _InnerSolveResult
from engine.synthesis.BusPhysics import _midiToCqtBin
from engine.synthesis.BusRobGate import _checkGate2AddNote, computeJRob, computeMicroFluxResidual


def _mkNote(pitch: int, on: float, off: float, inst: str = "piano_rh", vel: int = 84) -> NoteEvent:
    return NoteEvent(
        instrumentId=inst, midiPitch=pitch, onsetSec=on, offsetSec=off,
        velocity=vel, rawVelocity=vel, rawDurationSec=round(off - on, 4), confidence=0.9,
    )


def test_w4d2_11_jrob_fixed_denominator_monotonicity_velocity_flux_and_bowed_archetype() -> None:
    """[PROD-19/DQ24/DQ68] Fixed baseline denominator makes TP addition lower J_ROB & deletion raise J_ROB; vel=1 gets low flux credit; bowed G2 uses steady SNR."""
    dt = 256.0 / 44100.0
    flux = np.zeros((88, 350), dtype=np.float32)
    flux[60 - 21, int(round(0.2 / dt))] = 10.0
    hot = SimpleNamespace(
        pitchAttackFlux=flux,
        microFrameDurationSec=dt,
        pitchAttackJumpDb=lambda _p, _t: 0.5,
        pitchTonalMetrics=lambda _p, _t0, _t1, archetype="hammered_plucked_poly": (0.2, 12.0, 1.0),
    )
    robCfg = RobConfig(lambdaFlux=0.0, lambdaMdl=0.0, lambdaCrf=0.025, tauS0Floor=4.0)
    base5 = [_mkNote(60 + i, 0.2 * (i + 1), 0.2 * (i + 1) + 0.3) for i in range(5)]
    tpNote = _mkNote(72, 1.4, 1.7)
    s0Map = {(n.midiPitch, int(round(n.onsetSec / 0.025))): 6.0 for n in base5}
    s0Map[(72, int(round(1.4 / 0.025)))] = 3.5

    jBase = computeJRob(base5, 0.0, 2.0, 0.20, hot, s0Map, robCfg, nBaselineNotes=len(base5))
    jAdd = computeJRob(base5 + [tpNote], 0.0, 2.0, 0.20, hot, s0Map, robCfg, nBaselineNotes=len(base5))
    jDel = computeJRob(base5[:-1], 0.0, 2.0, 0.20, hot, s0Map, robCfg, nBaselineNotes=len(base5))
    assert jAdd < jBase, f"Adding TP s0=+3.5 to mean +6.0 bar MUST lower J_ROB: {jBase:.6f} -> {jAdd:.6f}"
    assert jDel > jBase, f"Deleting TP s0=+6.0 from bar MUST raise J_ROB: {jBase:.6f} -> {jDel:.6f}"

    rLoud = computeMicroFluxResidual([_mkNote(60, 0.2, 0.5, vel=90)], 0.0, 2.0, hot)
    rGhost1 = computeMicroFluxResidual([_mkNote(60, 0.2, 0.5, vel=1)], 0.0, 2.0, hot)
    assert rGhost1 > rLoud + 0.30, f"vel=1 ghost got undeserved full flux credit: loud={rLoud:.4f}, vel1={rGhost1:.4f}"

    cqtCfg = CQTConfig()
    vObs = np.ones((cqtCfg.nBins, 40), dtype=np.float64)
    okPiano, _ = _checkGate2AddNote(
        _mkNote(60, 0.2, 0.5), 0.0, vObs, np.zeros_like(vObs), vObs, hot, cqtCfg, None,
        RobConfig(tauFluxDb=3.0), archetype="hammered_plucked_poly",
    )
    okBowed, _ = _checkGate2AddNote(
        _mkNote(60, 0.2, 0.5, inst="violin"), 0.0, vObs, np.zeros_like(vObs), vObs, hot, cqtCfg, None,
        RobConfig(tauFluxDb=3.0), archetype="bowed_strings",
    )
    assert okPiano is False and okBowed is True


def test_w4d2_11_obs_floored_diag0_cow_round2_carryin_and_outer_breaker(monkeypatch: pytest.MonkeyPatch) -> None:
    """[PROD-37/DQ14/DQ25/DQ93] Surplus missing-note bin keeps diag0 >= 1.0; Round-2 CoW never mutates carryInByBar; >50% rollback trips breaker."""
    F, T = 32, 20
    vHat = np.ones((F, T), dtype=np.float64) * 1.0
    vHat[10, :] = 0.01
    vObs = np.ones((F, T), dtype=np.float64) * 1.0
    vObs[10, :] = 2.0
    sol = _InnerSolveResult(
        sFinal=np.ones(1), sNominal=np.ones(1), residualHistory=[0.3], nominalResidual=0.3, finalResidual=0.3,
        alphaDry=1.0, betaHall=0.1, betaCarry=0.0, eqTiltDb=0.0, itersExecuted=1,
        stopReason="hysteresis_converged", stateSignFlips=0, vHatUnweighted=vHat, vSurrDryTail=vHat, carryOut=np.zeros(F),
    )
    frozen = captureFrozenBarNuisance(1, 0.0, 1.0, sol, np.zeros(F), np.ones(F), vObsBar=vObs)
    assert float(frozen.diag0[10]) >= 1.0, f"Missing-note surplus bin downweighted below 1.0: {frozen.diag0[10]}"

    cqtCfg = CQTConfig()
    Fn = cqtCfg.nBins
    hotDb = SimpleNamespace(vCqt=np.ones((Fn, 120), dtype=np.float64))
    carryIn = {1: np.zeros(Fn), 2: np.full(Fn, 1.5)}
    carry2Before = carryIn[2].copy()
    barTraces = {
        1: BusBarTrace(measureNumber=1, startSec=0.0, endSec=2.0, noteCountBefore=1, noteCountAfter=1, dirty=True, frozen=False, nominalResidualBefore=0.8, nominalResidualAfter=0.5, initialResidual=0.8, finalResidual=0.5, residualHistory=[0.8, 0.5], stopReason="max_iters"),
        2: BusBarTrace(measureNumber=2, startSec=2.0, endSec=4.0, noteCountBefore=1, noteCountAfter=1, dirty=True, frozen=False, nominalResidualBefore=0.8, nominalResidualAfter=0.5, initialResidual=0.8, finalResidual=0.5, residualHistory=[0.8, 0.5], stopReason="max_iters"),
    }
    slv1 = _InnerSolveResult(sFinal=np.ones(1), sNominal=np.ones(1), residualHistory=[0.8, 0.4], nominalResidual=0.4, finalResidual=0.4, alphaDry=1.0, betaHall=0.0, betaCarry=0.0, eqTiltDb=0.0, itersExecuted=1, stopReason="max_iters", stateSignFlips=0, vHatUnweighted=np.zeros((Fn, 10)), vSurrDryTail=np.zeros((Fn, 10)), carryOut=np.full(Fn, 9.0))
    monkeypatch.setattr(outer_mod, "runInnerFastBusBar", lambda **kw: (list(kw["barNotes"]), barTraces[kw["measureNumber"]].model_copy(update={"nominalResidualAfter": 0.4}), slv1))
    outer_mod._runOuterRound2Repass(
        selected=[(0.8, 1, 0.0, 2.0), (0.8, 2, 2.0, 4.0)],
        barNotesInit={1: [_mkNote(60, 0.1, 1.0)], 2: [_mkNote(64, 2.1, 3.0)]},
        barNotesRefined={1: [_mkNote(60, 0.1, 1.0)], 2: [_mkNote(64, 2.1, 3.0)]},
        barTraces=barTraces, barSolves={1: slv1, 2: slv1}, carryInByBar=carryIn,
        prevNotesInByBar={1: [], 2: []}, gCal=np.ones(Fn), hotDb=hotDb, multiBasis=None,  # type: ignore[arg-type]
        cqtCfg=cqtCfg, hallProfile=HallAcousticProfile(rt60Sec=0.8, hfDampingRatio=0.75),
        weights=np.ones(Fn), cfg=DualClockBusConfig(enableOuterMs4=True, maxOuterRounds=2),
    )
    assert np.array_equal(carryIn[2], carry2Before), "Round-2 mutated caller carryInByBar[2] in-place before rollback check!"

    monkeypatch.setattr(outer_mod, "_evaluateMs4CqtWithHallOperator", lambda _v, vA, *_a, **_k: float(vA[0, 0]))
    t3 = {m: BusBarTrace(measureNumber=m, startSec=float(m - 1), endSec=float(m), noteCountBefore=1, noteCountAfter=1, dirty=True, frozen=False, nominalResidualBefore=0.8, nominalResidualAfter=0.5, initialResidual=0.8, finalResidual=0.5, residualHistory=[0.8, 0.5], stopReason="max_iters", notesPruned=1) for m in (1, 2, 3)}
    bInit = {m: [_mkNote(60, float(m - 1) + 0.1, float(m) - 0.1)] for m in (1, 2, 3)}
    bRef = {m: [] for m in (1, 2, 3)}
    chk, rb = outer_mod._verifyAndCommitOuterBars(
        selected=[(0.8, 1, 0.0, 1.0), (0.8, 2, 1.0, 2.0), (0.8, 3, 2.0, 3.0)],
        ms4ResBefore={1: 0.4, 2: 0.4, 3: 0.4},
        ms4AfterCqts={1: np.full((Fn, 10), 0.7), 2: np.full((Fn, 10), 0.7), 3: np.full((Fn, 10), 0.2)},
        barNotesInit=bInit, barNotesRefined=bRef, barTraces=t3,
        carryInByBar={m: np.zeros(Fn) for m in (1, 2, 3)}, hotDb=hotDb, weights=np.ones(Fn),  # type: ignore[arg-type]
        cqtCfg=cqtCfg, hallProfile=HallAcousticProfile(rt60Sec=0.8, hfDampingRatio=0.75),
        cfg=DualClockBusConfig(outerRollbackTol=0.002),
    )
    assert chk == 3 and rb == 3 and all(t3[m].outerRolledBack for m in (1, 2, 3))


def test_w4d2_11_candidate_grid_features_zero_km_and_eigen_proportional_quota(monkeypatch: pytest.MonkeyPatch) -> None:
    """[LIVE-09/PROD-61/DQ66] extractBusCandidateGridFeatures scores missing candidates without runInnerFastBusBar; EigenNewton scales quota & codecBwHz."""
    cqtCfg = CQTConfig()
    F, nT = int(cqtCfg.nBins), 100
    vCqt = np.zeros((F, nT), dtype=np.float32)
    b60 = _midiToCqtBin(60, cqtCfg)
    vCqt[b60, 10:35] = 2.5
    nMicro = nT * 2
    hotDb = HotSpectralDB(
        sampleRate=cqtCfg.sampleRate, hopLength=cqtCfg.hopLength, frameDurationSec=cqtCfg.frameDurationSec,
        microHopLength=256, microFrameDurationSec=256.0 / float(cqtCfg.sampleRate), tuningBins=0.0,
        vCqt=vCqt, cqtFreqsHz=np.zeros(F, dtype=np.float32),
        pitchMagH1=np.ones((88, nMicro), dtype=np.float32) * 0.5, pitchMagH2=np.ones((88, nMicro), dtype=np.float32) * 0.2,
        pitchSnrDb=np.full((88, nMicro), 18.0, dtype=np.float32), pitchD2PhiS4=np.zeros((88, nMicro), dtype=np.float32),
        pitchAttackFlux=np.zeros((88, nMicro), dtype=np.float32), transientFlux=np.ones(nT, dtype=np.float32),
    )
    baseline = {
        1: FrozenBarNuisance(
            measureNumber=1, startSec=0.0, endSec=1.2, alphaDry=1.0, betaHall=0.2, betaCarry=0.1,
            eqTiltDb=0.0, baselineResidual=0.28, carryIn=np.zeros(F, dtype=np.float64), carryOut=np.zeros(F, dtype=np.float64),
        )
    }
    monkeypatch.setattr(bfe_mod, "runInnerFastBusBar", lambda *a, **k: (_ for _ in ()).throw(AssertionError("2nd KM solve forbidden!")))
    candMiss = _mkNote(60, 12 * cqtCfg.frameDurationSec, 12 * cqtCfg.frameDurationSec + 0.5)
    feats = extractBusCandidateGridFeatures([candMiss], baseline, hotDb, cqtCfg)
    assert feats.shape == (1, 6) and np.all(np.isfinite(feats))
    assert float(feats[0, 0]) > -5.0 and float(feats[0, 4]) == pytest.approx(0.28, abs=1e-4) and float(feats[0, 5]) == 0.0

    longGraph = CandidateNoteGraph(presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4, durationSec=344.0, notes=[])
    bars172 = _selectAuditBars(longGraph, flaggedBars=None, maxBarsToAudit=None)
    assert len(bars172) == 43, f"Expected proportional 25% of 172 = 43 audit bars, got {len(bars172)}"

    preset = loadPreset("solo_piano")
    highCtxNotes = [(0, _mkNote(76, 0.0, 0.5, "piano_rh")), (1, _mkNote(72, 0.0, 0.5, "piano_lh"))]
    assert _suggestInstrument(preset, 70, highCtxNotes) == "piano_lh"


def test_w4d2_11_coupled_dag_single_pass_zero_duplicates_and_zero_write_only_slots(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """[PROD-30/31/LIVE-14/24/25/DQ11/16] 11-wave DAG runs OrnamentPromoter, ArticulationFSM, RhythmQuantizer 1x each with 0 write-only slots."""
    summary = validateTwelveWaveDag(TWELVE_WAVE_SPECS)
    assert summary.waves == 11 and summary.slotsVerified == len(SINGLE_WRITER_OWNERS)
    assert (summary.rawHazards, summary.warHazards, summary.wawHazards) == (0, 0, 0)

    src = tmp_path / "dag_check.wav"
    src.write_bytes(b"stub")
    outDir = tmp_path / "out"
    counts = {"orn": 0, "art": 0, "quant": 0}
    auditSlots: dict[str, int] = {}
    notes1 = [_mkNote(60, 0.0, 0.5), _mkNote(64, 0.5, 1.0)]
    g1 = CandidateNoteGraph(presetName="solo_piano", tempoBpm=120.0, durationSec=4.0, beatTimesSec=[0.5 * i for i in range(8)], notes=notes1)
    st1 = StructureMap(sourcePath=src, durationSec=4.0, sampleRate=44100, globalTempoBpm=120.0, globalTimeSigNum=4, globalTimeSigDen=4, globalKeyTonic="C", globalKeyMode="major", beatTimesSec=[0.5 * i for i in range(8)], segments=[])

    class _StubStore:
        def __init__(self, _p: Path) -> None:
            pass
        def loadMultiDynamicBasis(self, **_k: Any) -> SimpleNamespace:
            return SimpleNamespace(layers={})
        def close(self) -> None:
            pass

    def _spyOrn(**kw: Any):
        counts["orn"] += 1
        assert kw.get("stateTensor") is not None, "OrnamentPromoter called without stateTensor!"
        return kw["graph"], None

    def _spyArt(**kw: Any):
        counts["art"] += 1
        return list(kw["notes"])

    def _spyFinalize(**kw: Any):
        counts["quant"] += 1
        auditSlots.update(kw["stateTensor"].slotAuditReport())
        xmlP = outDir / "DagCheckRecovered.musicxml"
        xmlP.write_text("<score-partwise/>", encoding="utf-8")
        return SimpleNamespace(graphA=kw["trackAPreQuant"], xmlPathA=xmlP, msczPathA=None, rmsIters=0, urtextXmlPath=None, urtextMsczPath=None, urtextDiffPath=None, urtextEditsApplied=0, urtextNoteCount=0)

    monkeypatch.setattr(runner_mod, "DeTailStore", _StubStore)
    monkeypatch.setattr(runner_mod, "resolveEffectiveCodecProfile", lambda s, r: "none")
    monkeypatch.setattr(runner_mod, "ensureCalibrationTemplates", lambda *a, **k: "mf")
    monkeypatch.setattr(runner_mod, "decodeAudio", lambda *a, **k: (np.zeros(8000, dtype=np.float32), 44100))
    monkeypatch.setattr(runner_mod, "estimateHallAcoustics", lambda *a, **k: SimpleNamespace(rt60Sec=0.2, tuningCents=0.0))
    monkeypatch.setattr(runner_mod, "buildHotSpectralDb", lambda *a, **k: None)
    monkeypatch.setattr(runner_mod, "analyzeStructure", lambda *a, **k: st1)
    monkeypatch.setattr(runner_mod, "computeRoutingPlan", lambda *a, **k: SimpleNamespace(primaryArchetype="hammered_plucked_poly", enableLsqMultitrackMixer=False, enablePedalDemudder=False, enableRtreeCircle2FamilyPromotion=False, model_dump=lambda: {}))
    monkeypatch.setattr(runner_mod.OrchestrationPrior, "loadFromSqlite", classmethod(lambda cls, *a, **k: SimpleNamespace()))
    monkeypatch.setattr(runner_mod, "runFrontendStage", lambda **k: SimpleNamespace(graph=g1, refinedNotes=notes1, structure=st1, latestBarsByMeasure={}, soloPianoMode=False, neuralOrchMode=False, frontendMode="calibrated_cqt_nmf", itersDone=0, meanSliceRes=0.1))
    monkeypatch.setattr(runner_mod, "promoteHigherOrderOrnaments", _spyOrn)
    monkeypatch.setattr(runner_mod, "applyArticulationFsm", _spyArt)
    monkeypatch.setattr(runner_mod, "solveDynamicsAndMixer", lambda **k: (k["graph"], MixerSolution()))
    monkeypatch.setattr(runner_mod, "analyzeMusicalForm", lambda **k: ([], []))
    monkeypatch.setattr(runner_mod, "runDnaBridgeStage", lambda **k: SimpleNamespace(graph=k["graph"], prior=k["prior"], songDna=SimpleNamespace(meanInternalNorm=0.25), universeStore=None, dnaNormBefore=0.25))
    monkeypatch.setattr(runner_mod, "runGlobalController", lambda **k: (k["graph"], SimpleNamespace(), None))
    monkeypatch.setattr(runner_mod, "runConductorPass", lambda **k: (k["graph"], None))
    monkeypatch.setattr(runner_mod, "runEigenAndDnaJudgeStage", lambda **k: SimpleNamespace(graph=k["graph"].model_copy(update={"notes": notes1 + [_mkNote(67, 1.0, 1.5)]}), hotDb=None, sphereProf=k["sphereProf"], eigenReport=None))
    monkeypatch.setattr(runner_mod, "applySymbolicLexiconWave10a", lambda g, *a, **k: (g, None))
    monkeypatch.setattr(runner_mod, "finalizeAndExportDualTracks", _spyFinalize)
    monkeypatch.setattr(runner_mod, "exportOptionalHeatmap", lambda **k: (None, None))
    capturedRes: dict[str, Any] = {}
    monkeypatch.setattr(runner_mod, "assembleRecoveryResult", lambda **k: (capturedRes.update(k) or SimpleNamespace(ok=True)))

    res = runCoupled12WaveGraph(src, outDir, EngineConfig(preset="solo_piano"), exportMscz=False, autoCalibrate=False)
    assert res.ok is True
    assert counts == {"orn": 1, "art": 1, "quant": 1}, f"Duplicate pass detected: {counts}"
    writeOnly = [s for s, rc in auditSlots.items() if rc == 0]
    assert writeOnly == [], f"Write-only StateTensor slots remain: {writeOnly}"
    assert capturedRes["dnaNormAfter"] is None, f"Tautological dnaNormAfter copied after note mutation: {capturedRes['dnaNormAfter']}"
