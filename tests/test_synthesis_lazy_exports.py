from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest


def _runFreshPython(code: str) -> dict[str, object]:
    """Execute a small probe in a clean Python interpreter and return parsed JSON."""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_synthesis_init_lazy_avoids_librosa_and_eager_avalanche() -> None:
    """Importing `engine.synthesis`, `BusModels`, or `DualClockBus` must not pull `librosa`, `torch`, or eager siblings."""
    probe = """
import json, sys
import engine.synthesis
after_pkg = {
    "librosa": "librosa" in sys.modules,
    "torch": "torch" in sys.modules,
    "eigen": "engine.spectral.EigenNewton" in sys.modules,
    "dyn": "engine.synthesis.DynamicMixerSolver" in sys.modules,
    "res": "engine.synthesis.ResidualEvaluator" in sys.modules,
    "art": "engine.synthesis.ArticulationFSM" in sys.modules,
    "outer": "engine.synthesis.BusOuterLoop" in sys.modules,
}
import engine.synthesis.BusModels
after_models = {
    "librosa": "librosa" in sys.modules,
    "torch": "torch" in sys.modules,
    "eigen": "engine.spectral.EigenNewton" in sys.modules,
    "dyn": "engine.synthesis.DynamicMixerSolver" in sys.modules,
    "res": "engine.synthesis.ResidualEvaluator" in sys.modules,
}
import engine.synthesis.DualClockBus
after_dcb = {
    "librosa": "librosa" in sys.modules,
    "torch": "torch" in sys.modules,
    "eigen": "engine.spectral.EigenNewton" in sys.modules,
    "dyn": "engine.synthesis.DynamicMixerSolver" in sys.modules,
    "outer": "engine.synthesis.BusOuterLoop" in sys.modules,
}
print(json.dumps({"pkg": after_pkg, "models": after_models, "dcb": after_dcb}))
"""
    res = _runFreshPython(probe)
    for stage, flags in res.items():
        assert not any(flags.values()), f"Unexpected eager imports at {stage}: {flags}"


def test_bus_rob_gate_does_not_trigger_synthesis_init_siblings() -> None:
    """Importing `BusRobGate` must not pull unrelated synthesis modules via `engine/synthesis/__init__.py`."""
    probe = """
import json, sys
import engine.synthesis.BusRobGate
print(json.dumps({
    "dyn": "engine.synthesis.DynamicMixerSolver" in sys.modules,
    "res": "engine.synthesis.ResidualEvaluator" in sys.modules,
    "art": "engine.synthesis.ArticulationFSM" in sys.modules,
    "phrase": "engine.synthesis.PhraseDynamics" in sys.modules,
    "sphere": "engine.synthesis.SphereManifold" in sys.modules,
}))
"""
    flags = _runFreshPython(probe)
    assert not any(flags.values()), f"Eager synthesis/__init__ sibling avalanche: {flags}"


def test_synthesis_init_explicit_all_and_lazy_resolution() -> None:
    """`engine.synthesis` exposes explicit public `__all__` and resolves lazy exports on demand."""
    import engine.synthesis as synth

    assert hasattr(synth, "__all__")
    exported = set(synth.__all__)
    expectedPublic = {
        "DYNAMIC_GAIN_MAP",
        "applyArticulationFsm",
        "extractLegatoSlurGroups",
        "estimateTimbreDynamics",
        "solveDynamicsAndMixer",
        "estimatePhraseDynamics",
        "computeGainInvariantCqtResidual",
        "evaluateDirtySlicesMusescore",
        "SphereBarNode",
        "SphereManifoldProfile",
        "VirtualAcousticMixTarget",
        "buildSphereEmotionalManifold",
        "DualClockBusConfig",
        "DualClockBusReport",
        "BusBarTrace",
        "FrozenBarNuisanceState",
        "RobConfig",
        "RobGateVerdict",
        "RobLoopResult",
        "runDualClockBus",
    }
    assert expectedPublic.issubset(exported)
    assert all(not name.startswith("_") for name in synth.__all__)
    assert set(synth.__all__).issubset(set(dir(synth)))

    from engine.synthesis.BusModels import DualClockBusConfig
    from engine.synthesis.SphereManifold import SphereBarNode

    assert synth.DualClockBusConfig is DualClockBusConfig
    assert synth.SphereBarNode is SphereBarNode

    with pytest.raises(AttributeError):
        getattr(synth, "definitelyNonExistentSynthesisSymbol")


def test_dual_clock_bus_explicit_all_and_zero_eager_fanout() -> None:
    """`DualClockBus` must define public-only `__all__` and avoid 7-module eager fan-out."""
    probe = """
import json, sys
import engine.synthesis.DualClockBus as dcb
bus_mods = [
    "engine.synthesis.BusDiscreteRefiner",
    "engine.synthesis.BusFeatureExtract",
    "engine.synthesis.BusInnerSolver",
    "engine.synthesis.BusModels",
    "engine.synthesis.BusOuterLoop",
    "engine.synthesis.BusPhysics",
    "engine.synthesis.BusRobGate",
]
before_access = {m: (m in sys.modules) for m in bus_mods}
before_heavy = {
    "librosa": "librosa" in sys.modules,
    "eigen": "engine.spectral.EigenNewton" in sys.modules,
}
has_all = hasattr(dcb, "__all__")
all_list = list(getattr(dcb, "__all__", []))
_ = dcb.DualClockBusConfig
after_cfg = {m: (m in sys.modules) for m in bus_mods}
after_heavy = {
    "librosa": "librosa" in sys.modules,
    "eigen": "engine.spectral.EigenNewton" in sys.modules,
}
print(json.dumps({
    "has_all": has_all,
    "all_list": all_list,
    "before_access": before_access,
    "before_heavy": before_heavy,
    "after_cfg": after_cfg,
    "after_heavy": after_heavy,
}))
"""
    res = _runFreshPython(probe)
    assert res["has_all"] is True
    allList = res["all_list"]
    assert isinstance(allList, list) and len(allList) > 0
    assert "runDualClockBus" in allList
    assert "DualClockBusConfig" in allList
    assert all(not name.startswith("_") for name in allList)
    assert not any(res["before_access"].values()), f"Eager 7-module fan-out: {res['before_access']}"
    assert not any(res["before_heavy"].values()), f"Heavy eager import: {res['before_heavy']}"

    loadedAfterCfg = [m for m, loaded in res["after_cfg"].items() if loaded]
    assert loadedAfterCfg == ["engine.synthesis.BusModels"]
    assert not any(res["after_heavy"].values())


def test_dual_clock_bus_backward_compat_exports() -> None:
    """Existing callers (`CoupledGraphRunner`, `test_wp3`, `test_s04`) keep working via lazy facade."""
    from engine.synthesis.BusFeatureExtract import (
        computeBusSelfSupervisedTargets as directTargets,
        extractBusNoteFeatures as directFeatures,
    )
    from engine.synthesis.BusInnerSolver import (
        _solveInnerKrasnoselskiiMann as directSolveKm,
        captureFrozenBarNuisance as directCapture,
    )
    from engine.synthesis.BusModels import (
        BUS_NOTE_FEAT_DIM as directFeatDim,
        DualClockBusConfig as directCfg,
        RobConfig as directRobCfg,
    )
    from engine.synthesis.BusOuterLoop import runDualClockBus as directRun
    from engine.synthesis.BusPhysics import evaluateFrozenNuisanceResidual as directEvalFrozen
    from engine.synthesis.BusRobGate import (
        evaluateRob4Gate as directGate,
        hashBarNotes as directHash,
        runCycleSafeRobBar as directRobBar,
    )
    import engine.synthesis.DualClockBus as dcb

    assert dcb.runDualClockBus is directRun
    assert dcb.DualClockBusConfig is directCfg
    assert dcb.RobConfig is directRobCfg
    assert dcb.BUS_NOTE_FEAT_DIM == directFeatDim
    assert dcb.extractBusNoteFeatures is directFeatures
    assert dcb.computeBusSelfSupervisedTargets is directTargets
    assert dcb.captureFrozenBarNuisance is directCapture
    assert dcb.evaluateFrozenNuisanceResidual is directEvalFrozen
    assert dcb.evaluateRob4Gate is directGate
    assert dcb.hashBarNotes is directHash
    assert dcb.runCycleSafeRobBar is directRobBar
    assert dcb._solveInnerKrasnoselskiiMann is directSolveKm
    assert "_solveInnerKrasnoselskiiMann" not in dcb.__all__

    with pytest.raises(AttributeError):
        getattr(dcb, "nonExistentDualClockSymbol")


def _sampleNuisanceState() -> object:
    from engine.synthesis.BusModels import FrozenBarNuisanceState

    return FrozenBarNuisanceState(
        measureNumber=3,
        startSec=4.0,
        endSec=6.25,
        alphaDry=1.12,
        betaHall=0.35,
        betaCarry=0.18,
        eqTiltDb=-1.5,
        gainCurve=np.array([0.9, 1.0, 1.1, 1.05], dtype=np.float64),
        carryIn=np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64),
        carryOut=np.array([0.05, 0.15, 0.25, 0.35], dtype=np.float64),
        diag0=np.array([0.8, 1.0, 1.2, 1.4], dtype=np.float64),
        baselineResidual=0.21,
        baselineJRob=0.33,
    )


def test_frozen_bar_nuisance_bidirectional_conversion_and_isolation() -> None:
    """`FrozenBarNuisanceState <-> StateTensor.FrozenBarNuisance` preserves all shared fields safely."""
    from engine.coupled.StateTensor import FrozenBarNuisance
    from engine.synthesis.BusModels import FrozenBarNuisanceState

    state = _sampleNuisanceState()
    assert hasattr(state, "toStateTensorNuisance")
    assert hasattr(FrozenBarNuisanceState, "fromStateTensorNuisance")

    st = state.toStateTensorNuisance()
    assert isinstance(st, FrozenBarNuisance)
    assert st.measureNumber == state.measureNumber
    assert st.startSec == pytest.approx(state.startSec)
    assert st.endSec == pytest.approx(state.endSec)
    assert st.alphaDry == pytest.approx(state.alphaDry)
    assert st.betaHall == pytest.approx(state.betaHall)
    assert st.betaCarry == pytest.approx(state.betaCarry)
    assert st.eqTiltDb == pytest.approx(state.eqTiltDb)
    assert st.baselineResidual == pytest.approx(state.baselineResidual)
    np.testing.assert_allclose(st.carryIn, state.carryIn)
    np.testing.assert_allclose(st.carryOut, state.carryOut)
    np.testing.assert_allclose(st.diag0, state.diag0)
    assert st.carryIn.flags.writeable is False
    assert st.carryOut.flags.writeable is False
    assert st.diag0 is not None and st.diag0.flags.writeable is False

    # Mutating source arrays must not corrupt frozen StateTensor snapshot
    state.carryIn[0] = 99.0
    assert st.carryIn[0] == pytest.approx(0.1)

    restored = FrozenBarNuisanceState.fromStateTensorNuisance(
        st,
        gainCurve=state.gainCurve,
        baselineJRob=state.baselineJRob,
    )
    assert isinstance(restored, FrozenBarNuisanceState)
    assert restored.measureNumber == st.measureNumber
    assert restored.startSec == pytest.approx(st.startSec)
    assert restored.endSec == pytest.approx(st.endSec)
    assert restored.alphaDry == pytest.approx(st.alphaDry)
    assert restored.betaHall == pytest.approx(st.betaHall)
    assert restored.betaCarry == pytest.approx(st.betaCarry)
    assert restored.eqTiltDb == pytest.approx(st.eqTiltDb)
    assert restored.baselineResidual == pytest.approx(st.baselineResidual)
    assert restored.baselineJRob == pytest.approx(state.baselineJRob)
    np.testing.assert_allclose(restored.gainCurve, state.gainCurve)
    np.testing.assert_allclose(restored.carryIn, st.carryIn)
    np.testing.assert_allclose(restored.carryOut, st.carryOut)
    np.testing.assert_allclose(restored.diag0, st.diag0)
    assert restored.carryIn.flags.writeable is True

    # Default reconstruction when diag0 is None and gainCurve is omitted
    stNoDiag = FrozenBarNuisance(
        measureNumber=1,
        startSec=0.0,
        endSec=2.0,
        alphaDry=1.0,
        betaHall=0.1,
        betaCarry=0.05,
        eqTiltDb=0.0,
        baselineResidual=0.12,
        carryIn=np.zeros(4, dtype=np.float64),
        carryOut=np.ones(4, dtype=np.float64),
        diag0=None,
    )
    defaultState = FrozenBarNuisanceState.fromStateTensorNuisance(stNoDiag)
    np.testing.assert_allclose(defaultState.gainCurve, np.ones(4, dtype=np.float64))
    np.testing.assert_allclose(defaultState.diag0, np.ones(4, dtype=np.float64))
    assert defaultState.baselineJRob == 0.0

    # `diag0` may carry per-note Jacobi diagonal `[N_0]` != `[F]`
    noteDiagState = _sampleNuisanceState()
    noteDiagState.diag0 = np.array([1.1, 0.9], dtype=np.float64)
    stNoteDiag = noteDiagState.toStateTensorNuisance()
    assert stNoteDiag.diag0 is not None and stNoteDiag.diag0.shape == (2,)
    restoredNoteDiag = FrozenBarNuisanceState.fromStateTensorNuisance(stNoteDiag)
    np.testing.assert_allclose(restoredNoteDiag.diag0, np.array([1.1, 0.9], dtype=np.float64))


def test_frozen_bar_nuisance_converter_rejects_invalid_inputs() -> None:
    """Converters fail loud on NaN/Inf, invalid bar spans, mismatched shapes, or wrong types."""
    from engine.synthesis.BusModels import FrozenBarNuisanceState

    badScalar = _sampleNuisanceState()
    badScalar.alphaDry = float("nan")
    with pytest.raises(ValueError):
        badScalar.toStateTensorNuisance()

    badJRob = _sampleNuisanceState()
    badJRob.baselineJRob = float("inf")
    with pytest.raises(ValueError):
        badJRob.toStateTensorNuisance()

    badSpan = _sampleNuisanceState()
    badSpan.endSec = badSpan.startSec
    with pytest.raises(ValueError):
        badSpan.toStateTensorNuisance()

    badMeasure = _sampleNuisanceState()
    badMeasure.measureNumber = True
    with pytest.raises(ValueError):
        badMeasure.toStateTensorNuisance()

    badCarryShape = _sampleNuisanceState()
    badCarryShape.carryOut = np.zeros(3, dtype=np.float64)
    with pytest.raises(ValueError):
        badCarryShape.toStateTensorNuisance()

    badGainNan = _sampleNuisanceState()
    badGainNan.gainCurve = np.array([1.0, float("nan"), 1.0, 1.0], dtype=np.float64)
    with pytest.raises(ValueError):
        badGainNan.toStateTensorNuisance()

    bad2d = _sampleNuisanceState()
    bad2d.diag0 = np.ones((2, 2), dtype=np.float64)
    with pytest.raises(ValueError):
        bad2d.toStateTensorNuisance()

    with pytest.raises(TypeError):
        FrozenBarNuisanceState.fromStateTensorNuisance({"measureNumber": 1})  # type: ignore[arg-type]

    validSt = _sampleNuisanceState().toStateTensorNuisance()
    with pytest.raises(ValueError):
        FrozenBarNuisanceState.fromStateTensorNuisance(validSt, baselineJRob=float("nan"))
    with pytest.raises(ValueError):
        FrozenBarNuisanceState.fromStateTensorNuisance(validSt, baselineJRob=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        FrozenBarNuisanceState.fromStateTensorNuisance(validSt, gainCurve=np.ones(2, dtype=np.float64))


def test_rf2b3_01_nuisance_roundtrip_reconstructs_eq_gain_curve(tmp_path) -> None:
    """[RF2B3-01] `fromStateTensorNuisance(..., gainCurve=None)` must reconstruct `eqTiltDb` gainCurve exactly."""
    from engine.calibration.DeTailStore import DeTailStore
    from engine.Config import CQTConfig
    from engine.ingress.HallReverb import HallAcousticProfile
    from engine.Schema import DeTailRecord, NoteEvent
    from engine.synthesis.BusModels import FrozenBarNuisanceState
    from engine.synthesis.BusPhysics import _makeEqGainCurve, evaluateFrozenNuisanceResidual

    cqtCfg = CQTConfig()
    F, T = int(cqtCfg.nBins), 40
    eqGain = _makeEqGainCurve(F, 6.0)
    orig = FrozenBarNuisanceState(
        measureNumber=1,
        startSec=0.0,
        endSec=1.0,
        alphaDry=1.0,
        betaHall=0.15,
        betaCarry=0.0,
        eqTiltDb=6.0,
        gainCurve=eqGain.copy(),
        carryIn=np.zeros(F, dtype=np.float64),
        carryOut=np.zeros(F, dtype=np.float64),
        diag0=np.ones(F, dtype=np.float64),
        baselineResidual=0.05,
    )
    stNuis = orig.toStateTensorNuisance()
    restored = FrozenBarNuisanceState.fromStateTensorNuisance(stNuis)
    np.testing.assert_allclose(restored.gainCurve, eqGain, rtol=1e-12, atol=1e-12)

    store = DeTailStore(tmp_path / "rf2b3_01.sqlite")
    vec = np.zeros(F, dtype=np.float32)
    vec[80] = 0.7
    vec[200] = 0.7
    vec /= float(np.linalg.norm(vec))
    rec = DeTailRecord(
        instrumentId="piano_rh", midiPitch=60, dynamic="mf", sampleRate=cqtCfg.sampleRate,
        nCqtBins=F, spectralCentroidHz=523.0, attackRms=0.2, sustainRms=0.15, sustainCqtNorm=1.0, tailDecaySec=0.35,
    )
    store.upsertMany("solo_piano", [(rec, vec, (vec * 0.5).astype(np.float32))])
    basis = store.loadMultiDynamicBasis("solo_piano", ["piano_rh"], codecProfile="none", cqtCfg=cqtCfg)
    hall = HallAcousticProfile(rt60Sec=0.4, wetDryRatio=0.1, hfDampingRatio=0.8)
    weights = np.ones(F, dtype=np.float64)
    notes = [NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.05, offsetSec=0.70, velocity=86)]
    _, vObs, _ = evaluateFrozenNuisanceResidual(notes, 0.0, np.ones((F, T)), weights, basis, cqtCfg, hall, orig)
    resRestored, _, _ = evaluateFrozenNuisanceResidual(notes, 0.0, vObs, weights, basis, cqtCfg, hall, restored)
    assert resRestored == pytest.approx(0.0, abs=1e-9), f"Round-trip gainCurve drift caused residual={resRestored:.6f}"


def test_rf2b3_02_nuisance_converters_reject_nonpositive_diag_gain_and_negative_scalars() -> None:
    """[RF2B3-02] Converters must reject non-positive `diag0`/`gainCurve` and negative nuisance scalars."""
    from engine.coupled.StateTensor import FrozenBarNuisance
    from engine.synthesis.BusModels import FrozenBarNuisanceState

    badDiagZero = _sampleNuisanceState()
    badDiagZero.diag0 = np.zeros(4, dtype=np.float64)
    with pytest.raises(ValueError):
        badDiagZero.toStateTensorNuisance()

    badGainZero = _sampleNuisanceState()
    badGainZero.gainCurve = np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float64)
    with pytest.raises(ValueError):
        badGainZero.toStateTensorNuisance()

    for fieldName in ("alphaDry", "betaHall", "betaCarry", "baselineResidual"):
        badNeg = _sampleNuisanceState()
        setattr(badNeg, fieldName, -0.01)
        with pytest.raises(ValueError):
            badNeg.toStateTensorNuisance()

    validSt = _sampleNuisanceState().toStateTensorNuisance()
    with pytest.raises(ValueError):
        FrozenBarNuisanceState.fromStateTensorNuisance(validSt, gainCurve=np.array([1.0, -0.1, 1.0, 1.0]))

    badStDiag = FrozenBarNuisance(
        measureNumber=1, startSec=0.0, endSec=2.0, alphaDry=1.0, betaHall=0.1, betaCarry=0.0,
        eqTiltDb=0.0, baselineResidual=0.1, carryIn=np.zeros(4), carryOut=np.zeros(4), diag0=np.zeros(4),
    )
    with pytest.raises(ValueError):
        FrozenBarNuisanceState.fromStateTensorNuisance(badStDiag)

    for badKw in (
        {"alphaDry": -0.1},
        {"betaHall": -0.1},
        {"betaCarry": -0.1},
        {"baselineResidual": -0.1},
    ):
        base = dict(
            measureNumber=1, startSec=0.0, endSec=2.0, alphaDry=1.0, betaHall=0.1, betaCarry=0.0,
            eqTiltDb=0.0, baselineResidual=0.1, carryIn=np.zeros(4), carryOut=np.zeros(4), diag0=np.ones(4),
        )
        base.update(badKw)
        with pytest.raises(ValueError):
            FrozenBarNuisanceState.fromStateTensorNuisance(FrozenBarNuisance(**base))
