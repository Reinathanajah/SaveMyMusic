"""Unit tests for FX63 (Audit #33): GaussNewtonSolver sustainCqtNorm, causal vWet, Jacobian floor, & validators."""
from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from engine.calibration.DeTailStore import MultiDynamicBasis
from engine.Config import CQTConfig
from engine.Schema import DeTailRecord, NoteEvent
from engine.spectral.GaussNewtonSolver import (
    GaussNewtonAcousticSolution,
    _projectMultiDynamicBasis,
    optimizeContinuousAcousticsGaussNewton,
)


def _buildTwoNoteMultiBasis(nBins: int = 120) -> MultiDynamicBasis:
    """2-layer (p, f) unit-L2 basis with bass C3 (sustainCqtNorm=2.24) and treble G5 (sustainCqtNorm=0.24)."""
    keys = [("piano_lh", 48), ("piano_rh", 79)]
    wS = np.zeros((nBins, 2), dtype=np.float32)
    wT = np.zeros((nBins, 2), dtype=np.float32)
    wS[20, 0] = 1.0  # unit-L2 bass template
    wS[90, 1] = 1.0  # unit-L2 treble template
    wT[20, 0] = 0.5
    wT[90, 1] = 0.5

    recs = [
        DeTailRecord(
            instrumentId="piano_lh",
            midiPitch=48,
            dynamic="mf",
            sampleRate=44100,
            spectralCentroidHz=260.0,
            attackRms=0.2,
            sustainRms=0.15,
            sustainCqtNorm=2.24,
            tailDecaySec=0.4,
        ),
        DeTailRecord(
            instrumentId="piano_rh",
            midiPitch=79,
            dynamic="mf",
            sampleRate=44100,
            spectralCentroidHz=1560.0,
            attackRms=0.1,
            sustainRms=0.05,
            sustainCqtNorm=0.24,
            tailDecaySec=0.25,
        ),
    ]
    layers = {
        "p": (wS.copy(), list(keys), list(recs), wT.copy()),
        "f": (wS.copy(), list(keys), list(recs), wT.copy()),
    }
    keyMaps = {d: {k: i for i, k in enumerate(keys)} for d in layers}
    pitchMaps = {d: {p: i for i, (_, p) in enumerate(keys)} for d in layers}
    return MultiDynamicBasis(
        presetName="solo_piano",
        codecProfile="none",
        synTuningBins=0.0,
        layers=layers,
        keyMaps=keyMaps,
        pitchMaps=pitchMaps,
        dynAnchors=[("p", 45.0), ("f", 100.0)],
    )


def test_fx63_project_multi_dynamic_basis_applies_sustain_cqt_norm() -> None:
    """[FX63.1] _projectMultiDynamicBasis must scale unit basis columns by rec.sustainCqtNorm (no 9x register distortion)."""
    cqtCfg = CQTConfig()
    nBins, nFrames = 120, 120
    multiBasis = _buildTwoNoteMultiBasis(nBins=nBins)
    vObs = np.zeros((nBins, nFrames), dtype=np.float64)
    notes = [
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.10, offsetSec=0.35, velocity=80, rawVelocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=79, onsetSec=0.10, offsetSec=0.35, velocity=80, rawVelocity=80),
    ]
    vDry, _ = _projectMultiDynamicBasis(notes, vObs, multiBasis, cqtCfg)
    bassPeak = float(np.max(vDry[20, :]))
    treblePeak = float(np.max(vDry[90, :]))
    assert treblePeak > 0.0
    ratio = bassPeak / treblePeak
    expected = 2.24 / 0.24
    assert ratio == pytest.approx(expected, rel=0.05), f"sustainCqtNorm dropped! bass/treble ratio={ratio:.2f}, expected {expected:.2f}"


def test_fx63_causal_vwet_not_collinear_with_vdry() -> None:
    """[FX63.2] vWet must be a strictly causal hall tail convolution, NOT instantaneous collinear `vTail + 0.35 * vDry`."""
    cqtCfg = CQTConfig()
    nBins, nFrames = 120, 100
    multiBasis = _buildTwoNoteMultiBasis(nBins=nBins)
    vObs = np.zeros((nBins, nFrames), dtype=np.float64)
    # Single short note starting at frame f0
    onsetSec = 10 * cqtCfg.frameDurationSec
    offsetSec = 11 * cqtCfg.frameDurationSec
    notes = [NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=onsetSec, offsetSec=offsetSec, velocity=96, rawVelocity=96)]
    vDry, vWet = _projectMultiDynamicBasis(notes, vObs, multiBasis, cqtCfg)
    f0 = 10
    assert vDry[20, f0] > 0.5
    # Strictly causal hall tail: zero instantaneous collinear dry leakage at attack frame f0
    assert vWet[20, f0] == pytest.approx(0.0, abs=1e-9), f"Collinear 0.35*vDry leaked into attack frame: vWet={vWet[20, f0]:.4f}"
    # Non-zero causal reverberation decay in subsequent frames
    assert float(np.sum(vWet[20, f0 + 1 : f0 + 15])) > 0.05


def test_fx63_gamma_below_one_zero_mix_finite_jacobian_and_eq_identifiability() -> None:
    """[FX63.2] Sparse zeros with gamma=0.65 have finite bounded Jacobian (no singularity) & flat gain avoids EQ drift."""
    from engine.spectral import GaussNewtonSolver as gnMod

    # 1. Direct Jacobian check at mix==0 (bW=0, vdN==0, vwN>0) with gamma=0.65 < 1.0
    assert hasattr(gnMod, "_mixPowerSafe"), "Missing eps-floored _mixPowerSafe helper for gamma<1 Jacobian stability"
    h = 1e-8
    g = 0.65
    y0 = gnMod._mixPowerSafe(np.array([0.0], dtype=np.float64), g)
    yh = gnMod._mixPowerSafe(np.array([h], dtype=np.float64), g)
    deriv = float((yh[0] - y0[0]) / h)
    assert np.isfinite(deriv) and abs(deriv) < 500.0, f"Jacobian singularity at mix==0, gamma={g}: d/dx={deriv}"
    assert float(y0[0]) == pytest.approx(0.0, abs=1e-12)

    # 2. Flat broadband scale shift (no real EQ tilt) must be absorbed by alphaDry, not uniform EQ shift
    nBins, T = 48, 80
    freqs = 27.5 * (2.0 ** (np.arange(nBins, dtype=np.float64) / 12.0))
    rng = np.random.default_rng(42)
    vDry = np.zeros((nBins, T), dtype=np.float64)
    vDry[:, 10:35] = rng.uniform(0.2, 1.0, size=(nBins, 25))
    vDry[:, 50:70] = rng.uniform(0.2, 1.0, size=(nBins, 20))
    vWet = np.zeros((nBins, T), dtype=np.float64)
    vWet[:, 35:50] = rng.uniform(0.05, 0.3, size=(nBins, 15))  # tail frames where vDry==0 and vWet>0!
    # True target: purely scaled dry + tiny wet, 0 dB flat EQ
    vObs = 2.0 * vDry + 0.05 * vWet

    sol = optimizeContinuousAcousticsGaussNewton(vObs, vDry, vWet, freqs)
    assert sol.converged is True
    assert sol.objectiveAfter <= sol.objectiveBefore
    eqMean = (sol.lowShelfDb + sol.midGainDb + sol.trebleShelfDb) / 3.0
    assert abs(eqMean) < 0.75, f"Non-identifiable uniform EQ drift absorbed global gain: meanEQ={eqMean:.2f} dB"


def test_fx63_solution_validators_and_improvement_pct() -> None:
    """[FX63.3] GaussNewtonAcousticSolution validates ge=0 / gt=0 / finite fields and exact pre-round improvement."""
    base = dict(
        alphaDry=1.0,
        betaWet=0.2,
        lowShelfDb=0.0,
        midGainDb=0.0,
        trebleShelfDb=0.0,
        velocityGamma=1.0,
        objectiveBefore=0.5,
        objectiveAfter=0.25,
        relativeImprovementPct=50.0,
        iterations=5,
        converged=True,
    )
    ok = GaussNewtonAcousticSolution(**base)
    assert ok.relativeImprovementPct == pytest.approx(50.0)

    for badKey, badVal in (
        ("alphaDry", -0.1),
        ("betaWet", -0.1),
        ("velocityGamma", 0.0),
        ("objectiveBefore", -0.01),
        ("objectiveAfter", -0.01),
        ("iterations", -1),
        ("lowShelfDb", float("nan")),
        ("midGainDb", float("inf")),
    ):
        bad = dict(base)
        bad[badKey] = badVal
        with pytest.raises(ValidationError):
            GaussNewtonAcousticSolution(**bad)


def test_fx64_polyphony_energy_sum_causal_envelope_strict_inst_and_vel_parity() -> None:
    """[FX64.1 + GHP-26] Multi-basis uses np.maximum + rawVelocity + duration-scaled sustain w/ no release jump & strict inst lookup."""
    from types import SimpleNamespace
    from engine.spectral.GaussNewtonSolver import _projectSingleBasis

    cqtCfg = CQTConfig()
    nBins, nFrames = 120, 120
    multiBasis = _buildTwoNoteMultiBasis(nBins=nBins)
    vObs = np.zeros((nBins, nFrames), dtype=np.float64)

    n1 = NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.10, offsetSec=0.50, velocity=80, rawVelocity=40)
    n2 = NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.10, offsetSec=0.50, velocity=80, rawVelocity=40)
    vDry1, _ = _projectMultiDynamicBasis([n1], vObs, multiBasis, cqtCfg)
    vDry2, _ = _projectMultiDynamicBasis([n1, n2], vObs, multiBasis, cqtCfg)
    assert float(np.max(vDry2[20, :])) == pytest.approx(float(np.max(vDry1[20, :])), rel=1e-6)

    f0 = int(round(0.10 / cqtCfg.frameDurationSec))
    f1 = int(round(0.50 / cqtCfg.frameDurationSec))
    vDrySingle, _ = _projectMultiDynamicBasis([n1], vObs, multiBasis, cqtCfg)
    assert vDrySingle[20, f1 - 1] > 0.0
    wS, keys, _, wT = multiBasis.layers["p"]
    vDryS1, vWetS1 = _projectSingleBasis([n1], vObs, wS, wT, keys, cqtCfg)
    vDryS2, _ = _projectSingleBasis([n1, n2], vObs, wS, wT, keys, cqtCfg)
    assert float(np.max(vDryS2[20, :])) > 1.25 * float(np.max(vDryS1[20, :]))
    assert vWetS1[20, f0] == pytest.approx(0.0, abs=1e-9)

    violinNote = NoteEvent(instrumentId="violin", midiPitch=48, onsetSec=0.10, offsetSec=0.40, velocity=80)
    vDryViolin, _ = _projectMultiDynamicBasis([violinNote], vObs, multiBasis, cqtCfg)
    vDryViolinSingle, _ = _projectSingleBasis([violinNote], vObs, wS, wT, keys, cqtCfg)
    assert float(np.max(vDryViolin)) == 0.0
    assert float(np.max(vDryViolinSingle)) == 0.0

    nRawHigh = NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.10, offsetSec=0.35, velocity=40, rawVelocity=100)
    nBaseline = NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.10, offsetSec=0.35, velocity=40, rawVelocity=40)
    vMultiHigh, _ = _projectMultiDynamicBasis([nRawHigh], vObs, multiBasis, cqtCfg)
    vMultiBase, _ = _projectMultiDynamicBasis([nBaseline], vObs, multiBasis, cqtCfg)
    assert float(np.max(vMultiHigh)) > 2.0 * float(np.max(vMultiBase))

    badVelNote = SimpleNamespace(instrumentId="piano_lh", midiPitch=48, onsetSec=0.10, offsetSec=0.30, velocity=-5, rawVelocity=-5)
    vZero, _ = _projectMultiDynamicBasis([badVelNote], vObs, multiBasis, cqtCfg)  # type: ignore[list-item]
    assert np.all(np.isfinite(vZero)) and float(np.max(vZero)) == 0.0


def test_fx64_vo_zero_nan_shape_mismatch_stride_tail_short_telemetry_and_converged_guard() -> None:
    """[FX64.2 & FX64.3] Guard Vo==0, NaN/Inf, shape mismatch, stride<=maxTimeSamples w/ tail, no fake 0.5, & converged=False."""
    from engine.spectral.GaussNewtonSolver import _blockAverageTime, applyGaussNewtonToMixTarget
    from engine.synthesis.SphereManifold import VirtualAcousticMixTarget

    nBins, T = 36, 40
    freqs = 27.5 * (2.0 ** (np.arange(nBins, dtype=np.float64) / 12.0))
    rng = np.random.default_rng(7)
    vDry = rng.uniform(0.1, 1.0, size=(nBins, T))
    vWet = rng.uniform(0.05, 0.4, size=(nBins, T))

    # 1. Silent Vo == 0 must not explode to 10^10
    solSilent = optimizeContinuousAcousticsGaussNewton(np.zeros((nBins, T)), vDry, vWet, freqs)
    assert solSilent.converged is False
    assert solSilent.objectiveAfter < 10.0 and solSilent.objectiveBefore < 10.0

    # 2. NaN / Inf in inputs must not crash least_squares
    vObsNan = vDry.copy()
    vObsNan[0, 0] = float("nan")
    vObsNan[1, 1] = float("inf")
    solNan = optimizeContinuousAcousticsGaussNewton(vObsNan, vDry, vWet, freqs)
    assert np.isfinite(solNan.objectiveAfter)

    # 3. Short cqtFreqsHz mismatch must not crash broadcasting
    solShortFreq = optimizeContinuousAcousticsGaussNewton(vDry, vDry, vWet, freqs[:24])
    assert np.isfinite(solShortFreq.objectiveAfter)

    # 4. Short T < 8 must NOT return hardcoded fake 0.5 telemetry!
    vShortObs = vDry[:, :4]
    solShort = optimizeContinuousAcousticsGaussNewton(vShortObs, vShortObs, np.zeros_like(vShortObs), freqs)
    assert solShort.converged is False and solShort.iterations == 0
    assert solShort.objectiveBefore == pytest.approx(0.0, abs=1e-4), (
        f"Fake hardcoded 0.5 telemetry returned on identical short input: {solShort.objectiveBefore}"
    )

    # 5. Stride must strictly satisfy <= maxTimeSamples AND preserve tail energy (no tail truncation!)
    mat = np.zeros((16, 639), dtype=np.float64)
    mat[:, -1] = 100.0  # energy exclusively in the very last frame
    down = _blockAverageTime(mat, maxTimeSamples=320)
    assert down.shape[1] <= 320, f"Stride exceeded maxTimeSamples: {down.shape[1]} > 320"
    assert float(np.sum(down[:, -1])) > 0.0, "Trailing frame was truncated by T // stride!"

    # 6. applyGaussNewtonToMixTarget must ignore unconverged solutions (converged=False)
    mix = VirtualAcousticMixTarget(reverbAuxSend=0.35, lowShelfDb=1.0, midGainDb=0.0, trebleShelfDb=-1.0)
    unconv = GaussNewtonAcousticSolution(
        alphaDry=0.5, betaWet=2.0, lowShelfDb=6.0, midGainDb=4.0, trebleShelfDb=-8.0,
        velocityGamma=1.0, objectiveBefore=0.5, objectiveAfter=0.5,
        relativeImprovementPct=0.0, iterations=0, converged=False,
    )
    outMix = applyGaussNewtonToMixTarget(mix, unconv)
    assert outMix == mix, "applyGaussNewtonToMixTarget mutated mix using unconverged GN solution!"


def test_rf2b2_17_18_zero_basis_unconverged_and_single_layer_multibasis_preserves_sustain_norm() -> None:
    """[RF2B2-17/18] Zero Vd+Vw returns unconverged(1.0, alphaDry=0.0) & 1-layer MultiDynamicBasis keeps sustainCqtNorm."""
    from engine.spectral.GaussNewtonSolver import _fastProjectGraphBasis

    # RF2B2-17: non-zero Vo with all-zero Vd and Vw must return unconverged immediately (not bogus converged=True)
    nBins, T = 36, 40
    freqs = 27.5 * (2.0 ** (np.arange(nBins, dtype=np.float64) / 12.0))
    vObs = np.ones((nBins, T), dtype=np.float64)
    vZero = np.zeros((nBins, T), dtype=np.float64)
    sol = optimizeContinuousAcousticsGaussNewton(vObs, vZero, vZero, freqs)
    assert sol.converged is False and sol.iterations == 0
    assert sol.alphaDry == pytest.approx(0.0)
    assert sol.objectiveBefore == pytest.approx(1.0) and sol.objectiveAfter == pytest.approx(1.0)

    # RF2B2-18: 1-layer MultiDynamicBasis must take _projectMultiDynamicBasis path and preserve sustainCqtNorm
    cqtCfg = CQTConfig()
    twoLayer = _buildTwoNoteMultiBasis(nBins=120)
    wS, keys, recs, wT = twoLayer.layers["p"]
    oneLayer = MultiDynamicBasis(
        presetName="solo_piano",
        codecProfile="none",
        synTuningBins=0.0,
        layers={"mf": (wS.copy(), list(keys), list(recs), wT.copy())},
        keyMaps={"mf": dict(twoLayer.keyMaps["p"])},
        pitchMaps={"mf": dict(twoLayer.pitchMaps["p"])},
        dynAnchors=[("mf", 76.0)],
    )
    notes = [
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.10, offsetSec=0.35, velocity=80, rawVelocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=79, onsetSec=0.10, offsetSec=0.35, velocity=80, rawVelocity=80),
    ]
    vDry, _ = _fastProjectGraphBasis(notes, np.zeros((120, 120), dtype=np.float64), wS, wT, keys, cqtCfg, multiBasis=oneLayer)
    bassPeak, treblePeak = float(np.max(vDry[20, :])), float(np.max(vDry[90, :]))
    assert treblePeak > 0.0
    assert (bassPeak / treblePeak) == pytest.approx(2.24 / 0.24, rel=0.05)


def test_ghp26_sustained_2500ms_note_energy_rt60_hall_tail_and_raw_vel_max() -> None:
    """[GHP-26] 2.5s sustained note retains >=25% end amplitude, _causalHallTail accepts rt60Sec, & rawVelocity+np.maximum."""
    from engine.spectral.GaussNewtonSolver import _buildCausalNoteEnvelopes, _causalHallTail

    cqtCfg = CQTConfig()
    fsec = cqtCfg.frameDurationSec
    durF = int(round(2.5 / fsec))
    env, tEnv = _buildCausalNoteEnvelopes(vel=96.0, durF=durF, tailF=20, fsec=fsec, tailDecaySec=0.40)
    endRatio = float(env[-1] / env[0])
    assert endRatio >= 0.25, f"2.5s sustained note collapsed to {endRatio * 100:.2f}% at release (expected >= 25%)"
    assert tEnv is not None and float(tEnv[0]) <= float(env[-1]) + 1e-9

    vImpulse = np.zeros((4, 100), dtype=np.float64)
    vImpulse[:, 5] = 1.0
    tailShort = _causalHallTail(vImpulse, fsec, rt60Sec=0.8)
    tailLong = _causalHallTail(vImpulse, fsec, rt60Sec=2.4)
    assert float(np.sum(tailLong[:, 30:])) > 1.5 * float(np.sum(tailShort[:, 30:]))

    multiBasis = _buildTwoNoteMultiBasis(nBins=120)
    vObs = np.zeros((120, 120), dtype=np.float64)
    nRaw = NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.10, offsetSec=0.40, velocity=40, rawVelocity=100)
    nLow = NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.10, offsetSec=0.40, velocity=40, rawVelocity=40)
    vRaw1, _ = _projectMultiDynamicBasis([nRaw], vObs, multiBasis, cqtCfg)
    vRaw2, _ = _projectMultiDynamicBasis([nRaw, nRaw], vObs, multiBasis, cqtCfg)
    vLow, _ = _projectMultiDynamicBasis([nLow], vObs, multiBasis, cqtCfg)
    assert float(np.max(vRaw1)) > 2.0 * float(np.max(vLow))
    assert float(np.max(vRaw2)) == pytest.approx(float(np.max(vRaw1)), rel=1e-6)


