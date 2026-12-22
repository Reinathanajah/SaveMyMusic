"""FX15 contract tests for engine/dna/Schema.py (Audit #128)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

import engine.dna.Schema as dna_schema
from engine.dna.Schema import (
    BarFootprintNode,
    Basis1MelodicVector,
    Basis2OrnamentVector,
    Basis3SoundVector,
    LaplaceComplexShard,
)


def _validNode(**overrides) -> BarFootprintNode:
    base = dict(
        pieceId="piece_a",
        styleLabel="chopin",
        measureNumber=1,
        instrumentId="piano_rh",
        startSec=0.0,
        endSec=2.0,
        noteCount=4,
        basis1=Basis1MelodicVector(noteDensity=0.5),
        basis2=Basis2OrnamentVector(),
        basis3=Basis3SoundVector(),
        laplaceShard=LaplaceComplexShard(),
        bitstringU64=123456,
        mortonU24=42,
    )
    base.update(overrides)
    return BarFootprintNode(**base)


def test_fx15_1_laplace_to_complex_array_math_and_nan_guard() -> None:
    """FX15.1: No saturation on [-18,-12], injective (A, sigma), no 7.39x staccato suppression, no (nan+nanj)."""
    # 1. No saturation on sigma in [-18, -12]
    s12 = LaplaceComplexShard(magnitudes=[1.0] + [0.0] * 7, dampingSigmas=[-12.0] + [0.0] * 7)
    s18 = LaplaceComplexShard(magnitudes=[1.0] + [0.0] * 7, dampingSigmas=[-18.0] + [0.0] * 7)
    z12 = s12.toComplexArray()
    z18 = s18.toComplexArray()
    assert z12.shape == (8,) and z12.dtype == np.complex128
    assert not np.allclose(z12, z18), f"Sigma [-18,-12] saturated identically: {z12[0]} vs {z18[0]}"

    # 2. Injective (no amplitude-damping aliasing: A=1, sigma=-6 vs A=exp(-1), sigma=0, nor equal-modulus)
    sHiFast = LaplaceComplexShard(magnitudes=[1.0] + [0.0] * 7, dampingSigmas=[-6.0] + [0.0] * 7)
    sLoSlow = LaplaceComplexShard(magnitudes=[math.exp(-1.0)] + [0.0] * 7, dampingSigmas=[0.0] * 8)
    zHiFast = sHiFast.toComplexArray()
    zLoSlow = sLoSlow.toComplexArray()
    assert float(np.linalg.norm(zHiFast - zLoSlow)) > 0.10, "Amplitude-damping aliasing detected"

    sSameMod = LaplaceComplexShard(magnitudes=[float(abs(zHiFast[0]))] + [0.0] * 7, dampingSigmas=[0.0] * 8)
    assert float(np.linalg.norm(zHiFast - sSameMod.toComplexArray())) > 0.10, "Equal-modulus damping aliasing detected"

    # 3. No 7.39x staccato norm suppression (norm ratio sustained / staccato must stay bounded < 1.5x)
    sSus = LaplaceComplexShard(magnitudes=[1.0] + [0.0] * 7, dampingSigmas=[0.0] * 8)
    normRatio = float(np.linalg.norm(sSus.toComplexArray()) / np.linalg.norm(z12))
    assert normRatio < 1.5, f"Staccato norm over-suppressed by {normRatio:.2f}x"

    # 4. Block NaN/Inf on construction AND fail-loud even if bypassed via model_construct
    with pytest.raises(ValidationError):
        LaplaceComplexShard(dampingSigmas=[float("nan")] + [0.0] * 7)
    corrupted = LaplaceComplexShard.model_construct(
        magnitudes=(1.0,) + (0.0,) * 7,
        dampingSigmas=(float("nan"),) + (0.0,) * 7,
        freqModDomega=(0.0,) * 8,
        onsetSharpness=0.0,
        meanDampingSigma=0.0,
        meanVibratoCents=0.0,
    )
    with pytest.raises(ValueError, match="finite"):
        corrupted.toComplexArray()


def test_fx15_2a_vector_and_laplace_scalar_validators() -> None:
    """FX15.2a: All 6 vector fields + 2 Laplace scalars reject NaN/Inf and out-of-domain values."""
    badSpecs = [
        (Basis1MelodicVector, {"intervalHist6": [-0.1, 0.0, 0.0, 0.0, 0.0, 0.0]}),
        (Basis1MelodicVector, {"intervalHist6": [1.5, 0.0, 0.0, 0.0, 0.0, 0.0]}),
        (Basis1MelodicVector, {"intervalHist6": [float("nan")] + [0.0] * 5}),
        (Basis3SoundVector, {"familyOnehot5": [1.2, 0.0, 0.0, 0.0, 0.0]}),
        (Basis3SoundVector, {"harmonicProfile8": [float("inf")] + [0.0] * 7}),
        (LaplaceComplexShard, {"magnitudes": [1.5] + [0.0] * 7}),
        (LaplaceComplexShard, {"dampingSigmas": [1.0] + [0.0] * 7}),
        (LaplaceComplexShard, {"freqModDomega": [-0.2] + [0.0] * 7}),
        (LaplaceComplexShard, {"meanDampingSigma": float("inf")}),
        (LaplaceComplexShard, {"meanDampingSigma": 0.5}),
        (LaplaceComplexShard, {"meanVibratoCents": float("-inf")}),
        (LaplaceComplexShard, {"meanVibratoCents": -1.0}),
    ]
    for modelCls, kwargs in badSpecs:
        with pytest.raises(ValidationError):
            modelCls(**kwargs)


def test_fx15_2b_node_time_bounds_ids_and_note_count_zero() -> None:
    """FX15.2b: BarFootprintNode rejects endSec <= startSec, empty/delimiter IDs, and noteCount==0 with active Basis1."""
    badNodes = [
        {"startSec": 10.0, "endSec": 2.0},
        {"startSec": 2.0, "endSec": 2.0},
        {"instrumentId": ""},
        {"pieceId": "   "},
        {"styleLabel": "a|b\tc"},
        {"noteCount": 0, "basis1": Basis1MelodicVector(noteDensity=0.5)},
    ]
    for overrides in badNodes:
        with pytest.raises(ValidationError):
            _validNode(**overrides)


def test_fx15_2c_sustained_node_roundtrip_and_immutability() -> None:
    """FX15.2c: Sustained cross-bar node roundtrips cleanly and frozen models block post-construction mutation."""
    sustained = _validNode(
        noteCount=0,
        basis1=Basis1MelodicVector(),
        basis2=Basis2OrnamentVector(durationDutyCycle=0.9),
    )
    roundTripped = BarFootprintNode.model_validate_json(sustained.model_dump_json())
    assert roundTripped == sustained

    node = _validNode()
    with pytest.raises((ValidationError, TypeError)):
        node.basis1.intervalHist6 = [0.5]  # type: ignore[misc]
    with pytest.raises((ValidationError, TypeError)):
        node.bitstringU64 = -999  # type: ignore[misc]
    assert not isinstance(node.basis1.intervalHist6, list), "Vector field must not allow in-place list mutation"
    assert node.planarVector48().shape == (48,)


def test_fx15_3_float64_precision_and_dimension_constants() -> None:
    """FX15.3: toArray()/planarVector48() return float64 without float32 drift, and DIM_* SSOT constants exist."""
    assert dna_schema.DIM_BASIS1 == 20
    assert dna_schema.DIM_BASIS2 == 12
    assert dna_schema.DIM_BASIS3 == 16
    assert dna_schema.DIM_PLANAR == 48
    assert dna_schema.DIM_LAPLACE == 8
    assert dna_schema.DIM_BASIS1 + dna_schema.DIM_BASIS2 + dna_schema.DIM_BASIS3 == dna_schema.DIM_PLANAR

    preciseVal = 0.15000001
    b1 = Basis1MelodicVector(noteDensity=preciseVal)
    b2 = Basis2OrnamentVector(dynamicLevelNorm=preciseVal)
    b3 = Basis3SoundVector(registerNorm=preciseVal)
    a1, a2, a3 = b1.toArray(), b2.toArray(), b3.toArray()
    assert a1.dtype == np.float64 and a1.shape == (dna_schema.DIM_BASIS1,)
    assert a2.dtype == np.float64 and a2.shape == (dna_schema.DIM_BASIS2,)
    assert a3.dtype == np.float64 and a3.shape == (dna_schema.DIM_BASIS3,)
    assert abs(float(a1[0]) - preciseVal) == 0.0, f"Precision drift in float64 toArray: {a1[0]}"

    node = _validNode(basis1=b1, basis2=b2, basis3=b3)
    vec48 = node.planarVector48()
    assert vec48.dtype == np.float64
    assert vec48.shape == (dna_schema.DIM_PLANAR,)
    assert abs(float(vec48[0]) - preciseVal) == 0.0


def test_rf12_r3_14_laplace_3d_real_tensor_disambiguates_c8_collision() -> None:
    """RF12 / R3-14 (HIGH): toRealTensor3d() returns strictly injective (8, 3) float64 separating C^8 projection collisions."""
    # Construct two distinct (A, sigma, d_omega) triples that collide to the SAME complex point z_0 in C^8:
    # u_sigma2 = 0.3, u_omega2 = 0.2 -> phase2 = pi/2*0.2 - pi/3*0.3 = 0.0; amp2 = 1.0 * exp(-0.35*0.3) -> choose amp1 = exp(-0.35*0.3), sigma1 = 0, omega1 = 0.
    uSig = 0.3
    sigmaVal = -(12.0 * uSig) / (1.0 - uSig)
    uOmg = 0.2
    omegaVal = (0.5 * uOmg) / (1.0 - uOmg)
    ampColliding = math.exp(-0.35 * uSig)

    sA = LaplaceComplexShard(
        magnitudes=[ampColliding] + [0.0] * 7,
        dampingSigmas=[0.0] * 8,
        freqModDomega=[0.0] * 8,
        meanDampingSigma=0.0,
    )
    sB = LaplaceComplexShard(
        magnitudes=[1.0] + [0.0] * 7,
        dampingSigmas=[sigmaVal] + [0.0] * 7,
        freqModDomega=[omegaVal] + [0.0] * 7,
        meanDampingSigma=sigmaVal,
    )
    # In C^8 they collide, while lossless 3-channel R^(8x3) tensor strictly separates them!
    assert np.allclose(sA.toComplexArray(), sB.toComplexArray(), atol=1e-9)
    tA = sA.toRealTensor3d()
    tB = sB.toRealTensor3d()
    assert tA.shape == (8, 3) and tA.dtype == np.float64
    assert float(np.linalg.norm(tA - tB)) > 0.25
    assert "sigmaDist" in (LaplaceComplexShard.toComplexArray.__doc__ or "")


def test_rf12_r3_15_simplex_mean_sigma_and_extended_note_count_zero() -> None:
    """RF12 / R3-15 (MED): Simplex guards on Basis1/Basis3, meanDampingSigma consistency, and extended noteCount==0 guards."""
    # Simplex violations on Basis1 (contour, stepwise+leap, intervalHist6) and Basis3 (familyOnehot5)
    simplexBad = [
        (Basis1MelodicVector, {"contourUpRatio": 0.6, "contourDownRatio": 0.6}),
        (Basis1MelodicVector, {"stepwiseRatio": 0.7, "leapRatio": 0.5}),
        (Basis1MelodicVector, {"intervalHist6": [0.3, 0.3, 0.3, 0.3, 0.0, 0.0]}),
        (Basis3SoundVector, {"familyOnehot5": [1.0, 1.0, 0.0, 0.0, 0.0]}),
    ]
    for modelCls, kwargs in simplexBad:
        with pytest.raises(ValidationError):
            modelCls(**kwargs)

    # meanDampingSigma inconsistent with dampingSigmas must raise ValidationError
    with pytest.raises(ValidationError):
        LaplaceComplexShard(magnitudes=[1.0] + [0.0] * 7, dampingSigmas=[0.0] * 8, meanDampingSigma=-8.0)
    with pytest.raises(ValidationError):
        LaplaceComplexShard(magnitudes=[1.0] * 8, dampingSigmas=[-2.0] * 8, meanDampingSigma=-12.0)
    with pytest.raises(ValidationError):
        LaplaceComplexShard(magnitudes=[1.0] * 8, dampingSigmas=[-12.0] * 8, meanDampingSigma=-1.0)

    # Extended noteCount==0 guard catches Basis1 pitchSpanNorm/harmonicTension/pitchClassEntropy and silent Basis2 articulation
    for overrides in (
        {"noteCount": 0, "basis1": Basis1MelodicVector(pitchSpanNorm=0.5)},
        {"noteCount": 0, "basis1": Basis1MelodicVector(harmonicTension=0.4)},
        {"noteCount": 0, "basis1": Basis1MelodicVector(pitchClassEntropy=0.6)},
        {"noteCount": 0, "basis1": Basis1MelodicVector(), "basis2": Basis2OrnamentVector(staccatoRatio=0.5, durationDutyCycle=0.0)},
        {"noteCount": 0, "basis1": Basis1MelodicVector(), "basis2": Basis2OrnamentVector(dynamicVariance=0.4, durationDutyCycle=0.0)},
    ):
        with pytest.raises(ValidationError):
            _validNode(**overrides)


def test_rf4_01_b2_18_bar_packer_interval_hist6_ntrans6_simplex() -> None:
    """[RF4-01 / B2-18] 6-transition bar hitting all 6 interval buckets must not crash Basis1MelodicVector simplex 1.0001."""
    from engine.dna.BarPackerFeatures import _buildBasis1
    from engine.Schema import NoteEvent

    pitches = [60, 60, 62, 65, 70, 77, 89]  # diffs: 0, 2, 3, 5, 7, 12 -> 1 hit in every bucket (6 * 1/6)
    notes = [
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=p,
            onsetSec=round(0.2 * i, 4),
            offsetSec=round(0.2 * i + 0.15, 4),
            velocity=80,
            voice=1,
        )
        for i, p in enumerate(pitches)
    ]
    b1 = _buildBasis1(
        barNotes=notes,
        allBarNotes=notes,
        barStart=0.0,
        secPerBeat=0.5,
        beatsPerBar=4.0,
        diatonicPcs={0, 2, 4, 5, 7, 9, 11},
        tripletFraction=0.0,
    )
    assert len(b1.intervalHist6) == 6
    assert sum(b1.intervalHist6) <= 1.0001
    assert all(v == pytest.approx(1.0 / 6.0, abs=1e-5) for v in b1.intervalHist6)


def test_rf4_03_bar_packer_contour_ratios_ntrans19_ieee754_simplex() -> None:
    """[RF4-03] nTrans=19 (2 up, 12 down, 5 repeat) must not fail Basis1MelodicVector simplex 1.0001 via 4-decimal IEEE-754 sum."""
    from engine.dna.BarPackerFeatures import _buildBasis1
    from engine.Schema import NoteEvent

    # 20 notes -> 19 transitions: 2 up (+1), 12 down (-1), 5 repeat (0)
    deltas = [1] * 2 + [-1] * 12 + [0] * 5
    pitches = [72]
    for d in deltas:
        pitches.append(pitches[-1] + d)
    notes = [
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=p,
            onsetSec=round(0.1 * i, 4),
            offsetSec=round(0.1 * i + 0.08, 4),
            velocity=80,
            voice=1,
        )
        for i, p in enumerate(pitches)
    ]
    b1 = _buildBasis1(
        barNotes=notes,
        allBarNotes=notes,
        barStart=0.0,
        secPerBeat=0.5,
        beatsPerBar=4.0,
        diatonicPcs={0, 2, 4, 5, 7, 9, 11},
        tripletFraction=0.0,
    )
    assert (b1.contourUpRatio + b1.contourDownRatio + b1.contourRepeatRatio) <= 1.0001
    assert b1.contourUpRatio == pytest.approx(2.0 / 19.0, abs=1e-5)
    assert b1.contourDownRatio == pytest.approx(12.0 / 19.0, abs=1e-5)
    assert b1.contourRepeatRatio == pytest.approx(5.0 / 19.0, abs=1e-5)


