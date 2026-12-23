from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from engine.Config import CQTConfig
from engine.Schema import NoteEvent
from engine.spectral.CQTNMF import computePhaseInvariantCqt
from engine.synthesis.DynamicMixerSolver import (
    DYNAMIC_GAIN_MAP,
    _buildPredictedMatrix,
    _noteCqtScale,
    _solveRelativeGains,
)


def _blockAvg(vObs: np.ndarray, stride: int) -> np.ndarray:
    F, T = vObs.shape
    if stride <= 1:
        return vObs.copy()
    nFull = T // stride
    parts = []
    if nFull > 0:
        parts.append(vObs[:, : nFull * stride].reshape(F, nFull, stride).mean(axis=2))
    if T % stride != 0:
        parts.append(vObs[:, nFull * stride :].mean(axis=1, keepdims=True))
    return np.concatenate(parts, axis=1)


def test_staccato_block_averaging_no_12db_gain_drop() -> None:
    """[FX105.1 / Audit F-01] Staccato 1-frame and 2-frame notes at arbitrary phases keep unity gain (~1.0)."""
    F, T, stride, frameSec = 4, 40, 4, 0.02
    tSub = (T + stride - 1) // stride
    w = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64).T
    recMap = {("stac", 60): SimpleNamespace(sustainCqtNorm=1.0, sustainRms=0.05)}

    for durFrames in (1, 2):
        # 4 distinct phases mod 4: f0 = 0, 9, 18, 27
        notes = [
            NoteEvent(
                instrumentId="stac",
                midiPitch=60,
                dynamic="mf",
                onsetSec=f0 * frameSec,
                offsetSec=(f0 + durFrames) * frameSec,
            )
            for f0 in (0, 9, 18, 27)
        ]
        # True full-rate unity-gain CQT observation
        vFull = np.zeros((F, T), dtype=np.float64)
        for f0 in (0, 9, 18, 27):
            vFull[0, f0 : f0 + durFrames] += 1.0

        bBlock = _blockAvg(vFull, stride).reshape(-1)
        A = _buildPredictedMatrix(notes, ["stac"], w, {("stac", 60): 0}, recMap, F, tSub, T, stride, frameSec)
        gSolved = float((A[:, 0] @ bBlock) / max(1e-12, float(A[:, 0] @ A[:, 0])))
        assert gSolved == pytest.approx(1.0, abs=1e-3), f"dur={durFrames} frames solved to g={gSolved:.4f}"


def test_per_instrument_ridge_does_not_starve_rare_soloist() -> None:
    """[FX105.1 / Audit F-02] Rare soloist (4 bars in 40-bar symphony) with +9.5 dB imbalance is calibrated."""
    aStrings = np.zeros(100, dtype=np.float64)
    aStrings[:50] = math.sqrt(2.0)  # ||a_strings||^2 = 100.0
    aOboe = np.zeros(100, dtype=np.float64)
    aOboe[50:55] = math.sqrt(0.1)   # ||a_oboe||^2 = 0.5 (200x smaller than strings!)

    aScaled = np.column_stack([aStrings, aOboe])
    bMix = 1.0 * aStrings + 3.0 * aOboe  # Solo oboe is +9.54 dB louder!
    scfg = SimpleNamespace(mixerRidgeLambda=0.1, mixerGainMin=0.5, mixerGainMax=3.5)

    gRel, errBefore, errAfter, maxDev = _solveRelativeGains(aScaled, bMix, float(np.linalg.norm(bMix)), scfg)
    ratio = gRel[1] / max(1e-9, gRel[0])
    # True ratio is 3.0; per-column ridge with lambda=0.1 gives ~2.82 (vs old isotropic ~1.18 bypassed!)
    assert ratio > 2.4, f"Rare soloist starved by isotropic ridge: gRel={gRel}, ratio={ratio:.3f}"
    assert maxDev > 0.5
    assert errAfter < errBefore


def test_note_cqt_scale_consistent_units_and_exponent_with_real_cqt() -> None:
    """[FX105.2 / Audit F-03] Fallback _noteCqtScale matches real computePhaseInvariantCqt across A1..A7 (no 64x jump)."""
    ccfg = CQTConfig()
    sr = ccfg.sampleRate
    t = np.arange(sr * 2, dtype=np.float64) / sr

    for midiPitch, f0Hz in ((33, 55.0), (69, 440.0), (105, 3520.0)):
        sig = 0.05 * math.sqrt(2.0) * np.sin(2.0 * math.pi * f0Hz * t)
        V = computePhaseInvariantCqt(sig, ccfg)
        trueCqtNorm = float(np.linalg.norm(np.mean(V[:, 15:-15], axis=1)))
        recFallback = SimpleNamespace(sustainCqtNorm=0.0, sustainRms=0.05)
        estNorm = _noteCqtScale(recFallback, midiPitch)
        # Must agree with actual CQT L2 norm within 15% (old bug was 62.5x off!)
        assert estNorm == pytest.approx(trueCqtNorm, rel=0.15)


def test_dynamic_gain_map_covers_full_8_levels_monotonically() -> None:
    """[FX105.2 / Audit F-04] DYNAMIC_GAIN_MAP must support all 8 levels ppp..fff monotonically (no mf fallback)."""
    levels = ["ppp", "pp", "p", "mp", "mf", "f", "ff", "fff"]
    for lvl in levels:
        assert lvl in DYNAMIC_GAIN_MAP, f"Missing dynamic level {lvl!r} in DYNAMIC_GAIN_MAP"
    vals = [DYNAMIC_GAIN_MAP[lvl] for lvl in levels]
    assert vals == sorted(vals) and len(set(vals)) == 8
    assert DYNAMIC_GAIN_MAP["ppp"] < DYNAMIC_GAIN_MAP["pp"]
    assert DYNAMIC_GAIN_MAP["fff"] > DYNAMIC_GAIN_MAP["ff"]
    assert DYNAMIC_GAIN_MAP["mf"] == pytest.approx(1.0)


def test_ggeo_preserves_ratios_without_postclip_distortion_or_zero_explosion() -> None:
    """[FX105.3 / Audit F-06] Weighted gGeo must preserve pairwise ratios and never explode on 0.0 gain."""
    # (a) Ratio preservation when bounds=(0.5, 2.0) and true gains are [0.5, 0.5, 1.9] (ratio 3.80)
    # Orthogonal columns with equal energy
    A = np.eye(3, dtype=np.float64) * 10.0
    b = np.array([5.0, 5.0, 19.0], dtype=np.float64)
    scfg = SimpleNamespace(mixerRidgeLambda=1e-6, mixerGainMin=0.5, mixerGainMax=2.0)
    gRel, _, _, _ = _solveRelativeGains(A, b, float(np.linalg.norm(b)), scfg)
    # Pairwise ratio Inst3/Inst1 must stay ~3.80 (old bug collapsed it by -17.9% to 3.12!)
    assert (gRel[2] / gRel[0]) == pytest.approx(3.80, rel=0.03)
    assert np.all(gRel >= 0.5 - 1e-9) and np.all(gRel <= 2.0 + 1e-9)

    # (b) Zero gain with mixerGainMin=0.0 must NOT explode other instruments to mixerGainMax (2.0)!
    bZero = np.array([0.0, 10.0, 10.0], dtype=np.float64)
    scfgZero = SimpleNamespace(mixerRidgeLambda=1e-6, mixerGainMin=0.0, mixerGainMax=2.0)
    gRelZero, _, _, _ = _solveRelativeGains(A, bZero, float(np.linalg.norm(bZero)), scfgZero)
    assert gRelZero[0] == pytest.approx(0.0, abs=1e-3)
    assert gRelZero[1] == pytest.approx(1.0, abs=1e-2)
    assert gRelZero[2] == pytest.approx(1.0, abs=1e-2)


def test_bypass_preserves_upstream_gains_and_nan_never_maps_to_ff() -> None:
    """[FX106.1 & FX106.2 / Audit F-07, T-07, R-03] Preserve upstream gains, NaN->'mf', no production assert."""
    from pathlib import Path
    from engine.Schema import CandidateNoteGraph
    from engine.synthesis.DynamicMixerSolver import (
        _bypassResult,
        _classifyDynamicFromTimbreScore,
    )

    # (a) _bypassResult must preserve upstream calibrated graph.instrumentGains!
    gUp = CandidateNoteGraph(
        presetName="duet",
        durationSec=2.0,
        tempoBpm=120.0,
        notes=[],
        instrumentGains={"violin": 1.45, "cello": 0.72},
    )
    outG, sol = _bypassResult(
        gUp, [], {"violin": 1.0, "cello": 1.0}, {"violin": "mf", "cello": "mf"}, "already balanced"
    )
    assert outG.instrumentGains["violin"] == pytest.approx(1.45)
    assert outG.instrumentGains["cello"] == pytest.approx(0.72)
    assert sol.instrumentGains["violin"] == pytest.approx(1.45)

    # (b) NaN timbre score must return 'mf', NEVER 'ff'!
    assert _classifyDynamicFromTimbreScore(float("nan")) == "mf"
    assert _classifyDynamicFromTimbreScore(float("inf")) == "mf"

    # (c) Zero production `assert store is not None` in DynamicMixerSolver.py
    src = Path("engine/synthesis/DynamicMixerSolver.py").read_text(encoding="utf-8")
    assert "assert store is not None" not in src


def test_mixer_sleep_stereo_vobs_solo_non_keyboard_and_two_pianos() -> None:
    """[FX106.1 / Audit T-05, T-06] Solo non-keyboard sleeps, 2-piano ensemble wakes, stereo (2,N) & vObs work."""
    from engine.Schema import InstrumentSpec, InstrumentationPreset
    from engine.synthesis.DynamicMixerSolver import _isMixerSleeping

    dummyStore = object()
    n1 = [NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0.0, offsetSec=1.0)]
    monoOk = np.ones(4096, dtype=np.float32)

    soloCello = InstrumentationPreset(
        name="solo_cello",
        instruments=[
            InstrumentSpec(
                id="cello", name="Cello", abbreviation="Vc.", family="strings",
                musicxmlSound="strings.cello", midiProgram=43, midiMin=36, midiMax=84,
            )
        ],
    )
    soloPiano = InstrumentationPreset(
        name="solo_piano",
        instruments=[
            InstrumentSpec(
                id="piano_rh", name="Piano RH", abbreviation="Pno.", family="keyboard",
                musicxmlSound="keyboard.piano", midiProgram=1, midiMin=21, midiMax=108,
            ),
            InstrumentSpec(
                id="piano_lh", name="Piano LH", abbreviation="Pno.", family="keyboard",
                musicxmlSound="keyboard.piano", midiProgram=1, midiMin=21, midiMax=108,
            ),
        ],
    )
    twoPianos = InstrumentationPreset(
        name="two_pianos",
        instruments=[
            InstrumentSpec(
                id="piano_1", name="Piano 1", abbreviation="Pno.1", family="keyboard",
                musicxmlSound="keyboard.piano", midiProgram=1, midiMin=21, midiMax=108,
            ),
            InstrumentSpec(
                id="piano_2", name="Piano 2", abbreviation="Pno.2", family="keyboard",
                musicxmlSound="keyboard.piano", midiProgram=1, midiMin=21, midiMax=108,
            ),
        ],
    )

    # Solo cello sleeps; solo piano 2-staff sleeps; 2-piano ensemble WAKES!
    assert _isMixerSleeping(True, n1, monoOk, dummyStore, soloCello) is True  # type: ignore[arg-type]
    assert _isMixerSleeping(True, n1, monoOk, dummyStore, soloPiano) is True  # type: ignore[arg-type]
    assert _isMixerSleeping(True, n1, monoOk, dummyStore, twoPianos) is False  # type: ignore[arg-type]

    # Stereo channels-first (2, 4096) must NOT be treated as len(audio)==2 < 1024!
    stereo2N = np.ones((2, 4096), dtype=np.float32)
    assert _isMixerSleeping(True, n1, stereo2N, dummyStore, twoPianos) is False  # type: ignore[arg-type]

    # Empty audio with valid vObsPrecomputed must NOT be blocked!
    vObs = np.ones((84, 50), dtype=np.float64)
    assert _isMixerSleeping(True, n1, np.zeros(0, dtype=np.float32), dummyStore, twoPianos, vObsPrecomputed=vObs) is False  # type: ignore[arg-type]


def test_sweep_concurrent_bins_nan_lsq_guard_and_foreign_dup_presets(tmp_path) -> None:
    """[FX106.2 / Audit T-07, T-09, S-01, S-05, S-06] O(N log N) sweep, NaN guard, dup preset, dynamicRef!='mf'."""
    import time
    from engine.Config import SynthesisConfig
    from engine.Schema import CandidateNoteGraph, InstrumentSpec, InstrumentationPreset
    from engine.synthesis.DynamicMixerSolver import (
        _buildConcurrentFundamentalBinsMap,
        _solveRelativeGains,
        solveDynamicsAndMixer,
    )

    # (a) O(N log N) sweep-line on 3000 notes must finish well under 0.25s
    ccfg = CQTConfig()
    fmin = float(32.70319566)  # ~C1
    manyNotes = [
        NoteEvent(instrumentId="violin", midiPitch=60 + (i % 12), onsetSec=i * 0.05, offsetSec=i * 0.05 + 0.12)
        for i in range(3000)
    ]
    t0 = time.perf_counter()
    avoidMap = _buildConcurrentFundamentalBinsMap(manyNotes, ccfg, fmin)
    elapsed = time.perf_counter() - t0
    assert len(avoidMap) == 3000
    assert len(avoidMap[1]) >= 1
    assert elapsed < 0.25

    # (b) NaN in _solveRelativeGains fails cleanly with ValueError (no unhandled scipy crash)
    scfg = SynthesisConfig()
    A = np.eye(2, dtype=np.float64)
    A[0, 0] = float("nan")
    with pytest.raises(ValueError):
        _solveRelativeGains(A, np.ones(2), 1.0, scfg)

    # (c) Duplicate preset IDs (via model_construct) + foreign instrumentId + NaN vObsPrecomputed handled cleanly
    dupPreset = InstrumentationPreset.model_construct(
        name="dup_duet",
        description="",
        instruments=[
            InstrumentSpec(
                id="violin", name="Vln1", abbreviation="Vln.", family="strings",
                musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=100,
            ),
            InstrumentSpec(
                id="violin", name="Vln2", abbreviation="Vln.", family="strings",
                musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=100,
            ),
            InstrumentSpec(
                id="cello", name="Vc", abbreviation="Vc.", family="strings",
                musicxmlSound="strings.cello", midiProgram=43, midiMin=36, midiMax=84,
            ),
        ],
    )
    gForeign = CandidateNoteGraph(
        presetName="dup_duet",
        durationSec=2.0,
        tempoBpm=120.0,
        notes=[
            NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=0.1, offsetSec=1.0, dynamic="f"),
            NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0.1, offsetSec=1.0, dynamic="f"),
            NoteEvent(instrumentId="flute_foreign", midiPitch=72, onsetSec=0.1, offsetSec=1.0, dynamic="f"),
        ],
    )
    # dynamicRef="f" must normalize dynMult relative to "f" (1.0, NOT 1.35x double scale!)
    w = np.ones((4, 2), dtype=np.float64)
    recMap = {("violin", 69): SimpleNamespace(sustainCqtNorm=1.0, sustainRms=0.05)}
    aRefF = _buildPredictedMatrix(
        gForeign.notes[:1], ["violin"], w, {("violin", 69): 0}, recMap, 4, 10, 10, 1, 0.1, dynamicRef="f"
    )
    aRefMf = _buildPredictedMatrix(
        [gForeign.notes[0].model_copy(update={"dynamic": "mf"})],
        ["violin"], w, {("violin", 69): 0}, recMap, 4, 10, 10, 1, 0.1, dynamicRef="mf",
    )
    assert np.allclose(aRefF, aRefMf)

    # NaN vObsPrecomputed in solveDynamicsAndMixer must bypass cleanly (no scipy crash!)
    class _StubStore:
        def loadBasisMatrix(self, **kwargs):
            return np.ones((ccfg.nBins, 2), dtype=np.float64), [("violin", 69), ("cello", 48)], [], None

    vNan = np.ones((ccfg.nBins, 40), dtype=np.float64)
    vNan[0, 0] = float("nan")
    _, solNan = solveDynamicsAndMixer(
        gForeign, np.zeros(0, dtype=np.float32), dupPreset, _StubStore(), ccfg, scfg,  # type: ignore[arg-type]
        vObsPrecomputed=vNan,
    )
    assert solNan.mixerBypassed is True


def test_rf2b3_21_piano_concerto_cadenza_bypass_and_tied_two_hand_gains() -> None:
    """[RF2B3-21] Solo piano cadenza in concerto bypasses LSQ; full concerto ties piano_rh == piano_lh gain."""
    from engine.Config import SynthesisConfig
    from engine.Schema import CandidateNoteGraph, InstrumentSpec, InstrumentationPreset
    from engine.synthesis.DynamicMixerSolver import solveDynamicsAndMixer

    ccfg = CQTConfig()
    scfg = SynthesisConfig(mixerBypassTolerance=0.01)
    F, T = int(ccfg.nBins), 60
    concerto = InstrumentationPreset(
        name="piano_concerto",
        instruments=[
            InstrumentSpec(id="piano_rh", name="Piano RH", abbreviation="Pno.", family="keyboard", musicxmlSound="keyboard.piano", midiProgram=1, midiMin=21, midiMax=108),
            InstrumentSpec(id="piano_lh", name="Piano LH", abbreviation="Pno.", family="keyboard", musicxmlSound="keyboard.piano", midiProgram=1, midiMin=21, midiMax=108),
            InstrumentSpec(id="violin", name="Violin", abbreviation="Vln.", family="strings", musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=93),
        ],
    )
    w = np.zeros((F, 3), dtype=np.float64)
    w[120, 0] = 1.0  # piano_rh C5
    w[72, 1] = 1.0   # piano_lh C3
    w[156, 2] = 1.0  # violin C6
    keys = [("piano_rh", 72), ("piano_lh", 48), ("violin", 84)]
    recs = [
        SimpleNamespace(instrumentId="piano_rh", midiPitch=72, sustainCqtNorm=1.0, sustainRms=0.05),
        SimpleNamespace(instrumentId="piano_lh", midiPitch=48, sustainCqtNorm=1.0, sustainRms=0.05),
        SimpleNamespace(instrumentId="violin", midiPitch=84, sustainCqtNorm=1.0, sustainRms=0.05),
    ]

    class _ConcertoStore:
        def loadBasisMatrix(self, **kwargs):
            return w, keys, recs, None

    nRh = NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.05, offsetSec=0.55, dynamic="mf", velocity=84)
    nLh = NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.05, offsetSec=0.55, dynamic="mf", velocity=84)
    nVln = NoteEvent(instrumentId="violin", midiPitch=84, onsetSec=0.05, offsetSec=0.55, dynamic="mf", velocity=84)

    # [RF2B3-21a] Solo piano cadenza (0 violin notes) with strong RH/LH imbalance MUST bypass LSQ -> unity gains!
    vCad = np.zeros((F, T), dtype=np.float64)
    vCad[120, 4:48] = 2.0
    vCad[72, 4:48] = 0.5
    gCad = CandidateNoteGraph(presetName="piano_concerto", durationSec=0.7, tempoBpm=120.0, notes=[nRh, nLh])
    _, solCad = solveDynamicsAndMixer(
        gCad, np.zeros(0, dtype=np.float32), concerto, _ConcertoStore(), ccfg, scfg,  # type: ignore[arg-type]
        vObsPrecomputed=vCad,
    )
    assert solCad.mixerBypassed is True, f"Solo piano cadenza in concerto was not bypassed: {solCad}"
    assert solCad.instrumentGains == {"piano_rh": 1.0, "piano_lh": 1.0, "violin": 1.0}

    # [RF2B3-21b] Piano (RH+LH) + Violin active together: piano_rh & piano_lh MUST share identical physical gain!
    vFull = np.zeros((F, T), dtype=np.float64)
    vFull[120, 4:48] = 2.2
    vFull[72, 4:48] = 1.4
    vFull[156, 4:48] = 0.45
    gFull = CandidateNoteGraph(presetName="piano_concerto", durationSec=0.7, tempoBpm=120.0, notes=[nRh, nLh, nVln])
    _, solFull = solveDynamicsAndMixer(
        gFull, np.zeros(0, dtype=np.float32), concerto, _ConcertoStore(), ccfg, scfg,  # type: ignore[arg-type]
        vObsPrecomputed=vFull,
    )
    assert solFull.mixerBypassed is False
    gRh = solFull.instrumentGains["piano_rh"]
    gLh = solFull.instrumentGains["piano_lh"]
    gVln = solFull.instrumentGains["violin"]
    assert abs(gRh - gLh) < 1e-6, f"Piano RH/LH split into divergent gains: rh={gRh}, lh={gLh}"
    assert gRh > gVln + 0.25, f"Expected piano louder than violin: piano={gRh}, violin={gVln}"

