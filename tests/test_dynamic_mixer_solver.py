from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from engine.calibration.DeTailStore import DeTailStore
from engine.Config import CQTConfig, SynthesisConfig
from engine.Schema import CandidateNoteGraph, DeTailRecord, InstrumentationPreset, NoteEvent
from engine.spectral.CQTNMF import computePhaseInvariantCqt
from engine.synthesis.DynamicMixerSolver import (
    DYNAMIC_GAIN_MAP,
    _classifyDynamicFromTimbreScore,
    estimateTimbreDynamics,
    solveDynamicsAndMixer,
)
from tests._audio_helpers import SR, synthesizeHarmonicTone


def _cqtFrequencies(cqtCfg: CQTConfig) -> np.ndarray:
    fmin = 440.0 * (2.0 ** ((float(cqtCfg.fminMidi) - 69.0) / 12.0))
    return fmin * (2.0 ** (np.arange(cqtCfg.nBins, dtype=np.float64) / float(cqtCfg.binsPerOctave)))


def _unitCqtMean(sig: np.ndarray, cqtCfg: CQTConfig) -> tuple[np.ndarray, float, np.ndarray]:
    V = computePhaseInvariantCqt(sig, cqtCfg)
    margin = max(1, V.shape[1] // 6)
    core = V[:, margin:-margin] if V.shape[1] > 2 * margin else V
    vec = np.mean(core, axis=1)
    norm = float(np.linalg.norm(vec))
    assert norm > 1e-6, f"Degenerate synthetic CQT norm={norm}"
    return (vec / norm).astype(np.float32), norm, vec


def _buildSyntheticStore(
    tmpPath: Path, preset: InstrumentationPreset
) -> tuple[DeTailStore, np.ndarray, np.ndarray]:
    """Create deterministic calibrated store with distinct wTail != wSus and attackRms != sustainRms."""
    cqtCfg = CQTConfig()
    vlnMf = synthesizeHarmonicTone(
        69, durationSec=2.0, sr=SR, amplitude=0.20, harmonics=(1.0, 0.50, 0.25, 0.12, 0.06)
    )
    vlnTail = synthesizeHarmonicTone(
        69, durationSec=1.0, sr=SR, amplitude=0.09, harmonics=(1.0, 0.18, 0.04)
    )
    vcMf = synthesizeHarmonicTone(
        48, durationSec=2.0, sr=SR, amplitude=0.20, harmonics=(1.0, 0.58, 0.28, 0.14, 0.05)
    )
    vcTail = synthesizeHarmonicTone(
        48, durationSec=1.0, sr=SR, amplitude=0.09, harmonics=(1.0, 0.22, 0.05)
    )

    store = DeTailStore(tmpPath / "synth_cal.sqlite")
    freqs = _cqtFrequencies(cqtCfg)

    items = []
    specs = [
        ("violin", 69, vlnMf, vlnTail, [1.0, 0.50, 0.25, 0.12, 0.06]),
        ("cello", 48, vcMf, vcTail, [1.0, 0.58, 0.28, 0.14, 0.05]),
    ]
    for instId, midiP, sig, tailSig, harms in specs:
        unitSus, normSus, vecSus = _unitCqtMean(sig, cqtCfg)
        unitTail, normTail, _ = _unitCqtMean(tailSig, cqtCfg)
        assert float(np.linalg.norm(unitTail - unitSus)) > 0.05, (
            f"Synthetic wTail must differ meaningfully from wSus for {instId}"
        )
        centroid = float(np.dot(freqs, vecSus) / (float(np.sum(vecSus)) + 1e-12))
        sustainRms = float(np.sqrt(np.mean(sig.astype(np.float64) ** 2)))
        attackRms = sustainRms * 1.25
        rec = DeTailRecord(
            instrumentId=instId,
            midiPitch=midiP,
            dynamic="mf",
            sampleRate=SR,
            nCqtBins=cqtCfg.nBins,
            spectralCentroidHz=round(centroid, 2),
            attackRms=round(attackRms, 6),
            sustainRms=round(sustainRms, 6),
            sustainCqtNorm=round(normSus, 6),
            tailCqtNorm=round(normTail, 6),
            tailDecaySec=0.22,
            harmonicRatios=harms,
        )
        items.append((rec, unitSus, unitTail))

    store.upsertMany(preset.name, items)
    return store, vlnMf, vcMf


def test_timbre_dynamics_centroid_classification(
    tmp_path: Path, duet_preset: InstrumentationPreset
) -> None:
    """FX131.1: Lock velocity=80 and amplitude=0.20 identical; vary ONLY harmonic centroid."""
    store, _, _ = _buildSyntheticStore(tmp_path, duet_preset)

    # Identical amplitude & identical velocity=80: ONLY audio spectral centroid differs!
    darkVln = synthesizeHarmonicTone(
        69, durationSec=2.0, sr=SR, amplitude=0.20, harmonics=(1.0, 0.03, 0.005)
    )
    brightVln = synthesizeHarmonicTone(
        69, durationSec=2.0, sr=SR, amplitude=0.20, harmonics=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    )
    audio = np.concatenate([darkVln, brightVln])

    notes = [
        NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=0.0, offsetSec=1.9, velocity=80),
        NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=2.0, offsetSec=3.9, velocity=80),
    ]
    updated, instDyns = estimateTimbreDynamics(notes, audio, duet_preset, store, CQTConfig())
    assert updated[0].dynamic in {"pp", "p", "mp"}, (
        f"Dark centroid (vel=80) expected soft dynamic, got {updated[0].dynamic!r}"
    )
    assert updated[1].dynamic in {"f", "ff"}, (
        f"Bright centroid (vel=80) expected loud dynamic, got {updated[1].dynamic!r}"
    )
    assert "violin" in instDyns and instDyns["violin"] in DYNAMIC_GAIN_MAP, (
        f"Invalid instDynamics report: {instDyns}"
    )


def _assertBalancedBypass(
    baseGraph: CandidateNoteGraph,
    origDyns: list[str],
    gBal: CandidateNoteGraph,
    solBal,
) -> None:
    assert [n.dynamic for n in baseGraph.notes] == origDyns, "Input baseGraph notes mutated in-place"
    assert solBal.mixerBypassed is True, f"Expected solBal.mixerBypassed=True, got {solBal}"
    assert gBal.mixerBypassed is True, f"Expected gBal.mixerBypassed=True, got {gBal.mixerBypassed}"
    assert math.isclose(solBal.instrumentGains["violin"], 1.0, abs_tol=1e-6), f"Unexpected bal gains: {solBal.instrumentGains}"
    assert math.isclose(solBal.instrumentGains["cello"], 1.0, abs_tol=1e-6), f"Unexpected bal gains: {solBal.instrumentGains}"
    assert gBal.instrumentGains == solBal.instrumentGains, f"Graph gains mismatch: {gBal.instrumentGains} != {solBal.instrumentGains}"


def test_mixer_solver_bypasses_balanced_and_recovers_gain_imbalance(
    tmp_path: Path, duet_preset: InstrumentationPreset
) -> None:
    """FX131.2: Verify bypass and two-sided accuracy around g_true=3.0."""
    store, vlnMf, vcMf = _buildSyntheticStore(tmp_path, duet_preset)
    baseNotes = [
        NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=0.05, offsetSec=1.95, velocity=80),
        NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0.05, offsetSec=1.95, velocity=80),
    ]
    baseGraph = CandidateNoteGraph(
        presetName=duet_preset.name,
        durationSec=2.0,
        tempoBpm=120.0,
        notes=baseNotes,
    )
    origDyns = [n.dynamic for n in baseGraph.notes]

    # Case 1: Balanced mixture (unity 1.0x Violin + 1.0x Cello, master scale 0.7x) -> MUST bypass!
    gBal, solBal = solveDynamicsAndMixer(
        baseGraph, 0.7 * (vlnMf + vcMf), duet_preset, store, CQTConfig(), SynthesisConfig()
    )
    _assertBalancedBypass(baseGraph, origDyns, gBal, solBal)

    # Case 2: Planted imbalance g_true = 1.8 / 0.6 = 3.0 -> two-sided accuracy 2.1 <= ratio <= 4.0
    imbalancedAudio = 1.8 * vlnMf + 0.6 * vcMf
    gImb, solImb = solveDynamicsAndMixer(
        baseGraph, imbalancedAudio, duet_preset, store, CQTConfig(), SynthesisConfig()
    )
    assert solImb.mixerBypassed is False, f"Expected engaged mixer, got {solImb}"
    assert gImb.mixerBypassed is False, f"Expected gImb.mixerBypassed=False, got {gImb.mixerBypassed}"
    assert solImb.predictedErrorAfter < solImb.predictedErrorBefore, (
        f"Mixer failed to reduce error: before={solImb.predictedErrorBefore}, after={solImb.predictedErrorAfter}"
    )
    assert gImb.instrumentGains == solImb.instrumentGains, "Output graph gains out of sync with solution"
    vGain = solImb.instrumentGains["violin"]
    cGain = solImb.instrumentGains["cello"]
    ratio = vGain / max(1e-6, cGain)
    assert 2.1 <= ratio <= 4.0, (
        f"Expected gain ratio within [2.1, 4.0] for g_true=3.0, got {ratio:.3f} (gains={solImb.instrumentGains})"
    )
    assert vGain > 1.2, f"Violin gain too low for 1.8/0.6 mix: {solImb.instrumentGains}"
    assert cGain < 0.85, f"Cello gain too high for 1.8/0.6 mix: {solImb.instrumentGains}"


def test_mixer_solver_sparse_soloist_not_pinned(
    tmp_path: Path, duet_preset: InstrumentationPreset
) -> None:
    """FX131.2: Sparse soloist (0.5s loud cello over 6s violin) must not be pinned near 1.0."""
    store, _, _ = _buildSyntheticStore(tmp_path, duet_preset)
    vlnLong = synthesizeHarmonicTone(
        69, durationSec=6.0, sr=SR, amplitude=0.20, harmonics=(1.0, 0.50, 0.25, 0.12, 0.06)
    )
    vcShort = synthesizeHarmonicTone(
        48, durationSec=0.5, sr=SR, amplitude=0.20, harmonics=(1.0, 0.58, 0.28, 0.14, 0.05)
    )
    sparseAudio = 0.8 * vlnLong.copy()
    s0 = int(2.0 * SR)
    sparseAudio[s0 : s0 + len(vcShort)] += 2.4 * vcShort
    sparseGraph = CandidateNoteGraph(
        presetName=duet_preset.name,
        durationSec=6.0,
        tempoBpm=120.0,
        notes=[
            NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=0.05, offsetSec=5.95, velocity=80),
            NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=2.00, offsetSec=2.50, velocity=80),
        ],
    )
    _, solSparse = solveDynamicsAndMixer(
        sparseGraph, sparseAudio, duet_preset, store, CQTConfig(), SynthesisConfig()
    )
    sparseRatio = solSparse.instrumentGains["cello"] / max(1e-6, solSparse.instrumentGains["violin"])
    assert sparseRatio > 1.6, (
        f"Sparse soloist cello gain pinned near unity: ratio={sparseRatio:.3f}, gains={solSparse.instrumentGains}"
    )


def test_mixer_solver_nan_safety_and_ppp_fff_gain_map(
    tmp_path: Path, duet_preset: InstrumentationPreset
) -> None:
    """FX131.2: NaN audio never mislabels 'ff', and DYNAMIC_GAIN_MAP covers full 8-level ppp..fff."""
    levels = ("ppp", "pp", "p", "mp", "mf", "f", "ff", "fff")
    for lvl in levels:
        assert lvl in DYNAMIC_GAIN_MAP, f"Missing {lvl!r} in DYNAMIC_GAIN_MAP"
    gains = [DYNAMIC_GAIN_MAP[lvl] for lvl in levels]
    assert gains == sorted(gains) and len(set(gains)) == 8, f"DYNAMIC_GAIN_MAP not strictly monotonic: {gains}"
    assert math.isclose(DYNAMIC_GAIN_MAP["mf"], 1.0, abs_tol=1e-9), f"mf gain must be 1.0, got {DYNAMIC_GAIN_MAP['mf']}"
    assert _classifyDynamicFromTimbreScore(float("nan")) == "mf", "NaN timbreScore must never classify as 'ff'"

    store, vlnMf, vcMf = _buildSyntheticStore(tmp_path, duet_preset)
    nanAudio = vlnMf.copy()
    nanAudio[1000:1020] = np.nan
    notes = [NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=0.05, offsetSec=1.90, velocity=80)]
    # Raw NaN audio fails loud at CQT boundary; NaN precomputed CQT frames must never classify as 'ff'
    with pytest.raises(ValueError):
        estimateTimbreDynamics(notes, nanAudio, duet_preset, store, CQTConfig())
    vNan = np.full((CQTConfig().nBins, 120), np.nan, dtype=np.float64)
    updNanV, _ = estimateTimbreDynamics(notes, vlnMf, duet_preset, store, CQTConfig(), vObsPrecomputed=vNan)
    assert updNanV[0].dynamic != "ff", f"NaN CQT falsely classified note as 'ff': {updNanV[0].dynamic!r}"
    updZero, _ = estimateTimbreDynamics(notes, np.zeros_like(vlnMf), duet_preset, store, CQTConfig())
    assert updZero[0].dynamic != "ff", f"Silent audio falsely classified note as 'ff': {updZero[0].dynamic!r}"

    # Verify ppp & fff notes execute cleanly through solveDynamicsAndMixer without KeyError/crash
    extremeGraph = CandidateNoteGraph(
        presetName=duet_preset.name,
        durationSec=2.0,
        tempoBpm=120.0,
        notes=[
            NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=0.05, offsetSec=1.95, velocity=24, dynamic="ppp"),
            NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0.05, offsetSec=1.95, velocity=124, dynamic="fff"),
        ],
    )
    gExt, solExt = solveDynamicsAndMixer(
        extremeGraph, 0.25 * vlnMf + 2.0 * vcMf, duet_preset, store, CQTConfig(), SynthesisConfig()
    )
    assert all(math.isfinite(v) and v > 0.0 for v in solExt.instrumentGains.values()), (
        f"Non-finite or non-positive gains on ppp/fff graph: {solExt.instrumentGains}"
    )
    assert len(gExt.notes) == 2, f"Expected 2 notes in output graph, got {len(gExt.notes)}"
