from __future__ import annotations

from pathlib import Path

import numpy as np

from engine.calibration.DeTailStore import DeTailStore
from engine.Config import CQTConfig, SynthesisConfig
from engine.Schema import CandidateNoteGraph, DeTailRecord, InstrumentationPreset, NoteEvent
from engine.spectral.CQTNMF import computePhaseInvariantCqt
from engine.synthesis.DynamicMixerSolver import (
    estimateTimbreDynamics,
    solveDynamicsAndMixer,
)
from tests.conftest import SR, synthesizeHarmonicTone


def _buildSyntheticStore(tmpPath: Path, preset: InstrumentationPreset) -> tuple[DeTailStore, np.ndarray, np.ndarray]:
    """Create a deterministic calibrated store with matched Violin A4 (69) and Cello C3 (48) mf templates."""
    cqtCfg = CQTConfig()
    vlnMf = synthesizeHarmonicTone(
        69, durationSec=2.0, sr=SR, amplitude=0.20, harmonics=(1.0, 0.50, 0.25, 0.12, 0.06)
    )
    vcMf = synthesizeHarmonicTone(
        48, durationSec=2.0, sr=SR, amplitude=0.20, harmonics=(1.0, 0.50, 0.25, 0.12, 0.06)
    )

    store = DeTailStore(tmpPath / "synth_cal.sqlite")
    import librosa

    fmin = float(librosa.midi_to_hz(cqtCfg.fminMidi))
    freqs = librosa.cqt_frequencies(cqtCfg.nBins, fmin=fmin, bins_per_octave=cqtCfg.binsPerOctave)

    items = []
    for instId, midiP, sig in [("violin", 69, vlnMf), ("cello", 48, vcMf)]:
        V = computePhaseInvariantCqt(sig, cqtCfg)
        vec = np.mean(V[:, 15:-15], axis=1)
        norm = float(np.linalg.norm(vec))
        unit = (vec / norm).astype(np.float32)
        centroid = float(np.dot(freqs, vec) / (float(np.sum(vec)) + 1e-12))
        rms = float(np.sqrt(np.mean(sig.astype(np.float64) ** 2)))
        rec = DeTailRecord(
            instrumentId=instId,
            midiPitch=midiP,
            dynamic="mf",
            sampleRate=SR,
            nCqtBins=cqtCfg.nBins,
            spectralCentroidHz=round(centroid, 2),
            attackRms=round(rms, 6),
            sustainRms=round(rms, 6),
            sustainCqtNorm=round(norm, 6),
            tailDecaySec=0.2,
            harmonicRatios=[1.0, 0.5, 0.25, 0.12, 0.06],
        )
        items.append((rec, unit, unit))

    store.upsertMany(preset.name, items)
    return store, vlnMf, vcMf


def test_timbre_dynamics_centroid_classification(
    tmp_path: Path, duet_preset: InstrumentationPreset
) -> None:
    store, _, _ = _buildSyntheticStore(tmp_path, duet_preset)

    # First 2s: dark/soft Violin (only fundamental + tiny H2, low velocity) -> p / pp
    softVln = synthesizeHarmonicTone(
        69, durationSec=2.0, sr=SR, amplitude=0.10, harmonics=(1.0, 0.05, 0.01)
    )
    # Next 2s: bright/loud Violin (strong upper harmonics H2..H5, high velocity) -> f / ff
    brightVln = synthesizeHarmonicTone(
        69, durationSec=2.0, sr=SR, amplitude=0.35, harmonics=(1.0, 0.95, 0.90, 0.85, 0.80)
    )
    audio = np.concatenate([softVln, brightVln])

    notes = [
        NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=0.0, offsetSec=1.9, velocity=48),
        NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=2.0, offsetSec=3.9, velocity=115),
    ]
    updated, _ = estimateTimbreDynamics(notes, audio, duet_preset, store, CQTConfig())
    assert updated[0].dynamic in {"pp", "p", "mp"}
    assert updated[1].dynamic in {"f", "ff"}


def test_mixer_solver_bypasses_balanced_and_recovers_gain_imbalance(
    tmp_path: Path, duet_preset: InstrumentationPreset
) -> None:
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

    # Case 1: Balanced mixture (unity 1.0x Violin + 1.0x Cello, with overall master scaling 0.7x)
    # Dynamics alone already explain balance -> mixer MUST bypass overrides!
    balancedAudio = 0.7 * (vlnMf + vcMf)
    gBal, solBal = solveDynamicsAndMixer(
        baseGraph, balancedAudio, duet_preset, store, CQTConfig(), SynthesisConfig()
    )
    assert solBal.mixerBypassed is True
    assert gBal.mixerBypassed is True
    assert solBal.instrumentGains["violin"] == 1.0
    assert solBal.instrumentGains["cello"] == 1.0

    # Case 2: Strong planted mixer imbalance (Violin 2.0x loud, Cello 0.45x quiet, SAME mf timbre!)
    # Mixer MUST engage regularized LSQ and recover Violin >> Cello with lower error!
    imbalancedAudio = 2.0 * vlnMf + 0.45 * vcMf
    gImb, solImb = solveDynamicsAndMixer(
        baseGraph, imbalancedAudio, duet_preset, store, CQTConfig(), SynthesisConfig()
    )
    assert solImb.mixerBypassed is False
    assert gImb.mixerBypassed is False
    assert solImb.predictedErrorAfter < solImb.predictedErrorBefore
    ratio = solImb.instrumentGains["violin"] / max(1e-6, solImb.instrumentGains["cello"])
    assert ratio > 2.0, f"Expected Violin/Cello gain ratio > 2.0, got {ratio:.3f} ({solImb.instrumentGains})"
