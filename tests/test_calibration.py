from __future__ import annotations

from pathlib import Path

import numpy as np

from engine.calibration.DeTailStore import DeTailStore, assignDuplicateTailVoices
from engine.Config import CQTConfig
from engine.Schema import InstrumentationPreset, NoteEvent


def test_real_musescore4_batched_calibration_templates(
    calibrated_duet_store: tuple[DeTailStore, Path],
    duet_preset: InstrumentationPreset,
) -> None:
    store, dbPath = calibrated_duet_store
    assert dbPath.exists()
    assert store.listInstruments(duet_preset.name) == ["cello", "violin"]

    wSus, keys, records, wTail = store.loadBasisMatrix(duet_preset.name)
    assert wSus.shape[0] == CQTConfig().nBins  # full 88-key A0..C8 (264 bins)
    assert wSus.shape == wTail.shape
    assert len(keys) == len(records) == wSus.shape[1]

    recMap = {(r.instrumentId, r.midiPitch): r for r in records}
    colMap = {k: idx for idx, k in enumerate(keys)}

    # Check shared mid-register overlap pitch (C4 = MIDI 60) rendered distinctly by MS4
    vlnC4 = recMap[("violin", 60)]
    vcC4 = recMap[("cello", 60)]
    assert vlnC4.sustainRms > 1e-4
    assert vcC4.sustainRms > 1e-4
    assert vlnC4.tailDecaySec > 0.0
    assert vcC4.tailDecaySec > 0.0
    assert len(vlnC4.harmonicRatios) == 10
    assert max(vlnC4.harmonicRatios) == 1.0

    # Spectral templates must be normalized and non-zero
    vlnVec = wSus[:, colMap[("violin", 60)]]
    vcVec = wSus[:, colMap[("cello", 60)]]
    assert abs(float(np.linalg.norm(vlnVec)) - 1.0) < 1e-3
    assert abs(float(np.linalg.norm(vcVec)) - 1.0) < 1e-3

    # High Violin note (E5 = 76) must have significantly higher centroid than low Cello note (C3 = 48)
    vlnE5 = recMap[("violin", 76)]
    vcC3 = recMap[("cello", 48)]
    assert vlnE5.spectralCentroidHz > vcC3.spectralCentroidHz * 1.5


def test_duplicate_tail_voice_assignment(
    calibrated_duet_store: tuple[DeTailStore, Path],
    duet_preset: InstrumentationPreset,
) -> None:
    store, _ = calibrated_duet_store
    # 1. Equal-duration simultaneous double-stop notes stay together as a Voice 1 chord
    chordNotes = [
        NoteEvent(instrumentId="violin", midiPitch=64, onsetSec=0.0, offsetSec=1.0, velocity=80, confidence=0.9),
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.0, offsetSec=1.0, velocity=80, confidence=0.9),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=1.0, offsetSec=2.0, velocity=80, confidence=0.9),
    ]
    assignedChord = assignDuplicateTailVoices(chordNotes, store=store, presetName=duet_preset.name)
    byPitchChord = {n.midiPitch: n.voice for n in assignedChord}
    assert byPitchChord[72] == 1
    assert byPitchChord[64] == 1  # Equal-duration double-stop preserved as chord in Voice 1
    assert byPitchChord[74] == 1

    # 2. True contrapuntal inner/bass voice entering mid-sustain of a held upper note goes to Voice 2
    contraNotes = [
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=0.0, offsetSec=2.0, velocity=85, confidence=0.9),
        NoteEvent(instrumentId="violin", midiPitch=64, onsetSec=0.5, offsetSec=1.0, velocity=80, confidence=0.9),
        NoteEvent(instrumentId="violin", midiPitch=67, onsetSec=1.0, offsetSec=1.5, velocity=80, confidence=0.9),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=2.0, offsetSec=3.0, velocity=85, confidence=0.9),
    ]
    assignedContra = assignDuplicateTailVoices(contraNotes, store=store, presetName=duet_preset.name)
    byPitchContra = {n.midiPitch: n.voice for n in assignedContra}
    assert byPitchContra[76] == 1  # Held upper melody -> Voice 1
    assert byPitchContra[64] == 2  # Independent moving inner voice -> Voice 2
    assert byPitchContra[67] == 2  # Independent moving inner voice -> Voice 2
    assert byPitchContra[74] == 1  # Next non-overlapping note returns to Voice 1


def test_slice_residual_persistence(tmp_path: Path) -> None:
    store = DeTailStore(tmp_path / "res.sqlite")
    store.saveResidualBar("run_001", 1, 0.0, 2.0, 0.123, 0.877)
    store.saveResidualBar("run_001", 2, 2.0, 4.0, 0.456, 0.544)
    # Upsert update must succeed cleanly
    store.saveResidualBar("run_001", 2, 2.0, 4.0, 0.111, 0.889)
