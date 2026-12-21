from __future__ import annotations

from pathlib import Path

import mido
import numpy as np

from engine.Config import CQTConfig, NMFConfig
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent
from engine.spectral.CQTNMF import (
    computePhaseInvariantCqt,
    decodeActivationsToNotes,
    runSupervisedNmf,
)
from engine.spectral.MIDISeed import fuseSeedMidi, loadSeedMidi
from tests.conftest import SR, synthesizeHarmonicTone


def test_cqt_phase_invariance() -> None:
    cqtCfg = CQTConfig()
    # Identical harmonic amplitudes, completely randomized harmonic phase offsets
    sigA = synthesizeHarmonicTone(
        60, durationSec=2.0, sr=SR, phases=(0.0, 0.0, 0.0, 0.0, 0.0)
    )
    sigB = synthesizeHarmonicTone(
        60, durationSec=2.0, sr=SR, phases=(1.73, -2.41, 0.91, 2.88, -1.12)
    )
    Va = computePhaseInvariantCqt(sigA, cqtCfg)
    Vb = computePhaseInvariantCqt(sigB, cqtCfg)

    # Compare steady-state interior frames away from boundary transients
    midA = np.mean(Va[:, 20:-20], axis=1)
    midB = np.mean(Vb[:, 20:-20], axis=1)
    cosSim = float(np.dot(midA, midB) / (np.linalg.norm(midA) * np.linalg.norm(midB) + 1e-12))
    assert cosSim > 0.995


def test_supervised_nmf_recovers_locked_basis_notes() -> None:
    cqtCfg = CQTConfig()
    # Build synthetic known templates for C3 (48), G4 (67), E5 (76)
    tC3 = synthesizeHarmonicTone(48, durationSec=1.5, sr=SR, harmonics=(1.0, 0.6, 0.35, 0.2))
    tG4 = synthesizeHarmonicTone(67, durationSec=1.5, sr=SR, harmonics=(1.0, 0.5, 0.25, 0.1))
    tE5 = synthesizeHarmonicTone(76, durationSec=1.5, sr=SR, harmonics=(1.0, 0.4, 0.20, 0.1))

    def _templateVec(sig: np.ndarray) -> np.ndarray:
        V = computePhaseInvariantCqt(sig, cqtCfg)
        vec = np.mean(V[:, 15:-15], axis=1)
        return vec / (np.linalg.norm(vec) + 1e-12)

    keys = [("cello", 48), ("violin", 67), ("violin", 76)]
    wFixed = np.column_stack([_templateVec(tC3), _templateVec(tG4), _templateVec(tE5)])

    # Mixture: [0..1.5s] Cello C3 + Violin G4 simultaneously; [1.5..3.0s] Violin E5 solo
    part1 = tC3 + tG4
    part2 = tE5
    mix = np.concatenate([part1, part2])
    vMix = computePhaseInvariantCqt(mix, cqtCfg)

    nmfCfg = NMFConfig(nIter=80, sparsityL1=0.04, noiseBasisCols=1, activationRelThreshold=0.15)
    H, relErr = runSupervisedNmf(vMix, wFixed, nmfCfg=nmfCfg)
    assert relErr < 0.25

    notes = decodeActivationsToNotes(H, keys, cqtCfg, nmfCfg, durationSec=3.0)
    recoveredSet = {(n.instrumentId, n.midiPitch) for n in notes}
    assert ("cello", 48) in recoveredSet
    assert ("violin", 67) in recoveredSet
    assert ("violin", 76) in recoveredSet

    # Verify temporal placement
    e5Notes = [n for n in notes if n.midiPitch == 76]
    assert e5Notes and e5Notes[0].onsetSec >= 1.30


def test_seed_midi_load_and_fusion(tmp_path: Path, duet_preset: InstrumentationPreset) -> None:
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    # Program 40 (0-based) -> GM 41 = Violin
    track.append(mido.Message("program_change", program=40, channel=0, time=0))
    track.append(mido.Message("note_on", note=72, velocity=90, channel=0, time=0))
    track.append(mido.Message("note_off", note=72, velocity=0, channel=0, time=480))
    # Program 42 (0-based) -> GM 43 = Cello
    track.append(mido.Message("program_change", program=42, channel=1, time=0))
    track.append(mido.Message("note_on", note=48, velocity=85, channel=1, time=0))
    track.append(mido.Message("note_off", note=48, velocity=0, channel=1, time=960))

    midiPath = tmp_path / "seed.mid"
    mid.save(str(midiPath))

    seedNotes = loadSeedMidi(midiPath, duet_preset)
    assert len(seedNotes) == 2
    assert seedNotes[0].instrumentId == "violin" and seedNotes[0].midiPitch == 72
    assert seedNotes[1].instrumentId == "cello" and seedNotes[1].midiPitch == 48

    # Base graph has only the Violin note (slightly lower confidence); Cello is missing
    baseGraph = CandidateNoteGraph(
        presetName=duet_preset.name,
        durationSec=2.0,
        tempoBpm=120.0,
        notes=[
            NoteEvent(
                instrumentId="violin",
                midiPitch=72,
                onsetSec=0.02,
                offsetSec=0.52,
                velocity=80,
                confidence=0.65,
                source="nmf",
            )
        ],
        notesPerInstrument={"violin": 1, "cello": 0},
    )
    fused = fuseSeedMidi(baseGraph, seedNotes)
    assert len(fused.notes) == 2
    vln = [n for n in fused.notes if n.instrumentId == "violin"][0]
    vc = [n for n in fused.notes if n.instrumentId == "cello"][0]
    assert vln.source == "fused" and vln.confidence > 0.80
    assert vc.source == "midi_seed" and vc.midiPitch == 48


def test_rf3_06_midi_seed_piano_lh_routing_and_advisory_red_note_fusion() -> None:
    """[RF3-06] solo_piano GM=1 routes bass C2->piano_lh & treble C5->piano_rh; fuseSeedMidi never crashes on advisory red notes."""
    from engine.Config import loadPreset
    from engine.spectral.MIDISeed import _mapProgramToInstrument

    piano = loadPreset("solo_piano")
    assert _mapProgramToInstrument(1, 36, piano) == "piano_lh"
    assert _mapProgramToInstrument(1, 72, piano) == "piano_rh"

    advisory = NoteEvent(
        instrumentId="piano_rh", midiPitch=72, onsetSec=0.5, offsetSec=1.0,
        velocity=75, confidence=0.60, source="advisory_red_imputation",
        isAdvisoryRedNote=True, advisoryReason="test", advisoryConfidence=0.60,
    )
    baseGraph = CandidateNoteGraph(
        presetName="solo_piano", durationSec=2.0, tempoBpm=120.0,
        notes=[advisory], notesPerInstrument={"piano_rh": 1, "piano_lh": 0},
    )
    seedMatch = NoteEvent(
        instrumentId="piano_rh", midiPitch=72, onsetSec=0.51, offsetSec=1.0,
        velocity=80, confidence=0.75, source="midi_seed",
    )
    fused = fuseSeedMidi(baseGraph, [seedMatch])
    assert len(fused.notes) >= 1
    for n in fused.notes:
        NoteEvent.model_validate(n.model_dump())
