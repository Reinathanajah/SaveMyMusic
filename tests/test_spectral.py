from __future__ import annotations

from pathlib import Path

import mido
import numpy as np

from engine.Config import CQTConfig, NMFConfig
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent
from engine.spectral.CQTNMF import (
    computePhaseInvariantCqt,
    decodeActivationsToNotes,
    estimateAudioTuningBins,
    runSupervisedNmf,
)
from engine.spectral.MIDISeed import fuseSeedMidi, loadSeedMidi
from tests._audio_helpers import SR, synthesizeHarmonicTone


def _templateVec(sig: np.ndarray, cqtCfg: CQTConfig) -> np.ndarray:
    V = computePhaseInvariantCqt(sig, cqtCfg)
    margin = min(15, max(1, V.shape[1] // 6))
    vec = np.mean(V[:, margin:-margin], axis=1)
    return vec / (np.linalg.norm(vec) + 1e-12)


def test_cqt_phase_invariance() -> None:
    cqtCfg = CQTConfig()
    # Identical harmonic amplitudes, completely randomized harmonic phase offsets
    sigA = synthesizeHarmonicTone(
        60, durationSec=2.0, sr=SR, phases=(0.0, 0.0, 0.0, 0.0, 0.0)
    )
    sigB = synthesizeHarmonicTone(
        60, durationSec=2.0, sr=SR, phases=(1.73, -2.41, 0.91, 2.88, -1.12)
    )
    # Match RMS energy (Parseval): peak normalization shifts gain via phase-dependent crest factor
    rmsA = float(np.sqrt(np.mean(sigA.astype(np.float64) ** 2)))
    rmsB = float(np.sqrt(np.mean(sigB.astype(np.float64) ** 2)))
    sigB = (sigB * (rmsA / (rmsB + 1e-12))).astype(np.float32)

    Va = computePhaseInvariantCqt(sigA, cqtCfg)
    Vb = computePhaseInvariantCqt(sigB, cqtCfg)

    # Compare steady-state interior frames away from boundary transients
    VaMid = Va[:, 20:-20]
    VbMid = Vb[:, 20:-20]
    midA = np.mean(VaMid, axis=1)
    midB = np.mean(VbMid, axis=1)
    cosSim = float(np.dot(midA, midB) / (np.linalg.norm(midA) * np.linalg.norm(midB) + 1e-12))
    assert cosSim > 0.995, f"Mean CQT cosine similarity too low: {cosSim:.5f}"

    # Per-frame relative L2 error verifies BOTH magnitude scale AND frame-to-frame stability
    relL2 = float(np.linalg.norm(VaMid - VbMid) / (np.linalg.norm(VaMid) + 1e-12))
    assert relL2 < 0.05, f"Per-frame phase invariance violated: relL2={relL2:.5f} >= 0.05"


def test_supervised_nmf_recovers_locked_basis_notes() -> None:
    cqtCfg = CQTConfig()
    # Build synthetic known templates for C3 (48), G4 (67), E5 (76)
    tC3 = synthesizeHarmonicTone(48, durationSec=1.5, sr=SR, harmonics=(1.0, 0.6, 0.35, 0.2))
    tG4 = synthesizeHarmonicTone(67, durationSec=1.5, sr=SR, harmonics=(1.0, 0.5, 0.25, 0.1))
    tE5 = synthesizeHarmonicTone(76, durationSec=1.5, sr=SR, harmonics=(1.0, 0.4, 0.20, 0.1))

    keys = [("cello", 48), ("violin", 67), ("violin", 76)]
    wFixed = np.column_stack([_templateVec(tC3, cqtCfg), _templateVec(tG4, cqtCfg), _templateVec(tE5, cqtCfg)])

    # Mixture: [0..1.5s] Cello C3 + Violin G4 simultaneously; [1.5..3.0s] Violin E5 solo
    part1 = tC3 + tG4
    assert float(np.max(np.abs(part1))) <= 1.0, f"Test mixture clipped: peak={float(np.max(np.abs(part1))):.3f}"
    mix = np.concatenate([part1, tE5])
    vMix = computePhaseInvariantCqt(mix, cqtCfg)

    nmfCfg = NMFConfig(nIter=80, sparsityL1=0.04, noiseBasisCols=1, activationRelThreshold=0.15)
    H, relErr = runSupervisedNmf(vMix, wFixed, nmfCfg=nmfCfg)
    assert relErr < 0.25, f"Supervised NMF relErr too high: {relErr:.4f}"

    notes = decodeActivationsToNotes(H, keys, cqtCfg, nmfCfg, durationSec=3.0)
    assert len(notes) == 3, f"Expected exactly 3 recovered notes (0 ghosts/fragments), got {len(notes)}: {notes}"
    byKey = {(n.instrumentId, n.midiPitch): n for n in notes}
    assert set(byKey.keys()) == set(keys), f"Recovered note keys mismatch: {set(byKey.keys())}"

    # Verify onset & offset temporal bounds (+/- 0.15 s) for ALL 3 notes
    c3 = byKey[("cello", 48)]
    g4 = byKey[("violin", 67)]
    e5 = byKey[("violin", 76)]
    assert c3.onsetSec <= 0.15 and abs(c3.offsetSec - 1.5) <= 0.15, f"C3 timing drift: {c3}"
    assert g4.onsetSec <= 0.15 and abs(g4.offsetSec - 1.5) <= 0.15, f"G4 timing drift: {g4}"
    assert abs(e5.onsetSec - 1.5) <= 0.15 and abs(e5.offsetSec - 3.0) <= 0.15, f"E5 timing drift: {e5}"


def test_seed_midi_load_and_fusion(tmp_path: Path, duet_preset: InstrumentationPreset) -> None:
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    # Program 40 (0-based) -> GM 41 = Violin at [0.0..0.5 s]
    track.append(mido.Message("program_change", program=40, channel=0, time=0))
    track.append(mido.Message("note_on", note=72, velocity=90, channel=0, time=0))
    track.append(mido.Message("note_off", note=72, velocity=0, channel=0, time=480))
    # Program 42 (0-based) -> GM 43 = Cello at [0.5..1.5 s] (cumulative delta-time!)
    track.append(mido.Message("program_change", program=42, channel=1, time=0))
    track.append(mido.Message("note_on", note=48, velocity=85, channel=1, time=0))
    track.append(mido.Message("note_off", note=48, velocity=0, channel=1, time=960))
    # Drum channel 9 MUST be ignored on melodic duet_preset
    track.append(mido.Message("note_on", note=36, velocity=100, channel=9, time=0))
    track.append(mido.Message("note_off", note=36, velocity=0, channel=9, time=240))

    midiPath = tmp_path / "seed.mid"
    mid.save(str(midiPath))

    seedNotes = loadSeedMidi(midiPath, duet_preset)
    assert len(seedNotes) == 2, f"Expected 2 melodic seed notes (drum ch 9 skipped), got {seedNotes}"
    assert (seedNotes[0].instrumentId, seedNotes[0].midiPitch) == ("violin", 72), f"Unexpected seed[0]: {seedNotes[0]}"
    assert (seedNotes[1].instrumentId, seedNotes[1].midiPitch) == ("cello", 48), f"Unexpected seed[1]: {seedNotes[1]}"
    assert abs(seedNotes[0].onsetSec - 0.0) < 1e-4, f"Violin seed onset: {seedNotes[0]}"
    assert abs(seedNotes[0].offsetSec - 0.5) < 1e-4, f"Violin seed offset: {seedNotes[0]}"
    assert abs(seedNotes[1].onsetSec - 0.5) < 1e-4, f"Cello seed onset: {seedNotes[1]}"
    assert abs(seedNotes[1].offsetSec - 1.5) < 1e-4, f"Cello seed offset: {seedNotes[1]}"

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
    baseSnapshot = baseGraph.model_dump()
    fused = fuseSeedMidi(baseGraph, seedNotes)
    assert baseGraph.model_dump() == baseSnapshot, "fuseSeedMidi mutated baseGraph in-place!"
    assert len(fused.notes) == 2, f"Expected 2 fused notes, got {fused.notes}"
    assert fused.notesPerInstrument == {"violin": 1, "cello": 1}, f"Unexpected counts: {fused.notesPerInstrument}"
    vln = [n for n in fused.notes if n.instrumentId == "violin"][0]
    vc = [n for n in fused.notes if n.instrumentId == "cello"][0]
    assert vln.source == "fused", f"Expected fused violin, got {vln}"
    assert vln.confidence > 0.80, f"Expected boosted violin confidence, got {vln}"
    assert (vc.source, vc.midiPitch, vc.velocity) == ("midi_seed", 48, 85), f"Unexpected seeded cello: {vc}"
    assert abs(vc.onsetSec - 0.5) < 1e-4, f"Unexpected cello onset: {vc}"
    assert abs(vc.offsetSec - 1.5) < 1e-4, f"Unexpected cello offset: {vc}"

    # Empty seed & empty baseGraph edge cases + simultaneous duet MIDI
    fusedNoSeed = fuseSeedMidi(baseGraph, [])
    assert len(fusedNoSeed.notes) == 1
    assert fusedNoSeed.notesPerInstrument == {"violin": 1, "cello": 0}
    emptyBase = CandidateNoteGraph(
        presetName=duet_preset.name, durationSec=2.0, tempoBpm=120.0, notes=[], notesPerInstrument={"violin": 0, "cello": 0}
    )
    fusedEmptyBase = fuseSeedMidi(emptyBase, seedNotes)
    assert len(fusedEmptyBase.notes) == 2
    assert fusedEmptyBase.notesPerInstrument == {"violin": 1, "cello": 1}

    simMid = mido.MidiFile(ticks_per_beat=480)
    simTrack = mido.MidiTrack()
    simMid.tracks.append(simTrack)
    simTrack.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    simTrack.append(mido.Message("program_change", program=40, channel=0, time=0))
    simTrack.append(mido.Message("program_change", program=42, channel=1, time=0))
    simTrack.append(mido.Message("note_on", note=72, velocity=90, channel=0, time=0))
    simTrack.append(mido.Message("note_on", note=48, velocity=85, channel=1, time=0))
    simTrack.append(mido.Message("note_off", note=72, velocity=0, channel=0, time=480))
    simTrack.append(mido.Message("note_off", note=48, velocity=0, channel=1, time=0))
    simPath = tmp_path / "duet_sim.mid"
    simMid.save(str(simPath))
    simNotes = loadSeedMidi(simPath, duet_preset)
    assert len(simNotes) == 2, f"Expected 2 simultaneous duet notes, got {simNotes}"
    for n in simNotes:
        assert abs(n.onsetSec - 0.0) < 1e-4, f"Simultaneous duet onset mismatch: {n}"
        assert abs(n.offsetSec - 0.5) < 1e-4, f"Simultaneous duet offset mismatch: {n}"


def test_tuning_estimator_and_polyphonic_nmf_edges() -> None:
    """Verify estimateAudioTuningBins (+30c/-45c) and octave/unison preservation in supervised NMF."""
    cqtCfg = CQTConfig()
    binsPerSemi = float(cqtCfg.binsPerOctave) / 12.0

    # 1) Tuning estimator on +30c and -45c detuned harmonic tones
    sigPlus30 = synthesizeHarmonicTone(69.30, durationSec=2.0, sr=SR, amplitude=0.3)
    sigMinus45 = synthesizeHarmonicTone(68.55, durationSec=2.0, sr=SR, amplitude=0.3)
    estPos = estimateAudioTuningBins(sigPlus30, cqtCfg)
    estNeg = estimateAudioTuningBins(sigMinus45, cqtCfg)
    assert abs(estPos - (0.30 * binsPerSemi)) <= 0.25, f"+30c tuning estimate off: {estPos:.3f} bins"
    assert abs(estNeg - (-0.45 * binsPerSemi)) <= 0.25, f"-45c tuning estimate off: {estNeg:.3f} bins"

    # 2) Octave chord (C4=60 + C5=72) MUST preserve BOTH pitches without double-peeling wipeout
    tC4 = synthesizeHarmonicTone(60, durationSec=1.5, sr=SR, amplitude=0.25, harmonics=(1.0, 0.5, 0.3, 0.15))
    tC5 = synthesizeHarmonicTone(72, durationSec=1.5, sr=SR, amplitude=0.25, harmonics=(1.0, 0.4, 0.2, 0.10))
    octKeys = [("violin", 60), ("violin", 72)]
    wOct = np.column_stack([_templateVec(tC4, cqtCfg), _templateVec(tC5, cqtCfg)])
    nmfCfg = NMFConfig(nIter=80, sparsityL1=0.02, noiseBasisCols=0, activationRelThreshold=0.12)
    hOct, _ = runSupervisedNmf(computePhaseInvariantCqt(tC4 + tC5, cqtCfg), wOct, nmfCfg=nmfCfg)
    octNotes = decodeActivationsToNotes(hOct, octKeys, cqtCfg, nmfCfg, durationSec=1.5)
    assert {(n.instrumentId, n.midiPitch) for n in octNotes} == set(octKeys), f"Octave note dropped: {octNotes}"

    # 3) Unison (violin + cello both on C4=60 with distinct timbres) MUST preserve BOTH instruments
    tVln = synthesizeHarmonicTone(60, durationSec=1.5, sr=SR, amplitude=0.25, harmonics=(0.6, 1.0, 0.85, 0.65, 0.45))
    tVc = synthesizeHarmonicTone(60, durationSec=1.5, sr=SR, amplitude=0.25, harmonics=(1.0, 0.15, 0.05))
    uniKeys = [("violin", 60), ("cello", 60)]
    wUni = np.column_stack([_templateVec(tVln, cqtCfg), _templateVec(tVc, cqtCfg)])
    hUni, _ = runSupervisedNmf(computePhaseInvariantCqt(tVln + tVc, cqtCfg), wUni, nmfCfg=nmfCfg)
    uniNotes = decodeActivationsToNotes(hUni, uniKeys, cqtCfg, nmfCfg, durationSec=1.5)
    assert {(n.instrumentId, n.midiPitch) for n in uniNotes} == set(uniKeys), f"Unison instrument dropped: {uniNotes}"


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
