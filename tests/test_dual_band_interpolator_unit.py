from __future__ import annotations

import math
import subprocess
import sys

import librosa
import numpy as np
import pytest

from engine.Config import CQTConfig
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent
from engine.spectral.DualBandInterpolator import (
    _emitClusterNotes,
    _gapBridgeRatio,
    _refineStaccato,
    applyDualBandPerNoteInterpolation,
)
from engine.spectral.HotSpectralDB import HotSpectralDB


def _makeStubHotDb(
    vCqt: np.ndarray,
    flux: np.ndarray,
    fsec: float = 512.0 / 44100.0,
    binsPerOctave: int = 36,
    fminMidi: int = 21,
) -> HotSpectralDB:
    nFrames = vCqt.shape[1] if vCqt.ndim == 2 else 0
    z88 = np.zeros((88, max(1, nFrames)), dtype=np.float32)
    return HotSpectralDB(
        sampleRate=44100,
        hopLength=512,
        frameDurationSec=fsec,
        microHopLength=256,
        microFrameDurationSec=256.0 / 44100.0,
        tuningBins=0.0,
        vCqt=vCqt.astype(np.float32),
        cqtFreqsHz=np.zeros(vCqt.shape[0] if vCqt.ndim == 2 else 0, dtype=np.float64),
        pitchMagH1=z88,
        pitchMagH2=z88,
        pitchSnrDb=z88,
        pitchD2PhiS4=z88,
        pitchAttackFlux=z88,
        transientFlux=flux.astype(np.float32),
        binsPerOctave=binsPerOctave,
        fminMidi=fminMidi,
    )


def test_fx72_direct_hot_spectral_db_import_and_no_dead_debounce() -> None:
    """[FX72.3 / F-06, L-01] DualBandInterpolator imports HotSpectralDB directly (no EigenNewton) & drops _debounceUnaCorda."""
    code = (
        "import sys; "
        "import engine.spectral.DualBandInterpolator as dbi; "
        "assert 'engine.spectral.EigenNewton' not in sys.modules, 'EigenNewton was transitively imported'; "
        "assert not hasattr(dbi, '_debounceUnaCorda'), 'dead _debounceUnaCorda still imported'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Import hygiene failed: {proc.stderr or proc.stdout}"


def test_fx72_monotonic_soft_stem_velocity_no_inversion() -> None:
    """[FX72.1 / F-01] Soft-stem velocity lift MUST be monotonically non-decreasing (no 10-unit inversion at 43 vs 44)."""
    outVels: list[int] = []
    for v in range(1, 65):
        n = NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=0.5, offsetSec=0.9, velocity=v)
        emitted, _ = _emitClusterNotes([n], onsetShift=0.0, newArt="none", attackSharpness=1.2)
        outVels.append(emitted[0].velocity)
    for idx in range(len(outVels) - 1):
        assert outVels[idx] <= outVels[idx + 1], (
            f"Velocity inversion between input {idx + 1}->{outVels[idx]} and {idx + 2}->{outVels[idx + 1]}"
        )


def test_fx72_dry_staccato_cqt_smearing_hall_decay_rolled_chord_and_fast_ioi() -> None:
    """[FX72.1 / F-02, F-03, F-05, H-01, H-02, H-03] Preserve dry bass staccato, concert staccato, rolled chords & fast ioi."""
    cqtCfg = CQTConfig()
    sr = cqtCfg.sampleRate
    fsec = cqtCfg.hopLength / sr

    # 1) Rolled chord 25ms (G4@1.000, E4@1.025) + fast staccato ioi=0.225s on zero CQT MUST stay staccato
    nFrames = int(round(3.0 / fsec))
    zeroCqt = np.zeros((cqtCfg.nBins, nFrames), dtype=np.float32)
    flatFlux = np.full(nFrames, 1.0, dtype=np.float32)
    hotDbZero = _makeStubHotDb(zeroCqt, flatFlux, fsec=fsec)
    notesRolled = [
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=1.000, offsetSec=1.080, velocity=80, articulation="staccato"),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=1.025, offsetSec=1.105, velocity=78, articulation="accent"),
        NoteEvent(instrumentId="piano_rh", midiPitch=69, onsetSec=1.500, offsetSec=1.570, velocity=80, articulation="staccato"),
        NoteEvent(instrumentId="piano_rh", midiPitch=71, onsetSec=1.725, offsetSec=1.795, velocity=80, articulation="staccato"),
    ]
    gRolled = CandidateNoteGraph(presetName="solo_piano", durationSec=3.0, tempoBpm=120.0, notes=notesRolled)
    outRolled, _ = applyDualBandPerNoteInterpolation(
        gRolled, hotDbZero, np.zeros(sr * 3, dtype=np.float32), sr, cqtCfg, enablePedalDemudder=False, skipOnsetShift=True
    )
    byPitch = {n.midiPitch: n for n in outRolled.notes}
    assert byPitch[67].articulation == "staccato"  # rolled 25ms chord NOT shattered into ioi=25ms -> none
    assert byPitch[64].articulation == "accent"  # non-lead chord note keeps accent (H-02)
    assert byPitch[69].articulation == "staccato"  # fast ioi=0.225s NOT blindly stripped by ioi<0.24

    # 2) Concert hall exponential decay (RT60=2.5s, ioi=0.25s, pure reverb tail=0.553) MUST NOT flip staccato->legato
    nConcert = NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.50, offsetSec=0.55, velocity=80, articulation="staccato")
    nConcertNext = NoteEvent(instrumentId="piano_rh", midiPitch=66, onsetSec=0.75, offsetSec=0.80, velocity=80, articulation="staccato")
    # Build CQT whose H1/H2 bin decays purely as 10^(-3*t/2.5)
    cqtHall = np.zeros((cqtCfg.nBins, nFrames), dtype=np.float32)
    fmin = float(librosa.midi_to_hz(cqtCfg.fminMidi))
    b1 = int(round(cqtCfg.binsPerOctave * math.log2(float(librosa.midi_to_hz(64)) / fmin)))
    fStart = int(round(0.50 / fsec))
    fEnd = int(round(0.75 / fsec))
    for k in range(fStart, fEnd + 1):
        dt = (k - fStart) * fsec
        cqtHall[b1, k] = float(10.0 ** (-3.0 * dt / 2.5))
    hotDbHall = _makeStubHotDb(cqtHall, flatFlux, fsec=fsec)
    gHall = CandidateNoteGraph(presetName="solo_piano", durationSec=3.0, tempoBpm=120.0, notes=[nConcert, nConcertNext])
    outHall, _ = applyDualBandPerNoteInterpolation(
        gHall, hotDbHall, np.zeros(sr * 3, dtype=np.float32), sr, cqtCfg, hallRt60Sec=2.5, enablePedalDemudder=False, skipOnsetShift=True
    )
    assert outHall.notes[0].articulation == "staccato"

    # 3) Dry bass staccato (E1=M28, 50ms) smeared by CQT Q=51.44 window MUST NOT flip to legato
    cqtSmear = np.zeros((cqtCfg.nBins, nFrames), dtype=np.float32)
    bE1 = int(round(cqtCfg.binsPerOctave * math.log2(float(librosa.midi_to_hz(28)) / fmin)))
    fS2 = int(round(0.50 / fsec))
    fE2 = int(round(1.00 / fsec))
    cqtSmear[bE1, fS2 : fE2 + 1] = 0.93  # simulated CQT time-smearing of dry 50ms E1
    hotDbSmear = _makeStubHotDb(cqtSmear, flatFlux, fsec=fsec)
    gBass = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=3.0,
        tempoBpm=120.0,
        notes=[
            NoteEvent(instrumentId="piano_lh", midiPitch=28, onsetSec=0.50, offsetSec=0.55, velocity=80, articulation="staccato"),
            NoteEvent(instrumentId="piano_lh", midiPitch=30, onsetSec=1.00, offsetSec=1.05, velocity=80, articulation="staccato"),
        ],
    )
    outBass, _ = applyDualBandPerNoteInterpolation(
        gBass, hotDbSmear, np.zeros(sr * 3, dtype=np.float32), sr, cqtCfg, hallRt60Sec=0.0, enablePedalDemudder=False, skipOnsetShift=True
    )
    assert outBass.notes[0].articulation == "staccato"

    # 4) Stale fOn after onsetShift (H-01): bass leap staccato shifted onto flux peak 2.0 stays staccato
    fluxShift = np.ones(nFrames, dtype=np.float32)
    fRaw = int(round(1.00 / fsec))
    fluxShift[fRaw] = 0.40
    fluxShift[fRaw + 1] = 2.00
    cqtHigh = np.full((cqtCfg.nBins, nFrames), 0.60, dtype=np.float32)
    hotDbShift = _makeStubHotDb(cqtHigh, fluxShift, fsec=fsec)
    gShift = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=3.0,
        tempoBpm=120.0,
        notes=[
            NoteEvent(instrumentId="piano_lh", midiPitch=40, onsetSec=fRaw * fsec, offsetSec=fRaw * fsec + 0.08, velocity=80, articulation="staccato"),
            NoteEvent(instrumentId="piano_lh", midiPitch=52, onsetSec=fRaw * fsec + 0.40, offsetSec=fRaw * fsec + 0.48, velocity=80, articulation="staccato"),
        ],
    )
    outShift, _ = applyDualBandPerNoteInterpolation(
        gShift, hotDbShift, np.zeros(sr * 3, dtype=np.float32), sr, cqtCfg, enablePedalDemudder=False, skipOnsetShift=False
    )
    assert outShift.notes[0].articulation == "staccato"


def test_fx72_grace_note_duration_clamp_hotdb_guards_cqt_metadata_and_piano_pedal_isolation() -> None:
    """[FX72.2 & FX72.3 / F-07, H-04, H-05, H-07, M-02] Grace note, durationSec clamp, empty hotDb, hotDb bpo, piano-only pedal."""
    cqtCfg = CQTConfig()
    sr = cqtCfg.sampleRate
    fsec = cqtCfg.hopLength / sr
    nFrames = int(round(3.0 / fsec))

    # 1) skipOnsetShift=True MUST NOT stretch 20ms grace note to 35ms, and offsetSec MUST NOT exceed durationSec
    fluxPeak = np.ones(nFrames, dtype=np.float32)
    hotDbOk = _makeStubHotDb(np.zeros((cqtCfg.nBins, nFrames), dtype=np.float32), fluxPeak, fsec=fsec)
    gGrace = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=2.0,
        tempoBpm=120.0,
        notes=[
            NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.500, offsetSec=0.520, velocity=80),
            NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=1.900, offsetSec=2.000, velocity=80),
        ],
    )
    outGrace, _ = applyDualBandPerNoteInterpolation(
        gGrace, hotDbOk, np.zeros(sr * 2, dtype=np.float32), sr, cqtCfg, enablePedalDemudder=False, skipOnsetShift=True
    )
    assert outGrace.notes[0].offsetSec == pytest.approx(0.520, abs=1e-4)
    assert all(n.offsetSec <= gGrace.durationSec for n in outGrace.notes)

    # Also clamp offsetSec <= durationSec when skipOnsetShift=False shifts final note forward
    fLast = int(round(1.90 / fsec))
    fluxPush = np.ones(nFrames, dtype=np.float32)
    fluxPush[fLast] = 0.5
    fluxPush[fLast + 1] = 2.5
    hotDbPush = _makeStubHotDb(np.zeros((cqtCfg.nBins, nFrames), dtype=np.float32), fluxPush, fsec=fsec)
    outPush, _ = applyDualBandPerNoteInterpolation(
        gGrace, hotDbPush, np.zeros(sr * 2, dtype=np.float32), sr, cqtCfg, enablePedalDemudder=False, skipOnsetShift=False
    )
    assert all(n.offsetSec <= gGrace.durationSec for n in outPush.notes)

    # 2) Empty hotDb & mismatched flux length MUST NOT crash IndexError / ValueError
    emptyDb = _makeStubHotDb(np.zeros((cqtCfg.nBins, 0), dtype=np.float32), np.zeros(0, dtype=np.float32), fsec=fsec)
    outEmpty, _ = applyDualBandPerNoteInterpolation(
        gGrace, emptyDb, np.zeros(sr * 2, dtype=np.float32), sr, cqtCfg, enablePedalDemudder=False, skipOnsetShift=False
    )
    assert len(outEmpty.notes) == 2

    shortFluxDb = _makeStubHotDb(np.zeros((cqtCfg.nBins, 300), dtype=np.float32), np.ones(50, dtype=np.float32), fsec=fsec)
    outShort, _ = applyDualBandPerNoteInterpolation(
        gGrace, shortFluxDb, np.zeros(sr * 2, dtype=np.float32), sr, cqtCfg, enablePedalDemudder=False, skipOnsetShift=False
    )
    assert len(outShort.notes) == 2

    # 3) hotDb metadata (binsPerOctave=24 vs cqtCfg.binsPerOctave=36) MUST read hotDb.binsPerOctave (not shift 48 bins!)
    cqt24 = np.zeros((176, nFrames), dtype=np.float32)
    b69_24 = int(round(24.0 * math.log2(float(librosa.midi_to_hz(69)) / float(librosa.midi_to_hz(21)))))  # bin 96
    cqt24[b69_24, :] = 1.0
    hotDb24 = _makeStubHotDb(cqt24, np.ones(nFrames, dtype=np.float32), fsec=fsec, binsPerOctave=24, fminMidi=21)
    nA4 = NoteEvent(instrumentId="piano_rh", midiPitch=69, onsetSec=0.50, offsetSec=0.85, velocity=80, articulation="none")
    nB4 = NoteEvent(instrumentId="piano_rh", midiPitch=71, onsetSec=0.90, offsetSec=1.20, velocity=80, articulation="none")
    g24 = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, notes=[nA4, nB4])
    out24, _ = applyDualBandPerNoteInterpolation(
        g24, hotDb24, np.zeros(sr * 2, dtype=np.float32), sr, CQTConfig(binsPerOctave=36), enablePedalDemudder=False, skipOnsetShift=True
    )
    assert out24.notes[0].articulation == "legato"

    # 4) Piano Concerto pedal isolation (F-07): contrabass/tuba bass notes MUST NOT chop piano sustain pedal
    concNotes = [
        NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.0, offsetSec=2.8, velocity=80),
        NoteEvent(instrumentId="contrabass", midiPitch=36, onsetSec=0.5, offsetSec=0.9, velocity=95),
        NoteEvent(instrumentId="tuba", midiPitch=38, onsetSec=1.0, offsetSec=1.4, velocity=95),
        NoteEvent(instrumentId="contrabass", midiPitch=40, onsetSec=1.5, offsetSec=1.9, velocity=95),
        NoteEvent(instrumentId="tuba", midiPitch=43, onsetSec=2.0, offsetSec=2.4, velocity=95),
    ]
    concPeds = [PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=2.9)]
    gConc = CandidateNoteGraph(presetName="piano_concerto", durationSec=3.0, tempoBpm=120.0, notes=concNotes, pedals=concPeds)
    outConc, repConc = applyDualBandPerNoteInterpolation(
        gConc, hotDbOk, np.zeros(sr * 3, dtype=np.float32), sr, cqtCfg, enablePedalDemudder=True, skipOnsetShift=True
    )
    assert len(outConc.pedals) == 1
    assert repConc.pedalCoverageBeforePct <= 100.0


def test_rf3b2_04_pedaled_bass_clears_spurious_staccato_and_restores_legato() -> None:
    """[RF3B2-04] Under active CC64 sustain pedal, bass notes bypass dry Gabor guard, dampen hallBias (0.30x), & allow rawRatio>=0.30."""
    cqtCfg = CQTConfig()
    sr = cqtCfg.sampleRate
    fsec = cqtCfg.hopLength / sr
    nFrames = int(round(3.0 / fsec))
    fmin = float(librosa.midi_to_hz(cqtCfg.fminMidi))

    # 1) Pedaled bass E1 (M28, short trimmed dur=0.14s, ioi=0.45s -> rawRatio=0.31 < 0.55) with bridged CQT under sustain
    cqtPed = np.zeros((cqtCfg.nBins, nFrames), dtype=np.float32)
    bE1 = int(round(cqtCfg.binsPerOctave * math.log2(float(librosa.midi_to_hz(28)) / fmin)))
    cqtPed[bE1, :] = 0.85
    hotDbPed = _makeStubHotDb(cqtPed, np.ones(nFrames, dtype=np.float32), fsec=fsec)
    peds = [PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.40, endSec=1.50)]
    gPedStac = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=3.0,
        tempoBpm=120.0,
        notes=[
            NoteEvent(instrumentId="piano_lh", midiPitch=28, onsetSec=0.50, offsetSec=0.64, velocity=80, articulation="staccato"),
            NoteEvent(instrumentId="piano_lh", midiPitch=30, onsetSec=0.95, offsetSec=1.10, velocity=80, articulation="staccato"),
        ],
        pedals=peds,
    )
    outPedStac, _ = applyDualBandPerNoteInterpolation(
        gPedStac, hotDbPed, np.zeros(sr * 3, dtype=np.float32), sr, cqtCfg, hallRt60Sec=1.8, enablePedalDemudder=False, skipOnsetShift=True
    )
    assert outPedStac.notes[0].articulation == "legato", (
        f"Pedaled bass staccato stayed '{outPedStac.notes[0].articulation}' instead of clearing to legato"
    )

    # 2) Pedaled soft connection with rawRatio=0.33 (>= 0.30, < 0.45) restores legato under sustain
    bC4 = int(round(cqtCfg.binsPerOctave * math.log2(float(librosa.midi_to_hz(60)) / fmin)))
    cqtMid = np.zeros((cqtCfg.nBins, nFrames), dtype=np.float32)
    cqtMid[bC4, :] = 0.80
    hotDbMid = _makeStubHotDb(cqtMid, np.ones(nFrames, dtype=np.float32), fsec=fsec)
    gPedLeg = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=3.0,
        tempoBpm=120.0,
        notes=[
            NoteEvent(instrumentId="piano_lh", midiPitch=60, onsetSec=0.50, offsetSec=0.65, velocity=78, articulation="none"),
            NoteEvent(instrumentId="piano_lh", midiPitch=62, onsetSec=0.95, offsetSec=1.20, velocity=78, articulation="none"),
        ],
        pedals=peds,
    )
    outPedLeg, _ = applyDualBandPerNoteInterpolation(
        gPedLeg, hotDbMid, np.zeros(sr * 3, dtype=np.float32), sr, cqtCfg, hallRt60Sec=1.8, enablePedalDemudder=False, skipOnsetShift=True
    )
    assert outPedLeg.notes[0].articulation == "legato", (
        f"Pedaled LH rawRatio=0.33 did not restore legato: got '{outPedLeg.notes[0].articulation}'"
    )

