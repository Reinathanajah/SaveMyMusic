"""FX174 Red-to-Green unit tests for engine/ropetree/SliceCandidateProposer.py (Audit #61 F-01..F-07)."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import librosa
import numpy as np

from engine.Config import CQTConfig, loadPreset
from engine.ropetree.OrchestrationPrior import OrchestrationPrior
from engine.ropetree.SliceCandidateProposer import (
    _bestSpectralSwapPitch,
    _diffH1,
    _extractSwapFrameWindow,
    _proposeHandResplitCandidate,
    _proposeHybridSliceCandidates,
    _proposeSpectralSwapCandidate,
)
from engine.Schema import InstrumentationPreset, InstrumentSpec, NoteEvent, RopeSlice
from engine.spectral.HotSpectralDB import HotSpectralDB, MIDI_MIN_88, N_KEYS_88


def _makeSyntheticHotDb(
    cqtCfg: CQTConfig,
    nFrames: int,
    pitchEnergies: dict[int, tuple[float, float, float]],
    onsetFrame: int = 20,
    endFrame: int = 35,
    prePitchEnergies: dict[int, float] | None = None,
) -> HotSpectralDB:
    """Build a real HotSpectralDB with controlled CQT bin energies and A10 tonal coherence.

    pitchEnergies maps midiPitch -> (cqtAmp, snrDb, phaseCoherenceCos).
    """
    nBins = cqtCfg.nBins
    fminHz = float(librosa.midi_to_hz(cqtCfg.fminMidi))
    bpo = float(cqtCfg.binsPerOctave)
    vCqt = np.zeros((nBins, nFrames), dtype=np.float32)

    microHop = 256
    sr = cqtCfg.sampleRate
    fsec = cqtCfg.frameDurationSec
    microFsec = float(microHop) / float(sr)
    nMicro = max(8, int(math.ceil(nFrames * fsec / microFsec)) + 4)

    pitchMagH1 = np.zeros((N_KEYS_88, nMicro), dtype=np.float32)
    pitchMagH2 = np.zeros((N_KEYS_88, nMicro), dtype=np.float32)
    pitchSnrDb = np.zeros((N_KEYS_88, nMicro), dtype=np.float32)
    pitchD2PhiS4 = np.full((N_KEYS_88, nMicro), math.pi / 2.0, dtype=np.float32)  # cos(pi/2) = 0.0
    pitchAttackFlux = np.zeros((N_KEYS_88, nMicro), dtype=np.float32)
    transientFlux = np.zeros(nMicro, dtype=np.float32)

    m0 = max(0, int(round((onsetFrame * fsec) / microFsec)))
    m1 = min(nMicro, max(m0 + 4, int(round((endFrame * fsec) / microFsec))))

    for p, (amp, snrDb, cohCos) in pitchEnergies.items():
        b = max(0, min(nBins - 1, int(round(bpo * math.log2(max(float(librosa.midi_to_hz(p)) / fminHz, 1e-6))))))
        vCqt[b, onsetFrame:endFrame] = float(amp)
        idx = p - MIDI_MIN_88
        if 0 <= idx < N_KEYS_88:
            pitchMagH1[idx, m0:m1] = float(amp)
            pitchSnrDb[idx, m0:m1] = float(snrDb)
            angle = math.acos(max(-1.0, min(1.0, float(cohCos))))
            pitchD2PhiS4[idx, m0:m1] = float(angle)

    if prePitchEnergies:
        pre0 = max(0, onsetFrame - 4)
        for p, preAmp in prePitchEnergies.items():
            b = max(0, min(nBins - 1, int(round(bpo * math.log2(max(float(librosa.midi_to_hz(p)) / fminHz, 1e-6))))))
            vCqt[b, pre0:onsetFrame] = float(preAmp)

    cqtFreqsHz = librosa.cqt_frequencies(n_bins=nBins, fmin=fminHz, bins_per_octave=cqtCfg.binsPerOctave)
    return HotSpectralDB(
        sampleRate=sr,
        hopLength=cqtCfg.hopLength,
        frameDurationSec=fsec,
        microHopLength=microHop,
        microFrameDurationSec=microFsec,
        tuningBins=0.0,
        vCqt=vCqt,
        cqtFreqsHz=cqtFreqsHz.astype(np.float32),
        pitchMagH1=pitchMagH1,
        pitchMagH2=pitchMagH2,
        pitchSnrDb=pitchSnrDb,
        pitchD2PhiS4=pitchD2PhiS4,
        pitchAttackFlux=pitchAttackFlux,
        transientFlux=transientFlux,
        binsPerOctave=cqtCfg.binsPerOctave,
        fminMidi=cqtCfg.fminMidi,
    )


def test_fx174_1_grand_staff_guard_and_metadata_preservation() -> None:
    """FX174.1: Non-grand-staff keyboard presets stay untouched; voice/red-note/source/exact-onset preserved."""
    # 1. Non-grand-staff keyboard presets MUST return None (no piano_rh/piano_lh corruption)
    oneStaffPiano = InstrumentationPreset(
        name="one_staff_piano",
        instruments=[
            InstrumentSpec(
                id="piano", name="Piano", abbreviation="Pno.", family="keyboard",
                musicxmlSound="keyboard.piano", midiProgram=1, midiMin=21, midiMax=108,
            )
        ],
    )
    soloOrgan = InstrumentationPreset(
        name="solo_organ",
        instruments=[
            InstrumentSpec(
                id="organ_rh", name="Organ RH", abbreviation="Org.", family="keyboard",
                musicxmlSound="keyboard.organ", midiProgram=20, midiMin=36, midiMax=96,
            ),
            InstrumentSpec(
                id="organ_lh", name="Organ LH", abbreviation="Org.", family="keyboard",
                musicxmlSound="keyboard.organ", midiProgram=20, midiMin=36, midiMax=96,
            ),
            InstrumentSpec(
                id="organ_ped", name="Organ Ped", abbreviation="Ped.", family="keyboard",
                musicxmlSound="keyboard.organ", midiProgram=20, midiMin=24, midiMax=60,
            ),
        ],
    )
    harpsichord = InstrumentationPreset(
        name="harpsichord_solo",
        instruments=[
            InstrumentSpec(
                id="harpsichord", name="Harpsichord", abbreviation="Hpd.", family="keyboard",
                musicxmlSound="keyboard.harpsichord", midiProgram=7, midiMin=29, midiMax=89,
            )
        ],
    )
    for presetObj, instId in [(oneStaffPiano, "piano"), (soloOrgan, "organ_ped"), (harpsichord, "harpsichord")]:
        notes = [
            NoteEvent(instrumentId=instId, midiPitch=48, onsetSec=0.0, offsetSec=0.4, velocity=80, source="neural_piano"),
            NoteEvent(instrumentId=instId, midiPitch=72, onsetSec=0.0, offsetSec=0.4, velocity=80, source="neural_piano"),
        ]
        res = _proposeHandResplitCandidate(notes, presetObj, OrchestrationPrior(presetName=presetObj.name))
        assert res is None, f"Non-grand-staff preset {presetObj.name} was corrupted by hand resplit: {res}"

    # 2. Double-rounding trap (1.00146 -> round(1.00146, 3)=1.001 != round(round(1.00146, 4), 3)=1.002)
    #    When NO hand actually changes, MUST return None (zero false changedHands!).
    grandPiano = loadPreset("solo_piano")
    prior = OrchestrationPrior(presetName=grandPiano.name)
    noChangeNotes = [
        NoteEvent(
            instrumentId="piano_lh", midiPitch=36, onsetSec=1.00146, offsetSec=1.40,
            velocity=78, rawVelocity=78, rawDurationSec=0.39854, confidence=0.94,
            voice=2, dynamic="mf", articulation="tenuto", source="neural_piano",
        ),
        NoteEvent(
            instrumentId="piano_rh", midiPitch=76, onsetSec=1.00146, offsetSec=1.01646,
            velocity=76, rawVelocity=76, rawDurationSec=0.015, confidence=0.91,
            voice=2, dynamic="p", articulation="staccato", source="neural_piano",
        ),
    ]
    resNoChange = _proposeHandResplitCandidate(noChangeNotes, grandPiano, prior)
    assert resNoChange is None, f"Double-rounding trap caused false hand resplit: {resNoChange}"

    # 3. Genuine hand resplit: preserve voice (2 & 3), Track-B red-note metadata, unchanged source, & exact <25ms duration
    mixedNotes = [
        # Wrongly assigned to piano_rh (pitch 33 = A1 should move to piano_lh), carries voice=3!
        NoteEvent(
            instrumentId="piano_rh", midiPitch=33, onsetSec=0.50, offsetSec=0.90,
            velocity=82, rawVelocity=82, rawDurationSec=0.40, confidence=0.88,
            voice=3, dynamic="f", articulation="accent", source="nmf",
        ),
        # Unchanged RH note with double-rounding onset 1.00146, voice=2, and <25ms grace duration (0.015s)
        NoteEvent(
            instrumentId="piano_rh", midiPitch=79, onsetSec=1.00146, offsetSec=1.01646,
            velocity=70, rawVelocity=72, rawDurationSec=0.015, confidence=0.93,
            voice=2, dynamic="mp", articulation="staccato", source="neural_piano",
        ),
        # Advisory Track-B red note (MUST remain completely untouched)
        NoteEvent(
            instrumentId="piano_rh", midiPitch=40, onsetSec=0.50, offsetSec=0.85,
            velocity=60, rawVelocity=60, rawDurationSec=0.35, confidence=0.42,
            voice=2, dynamic="p", articulation="none", source="advisory_red_imputation",
            isAdvisoryRedNote=True, advisoryReason="missing_motif_tone", advisoryConfidence=0.81,
        ),
    ]
    resplit = _proposeHandResplitCandidate(mixedNotes, grandPiano, prior)
    assert resplit is not None and len(resplit) == 3, f"Expected 3 resplit notes, got {resplit}"

    byPitch = {n.midiPitch: n for n in resplit}
    moved = byPitch[33]
    assert moved.instrumentId == "piano_lh", f"Expected pitch 33 moved to piano_lh, got {moved.instrumentId}"
    assert moved.voice == 3, f"Hand resplit clobbered voice=3 -> {moved.voice}"
    assert moved.dynamic == "f" and moved.articulation == "accent" and abs(moved.confidence - 0.88) < 1e-6

    unchanged = byPitch[79]
    assert unchanged.instrumentId == "piano_rh"
    assert unchanged.voice == 2, f"Unchanged note voice=2 clobbered -> {unchanged.voice}"
    assert unchanged.source == "neural_piano", f"Unchanged note source clobbered -> {unchanged.source}"
    assert abs(unchanged.confidence - 0.93) < 1e-6, f"Double-rounding key miss reset confidence -> {unchanged.confidence}"
    assert abs(unchanged.durationSec - 0.015) < 1e-5, f"Short note duration stretched -> {unchanged.durationSec}"

    red = byPitch[40]
    assert red.isAdvisoryRedNote is True, "Advisory red note flag erased!"
    assert red.advisoryReason == "missing_motif_tone" and abs((red.advisoryConfidence or 0.0) - 0.81) < 1e-6
    assert red.instrumentId == "piano_rh" and red.voice == 2 and red.source == "advisory_red_imputation"

    # 4. Direct import check (no EigenNewton / NeuralPiano.splitPianoHandsDp facade)
    src = Path("engine/ropetree/SliceCandidateProposer.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "engine.spectral.EigenNewton", "HotSpectralDB still imported via EigenNewton facade!"
            if node.module == "engine.spectral.NeuralPiano":
                names = {a.name for a in node.names}
                assert "splitPianoHandsDp" not in names, "splitPianoHandsDp still imported via NeuralPiano facade!"


def test_fx174_2_h2_overtone_guard_preset_bounds_and_no_duplicates() -> None:
    """FX174.2: Guard H2 (+12) & chord overtones, enforce [spec.midiMin, spec.midiMax], prevent duplicate swaps."""
    cqtCfg = CQTConfig()
    fsec = cqtCfg.frameDurationSec
    onsetF, endF = 20, 35
    onsetSec, offsetSec = onsetF * fsec, endF * fsec
    vObsSlice = np.ones((cqtCfg.nBins, 20), dtype=np.float32)

    # (a) Bass note C2 (36) with weak H1 (0.20), strong H2 at C3 (48, amp=1.0), and H3 at G3 (55, amp=0.45):
    #     MUST NOT be pulled up +12 to its own H2 overtone!
    hotDbBass = _makeSyntheticHotDb(
        cqtCfg, nFrames=60,
        pitchEnergies={
            36: (0.20, 10.0, 0.75),  # Real weak fundamental H1
            48: (1.00, 18.0, 0.98),  # Strong H2 overtone (+12)
            55: (0.45, 14.0, 0.90),  # Odd harmonic H3 (+19) proving 36 is fundamental
        },
        onsetFrame=onsetF, endFrame=endF,
    )
    pianoPreset = loadPreset("solo_piano")
    bassNote = NoteEvent(
        instrumentId="piano_lh", midiPitch=36, onsetSec=onsetSec, offsetSec=offsetSec,
        velocity=48, rawVelocity=48, confidence=0.60, source="neural_piano",
    )
    pickedBass = _bestSpectralSwapPitch(bassNote, [bassNote], hotDbBass, cqtCfg, preset=pianoPreset)
    assert pickedBass == 36, f"Bass note C2(36) was pulled +12 to its own H2 overtone: {pickedBass}"

    # Positive control: true sub-octave hallucination (ZERO H1 at 36, ZERO H3 at 55; real tone at 48 + H2 at 60)
    hotDbSubOct = _makeSyntheticHotDb(
        cqtCfg, nFrames=60,
        pitchEnergies={
            48: (1.00, 18.0, 0.98),
            60: (0.60, 14.0, 0.92),
        },
        onsetFrame=onsetF, endFrame=endF,
    )
    pickedSubOct = _bestSpectralSwapPitch(bassNote, [bassNote], hotDbSubOct, cqtCfg, preset=pianoPreset)
    assert pickedSubOct == 48, f"True sub-octave hallucination 36->48 failed to repair: got {pickedSubOct}"

    # Simultaneous chord-tone overtone pull: loud bass C3(48) has H2 at C4(60); soft B3(59) must NOT swap to 60!
    hotDbChord = _makeSyntheticHotDb(
        cqtCfg, nFrames=60,
        pitchEnergies={
            48: (1.20, 18.0, 0.98),
            59: (0.12, 8.0, 0.65),
            60: (0.90, 17.0, 0.96),
        },
        onsetFrame=onsetF, endFrame=endF,
    )
    bassC3 = NoteEvent(
        instrumentId="piano_lh", midiPitch=48, onsetSec=onsetSec, offsetSec=offsetSec + 0.1,
        velocity=95, rawVelocity=95, confidence=0.95, source="neural_piano",
    )
    softB3 = NoteEvent(
        instrumentId="piano_rh", midiPitch=59, onsetSec=onsetSec, offsetSec=offsetSec,
        velocity=45, rawVelocity=45, confidence=0.60, source="neural_piano",
    )
    pickedB3 = _bestSpectralSwapPitch(softB3, [bassC3, softB3], hotDbChord, cqtCfg, preset=pianoPreset)
    assert pickedB3 == 59, f"Soft B3(59) was pulled +1 into simultaneous C3's H2 overtone C4(60): got {pickedB3}"

    # Repeated-note pre-tail guard: lingering pre energy collapses dh0 -> 0 while post0 is strong; must NOT hijack!
    hotDbRepeat = _makeSyntheticHotDb(
        cqtCfg, nFrames=60,
        pitchEnergies={
            64: (1.00, 15.0, 0.80),
            65: (0.35, 16.0, 0.95),
        },
        prePitchEnergies={64: 1.25},
        onsetFrame=onsetF, endFrame=endF,
    )
    repE4 = NoteEvent(
        instrumentId="piano_rh", midiPitch=64, onsetSec=onsetSec, offsetSec=offsetSec,
        velocity=45, rawVelocity=45, confidence=0.60, source="neural_piano",
    )
    pickedRep = _bestSpectralSwapPitch(repE4, [repE4], hotDbRepeat, cqtCfg, preset=pianoPreset)
    assert pickedRep == 64, f"Repeated note E4(64) was hijacked due to pre-tail cancellation: got {pickedRep}"

    # (b) Instrument physical range [spec.midiMin, spec.midiMax]: Violin G3(55) MUST NOT swap to G2(43)!
    violinFlutePreset = InstrumentationPreset(
        name="violin_flute",
        instruments=[
            InstrumentSpec(
                id="violin", name="Violin", abbreviation="Vln.", family="strings",
                musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=100,
            ),
            InstrumentSpec(
                id="flute", name="Flute", abbreviation="Fl.", family="woodwinds",
                musicxmlSound="wind.flutes.flute", midiProgram=74, midiMin=60, midiMax=96,
            ),
        ],
    )
    hotDbRange = _makeSyntheticHotDb(
        cqtCfg, nFrames=60,
        pitchEnergies={
            43: (1.20, 18.0, 0.98),  # G2: below violin midiMin=55
            48: (1.20, 18.0, 0.98),  # C3: below flute midiMin=60
        },
        onsetFrame=onsetF, endFrame=endF,
    )
    vlnG3 = NoteEvent(
        instrumentId="violin", midiPitch=55, onsetSec=onsetSec, offsetSec=offsetSec,
        velocity=42, rawVelocity=42, confidence=0.55, source="nmf",
    )
    fltC4 = NoteEvent(
        instrumentId="flute", midiPitch=60, onsetSec=onsetSec, offsetSec=offsetSec,
        velocity=42, rawVelocity=42, confidence=0.55, source="nmf",
    )
    resRange = _proposeSpectralSwapCandidate([vlnG3, fltC4], hotDbRange, vObsSlice, cqtCfg, preset=violinFlutePreset)
    assert resRange is None, f"Swap violated preset [midiMin, midiMax] bounds: {resRange}"

    # (c) Duplicate pitch prevention: two simultaneous soft notes (59 & 61) on SAME instrument
    #     must NEVER both swap to 60!
    hotDbDup = _makeSyntheticHotDb(
        cqtCfg, nFrames=60,
        pitchEnergies={60: (1.20, 18.0, 0.98)},
        onsetFrame=onsetF, endFrame=endF,
    )
    n59 = NoteEvent(
        instrumentId="piano_rh", midiPitch=59, onsetSec=onsetSec, offsetSec=offsetSec,
        velocity=42, rawVelocity=42, confidence=0.55, source="neural_piano",
    )
    n61 = NoteEvent(
        instrumentId="piano_rh", midiPitch=61, onsetSec=onsetSec, offsetSec=offsetSec,
        velocity=42, rawVelocity=42, confidence=0.55, source="neural_piano",
    )
    resDup = _proposeSpectralSwapCandidate([n59, n61], hotDbDup, vObsSlice, cqtCfg, preset=pianoPreset)
    assert resDup is not None
    pitches60 = [n for n in resDup if n.midiPitch == 60]
    assert len(pitches60) == 1, f"Duplicate pitch C4(60) created by simultaneous swaps: {resDup}"

    # Cross-instrument unison: Violin on C4(60) MUST NOT block Flute from repairing B3(59) -> C4(60)
    vlnC4 = NoteEvent(
        instrumentId="violin", midiPitch=60, onsetSec=onsetSec, offsetSec=offsetSec,
        velocity=85, rawVelocity=85, confidence=0.95, source="nmf",
    )
    fltB3 = NoteEvent(
        instrumentId="flute", midiPitch=59, onsetSec=onsetSec, offsetSec=offsetSec,
        velocity=42, rawVelocity=42, confidence=0.55, source="nmf",
    )
    resUnison = _proposeSpectralSwapCandidate([vlnC4, fltB3], hotDbDup, vObsSlice, cqtCfg, preset=violinFlutePreset)
    assert resUnison is not None and any(n.instrumentId == "flute" and n.midiPitch == 60 for n in resUnison), (
        f"Cross-instrument unison wrongly blocked flute repair: {resUnison}"
    )

    # (d) Empty / NaN vFull safety & low_conf_prune rawVelocity/rawDurationSec/red-note protection
    emptyV = np.zeros((0, 0), dtype=np.float32)
    assert _diffH1(emptyV, 0, 27.5, 36.0, 60, 0, 2) == 0.0
    nanV = np.full((cqtCfg.nBins, 10), np.nan, dtype=np.float32)
    assert _diffH1(nanV, cqtCfg.nBins, 27.5, 36.0, 60, 2, 5) == 0.0

    # low_conf_prune must NOT prune a note with low scaled velocity=30 when rawVelocity=72, nor an advisory red note!
    baseNotes = [
        NoteEvent(
            instrumentId="piano_rh", midiPitch=72, onsetSec=0.10 + k * 0.15, offsetSec=0.22 + k * 0.15,
            velocity=80, rawVelocity=80, confidence=0.92, source="neural_piano",
        )
        for k in range(8)
    ]
    ppScaledValid = NoteEvent(
        instrumentId="piano_rh", midiPitch=74, onsetSec=1.50, offsetSec=1.54,
        velocity=30, rawVelocity=72, rawDurationSec=0.22, confidence=0.25, source="neural_piano",
    )
    redGhostShape = NoteEvent(
        instrumentId="piano_rh", midiPitch=75, onsetSec=1.60, offsetSec=1.64,
        velocity=30, rawVelocity=30, rawDurationSec=0.04, confidence=0.20, source="advisory_red_imputation",
        isAdvisoryRedNote=True, advisoryReason="advisory_red", advisoryConfidence=0.75,
    )
    sl = RopeSlice(
        sliceIndex=0, startMeasure=1, endMeasure=1, startSec=0.0, endSec=2.0,
        notes=baseNotes + [ppScaledValid, redGhostShape],
    )
    cands = dict(_proposeHybridSliceCandidates(sl, pianoPreset, OrchestrationPrior(presetName=pianoPreset.name), vObsSlice, cqtCfg, hotDb=None))
    assert "low_conf_prune" not in cands, f"low_conf_prune falsely dropped rawVelocity=72/red note: {cands.get('low_conf_prune')}"


def test_rf2b4_54_extract_swap_frame_window_rejects_post_eof_and_negative_onset() -> None:
    """[RF2B4-54] _extractSwapFrameWindow returns None when onsetSec < 0 or rawF0 >= tF - 1 (no post-EOF past-audio swap)."""
    cqtCfg = CQTConfig()
    fsec = cqtCfg.frameDurationSec
    hotDb = _makeSyntheticHotDb(cqtCfg, nFrames=40, pitchEnergies={64: (1.0, 18.0, 0.95)}, onsetFrame=35, endFrame=40)

    postEofNote = NoteEvent(
        instrumentId="piano_rh", midiPitch=60, onsetSec=45.0 * fsec, offsetSec=50.0 * fsec,
        velocity=50, rawVelocity=50, confidence=0.5,
    )
    assert _extractSwapFrameWindow(postEofNote, hotDb, cqtCfg) is None, "Post-EOF note clamped to past audio instead of returning None!"

    negNote = NoteEvent.model_construct(
        instrumentId="piano_rh", midiPitch=60, onsetSec=-0.5, offsetSec=0.2,
        velocity=50, rawVelocity=50, confidence=0.5, voice=1, dynamic="mf",
        articulation="none", source="neural_piano", isAdvisoryRedNote=False,
    )
    assert _extractSwapFrameWindow(negNote, hotDb, cqtCfg) is None, "Negative onsetSec was not rejected!"

