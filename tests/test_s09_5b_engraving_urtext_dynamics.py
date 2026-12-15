from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from engine.conductor.RMSGainCalibrator import calibrateBeatDynamicsClosedLoopRms
from engine.conductor.TempoWaveSmoother import solveMusesoundsInverseBeatDynamics
from engine.Config import CQTConfig, EngineConfig, SynthesisConfig, loadPreset
from engine.coupled.PosteriorAttributeFuser import applyT5OnsetAndDualOffsetFusion
from engine.coupled.StateTensor import NotePosteriorRecord, StateTensor
from engine.coupled.UrtextTrackBuilder import buildUrtextTrackB
from engine.dna.BarPacker import packGraphToBarFootprints
from engine.dna.DNABridge import applyDnaConductorReinforcement
from engine.dna.DNASolver import BarDNAResult, SongDNAProfile, _resolveBarExpression
from engine.export.ExportDirectionMaps import _buildPedalMaps
from engine.export.MeasureXMLEmitter import _reducePedalActionsAtDiv
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import (
    CandidateNoteGraph,
    HairpinEvent,
    NoteEvent,
    OctaveShiftEvent,
    PedalEvent,
    TempoChangeEvent,
)
from engine.spectral.HotSpectralDB import buildHotSpectralDb
from engine.spectral.PedalCleaner import _debounceUnaCorda
from engine.structure.FormAnalyzer import detectOctaveShifts
from engine.synthesis.ArticulationFSM import extractLegatoSlurGroups
from engine.conductor.RoutingPolicy import FeatureRoutingPlan


def test_fix10_raw_duration_immutability_and_rest_barrier_slurs(tmp_path: Path) -> None:
    """FIX-10: T5 never mutates rawDurationSec; FSM breaks cross-rest slurs; emitter closes slurs before rests/EOF."""
    cqtCfg = CQTConfig()
    sr = cqtCfg.sampleRate
    audio = np.zeros(sr * 3, dtype=np.float32)
    hotDb = buildHotSpectralDb(audio, cqtCfg, hallProfile=HallAcousticProfile(rt60Sec=1.6))
    origRawDur = 0.4321
    n1 = NoteEvent(
        instrumentId="piano_rh", midiPitch=60, onsetSec=0.50, offsetSec=0.95,
        velocity=80, confidence=0.98, rawDurationSec=origRawDur, articulation="legato",
    )
    n2 = NoteEvent(
        instrumentId="piano_rh", midiPitch=62, onsetSec=1.60, offsetSec=2.00,
        velocity=80, confidence=0.98, rawDurationSec=0.40, articulation="legato",
    )
    graph = CandidateNoteGraph(presetName="solo_piano", durationSec=3.0, tempoBpm=120.0, notes=[n1, n2])
    with StateTensor.openRun("s095b_fix10") as z:
        z.posteriors = [
            NotePosteriorRecord(60, 0.50, 0.95, 0.95, 0.95, 0.98, 0.95, 0.15, 4.0, 80.0, 0.2),
            NotePosteriorRecord(62, 1.60, 2.00, 2.00, 2.00, 0.98, 0.95, 0.15, 4.0, 80.0, 0.2),
        ]
        fused, _ = applyT5OnsetAndDualOffsetFusion(graph, hotDb, z, hallRt60Sec=1.6)
        assert fused.notes[0].rawDurationSec == origRawDur

    # FSM extractLegatoSlurGroups MUST break across 0.65s gap (> 0.35s)
    assert extractLegatoSlurGroups([n1, n2], maxGapSec=0.35) == {}

    # MeasureXMLEmitter hard rest-barrier & EOF slur close -> 0 floating cross-rest slurs
    preset = loadPreset("solo_piano")
    xmlNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.5, velocity=80, articulation="legato"),
        NoteEvent(instrumentId="piano_rh", midiPitch=62, onsetSec=0.5, offsetSec=1.0, velocity=80, articulation="legato"),
        # 1.0..1.5s rest gap!
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=1.5, offsetSec=2.0, velocity=80, articulation="legato"),
    ]
    gXml = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, notes=xmlNotes)
    outXml = writeMusicxmlScore(gXml, preset, tmp_path / "slur_barrier.musicxml")
    root = ET.parse(outXml).getroot()
    slurOpen = False
    floating = 0
    for ch in root.findall(".//measure/*"):
        if ch.tag != "note":
            continue
        if ch.find("rest") is not None:
            if slurOpen:
                floating += 1
            continue
        for sl in ch.findall("./notations/slur"):
            if sl.attrib.get("type") == "start":
                slurOpen = True
            elif sl.attrib.get("type") == "stop":
                slurOpen = False
    assert floating == 0 and not slurOpen


def test_fix03b_fix04_pedal_cleaner_atomic_reduction_and_editorial_pedals() -> None:
    """FIX-03b & FIX-04: CC67 debounce merges <1.5s gaps, drops <1.5s chatter; atomic pedal reducer eliminates | ^ stacking."""
    rawUna = [
        PedalEvent(ccNumber=67, pedalType="una_corda", startSec=1.0, endSec=1.4),  # short chatter < 1.5s -> drop
        PedalEvent(ccNumber=67, pedalType="una_corda", startSec=9.0, endSec=14.0),
        PedalEvent(ccNumber=67, pedalType="una_corda", startSec=14.8, endSec=22.0),  # gap 0.8s < 1.5s -> merge
    ]
    debounced = _debounceUnaCorda(rawUna, durationSec=60.0)
    assert len(debounced) == 1
    assert abs(debounced[0].startSec - 9.0) < 1e-4 and abs(debounced[0].endSec - 22.0) < 1e-4

    # Atomic same-div pedal reduction rules
    assert _reducePedalActionsAtDiv(["start", "stop"]) == []
    assert _reducePedalActionsAtDiv(["change", "stop"]) == ["stop"]
    assert _reducePedalActionsAtDiv(["stop", "start"]) == ["change"]
    assert _reducePedalActionsAtDiv(["start", "change"]) == ["start"]

    # Editorial Track B uses stricter minPedalDurDivs=28 than Track A=24
    peds = [
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=0.52),  # ~24 divs -> kept Track A, dropped Track B
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=2.0, endSec=3.5),
    ]
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, pedals=peds)
    pedA, _ = _buildPedalMaps(g, measureDivs=96, totalMeasures=2, divisions=24, editorialUrtext=False)
    pedB, _ = _buildPedalMaps(g, measureDivs=96, totalMeasures=2, divisions=24, editorialUrtext=True)
    cntA = sum(len(v) for m in pedA.values() for v in m.values())
    cntB = sum(len(v) for m in pedB.values() for v in m.values())
    assert cntA > cntB


def test_fix05_hard_timbral_ceiling_blocks_fff_in_lento_p() -> None:
    """FIX-05: Hard Timbral Ceiling Guard keeps Lento `p` hidden dynamics strictly <= `mf` (0 `f`/`ff`/`fff`)."""
    nBeats = 16
    beatSpans = [(k * 1.0, (k + 1) * 1.0) for k in range(nBeats)]
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=float(k), offsetSec=float(k) + 0.4, velocity=50, dynamic="p")
        for k in range(nBeats)
    ]
    rmsDb = np.full(nBeats, -18.0, dtype=np.float64)
    dyns, _ = solveMusesoundsInverseBeatDynamics(
        notes, [], beatSpans, rmsDb, set(), set(), beatsPerBar=4, printedBarDyns=["p", "p", "p", "p"]
    )
    assert all(d not in ("f", "ff", "fff") for d in dyns), f"Timbral ceiling violated: {dyns}"

    # Verify RMSGainCalibrator also enforces the same hard ceiling even on huge +12 dB error
    sr = 8000
    t = np.linspace(0.0, 16.0, 16 * sr, endpoint=False)
    liveY = (0.40 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    synY = (0.04 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    g = CandidateNoteGraph(
        presetName="solo_piano", durationSec=16.0, tempoBpm=60.0, notes=notes,
        beatTimesSec=[float(k) for k in range(nBeats)],
        beatTemposBpm=[60.0] * nBeats,
        beatPlaybackDynamics=["p"] * nBeats,
    )
    gCal, _ = calibrateBeatDynamicsClosedLoopRms(g, liveY, synY, loadPreset("solo_piano"), sampleRate=sr)
    assert all(d not in ("f", "ff", "fff") for d in gCal.beatPlaybackDynamics), gCal.beatPlaybackDynamics


def test_fix11_fix12_fix13b_rh_bass_clef_8va_dna_expr_and_editorial_urtext(tmp_path: Path) -> None:
    """FIX-11 (8va + RH Bass Clef), FIX-12 (0-BYOK piano_rh mesto/con fuoco), FIX-13b (editorialUrtext=True)."""
    preset = loadPreset("solo_piano")
    # Bar 1: slow minor Lento (nps < 2.5); Bar 2: low RH bass-clef bar (max<=66, min<=52, med<=58); Bar 3: high 8va
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.0, offsetSec=1.0, velocity=55, dynamic="p"),
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=1.0, offsetSec=1.8, velocity=55, dynamic="p"),
        # Bar 2 (2.0..4.0s): 4 low RH notes -> triggers dynamic Bass Clef on Staff 1
        NoteEvent(instrumentId="piano_rh", midiPitch=50, onsetSec=2.0, offsetSec=2.4, velocity=75, dynamic="mf"),
        NoteEvent(instrumentId="piano_rh", midiPitch=55, onsetSec=2.5, offsetSec=2.9, velocity=75, dynamic="mf"),
        NoteEvent(instrumentId="piano_rh", midiPitch=57, onsetSec=3.0, offsetSec=3.4, velocity=75, dynamic="mf"),
        NoteEvent(instrumentId="piano_rh", midiPitch=62, onsetSec=3.5, offsetSec=3.9, velocity=75, dynamic="mf"),
        # Bar 3 (4.0..6.0s): high G6+ passage -> returns to Treble Clef + clean 8va
        NoteEvent(instrumentId="piano_rh", midiPitch=92, onsetSec=4.0, offsetSec=4.4, velocity=90, dynamic="ff"),
        NoteEvent(instrumentId="piano_rh", midiPitch=96, onsetSec=4.5, offsetSec=4.9, velocity=90, dynamic="ff"),
        NoteEvent(instrumentId="piano_rh", midiPitch=93, onsetSec=5.0, offsetSec=5.4, velocity=90, dynamic="ff"),
        NoteEvent(instrumentId="piano_rh", midiPitch=91, onsetSec=5.5, offsetSec=5.9, velocity=90, dynamic="ff"),
    ]
    g = CandidateNoteGraph(
        presetName="solo_piano", durationSec=6.0, tempoBpm=120.0, keyFifths=0, keyMode="minor",
        beatTimesSec=[k * 0.5 for k in range(13)],
        beatTemposBpm=[119.5, 120.2, 121.0, 118.9] * 3,
        beatPlaybackDynamics=["mf", "f", "mf", "f"] * 3,
        tempoChanges=[TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=120.0, label="Lento")],
        hairpins=[
            HairpinEvent(instrumentId="piano_rh", wedgeType="crescendo", startSec=0.0, endSec=1.5, hidden=False),
            HairpinEvent(instrumentId="piano_rh", wedgeType="diminuendo", startSec=2.0, endSec=3.5, hidden=True),
        ],
        notes=notes,
    )
    shifts = detectOctaveShifts(g, preset)
    assert shifts and shifts[0].startSec >= 3.99  # no leak into Bar 2!
    g = g.model_copy(update={"octaveShifts": shifts})

    # FIX-12: DNASolver local nps + DNABridge clef-priority selects piano_rh (not piano_lh!)
    fps = packGraphToBarFootprints(g, preset, audio=None, sampleRate=44100, pieceId="t", styleLabel="target")
    bar1Nodes = [n for n in fps if n.measureNumber == 1]
    assert _resolveBarExpression("mozart", bar1Nodes, tempoBpm=145.0, keyMode="minor") == "mesto"

    fakeDna = SongDNAProfile(
        pieceId="t", universeDigest="0", dominantStyle="chopin",
        barDna=[
            BarDNAResult(measureNumber=1, dominantStyle="mozart", eraGroup="classical", localConfidence=0.4, recursiveConfidence=0.34, meanInternalNorm=0.2, recommendedExpression="mesto", barDnaU64=0),
            BarDNAResult(measureNumber=5, dominantStyle="chopin", eraGroup="romantic", localConfidence=0.6, recursiveConfidence=0.52, meanInternalNorm=0.2, recommendedExpression="con fuoco", barDnaU64=0),
        ],
        recommendedExpressions=[(1, "mesto"), (5, "con fuoco")],
    )
    gExpr, added = applyDnaConductorReinforcement(g, preset, fakeDna)
    assert added == 2
    assert all(e.instrumentId == "piano_rh" for e in gExpr.expressions)

    # FIX-13b: editorialUrtext=True strips hidden dynamics, hidden wedges, and micro-BPM jitter
    xmlA = writeMusicxmlScore(gExpr, preset, tmp_path / "rec.musicxml", editorialUrtext=False)
    xmlB = writeMusicxmlScore(gExpr, preset, tmp_path / "urt.musicxml", editorialUrtext=True)
    rootA, rootB = ET.parse(xmlA).getroot(), ET.parse(xmlB).getroot()
    assert len(rootA.findall(".//dynamics[@print-object='no']")) > 0
    assert len(rootB.findall(".//dynamics[@print-object='no']")) == 0
    assert len(rootB.findall(".//wedge[@print-object='no']")) == 0
    assert len(rootB.findall(".//measure/sound[@tempo]")) == 0
    # FIX-11: Bar 2 Staff 1 switches to Bass Clef (F/4) and Bar 3 returns to Treble (G/2)
    clefsB = [(m.attrib["number"], cl.findtext("sign"), cl.findtext("line")) for m in rootB.findall(".//measure") for cl in m.findall("./attributes/clef[@number='1']")]
    assert ("2", "F", "4") in clefsB and ("3", "G", "2") in clefsB
