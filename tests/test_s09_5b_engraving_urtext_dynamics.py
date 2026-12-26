from __future__ import annotations

from pathlib import Path

import numpy as np

from engine.conductor.RMSGainCalibrator import calibrateBeatDynamicsClosedLoopRms
from engine.conductor.TempoWaveSmoother import solveMusesoundsInverseBeatDynamics
from engine.Config import CQTConfig, loadPreset
from engine.coupled.PosteriorAttributeFuser import applyT5OnsetAndDualOffsetFusion
from engine.coupled.StateTensor import NotePosteriorRecord, StateTensor
from engine.dna.BarPacker import packGraphToBarFootprints
from engine.dna.DNABridge import applyDnaConductorReinforcement
from engine.dna.DNASolver import BarDNAResult, SongDNAProfile, _barAcousticCharacterSymbol
from engine.export.ExportDirectionMaps import _buildPedalMaps
from engine.export.MeasureXMLEmitter import _reducePedalActionsAtDiv
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import (
    CandidateNoteGraph,
    HairpinEvent,
    NoteEvent,
    PedalEvent,
    TempoChangeEvent,
)
from engine.spectral.HotSpectralDB import buildHotSpectralDb
from engine.spectral.PedalCleaner import _debounceUnaCorda
from engine.structure.FormAnalyzer import detectOctaveShifts
from engine.synthesis.ArticulationFSM import extractLegatoSlurGroups
from tests._xml_helpers import parseXmlRootNoNs


def _auditVoiceScopedSlurs(xmlPath: Path) -> tuple[int, int, int, int]:
    """Track slur open/close per `(partId, voice, slur_number)` and flag orphan `<slur type='stop'/>`."""
    root = parseXmlRootNoNs(xmlPath)
    openSlurs: dict[tuple[str, str, str], int] = {}
    slurStarts = floating = orphanStops = 0
    for part in root.findall("part"):
        pid = part.attrib.get("id", "?")
        for ch in part.findall("./measure/*"):
            if ch.tag != "note":
                continue
            voice = ch.findtext("voice") or "1"
            if ch.find("rest") is not None:
                if any(p == pid and v == voice for p, v, _ in openSlurs):
                    floating += 1
                continue
            for sl in ch.findall("./notations/slur"):
                key = (pid, voice, sl.attrib.get("number", "1"))
                sType = sl.attrib.get("type", "")
                if sType == "start":
                    slurStarts += 1
                    openSlurs[key] = openSlurs.get(key, 0) + 1
                elif sType == "stop":
                    cur = openSlurs.get(key, 0)
                    if cur <= 0:
                        orphanStops += 1
                    elif cur == 1:
                        openSlurs.pop(key)
                    else:
                        openSlurs[key] = cur - 1
    return slurStarts, floating, len(openSlurs), orphanStops


def test_rf20_r8_13_slur_audit_per_part_isolation_and_orphan_stop(tmp_path: Path) -> None:
    """[RF20 / R8-13] Slur tracking is isolated per `<part>` and flags orphan `<slur type='stop'/>`."""
    xmlCrossPart = tmp_path / "cross_part_slur.musicxml"
    xmlCrossPart.write_text(
        "<score-partwise version='4.0'>"
        "<part id='P1'><measure number='1'>"
        "<note><pitch><step>C</step><octave>5</octave></pitch><duration>48</duration><voice>1</voice>"
        "<notations><slur type='start' number='1'/></notations></note>"
        "</measure></part>"
        "<part id='P2'><measure number='1'>"
        "<note><rest/><duration>24</duration><voice>1</voice></note>"
        "<note><pitch><step>C</step><octave>3</octave></pitch><duration>24</duration><voice>1</voice>"
        "<notations><slur type='stop' number='1'/></notations></note>"
        "</measure></part>"
        "</score-partwise>",
        encoding="utf-8",
    )
    starts, floating, unclosed, orphanStops = _auditVoiceScopedSlurs(xmlCrossPart)
    assert starts == 1 and floating == 0
    assert unclosed == 1 and orphanStops == 1, f"Cross-part slur leaked or orphan stop missed: {(starts, floating, unclosed, orphanStops)}"


def test_fix10_raw_duration_immutability_and_rest_barrier_slurs(tmp_path: Path) -> None:
    """FIX-10: T5 trims real hall tail while keeping rawDurationSec immutable; per-voice slur tracker avoids false positives."""
    cqtCfg = CQTConfig()
    sr = cqtCfg.sampleRate
    t = np.arange(sr * 3, dtype=np.float64) / float(sr)
    audio = np.zeros_like(t, dtype=np.float32)
    # Real C4 (261.63 Hz) tone during [0.50, 0.72] then silence -> T5 trims hall overhang on offsetSec=0.95!
    s0, s1 = int(0.50 * sr), int(0.72 * sr)
    audio[s0:s1] = (0.35 * np.sin(2.0 * np.pi * 261.6256 * t[s0:s1])).astype(np.float32)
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
    with StateTensor.openRun("s095b_fix10", scratchRoot=tmp_path) as z:
        z.posteriors = [
            NotePosteriorRecord(60, 0.50, 0.95, 0.95, 0.95, 0.98, 0.95, 0.15, 4.0, 80.0, 0.2),
            NotePosteriorRecord(62, 1.60, 2.00, 2.00, 2.00, 0.98, 0.95, 0.15, 4.0, 80.0, 0.2),
        ]
        fused, _ = applyT5OnsetAndDualOffsetFusion(graph, hotDb, z, hallRt60Sec=1.6)
        assert fused.notes[0].offsetSec < 0.90, f"Expected T5 hall-tail trim <0.90s, got {fused.notes[0].offsetSec}"
        assert fused.notes[0].rawDurationSec == origRawDur

    # FSM extractLegatoSlurGroups MUST break across 0.65s gap (> 0.35s)
    assert extractLegatoSlurGroups([n1, n2], maxGapSec=0.35) == {}

    # MeasureXMLEmitter hard rest-barrier & EOF slur close + cross-bar RH slur with silent LH whole-rest
    preset = loadPreset("solo_piano")
    xmlNotes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.5, velocity=80, articulation="legato"),
        NoteEvent(instrumentId="piano_rh", midiPitch=62, onsetSec=0.5, offsetSec=1.0, velocity=80, articulation="legato"),
        # 1.0..1.5s rest gap on RH!
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=1.5, offsetSec=2.0, velocity=80, articulation="legato"),
        # Cross-bar RH slur into Bar 2 while LH Staff 2 has whole-rest in Bar 1 (proves per-voice tracker has 0 FP)
        NoteEvent(instrumentId="piano_rh", midiPitch=65, onsetSec=2.0, offsetSec=2.5, velocity=80, articulation="legato"),
    ]
    gXml = CandidateNoteGraph(presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, notes=xmlNotes)
    outXml = writeMusicxmlScore(gXml, preset, tmp_path / "slur_barrier.musicxml")
    slurStarts, floating, unclosed, orphanStops = _auditVoiceScopedSlurs(outXml)
    assert slurStarts >= 1, f"Expected >= 1 emitted slur start, got {slurStarts}"
    assert floating == 0 and unclosed == 0 and orphanStops == 0, (
        f"Slur barrier violated: floating={floating}, unclosed={unclosed}, orphanStops={orphanStops}"
    )


def _assertEditorialTrackBPedals() -> None:
    peds = [
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=0.52),  # ~24 divs -> kept Track A, dropped Track B
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=2.0, endSec=3.5),
    ]
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, pedals=peds)
    pedA, _ = _buildPedalMaps(g, measureDivs=96, totalMeasures=2, divisions=24, editorialUrtext=False)
    pedB, _ = _buildPedalMaps(g, measureDivs=96, totalMeasures=2, divisions=24, editorialUrtext=True)
    cntA = sum(len(v) for m in pedA.values() for v in m.values())
    cntB = sum(len(v) for m in pedB.values() for v in m.values())
    assert cntA == 4 and cntB == 2
    assert 0 not in pedB and 1 in pedB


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

    assert _reducePedalActionsAtDiv(["start", "stop"]) == []
    assert _reducePedalActionsAtDiv(["change", "stop"]) == ["stop"]
    assert _reducePedalActionsAtDiv(["stop", "start"]) == ["change"]
    assert _reducePedalActionsAtDiv(["start", "change"]) == ["start"]
    _assertEditorialTrackBPedals()


def test_fix05_hard_timbral_ceiling_blocks_fff_in_lento_p() -> None:
    """FIX-05: Hard Timbral Ceiling Guard raises dynamics on +20dB live boost while blocking `f`/`ff`/`fff` in Lento `p`."""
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

    # Verify RMSGainCalibrator ACTUALLY raises dynamics on a non-constant +20 dB live jump (not a NO-OP!)
    sr = 44100
    t = np.linspace(0.0, 16.0, 16 * sr, endpoint=False)
    # Beats 0..9 match synY (0.04); Beats 10..15 jump +20 dB (0.40) so median offset is 0 dB & errDb = +20 dB
    liveEnv = np.where(t < 10.0, 0.04, 0.40)
    liveY = (liveEnv * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    synY = (0.04 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    g = CandidateNoteGraph(
        presetName="solo_piano", durationSec=16.0, tempoBpm=60.0, notes=notes,
        beatTimesSec=[float(k) for k in range(nBeats)],
        beatTemposBpm=[60.0] * nBeats,
        beatPlaybackDynamics=["p"] * nBeats,
    )
    gCal, rep = calibrateBeatDynamicsClosedLoopRms(g, liveY, synY, loadPreset("solo_piano"), sampleRate=sr)
    assert rep.dynamicLevelsChanged > 0, f"Calibrator was NO-OP on +20dB live step: {gCal.beatPlaybackDynamics}"
    assert any(d in ("mp", "mf") for d in gCal.beatPlaybackDynamics), (
        f"Expected dynamics raised into mp/mf under +20dB boost, got {gCal.beatPlaybackDynamics}"
    )
    assert all(d not in ("f", "ff", "fff") for d in gCal.beatPlaybackDynamics), (
        f"Hard timbral ceiling violated: {gCal.beatPlaybackDynamics}"
    )


def _buildFix11Fix12Graph() -> CandidateNoteGraph:
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.0, offsetSec=1.0, velocity=55, dynamic="p"),
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=1.0, offsetSec=1.8, velocity=55, dynamic="p"),
        NoteEvent(instrumentId="piano_rh", midiPitch=50, onsetSec=2.0, offsetSec=2.4, velocity=75, dynamic="mf"),
        NoteEvent(instrumentId="piano_rh", midiPitch=55, onsetSec=2.5, offsetSec=2.9, velocity=75, dynamic="mf"),
        NoteEvent(instrumentId="piano_rh", midiPitch=57, onsetSec=3.0, offsetSec=3.4, velocity=75, dynamic="mf"),
        NoteEvent(instrumentId="piano_rh", midiPitch=62, onsetSec=3.5, offsetSec=3.9, velocity=75, dynamic="mf"),
        NoteEvent(instrumentId="piano_rh", midiPitch=92, onsetSec=4.0, offsetSec=4.4, velocity=90, dynamic="ff"),
        NoteEvent(instrumentId="piano_rh", midiPitch=96, onsetSec=4.5, offsetSec=4.9, velocity=90, dynamic="ff"),
        NoteEvent(instrumentId="piano_rh", midiPitch=93, onsetSec=5.0, offsetSec=5.4, velocity=90, dynamic="ff"),
        NoteEvent(instrumentId="piano_rh", midiPitch=91, onsetSec=5.5, offsetSec=5.9, velocity=90, dynamic="ff"),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=6.0, offsetSec=7.5, velocity=80, dynamic="mf"),
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=8.0, offsetSec=9.5, velocity=92, dynamic="ff"),
    ]
    return CandidateNoteGraph(
        presetName="solo_piano", durationSec=10.0, tempoBpm=120.0, keyFifths=0, keyMode="minor",
        beatTimesSec=[k * 0.5 for k in range(21)],
        beatTemposBpm=[119.5, 120.2, 121.0, 118.9] * 5,
        beatPlaybackDynamics=["mf", "f", "mf", "f"] * 5,
        tempoChanges=[TempoChangeEvent(measureNumber=1, timeSec=0.0, tempoBpm=120.0, label="Lento")],
        hairpins=[
            HairpinEvent(instrumentId="piano_rh", wedgeType="crescendo", startSec=0.0, endSec=1.5, hidden=False),
            HairpinEvent(instrumentId="piano_rh", wedgeType="diminuendo", startSec=2.0, endSec=3.5, hidden=True),
        ],
        notes=notes,
    )


def _assertUrtextXmlWordsAndClefs(gExpr: CandidateNoteGraph, preset, tmp_path: Path) -> None:
    xmlA = writeMusicxmlScore(gExpr, preset, tmp_path / "rec.musicxml", editorialUrtext=False)
    xmlB = writeMusicxmlScore(gExpr, preset, tmp_path / "urt.musicxml", editorialUrtext=True)
    rootA, rootB = parseXmlRootNoNs(xmlA), parseXmlRootNoNs(xmlB)
    assert len(rootA.findall(".//dynamics[@print-object='no']")) > 0
    assert len(rootB.findall(".//dynamics[@print-object='no']")) == 0
    assert len(rootB.findall(".//wedge[@print-object='no']")) == 0
    assert len(rootB.findall(".//measure/sound[@tempo]")) == 0
    assert len(rootB.findall(".//wedge[@type='crescendo']")) >= 1

    wordsByBar = {
        m.attrib["number"]: [w.text.strip() for w in m.findall(".//direction-type/words") if w.text]
        for m in rootB.findall(".//measure")
    }
    assert "mesto" in wordsByBar.get("1", []) and "con fuoco" in wordsByBar.get("5", [])

    clefsB = [
        (m.attrib["number"], cl.findtext("sign"), cl.findtext("line"))
        for m in rootB.findall(".//measure")
        for cl in m.findall("./attributes/clef[@number='1']")
    ]
    assert ("2", "F", "4") in clefsB and ("3", "G", "2") in clefsB


def test_fix11_fix12_fix13b_rh_bass_clef_8va_dna_expr_and_editorial_urtext(tmp_path: Path) -> None:
    """FIX-11 (8va + RH Bass Clef), FIX-12 (0-BYOK piano_rh mesto/con fuoco), FIX-13b (editorialUrtext=True)."""
    preset = loadPreset("solo_piano")
    g = _buildFix11Fix12Graph()
    shifts = detectOctaveShifts(g, preset)
    assert len(shifts) == 1 and shifts[0].shiftType == "8va"
    assert shifts[0].startSec >= 3.99 and shifts[0].endSec >= 5.8
    g = g.model_copy(update={"octaveShifts": shifts})

    fps = packGraphToBarFootprints(g, preset, audio=None, sampleRate=44100, pieceId="t", styleLabel="target")
    bar1Nodes = [n for n in fps if n.measureNumber == 1]
    assert _barAcousticCharacterSymbol("chopin", bar1Nodes, tempoBpm=58.0, keyMode="minor") in {"mesto", "dolente", "lagrimoso"}

    fakeDna = SongDNAProfile(
        pieceId="t", universeDigest="0", dominantStyle="chopin",
        barDna=[
            BarDNAResult(measureNumber=1, dominantStyle="mozart", eraGroup="classical", localConfidence=0.4, recursiveConfidence=0.34, meanInternalNorm=0.2, recommendedExpression="mesto", barDnaU64=0),
            BarDNAResult(measureNumber=5, dominantStyle="chopin", eraGroup="romantic", localConfidence=0.6, recursiveConfidence=0.52, meanInternalNorm=0.2, recommendedExpression="con fuoco", barDnaU64=0),
        ],
        recommendedExpressions=[(1, "mesto"), (5, "con fuoco")],
    )
    gExpr, added = applyDnaConductorReinforcement(g, preset, fakeDna)
    assert added == 2 and all(e.instrumentId == "piano_rh" for e in gExpr.expressions)
    _assertUrtextXmlWordsAndClefs(gExpr, preset, tmp_path)
