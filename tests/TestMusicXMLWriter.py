"""Unit tests for lean `MusicXMLWriter` (atomic write, divisions=24, XML 1.0 title sanitization, batch collisions)."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

import engine.export.MusicXMLWriter as writerMod
from engine.Config import ExportConfig, loadPreset
from engine.export.MusicXMLWriter import (
    BatchExportSpec,
    exportCandidateGraph,
    exportCandidateGraphBatch,
    writeMusicxmlScore,
)
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent
from tests._xml_helpers import parseXmlRootNoNs


def test_divisions_sanitization_atomic_write_and_all(tmp_path: Path) -> None:
    preset = loadPreset("solo_piano")
    g = CandidateNoteGraph(
        presetName="solo_piano", durationSec=2.0, tempoBpm=120.0,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.5)],
    )
    xml24 = writeMusicxmlScore(
        g, preset, tmp_path / "div24.musicxml",
        title="Bad\x00Title\x0b\x1fClean", exportCfg=ExportConfig(divisionsPerQuarter=24),
    )
    root24 = parseXmlRootNoNs(xml24)
    assert root24.findtext(".//attributes/divisions") == "24"
    assert root24.findtext("./work/work-title") == "BadTitleClean"

    for badDiv in (12, 16, 48):
        with pytest.raises(ValueError, match="divisionsPerQuarter"):
            writeMusicxmlScore(g, preset, tmp_path / f"div{badDiv}.musicxml", exportCfg=ExportConfig(divisionsPerQuarter=badDiv))

    for badLead in (float("inf"), float("nan"), -0.5):
        gBadLead = CandidateNoteGraph.model_construct(
            presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, leadInSec=badLead,
            timeSigNum=4, timeSigDen=4, keyFifths=0, keyMode="major", notes=[], quantizedSlots=[],
            beatTimesSec=[], hairpins=[], pedals=[], expressions=[], tempoChanges=[], tempoCurves=[],
            octaveShifts=[], formMarkers=[], beatTemposBpm=[], barLocalKeys={}, hallProfile=None,
        )
        with pytest.raises(ValueError, match="leadInSec"):
            writeMusicxmlScore(gBadLead, preset, tmp_path / "bad_lead.musicxml")

    xmlTarget = tmp_path / "atomic_fail.musicxml"
    with patch("engine.export.MusicXMLWriter.os.replace", side_effect=PermissionError("locked")):
        with pytest.raises(PermissionError):
            writeMusicxmlScore(g, preset, xmlTarget)
    assert not xmlTarget.exists() and list(tmp_path.glob("*.musicxml.tmp")) == []

    assert hasattr(writerMod, "__all__")
    assert all(not name.startswith("_") for name in writerMod.__all__)
    assert {"BatchExportSpec", "exportCandidateGraph", "exportCandidateGraphBatch", "writeMusicxmlScore"}.issubset(set(writerMod.__all__))


def test_batch_collision_and_guard_contracts(tmp_path: Path) -> None:
    preset = loadPreset("solo_piano")
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, notes=[])
    dupXml = tmp_path / "dup.musicxml"
    with pytest.raises(ValueError, match="collision"):
        exportCandidateGraphBatch([
            BatchExportSpec(g, preset, dupXml, tmp_path / "a.mscz"),
            BatchExportSpec(g, preset, dupXml, tmp_path / "b.mscz"),
        ])
    assert not dupXml.exists()

    with pytest.raises(ValueError, match="collision"):
        exportCandidateGraphBatch([
            BatchExportSpec(g, preset, tmp_path / "a.musicxml", tmp_path / "same.mscz"),
            BatchExportSpec(g, preset, tmp_path / "b.musicxml", tmp_path / "same.mscz"),
        ])

    with pytest.raises(ValueError, match="lockedTotalMeasures"):
        writeMusicxmlScore(g, preset, tmp_path / "bad_lock.musicxml", lockedTotalMeasures=0)

    emptyPreset = InstrumentationPreset.model_construct(name="empty", description="empty", instruments=[])
    with pytest.raises(ValueError, match="instrument"):
        writeMusicxmlScore(g, emptyPreset, tmp_path / "empty_preset.musicxml")

    xmlOut, msczOut = exportCandidateGraph(g, preset, tmp_path / "solo_ok.musicxml", outMscz=None)
    assert xmlOut.exists() and msczOut is None


def _hasG4Voice2Tie(measure, tieType: str) -> bool:
    for n in measure.findall("note"):
        p = n.find("pitch")
        if p is None or n.findtext("voice") != "2":
            continue
        alterVal = int(round(float((p.findtext("alter") or "0").strip())))
        if p.findtext("step") == "G" and alterVal == 0 and p.findtext("octave") == "4":
            if any(t.attrib.get("type") == tieType for t in n.findall("tie")):
                return True
    return False


def test_musicxml_measure_durations_invariant(tmp_path, duet_preset) -> None:
    """Every measure in every voice must sum strictly to beats_per_measure * divisions, with intact cross-bar ties."""
    from tests._xml_helpers import auditMusicxmlDurationConservation, parseXmlRootNoNs

    beat = 60.0 / 90.0
    notes = [
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=0 * beat, offsetSec=2 * beat, velocity=85, confidence=1.0),
        NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=2 * beat, offsetSec=4 * beat, velocity=85, confidence=1.0),
        NoteEvent(instrumentId="violin", midiPitch=81, onsetSec=4 * beat, offsetSec=6 * beat, velocity=85, confidence=1.0),
        NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=6 * beat, offsetSec=8 * beat, velocity=85, confidence=1.0),
        NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0 * beat, offsetSec=4 * beat, velocity=85, confidence=1.0),
        NoteEvent(instrumentId="cello", midiPitch=41, onsetSec=4 * beat, offsetSec=8 * beat, velocity=85, confidence=1.0),
        NoteEvent(instrumentId="violin", midiPitch=67, onsetSec=3.5 * beat, offsetSec=5.0 * beat, velocity=75, confidence=0.9, voice=2),
    ]
    graph = CandidateNoteGraph(
        presetName=duet_preset.name, durationSec=8 * beat, tempoBpm=90.0,
        timeSigNum=4, timeSigDen=4, keyFifths=0, keyMode="major",
        notes=notes, notesPerInstrument={"violin": 5, "cello": 2},
    )
    xmlPath = writeMusicxmlScore(graph, duet_preset, tmp_path / "gt.musicxml")
    root = parseXmlRootNoNs(xmlPath)
    assert root.attrib["version"] == "4.0"

    audit = auditMusicxmlDurationConservation(xmlPath)
    assert audit["durErr"] == 0, f"MusicXML duration conservation errors: {audit['errors']}"

    vlnPart = root.find("part[@id='P1']")
    assert vlnPart is not None
    m1 = vlnPart.find("measure[@number='1']")
    m2 = vlnPart.find("measure[@number='2']")
    assert m1 is not None and m2 is not None
    assert _hasG4Voice2Tie(m1, "start")
    assert _hasG4Voice2Tie(m2, "stop")
