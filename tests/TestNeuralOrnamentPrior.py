"""Tests for upgraded 6-class E-H4 Ornament TCN (trill, mordent, turn, tremolo) + MusicXML collapse."""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from engine.conductor.NeuralOrnamentPrior import (
    DEFAULT_ORNAMENT_PRIOR_MODEL_PATH,
    loadNeuralOrnamentPrior,
    predictOrnamentPosteriors,
)
from engine.conductor.OrnamentPromoter import promoteHigherOrderOrnaments
from engine.conductor.RhythmQuantizer import quantizeGraphDp
from engine.Config import loadPreset
from engine.export.MusicXMLWriter import exportCandidateGraph
from engine.Schema import CandidateNoteGraph, NoteEvent, OrnamentEvent
from tests._xml_helpers import auditMusicxmlDurationConservation


def test_ornament_tcn_v2_6class_loads_and_predicts_finite(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        loadNeuralOrnamentPrior(tmp_path / "missing_orn.npz")
    notes = [
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=72 if i % 2 == 0 else 74,
            onsetSec=round(i * 0.06, 4),
            offsetSec=round(i * 0.06 + 0.055, 4),
            velocity=82,
        )
        for i in range(10)
    ]
    stages = [[i] for i in range(len(notes))]
    probs = predictOrnamentPosteriors(notes, stages, [0.0, 0.5, 1.0], [(1, 0.0, 2.0)], 0.5, modelPath=DEFAULT_ORNAMENT_PRIOR_MODEL_PATH)
    assert probs is not None
    assert probs.shape == (len(notes), 6)
    np.testing.assert_allclose(np.sum(probs, axis=1), 1.0, atol=1e-5)


def test_trill_detection_collapse_and_xml_emission(tmp_path: Path) -> None:
    # Realized 8-note fast D5-E5 trill over beats 1-2 followed by steady quarter notes
    notes = [
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=74 if i % 2 == 0 else 76,
            onsetSec=round(i * 0.065, 4),
            offsetSec=round(i * 0.065 + 0.06, 4),
            velocity=84,
        )
        for i in range(8)
    ] + [
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=1.0, offsetSec=1.48, velocity=82),
        NoteEvent(instrumentId="piano_rh", midiPitch=69, onsetSec=1.5, offsetSec=1.98, velocity=82),
    ]
    graph = CandidateNoteGraph(presetName="solo_piano", tempoBpm=120.0, durationSec=2.0, notes=notes)
    promoted, orns = promoteHigherOrderOrnaments(graph, barBounds=[(1, 0.0, 2.0)], preset=loadPreset("solo_piano"))
    trills = [o for o in orns if o.ornamentType == "trill"]
    assert len(trills) == 1, f"Expected 1 trill ornament, got {[o.ornamentType for o in orns]}"

    qGraph, _ = quantizeGraphDp(promoted)
    trillSlots = [s for s in qGraph.quantizedSlots if s.noteOrnament == "trill"]
    assert len(trillSlots) == 1

    xmlOut = tmp_path / "trill_score.musicxml"
    exportCandidateGraph(qGraph, loadPreset("solo_piano"), outMusicxml=xmlOut, outMscz=None)
    audit = auditMusicxmlDurationConservation(xmlOut)
    assert audit["durErr"] == 0, f"Duration errors: {audit['errors']}"
    root = ET.parse(xmlOut).getroot()
    assert root.find(".//notations/ornaments/trill-mark") is not None


def test_mordent_turn_and_tremolo_collapse_to_valid_musicxml(tmp_path: Path) -> None:
    notes = [
        # Inverted mordent on C5 (beat 1)
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.00, offsetSec=0.05, velocity=80, ornamentId="orn_m1"),
        NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=0.05, offsetSec=0.10, velocity=80, ornamentId="orn_m1"),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.10, offsetSec=0.48, velocity=84, ornamentId="orn_m1"),
        # Turn on D5 (beat 2)
        NoteEvent(instrumentId="piano_rh", midiPitch=76, onsetSec=0.50, offsetSec=0.55, velocity=80, ornamentId="orn_t1"),
        NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=0.55, offsetSec=0.60, velocity=80, ornamentId="orn_t1"),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.60, offsetSec=0.65, velocity=80, ornamentId="orn_t1"),
        NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=0.65, offsetSec=0.98, velocity=84, ornamentId="orn_t1"),
        # Tremolo single on G5 (beats 3-4)
        NoteEvent(instrumentId="piano_rh", midiPitch=79, onsetSec=1.00, offsetSec=1.98, velocity=88, ornamentId="orn_tr1"),
    ]
    orns = [
        OrnamentEvent(ornamentId="orn_m1", ornamentType="inverted_mordent", instrumentId="piano_rh", startSec=0.0, endSec=0.48, anchorOnsetSec=0.0, auxPitch=72, realizedNoteCount=3, barNumber=1),
        OrnamentEvent(ornamentId="orn_t1", ornamentType="turn", instrumentId="piano_rh", startSec=0.5, endSec=0.98, anchorOnsetSec=0.5, auxPitch=74, realizedNoteCount=4, barNumber=1),
        OrnamentEvent(ornamentId="orn_tr1", ornamentType="tremolo_single", instrumentId="piano_rh", startSec=1.0, endSec=1.98, anchorOnsetSec=1.0, auxPitch=79, realizedNoteCount=6, barNumber=1),
    ]
    graph = CandidateNoteGraph(presetName="solo_piano", tempoBpm=120.0, durationSec=2.0, notes=notes, ornaments=orns)
    qGraph, _ = quantizeGraphDp(graph)
    xmlOut = tmp_path / "mordent_turn_tremolo.musicxml"
    exportCandidateGraph(qGraph, loadPreset("solo_piano"), outMusicxml=xmlOut, outMscz=None)

    audit = auditMusicxmlDurationConservation(xmlOut)
    assert audit["durErr"] == 0, f"Duration errors: {audit['errors']}"
    root = ET.parse(xmlOut).getroot()
    assert root.find(".//notations/ornaments/inverted-mordent") is not None
    assert root.find(".//notations/ornaments/turn") is not None
    assert root.find(".//notations/ornaments/tremolo") is not None
