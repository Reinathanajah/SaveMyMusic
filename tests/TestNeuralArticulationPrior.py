"""Tests for E-H8 Articulation, Marcato (`strong_accent`), and Phrase-Slur TCN + MusicXML emission."""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from engine.Config import loadPreset
from engine.export.MusicXMLWriter import exportCandidateGraph
from engine.export.NoteXMLBuilder import _appendNoteElement
from engine.Schema import CandidateNoteGraph, NoteEvent
from engine.synthesis.ArticulationFSM import applyArticulationFsm
from engine.synthesis.NeuralArticulationPrior import (
    ART_CLASSES,
    DEFAULT_ARTICULATION_PRIOR_MODEL_PATH,
    SLUR_CLASSES,
    extractClusterArticulationFeatures,
    loadNeuralArticulationPrior,
    predictArticulationAndSlurProbs,
)
from tests._xml_helpers import auditMusicxmlDurationConservation


def test_articulation_tcn_fail_loud_and_real_inference(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        loadNeuralArticulationPrior(tmp_path / "missing_art.npz")
    assert loadNeuralArticulationPrior(None) is None

    n = 16
    on = np.arange(n, dtype=np.float64) * 0.25
    durs = np.full(n, 0.22, dtype=np.float64)
    pitches = np.array([60 + (i % 8) for i in range(n)], dtype=np.float64)
    vels = np.full(n, 82.0, dtype=np.float64)
    vels[8] = 122.0
    cards = np.ones(n, dtype=np.float64)
    sus = np.zeros(n, dtype=np.float64)
    bp = (on / 0.5) % 1.0
    spbs = np.full(n, 0.5, dtype=np.float64)

    feats = extractClusterArticulationFeatures(on, durs, pitches, vels, cards, sus, bp, spbs)
    assert feats.shape == (n, 20)
    assert bool(np.all(np.isfinite(feats)))

    pred = predictArticulationAndSlurProbs(feats, modelPath=DEFAULT_ARTICULATION_PRIOR_MODEL_PATH)
    assert pred is not None
    artP, slurP, _ = pred
    assert artP.shape == (n, len(ART_CLASSES))
    assert slurP.shape == (n, len(SLUR_CLASSES))
    np.testing.assert_allclose(np.sum(artP, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.sum(slurP, axis=1), 1.0, atol=1e-5)


def test_strong_accent_and_phrase_slur_boundary_xml_emission(tmp_path: Path) -> None:
    mEl = ET.Element("measure", number="1")
    _appendNoteElement(mEl, midiPitch=64, divs=24, nType="quarter", dots=0, voice=1, articulation="strong_accent")
    assert mEl.find(".//notations/articulations/strong-accent") is not None

    # Two back-to-back 2-note slurred phrases with an accent INSIDE phrase 1 and NO rest gap between phrases
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.48, velocity=80, articulation="accent", slurAction="start"),
        NoteEvent(instrumentId="piano_rh", midiPitch=62, onsetSec=0.5, offsetSec=0.98, velocity=80, articulation="none", slurAction="stop"),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=1.0, offsetSec=1.48, velocity=115, articulation="strong_accent", slurAction="start"),
        NoteEvent(instrumentId="piano_rh", midiPitch=65, onsetSec=1.5, offsetSec=1.98, velocity=80, articulation="none", slurAction="stop"),
    ]
    graph = CandidateNoteGraph(presetName="solo_piano", tempoBpm=120.0, durationSec=2.0, notes=notes)
    xmlOut = tmp_path / "phrase_slurs.musicxml"
    exportCandidateGraph(graph, loadPreset("solo_piano"), outMusicxml=xmlOut, outMscz=None)

    audit = auditMusicxmlDurationConservation(xmlOut)
    assert audit["durErr"] == 0, f"Duration errors: {audit['errors']}"
    root = ET.parse(xmlOut).getroot()
    slurs = [s.attrib.get("type") for s in root.findall(".//notations/slur")]
    assert slurs == ["start", "stop", "start", "stop"], f"Expected 2 balanced phrase slurs, got {slurs}"
    assert root.find(".//notations/articulations/accent") is not None
    assert root.find(".//notations/articulations/strong-accent") is not None


def test_articulation_fsm_runs_with_neural_head_on_concert_phrase() -> None:
    notes = [
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=60 + (i % 7),
            onsetSec=round(i * 0.25, 4),
            offsetSec=round(i * 0.25 + (0.08 if i < 4 else 0.24), 4),
            velocity=118 if i == 8 else 78,
        )
        for i in range(16)
    ]
    out = applyArticulationFsm(notes, tempoBpm=120.0, preset=loadPreset("solo_piano"))
    assert len(out) == len(notes)
    assert any(n.articulation in ("accent", "strong_accent") for n in out)
    assert any(n.articulation in ("staccato", "staccatissimo") for n in out[:4])
