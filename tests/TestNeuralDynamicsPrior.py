"""Tests for E-H9 Bar Dynamics, Hairpin & Transient `sfz` Dilated-TCN + MusicXML emission."""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from engine.Config import loadPreset
from engine.export.MusicXMLWriter import exportCandidateGraph
from engine.Schema import CandidateNoteGraph, HairpinEvent, NoteEvent
from engine.synthesis.NeuralDynamicsPrior import (
    DEFAULT_DYNAMICS_PRIOR_MODEL_PATH,
    WEDGE_CLASSES,
    extractBarDynamicsFeatures,
    loadNeuralDynamicsPrior,
    predictBarWedgeAndSfzProbs,
)
from tests._xml_helpers import auditMusicxmlDurationConservation


def test_dynamics_tcn_fail_loud_and_real_inference(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        loadNeuralDynamicsPrior(tmp_path / "missing_dyn.npz")
    assert loadNeuralDynamicsPrior(None) is None

    m = 12
    ranks = np.linspace(2.0, 6.0, m)
    velMed = np.linspace(55.0, 102.0, m)
    velP95 = velMed + 8.0
    velP95[6] = 124.0
    feats = extractBarDynamicsFeatures(
        ranks, velP95, velMed, np.full(m, 8.0), np.full(m, 2.0),
        np.full(m, 64.0), np.linspace(68.0, 82.0, m), np.zeros(m), np.ones(m),
    )
    assert feats.shape == (m, 14)
    assert bool(np.all(np.isfinite(feats)))

    pred = predictBarWedgeAndSfzProbs(feats, modelPath=DEFAULT_DYNAMICS_PRIOR_MODEL_PATH)
    assert pred is not None
    wProbs, sfzLlr, _ = pred
    assert wProbs.shape == (m, len(WEDGE_CLASSES))
    assert sfzLlr.shape == (m,)
    np.testing.assert_allclose(np.sum(wProbs, axis=1), 1.0, atol=1e-5)
    assert bool(np.all(np.isfinite(sfzLlr)))


def test_transient_sfz_emits_without_corrupting_baseline_dynamic_or_hidden_hairpin(tmp_path: Path) -> None:
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.48, velocity=76, dynamic="p"),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.5, offsetSec=0.98, velocity=120, dynamic="p", transientDynamic="sfz"),
        NoteEvent(instrumentId="piano_rh", midiPitch=67, onsetSec=1.0, offsetSec=1.48, velocity=78, dynamic="p"),
        NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=1.5, offsetSec=1.98, velocity=86, dynamic="mf"),
    ]
    hiddenHp = HairpinEvent(
        instrumentId="piano_rh",
        wedgeType="crescendo",
        startSec=0.0,
        endSec=1.45,
        startDynamic="p",
        endDynamic="mf",
        hidden=True,
        source="phrase",
    )
    graph = CandidateNoteGraph(presetName="solo_piano", tempoBpm=120.0, durationSec=2.0, notes=notes, hairpins=[hiddenHp])
    xmlOut = tmp_path / "sfz_and_hidden_hp.musicxml"
    exportCandidateGraph(graph, loadPreset("solo_piano"), outMusicxml=xmlOut, outMscz=None)

    audit = auditMusicxmlDurationConservation(xmlOut)
    assert audit["durErr"] == 0, f"Duration errors: {audit['errors']}"
    root = ET.parse(xmlOut).getroot()
    assert root.find(".//direction/direction-type/dynamics/sfz") is not None
    assert root.find(".//direction/direction-type/dynamics/p") is not None
    assert root.find(".//direction/direction-type/dynamics/mf") is not None
    hidWedges = [w for w in root.findall(".//direction/direction-type/wedge") if w.attrib.get("print-object") == "no"]
    assert len(hidWedges) == 2, f"Expected balanced hidden wedge start/stop, got {len(hidWedges)}"
