"""Unit tests for SymbolicStylePrior (RoPE NumPy parity, Phase-2 E-H4/E-H6/E-H7 hooks, cadenza XML engraving)."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch

from engine.Config import EngineConfig, loadPreset
from engine.conductor.OrnamentPromoter import promoteHigherOrderOrnaments
from engine.coupled.CoupledGraphRunner import runCoupled12WaveGraph
from engine.export.HarmonicPitchSpeller import spellPitchSequenceViterbi
from engine.export.OrnamentXMLBuilder import emitCadenzaMeasureVoice
from engine.Schema import CandidateNoteGraph, NoteEvent, OrnamentEvent
from engine.structure.MeterTempoMap import _inferSegmentMeter
from engine.style.RationalScoreExtractor import RationalNote, RationalScore
from engine.style.StylePriorStore import (
    METER_VOCAB,
    STYLE_PRIOR_FEATURE_VERSION,
    STYLE_PRIOR_SCHEMA_VERSION,
    TPC_NUM_CLASSES,
    loadStylePriorBundle,
    saveStylePriorBundle,
)
from engine.style.SymbolicStylePrior import (
    STYLE_BAR_FEATURE_DIM,
    extractBarFeaturesFromGraph,
    extractBarFeaturesFromRationalScore,
    forwardStyleEncoderNumpy,
    inferSymbolicStylePrior,
)
from scripts.TrainStylePriorEncoder import StyleEncoderTorch


def _saveTinyStyleBundle(tmpPath: Path) -> tuple[StyleEncoderTorch, Path]:
    torch.manual_seed(11)
    model = StyleEncoderTorch(
        inputDim=STYLE_BAR_FEATURE_DIM, dModel=32, numLayers=2, numHeads=4, dFf=64, embedDim=16, dropout=0.0,
    ).eval()
    tensors = model.exportStateTensors()
    tensors["proto.means"] = np.zeros((2, 16), dtype=np.float32)
    tensors["proto.means"][1, 0] = 1.0
    tensors["proto.precisions"] = np.repeat(np.eye(16, dtype=np.float32)[None, :, :], 2, axis=0)
    tensors["ood.pca_mean"] = np.zeros((16,), dtype=np.float32)
    tensors["ood.pca_basis"] = np.eye(4, 16, dtype=np.float32)
    tensors["ood.pca_residual_var"] = np.array([1.0], dtype=np.float32)
    tensors["proto.tpc_log_probs"] = np.full((2, TPC_NUM_CLASSES), -np.log(TPC_NUM_CLASSES), dtype=np.float32)
    tensors["neutral.tpc_log_probs"] = np.full((TPC_NUM_CLASSES,), -np.log(TPC_NUM_CLASSES), dtype=np.float32)
    tensors["proto.meter_log_probs"] = np.full((2, len(METER_VOCAB)), -np.log(len(METER_VOCAB)), dtype=np.float32)
    tensors["neutral.meter_log_probs"] = np.full((len(METER_VOCAB),), -np.log(len(METER_VOCAB)), dtype=np.float32)
    wPath, _ = saveStylePriorBundle(
        tmpPath / "tiny_style.safetensors",
        tensors,
        {
            "schemaVersion": STYLE_PRIOR_SCHEMA_VERSION,
            "featureVersion": STYLE_PRIOR_FEATURE_VERSION,
            "inputDim": STYLE_BAR_FEATURE_DIM,
            "dModel": 32,
            "numLayers": 2,
            "numHeads": 4,
            "dFf": 64,
            "embedDim": 16,
            "windowBars": 4,
            "holdoutLeaks": 0,
            "prototypes": [
                {
                    "prototypeId": "p0",
                    "composer": "chopin",
                    "era": "romantic",
                    "school": "polish_french",
                    "medium": "solo_piano",
                    "priorWeight": 0.5,
                    "movementCount": 30,
                    "noteEventCount": 300000,
                },
                {
                    "prototypeId": "p1",
                    "composer": "bach",
                    "era": "baroque",
                    "school": "german",
                    "medium": "solo_piano",
                    "priorWeight": 0.5,
                    "movementCount": 30,
                    "noteEventCount": 300000,
                },
            ],
        },
    )
    return model, wPath


def test_pytorch_numpy_rope_transformer_parity(tmp_path: Path) -> None:
    model, wPath = _saveTinyStyleBundle(tmp_path)
    bundle = loadStylePriorBundle(wPath)
    rng = np.random.default_rng(19)
    x = rng.random((9, STYLE_BAR_FEATURE_DIM)).astype(np.float32)
    with torch.no_grad():
        zTorch = model(torch.from_numpy(x).unsqueeze(0), torch.tensor([0], dtype=torch.long))["zBar"].squeeze(0).numpy()
    zNumpy = forwardStyleEncoderNumpy(x, mediumIdx=0, bundle=bundle)
    assert zNumpy.shape == (9, 32)
    assert float(np.max(np.abs(zTorch - zNumpy))) < 1e-4


def test_bar_feature_parity_rational_score_vs_graph(tmp_path: Path) -> None:
    rNotes: list[RationalNote] = []
    gNotes: list[NoteEvent] = []
    pitches = (60, 64, 67, 72)
    for bar in range(1, 5):
        for beat in range(4):
            p = pitches[beat]
            absQ = Fraction((bar - 1) * 4 + beat, 1)
            rNotes.append(
                RationalNote(
                    partId="P1",
                    staff=1,
                    voice=1,
                    measureNumber=bar,
                    onsetQuarter=absQ,
                    durationQuarter=Fraction(1, 1),
                    measureOffsetQuarter=Fraction(beat, 1),
                    isGrace=False,
                    graceSlash=False,
                    isChord=False,
                    isUnpitched=False,
                    midiPitch=p,
                    step="C",
                    alter=0.0,
                    octave=4,
                    tpc=0,
                    noteType="quarter",
                    dots=0,
                    tupletActual=1,
                    tupletNormal=1,
                    tieStart=False,
                    tieStop=False,
                    slurStarts=(),
                    slurStops=(),
                    articulations=(),
                    ornaments=(),
                    technicals=(),
                    hasFermata=False,
                    arpeggiateDirection=None,
                    velocityPct=None,
                )
            )
            t0 = ((bar - 1) * 4 + beat) * 0.5
            gNotes.append(
                NoteEvent(instrumentId="piano_rh", midiPitch=p, onsetSec=t0, offsetSec=t0 + 0.5, velocity=80)
            )
    rScore = RationalScore(
        sourcePath="synthetic.musicxml",
        title="Synthetic",
        composer="Synthetic",
        parts=(),
        totalMeasures=4,
        notes=tuple(rNotes),
        keyChanges=(),
        timeChanges=(),
        clefChanges=(),
        directions=(),
        measureDurationsQuarter={("P1", b): Fraction(4, 1) for b in range(1, 5)},
        expectedMeasureDurationsQuarter={("P1", b): Fraction(4, 1) for b in range(1, 5)},
    )
    graph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=8.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        beatTimesSec=[0.5 * k for k in range(17)],
        downbeatBeatIndices=[0, 4, 8, 12],
        notes=gNotes,
    )
    fRat = extractBarFeaturesFromRationalScore(rScore)
    fGraph, nBars = extractBarFeaturesFromGraph(graph)
    assert nBars == 4
    assert fRat.shape == (4, STYLE_BAR_FEATURE_DIM)
    assert float(np.max(np.abs(fRat - fGraph))) < 1e-5

    _, wPath = _saveTinyStyleBundle(tmp_path)
    bundle = loadStylePriorBundle(wPath)
    res = inferSymbolicStylePrior(graph, loadPreset("solo_piano"), bundle)
    assert res.medium == "solo_piano"
    assert res.totalBars == 4
    assert len(res.meterLogPriors) == len(METER_VOCAB)


def test_e_h6_style_tpc_bias_shifts_enharmonic_spelling() -> None:
    # MIDI 61 in C major: C# has TPC +7, Db has TPC -5
    flatBias = {-5: 2.5, 7: -2.5}
    sharpBias = {7: 2.5, -5: -2.5}
    spFlat = spellPitchSequenceViterbi([[61]], keyFifths=0, keyMode="major", styleTpcBias=flatBias)
    spSharp = spellPitchSequenceViterbi([[61]], keyFifths=0, keyMode="major", styleTpcBias=sharpBias)
    assert spFlat[0][0] == ("D", -1, 4)
    assert spSharp[0][0] == ("C", 1, 4)


def test_e_h4_style_cadenza_bias_controls_wide_sweep_promotion() -> None:
    notes: list[NoteEvent] = []
    # Bar 1: single-hand 18-note unidirectional ascending sweep spanning 30 semitones (below legacy 25-stage cap)
    for k in range(18):
        t0 = 0.05 + k * 0.10
        notes.append(
            NoteEvent(instrumentId="piano_rh", midiPitch=52 + int(round(k * 1.75)), onsetSec=t0, offsetSec=t0 + 0.08, velocity=85)
        )
    # Bar 2: calm 4-note quarter-note accompaniment so bar 1 has a clear density surge
    for k in range(4):
        t0 = 2.0 + k * 0.5
        notes.append(
            NoteEvent(instrumentId="piano_rh", midiPitch=60 + k, onsetSec=t0, offsetSec=t0 + 0.45, velocity=75)
        )
    graph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
        downbeatBeatIndices=[0, 4],
        notes=notes,
    )
    _, ornsNoBias = promoteHigherOrderOrnaments(graph, ornamentPriorPath=None, styleCadenzaBarBiases={1: -0.5})
    _, ornsWithBias = promoteHigherOrderOrnaments(graph, ornamentPriorPath=None, styleCadenzaBarBiases={1: 0.65})
    assert not any(o.ornamentType == "cadenza_fioritura" for o in ornsNoBias)
    assert any(o.ornamentType == "cadenza_fioritura" and o.barNumber == 1 for o in ornsWithBias)


def test_e_h7_style_meter_prior_breaks_ambiguous_meter_tie() -> None:
    # Construct a beat-accent signal with equal 3-beat and 4-beat cosine periodicity so 3/4 and 4/4 compete cleanly
    nBeats = 48
    beats = [0.5 * k for k in range(nBeats)]
    kArr = np.arange(nBeats, dtype=np.float64)
    sig = np.cos(2.0 * np.pi * kArr / 3.0) + np.cos(2.0 * np.pi * kArr / 4.0)
    bassClean = np.zeros(int(beats[-1] * 100) + 100, dtype=np.float64)
    tsNum3, tsDen3, _, _ = _inferSegmentMeter(
        beats, sig, bassClean, fpsInt=100, styleMeterLogPriors={(3, 4): 5.0, (4, 4): -5.0, (6, 4): -5.0},
    )
    tsNum4, tsDen4, _, _ = _inferSegmentMeter(
        beats, sig, bassClean, fpsInt=100, styleMeterLogPriors={(4, 4): 5.0, (3, 4): -5.0, (6, 4): -5.0},
    )
    assert (tsNum3, tsDen3) == (3, 4)
    assert (tsNum4, tsDen4) == (4, 4)


def test_cadenza_xml_emits_double_beams_and_mid_cadenza_lh_treble_clef() -> None:
    pitches = [45, 49, 52, 57, 61, 64, 69, 73, 76, 81]
    notes = [
        NoteEvent(
            instrumentId="piano_lh",
            midiPitch=p,
            onsetSec=0.05 + i * 0.08,
            offsetSec=0.11 + i * 0.08,
            velocity=90,
            ornamentId="orn_cad_1_piano_lh",
        )
        for i, p in enumerate(pitches)
    ]
    orn = OrnamentEvent(
        ornamentId="orn_cad_1_piano_lh",
        ornamentType="cadenza_fioritura",
        instrumentId="piano_lh",
        voice=1,
        startSec=0.0,
        endSec=1.0,
        anchorOnsetSec=0.0,
        memberNoteIndices=tuple(range(len(notes))),
        memberPitches=tuple(pitches),
        direction="up",
        realizedNoteCount=len(notes),
        barNumber=1,
    )
    graph = CandidateNoteGraph(
        presetName="solo_piano", durationSec=1.2, tempoBpm=120.0, timeSigNum=4, timeSigDen=4, notes=notes, ornaments=[orn],
    )
    mEl = ET.Element("measure", number="1")
    endClef = emitCadenzaMeasureVoice(
        mEl, orn, graph, measureDivs=96, voice=5, staffNum=2, keyFifths=0, keyMode="minor", curClef=("F", "4"),
    )
    assert endClef == ("G", "2")
    clefs = mEl.findall("./attributes/clef")
    assert len(clefs) == 1
    assert clefs[0].get("number") == "2"
    assert clefs[0].findtext("sign") == "G" and clefs[0].findtext("line") == "2"
    beams1 = [el.text for el in mEl.findall("./note/beam[@number='1']")]
    beams2 = [el.text for el in mEl.findall("./note/beam[@number='2']")]
    assert beams1 == beams2
    # Split cleanly at index 4 (pitch 61 >= 60): segment [0..3] (begin..end) and [4..9] (begin..end)
    assert beams1.count("begin") == 2 and beams1.count("end") == 2
    assert len(beams1) == len(pitches)


def test_coupled_graph_runner_fails_loud_on_missing_style_prior(tmp_path: Path) -> None:
    dummyAudio = tmp_path / "dummy.wav"
    dummyAudio.write_bytes(b"RIFF")
    cfg = EngineConfig(preset="solo_piano", stylePriorPath=tmp_path / "missing_style.safetensors")
    with pytest.raises(FileNotFoundError, match="Style prior weights not found"):
        runCoupled12WaveGraph(dummyAudio, tmp_path / "out", cfg, exportMscz=False)
