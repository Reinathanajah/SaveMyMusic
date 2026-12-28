from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest
import soundfile as sf
import torch

from engine.Config import SynthesisConfig, loadPreset
from engine.conductor.ChordClusterMerger import _localMedianIoiSec, _shouldMergeIntoChord
from engine.conductor.ExcitationCurve import computeDeconfoundedExcitationCurve
from engine.conductor.GlobalController import _beatHasRawNoteMask
from engine.conductor.GridGateRules import _isCompactSextupletCell, _isGenuine32ndBeat
from engine.conductor.PopulisConsensus import _inferGridFromDensity
from engine.conductor.VoiceSlotCleaner import _canBridgeMicroGap
from engine.conductor.VoiceSlotFillHelpers import _applyGouldBeatUnitStaccatoPass
from engine.export.EngravingLayoutPass import (
    _beatExtremeLedgerClefSwitch,
    _beatNeedsClefSwitch,
    _rawLhClefTarget,
    computeSecondaryActiveDivs,
    isRestCoveredBySecondary,
    resolveTokenTupletStyle,
)
from engine.export.ExportDirectionMaps import _buildOctaveShiftMap, _dedupUnaCordaSpans
from engine.export.HarmonicPitchSpeller import spellPitchSequenceViterbi
from engine.export.MscxLayoutPatcher import patchMsczLayoutStyle
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.export.WedgeDirectionPlanner import _contradictsExprWords, _selectNonOverlappingWedges
from engine.Schema import (
    CandidateNoteGraph,
    HairpinEvent,
    NoteEvent,
    OctaveShiftEvent,
    PedalEvent,
    QuantizedSlot,
    TempoChangeEvent,
)
from engine.spectral.AcousticBleedAndEchoSanitizer import _shouldMergeSamePitchNote
from engine.structure.ClosingCadenceAligner import detectBassReentryPhaseResets
from engine.structure.FormAnalyzer import detectOctaveShifts
from engine.structure.MeterTempoMap import _alignMeterAndDownbeats
from engine.synthesis.ArticulationFSM import _extractStreamSlurGroups
from scripts import train_transkun_adapter as trainer


def _n(inst: str, pitch: int, t0: float, t1: float, vel: int = 84, art: str = "none", voice: int = 1) -> NoteEvent:
    return NoteEvent(
        instrumentId=inst, midiPitch=pitch, onsetSec=t0, offsetSec=t1, velocity=vel, articulation=art, voice=voice
    )


def test_blok1_t5b_trainer_kl_anchor_frozen_heads_xml_loader_and_s0_calibration(tmp_path: Path) -> None:
    """[Blok 1 | T5B-1..4] KL anchor, frozen heads default, extendSustainPedal=False, MusicXML loader, & real S0 calibration."""
    args = trainer.buildArgParser().parse_args([])
    assert args.kl_weight > 0.0 and args.unfreeze_heads is False

    piano = loadPreset("solo_piano")
    xmlGraph = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=2.5,
        tempoBpm=120.0,
        quantizedSlots=[
            QuantizedSlot(instrumentId="piano_rh", midiPitch=60, startDiv=0, endDiv=24, velocity=84, voice=1),
            QuantizedSlot(instrumentId="piano_rh", midiPitch=64, startDiv=24, endDiv=48, velocity=86, voice=1),
            QuantizedSlot(instrumentId="piano_lh", midiPitch=48, startDiv=0, endDiv=48, velocity=80, voice=1),
        ],
    )
    xmlPath = writeMusicxmlScore(xmlGraph, piano, tmp_path / "syn_etude.musicxml")
    wavPath = tmp_path / "syn_etude.wav"
    audio, notesRef = trainer.synthesizeSmokeClip(2.5, 44100, [(0.0, 0.5, 60, 84), (0.5, 1.0, 64, 86), (0.0, 1.0, 48, 80)])
    sf.write(str(wavPath), audio, 44100, subtype="PCM_16")
    gtJsonPath = tmp_path / "syn_etude_gt.json"
    gtJsonPath.write_text(json.dumps({"score_path": str(xmlPath)}), encoding="utf-8")

    pairs = trainer.collectSyntheticPairedEntries(tmp_path)
    assert len(pairs) == 1 and pairs[0].audioPath == wavPath and pairs[0].midiPath == xmlPath
    loadedNotes = trainer._loadCachedMidiNotes(pairs[0], {})
    assert len(loadedNotes) == 3 and {n.pitch for n in loadedNotes} == {48, 60, 64}

    cachedModel, sr = trainer._loadTranskunModel(device="cpu")
    baseModel = copy.deepcopy(cachedModel)
    baseRefSnap = trainer.snapshotBaseReferenceWeights(baseModel)
    trainer.attachTranskunTrainableAdapter(
        baseModel, loraRank=4, loraAlpha=8.0, loraLayerIndices=(4, 5),
        trainScorer=args.unfreeze_heads, trainVelocity=args.unfreeze_heads,
    )
    assert all(not p.requires_grad for p in baseModel.scorer.parameters())
    assert all(not p.requires_grad for p in baseModel.velocityPredictor.parameters())
    baseModel.eval()

    xClean = torch.from_numpy(audio[: int(2.0 * sr)]).unsqueeze(0).unsqueeze(-1)
    klZero = trainer._computeSingleDpForwardKlAnchor(baseModel, xClean, useBf16=False, baseRefSnap=baseRefSnap)
    assert math.isfinite(float(klZero.item())) and abs(float(klZero.item())) <= 1e-4

    with torch.no_grad():
        baseModel.backbone.upConv1dSkip.weight.add_(2.5)
    klUpDrift = trainer._computeSingleDpForwardKlAnchor(baseModel, xClean, useBf16=False, baseRefSnap=baseRefSnap)
    assert math.isfinite(float(klUpDrift.item())) and float(klUpDrift.item()) > 1e-4

    with torch.no_grad():
        baseModel.backbone.downConvSkip.weight.add_(0.05)
    klPert = trainer._computeSingleDpForwardKlAnchor(baseModel, xClean, useBf16=False, baseRefSnap=baseRefSnap)
    assert math.isfinite(float(klPert.item())) and float(klPert.item()) > 1e-4

    bestPath = tmp_path / "best.safetensors"
    trainer.save_file(trainer.extractTranskunAdapterStateDict(baseModel), str(bestPath))
    origUpSum = float(baseModel.backbone.upConv1dSkip.weight.abs().sum().item())
    with torch.no_grad():
        baseModel.backbone.downConvSkip.weight.zero_()
        baseModel.backbone.upConv1dSkip.weight.zero_()
    assert trainer._restoreBestTrainableAdapter(baseModel, bestPath) is True
    assert float(baseModel.backbone.downConvSkip.weight.abs().sum().item()) > 0.0
    assert float(baseModel.backbone.upConv1dSkip.weight.abs().sum().item()) == pytest.approx(origUpSum, rel=1e-5)

    s0Temp, s0Bias = trainer._calibrateS0OnValidation(
        baseModel, pairs, clipSec=2.0, sr=sr, device="cpu", midiCache={}, durCache={},
    )
    assert math.isfinite(s0Temp) and math.isfinite(s0Bias)
    assert 0.35 <= s0Temp <= 4.5 and -4.0 <= s0Bias <= 4.0


def test_blok2_rc01_extreme_8vb_2note_8va_and_barline_peak_preservation() -> None:
    """[RC-01] Single-attack A0-A1/Eb1 (<=27, 5+ ledgers) 8vb, 2-note F#7-A7 8va, and Beat-1 8va peak never snapped away."""
    piano = loadPreset("solo_piano")
    bts = [k * 0.5 for k in range(16)]
    notes = [
        _n("piano_lh", 48, 0.0, 0.45),
        _n("piano_lh", 21, 0.5, 0.95),
        _n("piano_lh", 33, 0.5, 0.95),
        _n("piano_lh", 50, 1.0, 1.45),
        _n("piano_rh", 64, 0.0, 0.45),
        _n("piano_rh", 102, 2.0, 2.22),
        _n("piano_rh", 105, 2.25, 2.45),
        _n("piano_rh", 64, 2.5, 2.95),
    ]
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=8.0, tempoBpm=120.0, beatTimesSec=bts, notes=notes)
    shifts = detectOctaveShifts(g, piano)
    assert any(s.instrumentId == "piano_lh" and s.shiftType == "8vb" for s in shifts), f"Missing A0-A1 8vb: {shifts}"
    assert any(s.instrumentId == "piano_rh" and s.shiftType == "8va" for s in shifts), f"Missing 2-note F#7-A7 8va: {shifts}"

    buckets = {
        ("piano_lh", 1, 0): [(0, 24, 48), (24, 48, 21), (24, 48, 33), (48, 72, 50), (72, 96, 52)],
        ("piano_rh", 1, 1): [(0, 12, 102), (12, 24, 105), (24, 48, 64), (48, 96, 62)],
    }
    gMap = g.model_copy(
        update={
            "octaveShifts": [
                OctaveShiftEvent(instrumentId="piano_lh", shiftType="8vb", startSec=0.5, endSec=1.0),
                OctaveShiftEvent(instrumentId="piano_rh", shiftType="8va", startSec=2.0, endSec=2.5),
            ]
        }
    )
    octMap = _buildOctaveShiftMap(gMap, {"piano_rh", "piano_lh"}, measureDivs=96, totalMeasures=4, divisions=24, buckets=buckets)
    assert "up" in octMap.get(("piano_lh", 0), {}).get(24, []), f"1-beat A0-A1 8vb dropped in planner: {octMap}"
    assert "down" in octMap.get(("piano_rh", 1), {}).get(0, []), f"2-note F#7-A7 8va dropped in planner: {octMap}"

    notesBarPeak = [
        _n("piano_rh", 86, 1.0, 1.24),
        _n("piano_rh", 88, 1.25, 1.49),
        _n("piano_rh", 89, 1.5, 1.95),
        _n("piano_rh", 93, 2.0, 2.45),
        _n("piano_rh", 64, 2.5, 2.95),
    ]
    gPeak = CandidateNoteGraph(presetName="solo_piano", durationSec=6.0, tempoBpm=120.0, beatTimesSec=bts, notes=notesBarPeak)
    shPeak = detectOctaveShifts(gPeak, piano)
    assert any(s.shiftType == "8va" and s.endSec >= 2.10 for s in shPeak), f"8va snapped off Beat-1 peak: {shPeak}"


def test_blok2_rc02_rc03_rc11_una_eof_wedges_hasnotes_and_treble_cap(tmp_path: Path) -> None:
    """[RC-02, RC-03, RC-11] EOF tre corde inside final bar, unanchored opposite wedge blocked, hasNotes mask, & treble cap."""
    bucketsUna = {
        ("piano_lh", 1, 1): [
            (0, 48, 48, False, False, "mf", "none", 80, False),
            (48, 72, 52, False, False, "mf", "none", 80, False),
        ]
    }
    uMap = _dedupUnaCordaSpans([(0, 192)], measureDivs=96, totalMeasures=2, buckets=bucketsUna, divisions=24, staffIds=("piano_lh",))
    finalEvts = uMap.get(1, {})
    assert any("tre corde" in v for d, v in finalEvts.items() if d < 96), f"EOF tre corde landed at/past barline: {uMap}"
    assert all(d < 96 for d in finalEvts), f"EOF tre corde emitted at measureDivs=96: {uMap}"

    assert _contradictsExprWords("piano_rh", 0, 96, "crescendo", 96, {("piano_rh", 0): ["cresc."]}, isHid=False) is True
    assert _contradictsExprWords("piano_rh", 0, 96, "crescendo", 96, {("piano_rh", 0): ["cresc."]}, isHid=True) is False
    selUnanchored = _selectNonOverlappingWedges(
        [(0, 48, "diminuendo", True), (48, 96, "crescendo", False)], minSpan=24, anchorDivs=set(),
    )
    assert len(selUnanchored) == 1, f"Unanchored opposite wedge abutment was allowed: {selUnanchored}"
    selAnchored = _selectNonOverlappingWedges(
        [(0, 48, "diminuendo", True), (48, 96, "crescendo", False)], minSpan=24, anchorDivs={48},
    )
    assert len(selAnchored) == 2, f"Anchored Messa di Voce abutment was wrongly blocked: {selAnchored}"

    hasMask = _beatHasRawNoteMask(
        [_n("piano_rh", 72, 0.05, 0.45)], [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0)]
    )
    assert list(hasMask) == [True, False, False, False]

    notesHi = [_n("piano_rh", 104, 0.0, 0.12, vel=55), _n("piano_rh", 106, 0.5, 0.62, vel=55)]
    beatSpans = [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0)]
    rmsDb = np.array([-34.0, -34.0, -40.0, -40.0], dtype=np.float64)
    lDyn, nPhys, _ = computeDeconfoundedExcitationCurve(notesHi, [], beatSpans, rmsDb, breakBeats=set())
    assert float(lDyn[0] - rmsDb[0]) <= 3.9, f"Sparse high-treble onset spiked +dB: {lDyn[0] - rmsDb[0]:.2f} dB (nPhys={nPhys[0]:.3f})"

    mscz = tmp_path / "style.mscz"
    with zipfile.ZipFile(mscz, "w") as zout:
        zout.writestr("score_style.mss", "<museScore><Style></Style></museScore>")
        zout.writestr("score.mscx", "<museScore><Score></Score></museScore>")
    assert patchMsczLayoutStyle(mscz) is True
    with zipfile.ZipFile(mscz, "r") as zin:
        mss = ET.fromstring(zin.read("score_style.mss"))
    assert mss.findtext(".//hairpinMinDistance") == "0.8" and mss.findtext(".//dynamicsMinDistance") == "0.8"


def test_blok2_rc04_rc10_staccato_slur_tuplet_numeral_and_v1_rest_hide(tmp_path: Path) -> None:
    """[RC-04, RC-10] No slur+staccato split, mixed tuplet keeps numeral, and covered V1 rest is hidden."""
    slurNotes = [
        _n("piano_rh", 64, 0.00, 0.24, art="legato"),
        _n("piano_rh", 67, 0.25, 0.49, art="legato"),
        _n("piano_rh", 69, 0.50, 0.62, art="staccato"),
    ]
    groups = _extractStreamSlurGroups(slurNotes, 0.05)
    assert all(2 not in g for g in groups), f"Slur extended onto staccato note: {groups}"

    mixedPlan = [
        (False, 0, 4, "16th", 0, True, "16th", None, [], [], [(72,)]),
        (False, 4, 8, "eighth", 0, True, "16th", None, [], [], [(74,)]),
        (False, 12, 4, "16th", 0, True, "16th", None, [], [], [(76,)]),
        (False, 16, 8, "eighth", 0, True, "16th", None, [], [], [(77,)]),
    ]
    marks = ["start", None, None, "stop"]
    simState: list[object] = [(6, 4), 10]
    _, showNum = resolveTokenTupletStyle(
        1, 24, set(), simState, False, True, "start", 0, [(1, "begin")], 6, 4,
        plan=mixedPlan, tokIdx=0, tupletMarks=marks,
    )
    assert showNum is None, f"Mixed-duration tuplet hid its numeral: showNum={showNum!r}"

    piano = loadPreset("solo_piano")
    gPoly = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=2.0,
        tempoBpm=120.0,
        quantizedSlots=[
            QuantizedSlot(instrumentId="piano_rh", midiPitch=72, startDiv=0, endDiv=48, articulation="legato", voice=1),
            QuantizedSlot(instrumentId="piano_rh", midiPitch=72, startDiv=48, endDiv=96, articulation="legato", voice=1),
            QuantizedSlot(instrumentId="piano_rh", midiPitch=76, startDiv=48, endDiv=96, articulation="staccato", voice=1),
            QuantizedSlot(instrumentId="piano_lh", midiPitch=45, startDiv=0, endDiv=96, voice=2),
            QuantizedSlot(instrumentId="piano_lh", midiPitch=52, startDiv=24, endDiv=48, voice=1),
            QuantizedSlot(instrumentId="piano_lh", midiPitch=55, startDiv=48, endDiv=96, voice=1),
        ],
    )
    xmlPath = writeMusicxmlScore(gPoly, piano, tmp_path / "rc04_rc10.musicxml")
    root = ET.parse(xmlPath).getroot()
    for noteEl in root.findall(".//note"):
        hasStacc = noteEl.find("./notations/articulations/staccato") is not None
        hasSlurStart = any(s.attrib.get("type") == "start" for s in noteEl.findall("./notations/slur"))
        assert not (hasStacc and hasSlurStart), "Chord emitted BOTH staccato and slur start"
    v1LhRests = [
        nEl for nEl in root.findall(".//measure[@number='1']/note")
        if nEl.find("rest") is not None and nEl.findtext("voice") == "5"
    ]
    assert v1LhRests and all(r.attrib.get("print-object") == "no" for r in v1LhRests), (
        f"Orphan V1 rest over V2 bass remained visible: {[ET.tostring(r, 'unicode') for r in v1LhRests]}"
    )
    assert isRestCoveredBySecondary(0, 24, computeSecondaryActiveDivs([[(0, 96, 45, False, False, "mf", "none", 80, False)]], 96))

    gLegChord = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=2.0,
        tempoBpm=120.0,
        quantizedSlots=[
            QuantizedSlot(instrumentId="piano_rh", midiPitch=60, startDiv=0, endDiv=48, articulation="legato", voice=1),
            QuantizedSlot(instrumentId="piano_rh", midiPitch=64, startDiv=0, endDiv=48, articulation="accent", voice=1),
            QuantizedSlot(instrumentId="piano_rh", midiPitch=62, startDiv=48, endDiv=96, articulation="none", voice=1),
            QuantizedSlot(instrumentId="piano_rh", midiPitch=65, startDiv=48, endDiv=96, articulation="none", voice=1),
        ],
    )
    legXml = writeMusicxmlScore(gLegChord, piano, tmp_path / "rc04_legato_chord.musicxml")
    legRoot = ET.parse(legXml).getroot()
    assert legRoot.find(".//notations/slur[@type='start']") is not None, "Multi-note legato/accent chord dropped slur start!"
    assert legRoot.find(".//notations/slur[@type='stop']") is not None, "Multi-note legato/accent chord dropped slur stop!"


def test_blok2_rc05_rc06_rc07_rc08_rhythm_cadenza_aliasing_microrest_and_speller() -> None:
    """[RC-05..08] Bass-reentry reset, 6/8 alternating 32nds, 226 BPM Populis guard, offbeat Gould, & no spurious F##5."""
    bts = [k * 0.45 for k in range(32)]
    envDeep = np.zeros(int(bts[-1] * 100) + 100, dtype=np.float64)
    for k in list(range(0, 10, 2)) + list(range(19, 32, 2)):
        idx = int(round(bts[k] * 100))
        envDeep[max(0, idx - 2) : idx + 3] = 1.0
    resets = detectBassReentryPhaseResets(bts, envDeep, fps=100)
    assert resets == [19], f"Bass re-entry after solo cadenza missed: {resets}"
    tsNum, tsDen, dbs = _alignMeterAndDownbeats(bts, envDeep, np.zeros(44100 * 16, dtype=np.float32), 44100, resets, fps=100)
    assert (tsNum, tsDen) == (2, 4) and 19 in dbs, f"Post-cadenza downbeat phase failed to reset onto beat 19: {dbs}"

    att8 = [k / 8.0 + 0.005 for k in range(8)]
    assert _isGenuine32ndBeat(1, 8, 0.132, [6, 8, 6, 6], [0.46] * 4, 0.46, True, attacks=att8) is True
    assert _isCompactSextupletCell([0.0, 0.16, 0.33]) is False

    assert _inferGridFromDensity(3.8, ioisSec=[0.0464] * 8, tempoBpm=226.0) == "1/16"
    assert _inferGridFromDensity(5.5, ioisSec=[0.0464] * 12, tempoBpm=226.0) == "1/24"
    assert _shouldMergeSamePitchNote(
        72, _n("piano_rh", 72, 0.0, 0.12, 85), _n("piano_rh", 72, 0.15, 0.25, 78),
        np.zeros(44100, dtype=np.float32), 44100, [], spb=60.0 / 226.0,
    ) is False

    raw2 = [
        (0.000, 0.20, _n("piano_rh", 72, 0.000, 0.20), 0, 6, "1/16"),
        (0.066, 0.26, _n("piano_rh", 74, 0.066, 0.26), 6, 12, "1/16"),
        (0.132, 0.33, _n("piano_rh", 76, 0.132, 0.33), 12, 18, "1/16"),
    ]
    assert _localMedianIoiSec(raw2, 0) is not None
    curChord = [
        (0.000, 0.20, _n("piano_rh", 69, 0.000, 0.20), 0, 12, "1/16"),
        (0.000, 0.20, _n("piano_rh", 73, 0.000, 0.20), 0, 12, "1/16"),
    ]
    assert _shouldMergeIntoChord(curChord, (0.023, 0.22, _n("piano_rh", 74, 0.023, 0.22), 0, 12, "1/16")) is False

    assert _canBridgeMicroGap(12, 18, 6, 12, 6, 8.0, False, False, False, sDiv=6) is True
    offSlots = [
        (QuantizedSlot(instrumentId="piano_rh", midiPitch=64, startDiv=6, endDiv=12, gridName="1/16", voice=1), 0.125),
        (QuantizedSlot(instrumentId="piano_rh", midiPitch=67, startDiv=18, endDiv=24, gridName="1/16", voice=1), 0.375),
    ]
    cleanedOff = _applyGouldBeatUnitStaccatoPass(offSlots, measureDivs=96, maxTotalDivs=96)
    assert cleanedOff[0][0].endDiv == 18 and cleanedOff[0][0].articulation == "staccato"

    assert _rawLhClefTarget(("F", "4"), [56, 64, 68]) == ("G", "2")
    assert _beatNeedsClefSwitch([62, 66, 68], ("F", "4")) == ("G", "2")
    assert _beatExtremeLedgerClefSwitch([70], ("F", "4")) == ("G", "2")
    dnaRom = SimpleNamespace(alphaBar=0.45, styleAffinities={"romantic": 0.85, "classical": 0.15})
    spVol = spellPitchSequenceViterbi([[80], [79], [76]], keyFifths=3, keyMode="major", softDnaSummary=dnaRom)
    assert spVol[1][0] == ("G", 0, 5), f"Spurious F##5 on descending G#5->G5->E5 in A major: {spVol}"
    spD7 = spellPitchSequenceViterbi([[73, 70, 67, 63], [75, 71, 68]], keyFifths=4, keyMode="major", softDnaSummary=dnaRom)
    assert ("F", 2, 4) in spD7[0], f"Legitimate D#7->G#m F##4 regressed: {spD7}"
