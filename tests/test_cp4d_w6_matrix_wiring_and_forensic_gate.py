from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from engine.conductor.SphereHairpinBuilder import buildDualEntitySphereHairpins
from engine.conductor.VoiceSlotCleaner import _cleanVoiceSlots
from engine.Config import CQTConfig, loadPreset
from engine.dna.DNABridge import judgeAnomaliesWithDnaAndPopulis
from engine.evaluation.EngravingForensicGate import evaluateEngravingForensics
from engine.evaluation.ForensicVisualCropper import mapScorePagesMidpoint
from engine.export.EngravingLayoutPass import computePrintedKeyChanges
from engine.export.ExportDirectionMaps import _buildPedalMaps
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.HallReverb import (
    HallAcousticProfile,
    applyCausalHallDereverb,
    synthesizeHallRir,
)
from engine.Schema import (
    CandidateNoteGraph,
    InstrumentationPreset,
    InstrumentSpec,
    NoteEvent,
    PedalEvent,
    QuantizedSlot,
)
from engine.SchemaBase import SoftDnaSummary
from engine.spectral.DamperOffsetRefiner import detectDamperDropKinkSec
from engine.spectral.HotSpectralDB import HotSpectralDB, N_KEYS_88


def _makeSyntheticHotDb(nMicro: int = 120, bassMidi: int = 36, steadyVal: float = 0.8) -> HotSpectralDB:
    pMag = np.full((N_KEYS_88, nMicro), 0.001, dtype=np.float32)
    pMag[60 - 21, :] = 0.15
    pSteady = np.full((N_KEYS_88, nMicro), 0.001, dtype=np.float32)
    pSteady[bassMidi - 21, :] = steadyVal
    return HotSpectralDB(
        sampleRate=44100,
        hopLength=512,
        frameDurationSec=512.0 / 44100.0,
        microHopLength=256,
        microFrameDurationSec=256.0 / 44100.0,
        tuningBins=0.0,
        vCqt=np.ones((264, 40), dtype=np.float32) * 0.05,
        cqtFreqsHz=np.geomspace(27.5, 4186.0, 264).astype(np.float64),
        pitchMagH1=pMag,
        pitchMagH2=pMag * 0.5,
        pitchSnrDb=np.full((N_KEYS_88, nMicro), 1.0, dtype=np.float32),
        pitchD2PhiS4=np.zeros((N_KEYS_88, nMicro), dtype=np.float32),
        pitchAttackFlux=np.zeros((N_KEYS_88, nMicro), dtype=np.float32),
        transientFlux=np.zeros(nMicro, dtype=np.float32),
        frameRmsDb=np.full(nMicro, -18.0, dtype=np.float32),
        globalMedianRmsDb=-20.0,
        pitchSteadyMagH1=pSteady,
    )


def test_p4d_21_governor_1r_ood_neutrality_and_baroque_vs_romantic() -> None:
    dnaOod = SoftDnaSummary(
        dominantStyle="unknown",
        alphaBar=0.05,
        chromaticTolerance=0.90,
        styleAffinities={"bach": 0.95},
    )
    dnaZero = SoftDnaSummary(dominantStyle="unknown", alphaBar=0.0, chromaticTolerance=0.35, styleAffinities={})
    dnaRomantic = SoftDnaSummary(
        dominantStyle="chopin",
        alphaBar=0.82,
        chromaticTolerance=0.55,
        styleAffinities={"chopin": 0.92},
    )
    dnaBaroque = SoftDnaSummary(
        dominantStyle="bach",
        alphaBar=0.85,
        chromaticTolerance=0.20,
        styleAffinities={"bach": 0.95},
    )

    barKeys: dict[int, tuple[int, str]] = {}
    for m in range(1, 97):
        if 21 <= m <= 33:
            barKeys[m] = (1, "minor")
        elif 60 <= m <= 68:
            barKeys[m] = (-1, "minor")
        else:
            barKeys[m] = (0, "minor")

    kNone = computePrintedKeyChanges(barKeys, 96, (0, "minor"), ctEff=0.15, softDnaSummary=None)
    kOod = computePrintedKeyChanges(barKeys, 96, (0, "minor"), ctEff=0.15, softDnaSummary=dnaOod)
    kZero = computePrintedKeyChanges(barKeys, 96, (0, "minor"), ctEff=0.15, softDnaSummary=dnaZero)
    assert kOod == kNone == kZero

    kRom = computePrintedKeyChanges(barKeys, 96, (0, "minor"), ctEff=0.15, softDnaSummary=dnaRomantic)
    assert kRom == {1: (0, "minor")}, f"Romantic Governor 1R failed to suppress interior 1-fifth key thrash: {kRom}"

    mod2Keys = {m: ((0, "major") if m < 15 else (2, "major")) for m in range(1, 41)}
    kMod2 = computePrintedKeyChanges(mod2Keys, 40, (0, "major"), ctEff=0.15, softDnaSummary=dnaRomantic)
    assert kMod2.get(15) == (2, "major"), f"Genuine >=2-fifth modulation was wrongly suppressed: {kMod2}"

    nBeats = 16
    beatSpans = [(0.5 * k, 0.5 * (k + 1)) for k in range(nBeats)]
    dyns = ["p"] * 4 + ["mp"] * 4 + ["mf"] * 4 + ["mp"] * 4
    rms = np.array([-26.0, -25.8, -25.0, -24.0, -23.0, -22.2, -21.5, -20.8, -20.0, -19.8, -20.2, -21.0, -22.0, -23.0, -23.5, -24.0])
    printed = ["p", "mp", "mf", "mp"]
    hpNone = buildDualEntitySphereHairpins(dyns, beatSpans, rms, printed, set(), set(), 4, "piano_rh", excCurveLDyn=rms, softDnaSummary=None)
    hpOod = buildDualEntitySphereHairpins(dyns, beatSpans, rms, printed, set(), set(), 4, "piano_rh", excCurveLDyn=rms, softDnaSummary=dnaOod)
    assert hpOod == hpNone
    hpBach = buildDualEntitySphereHairpins(dyns, beatSpans, rms, printed, set(), set(), 4, "piano_rh", excCurveLDyn=rms, softDnaSummary=dnaBaroque)
    assert hpBach[1] < hpNone[1] or hpBach[1] == 0

    note = NoteEvent(instrumentId="piano_lh", midiPitch=48, onsetSec=0.0, offsetSec=0.20, velocity=78)
    rawSlot = [(0.0, 0.20, note, 0, 12, "1/16")]
    slNone = _cleanVoiceSlots(rawSlot, 96, ["1/16"] * 4, beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0], tempoBpm=120.0, sustainSpansSec=[(0.0, 1.8)], softDnaSummary=None)
    slOod = _cleanVoiceSlots(rawSlot, 96, ["1/16"] * 4, beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0], tempoBpm=120.0, sustainSpansSec=[(0.0, 1.8)], softDnaSummary=dnaOod)
    slBach = _cleanVoiceSlots(rawSlot, 96, ["1/16"] * 4, beatTimesSec=[0.0, 0.5, 1.0, 1.5, 2.0], tempoBpm=120.0, sustainSpansSec=[(0.0, 1.8)], softDnaSummary=dnaBaroque)
    assert slOod == slNone
    assert slBach[0][0].endDiv < slNone[0][0].endDiv

    gBase = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=120.0,
        pedals=[
            PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=0.60),
            PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.80, endSec=1.50),
        ],
    )
    pedNone = _buildPedalMaps(gBase, 96, 2, 24)
    pedOod = _buildPedalMaps(gBase.model_copy(update={"softDnaSummary": dnaOod}), 96, 2, 24)
    pedBach = _buildPedalMaps(gBase.model_copy(update={"softDnaSummary": dnaBaroque}), 96, 2, 24)
    assert pedOod == pedNone
    assert pedBach != pedNone


def test_p4d_22_living_matrix_signals_hall_bass_damper_ornament_and_ensemble_dyns(tmp_path: Path) -> None:
    profDryDrr = HallAcousticProfile(
        rt60Sec=1.8,
        wetDryRatio=0.35,
        rt60BandsSec={"low": 2.4, "low_mid": 1.9, "high_mid": 1.3, "high": 0.7},
        drrDb=14.0,
    )
    profWetDrr = profDryDrr.model_copy(update={"drrDb": -6.0})
    rirDry = synthesizeHallRir(profDryDrr, sampleRate=44100, maxRirSec=1.5)
    rirWet = synthesizeHallRir(profWetDrr, sampleRate=44100, maxRirSec=1.5)
    assert float(np.sum(rirWet[50:] ** 2)) > float(np.sum(rirDry[50:] ** 2)) * 1.25

    sr = 44100
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    sig = (0.3 * np.exp(-1.5 * t) * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    yD1 = applyCausalHallDereverb(sig, profWetDrr, sampleRate=sr)
    yD2 = applyCausalHallDereverb(sig, profWetDrr.model_copy(update={"alreadyDereverbedFraction": 0.99}), sampleRate=sr)
    assert float(np.max(np.abs(yD2 - sig))) < 1e-6
    assert float(np.max(np.abs(yD1 - sig))) > 1e-3

    hotDb = _makeSyntheticHotDb(nMicro=140, bassMidi=36, steadyVal=0.85)
    from engine.coupled.AcousticGrayZoneOracle import queryAcousticGrayZone
    resBass = queryAcousticGrayZone(36, 0.10, 0.20, hotDb)
    assert resBass.medSnrDb >= 12.0, f"Bass pitchSteadyMagH1 not wired into AcousticGrayZoneOracle: {resBass}"

    nMicro = 120
    pMag = np.full((N_KEYS_88, nMicro), 0.001, dtype=np.float32)
    pMag[48 - 21, 5:45] = 0.80
    pMag[48 - 21, 45:] = 0.02
    pH2 = np.full((N_KEYS_88, nMicro), 0.001, dtype=np.float32)
    pH2[48 - 21, 5:45] = 0.60
    pH2[48 - 21, 45:] = 0.015
    pMag[67 - 21, 5:45] = 0.50
    pMag[67 - 21, 45:] = 0.01
    hotKink = HotSpectralDB(
        sampleRate=44100, hopLength=512, frameDurationSec=512.0 / 44100.0,
        microHopLength=256, microFrameDurationSec=256.0 / 44100.0, tuningBins=0.0,
        vCqt=np.ones((264, 40), dtype=np.float32) * 0.05,
        cqtFreqsHz=np.geomspace(27.5, 4186.0, 264).astype(np.float64),
        pitchMagH1=pMag, pitchMagH2=pH2,
        pitchSnrDb=np.full((N_KEYS_88, nMicro), 15.0, dtype=np.float32),
        pitchD2PhiS4=np.zeros((N_KEYS_88, nMicro), dtype=np.float32),
        pitchAttackFlux=np.zeros((N_KEYS_88, nMicro), dtype=np.float32),
        transientFlux=np.zeros(nMicro, dtype=np.float32),
        pitchSteadyMagH1=pMag,
    )
    kinkFree = detectDamperDropKinkSec(48, 0.03, 0.55, hotKink, hallRt60Sec=0.2)
    kinkBlocked = detectDamperDropKinkSec(48, 0.03, 0.55, hotKink, hallRt60Sec=0.2, activePitches={36, 48, 60, 67})
    assert kinkFree is not None and kinkBlocked is None

    gOrn = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=120.0,
        ornamentProtectedBars=[1],
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=66, onsetSec=0.1, offsetSec=0.4, velocity=40)],
    )
    ctx = {"spurious_note_candidates": [{"note_index": 0, "measure": 1, "midi": 66, "deficit_db": -12.0, "h1_support": 0.01}]}
    judgs, _ = judgeAnomaliesWithDnaAndPopulis(gOrn, ctx, None)
    assert judgs and judgs[0].verdict == "protect_chromatic"

    duoPreset = InstrumentationPreset(
        name="duo_test",
        instruments=[
            InstrumentSpec(id="violin", name="Violin", abbreviation="Vln.", family="strings", musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=100),
            InstrumentSpec(id="cello", name="Cello", abbreviation="Vc.", family="strings", musicxmlSound="strings.cello", midiProgram=43, midiMin=36, midiMax=76, clefSign="F", clefLine=4),
        ],
    )
    gDuo = CandidateNoteGraph(
        presetName="duo_test",
        durationSec=2.0,
        tempoBpm=120.0,
        beatPlaybackDynamics=["mf", "mf", "mf", "mf"],
        beatPlaybackDynamicsByInstrument={"violin": ["mf", "mf", "ff", "ff"], "cello": ["mf", "mf", "pp", "pp"]},
        quantizedSlots=[
            QuantizedSlot(instrumentId="violin", midiPitch=72, startDiv=0, endDiv=48, gridName="1/16", voice=1, dynamic="mf"),
            QuantizedSlot(instrumentId="violin", midiPitch=74, startDiv=48, endDiv=96, gridName="1/16", voice=1, dynamic="mf"),
            QuantizedSlot(instrumentId="cello", midiPitch=48, startDiv=0, endDiv=48, gridName="1/16", voice=1, dynamic="mf"),
            QuantizedSlot(instrumentId="cello", midiPitch=43, startDiv=48, endDiv=96, gridName="1/16", voice=1, dynamic="mf"),
        ],
    )
    xmlPath = writeMusicxmlScore(gDuo, duoPreset, tmp_path / "duo.musicxml")
    root = ET.parse(xmlPath).getroot()
    p1Hid = [next(iter(d)).tag for d in root.findall("./part[@id='P1']//dynamics[@print-object='no']")]
    p2Hid = [next(iter(d)).tag for d in root.findall("./part[@id='P2']//dynamics[@print-object='no']")]
    assert "ff" in p1Hid and "pp" in p2Hid, f"Per-instrument hidden dynamics missing: P1={p1Hid}, P2={p2Hid}"


def test_p4d_23_dead_code_and_noop_readslot_purged() -> None:
    import engine.conductor.GlobalController as gcMod
    import engine.dna.DNABridge as dnaMod
    import engine.export.ExportDirectionMaps as edmMod
    import engine.export.ScoreXMLAssembler as asmMod
    import engine.spectral.DamperOffsetRefiner as dampMod

    assert not hasattr(dnaMod, "applyDnaConductorReinforcement")
    assert not hasattr(dnaMod, "chromaticProtectionScore")
    assert not hasattr(edmMod, "_isLhMeasureEmpty")
    assert not hasattr(asmMod, "_resolveNextRhClef")
    assert not hasattr(asmMod, "_resolveNextLhClef")
    assert not hasattr(dampMod, "refineUnpedaledDamperOffsets")
    assert not hasattr(gcMod, "_reintegrateBeatTimesFromBpms")

    runnerSrc = Path("engine/coupled/CoupledGraphRunner.py").read_text(encoding="utf-8")
    for deadLine in (
        'stateTensor.readSlot("t5Fusion", "GlobalController")',
        'stateTensor.readSlot("dnaPrior", "HybridRefiner")',
        'stateTensor.readSlot("eigenReport", "Pipeline.dualOutput")',
        'stateTensor.readSlot("trackAPreQuant", "Pipeline.result")',
    ):
        assert deadLine not in runnerSrc, f"No-op readSlot line still present: {deadLine}"


def test_p4d_24_piece_agnostic_gould_forensic_gate_and_cropper(tmp_path: Path) -> None:
    xml34 = (
        '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
        '<part-list><score-part id="P1"><part-name>P</part-name></score-part></part-list><part id="P1">'
        '<measure number="0" implicit="yes"><attributes><divisions>24</divisions><time><beats>3</beats><beat-type>4</beat-type></time>'
        '<clef><sign>G</sign><line>2</line></clef></attributes>'
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>24</duration><voice>1</voice></note></measure>'
        '<measure number="1">'
        '<note><rest/><duration>24</duration><voice>1</voice></note>'
        '<note><rest/><duration>24</duration><voice>1</voice></note>'
        '<note><pitch><step>E</step><octave>5</octave></pitch><duration>24</duration><voice>1</voice></note></measure>'
        '</part></score-partwise>'
    )
    p34 = tmp_path / "m34.musicxml"
    p34.write_text(xml34, encoding="utf-8")
    rep34 = evaluateEngravingForensics(p34)
    assert rep34.durErr == 0 and rep34.gouldIllegalRests == 0 and rep34.adjacentUnconsolidatedRests == 0

    xml68 = (
        '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
        '<part-list><score-part id="P1"><part-name>P</part-name></score-part></part-list><part id="P1">'
        '<measure number="1"><attributes><divisions>24</divisions><time><beats>6</beats><beat-type>8</beat-type></time>'
        '<clef><sign>G</sign><line>2</line></clef></attributes>'
        '<note><rest/><duration>36</duration><voice>1</voice></note>'
        '<note><pitch><step>G</step><octave>4</octave></pitch><duration>36</duration><voice>1</voice></note></measure>'
        '<measure number="2">'
        '<note><pitch><step>G</step><octave>4</octave></pitch><duration>24</duration><voice>1</voice></note>'
        '<note><rest/><duration>24</duration><voice>1</voice></note>'
        '<note><pitch><step>A</step><octave>4</octave></pitch><duration>24</duration><voice>1</voice></note></measure>'
        '</part></score-partwise>'
    )
    p68 = tmp_path / "m68.musicxml"
    p68.write_text(xml68, encoding="utf-8")
    rep68 = evaluateEngravingForensics(p68)
    assert rep68.durErr == 0 and rep68.gouldIllegalRests == 1

    xml78 = (
        '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
        '<part-list><score-part id="P1"><part-name>P</part-name></score-part></part-list><part id="P1">'
        '<measure number="1"><attributes><divisions>24</divisions><time><beats>7</beats><beat-type>8</beat-type></time>'
        '<clef><sign>G</sign><line>2</line></clef></attributes>'
        '<note><rest/><duration>24</duration><voice>1</voice></note>'
        '<note><rest/><duration>24</duration><voice>1</voice></note>'
        '<note><pitch><step>D</step><octave>5</octave></pitch><duration>36</duration><voice>1</voice></note></measure>'
        '</part></score-partwise>'
    )
    p78 = tmp_path / "m78.musicxml"
    p78.write_text(xml78, encoding="utf-8")
    rep78 = evaluateEngravingForensics(p78)
    assert rep78.durErr == 0 and rep78.gouldIllegalRests == 0

    xmlMulti = (
        '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
        '<part-list><score-part id="P1"><part-name>Vln</part-name></score-part>'
        '<score-part id="P2"><part-name>Vla</part-name></score-part></part-list>'
        '<part id="P1"><measure number="1"><attributes><divisions>24</divisions><time><beats>4</beats><beat-type>4</beat-type></time>'
        '<clef><sign>G</sign><line>2</line></clef></attributes>'
        '<direction><sound tempo="120"/></direction>'
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>96</duration><voice>1</voice><tie type="start"/></note></measure>'
        '<measure number="2"><direction><sound tempo="118"/></direction>'
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>48</duration><voice>1</voice><tie type="stop"/><notations><fermata/></notations></note>'
        '<direction><sound tempo="60"/></direction>'
        '<note><pitch><step>D</step><octave>5</octave></pitch><duration>48</duration><voice>1</voice></note></measure></part>'
        '<part id="P2"><measure number="1"><attributes><divisions>24</divisions><time><beats>4</beats><beat-type>4</beat-type></time>'
        '<clef><sign>C</sign><line>3</line></clef></attributes>'
        '<note><pitch><step>G</step><octave>6</octave></pitch><duration>96</duration><voice>1</voice></note></measure>'
        '<measure number="2"><attributes><clef><sign>G</sign><line>2</line><clef-octave-change>-1</clef-octave-change></clef></attributes>'
        '<note><pitch><step>C</step><octave>3</octave></pitch><duration>96</duration><voice>1</voice></note></measure></part>'
        '</score-partwise>'
    )
    pMulti = tmp_path / "multi.musicxml"
    pMulti.write_text(xmlMulti, encoding="utf-8")
    repMulti = evaluateEngravingForensics(pMulti)
    assert repMulti.ledger5PlusNotes == 1, f"P2 alto C3 extreme note missed or G-8vb false positive: {repMulti}"
    assert repMulti.emptyRestSoundTempos == 0, f"E5b falsely flagged tie=stop beat: {repMulti}"
    assert repMulti.unmotivatedBpmPlunges == 0, f"E6 falsely flagged fermata 2x tempo: {repMulti}"

    img150 = np.full((1200, 900), 255, dtype=np.uint8)
    for top in (150, 650):
        for k in range(5):
            y = top + k * 20
            img150[y : y + 2, 60:840] = 0
        for xBar in (60, 450, 838):
            img150[top : top + 82, xBar : xBar + 2] = 0
    png150 = tmp_path / "single150.png"
    Image.fromarray(img150, mode="L").save(png150)
    boxes = mapScorePagesMidpoint([png150], stavesPerSystem=1)
    assert len(boxes) == 4
