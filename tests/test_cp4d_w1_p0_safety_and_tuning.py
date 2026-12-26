from __future__ import annotations

import ast
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import engine.PipelineFrontend as feMod
import engine.spectral.NeuralPiano as npMod
import engine.synthesis.ArticulationFSM as afsmMod
import engine.export.NoteXMLBuilder as nxbMod
from engine.calibration.VoiceAllocator import _ensureNonEmptyPrimaryVoice
from engine.Config import ExportConfig, SynthesisConfig, loadPreset
from engine.conductor.RhythmQuantizer import _attachLeadingGraces, quantizeGraphDp
from engine.coupled.StateTensor import NotePosteriorRecord, StateTensor
from engine.dna.ScoreParsers import _inferStyleFromPath
from engine.evaluation.EngravingForensicGate import evaluateEngravingForensics
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import (
    CandidateNoteGraph,
    NoteEvent,
    OrnamentEvent,
    PedalEvent,
    QuantizedSlot,
    SegmentStructure,
    StructureMap,
)
from engine.spectral.NeuralPiano import PedalSpan, RawPianoNote, transcribeSoloPianoNeural
from tests.test_s13_wp_n5b_fixes_and_hygiene import _mccabe


def _makeSoloGraph(
    notes: list[NoteEvent],
    *,
    tempoBpm: float = 120.0,
    durationSec: float = 4.0,
    pedals: list[PedalEvent] | None = None,
    ornaments: list[OrnamentEvent] | None = None,
    beatTimesSec: list[float] | None = None,
) -> CandidateNoteGraph:
    spb = 60.0 / tempoBpm
    bts = beatTimesSec if beatTimesSec is not None else [round(k * spb, 4) for k in range(int(round(durationSec / spb)) + 1)]
    return CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=durationSec,
        tempoBpm=tempoBpm,
        timeSigNum=4,
        timeSigDen=4,
        beatTimesSec=bts,
        downbeatBeatIndices=list(range(0, len(bts), 4)),
        notes=notes,
        pedals=pedals or [],
        ornaments=ornaments or [],
    )


def test_p4d_01_cadenza_stale_index_lcm_divisions_eof_pedal_and_clef_carryover(tmp_path: Path) -> None:
    """[P4D-01] Resolve cadenza by ornamentId (immune to stale indices), exact LCM divisions (0 mixed), EOF pedal flush & clef carry-over."""
    notes: list[NoteEvent] = [
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=1.9, velocity=80),
        NoteEvent(instrumentId="piano_lh", midiPitch=36, onsetSec=0.0, offsetSec=1.9, velocity=80),
        NoteEvent(instrumentId="piano_rh", midiPitch=64, onsetSec=0.5, offsetSec=1.0, velocity=78),
        NoteEvent(instrumentId="piano_lh", midiPitch=43, onsetSec=0.5, offsetSec=1.0, velocity=78),
    ]
    cadRhId = "orn_cad_2_piano_rh"
    cadLhId = "orn_cad_2_piano_lh"
    nGroups = 25
    for k in range(nGroups):
        on = round(2.0 + k * (1.92 / nGroups), 4)
        pLh = 33 + int(round(k * 47 / (nGroups - 1)))
        pRh = min(96, pLh + 12)
        notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=pLh, onsetSec=on, offsetSec=round(on + 0.06, 4), velocity=90, ornamentId=cadLhId))
        notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=pRh, onsetSec=on, offsetSec=round(on + 0.06, 4), velocity=92, ornamentId=cadRhId))
    notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=81, onsetSec=4.0, offsetSec=4.5, velocity=100))
    notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=93, onsetSec=4.0, offsetSec=4.5, velocity=105))

    ornRh = OrnamentEvent(
        ornamentId=cadRhId, ornamentType="cadenza_fioritura", instrumentId="piano_rh", voice=1,
        startSec=2.0, endSec=4.0, anchorOnsetSec=2.0,
        memberNoteIndices=(0, 1, 2), memberPitches=(60, 36, 64),
        direction="up", realizedNoteCount=nGroups, barNumber=2,
    )
    ornLh = OrnamentEvent(
        ornamentId=cadLhId, ornamentType="cadenza_fioritura", instrumentId="piano_lh", voice=1,
        startSec=2.0, endSec=4.0, anchorOnsetSec=2.0,
        memberNoteIndices=(0, 1, 2), memberPitches=(60, 36, 64),
        direction="up", realizedNoteCount=nGroups, barNumber=2,
    )
    pedals = [
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=0.0, endSec=2.0),
        PedalEvent(ccNumber=64, pedalType="sustain", startSec=2.0, endSec=3.5),
    ]
    graph = _makeSoloGraph(notes, tempoBpm=120.0, durationSec=6.0, pedals=pedals, ornaments=[ornRh, ornLh])
    qGraph, _ = quantizeGraphDp(graph)
    xmlPath = tmp_path / "p4d_01_cadenza.musicxml"
    writeMusicxmlScore(qGraph, loadPreset("solo_piano"), xmlPath, exportCfg=ExportConfig())

    root = ET.parse(xmlPath).getroot()
    m2 = root.find(".//measure[@number='2']")
    m3 = root.find(".//measure[@number='3']")
    assert m2 is not None and m3 is not None

    div2 = int(m2.findtext("./attributes/divisions") or "0")
    assert div2 > 24 and (4 * div2) % nGroups == 0, f"Bar 2 divisions={div2} not exact LCM multiple for {nGroups} groups"
    assert m3.findtext("./attributes/divisions") == "24"

    lhNotesM2 = [n for n in m2.findall("note") if n.findtext("staff") == "2" and n.find("chord") is None]
    rhNotesM2 = [n for n in m2.findall("note") if n.findtext("staff") == "1" and n.find("chord") is None]
    assert len(lhNotesM2) == nGroups and len(rhNotesM2) == nGroups, (
        f"Stale memberNoteIndices leaked: got rh={len(rhNotesM2)}, lh={len(lhNotesM2)}, expected {nGroups}"
    )
    lhDurs = {int(n.findtext("duration") or "0") for n in lhNotesM2}
    rhDurs = {int(n.findtext("duration") or "0") for n in rhNotesM2}
    assert len(lhDurs) == 1 and len(rhDurs) == 1, f"Mixed tuplet durations survived in cadenza: rh={rhDurs}, lh={lhDurs}"

    pedTypesAll = [p.attrib.get("type") for p in root.findall(".//direction/direction-type/pedal")]
    assert pedTypesAll and pedTypesAll[-1] == "stop", f"Unclosed EOF pedal in cadenza bar: {pedTypesAll}"
    assert "stop" in [p.attrib.get("type") for p in m2.findall(".//pedal")], f"Missing mid/end-bar pedal stop in M2: {pedTypesAll}"

    lhClefsM2 = [c.findtext("sign") for c in m2.findall("./attributes/clef[@number='2']")]
    assert "G" in lhClefsM2, f"Missing mid-cadenza LH treble clef switch in M2: {lhClefsM2}"
    lhClefsM3 = [c.findtext("sign") for c in m3.findall("./attributes/clef[@number='2']")]
    assert "F" not in lhClefsM3, f"Bar 3 reverted LH back to bass clef on A5(81): {lhClefsM3}"

    rep = evaluateEngravingForensics(xmlPath)
    assert rep.durErr == 0 and rep.totalMixedTups == 0 and rep.negativeOffsetPedals == 0


def test_p4d_02_leading_graces_multi_regime_bar1_presto_adagio_and_zero_drop(tmp_path: Path) -> None:
    """[P4D-02] Bar-1 Beat-1 grace, Presto 200 BPM & Adagio 50 BPM scaling, same-staff fallback, and zero dropped graces."""
    ornBar1 = OrnamentEvent(
        ornamentId="orn_grc_b1", ornamentType="acciaccatura", instrumentId="piano_rh", voice=1,
        startSec=0.0, endSec=0.04, anchorOnsetSec=0.04, memberNoteIndices=(0,), memberPitches=(71,),
        slash=True, auxPitch=72, realizedNoteCount=1, barNumber=1,
    )
    gBar1 = _makeSoloGraph(
        [
            NoteEvent(instrumentId="piano_rh", voice=1, midiPitch=71, onsetSec=0.00, offsetSec=0.035, velocity=72, ornamentId="orn_grc_b1"),
            NoteEvent(instrumentId="piano_rh", voice=1, midiPitch=72, onsetSec=0.04, offsetSec=0.54, velocity=86),
        ],
        tempoBpm=120.0, durationSec=2.0, ornaments=[ornBar1],
    )
    qBar1, _ = quantizeGraphDp(gBar1)
    hostB1 = [s for s in qBar1.quantizedSlots if s.midiPitch == 72][0]
    assert hostB1.startDiv == 0 and len(hostB1.leadingGraces) == 1 and hostB1.leadingGraces[0].midiPitch == 71
    xmlB1 = tmp_path / "bar1_grace.musicxml"
    writeMusicxmlScore(qBar1, loadPreset("solo_piano"), xmlB1, exportCfg=ExportConfig())
    rootB1 = ET.parse(xmlB1).getroot()
    assert len(rootB1.findall(".//measure[@number='1']/note/grace")) == 1
    assert evaluateEngravingForensics(xmlB1).durErr == 0

    ornAdagio = OrnamentEvent(
        ornamentId="orn_grc_adagio", ornamentType="acciaccatura", instrumentId="piano_lh", voice=2,
        startSec=2.10, endSec=2.40, anchorOnsetSec=2.40, memberNoteIndices=(0,), memberPitches=(28,),
        slash=True, auxPitch=40, realizedNoteCount=1, barNumber=1,
    )
    gAdagio = _makeSoloGraph(
        [
            NoteEvent(instrumentId="piano_lh", voice=2, midiPitch=28, onsetSec=2.10, offsetSec=2.36, velocity=64, ornamentId="orn_grc_adagio"),
            NoteEvent(instrumentId="piano_lh", voice=1, midiPitch=40, onsetSec=2.40, offsetSec=4.50, velocity=78),
        ],
        tempoBpm=50.0, durationSec=4.8, ornaments=[ornAdagio],
    )
    qAdagio, _ = quantizeGraphDp(gAdagio)
    hostAd = [s for s in qAdagio.quantizedSlots if s.midiPitch == 40][0]
    assert len(hostAd.leadingGraces) == 1 and hostAd.leadingGraces[0].midiPitch == 28, (
        "Adagio 50 BPM cross-voice same-staff grace (dt=0.30s) failed to attach!"
    )

    hostPresto = QuantizedSlot(instrumentId="piano_rh", voice=1, midiPitch=72, startDiv=24, endDiv=48, gridName="1/16")
    gPrestoNear = NoteEvent(instrumentId="piano_rh", voice=1, midiPitch=71, onsetSec=0.15, offsetSec=0.20, velocity=72, ornamentId="orn_p_near")
    ornPrestoNear = OrnamentEvent(
        ornamentId="orn_p_near", ornamentType="acciaccatura", instrumentId="piano_rh", voice=1,
        startSec=0.15, endSec=0.30, anchorOnsetSec=0.30, memberNoteIndices=(0,), memberPitches=(71,),
        slash=True, auxPitch=72, realizedNoteCount=1, barNumber=1,
    )
    gPrestoFar = NoteEvent(instrumentId="piano_rh", voice=1, midiPitch=69, onsetSec=0.02, offsetSec=0.06, velocity=72, ornamentId="orn_p_far")
    ornPrestoFar = OrnamentEvent(
        ornamentId="orn_p_far", ornamentType="acciaccatura", instrumentId="piano_rh", voice=1,
        startSec=0.02, endSec=0.15, anchorOnsetSec=0.15, memberNoteIndices=(1,), memberPitches=(69,),
        slash=True, auxPitch=72, realizedNoteCount=1, barNumber=1,
    )
    outPresto = _attachLeadingGraces(
        [(hostPresto, 0.45)],
        [(gPrestoNear, ornPrestoNear), (gPrestoFar, ornPrestoFar)],
        secPerBeat=0.30,
        tempoBpm=200.0,
    )
    attachedHost = [sl for sl, _ in outPresto if sl.midiPitch == 72][0]
    assert [g.midiPitch for g in attachedHost.leadingGraces] == [71]
    assert any(sl.midiPitch == 69 for sl, _ in outPresto), "Unattached Presto grace note was silently dropped!"

    outEmptyHost = _attachLeadingGraces([], [(gPrestoFar, ornPrestoFar)], secPerBeat=0.30, tempoBpm=200.0)
    assert len(outEmptyHost) == 1 and outEmptyHost[0][0].midiPitch == 69


def test_p4d_02_legacy_appoggiatura_removed_single_writer() -> None:
    """[P4D-02] ArticulationFSM & NoteXMLBuilder never use legacy corrupt appoggiatura path."""
    assert not hasattr(afsmMod, "_isGraceAppoggiatura")
    assert not hasattr(nxbMod, "_appendGraceNoteElement")
    assert not hasattr(nxbMod, "_promoteGraceLeadBeforeChord")

    notes = [
        NoteEvent(instrumentId="violin", midiPitch=73, onsetSec=0.00, offsetSec=0.04, velocity=78),
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=0.05, offsetSec=0.45, velocity=80),
    ]
    out = afsmMod.applyArticulationFsm(notes, tempoBpm=120.0, synthCfg=SynthesisConfig())
    assert all(n.articulation != "appoggiatura" for n in out)

    mEl = ET.Element("measure", number="1")
    nxbMod._appendNoteElement(mEl, midiPitch=62, divs=6, nType="eighth", dots=0, voice=1, articulation="appoggiatura")
    noteEl = mEl.find("note")
    assert noteEl is not None
    assert noteEl.find("grace") is None
    assert noteEl.findtext("duration") == "6"
    assert mEl.find(".//inverted-mordent") is None


def test_p4d_03_voice_allocator_cc_and_zero_silent_excepts(tmp_path: Path) -> None:
    """[P4D-03] VoiceAllocator._ensureNonEmptyPrimaryVoice CC <= 12 and 0 silent excepts in ScoreParsers/NeuralPiano."""
    vaTree = ast.parse(Path("engine/calibration/VoiceAllocator.py").read_text(encoding="utf-8"))
    vaFn = next(n for n in ast.walk(vaTree) if isinstance(n, ast.FunctionDef) and n.name == "_ensureNonEmptyPrimaryVoice")
    assert _mccabe(vaFn) <= 12, f"_ensureNonEmptyPrimaryVoice CC={_mccabe(vaFn)} > 12"

    spTree = ast.parse(Path("engine/dna/ScoreParsers.py").read_text(encoding="utf-8"))
    spFn = next(n for n in ast.walk(spTree) if isinstance(n, ast.FunctionDef) and n.name == "_inferStyleFromPath")
    assert not any(isinstance(n, ast.ExceptHandler) for n in ast.walk(spFn))

    npTree = ast.parse(Path("engine/spectral/NeuralPiano.py").read_text(encoding="utf-8"))
    npFn = next(n for n in ast.walk(npTree) if isinstance(n, ast.FunctionDef) and n.name == "_resolveTranskunWeightPath")
    assert not any(isinstance(n, ast.ExceptHandler) for n in ast.walk(npFn))

    assert _inferStyleFromPath(tmp_path / "chopin" / "etude.mid", tmp_path) == "chopin"
    assert _inferStyleFromPath(Path("C:/other_dir/debussy_clair.mid"), tmp_path) == "extended_modern"

    v2Only = [NoteEvent(instrumentId="piano_lh", voice=2, midiPitch=48, onsetSec=0.0, offsetSec=1.0)]
    promoted = _ensureNonEmptyPrimaryVoice(v2Only, [0.0, 0.5, 1.0, 1.5, 2.0], beatsPerBar=4)
    assert promoted[0].voice == 1


@pytest.mark.parametrize("tuningCents", [-100.0, -31.77, 17.0, 24.0])
def test_p4d_04_tuning_440hz_single_pass_roundtrip_multi_regime(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tuningCents: float
) -> None:
    """[P4D-04] Single-pass soxr 440Hz resample for 415Hz/432Hz/444Hz+ rescales notes, pedals & posteriors by 1/ratio."""
    sr = 44100
    durSec = 4.0
    t = np.arange(int(sr * durSec), dtype=np.float32) / float(sr)
    y = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    ratio = float(2.0 ** (tuningCents / 1200.0))

    calls: list[dict[str, Any]] = []

    def _spyRaw(**kwargs: Any) -> tuple[list[RawPianoNote], list[PedalSpan]]:
        calls.append({"len": len(kwargs["audio"]), "timeScale": kwargs.get("timeScale")})
        z = kwargs.get("stateTensor")
        if z is not None:
            z.transkunTimeScale = float(kwargs.get("timeScale", 1.0))
            z.posteriors = [
                NotePosteriorRecord(
                    midiPitch=69, onsetSec=1.5 * ratio, offsetSec=2.2 * ratio,
                    acousticOffsetSec=2.2 * ratio, notatedOffsetSec=2.2 * ratio,
                    pOnset=0.95, pActive=0.92, hBound=0.1, s0Nat=3.0, velocityMean=82.0,
                )
            ]
        return (
            [RawPianoNote(midiPitch=69, onsetSec=1.5 * ratio, offsetSec=2.2 * ratio, velocity=82, confidence=0.95)],
            [PedalSpan(ccNumber=64, startSec=1.0 * ratio, endSec=3.0 * ratio)],
        )

    monkeypatch.setattr(npMod, "transcribePianoRawTranskun", _spyRaw)
    struct = StructureMap(
        sourcePath=Path("tuned.wav"), durationSec=durSec, sampleRate=sr, globalTempoBpm=120.0,
        segments=[SegmentStructure(segmentIndex=0, startSec=0.0, endSec=durSec, tempoBpm=120.0)],
    )
    with StateTensor.openRun("p4d_04_rt", sampleRate=sr, durationSec=durSec, scratchRoot=tmp_path) as z:
        graph, outPeds = transcribeSoloPianoNeural(
            y, struct, loadPreset("solo_piano"), sampleRate=sr, stateTensor=z, tuningCents=tuningCents,
        )
        assert len(calls) == 1, f"Expected strictly 1 Transkun inference pass, got {len(calls)}"
        assert abs(calls[0]["len"] - round(len(y) * ratio)) <= 4
        assert calls[0]["timeScale"] == pytest.approx(ratio, rel=1e-6)
        assert z.transkunTimeScale == pytest.approx(ratio, rel=1e-6)
        assert graph.notes[0].onsetSec == pytest.approx(1.5, abs=0.002)
        assert graph.notes[0].offsetSec == pytest.approx(2.2, abs=0.002)
        assert graph.pedals[0].startSec == pytest.approx(1.0, abs=0.002)
        assert graph.pedals[0].endSec == pytest.approx(3.0, abs=0.002)
        assert outPeds[0].startSec == pytest.approx(1.0, abs=0.002)
        assert outPeds[0].endSec == pytest.approx(3.0, abs=0.002)
        assert z.posteriors[0].onsetSec == pytest.approx(1.5, abs=0.002)
        assert z.posteriors[0].offsetSec == pytest.approx(2.2, abs=0.002)


def test_p4d_04_pipeline_frontend_forwards_tuning_cents_and_skips_sub6c(monkeypatch: pytest.MonkeyPatch) -> None:
    """[P4D-04] PipelineFrontend._runNeuralFrontend forwards hallProf.tuningCents; |cents|<6 skips resampling."""
    seen: dict[str, Any] = {}
    baseGraph = CandidateNoteGraph(
        presetName="solo_piano", tempoBpm=120.0, timeSigNum=4, timeSigDen=4, durationSec=4.0,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=69, onsetSec=0.2, offsetSec=0.8, velocity=80)],
    )

    def _spySolo(**kwargs: Any) -> tuple[CandidateNoteGraph, list[PedalSpan]]:
        seen["tuningCents"] = kwargs.get("tuningCents")
        return baseGraph, []

    monkeypatch.setattr(feMod, "transcribeSoloPianoNeural", _spySolo)
    monkeypatch.setattr(feMod, "_syncNeuralBeatsAndKeys", lambda **k: (k["graph"], k["structure"]))
    hall = HallAcousticProfile(rt60Sec=0.4, referenceA4Hz=444.34, tuningBins=0.51, tuningCents=17.0)
    struct = StructureMap(sourcePath=Path("k.wav"), durationSec=4.0, sampleRate=44100, globalTempoBpm=120.0, segments=[])
    feMod._runNeuralFrontend(np.zeros(44100 * 4, dtype=np.float32), 44100, struct, loadPreset("solo_piano"), hall, True, None)
    assert seen["tuningCents"] == pytest.approx(17.0)

    monkeypatch.undo()
    rawSeen: list[dict[str, Any]] = []
    monkeypatch.setattr(
        npMod, "transcribePianoRawTranskun",
        lambda **k: (rawSeen.append({"len": len(k["audio"]), "ts": k.get("timeScale")}) or ([], [])),
    )
    y = np.zeros(44100, dtype=np.float32)
    transcribeSoloPianoNeural(y, struct, loadPreset("solo_piano"), sampleRate=44100, tuningCents=3.5)
    assert len(rawSeen) == 1 and rawSeen[0]["len"] == 44100 and rawSeen[0]["ts"] in (None, 1.0)
