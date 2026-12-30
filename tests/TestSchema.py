"""Contract tests for lean `Schema` / `SchemaBase` strictness, aliases, and domain validators."""
from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from engine import Schema as schemaMod
from engine.Config import loadPreset
from engine.Schema import (
    BeatWindow,
    CandidateNoteGraph,
    ExpressionEvent,
    FormMarkerEvent,
    FrozenCamelModel,
    HairpinEvent,
    NoteEvent,
    OctaveShiftEvent,
    PedalEvent,
    QuantizedSlot,
    RecoveryResult,
    SegmentStructure,
    StructureMap,
    TempoCurveEvent,
    _camelToSnakeAlias,
)


def test_rejects_nan_inf_extra_and_invalid_assignment() -> None:
    with pytest.raises(ValidationError):
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=float("nan"), offsetSec=1.0)
    with pytest.raises(ValidationError):
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=float("inf"))
    with pytest.raises(ValidationError):
        CandidateNoteGraph(presetName="solo_piano", durationSec=float("nan"), tempoBpm=120.0)
    with pytest.raises(ValidationError):
        CandidateNoteGraph(presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, keyTonic="C")  # type: ignore[call-arg]

    n1 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.5, offsetSec=1.0, velocity=80)
    with pytest.raises(ValidationError):
        n1.velocity = 999
    assert n1.velocity == 80
    with pytest.raises(ValidationError):
        n1.offsetSec = 0.05
    assert n1.offsetSec == 1.0

    p1 = PedalEvent(ccNumber=67, startSec=0.0, endSec=1.0)
    with pytest.raises(ValidationError):
        p1.ccNumber = 64
    assert p1.ccNumber == 67 and p1.pedalType == "una_corda"

    with pytest.raises(ValidationError):
        CandidateNoteGraph(presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, instrumentGains={"piano_rh": float("nan")})


def test_frozen_camel_model_and_aliases() -> None:
    assert StructureMap.__pydantic_complete__ is True
    assert CandidateNoteGraph.__pydantic_complete__ is True

    class _SampleFrozen(FrozenCamelModel):
        rmsDb: float
        xmlPath: str = "a.xml"

    obj = _SampleFrozen(rms_db=-12.0)  # type: ignore[call-arg]
    assert obj.rmsDb == -12.0 and obj.model_dump() == {"rms_db": -12.0, "xml_path": "a.xml"}
    with pytest.raises(ValidationError):
        obj.rmsDb = -6.0  # type: ignore[misc]
    for camel, snake in (("RMSDb", "rms_db"), ("XMLPath", "xml_path"), ("CQTConfig", "cqt_config"), ("hallRt60Sec", "hall_rt60_sec")):
        assert _camelToSnakeAlias(camel) == snake


def test_positive_range_direction_and_pedal_validators() -> None:
    nShort = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=1.0, offsetSec=1.00001)
    assert nShort.rawDurationSec == pytest.approx(1e-5)
    assert NoteEvent.model_validate(nShort.model_dump()).rawDurationSec == nShort.rawDurationSec

    for badKw in ({"timeSigDen": 0}, {"tempoBpm": 0.0}, {"durationSec": 0.0}, {"timeSigNum": 0}, {"keyFifths": 8}):
        with pytest.raises(ValidationError):
            CandidateNoteGraph(**{**dict(presetName="solo_piano", durationSec=4.0, tempoBpm=120.0), **badKw})  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        QuantizedSlot(instrumentId="piano_rh", midiPitch=60, startDiv=96, endDiv=48)
    with pytest.raises(ValidationError):
        HairpinEvent(instrumentId="piano_rh", wedgeType="crescendo", startSec=10.0, endSec=2.0)
    with pytest.raises(ValidationError):
        HairpinEvent(instrumentId="piano_rh", wedgeType="crescendo", startSec=0.0, endSec=2.0, startDynamic="ff", endDynamic="pp")
    with pytest.raises(ValidationError):
        TempoCurveEvent(label="rit.", startSec=0.0, endSec=2.0, startBpm=100.0, endBpm=150.0)
    with pytest.raises(ValidationError):
        BeatWindow(windowIndex=0, startBeat=0.0, endBeat=4.0, startSec=2.0, endSec=2.0, label="1/4-4/4")
    with pytest.raises(ValidationError):
        SegmentStructure(segmentIndex=0, startSec=5.0, endSec=2.0, tempoBpm=120.0)

    assert PedalEvent(ccNumber=67, startSec=0.0, endSec=1.0).pedalType == "una_corda"
    assert PedalEvent(ccNumber=66, startSec=0.0, endSec=1.0).pedalType == "sostenuto"
    with pytest.raises(ValidationError):
        PedalEvent(ccNumber=67, pedalType="sustain", startSec=0.0, endSec=1.0)


def test_presets_ssot_form_markers_and_bool_guards() -> None:
    assert schemaMod.DYNAMICS_ORDER_8 == ("ppp", "pp", "p", "mp", "mf", "f", "ff", "fff")
    for pName in ("solo_piano", "solo_cello", "chamber_strings", "full_orchestra"):
        assert len(loadPreset(pName).instruments) >= 1

    assert not hasattr(schemaMod, "DeTailRecord") and not hasattr(schemaMod, "RopeSlice")

    fm = FormMarkerEvent(measureNumber=96, markerType="final_barline")
    assert fm.placement == "right"
    fm.markerType = "repeat_start"
    assert fm.placement == "left"

    with pytest.raises(ValidationError):
        NoteEvent(instrumentId="piano_rh", midiPitch=True, onsetSec=0.0, offsetSec=1.0)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ExpressionEvent(instrumentId="piano_rh", measureNumber=1, text="   ")
    with pytest.raises(ValidationError):
        OctaveShiftEvent(instrumentId="  ", shiftType="8va", startSec=0.0, endSec=1.0)
    struct = StructureMap(sourcePath=Path("a.wav"), durationSec=4.0, sampleRate=44100, globalTempoBpm=120.0, segments=[])
    with pytest.raises(ValidationError):
        RecoveryResult(inputAudio=Path("a.wav"), musicxmlPath=Path("a.xml"), structure=struct, noteCount=-1)
    assert not hasattr(schemaMod, "SoftDnaSummary") and not hasattr(schemaMod, "MixerSolution")
