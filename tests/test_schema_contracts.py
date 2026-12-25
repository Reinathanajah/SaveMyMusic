"""Contract tests for FX1: CamelModel/FrozenCamelModel strictness, alias conversion, and model_rebuild()."""
from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from engine.Config import CQTConfig, loadPreset
from engine.Schema import (
    AudioMetadata,
    BeatWindow,
    CandidateNoteGraph,
    DeTailRecord,
    ExpressionEvent,
    FormMarkerEvent,
    FrozenCamelModel,
    HairpinEvent,
    InstrumentationPreset,
    InstrumentSpec,
    MixerSolution,
    NoteEvent,
    OctaveShiftEvent,
    PedalEvent,
    QuantizedSlot,
    RecoveryResult,
    ResidualBar,
    RopeSlice,
    SegmentStructure,
    StructureMap,
    TempoCurveEvent,
    _camelToSnakeAlias,
)


def test_fx1_1_rejects_nan_and_inf_on_note_and_graph() -> None:
    """FX1.1: allow_inf_nan=False rejects NaN and +/-Inf on bounded and unbounded float fields."""
    with pytest.raises(ValidationError):
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=float("nan"), offsetSec=1.0)
    with pytest.raises(ValidationError):
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=float("inf"))
    with pytest.raises(ValidationError):
        CandidateNoteGraph(presetName="solo_piano", durationSec=float("nan"), tempoBpm=120.0)
    with pytest.raises(ValidationError):
        CandidateNoteGraph(presetName="solo_piano", durationSec=4.0, tempoBpm=float("inf"))


def test_fx1_2_extra_forbid_and_validate_assignment() -> None:
    """FX1.2 & R1-04: extra='forbid', validate_assignment=True, and dict[str, float] NaN guard."""
    with pytest.raises(ValidationError):
        CandidateNoteGraph(
            presetName="solo_piano",
            durationSec=4.0,
            tempoBpm=120.0,
            keyTonic="C",  # type: ignore[call-arg]
        )

    n1 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.1, offsetSec=0.5, velocity=80)
    with pytest.raises(ValidationError):
        n1.velocity = 999
    assert n1.velocity == 80

    n2 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.1, offsetSec=0.5, velocity=80)
    with pytest.raises(ValidationError):
        n2.onsetSec = float("inf")
    assert n2.onsetSec == 0.1

    with pytest.raises(ValidationError):
        CandidateNoteGraph(presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, instrumentGains={"piano_rh": float("nan")})
    with pytest.raises(ValidationError):
        MixerSolution(instrumentGains={"violin": float("inf")})


def test_rf1_r1_01_cross_field_validate_assignment_atomic_rollback() -> None:
    """R1-01 & R1-04: Cross-field failed assignment rolls back state atomically; model_copy+model_validate works cleanly."""
    n3 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.5, offsetSec=1.0)
    with pytest.raises(ValidationError):
        n3.offsetSec = 0.05
    assert n3.offsetSec == 1.0 and n3.onsetSec == 0.5

    n4 = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.5, offsetSec=1.0)
    with pytest.raises(ValidationError):
        n4.isAdvisoryRedNote = True
    assert n4.isAdvisoryRedNote is False and n4.source == "nmf"

    p1 = PedalEvent(ccNumber=67, startSec=0.0, endSec=1.0)
    with pytest.raises(ValidationError):
        p1.ccNumber = 64
    assert p1.ccNumber == 67 and p1.pedalType == "una_corda"

    # Recommended immutable update pattern: model_copy(update=...) + model_validate
    updated = NoteEvent.model_validate(n3.model_copy(update={"velocity": 96}).model_dump())
    assert updated.velocity == 96


def test_fx1_3_structure_map_and_candidate_note_graph_rebuilt_at_import() -> None:
    """FX1.3: Forward-referenced models are already rebuilt at module import time."""
    assert StructureMap.__pydantic_complete__ is True
    assert CandidateNoteGraph.__pydantic_complete__ is True
    assert "properties" in StructureMap.model_json_schema()
    assert "properties" in CandidateNoteGraph.model_json_schema()


def test_fx1_4a_frozen_camel_model_unified() -> None:
    """FX1.4 & R1-04: FrozenCamelModel inherits CamelModel strict config with frozen=True."""
    class _SampleFrozen(FrozenCamelModel):
        rmsDb: float
        xmlPath: str = "a.xml"

    assert FrozenCamelModel.model_config.get("frozen") is True
    assert FrozenCamelModel.model_config.get("allow_inf_nan") is False
    assert FrozenCamelModel.model_config.get("extra") == "forbid"
    assert FrozenCamelModel.model_config.get("validate_assignment") is True

    with pytest.raises(ValidationError):
        _SampleFrozen(rmsDb=float("nan"))
    with pytest.raises(ValidationError):
        _SampleFrozen(rmsDb=-12.0, unknownField=1)  # type: ignore[call-arg]

    obj = _SampleFrozen(rms_db=-12.0)  # type: ignore[call-arg]
    assert obj.rmsDb == -12.0
    assert obj.model_dump() == {"rms_db": -12.0, "xml_path": "a.xml"}
    with pytest.raises(ValidationError):
        obj.rmsDb = -6.0  # type: ignore[misc]


def test_fx1_4b_acronym_snake_alias_contract() -> None:
    """FX1.4 & R1-03/R1-04: _camelToSnakeAlias splits acronyms and documents deltaJRob -> delta_j_rob."""
    expected = {
        "RMSDb": "rms_db",
        "XMLPath": "xml_path",
        "CQTConfig": "cqt_config",
        "topKMatches": "top_k_matches",
        "topKDirtyBars": "top_k_dirty_bars",
        "raw20msEnvCorr": "raw_20ms_env_corr",
        "familyOnehot5": "family_onehot_5",
        "stage2Iterations": "stage2_iterations",
        "hallRt60Sec": "hall_rt60_sec",
        "deltaJRob": "delta_j_rob",  # R1-03: canonical 2-pass snake wire key
    }
    for camel, snake in expected.items():
        assert _camelToSnakeAlias(camel) == snake


def test_fx2_1_note_event_ultra_short_raw_duration_and_red_note_invariant() -> None:
    """FX2.1: Ultra-short notes keep rawDurationSec > 0.0 (roundtrip-safe) & enforce isAdvisoryRedNote <-> source."""
    nShort = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=1.0, offsetSec=1.00001)
    assert nShort.rawDurationSec is not None and nShort.rawDurationSec == pytest.approx(1e-5)
    reloaded = NoteEvent.model_validate(nShort.model_dump())
    assert reloaded.rawDurationSec == nShort.rawDurationSec

    # Valid advisory red note
    nRed = NoteEvent(
        instrumentId="piano_rh",
        midiPitch=64,
        onsetSec=0.0,
        offsetSec=0.5,
        source="advisory_red_imputation",
        isAdvisoryRedNote=True,
    )
    assert nRed.isAdvisoryRedNote is True

    # Contradictory advisory flag <-> source must fail loud
    with pytest.raises(ValidationError):
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=64,
            onsetSec=0.0,
            offsetSec=0.5,
            source="nmf",
            isAdvisoryRedNote=True,
        )
    with pytest.raises(ValidationError):
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=64,
            onsetSec=0.0,
            offsetSec=0.5,
            source="advisory_red_imputation",
            isAdvisoryRedNote=False,
        )


def test_fx2_2_positive_guards_on_graph_structure_audio_and_mixer() -> None:
    """FX2.2: tempoBpm, timeSigNum, timeSigDen, sampleRate, channels, durationSec require > 0; MixerSolution guards."""
    with pytest.raises(ValidationError):
        CandidateNoteGraph(presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, timeSigDen=0)
    with pytest.raises(ValidationError):
        CandidateNoteGraph(presetName="solo_piano", durationSec=4.0, tempoBpm=0.0)
    with pytest.raises(ValidationError):
        CandidateNoteGraph(presetName="solo_piano", durationSec=0.0, tempoBpm=120.0)
    with pytest.raises(ValidationError):
        CandidateNoteGraph(presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, timeSigNum=0)
    with pytest.raises(ValidationError):
        AudioMetadata(sourcePath=Path("a.wav"), durationSec=1.0, sampleRate=0, channels=1)
    with pytest.raises(ValidationError):
        AudioMetadata(sourcePath=Path("a.wav"), durationSec=0.0, sampleRate=44100, channels=1)
    with pytest.raises(ValidationError):
        AudioMetadata(sourcePath=Path("a.wav"), durationSec=1.0, sampleRate=44100, channels=0)
    with pytest.raises(ValidationError):
        StructureMap(
            sourcePath=Path("a.wav"),
            durationSec=4.0,
            sampleRate=0,
            globalTempoBpm=120.0,
            segments=[],
        )
    with pytest.raises(ValidationError):
        StructureMap(
            sourcePath=Path("a.wav"),
            durationSec=4.0,
            sampleRate=44100,
            globalTempoBpm=0.0,
            segments=[],
        )
    with pytest.raises(ValidationError):
        StructureMap(
            sourcePath=Path("a.wav"),
            durationSec=4.0,
            sampleRate=44100,
            globalTempoBpm=120.0,
            globalTimeSigDen=0,
            segments=[],
        )
    with pytest.raises(ValidationError):
        MixerSolution(instrumentGains={"violin": -0.5})
    with pytest.raises(ValidationError):
        MixerSolution(predictedErrorBefore=-0.1)


def test_fx2_3_range_and_direction_validators_across_event_and_window_models() -> None:
    """FX2.3: QuantizedSlot, HairpinEvent, TempoCurveEvent, RopeSlice, ResidualBar, SegmentStructure, BeatWindow."""
    with pytest.raises(ValidationError):
        QuantizedSlot(instrumentId="piano_rh", midiPitch=60, startDiv=96, endDiv=48)
    with pytest.raises(ValidationError):
        QuantizedSlot(instrumentId="piano_rh", midiPitch=60, startDiv=24, endDiv=24)

    with pytest.raises(ValidationError):
        HairpinEvent(instrumentId="piano_rh", wedgeType="crescendo", startSec=10.0, endSec=2.0)

    with pytest.raises(ValidationError):
        TempoCurveEvent(label="rit.", startSec=0.0, endSec=2.0, startBpm=100.0, endBpm=150.0)
    with pytest.raises(ValidationError):
        TempoCurveEvent(label="accel.", startSec=0.0, endSec=2.0, startBpm=120.0, endBpm=90.0)
    with pytest.raises(ValidationError):
        TempoCurveEvent(label="rit.", startSec=3.0, endSec=1.0, startBpm=120.0, endBpm=90.0)

    with pytest.raises(ValidationError):
        RopeSlice(sliceIndex=0, startMeasure=5, endMeasure=2, startSec=0.0, endSec=2.0)
    with pytest.raises(ValidationError):
        RopeSlice(sliceIndex=0, startMeasure=1, endMeasure=2, startSec=4.0, endSec=2.0)

    with pytest.raises(ValidationError):
        ResidualBar(measureNumber=0, startSec=0.0, endSec=2.0, cqtResidual=0.1, confidence=0.8)
    with pytest.raises(ValidationError):
        ResidualBar(measureNumber=1, startSec=0.0, endSec=2.0, cqtResidual=-1.0, confidence=0.8)
    with pytest.raises(ValidationError):
        ResidualBar(measureNumber=1, startSec=2.0, endSec=1.0, cqtResidual=0.1, confidence=0.8)
    with pytest.raises(ValidationError):
        ResidualBar(measureNumber=1, startSec=0.0, endSec=2.0, cqtResidual=0.1, confidence=1.5)

    with pytest.raises(ValidationError):
        BeatWindow(windowIndex=0, startBeat=0.0, endBeat=4.0, startSec=2.0, endSec=2.0, label="1/4-4/4")
    with pytest.raises(ValidationError):
        SegmentStructure(segmentIndex=0, startSec=5.0, endSec=2.0, tempoBpm=120.0)


def test_fx3_1_pedal_cc66_sostenuto_and_cc_type_sync() -> None:
    """FX3.1: CC66 sostenuto supported; single-sided cc/type syncs; explicit contradiction fails loud."""
    pUna = PedalEvent(ccNumber=67, startSec=0.0, endSec=1.0)
    assert pUna.ccNumber == 67 and pUna.pedalType == "una_corda"

    pUna2 = PedalEvent(pedalType="una_corda", startSec=0.0, endSec=1.0)
    assert pUna2.ccNumber == 67 and pUna2.pedalType == "una_corda"

    pSost = PedalEvent(ccNumber=66, pedalType="sostenuto", startSec=0.0, endSec=1.0)
    assert pSost.ccNumber == 66 and pSost.pedalType == "sostenuto"

    pSostAuto = PedalEvent(ccNumber=66, startSec=0.0, endSec=1.0)
    assert pSostAuto.pedalType == "sostenuto"

    with pytest.raises(ValidationError):
        PedalEvent(ccNumber=67, pedalType="sustain", startSec=0.0, endSec=1.0)
    with pytest.raises(ValidationError):
        PedalEvent(ccNumber=64, pedalType="sostenuto", startSec=0.0, endSec=1.0)


def test_fx3_2_preset_unique_ids_percussion_detail_tail_and_quintuplet_grid() -> None:
    """FX3.2: unique non-empty preset IDs, percussion clef, maxPolyphony, DeTailRecord.tailCqtNorm & 1/20 grid."""
    vln = InstrumentSpec(
        id="violin",
        name="Violin",
        abbreviation="Vln.",
        family="strings",
        musicxmlSound="strings.violin",
        midiProgram=41,
        midiMin=55,
        midiMax=103,
        maxPolyphony=4,
    )
    assert vln.maxPolyphony == 4

    perc = InstrumentSpec(
        id="timpani",
        name="Timpani",
        abbreviation="Timp.",
        family="percussion",
        musicxmlSound="drum.timpani",
        midiProgram=48,
        clefSign="percussion",
        midiMin=12,
        midiMax=120,
    )
    assert perc.clefSign == "percussion"

    with pytest.raises(ValidationError):
        InstrumentSpec(
            id="",
            name="Bad",
            abbreviation="B",
            family="strings",
            musicxmlSound="strings.violin",
            midiProgram=41,
            midiMin=55,
            midiMax=80,
        )
    with pytest.raises(ValidationError):
        InstrumentationPreset(name="empty", instruments=[])
    with pytest.raises(ValidationError):
        InstrumentationPreset(name="dup", instruments=[vln, vln.model_copy()])

    rec = DeTailRecord(
        instrumentId="violin",
        midiPitch=60,
        spectralCentroidHz=800.0,
        attackRms=0.2,
        sustainRms=0.15,
        tailDecaySec=0.5,
        tailCqtNorm=0.04,
    )
    assert rec.nCqtBins == 264 and rec.nCqtBins == CQTConfig().nBins and rec.tailCqtNorm == 0.04

    slot = QuantizedSlot(instrumentId="piano_rh", midiPitch=60, startDiv=0, endDiv=24, gridName="1/20")
    assert slot.gridName == "1/20"

    # Existing shipped presets MUST remain 100% loadable
    for pName in ("solo_piano", "chamber_strings", "full_orchestra"):
        preset = loadPreset(pName)
        assert len(preset.instruments) >= 1


def test_fx3_3_ssot_dynamics_hall_profile_and_form_marker_placement() -> None:
    """FX3.3: SSOT DYNAMICS_ORDER_8/DynamicLevel/ArticulationType, hallProfile dict[str, Any], FormMarkerEvent placement."""
    from engine import Schema as schemaMod

    assert schemaMod.DYNAMICS_ORDER_8 == ("ppp", "pp", "p", "mp", "mf", "f", "ff", "fff")
    assert hasattr(schemaMod, "DynamicLevel") and hasattr(schemaMod, "ArticulationType")

    g = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=4.0,
        tempoBpm=120.0,
        hallProfile={"ok": True, "vals": [1, 2], "opt": None},
    )
    assert g.hallProfile == {"ok": True, "vals": [1, 2], "opt": None}

    assert FormMarkerEvent(measureNumber=96, markerType="final_barline").placement == "right"
    assert FormMarkerEvent(measureNumber=4, markerType="fermata").placement == "right"
    assert FormMarkerEvent(measureNumber=8, markerType="repeat_end").placement == "right"
    assert FormMarkerEvent(measureNumber=5, markerType="double_barline", placement="left").placement == "left"
    assert FormMarkerEvent(measureNumber=1, markerType="repeat_start").placement == "left"


def test_rf1_r1_02_dict_any_rejects_nested_non_finite_floats() -> None:
    """R1-02: Recursive no-NaN/Inf guard covers hallProfile, sphereProfile, globalControllerReport, featureRoutingPlan."""
    badPayloads = [
        {"rt60": float("nan")},
        {"nested": {"vals": [1.0, float("inf")]}},
        {"tup": (0.5, float("-inf"))},
    ]
    for fieldName in ("hallProfile", "sphereProfile", "globalControllerReport", "featureRoutingPlan"):
        for payload in badPayloads:
            with pytest.raises(ValidationError):
                CandidateNoteGraph(presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, **{fieldName: payload})

    g = CandidateNoteGraph(presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, hallProfile={"rt60": 1.2})
    with pytest.raises(ValidationError):
        g.hallProfile = {"rt60": float("nan")}
    assert g.hallProfile == {"rt60": 1.2}


def test_rf1_r1_05_key_fifths_and_confidence_bounds() -> None:
    """R1-05: keyFifths/globalKeyFifths in [-7, 7] and keyConfidence/globalKeyConfidence in [0.0, 1.0]."""
    assert SegmentStructure(segmentIndex=0, startSec=0.0, endSec=2.0, tempoBpm=120.0, keyFifths=-7, keyConfidence=0.0).keyFifths == -7
    assert SegmentStructure(segmentIndex=0, startSec=0.0, endSec=2.0, tempoBpm=120.0, keyFifths=7, keyConfidence=1.0).keyConfidence == 1.0

    for badFifths in (-8, 8, 99):
        with pytest.raises(ValidationError):
            SegmentStructure(segmentIndex=0, startSec=0.0, endSec=2.0, tempoBpm=120.0, keyFifths=badFifths)
        with pytest.raises(ValidationError):
            StructureMap(sourcePath=Path("a.wav"), durationSec=4.0, sampleRate=44100, globalTempoBpm=120.0, globalKeyFifths=badFifths, segments=[])
        with pytest.raises(ValidationError):
            CandidateNoteGraph(presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, keyFifths=badFifths)

    for badConf in (-0.01, 1.01, 5.0):
        with pytest.raises(ValidationError):
            SegmentStructure(segmentIndex=0, startSec=0.0, endSec=2.0, tempoBpm=120.0, keyConfidence=badConf)
        with pytest.raises(ValidationError):
            StructureMap(sourcePath=Path("a.wav"), durationSec=4.0, sampleRate=44100, globalTempoBpm=120.0, globalKeyConfidence=badConf, segments=[])


def test_rf1_r1_06_non_negative_guards_six_models() -> None:
    """R1-06: Non-negative bounds across AudioMetadata, BeatWindow, DeTailRecord, CandidateNoteGraph, RopeSlice, RecoveryResult."""
    with pytest.raises(ValidationError):
        AudioMetadata(sourcePath=Path("a.wav"), durationSec=1.0, sampleRate=44100, channels=2, bitRate=-100)
    with pytest.raises(ValidationError):
        BeatWindow(windowIndex=-1, startBeat=0.0, endBeat=4.0, startSec=0.0, endSec=2.0, label="1/4-4/4")
    with pytest.raises(ValidationError):
        BeatWindow(windowIndex=0, startBeat=4.0, endBeat=1.0, startSec=0.0, endSec=2.0, label="bad")

    baseRec = dict(instrumentId="violin", midiPitch=60, spectralCentroidHz=500.0, attackRms=0.2, sustainRms=0.1, tailDecaySec=0.3)
    for badField in ("spectralCentroidHz", "attackRms", "sustainRms", "tailDecaySec"):
        with pytest.raises(ValidationError):
            DeTailRecord(**{**baseRec, badField: -0.1})

    with pytest.raises(ValidationError):
        CandidateNoteGraph(presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, nmfReconstructionError=-1.0)
    with pytest.raises(ValidationError):
        CandidateNoteGraph(presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, instrumentGains={"piano_rh": -0.5})
    with pytest.raises(ValidationError):
        RopeSlice(sliceIndex=-1, startMeasure=1, endMeasure=2, startSec=0.0, endSec=2.0)
    with pytest.raises(ValidationError):
        RopeSlice(sliceIndex=0, startMeasure=1, endMeasure=2, startSec=0.0, endSec=2.0, iterations=-1)

    struct = StructureMap(sourcePath=Path("a.wav"), durationSec=4.0, sampleRate=44100, globalTempoBpm=120.0, segments=[])
    with pytest.raises(ValidationError):
        RecoveryResult(inputAudio=Path("a.wav"), musicxmlPath=Path("a.xml"), structure=struct, noteCount=-5)
    with pytest.raises(ValidationError):
        RecoveryResult(inputAudio=Path("a.wav"), musicxmlPath=Path("a.xml"), structure=struct, noteCount=0, elapsedSec=-2.0)


def test_rf1_r1_07_r1_10_hairpin_direction_and_note_refiner_purge() -> None:
    """R1-07 & R1-10: HairpinEvent rejects inverted dynamics, defaults diminuendo to f->p; NoteEvent rejects 'refiner'."""
    with pytest.raises(ValidationError):
        HairpinEvent(instrumentId="piano_rh", wedgeType="crescendo", startSec=0.0, endSec=2.0, startDynamic="ff", endDynamic="pp")
    with pytest.raises(ValidationError):
        HairpinEvent(instrumentId="piano_rh", wedgeType="diminuendo", startSec=0.0, endSec=2.0, startDynamic="pp", endDynamic="ff")

    # Equal dynamic (ScoreParsers/sub-band wedge) & omitted diminuendo defaults must remain valid
    hpEq = HairpinEvent(instrumentId="piano_rh", wedgeType="crescendo", startSec=0.0, endSec=2.0, startDynamic="mf", endDynamic="mf")
    assert hpEq.startDynamic == "mf" and hpEq.endDynamic == "mf"
    hpDim = HairpinEvent(instrumentId="piano_rh", wedgeType="diminuendo", startSec=0.0, endSec=2.0)
    assert hpDim.startDynamic == "f" and hpDim.endDynamic == "p"

    # R1-10 & RF2-01: Both NoteEvent.source and PedalEvent.source reject purged 'refiner' literal
    with pytest.raises(ValidationError):
        NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=1.0, source="refiner")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        PedalEvent(ccNumber=67, startSec=0.0, endSec=1.0, source="refiner")  # type: ignore[arg-type]


def test_rf1_r1_09_whitespace_id_strip_and_form_marker_mutation() -> None:
    """R1-09: Whitespace-only IDs fail loud across models & FormMarkerEvent resets default placement on markerType change."""
    with pytest.raises(ValidationError):
        InstrumentSpec(id="   ", name="Violin", abbreviation="Vln.", family="strings", musicxmlSound="strings.violin", midiProgram=41, midiMin=55, midiMax=103)
    with pytest.raises(ValidationError):
        NoteEvent(instrumentId=" \t ", midiPitch=60, onsetSec=0.0, offsetSec=1.0)
    with pytest.raises(ValidationError):
        DeTailRecord(instrumentId="  ", midiPitch=60, spectralCentroidHz=500.0, attackRms=0.1, sustainRms=0.1, tailDecaySec=0.2)
    with pytest.raises(ValidationError):
        HairpinEvent(instrumentId="   ", wedgeType="crescendo", startSec=0.0, endSec=1.0)
    with pytest.raises(ValidationError):
        ExpressionEvent(instrumentId="piano_rh", measureNumber=1, text="   ")
    with pytest.raises(ValidationError):
        OctaveShiftEvent(instrumentId="  ", shiftType="8va", startSec=0.0, endSec=1.0)
    with pytest.raises(ValidationError):
        QuantizedSlot(instrumentId="  ", midiPitch=60, startDiv=0, endDiv=24)
    with pytest.raises(ValidationError):
        CandidateNoteGraph(presetName="   ", durationSec=4.0, tempoBpm=120.0)

    assert NoteEvent(instrumentId=" piano_rh ", midiPitch=60, onsetSec=0.0, offsetSec=1.0).instrumentId == "piano_rh"

    fm = FormMarkerEvent(measureNumber=96, markerType="final_barline")
    assert fm.placement == "right"
    fm.markerType = "repeat_start"
    assert fm.placement == "left"
    fm.markerType = "fermata"
    assert fm.placement == "right"

    fmExplicit = FormMarkerEvent(measureNumber=5, markerType="double_barline", placement="left")
    fmExplicit.markerType = "fermata"
    assert fmExplicit.placement == "left"


def test_rf2_01_reject_bool_in_numeric_fields() -> None:
    """[RF2-01] CamelModel rejects bool coercion on int/float musical fields while allowing real bool fields."""
    for badKw in (
        {"midiPitch": True},
        {"velocity": True},
        {"voice": True},
        {"onsetSec": False},
        {"offsetSec": True},
        {"confidence": True},
    ):
        base = dict(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=1.0, velocity=80)
        with pytest.raises(ValidationError):
            NoteEvent(**{**base, **badKw})  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        CandidateNoteGraph(presetName="solo_piano", durationSec=True, tempoBpm=120.0)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        CandidateNoteGraph(presetName="solo_piano", durationSec=4.0, tempoBpm=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        DeTailRecord(instrumentId="violin", midiPitch=60, sampleRate=True, nCqtBins=264, spectralCentroidHz=500.0, attackRms=0.1, sustainRms=0.1, tailDecaySec=0.2)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        DeTailRecord(instrumentId="violin", midiPitch=60, sampleRate=44100, nCqtBins=True, spectralCentroidHz=500.0, attackRms=0.1, sustainRms=0.1, tailDecaySec=0.2)  # type: ignore[arg-type]

    # Real bool fields (e.g. isAdvisoryRedNote, mixerBypassed) remain valid
    okNote = NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=1.0, isAdvisoryRedNote=True, source="advisory_red_imputation")
    assert okNote.isAdvisoryRedNote is True


def test_b5b_02_soft_dna_summary_leaf_frozen_and_graph_carrier() -> None:
    """[B5B-02] SoftDnaSummary(FrozenCamelModel) in SchemaBase & re-exported in Schema + CandidateNoteGraph.softDnaSummary."""
    from engine.Schema import SoftDnaSummary as SchemaSoftDnaSummary
    from engine.SchemaBase import SoftDnaSummary

    assert SchemaSoftDnaSummary is SoftDnaSummary
    defaultS = SoftDnaSummary()
    assert defaultS.dominantStyle == "unknown"
    assert defaultS.alphaBar == 0.0
    assert defaultS.chromaticTolerance == 0.35
    assert defaultS.barAlphas == {} and defaultS.barStyles == {}

    s = SoftDnaSummary(
        dominantStyle="chopin", alphaBar=0.353, chromaticTolerance=0.52,
        barAlphas={1: 0.30, 2: 0.40}, barStyles={1: "chopin", 2: "chopin"},
    )
    with pytest.raises(ValidationError):
        s.alphaBar = 0.9  # type: ignore[misc]
    with pytest.raises(ValidationError):
        SoftDnaSummary(barAlphas={1: 1.5})
    with pytest.raises(ValidationError):
        SoftDnaSummary(barAlphas={1: float("nan")})
    with pytest.raises(ValidationError):
        SoftDnaSummary(alphaBar=-0.1)

    dumped = s.model_dump()
    assert dumped["dominant_style"] == "chopin" and dumped["alpha_bar"] == pytest.approx(0.353)
    assert SoftDnaSummary.model_validate(dumped) == s

    g = CandidateNoteGraph(presetName="solo_piano", durationSec=4.0, tempoBpm=120.0, softDnaSummary=s)
    assert g.softDnaSummary == s
    assert CandidateNoteGraph.model_validate(g.model_dump()).softDnaSummary == s

