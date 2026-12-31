"""Unit tests for lean Circle-2 `ConductorPass` (`_NoteTimeIndex`, family promotion, hairpins)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from engine.conductor.ConductorPass import (
    _NoteTimeIndex,
    _consolidateHairpins,
    _promoteFamilyDynamics,
    runConductorPass,
)
from engine.Config import ConductorConfig, loadPreset
from engine.Schema import CandidateNoteGraph, NoteEvent


def _inst(instId: str, fam: str) -> SimpleNamespace:
    return SimpleNamespace(id=instId, family=fam)


def _note(instId: str, onset: float, offset: float, pitch: int = 64, dyn: str = "mf", voice: int = 1) -> NoteEvent:
    return NoteEvent(
        instrumentId=instId, midiPitch=pitch, onsetSec=onset, offsetSec=offset, dynamic=dyn, voice=voice,  # type: ignore[arg-type]
    )


def test_note_time_index_ignores_unregistered_instruments() -> None:
    preset = SimpleNamespace(instruments=[_inst("flute_1", "woodwinds"), _inst("violin_1", "strings")])
    notes = [_note("flute_1", 0.0, 1.0, 72), _note("timpani", 0.2, 0.8, 45)]
    idx = _NoteTimeIndex(notes, preset)  # type: ignore[arg-type]
    wwHits = [notes[i].instrumentId for i in idx.queryFamilyIndices(0.0, 1.0, "woodwinds")]
    strHits = idx.queryFamilyIndices(0.0, 1.0, "strings")
    assert wwHits == ["flute_1"]
    assert strHits == []


def test_promote_protects_tutti_crescendo_and_soloist_and_promotes_outlier() -> None:
    chamber = loadPreset("chamber_strings")
    cfg = ConductorConfig()

    tuttiNotes = [
        _note(instId, k * 0.5, k * 0.5 + 0.45, pitch=pitch, dyn=d)
        for instId, pitch in [("violin", 76), ("viola", 64), ("cello", 48), ("contrabass", 36)]
        for k, d in enumerate(["p", "mp", "mf", "f"])
    ]
    outTutti, promosTutti = _promoteFamilyDynamics(tuttiNotes, _NoteTimeIndex(tuttiNotes, chamber), 0.5, 4.0, cfg)
    assert promosTutti == 0
    assert [n.dynamic for n in outTutti if n.instrumentId == "violin"] == ["p", "mp", "mf", "f"]

    soloNotes = [
        _note("violin", 0.0, 1.8, 79, dyn="f"),
        _note("viola", 0.0, 1.8, 64, dyn="mp"),
        _note("cello", 0.0, 1.8, 48, dyn="mp"),
        _note("contrabass", 0.0, 1.8, 36, dyn="mp"),
    ]
    outSolo, promosSolo = _promoteFamilyDynamics(soloNotes, _NoteTimeIndex(soloNotes, chamber), 0.5, 4.0, cfg)
    assert promosSolo == 0 and outSolo[0].dynamic == "f"

    laggingNotes = [
        _note("violin", 0.0, 1.8, 79, dyn="f"),
        _note("viola", 0.0, 1.8, 64, dyn="f"),
        _note("cello", 0.0, 1.8, 48, dyn="f"),
        _note("contrabass", 0.0, 1.8, 36, dyn="mp"),
    ]
    outLag, promosLag = _promoteFamilyDynamics(laggingNotes, _NoteTimeIndex(laggingNotes, chamber), 0.5, 4.0, cfg)
    assert promosLag == 1 and outLag[3].dynamic == "f"


def test_supports_full_8_level_hairpins_and_chordal_voice2() -> None:
    chamber = loadPreset("chamber_strings")
    cfg = ConductorConfig()
    ramp8 = [
        _note("violin", k * 0.4, k * 0.4 + 0.35, 72 + k, dyn=d)
        for k, d in enumerate(["ppp", "pp", "p", "mp", "mf", "f", "ff", "fff"])
    ]
    hps = _consolidateHairpins(ramp8, _NoteTimeIndex(ramp8, chamber), chamber, 0.5, cfg)
    assert len(hps) >= 1 and all(h.wedgeType == "crescendo" for h in hps)
    assert hps[0].startDynamic == "ppp" and hps[-1].endDynamic == "fff"

    piano = loadPreset("solo_piano")
    chordRamp = [
        _note("piano_rh", k * 0.5, k * 0.5 + 0.45, pitch=p, dyn=(topD if p == 76 else innerD), voice=2)
        for k, (topD, innerD) in enumerate([("mp", "p"), ("mf", "mp"), ("f", "mf"), ("ff", "f")])
        for p in (76, 72, 67)
    ]
    graph = CandidateNoteGraph(presetName=piano.name, durationSec=4.0, tempoBpm=120.0, timeSigNum=4, timeSigDen=4, notes=chordRamp)
    _, report = runConductorPass(graph, piano, cfg=cfg)
    assert len(report.hairpins) >= 1 and report.hairpins[0].wedgeType == "crescendo"
    assert report.hairpins[0].startDynamic == "mp" and report.hairpins[0].endDynamic == "ff"

    with pytest.raises(ValueError):
        runConductorPass(graph.model_copy(update={"timeSigDen": 0}), piano, cfg=cfg)
    with pytest.raises(ValueError):
        runConductorPass(graph.model_copy(update={"tempoBpm": float("nan")}), piano, cfg=cfg)


def test_emits_hidden_hairpins_for_1rank_transitions_and_visible_or_hidden_velocity_swells() -> None:
    """1-rank gradual transitions emit hidden=True hairpins; intra-phrase velocity ramps emit visible (>=20) or hidden (12..19)."""
    cello = loadPreset("solo_cello")
    cfg = ConductorConfig()
    # 1-rank ramp mp -> mf across 1.5s -> hidden=True crescendo
    oneRankNotes = [
        NoteEvent(instrumentId="cello", midiPitch=50 + k, onsetSec=k * 0.5, offsetSec=k * 0.5 + 0.45, velocity=80, dynamic=d)
        for k, d in enumerate(["mp", "mp", "mp", "mf"])
    ]
    gOne = CandidateNoteGraph(presetName=cello.name, durationSec=3.0, tempoBpm=100.0, timeSigNum=3, timeSigDen=4, notes=oneRankNotes)
    _, repOne = runConductorPass(gOne, cello, cfg=cfg, enableCircle2FamilyPromotion=False)
    assert len(repOne.hairpins) == 1
    assert repOne.hairpins[0].wedgeType == "crescendo" and repOne.hairpins[0].hidden is True

    # Constant printed dynamic 'mf' with strong +28 velocity swell across 1.5s -> visible (hidden=False) crescendo
    strongSwell = [
        NoteEvent(instrumentId="cello", midiPitch=50 + k, onsetSec=k * 0.35, offsetSec=k * 0.35 + 0.32, velocity=76 + k * 7, dynamic="mf")
        for k in range(5)
    ]
    gStrong = CandidateNoteGraph(presetName=cello.name, durationSec=3.0, tempoBpm=100.0, timeSigNum=3, timeSigDen=4, notes=strongSwell)
    _, repStrong = runConductorPass(gStrong, cello, cfg=cfg, enableCircle2FamilyPromotion=False)
    assert len(repStrong.hairpins) == 1
    assert repStrong.hairpins[0].wedgeType == "crescendo" and repStrong.hairpins[0].hidden is False

    # Constant printed dynamic 'mf' with subtle +15 velocity swell across 1.5s -> hidden (hidden=True) crescendo
    subtleSwell = [
        NoteEvent(instrumentId="cello", midiPitch=50 + k, onsetSec=k * 0.35, offsetSec=k * 0.35 + 0.32, velocity=76 + k * 4, dynamic="mf")
        for k in range(5)
    ]
    gSubtle = CandidateNoteGraph(presetName=cello.name, durationSec=3.0, tempoBpm=100.0, timeSigNum=3, timeSigDen=4, notes=subtleSwell)
    _, repSubtle = runConductorPass(gSubtle, cello, cfg=cfg, enableCircle2FamilyPromotion=False)
    assert len(repSubtle.hairpins) == 1
    assert repSubtle.hairpins[0].wedgeType == "crescendo" and repSubtle.hairpins[0].hidden is True
