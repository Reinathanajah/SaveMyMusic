from __future__ import annotations

import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

import engine.export.MusicXMLWriter as writerMod
from engine.Config import ExportConfig, loadPreset
from engine.export.MusicXMLWriter import (
    BatchExportSpec,
    _assertTrackAFirewall,
    _maybeApplyAcousticLayer,
    applyRedNotePlaybackPolicyToMscz,
    exportCandidateGraphBatch,
    writeMusicxmlScore,
)
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent, QuantizedSlot
from tests._xml_helpers import parseXmlRootNoNs


def _makeSyntheticMscz(dst: Path, mscxXml: str, extraFiles: dict[str, bytes] | None = None) -> Path:
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        zi = zipfile.ZipInfo("score.mscx", date_time=(2024, 5, 6, 7, 8, 9))
        zi.compress_type = zipfile.ZIP_DEFLATED
        zi.external_attr = 0o100644 << 16
        zi.comment = b"mscx-meta"
        zout.writestr(zi, mscxXml.encode("utf-8"))
        for name, payload in (extraFiles or {}).items():
            zi2 = zipfile.ZipInfo(name, date_time=(2024, 5, 6, 7, 8, 9))
            zi2.compress_type = zipfile.ZIP_DEFLATED
            zi2.external_attr = (0o040755 << 16) | 0x10 if name.endswith("/") else (0o100644 << 16)
            zout.writestr(zi2, payload)
    return dst


def test_fx168_1_fail_loud_red_mute_strict_firewall_and_playback_sync(tmp_path: Path) -> None:
    """FX168.1: Fail-loud applyRedNotePlaybackPolicyToMscz, strict _assertTrackAFirewall, & XML playback parity."""
    # (a) Corrupt .mscz & invalid policy string MUST fail loud (no silent fail-open!)
    badZip = tmp_path / "corrupt.mscz"
    badZip.write_bytes(b"NOT_A_ZIP")
    with pytest.raises((zipfile.BadZipFile, ValueError)):
        applyRedNotePlaybackPolicyToMscz(badZip, redNotePlayback="off")

    noMscxZip = tmp_path / "no_mscx.mscz"
    with zipfile.ZipFile(noMscxZip, "w") as zout:
        zout.writestr("META-INF/container.xml", b"<container/>")
    with pytest.raises(ValueError, match="mscx"):
        applyRedNotePlaybackPolicyToMscz(noMscxZip, redNotePlayback="off")

    validMscz = _makeSyntheticMscz(
        tmp_path / "no_red.mscz",
        "<museScore><Score><Staff><Measure><voice><Chord><Note><pitch>60</pitch></Note></Chord></voice></Measure></Staff></Score></museScore>",
    )
    # Typo policy MUST fail loud instead of silently returning 0!
    with pytest.raises(ValueError):
        applyRedNotePlaybackPolicyToMscz(validMscz, redNotePlayback="OFF")

    # Expected red notes missing from .mscz MUST fail loud (closes silent fail-open!)
    with pytest.raises(RuntimeError):
        applyRedNotePlaybackPolicyToMscz(validMscz, redNotePlayback="off", expectedMinRedNotes=1)

    # Reversible "on" restores <play>1</play> on previously muted red note
    redMscz = _makeSyntheticMscz(
        tmp_path / "red.mscz",
        "<museScore><Score><Staff><Measure><voice><Chord><Note><color r='204' g='0' b='0' a='255'/><pitch>60</pitch></Note></Chord></voice></Measure></Staff></Score></museScore>",
    )
    assert applyRedNotePlaybackPolicyToMscz(redMscz, redNotePlayback="off", expectedMinRedNotes=1) == 1
    assert applyRedNotePlaybackPolicyToMscz(redMscz, redNotePlayback="on") == 0
    with zipfile.ZipFile(redMscz, "r") as zin:
        assert "<play>1</play>" in zin.read("score.mscx").decode("utf-8")

    # (b) Strict _assertTrackAFirewall catches red notes via source='advisory_red_imputation', advisoryReason, AND quantizedSlots!
    gSourceLeak = CandidateNoteGraph.model_construct(
        presetName="solo_piano",
        durationSec=2.0,
        tempoBpm=120.0,
        notes=[NoteEvent.model_construct(instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=0.5, isAdvisoryRedNote=False, source="advisory_red_imputation", advisoryReason=None, advisoryConfidence=None)],
        quantizedSlots=[],
    )
    with pytest.raises(AssertionError, match="Track-A Firewall"):
        _assertTrackAFirewall(gSourceLeak, editorialUrtext=False)

    gReasonLeak = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=2.0,
        tempoBpm=120.0,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=72, onsetSec=0.0, offsetSec=0.5, isAdvisoryRedNote=False, advisoryReason="motif_gap")],
    )
    with pytest.raises(AssertionError, match="Track-A Firewall"):
        _assertTrackAFirewall(gReasonLeak, editorialUrtext=False)

    gSlotLeak = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=2.0,
        tempoBpm=120.0,
        quantizedSlots=[QuantizedSlot(instrumentId="piano_rh", midiPitch=72, startDiv=0, endDiv=24, gridName="1/16", isAdvisoryRedNote=True)],
    )
    with pytest.raises(AssertionError, match="Track-A Firewall"):
        _assertTrackAFirewall(gSlotLeak, editorialUrtext=False)

    # (c) XML playback parity when editorialUrtext=True & redNotePlayback="off" (no dynamics attr added!)
    preset = loadPreset("solo_piano")
    xmlOut = writeMusicxmlScore(
        gSlotLeak, preset, tmp_path / "urtext_sync.musicxml",
        exportCfg=ExportConfig(redNotePlayback="off"), editorialUrtext=True,
    )
    root = parseXmlRootNoNs(xmlOut)
    redNote = root.find(".//note[@color='#CC0000']")
    assert redNote is not None and "dynamics" not in redNote.attrib
    assert redNote.find("./play/other-play[@type='mute']") is not None
    mf = root.find("./identification/miscellaneous/miscellaneous-field[@name='savemymusic:red-note-playback']")
    assert mf is not None and mf.text == "off"


def test_fx168_2_divisions_sanitization_atomic_write_vst3_and_all(tmp_path: Path) -> None:
    """FX168.2: Respect ExportConfig.divisionsPerQuarter, reject NaN/Inf leadInSec, sanitize XML 1.0 title, forward VST3 & clean __all__."""
    preset = loadPreset("solo_piano")
    g = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=2.0,
        tempoBpm=120.0,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.5)],
    )

    # (a) Canonical divisionsPerQuarter=24 + sanitize XML 1.0 title; non-24 fails loud (RF2B4-46)
    xml24 = writeMusicxmlScore(
        g, preset, tmp_path / "div24.musicxml",
        title="Bad\x00Title\x0b\x1fClean",
        exportCfg=ExportConfig(divisionsPerQuarter=24),
    )
    root24 = parseXmlRootNoNs(xml24)
    assert root24.findtext(".//attributes/divisions") == "24"
    titleText = root24.findtext("./work/work-title") or ""
    assert "\x00" not in titleText and "\x0b" not in titleText and "\x1f" not in titleText and "BadTitleClean" == titleText
    with pytest.raises(ValueError, match="divisionsPerQuarter"):
        writeMusicxmlScore(g, preset, tmp_path / "div48.musicxml", exportCfg=ExportConfig(divisionsPerQuarter=48))

    # (b) Reject leadInSec = inf / NaN fail-loud
    for badLead in (float("inf"), float("nan"), -0.5):
        gBadLead = CandidateNoteGraph.model_construct(
            presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, leadInSec=badLead,
            timeSigNum=4, timeSigDen=4, keyFifths=0, keyMode="major",
            notes=[], quantizedSlots=[], beatTimesSec=[], hairpins=[], pedals=[], expressions=[],
            tempoChanges=[], tempoCurves=[], octaveShifts=[], formMarkers=[], beatTemposBpm=[],
            beatPlaybackDynamics=[], barLocalKeys={}, sphereProfile=None, hallProfile=None,
        )
        with pytest.raises(ValueError, match="leadInSec"):
            writeMusicxmlScore(gBadLead, preset, tmp_path / "bad_lead.musicxml")

    # (b2) Atomic XML write leaves 0 orphan .tmp files when os.replace fails
    xmlTarget = tmp_path / "atomic_fail.musicxml"
    with patch("engine.export.MusicXMLWriter.os.replace", side_effect=PermissionError("locked")):
        with pytest.raises(PermissionError):
            writeMusicxmlScore(g, preset, xmlTarget)
    assert not xmlTarget.exists() and list(tmp_path.glob("*.musicxml.tmp")) == []

    # (c) _maybeApplyAcousticLayer forwards externalVst3PluginPath (even when sphereProfile/hallProfile are None)
    #     and fails loud if configured path does not exist!
    dummyMscz = tmp_path / "dummy.mscz"
    dummyMscz.write_bytes(b"placeholder")
    missingVst = tmp_path / "missing.vst3"
    with pytest.raises(FileNotFoundError):
        _maybeApplyAcousticLayer(
            dummyMscz, g, preset,
            ExportConfig(applyMusescoreMixerAdapter=True, externalVst3PluginPath=missingVst),
        )

    realVst = tmp_path / "ValhallaRoom.vst3"
    realVst.write_bytes(b"vst3")
    with patch("engine.export.AcousticLayer.applyAcousticLayerToMscz") as mockApply:
        _maybeApplyAcousticLayer(
            dummyMscz, g, preset,
            ExportConfig(applyMusescoreMixerAdapter=True, externalVst3PluginPath=realVst),
        )
        assert mockApply.call_count == 1
        kw = mockApply.call_args.kwargs
        assert kw["externalVst3"] is not None and kw["externalVst3"].vst3Path == realVst

    # (d) Clean __all__ without 20 private re-export leaks
    assert hasattr(writerMod, "__all__")
    assert all(not name.startswith("_") for name in writerMod.__all__)
    assert {"BatchExportSpec", "applyRedNotePlaybackPolicyToMscz", "exportCandidateGraph", "exportCandidateGraphBatch", "writeMusicxmlScore"}.issubset(set(writerMod.__all__))


def test_fx168_3_unique_temp_zipinfo_and_batch_collision_guards(tmp_path: Path) -> None:
    """FX168.3: Preserve ZipInfo metadata with deterministic date, clean temp on failure, & guard batch collisions / empty preset / lockedTotalMeasures<=0."""
    # (a) ZipInfo metadata (external_attr, comment, directory flag) preserved alongside deterministic date_time
    mscz = _makeSyntheticMscz(
        tmp_path / "meta.mscz",
        "<museScore><Score><Staff><Measure><voice><Chord><Note><color r='204' g='0' b='0' a='255'/><pitch>60</pitch></Note></Chord></voice></Measure></Staff></Score></museScore>",
        extraFiles={"Thumbnails/": b"", "Thumbnails/thumbnail.png": b"\x89PNG"},
    )
    assert applyRedNotePlaybackPolicyToMscz(mscz, redNotePlayback="off", expectedMinRedNotes=1) == 1
    with zipfile.ZipFile(mscz, "r") as zin:
        infoByName = {zi.filename: zi for zi in zin.infolist()}
        assert infoByName["score.mscx"].date_time == (2020, 1, 1, 0, 0, 0)
        assert infoByName["score.mscx"].external_attr == (0o100644 << 16), "ZipInfo external_attr lost!"
        assert infoByName["score.mscx"].comment == b"mscx-meta", "ZipInfo comment lost!"
        assert (infoByName["Thumbnails/"].external_attr & 0x10) != 0, "Directory bit 0x10 lost in ZipInfo!"

    # (b) Unique temp file cleaned up on os.replace failure (no static .mscz.tmp orphan)
    mscz2 = _makeSyntheticMscz(
        tmp_path / "fail_replace.mscz",
        "<museScore><Score><Staff><Measure><voice><Chord><Note><color r='204' g='0' b='0' a='255'/><pitch>60</pitch></Note></Chord></voice></Measure></Staff></Score></museScore>",
    )
    with patch("engine.export.MusicXMLWriter.os.replace", side_effect=PermissionError("locked")):
        with pytest.raises(PermissionError):
            applyRedNotePlaybackPolicyToMscz(mscz2, redNotePlayback="off", expectedMinRedNotes=1)
    assert list(tmp_path.glob("*.tmp")) == [], f"Orphan temp file left behind: {list(tmp_path.glob('*.tmp'))}"

    # (c) Batch path collision guard (transactional: fails BEFORE writing first spec!), lockedTotalMeasures<=0, & empty preset
    preset = loadPreset("solo_piano")
    g = CandidateNoteGraph(presetName="solo_piano", durationSec=2.0, tempoBpm=120.0, notes=[])
    dupXml = tmp_path / "dup.musicxml"
    with pytest.raises(ValueError, match="collision"):
        exportCandidateGraphBatch([
            BatchExportSpec(g, preset, dupXml, tmp_path / "a.mscz"),
            BatchExportSpec(g, preset, dupXml, tmp_path / "b.mscz"),
        ])
    assert not dupXml.exists(), "Batch collision was not caught transactionally before disk write!"

    with pytest.raises(ValueError, match="collision"):
        exportCandidateGraphBatch([
            BatchExportSpec(g, preset, tmp_path / "a.musicxml", tmp_path / "same.mscz"),
            BatchExportSpec(g, preset, tmp_path / "b.musicxml", tmp_path / "same.mscz"),
        ])

    with pytest.raises(ValueError, match="lockedTotalMeasures"):
        writeMusicxmlScore(g, preset, tmp_path / "bad_lock.musicxml", lockedTotalMeasures=0)

    emptyPreset = InstrumentationPreset.model_construct(name="empty", description="empty", instruments=[])
    with pytest.raises(ValueError, match="instrument"):
        writeMusicxmlScore(g, emptyPreset, tmp_path / "empty_preset.musicxml")


def test_rf2b4_46_47_divisions_guard_and_postprocess_actual_xml_red_count(tmp_path: Path) -> None:
    """[RF2B4-46/47] Fail loud on divisionsPerQuarter!=24; count expectedMinRedNotes from written XML (not raw graph)."""
    preset = loadPreset("solo_piano")
    gSimple = CandidateNoteGraph(
        presetName="solo_piano", durationSec=2.0, tempoBpm=120.0,
        notes=[NoteEvent(instrumentId="piano_rh", midiPitch=60, onsetSec=0.0, offsetSec=0.5)],
    )
    for badDiv in (12, 16, 48):
        with pytest.raises(ValueError, match="divisionsPerQuarter"):
            writeMusicxmlScore(gSimple, preset, tmp_path / f"bad_{badDiv}.musicxml", exportCfg=ExportConfig(divisionsPerQuarter=badDiv))

    # RF2B4-47 (a): Graph has a red note in Bar 5 (div 384), but lockedTotalMeasures=2 truncates it out of XML -> 0 red notes in XML
    gTruncRed = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=10.0,
        tempoBpm=120.0,
        quantizedSlots=[
            QuantizedSlot(instrumentId="piano_rh", midiPitch=60, startDiv=0, endDiv=96, gridName="1/16", voice=1),
            QuantizedSlot(instrumentId="piano_rh", midiPitch=72, startDiv=384, endDiv=408, gridName="1/16", voice=1, isAdvisoryRedNote=True),
        ],
    )
    msczOut = tmp_path / "trunc_urtext.mscz"

    def _fakeConvert(musicxmlPath, msczPath, musescorePath=None):
        return _makeSyntheticMscz(
            Path(msczPath),
            "<museScore><Score><Staff><Measure><voice><Chord><Note><pitch>60</pitch></Note></Chord></voice></Measure></Staff></Score></museScore>",
        )

    with patch("engine.export.MusicXMLWriter.convertMusicxmlToMscz", side_effect=_fakeConvert):
        xmlPath, msczRes = writerMod.exportCandidateGraph(
            gTruncRed, preset, tmp_path / "trunc_urtext.musicxml", outMscz=msczOut,
            lockedTotalMeasures=2, editorialUrtext=True,
        )
    assert xmlPath.exists() and msczRes == msczOut.resolve()

    # RF2B4-47 (b): When XML actually writes 2 red notes, .mscz having only 1 red note MUST still fail loud RuntimeError!
    gTwoRed = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=2.0,
        tempoBpm=120.0,
        quantizedSlots=[
            QuantizedSlot(instrumentId="piano_rh", midiPitch=72, startDiv=0, endDiv=24, gridName="1/16", voice=1, isAdvisoryRedNote=True),
            QuantizedSlot(instrumentId="piano_rh", midiPitch=76, startDiv=24, endDiv=48, gridName="1/16", voice=1, isAdvisoryRedNote=True),
        ],
    )
    msczOneRed = tmp_path / "one_red.mscz"

    def _fakeConvertOneRed(musicxmlPath, msczPath, musescorePath=None):
        return _makeSyntheticMscz(
            Path(msczPath),
            "<museScore><Score><Staff><Measure><voice><Chord><Note><color r='204' g='0' b='0' a='255'/><pitch>72</pitch></Note></Chord></voice></Measure></Staff></Score></museScore>",
        )

    with patch("engine.export.MusicXMLWriter.convertMusicxmlToMscz", side_effect=_fakeConvertOneRed):
        with pytest.raises(RuntimeError, match="expected >= 2 red notes, found 1"):
            writerMod.exportCandidateGraph(
                gTwoRed, preset, tmp_path / "two_red.musicxml", outMscz=msczOneRed, editorialUrtext=True,
            )
