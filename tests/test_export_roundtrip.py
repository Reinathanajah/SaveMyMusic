from __future__ import annotations

from pathlib import Path

import pytest

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.Config import CalibrationConfig, EngineConfig, RopeTreeConfig
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.Pipeline import runRecoveryStage1, runRecoveryStage2
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent
from tests._xml_helpers import (
    auditMusicxmlDurationConservation,
    computeOnsetPitchF1 as _computeOnsetPitchF1,
    computePitchF1 as _computePitchF1,
    extractMusicxmlPitchesByPart as _extractMusicxmlPitchesByPart,
    inspectMsczArchive,
    parseXmlRootNoNs,
)


def _buildGroundTruthDuet(preset: InstrumentationPreset) -> CandidateNoteGraph:
    """
    4-measure C-major chamber duet at 90 BPM (4/4, beat = 0.6667 s, total = 10.67 s).
    Clean musical lines in clearly separated Violin and Cello registers.
    """
    beat = 60.0 / 90.0
    notes = [
        # Violin melody (half notes across 4 bars = 8 notes)
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=0 * beat, offsetSec=2 * beat, velocity=85, confidence=1.0),  # E5
        NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=2 * beat, offsetSec=4 * beat, velocity=85, confidence=1.0),  # G5
        NoteEvent(instrumentId="violin", midiPitch=81, onsetSec=4 * beat, offsetSec=6 * beat, velocity=85, confidence=1.0),  # A5
        NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=6 * beat, offsetSec=8 * beat, velocity=85, confidence=1.0),  # G5
        NoteEvent(instrumentId="violin", midiPitch=77, onsetSec=8 * beat, offsetSec=10 * beat, velocity=85, confidence=1.0),  # F5
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=10 * beat, offsetSec=12 * beat, velocity=85, confidence=1.0),  # E5
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=12 * beat, offsetSec=14 * beat, velocity=85, confidence=1.0),  # D5
        NoteEvent(instrumentId="violin", midiPitch=72, onsetSec=14 * beat, offsetSec=16 * beat, velocity=85, confidence=1.0),  # C5
        # Cello bassline (whole notes across 4 bars = 4 notes)
        NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=0 * beat, offsetSec=4 * beat, velocity=85, confidence=1.0),  # C3
        NoteEvent(instrumentId="cello", midiPitch=41, onsetSec=4 * beat, offsetSec=8 * beat, velocity=85, confidence=1.0),  # F2
        NoteEvent(instrumentId="cello", midiPitch=43, onsetSec=8 * beat, offsetSec=12 * beat, velocity=85, confidence=1.0),  # G2
        NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=12 * beat, offsetSec=16 * beat, velocity=85, confidence=1.0),  # C3
    ]
    return CandidateNoteGraph(
        presetName=preset.name,
        durationSec=16 * beat,
        tempoBpm=90.0,
        timeSigNum=4,
        timeSigDen=4,
        keyFifths=0,
        keyMode="major",
        notes=notes,
        notesPerInstrument={"violin": 8, "cello": 4},
    )


@pytest.mark.live_ms4
@pytest.mark.live_ffmpeg
def test_cli_verify_and_help(capsys) -> None:
    import json
    from engine.CLI import main

    with pytest.raises(SystemExit) as helpExit:
        main(["--help"])
    assert helpExit.value.code == 0
    helpOut = capsys.readouterr().out
    assert "usage:" in helpOut.lower() and "verify" in helpOut

    rc = main(["verify"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert Path(payload["musescore4"]).exists()
    assert Path(payload["ffmpeg"]).exists()


def _hasG4Voice2Tie(measure, tieType: str) -> bool:
    for n in measure.findall("note"):
        p = n.find("pitch")
        if p is None or n.findtext("voice") != "2":
            continue
        alterVal = int(round(float((p.findtext("alter") or "0").strip())))
        if p.findtext("step") == "G" and alterVal == 0 and p.findtext("octave") == "4":
            if any(t.attrib.get("type") == tieType for t in n.findall("tie")):
                return True
    return False


def test_musicxml_measure_durations_invariant(tmp_path: Path, duet_preset: InstrumentationPreset) -> None:
    """Every measure in every voice must sum strictly to beats_per_measure * divisions, with intact cross-bar ties."""
    baseGraph = _buildGroundTruthDuet(duet_preset)
    beat = 60.0 / 90.0
    syncNote = NoteEvent(
        instrumentId="violin", midiPitch=67, onsetSec=3.5 * beat, offsetSec=5.0 * beat,
        velocity=75, confidence=0.9, voice=2,
    )
    graph = baseGraph.model_copy(
        update={
            "notes": [*baseGraph.notes, syncNote],
            "notesPerInstrument": {**baseGraph.notesPerInstrument, "violin": baseGraph.notesPerInstrument["violin"] + 1},
        }
    )
    xmlPath = writeMusicxmlScore(graph, duet_preset, tmp_path / "gt.musicxml")
    root = parseXmlRootNoNs(xmlPath)
    assert root.attrib["version"] == "4.0"

    audit = auditMusicxmlDurationConservation(xmlPath)
    assert audit["durErr"] == 0, f"MusicXML duration conservation errors: {audit['errors']}"

    vlnPart = root.find("part[@id='P1']")
    assert vlnPart is not None
    m1, m2 = vlnPart.find("measure[@number='1']"), vlnPart.find("measure[@number='2']")
    assert m1 is not None and m2 is not None
    assert _hasG4Voice2Tie(m1, "start"), "Missing <tie type='start'/> for cross-bar G4 Voice 2 in Measure 1"
    assert _hasG4Voice2Tie(m2, "stop"), "Missing <tie type='stop'/> for cross-bar G4 Voice 2 in Measure 2"


def _assertStage1RoundtripF1(result, gtGraph: CandidateNoteGraph) -> None:
    recByPart = _extractMusicxmlPitchesByPart(result.musicxmlPath)
    secPerBeatRec = 60.0 / max(1.0, result.structure.globalTempoBpm)
    gtVlnPitches = [n.midiPitch for n in gtGraph.notes if n.instrumentId == "violin"]
    gtVcPitches = [n.midiPitch for n in gtGraph.notes if n.instrumentId == "cello"]
    predVlnPitches = [p for p, _ in recByPart.get("P1", [])]
    predVcPitches = [p for p, _ in recByPart.get("P2", [])]

    prec, rec, f1 = _computePitchF1(gtVlnPitches + gtVcPitches, predVlnPitches + predVcPitches)
    gtTimed = [(n.instrumentId, n.midiPitch, n.onsetSec) for n in gtGraph.notes]
    predTimed = [("violin", p, b * secPerBeatRec) for p, b in recByPart.get("P1", [])] + [
        ("cello", p, b * secPerBeatRec) for p, b in recByPart.get("P2", [])
    ]
    oPrec, oRec, oF1 = _computeOnsetPitchF1(gtTimed, predTimed, onsetTolSec=0.25)
    print(
        f"\n[Roundtrip Empirical Metrics] total_notes={result.noteCount}, rel_err={result.nmfReconstructionError:.4f}, "
        f"pitch_F1={f1:.3f} (P={prec:.3f}, R={rec:.3f}), onset+pitch+inst_F1={oF1:.3f} (P={oPrec:.3f}, R={oRec:.3f})"
    )
    assert f1 >= 0.85, f"Roundtrip pitch F1 too low ({f1:.3f}; P={prec:.3f}, R={rec:.3f})"
    assert oF1 >= 0.80, f"Roundtrip onset+pitch+instrument F1 too low ({oF1:.3f})"


@pytest.mark.live_ms4
def test_end_to_end_musescore4_roundtrip_recovery(
    tmp_path: Path,
    duet_preset: InstrumentationPreset,
    calibrated_duet_store: tuple[DeTailStore, Path],
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> None:
    """LIVE END-TO-END ROUNDTRIP VERIFICATION: GT MusicXML -> MS4 WAV -> Stage 1 -> MusicXML 4.0 + .mscz -> F1."""
    _, dbPath = calibrated_duet_store
    presetJson = tmp_path / "duet_violin_cello.json"
    presetJson.write_text(duet_preset.model_dump_json(indent=2), encoding="utf-8")

    gtGraph = _buildGroundTruthDuet(duet_preset)
    gtXml = writeMusicxmlScore(gtGraph, duet_preset, tmp_path / "ground_truth.musicxml")
    gtWav = tmp_path / "ground_truth.wav"
    runMusescoreBatch([(gtXml, gtWav)], musescorePath=musescore_bin)
    assert gtWav.exists() and gtWav.stat().st_size > 10_000

    cfg = EngineConfig(
        preset=str(presetJson),
        musescorePath=musescore_bin,
        ffmpegPath=ffmpeg_bin,
        calibration=CalibrationConfig(calibrationDbPath=dbPath, youtubeCodec="none"),
    )
    result = runRecoveryStage1(
        inputAudio=gtWav, outDir=tmp_path / "recovered", cfg=cfg,
        exportMscz=True, autoCalibrate=False, title="Roundtrip Test Duet",
    )

    assert result.musicxmlPath.exists() and result.musicxmlPath.stat().st_size > 500
    assert result.msczPath is not None and result.msczPath.exists()
    msczInfo = inspectMsczArchive(result.msczPath)
    assert msczInfo["hasScore"] and msczInfo["measureCount"] >= 1
    s1Audit = auditMusicxmlDurationConservation(result.musicxmlPath)
    assert s1Audit["durErr"] == 0, f"Stage 1 MusicXML duration errors: {s1Audit['errors']}"

    assert result.noteCount > 0 and result.nmfReconstructionError < 0.40
    assert result.notesPerInstrument.get("violin", 0) > 0 and result.notesPerInstrument.get("cello", 0) > 0
    _assertStage1RoundtripF1(result, gtGraph)


def _assertStage2PitchF1(xmlPath: Path, gtGraph: CandidateNoteGraph) -> None:
    recByPart = _extractMusicxmlPitchesByPart(xmlPath)
    gtPitches = [n.midiPitch for n in gtGraph.notes]
    predPitches = [p for p, _ in recByPart.get("P1", [])] + [p for p, _ in recByPart.get("P2", [])]
    prec, rec, f1 = _computePitchF1(gtPitches, predPitches)
    assert f1 >= 0.80, f"Stage 2 pitch F1 regressed: {f1:.3f} (P={prec:.3f}, R={rec:.3f})"


def _assertStage2ArtifactsAndF1(result, gtGraph: CandidateNoteGraph) -> None:
    assert result.musicxmlPath.exists() and result.musicxmlPath.stat().st_size > 500
    assert result.msczPath is not None and result.msczPath.exists()
    msczInfo = inspectMsczArchive(result.msczPath)
    assert msczInfo["hasScore"] and msczInfo["measureCount"] >= 1
    assert 1 <= result.stage2Iterations <= 2 and result.meanSliceResidual is not None
    assert result.meanSliceResidual < 0.65 and len(result.residualBars) >= 4
    root = parseXmlRootNoNs(result.musicxmlPath)
    assert root.findall(".//dynamics") and auditMusicxmlDurationConservation(result.musicxmlPath)["durErr"] == 0
    _assertStage2PitchF1(result.musicxmlPath, gtGraph)


@pytest.mark.live_ms4
def test_end_to_end_stage2_closed_loop_musescore4_roundtrip(
    tmp_path: Path,
    duet_preset: InstrumentationPreset,
    calibrated_duet_store: tuple[DeTailStore, Path],
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> None:
    """LIVE STAGE 2 CLOSED-LOOP ROUNDTRIP VERIFICATION."""
    _, dbPath = calibrated_duet_store
    presetJson = tmp_path / "duet_stage2.json"
    presetJson.write_text(duet_preset.model_dump_json(indent=2), encoding="utf-8")

    gtGraph = _buildGroundTruthDuet(duet_preset)
    gtXml = writeMusicxmlScore(gtGraph, duet_preset, tmp_path / "gt_s2.musicxml")
    gtWav = tmp_path / "gt_s2.wav"
    runMusescoreBatch([(gtXml, gtWav)], musescorePath=musescore_bin)

    cfg = EngineConfig(
        preset=str(presetJson),
        musescorePath=musescore_bin,
        ffmpegPath=ffmpeg_bin,
        calibration=CalibrationConfig(calibrationDbPath=dbPath, youtubeCodec="none"),
        ropetree=RopeTreeConfig(barsPerSlice=2, maxLoopIterations=2),
    )
    result = runRecoveryStage2(
        inputAudio=gtWav, outDir=tmp_path / "recovered_s2", cfg=cfg,
        exportMscz=True, autoCalibrate=False, title="Stage 2 Roundtrip Duet", runId="test_stage2_duet",
    )
    _assertStage2ArtifactsAndF1(result, gtGraph)
