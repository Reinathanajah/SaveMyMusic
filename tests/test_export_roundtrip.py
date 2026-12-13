from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.Config import EngineConfig
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.Pipeline import runRecoveryStage1, runRecoveryStage2
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent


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


def _extractMusicxmlPitchesByPart(xmlPath: Path) -> dict[str, list[tuple[int, float]]]:
    """Parse MusicXML back into {part_id: [(midi_pitch, onset_beats), ...]} for empirical F1."""
    stepToPc = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    tree = ET.parse(str(xmlPath))
    root = tree.getroot()
    out: dict[str, list[tuple[int, float]]] = {}

    for part in root.findall("part"):
        pid = part.attrib["id"]
        divisions = 24
        curBeat = 0.0
        events: list[tuple[int, float]] = []
        for measure in part.findall("measure"):
            attr = measure.find("attributes")
            if attr is not None and attr.find("divisions") is not None:
                divisions = int(attr.find("divisions").text or "24")
            mStart = curBeat
            vCursor = mStart
            for child in list(measure):
                if child.tag == "backup":
                    dur = int(child.findtext("duration", default="0"))
                    vCursor = max(mStart, vCursor - dur / float(divisions))
                elif child.tag == "forward":
                    dur = int(child.findtext("duration", default="0"))
                    vCursor += dur / float(divisions)
                elif child.tag == "note":
                    isChord = child.find("chord") is not None
                    dur = int(child.findtext("duration", default="0"))
                    pitchEl = child.find("pitch")
                    tieStop = any(t.attrib.get("type") == "stop" for t in child.findall("tie"))
                    if pitchEl is not None and not tieStop:
                        step = pitchEl.findtext("step", "C")
                        alter = int(pitchEl.findtext("alter", "0"))
                        octave = int(pitchEl.findtext("octave", "4"))
                        midi = (octave + 1) * 12 + stepToPc[step] + alter
                        onsetB = vCursor if not isChord else max(mStart, vCursor - dur / float(divisions))
                        events.append((midi, onsetB))
                    if not isChord:
                        vCursor += dur / float(divisions)
            curBeat = vCursor
        out[pid] = events
    return out


def _computePitchF1(
    gtPitches: list[int],
    predPitches: list[int],
) -> tuple[float, float, float]:
    """Multiset pitch precision / recall / F1."""
    gtPool = list(gtPitches)
    tp = 0
    for p in predPitches:
        if p in gtPool:
            gtPool.remove(p)
            tp += 1
    prec = tp / len(predPitches) if predPitches else 0.0
    rec = tp / len(gtPitches) if gtPitches else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def _computeOnsetPitchF1(
    gtEvents: list[tuple[str, int, float]],
    predEvents: list[tuple[str, int, float]],
    onsetTolSec: float = 0.25,
) -> tuple[float, float, float]:
    """Strict (instrument, pitch, onset_sec) matching F1 within onset_tol_sec."""
    remaining = list(gtEvents)
    tp = 0
    for inst, pitch, onset in sorted(predEvents, key=lambda x: x[2]):
        bestIdx = -1
        bestDt = onsetTolSec + 1.0
        for idx, (gInst, gPitch, gOnset) in enumerate(remaining):
            if gInst == inst and gPitch == pitch:
                dt = abs(gOnset - onset)
                if dt <= onsetTolSec and dt < bestDt:
                    bestDt = dt
                    bestIdx = idx
        if bestIdx >= 0:
            remaining.pop(bestIdx)
            tp += 1
    prec = tp / len(predEvents) if predEvents else 0.0
    rec = tp / len(gtEvents) if gtEvents else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def test_cli_verify_and_help(capsys) -> None:
    import json
    from engine.CLI import main

    rc = main(["verify"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert Path(payload["musescore4"]).exists()
    assert Path(payload["ffmpeg"]).exists()


def test_musicxml_measure_durations_invariant(tmp_path: Path, duet_preset: InstrumentationPreset) -> None:
    """Every measure in every voice must sum strictly to beats_per_measure * divisions."""
    graph = _buildGroundTruthDuet(duet_preset)
    # Add a barline-crossing syncopated note in Violin Voice 2 to stress tie-splitting
    beat = 60.0 / 90.0
    graph.notes.append(
        NoteEvent(
            instrumentId="violin",
            midiPitch=67,
            onsetSec=3.5 * beat,
            offsetSec=5.0 * beat,
            velocity=75,
            confidence=0.9,
            voice=2,
        )
    )
    xmlPath = writeMusicxmlScore(graph, duet_preset, tmp_path / "gt.musicxml")
    root = ET.parse(str(xmlPath)).getroot()
    assert root.attrib["version"] == "4.0"

    expectedMeasureDivs = 4 * 24  # 4/4 at 24 divs/quarter = 96
    for part in root.findall("part"):
        for measure in part.findall("measure"):
            voiceTotals: dict[str, int] = {}
            for note in measure.findall("note"):
                if note.find("chord") is not None:
                    continue
                v = note.findtext("voice", "1")
                d = int(note.findtext("duration", "0"))
                voiceTotals[v] = voiceTotals.get(v, 0) + d
            assert voiceTotals, f"Empty measure {measure.attrib['number']}"
            for v, total in voiceTotals.items():
                assert total == expectedMeasureDivs, (
                    f"Part {part.attrib['id']} measure {measure.attrib['number']} voice {v}: "
                    f"expected {expectedMeasureDivs}, got {total}"
                )


def test_end_to_end_musescore4_roundtrip_recovery(
    tmp_path: Path,
    duet_preset: InstrumentationPreset,
    calibrated_duet_store: tuple[DeTailStore, Path],
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> None:
    """
    LIVE END-TO-END ROUNDTRIP VERIFICATION:
      Ground-Truth MusicXML -> MuseScore4.exe render .wav -> Stage 1 Recovery ->
      Recovered MusicXML 4.0 -> MuseScore4.exe export .mscz -> Verify archive & empirical pitch F1.
    """
    _, dbPath = calibrated_duet_store

    # 1. Save custom preset JSON for EngineConfig
    presetJson = tmp_path / "duet_violin_cello.json"
    presetJson.write_text(duet_preset.model_dump_json(indent=2), encoding="utf-8")

    # 2. Write ground-truth MusicXML and render to WAV via real MuseScore 4.7.4
    gtGraph = _buildGroundTruthDuet(duet_preset)
    gtXml = writeMusicxmlScore(gtGraph, duet_preset, tmp_path / "ground_truth.musicxml")
    gtWav = tmp_path / "ground_truth.wav"
    runMusescoreBatch([(gtXml, gtWav)], musescorePath=musescore_bin)
    assert gtWav.exists() and gtWav.stat().st_size > 10_000

    # 3. Execute full Stage 1 recovery pipeline
    cfg = EngineConfig(
        preset=str(presetJson),
        musescorePath=musescore_bin,
        ffmpegPath=ffmpeg_bin,
    )
    cfg.calibration.calibrationDbPath = dbPath
    cfg.calibration.youtubeCodec = "none"
    outDir = tmp_path / "recovered"
    result = runRecoveryStage1(
        inputAudio=gtWav,
        outDir=outDir,
        cfg=cfg,
        exportMscz=True,
        autoCalibrate=False,
        title="Roundtrip Test Duet",
    )

    # 4. Validate recovered MusicXML 4.0 and native MuseScore 4 .mscz archive
    assert result.musicxmlPath.exists() and result.musicxmlPath.stat().st_size > 500
    assert result.msczPath is not None and result.msczPath.exists()
    assert zipfile.is_zipfile(result.msczPath)
    with zipfile.ZipFile(result.msczPath, "r") as zf:
        names = zf.namelist()
        assert any(name.endswith(".mscx") for name in names), f"No .mscx inside .mscz: {names}"

    assert result.noteCount > 0
    assert result.nmfReconstructionError < 0.40
    assert result.notesPerInstrument.get("violin", 0) > 0
    assert result.notesPerInstrument.get("cello", 0) > 0

    # 5. Measure empirical pitch F1 AND strict (instrument, pitch, onset_sec) F1 on the real MS4 duet
    recByPart = _extractMusicxmlPitchesByPart(result.musicxmlPath)
    secPerBeatRec = 60.0 / max(1.0, result.structure.globalTempoBpm)
    gtVlnPitches = [n.midiPitch for n in gtGraph.notes if n.instrumentId == "violin"]
    gtVcPitches = [n.midiPitch for n in gtGraph.notes if n.instrumentId == "cello"]
    predVlnPitches = [p for p, _ in recByPart.get("P1", [])]
    predVcPitches = [p for p, _ in recByPart.get("P2", [])]

    allGt = gtVlnPitches + gtVcPitches
    allPred = predVlnPitches + predVcPitches
    prec, rec, f1 = _computePitchF1(allGt, allPred)

    gtTimed = [(n.instrumentId, n.midiPitch, n.onsetSec) for n in gtGraph.notes]
    predTimed = [
        ("violin", p, b * secPerBeatRec) for p, b in recByPart.get("P1", [])
    ] + [
        ("cello", p, b * secPerBeatRec) for p, b in recByPart.get("P2", [])
    ]
    oPrec, oRec, oF1 = _computeOnsetPitchF1(gtTimed, predTimed, onsetTolSec=0.25)

    print(
        f"\n[Roundtrip Empirical Metrics] total_notes={result.noteCount}, "
        f"rel_err={result.nmfReconstructionError:.4f}, "
        f"tempo={result.structure.globalTempoBpm} BPM, key={result.structure.globalKeyTonic} {result.structure.globalKeyMode}, "
        f"pitch_F1={f1:.3f} (P={prec:.3f}, R={rec:.3f}), "
        f"onset+pitch+inst_F1={oF1:.3f} (P={oPrec:.3f}, R={oRec:.3f}), "
        f"vln={sorted(recByPart.get('P1', []), key=lambda x: x[1])}, "
        f"vc={sorted(recByPart.get('P2', []), key=lambda x: x[1])}"
    )
    assert f1 >= 0.85, (
        f"Roundtrip pitch F1 too low ({f1:.3f}; P={prec:.3f}, R={rec:.3f}). "
        f"GT vln={gtVlnPitches}, pred vln={predVlnPitches}; "
        f"GT vc={gtVcPitches}, pred vc={predVcPitches}"
    )
    assert oF1 >= 0.80, f"Roundtrip onset+pitch+instrument F1 too low ({oF1:.3f})"


def test_end_to_end_stage2_closed_loop_musescore4_roundtrip(
    tmp_path: Path,
    duet_preset: InstrumentationPreset,
    calibrated_duet_store: tuple[DeTailStore, Path],
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> None:
    """
    LIVE STAGE 2 CLOSED-LOOP ROUNDTRIP VERIFICATION:
      Ground-Truth MusicXML -> MuseScore4.exe render .wav ->
      Stage 1 NMF -> Adaptive Rope-Tree + Orchestration Prior ->
      Batched MuseScore4.exe (-j) Dirty-Slice Residual Loop ->
      Look-Ahead Articulation FSM + Timbre Dynamics + SciPy LSQ Mixer ->
      MusicXML 4.0 (with dynamics/articulations/slurs) -> Native .mscz archive.
    """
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
    )
    cfg.calibration.calibrationDbPath = dbPath
    cfg.calibration.youtubeCodec = "none"
    cfg.ropetree.barsPerSlice = 2
    cfg.ropetree.maxLoopIterations = 2

    outDir = tmp_path / "recovered_s2"
    result = runRecoveryStage2(
        inputAudio=gtWav,
        outDir=outDir,
        cfg=cfg,
        exportMscz=True,
        autoCalibrate=False,
        title="Stage 2 Roundtrip Duet",
        runId="test_stage2_duet",
    )

    assert result.musicxmlPath.exists() and result.musicxmlPath.stat().st_size > 500
    assert result.msczPath is not None and result.msczPath.exists()
    assert zipfile.is_zipfile(result.msczPath)
    with zipfile.ZipFile(result.msczPath, "r") as zf:
        assert any(name.endswith(".mscx") for name in zf.namelist())

    assert result.stage2Iterations >= 1
    assert result.stage2Iterations <= 2
    assert result.meanSliceResidual is not None and result.meanSliceResidual < 0.65
    assert len(result.residualBars) >= 4

    # Verify Stage 2 exported MusicXML dynamics tags and valid measure durations
    root = ET.parse(str(result.musicxmlPath)).getroot()
    assert root.findall(".//dynamics"), "Expected Stage 2 timbre dynamics in exported MusicXML 4.0"

    recByPart = _extractMusicxmlPitchesByPart(result.musicxmlPath)
    gtPitches = [n.midiPitch for n in gtGraph.notes]
    predPitches = [p for p, _ in recByPart.get("P1", [])] + [p for p, _ in recByPart.get("P2", [])]
    prec, rec, f1 = _computePitchF1(gtPitches, predPitches)
    print(
        f"\n[Stage 2 Closed-Loop Metrics] iters={result.stage2Iterations}, "
        f"mean_slice_res={result.meanSliceResidual}, bars={len(result.residualBars)}, "
        f"mixer_bypassed={result.mixerBypassed}, gains={result.instrumentGains}, "
        f"pitch_F1={f1:.3f} (P={prec:.3f}, R={rec:.3f})"
    )
    assert f1 >= 0.80, f"Stage 2 pitch F1 regressed: {f1:.3f} (P={prec:.3f}, R={rec:.3f})"
