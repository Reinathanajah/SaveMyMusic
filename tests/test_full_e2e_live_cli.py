from __future__ import annotations

import json
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.Config import CQTConfig, loadPreset
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.FFmpegLoader import decodeAudio
from engine.refiner.LLMClient import listConfiguredByokProviders
from engine.Schema import CandidateNoteGraph, NoteEvent
from engine.synthesis.ResidualEvaluator import computeGainInvariantCqtResidual
from tests.test_export_roundtrip import _computePitchF1, _extractMusicxmlPitchesByPart


def test_full_stack_live_cli_stages_1_to_3c_4_instruments(
    tmp_path: Path,
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> None:
    """
    100% REAL, ZERO-MOCK END-TO-END SYSTEM VERIFICATION (Stages 1 -> 2 -> 2.5 -> 3A -> 3B -> 3C):
      1. Build 8-bar, 4-instrument G-major chamber_strings piece (Violin, Viola, Cello, Contrabass).
      2. Render ground truth through real MuseScore4.exe -> encode YouTube Opus 128k .webm via ffmpeg.
      3. Invoke real packaged CLI commands:
           savemymusic verify
           savemymusic calibrate --preset chamber_strings --youtube-codec social_lossy_mix
           savemymusic train-prior --preset chamber_strings
           savemymusic recover <yt.webm> --youtube-codec social_lossy_mix --byok --byok-provider deepseek
      4. Re-open and re-render the recovered .mscz BACK through real MuseScore4.exe to prove
         lossless MuseScore 4 studio compatibility, exact bar duration sums, and empirical CQT fidelity.
    """
    chamber = loadPreset("chamber_strings")
    cli = Path(".venv/Scripts/savemymusic.exe").resolve()
    if not cli.exists():
        pytest.skip("Packaged savemymusic.exe CLI not found in .venv/Scripts")

    beat = 60.0 / 96.0
    gtNotes = [
        # Bars 1-2: Sparse duo opening (Violin + Cello)
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=0 * beat, offsetSec=2 * beat, dynamic="mp"),
        NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=2 * beat, offsetSec=4 * beat, dynamic="mp"),
        NoteEvent(instrumentId="violin", midiPitch=78, onsetSec=4 * beat, offsetSec=6 * beat, dynamic="mf"),
        NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=6 * beat, offsetSec=8 * beat, dynamic="mf"),
        NoteEvent(instrumentId="cello", midiPitch=43, onsetSec=0 * beat, offsetSec=4 * beat, dynamic="mp"),
        NoteEvent(instrumentId="cello", midiPitch=50, onsetSec=4 * beat, offsetSec=8 * beat, dynamic="mf"),
        # Bars 3-4: 4-instrument tutti (Violin + Viola + Cello + Contrabass)
        NoteEvent(instrumentId="violin", midiPitch=81, onsetSec=8 * beat, offsetSec=10 * beat, dynamic="f"),
        NoteEvent(instrumentId="violin", midiPitch=83, onsetSec=10 * beat, offsetSec=12 * beat, dynamic="f"),
        NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=12 * beat, offsetSec=16 * beat, dynamic="ff"),
        NoteEvent(instrumentId="viola", midiPitch=62, onsetSec=8 * beat, offsetSec=12 * beat, dynamic="f"),
        NoteEvent(instrumentId="viola", midiPitch=67, onsetSec=12 * beat, offsetSec=16 * beat, dynamic="f"),
        NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=8 * beat, offsetSec=12 * beat, dynamic="f"),
        NoteEvent(instrumentId="cello", midiPitch=50, onsetSec=12 * beat, offsetSec=16 * beat, dynamic="f"),
        NoteEvent(instrumentId="contrabass", midiPitch=36, onsetSec=8 * beat, offsetSec=12 * beat, dynamic="f"),
        NoteEvent(instrumentId="contrabass", midiPitch=38, onsetSec=12 * beat, offsetSec=16 * beat, dynamic="f"),
        # Bars 5-6: Staccato + barline crossing tie
        NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=16.0 * beat, offsetSec=16.35 * beat, articulation="staccato", dynamic="mf"),
        NoteEvent(instrumentId="violin", midiPitch=78, onsetSec=17.0 * beat, offsetSec=17.35 * beat, articulation="staccato", dynamic="mf"),
        NoteEvent(instrumentId="violin", midiPitch=76, onsetSec=18.0 * beat, offsetSec=19.9 * beat, dynamic="mf"),
        NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=20.0 * beat, offsetSec=24.0 * beat, dynamic="mf"),
        NoteEvent(instrumentId="viola", midiPitch=64, onsetSec=16.0 * beat, offsetSec=20.0 * beat, dynamic="mf"),
        NoteEvent(instrumentId="viola", midiPitch=62, onsetSec=20.0 * beat, offsetSec=24.0 * beat, dynamic="mf"),
        NoteEvent(instrumentId="cello", midiPitch=40, onsetSec=16.0 * beat, offsetSec=20.0 * beat, dynamic="mf"),
        NoteEvent(instrumentId="cello", midiPitch=50, onsetSec=19.5 * beat, offsetSec=24.0 * beat, dynamic="mf"),
        # Bars 7-8: Final G-major cadence
        NoteEvent(instrumentId="violin", midiPitch=78, onsetSec=24 * beat, offsetSec=28 * beat, dynamic="mf"),
        NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=28 * beat, offsetSec=32 * beat, dynamic="f"),
        NoteEvent(instrumentId="viola", midiPitch=62, onsetSec=24 * beat, offsetSec=28 * beat, dynamic="mf"),
        NoteEvent(instrumentId="viola", midiPitch=59, onsetSec=28 * beat, offsetSec=32 * beat, dynamic="f"),
        NoteEvent(instrumentId="cello", midiPitch=50, onsetSec=24 * beat, offsetSec=28 * beat, dynamic="mf"),
        NoteEvent(instrumentId="cello", midiPitch=43, onsetSec=28 * beat, offsetSec=32 * beat, dynamic="f"),
        NoteEvent(instrumentId="contrabass", midiPitch=38, onsetSec=24 * beat, offsetSec=28 * beat, dynamic="mf"),
        NoteEvent(instrumentId="contrabass", midiPitch=31, onsetSec=28 * beat, offsetSec=32 * beat, dynamic="f"),
    ]
    gtGraph = CandidateNoteGraph(
        presetName="chamber_strings",
        durationSec=32 * beat,
        tempoBpm=96.0,
        timeSigNum=4,
        timeSigDen=4,
        keyFifths=1,
        keyMode="major",
        notes=gtNotes,
    )

    gtXml = writeMusicxmlScore(gtGraph, chamber, tmp_path / "gt_chamber4.musicxml", title="Chamber 4-Part Live E2E")
    gtWav = tmp_path / "gt_chamber4.wav"
    runMusescoreBatch([(gtXml, gtWav)], musescorePath=musescore_bin)

    ytWebm = tmp_path / "gt_chamber4_yt.webm"
    enc = subprocess.run(
        [
            str(ffmpeg_bin),
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(gtWav),
            "-vn",
            "-c:a",
            "libopus",
            "-b:a",
            "128k",
            "-vbr",
            "on",
            str(ytWebm),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if enc.returncode != 0:
        raise RuntimeError(f"FFmpeg encode failed: {enc.stderr}")

    dbPath = tmp_path / "e2e_cal.sqlite"
    scoresDir = tmp_path / "ref_scores"
    scoresDir.mkdir()
    (scoresDir / "ref.musicxml").write_text(gtXml.read_text(encoding="utf-8"), encoding="utf-8")

    def _runCli(args: list[str]) -> dict:
        proc = subprocess.run([str(cli), *args], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"CLI '{' '.join(args)}' failed (rc={proc.returncode}): {proc.stderr} {proc.stdout}")
        return json.loads(proc.stdout)

    # 1. verify
    vOut = _runCli(["verify"])
    if vOut["status"] != "ok":
        raise RuntimeError(f"verify failed: {vOut}")

    # 2. calibrate (4-instrument x 4-platform social_lossy_mix)
    cOut = _runCli(
        [
            "calibrate",
            "--preset",
            "chamber_strings",
            "--youtube-codec",
            "social_lossy_mix",
            "--step",
            "3",
            "--db",
            str(dbPath),
        ]
    )
    if cOut["templates_saved"] != 141:
        raise RuntimeError(f"Unexpected template count: {cOut}")

    # 3. train-prior
    tOut = _runCli(
        [
            "train-prior",
            "--preset",
            "chamber_strings",
            "--scores-dir",
            str(scoresDir),
            "--db",
            str(dbPath),
        ]
    )
    if tOut["scores_parsed"] != 1:
        raise RuntimeError(f"Unexpected prior score count: {tOut}")

    # 4. recover (full pipeline + live DeepSeek BYOK if configured)
    outDir = tmp_path / "recovered_out"
    recArgs = [
        "recover",
        str(ytWebm),
        "-o",
        str(outDir),
        "--preset",
        "chamber_strings",
        "--youtube-codec",
        "social_lossy_mix",
        "--db",
        str(dbPath),
        "--max-loop-iters",
        "2",
    ]
    hasDeepseek = "deepseek" in listConfiguredByokProviders()
    if hasDeepseek:
        recArgs.extend(["--byok", "--byok-provider", "deepseek"])

    recOut = _runCli(recArgs)

    # 5. Re-open & render recovered .mscz BACK through MuseScore4.exe
    msczPath = Path(recOut["mscz_path"])
    xmlPath = Path(recOut["musicxml_path"])
    heatmapHtml = Path(recOut["heatmap_html_path"])
    heatmapJson = Path(recOut["heatmap_json_path"])

    if not (msczPath.exists() and zipfile.is_zipfile(msczPath)):
        raise RuntimeError(f"Invalid recovered .mscz: {msczPath}")
    if not (heatmapHtml.exists() and heatmapJson.exists()):
        raise RuntimeError("Missing residual heatmap outputs")

    rerenderWav = tmp_path / "recovered_playback.wav"
    runMusescoreBatch([(msczPath, rerenderWav)], musescorePath=musescore_bin)
    if not (rerenderWav.exists() and rerenderWav.stat().st_size > 100_000):
        raise RuntimeError("MuseScore 4 failed re-rendering recovered .mscz")

    obsPcm, _ = decodeAudio(ytWebm, sampleRate=44100, ffmpegPath=ffmpeg_bin)
    synPcm, _ = decodeAudio(rerenderWav, sampleRate=44100, ffmpegPath=ffmpeg_bin)
    fullCqtRes = computeGainInvariantCqtResidual(
        obsPcm, synPcm, CQTConfig(), codecProfile="social_lossy_mix"
    )

    recParts = _extractMusicxmlPitchesByPart(xmlPath)
    gtPitches = [n.midiPitch for n in gtNotes]
    predPitches = [p for evts in recParts.values() for p, _ in evts]
    prec, rec, f1 = _computePitchF1(gtPitches, predPitches)

    # Check exact MusicXML measure duration conservation across all 4 parts
    root = ET.parse(str(xmlPath)).getroot()
    expDivs = recOut["structure"]["global_time_sig_num"] * int(
        24 * 4 / recOut["structure"]["global_time_sig_den"]
    )
    for part in root.findall("part"):
        for m in part.findall("measure"):
            vt: dict[str, int] = {}
            for note in m.findall("note"):
                if note.find("chord") is not None:
                    continue
                v = note.findtext("voice", "1")
                vt[v] = vt.get(v, 0) + int(note.findtext("duration", "0"))
            for v, tot in vt.items():
                if tot != expDivs:
                    raise RuntimeError(
                        f"Measure sum mismatch in {part.attrib['id']} bar {m.attrib['number']} v{v}: {tot} != {expDivs}"
                    )

    print(
        f"\n[LIVE 4-INST E2E CLI AUDIT] key={recOut['structure']['global_key_tonic']} {recOut['structure']['global_key_mode']}, "
        f"meter={recOut['structure']['global_time_sig_num']}/{recOut['structure']['global_time_sig_den']}, "
        f"GT={len(gtNotes)}, recovered={recOut['note_count']}, "
        f"per_inst={recOut['notes_per_instrument']}, "
        f"pitch_F1={f1:.3f} (P={prec:.3f}, R={rec:.3f}), "
        f"full_CQT_res={fullCqtRes:.4f}, "
        f"frontend={recOut['frontend_mode']}, "
        f"byok={recOut['byok_provider']} (patches={recOut['refiner_patches_applied']})"
    )

    if recOut["structure"]["global_key_tonic"] != "G" or recOut["structure"]["global_key_mode"] != "major":
        raise RuntimeError(f"Expected G major, got {recOut['structure']['global_key_tonic']} {recOut['structure']['global_key_mode']}")
    if recOut["structure"]["global_time_sig_num"] != 4:
        raise RuntimeError(f"Expected 4/4 meter, got {recOut['structure']['global_time_sig_num']}/{recOut['structure']['global_time_sig_den']}")
    if rec < 0.85:
        raise RuntimeError(f"4-instrument recall too low: {rec:.3f}")
    if fullCqtRes > 0.50:
        raise RuntimeError(f"Re-rendered .mscz CQT residual too high: {fullCqtRes:.4f}")
