"""
Sprint WP1 Verification (`WP1`: Pure Stateless Hygiene + Dual-Entity 3D Sphere
[`Sphere_Print` visible hairpins + `Sphere_Perform` hidden hairpins between inflection knots]
+ Generalized Final Cadence *Allargando* Barline Alignment & Post-Concert Applause Guard).
"""
from __future__ import annotations

import math
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pytest

from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.conductor.GlobalController import buildDualEntitySphereHairpins
from engine.Config import EngineConfig, loadPreset, resolveFfmpegPath, resolveMusescorePath
from engine.export.MusicXMLWriter import exportCandidateGraph
from engine.ingress.FFmpegLoader import decodeAudio
from engine.Pipeline import runRecoveryStage2
from engine.Schema import CandidateNoteGraph, HairpinEvent, NoteEvent
from engine.spectral.NeuralPiano import RawPianoNote
from engine.structure.BeatTracker import _trimTailApplauseGlitches, mapTimeToFractionalBeat
from engine.structure.MeterTempoMap import _alignFinalCadenceAllargando

ROOT = Path(__file__).resolve().parents[1]


def _isHairpinSpanner(el: ET.Element) -> bool:
    return el.tag == "Spanner" and el.get("type") == "HairPin"


def _flushVoiceTickSlot(slotElems: list[ET.Element], stats: dict[str, int], activeDepth: int) -> int:
    for el in slotElems:
        if _isHairpinSpanner(el) and el.find("prev") is not None and el.find("next") is None:
            activeDepth = max(0, activeDepth - 1)
    for el in slotElems:
        if el.tag != "Dynamic":
            continue
        isHid = el.findtext("visible") == "0"
        stats["hidden_dynamics" if isHid else "visible_dynamics"] += 1
        if activeDepth > 0:
            stats["dyn_inside_hairpin"] += 1
            stats["hidden_dyn_inside_hairpin"] += int(isHid)
    for el in slotElems:
        hpEl = el.find("HairPin") if _isHairpinSpanner(el) else None
        if hpEl is not None and el.find("next") is not None:
            stats["hidden_hairpins" if hpEl.findtext("visible") == "0" else "visible_hairpins"] += 1
            activeDepth += 1
    return activeDepth


def _scanStaffVoices(staff: ET.Element, stats: dict[str, int]) -> int:
    measures = staff.findall("Measure")
    maxVoices = max((len(m.findall("voice")) for m in measures), default=0)
    for vIdx in range(maxVoices):
        activeDepth = 0
        slotBuf: list[ET.Element] = []
        for m in measures:
            voices = m.findall("voice")
            if vIdx >= len(voices):
                continue
            for child in list(voices[vIdx]):
                if child.tag in ("Chord", "Rest", "location"):
                    if slotBuf:
                        activeDepth = _flushVoiceTickSlot(slotBuf, stats, activeDepth)
                        slotBuf = []
                elif child.tag in ("Dynamic", "Spanner"):
                    slotBuf.append(child)
        if slotBuf:
            _flushVoiceTickSlot(slotBuf, stats, activeDepth)
    return len(measures)


def _inspectMsczHairpinsAndDynamics(msczPath: Path) -> dict[str, int]:
    """Parse real `.mscx` XML inside `.mscz` across ALL staves (Staff 1/2+) and ALL voices (Voice 1/2+)."""
    with zipfile.ZipFile(msczPath) as zf:
        mscxNames = [n for n in zf.namelist() if n.endswith(".mscx")]
        assert mscxNames, f"No .mscx inside {msczPath}"
        root = ET.fromstring(zf.read(mscxNames[0]))

    staffs = root.findall(".//Score/Staff")
    assert staffs, f"Missing Staff elements in {msczPath}"
    stats = {
        "measures": 0,
        "staves": len(staffs),
        "visible_hairpins": 0,
        "hidden_hairpins": 0,
        "visible_dynamics": 0,
        "hidden_dynamics": 0,
        "dyn_inside_hairpin": 0,
        "hidden_dyn_inside_hairpin": 0,
    }
    for staff in staffs:
        stats["measures"] = max(stats["measures"], _scanStaffVoices(staff, stats))
    return stats


def _checkMusescoreSanity(msczPath: Path, cfg: EngineConfig) -> int:
    msBin = resolveMusescorePath(cfg.musescorePath)
    proc = subprocess.run(
        [str(msBin), "--score-meta", str(msczPath)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    return int(proc.returncode)


def test_wp1_0_mscz_inspector_scans_staff2_and_voice2(tmp_path: Path) -> None:
    """FX139.1: Verify `_inspectMsczHairpinsAndDynamics` catches hairpins & interior dynamics in Staff 2 & Voice 2."""
    mscx = (
        "<museScore><Score>"
        "<Staff id='1'><Measure>"
        "<voice><Chord/></voice>"
        "<voice>"
        "<Spanner type='HairPin'><HairPin><visible>1</visible></HairPin><next><location><fractions>1/2</fractions></location></next></Spanner>"
        "<Chord/><Dynamic><visible>1</visible></Dynamic><Chord/>"
        "<Spanner type='HairPin'><prev><location><fractions>-1/2</fractions></location></prev></Spanner>"
        "</voice>"
        "</Measure></Staff>"
        "<Staff id='2'><Measure><voice>"
        "<Spanner type='HairPin'><HairPin><visible>0</visible></HairPin><next><location><fractions>1/2</fractions></location></next></Spanner>"
        "<location><fractions>1/4</fractions></location><Dynamic><visible>0</visible></Dynamic><Chord/>"
        "<Spanner type='HairPin'><prev><location><fractions>-1/2</fractions></location></prev></Spanner>"
        "</voice></Measure></Staff>"
        "</Score></museScore>"
    )
    zpath = tmp_path / "staff2_voice2_probe.mscz"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("score.mscx", mscx)
    info = _inspectMsczHairpinsAndDynamics(zpath)
    assert info["staves"] == 2 and info["measures"] == 1
    assert info["visible_hairpins"] == 1 and info["hidden_hairpins"] == 1, f"Missed Staff 2 / Voice 2 hairpins: {info}"
    assert info["dyn_inside_hairpin"] == 2 and info["hidden_dyn_inside_hairpin"] == 1, f"Missed interior dynamics: {info}"


@pytest.mark.live_ms4
@pytest.mark.live_ffmpeg
@pytest.mark.live_assets
def test_wp1_1_stateless_determinism_and_hygiene(tmp_path: Path) -> None:
    """
    [WP1-1] Run pure stateless recovery (`stateless=True`) TWICE back-to-back on a real 5.0-second
    acoustic piano excerpt, injecting a non-empty poisoned `precomputedViews` on Run 2 to PROVE that
    `stateless=True` ignores any injected cache and yields byte-identical symbolic MusicXML.
    """
    kissinAudio = ROOT / "data/blind_benchmarks/chopin_winter_wind_kissin/live_recording.m4a"
    assert kissinAudio.exists(), f"Missing Kissin audio: {kissinAudio}"
    cfg = EngineConfig(preset="solo_piano")
    cfg.synthesis.renderDirtySlices = False
    cfg.export.applyMusescoreMixerAdapter = False

    clipWav = tmp_path / "kissin_5s.wav"
    ffBin = resolveFfmpegPath(cfg.ffmpegPath)
    subprocess.run(
        [
            str(ffBin), "-y", "-i", str(kissinAudio),
            "-ss", "20.0", "-t", "5.0", "-ar", "44100", "-ac", "1", str(clipWav),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )
    res1 = runRecoveryStage2(
        inputAudio=clipWav, outDir=tmp_path / "run1", cfg=cfg,
        exportMscz=False, autoCalibrate=False, stateless=True,
    )
    poisonNote = RawPianoNote(midiPitch=21, onsetSec=0.1, offsetSec=0.4, velocity=127)
    res2 = runRecoveryStage2(
        inputAudio=clipWav, outDir=tmp_path / "run2", cfg=cfg,
        exportMscz=False, autoCalibrate=False,
        precomputedViews={1: ([poisonNote], [])}, stateless=True,
    )
    xml1 = res1.musicxmlPath.read_text(encoding="utf-8")
    xml2 = res2.musicxmlPath.read_text(encoding="utf-8")
    assert res1.noteCount >= 12, f"Expected real notes in 5.0s clip, got {res1.noteCount}"
    assert res1.noteCount == res2.noteCount and xml1 == xml2, (
        f"Stateless determinism failed: n1={res1.noteCount} vs n2={res2.noteCount}"
    )


def _assertDualSphereHairpinDirections() -> None:
    beatDynsSyn = [
        "p", "p", "mp", "mf", "f", "f", "f", "f",
        "f", "mf", "mp", "p", "p", "p", "mp", "mf",
        "mf", "f", "f", "mf", "mp", "mp", "p", "p",
    ]
    beatSpans = [(k * 0.5, (k + 1) * 0.5) for k in range(24)]
    rmsDb = np.array(
        [
            -34.0, -33.5, -31.0, -28.0, -24.5, -24.0, -24.0, -24.2,
            -24.5, -27.5, -30.5, -33.8, -34.0, -33.6, -31.8, -29.8,
            -29.5, -27.0, -26.8, -28.8, -31.0, -31.2, -33.2, -33.5,
        ],
        dtype=np.float64,
    )
    printedBars = ["p", "f", "f", "p", "mf", "p"]
    hps, nPrint, nPerf, nKnots = buildDualEntitySphereHairpins(
        beatPlaybackDynamics=beatDynsSyn,
        beatSpans=beatSpans,
        smoothBeatRmsDb=rmsDb,
        printedBarDyns=printedBars,
        suddenBeats=set(),
        suddenBars=set(),
        beatsPerBar=4,
        leadInstrumentId="piano_rh",
    )
    assert nPrint >= 1 and nPerf >= 1 and nKnots >= 2, f"Unexpected counts: print={nPrint}, perf={nPerf}, knots={nKnots}"
    assert sum(not h.hidden for h in hps) == nPrint and sum(h.hidden for h in hps) == nPerf
    hpsS = sorted(hps, key=lambda h: h.startSec)
    for i in range(1, len(hpsS)):
        assert hpsS[i].startSec >= hpsS[i - 1].endSec - 1e-6, f"Overlapping hairpins: {hpsS[i - 1]} vs {hpsS[i]}"
    for hp in hpsS:
        k0 = max(0, min(23, int(round(hp.startSec / 0.5))))
        k1 = max(0, min(23, int(round(hp.endSec / 0.5))))
        expectedDir = "crescendo" if rmsDb[k1] > rmsDb[k0] else "diminuendo"
        assert hp.wedgeType == expectedDir, f"Hairpin direction mismatch on [{k0}..{k1}]: got {hp.wedgeType}, expected {expectedDir}"
    assert any(h.wedgeType == "crescendo" and h.startSec < 4.0 for h in hpsS), f"Missing rising crescendo: {hpsS}"
    assert any(h.wedgeType == "diminuendo" and 4.0 <= h.startSec < 8.0 for h in hpsS), f"Missing falling diminuendo: {hpsS}"


def test_wp1_2a_dual_entity_sphere_hairpin_directions_and_knots() -> None:
    """FX139.1 pure-unit check: verify visible+hidden hairpin counts, non-overlap, knots, and cresc/dim direction."""
    _assertDualSphereHairpinDirections()


@pytest.mark.live_ms4
@pytest.mark.live_ffmpeg
def test_wp1_2_dual_entity_sphere_real_ms4_continuous_ramp(tmp_path: Path) -> None:
    """[WP1-2] Prove Dual-Entity Sphere hairpins + steady plateaus on a REAL MuseScore4.exe dry WAV."""
    preset = loadPreset("solo_piano")
    cfg = EngineConfig(preset="solo_piano")
    _assertDualSphereHairpinDirections()

    notes = [
        NoteEvent(
            instrumentId="piano_rh", midiPitch=60, onsetSec=round(k * 0.5, 4),
            offsetSec=round(k * 0.5 + 0.45, 4), velocity=80, rawVelocity=80,
            dynamic="p" if k < 4 else "f",
        )
        for k in range(16)
    ]
    g = CandidateNoteGraph(
        presetName="solo_piano",
        durationSec=8.0,
        tempoBpm=120.0,
        timeSigNum=4,
        timeSigDen=4,
        notes=notes,
        beatTimesSec=[round(k * 0.5, 4) for k in range(17)],
        beatTemposBpm=[120.0] * 16,
        beatPlaybackDynamics=[
            "p", "mp", "mf", "mf", "f", "f", "f", "f",
            "f", "mf", "mp", "mp", "p", "p", "p", "p",
        ],
        hairpins=[
            HairpinEvent(
                instrumentId="piano_rh", wedgeType="crescendo", startSec=0.0, endSec=2.0,
                startDynamic="p", endDynamic="f", hidden=False, source="sphere_print",
            ),
            HairpinEvent(
                instrumentId="piano_rh", wedgeType="diminuendo", startSec=4.0, endSec=6.0,
                startDynamic="f", endDynamic="p", hidden=True, source="sphere_perform",
            ),
        ],
    )
    xmlP, msczP, wavP = tmp_path / "dual_sphere_ramp.musicxml", tmp_path / "dual_sphere_ramp.mscz", tmp_path / "dual_sphere_ramp.wav"
    exportCandidateGraph(
        graph=g, preset=preset, outMusicxml=xmlP, outMscz=msczP,
        title="WP1 Dual Sphere Ramp Probe", exportCfg=cfg.export, musescorePath=cfg.musescorePath,
    )
    assert _checkMusescoreSanity(msczP, cfg) == 0
    info = _inspectMsczHairpinsAndDynamics(msczP)
    assert info["visible_hairpins"] == 1 and info["hidden_hairpins"] >= 1 and info["hidden_dyn_inside_hairpin"] == 0

    runMusescoreBatch([(msczP, wavP)], musescorePath=cfg.musescorePath)
    y, sr = decodeAudio(wavP, sampleRate=44100, ffmpegPath=cfg.ffmpegPath)
    assert len(y) >= int(8.0 * sr), f"Rendered WAV truncated: len(y)={len(y)} < {int(8.0 * sr)}"

    beatDbs = []
    for k in range(16):
        s0, s1 = int(round((k * 0.5 + 0.03) * sr)), int(round((k * 0.5 + 0.35) * sr))
        seg = y[s0:s1].astype(np.float64)
        beatDbs.append(round(20.0 * math.log10(max(1e-7, math.sqrt(float(np.mean(seg * seg))))), 2))

    crescDiffs = [beatDbs[k + 1] - beatDbs[k] for k in range(4)]
    dimDiffs = [beatDbs[k + 1] - beatDbs[k] for k in range(8, 12)]
    assert all(d > 0.8 for d in crescDiffs) and (beatDbs[4] - beatDbs[0]) >= 10.0, f"Crescendo failed: {beatDbs[:5]}"
    assert all(d < -0.8 for d in dimDiffs) and (beatDbs[8] - beatDbs[12]) >= 10.0, f"Diminuendo failed: {beatDbs[8:13]}"
    # Steady plateau verification: beats 4..7 (steady f) & beats 12..15 (steady p) must NOT drift!
    assert (max(beatDbs[4:8]) - min(beatDbs[4:8])) <= 2.5, f"Steady 'f' plateau drifted: {beatDbs[4:8]}"
    assert (max(beatDbs[12:16]) - min(beatDbs[12:16])) <= 2.5, f"Steady 'p' plateau drifted: {beatDbs[12:16]}"


def _buildClosingCadencePiece() -> tuple[list[NoteEvent], float]:
    # 12-bar piece (48 beats, ~0.50s/beat). Bar 11 has a 21-note ascending scale (`21.12s..22.22s`, dt=55ms)
    # landing on final unison octave A5+A6 at `tCad = 22.30s`.
    notes = [
        NoteEvent(instrumentId="piano_rh", midiPitch=69, onsetSec=round(k * 0.50, 4), offsetSec=round(k * 0.50 + 0.40, 4), velocity=80)
        for k in range(40)
    ]
    scalePitches = [57, 59, 60, 62, 64, 66, 68, 69, 71, 72, 74, 76, 78, 80, 81, 83, 84, 86, 88, 90, 92]
    tS = 21.12
    for sp in scalePitches:
        notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=sp, onsetSec=round(tS, 4), offsetSec=round(tS + 0.05, 4), velocity=82))
        tS += 0.055
    tCad = round(tS + 0.025, 4)
    notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=93, onsetSec=tCad, offsetSec=tCad + 0.40, velocity=105))
    notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=81, onsetSec=round(tCad + 0.012, 4), offsetSec=tCad + 0.40, velocity=98))
    return notes, tCad


def _assertApplauseGuardPreservesFinalChord(notes: list[NoteEvent], tCad: float, beatsEarly: list[float], dbs: list[int]) -> None:
    applauseGlitches = [
        NoteEvent(instrumentId="piano_rh", midiPitch=74, onsetSec=round(tCad + 3.50, 4), offsetSec=round(tCad + 3.59, 4), velocity=55),
        NoteEvent(instrumentId="piano_lh", midiPitch=45, onsetSec=round(tCad + 3.62, 4), offsetSec=round(tCad + 3.71, 4), velocity=50),
    ]
    trimmed = _trimTailApplauseGlitches(notes + applauseGlitches, strictGap=False)
    assert len(trimmed) == len(notes), f"Applause glitches not cleanly trimmed: got {len(trimmed)}, expected {len(notes)}"
    assert max(n.onsetSec for n in trimmed) <= tCad + 0.02, "Post-cadence applause survived trimming"
    assert any(n.midiPitch == 93 and abs(n.onsetSec - tCad) < 1e-4 for n in trimmed), "Final RH cadence note was cut"
    assert any(n.midiPitch == 81 and abs(n.onsetSec - (tCad + 0.012)) < 1e-3 for n in trimmed), "Final LH cadence note was cut"

    alignedPostTrim, dbsPostTrim = _alignFinalCadenceAllargando(beatsEarly, dbs, tsNum=4, cleanNotes=trimmed)
    fbCadTrim = mapTimeToFractionalBeat(tCad, alignedPostTrim, 120.0)
    assert len(alignedPostTrim) == len(beatsEarly) and dbsPostTrim == dbs
    assert 44.0 <= fbCadTrim < 44.15, f"Post-trim cadence alignment drifted: fbCad={fbCadTrim:.3f}"

    # Negative control: a sustained fermata coda chord (dur=1.2s) after a pause must NOT be trimmed as applause!
    fermataCoda = [
        NoteEvent(instrumentId="piano_rh", midiPitch=93, onsetSec=round(tCad + 3.50, 4), offsetSec=round(tCad + 4.70, 4), velocity=88),
        NoteEvent(instrumentId="piano_lh", midiPitch=57, onsetSec=round(tCad + 3.50, 4), offsetSec=round(tCad + 4.70, 4), velocity=86),
    ]
    kept = _trimTailApplauseGlitches(notes + fermataCoda, strictGap=False)
    assert len(kept) == len(notes) + 2, f"Sustained fermata coda wrongly trimmed as applause: {len(kept)}"


def test_wp1_3_final_cadence_allargando_and_applause_guard() -> None:
    """FX139.2: Verify early/late cadence allargando alignment, beat conservation, and real post-cadence applause guard."""
    notes, tCad = _buildClosingCadencePiece()
    lastScaleT = notes[-3].onsetSec

    # Case A: Beat 44 (Bar 12 Beat 1) lands 300ms TOO EARLY (22.00s vs tCad ~ 22.30s)
    beatsEarly = [round(k * 0.50, 4) for k in range(48)]
    dbs = list(range(0, 48, 4))
    alignedA, dbsA = _alignFinalCadenceAllargando(beatsEarly, dbs, tsNum=4, cleanNotes=notes)
    assert len(alignedA) == len(beatsEarly) and dbsA == dbs
    fbScaleA, fbCadA = mapTimeToFractionalBeat(lastScaleT, alignedA, 120.0), mapTimeToFractionalBeat(tCad, alignedA, 120.0)
    assert fbScaleA < 44.0 and 44.0 <= fbCadA < 44.15, f"Case A failed: scale={fbScaleA:.3f}, cad={fbCadA:.3f}"

    # Case B: Beat 44 (Bar 12 Beat 1) lands 200ms TOO LATE (22.50s vs tCad ~ 22.30s)
    beatsLate = [round(k * 0.50, 4) for k in range(40)] + [20.55, 21.18, 21.84, 22.50, 23.10, 23.70]
    dbsBIn = list(range(0, len(beatsLate), 4))
    alignedB, dbsB = _alignFinalCadenceAllargando(beatsLate, dbsBIn, tsNum=4, cleanNotes=notes)
    assert len(alignedB) == len(beatsLate) and dbsB == dbsBIn
    fbScaleB, fbCadB = mapTimeToFractionalBeat(lastScaleT, alignedB, 120.0), mapTimeToFractionalBeat(tCad, alignedB, 120.0)
    assert fbScaleB < 44.0 and 44.0 <= fbCadB < 44.15, f"Case B failed: scale={fbScaleB:.3f}, cad={fbCadB:.3f}"

    # Real Applause Guard verification (trims short post-cadence applause without cutting final chord)
    _assertApplauseGuardPreservesFinalChord(notes, tCad, beatsEarly, dbs)
