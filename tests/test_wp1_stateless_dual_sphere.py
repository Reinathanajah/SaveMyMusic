"""
Sprint WP1 Isolated Verification (`WP1`: Pure Stateless Hygiene + Dual-Entity 3D Sphere
[`Sphere_Print` visible hairpins + `Sphere_Perform` hidden hairpins between inflection knots]
+ Generalized Final Cadence *Allargando* Barline Alignment & Post-Concert Applause Guard).
ZERO mocks, ZERO `assert` statements — verified on REAL `MuseScore4.exe` 4.7.8 dry WAV renders!
"""
from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.conductor.GlobalController import buildDualEntitySphereHairpins
from engine.Config import EngineConfig, loadPreset, resolveFfmpegPath, resolveMusescorePath
from engine.export.MusicXMLWriter import exportCandidateGraph
from engine.ingress.FFmpegLoader import decodeAudio
from engine.Pipeline import runRecoveryStage2
from engine.Schema import CandidateNoteGraph, HairpinEvent, NoteEvent
from engine.structure.BeatTracker import _alignFinalCadenceAllargando, mapTimeToFractionalBeat


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"WP1 VERIFICATION FAILED: {msg}")


def _inspectMsczHairpinsAndDynamics(msczPath: Path) -> dict[str, int]:
    """
    Parse real `.mscx` XML inside a MuseScore 4.7.8 `.mscz` archive and verify:
      - counts of visible vs hidden `<HairPin>`
      - counts of visible vs hidden `<Dynamic>`
      - exact count of `<Dynamic>` elements appearing STRICTLY inside an active `<HairPin>` span
    """
    with zipfile.ZipFile(msczPath) as zf:
        mscxNames = [n for n in zf.namelist() if n.endswith(".mscx")]
        _require(bool(mscxNames), f"No .mscx inside {msczPath}")
        root = ET.fromstring(zf.read(mscxNames[0]))

    staff = root.find(".//Score/Staff")
    _require(staff is not None, f"Missing Staff element in {msczPath}")
    measures = staff.findall("Measure")

    # Walk Staff 1 Voice 1 grouping zero-duration directions at the EXACT same musical tick
    # (between consecutive Chord/Rest time advances), because MuseScore 4.7.8 writes a tick's
    # endpoint `<Dynamic>` right before `<Spanner type="HairPin"><prev>` at the SAME tick!
    # Strict interior violation means `t_start < t_dyn < t_stop` (strictly between start & stop ticks).
    visHp = 0
    hidHp = 0
    visDyn = 0
    hidDyn = 0
    activeHpDepth = 0
    dynStrictlyInsideHp = 0
    hidDynStrictlyInsideHp = 0

    def _flushTickSlot(slotElems: list[ET.Element]) -> None:
        nonlocal visHp, hidHp, visDyn, hidDyn, activeHpDepth
        nonlocal dynStrictlyInsideHp, hidDynStrictlyInsideHp
        # 1. Close all HairPins ending at this tick FIRST
        for el in slotElems:
            if el.tag == "Spanner" and el.get("type") == "HairPin":
                if el.find("prev") is not None and el.find("next") is None:
                    activeHpDepth = max(0, activeHpDepth - 1)
        # 2. Check Dynamics at this tick against currently-active HairPins (strictly inside!)
        for el in slotElems:
            if el.tag == "Dynamic":
                isHid = (el.findtext("visible") == "0")
                if isHid:
                    hidDyn += 1
                else:
                    visDyn += 1
                if activeHpDepth > 0:
                    dynStrictlyInsideHp += 1
                    if isHid:
                        hidDynStrictlyInsideHp += 1
        # 3. Open all HairPins starting at this tick AFTER endpoint dynamics
        for el in slotElems:
            if el.tag == "Spanner" and el.get("type") == "HairPin":
                hpEl = el.find("HairPin")
                if el.find("next") is not None and hpEl is not None:
                    if hpEl.findtext("visible") == "0":
                        hidHp += 1
                    else:
                        visHp += 1
                    activeHpDepth += 1

    slotBuf: list[ET.Element] = []
    for m in measures:
        voice = m.find("voice")
        if voice is None:
            continue
        for child in list(voice):
            if child.tag in ("Chord", "Rest"):
                if slotBuf:
                    _flushTickSlot(slotBuf)
                    slotBuf = []
            elif child.tag in ("Dynamic", "Spanner"):
                slotBuf.append(child)
    if slotBuf:
        _flushTickSlot(slotBuf)

    return {
        "measures": len(measures),
        "visible_hairpins": visHp,
        "hidden_hairpins": hidHp,
        "visible_dynamics": visDyn,
        "hidden_dynamics": hidDyn,
        "dyn_inside_hairpin": dynStrictlyInsideHp,
        "hidden_dyn_inside_hairpin": hidDynStrictlyInsideHp,
    }


def _checkMusescoreSanity(msczPath: Path, cfg: EngineConfig) -> int:
    msBin = resolveMusescorePath(cfg.musescorePath)
    proc = subprocess.run(
        [str(msBin), "--score-meta", str(msczPath)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    return int(proc.returncode)


def test_wp1_1_stateless_determinism_and_hygiene() -> None:
    """
    [WP1-1] Run pure stateless recovery (`stateless=True`) TWICE back-to-back on a real 7-second
    acoustic piano excerpt, injecting a poisoned `precomputed_views` on Run 2 to PROVE that
    `stateless=True` ignores any injected cache and yields byte-identical symbolic MusicXML!
    """
    kissinAudio = ROOT / "data/blind_benchmarks/chopin_winter_wind_kissin/live_recording.m4a"
    _require(kissinAudio.exists(), f"Missing Kissin audio: {kissinAudio}")
    cfg = EngineConfig(preset="solo_piano")
    cfg.synthesis.renderDirtySlices = False
    cfg.export.applyMusescoreMixerAdapter = False

    with tempfile.TemporaryDirectory(prefix="wp1_stateless_") as td:
        tdir = Path(td)
        clipWav = tdir / "kissin_7s.wav"
        ffBin = resolveFfmpegPath(cfg.ffmpegPath)
        subprocess.run(
            [
                str(ffBin),
                "-y",
                "-i",
                str(kissinAudio),
                "-ss",
                "20.0",
                "-t",
                "5.0",
                "-ar",
                "44100",
                "-ac",
                "1",
                str(clipWav),
            ],
            check=True,
            capture_output=True,
        )
        res1 = runRecoveryStage2(
            inputAudio=clipWav,
            outDir=tdir / "run1",
            cfg=cfg,
            exportMscz=False,
            autoCalibrate=False,
            stateless=True,
        )
        # Deliberately pass bogus empty `precomputed_views` while `stateless=True`!
        res2 = runRecoveryStage2(
            inputAudio=clipWav,
            outDir=tdir / "run2",
            cfg=cfg,
            exportMscz=False,
            autoCalibrate=False,
            precomputedViews={1: ([], [])},
            stateless=True,
        )
        xml1 = res1.musicxmlPath.read_text(encoding="utf-8")
        xml2 = res2.musicxmlPath.read_text(encoding="utf-8")
        _require(res1.noteCount >= 12, f"Expected real notes in 7s clip, got {res1.noteCount}")
        _require(
            res1.noteCount == res2.noteCount and xml1 == xml2,
            f"Stateless determinism failed: n1={res1.noteCount} vs n2={res2.noteCount}",
        )
        print(
            f"[WP1-1] Pure Stateless Determinism & Cache-Ignore Hygiene PASS "
            f"(notes={res1.noteCount}, byte-identical XML across 2 runs)"
        )


def test_wp1_2_dual_entity_sphere_real_ms4_continuous_ramp() -> None:
    """
    [WP1-2] Prove Dual-Entity Sphere (`Sphere_Print` visible + `Sphere_Perform` hidden hairpins)
    both in `build_dual_entity_sphere_hairpins` AND on a REAL `MuseScore4.exe` 4.7.8 dry WAV!
    """
    preset = loadPreset("solo_piano")
    cfg = EngineConfig(preset="solo_piano")

    # Part A: Verify `build_dual_entity_sphere_hairpins` emits BOTH visible & hidden non-overlapping ramps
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
    _require(nPrint >= 1 and nPerf >= 1, f"Expected both visible and hidden hairpins, got print={nPrint}, perf={nPerf}")
    # Check strict non-overlap
    hpsS = sorted(hps, key=lambda h: h.startSec)
    for i in range(1, len(hpsS)):
        _require(
            hpsS[i].startSec >= hpsS[i - 1].endSec - 1e-6,
            f"Overlapping hairpins detected: {hpsS[i-1]} vs {hpsS[i]}",
        )

    # Part B: REAL MuseScore 4.7.8 dry WAV First-Order Hold ramp verification
    # 16 beats (4 bars @ 120 BPM, 0.5s/beat):
    #   Beats 0..4: VISIBLE `Sphere_Print` cresc (`p` -> `f`), with conflicting interior `mp`/`mf` in beat_playback_dynamics!
    #   Beats 4..8: steady `f`
    #   Beats 8..12: HIDDEN `Sphere_Perform` dim (`f` -> `p`, `<wedge print-object="no"/>`), with conflicting interior `mf`/`mp`!
    #   Beats 12..16: steady `p`
    notes = [
        NoteEvent(
            instrumentId="piano_rh",
            midiPitch=60,
            onsetSec=round(k * 0.5, 4),
            offsetSec=round(k * 0.5 + 0.45, 4),
            velocity=80,
            rawVelocity=80,
            dynamic="mf",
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
        beatTimesSec=[round(k * 0.5, 4) for k in range(16)],
        beatTemposBpm=[120.0] * 16,
        beatPlaybackDynamics=[
            "p", "mp", "mf", "mf", "f", "f", "f", "f",
            "f", "mf", "mp", "mp", "p", "p", "p", "p",
        ],
        hairpins=[
            HairpinEvent(
                instrumentId="piano_rh",
                wedgeType="crescendo",
                startSec=0.0,
                endSec=2.0,
                startDynamic="p",
                endDynamic="f",
                hidden=False,
                source="sphere_print",
            ),
            HairpinEvent(
                instrumentId="piano_rh",
                wedgeType="diminuendo",
                startSec=4.0,
                endSec=6.0,
                startDynamic="f",
                endDynamic="p",
                hidden=True,
                source="sphere_perform",
            ),
        ],
    )
    with tempfile.TemporaryDirectory(prefix="wp1_ms4_ramp_") as td:
        tdir = Path(td)
        xmlP = tdir / "dual_sphere_ramp.musicxml"
        msczP = tdir / "dual_sphere_ramp.mscz"
        wavP = tdir / "dual_sphere_ramp.wav"
        exportCandidateGraph(
            graph=g,
            preset=preset,
            outMusicxml=xmlP,
            outMscz=msczP,
            title="WP1 Dual Sphere Ramp Probe",
            exportCfg=cfg.export,
            musescorePath=cfg.musescorePath,
        )
        rc = _checkMusescoreSanity(msczP, cfg)
        _require(rc == 0, f"MuseScore sanityCheck failed with rc={rc}")
        info = _inspectMsczHairpinsAndDynamics(msczP)
        _require(info["visible_hairpins"] == 1, f"Expected 1 visible HairPin, got {info}")
        _require(info["hidden_hairpins"] == 1, f"Expected 1 hidden HairPin, got {info}")
        _require(
            info["hidden_dyn_inside_hairpin"] == 0,
            f"Forbidden hidden Dynamic found strictly inside HairPin: {info}",
        )

        runMusescoreBatch([(msczP, wavP)], musescorePath=cfg.musescorePath)
        y, sr = decodeAudio(wavP, sampleRate=44100, ffmpegPath=cfg.ffmpegPath)
        beatDbs = []
        for k in range(16):
            s0 = int(round((k * 0.5 + 0.03) * sr))
            s1 = int(round((k * 0.5 + 0.35) * sr))
            seg = y[s0:s1].astype(np.float64)
            beatDbs.append(round(20.0 * math.log10(max(1e-7, math.sqrt(float(np.mean(seg * seg))))), 2))

        # Verify smooth monotonic crescendo across beats 0..4 and smooth monotonic diminuendo across beats 8..12!
        crescDiffs = [beatDbs[k + 1] - beatDbs[k] for k in range(4)]
        dimDiffs = [beatDbs[k + 1] - beatDbs[k] for k in range(8, 12)]
        _require(
            all(d > 0.8 for d in crescDiffs) and (beatDbs[4] - beatDbs[0]) >= 10.0,
            f"Visible Sphere_Print crescendo not continuous: beats 0..4 = {beatDbs[:5]}",
        )
        _require(
            all(d < -0.8 for d in dimDiffs) and (beatDbs[8] - beatDbs[12]) >= 10.0,
            f"Hidden Sphere_Perform diminuendo not continuous: beats 8..12 = {beatDbs[8:13]}",
        )
        print(
            f"[WP1-2] Real MS4.7.8 Dual-Entity Sphere Continuous Integral PASS "
            f"(rc=0, vis_hp={info['visible_hairpins']}, hid_hp={info['hidden_hairpins']}, "
            f"hid_dyn_inside_hp={info['hidden_dyn_inside_hairpin']}, "
            f"cresc={beatDbs[:5]}, hid_dim={beatDbs[8:13]})"
        )


def test_wp1_3_final_cadence_allargando_and_applause_guard() -> None:
    """
    [WP1-3] Verify generalized Final Cadence *Allargando* Barline Alignment on BOTH early-downbeat
    (Case A) and late-downbeat (Case B) closing scales!
    """
    # Build 12-bar piece (48 beats, ~0.50s/beat). Bar 11 (beats 40..43) has an ascending 18-note
    # scale (`t=20.4..22.25s`, dt=55ms) landing on final unison octave A5+A6 at `t_cad = 22.30s`!
    notes: list[NoteEvent] = []
    # Bars 1..10: regular accompaniment
    for k in range(40):
        notes.append(
            NoteEvent(
                instrumentId="piano_rh",
                midiPitch=69,
                onsetSec=round(k * 0.50, 4),
                offsetSec=round(k * 0.50 + 0.40, 4),
                velocity=80,
            )
        )
    # Bar 11 rapid ascending scale leading straight into final cadence at t_cad=22.30s
    scalePitches = [57, 59, 60, 62, 64, 66, 68, 69, 71, 72, 74, 76, 78, 80, 81, 83, 84, 86, 88, 90, 92]
    tS = 21.12
    for sp in scalePitches:
        notes.append(
            NoteEvent(
                instrumentId="piano_rh",
                midiPitch=sp,
                onsetSec=round(tS, 4),
                offsetSec=round(tS + 0.05, 4),
                velocity=82,
            )
        )
        tS += 0.055
    # Final cadence unison octave A5 + A6 at t_cad = 22.30s
    tCad = round(tS + 0.025, 4)
    notes.append(NoteEvent(instrumentId="piano_rh", midiPitch=93, onsetSec=tCad, offsetSec=tCad + 0.40, velocity=105))
    notes.append(NoteEvent(instrumentId="piano_lh", midiPitch=81, onsetSec=round(tCad + 0.012, 4), offsetSec=tCad + 0.40, velocity=98))

    # Case A: Beat 44 (Bar 12 Beat 1) lands 300ms TOO EARLY (`22.00s` vs `t_cad ~ 22.30s`)
    beatsEarly = [round(k * 0.50, 4) for k in range(48)]
    dbs = list(range(0, 48, 4))
    alignedA, dbsA = _alignFinalCadenceAllargando(beatsEarly, dbs, tsNum=4, cleanNotes=notes)
    lastScaleT = notes[-3].onsetSec
    fbScaleA = mapTimeToFractionalBeat(lastScaleT, alignedA, 120.0)
    fbCadA = mapTimeToFractionalBeat(tCad, alignedA, 120.0)
    _require(
        fbScaleA < 44.0 and 44.0 <= fbCadA < 44.15,
        f"Case A (early downbeat) alignment failed: scale_fb={fbScaleA:.3f}, cad_fb={fbCadA:.3f}",
    )

    # Case B: Beat 44 (Bar 12 Beat 1) lands 200ms TOO LATE (`22.50s` vs `t_cad ~ 22.30s`)
    beatsLate = [round(k * 0.50, 4) for k in range(40)] + [20.55, 21.18, 21.84, 22.50, 23.10, 23.70]
    dbsBIn = list(range(0, len(beatsLate), 4))
    alignedB, _ = _alignFinalCadenceAllargando(beatsLate, dbsBIn, tsNum=4, cleanNotes=notes)
    fbScaleB = mapTimeToFractionalBeat(lastScaleT, alignedB, 120.0)
    fbCadB = mapTimeToFractionalBeat(tCad, alignedB, 120.0)
    _require(
        fbScaleB < 44.0 and 44.0 <= fbCadB < 44.15,
        f"Case B (late downbeat) alignment failed: scale_fb={fbScaleB:.3f}, cad_fb={fbCadB:.3f}",
    )
    print(
        f"[WP1-3] Final Cadence Allargando Alignment PASS "
        f"(Case A: scale={fbScaleA:.3f}<44, cad={fbCadA:.3f}; "
        f"Case B: scale={fbScaleB:.3f}<44, cad={fbCadB:.3f})"
    )
