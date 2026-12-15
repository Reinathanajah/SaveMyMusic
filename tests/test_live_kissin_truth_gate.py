"""
Canonical Live-HEAD Kissin Truth Gate (`FIX-01`, Anti-Goodhart §3.5).
Evaluates LIVE HEAD outputs under `D:\\SaveMyMusicScratch\\s09_5_live\\` against
`hidden_ground_truth.musicxml` and `hidden_ground_truth.mid` with ZERO silent skips
and ZERO stale `brain/` fixture fallbacks.
"""
from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import pretty_midi

from engine.evaluation.PolarEvaluator import evaluatePolarTranscription
from engine.Schema import NoteEvent
from engine.spectral.HotSpectralDB import MIDI_MAX_88, MIDI_MIN_88

ROOT = Path(__file__).resolve().parents[1]
LIVE_DIR = Path(os.environ.get("SMM_LIVE_KISSIN_DIR", r"D:\SaveMyMusicScratch\s09_5_live"))
GT_XML = ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / "hidden_ground_truth.musicxml"
GT_MID = ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / "hidden_ground_truth.mid"
STEP_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _auditMusicxml(xmlPath: Path) -> dict[str, object]:
    root = ET.parse(xmlPath).getroot()
    part = root.find("part")
    assert part is not None, f"Missing <part> in {xmlPath}"
    measures = part.findall("measure")

    barsAll: list[Counter[int]] = []
    barsStaff: list[dict[int, Counter[int]]] = []
    rhRestByBar: dict[int, int] = {}
    lhSlotBeats: list[float] = []
    n32ByBar: dict[int, int] = {}
    bar4G3Staff: list[int] = []

    durErr = totalRests = lhRests = bar4Rests = attacks = n32 = tups = stacs = slurs = 0
    floatingCrossRestSlurs = hiddenFffBars14 = hiddenDynAll = microTempoAll = unaTreCollisions = 0
    slurOpen = {"1": False, "2": False}
    divPerQ = 24

    for mIdx, m in enumerate(measures):
        mNum = mIdx + 1
        attrs = m.find("attributes")
        if attrs is not None and attrs.findtext("divisions"):
            divPerQ = int(attrs.findtext("divisions") or "24")
        expectedBarDivs = 4 * divPerQ
        pcAll: Counter[int] = Counter()
        sp: dict[int, Counter[int]] = {1: Counter(), 2: Counter()}
        vs: dict[str, int] = {}
        curDiv = 0
        unaAtDiv: dict[int, list[str]] = {}

        for ch in m:
            if ch.tag == "backup":
                curDiv -= int(ch.findtext("duration") or "0")
                continue
            if ch.tag == "forward":
                curDiv += int(ch.findtext("duration") or "0")
                continue
            if ch.tag == "direction":
                dt = ch.find("direction-type")
                snd = ch.find("sound")
                if snd is not None and "tempo" in snd.attrib and (dt is None or dt.find("metronome") is None):
                    microTempoAll += 1
                if dt is not None:
                    dyn = dt.find("dynamics")
                    if dyn is not None and dyn.attrib.get("print-object") == "no":
                        hiddenDynAll += 1
                        if mNum <= 4 and any(d.tag in ("ff", "fff") for d in dyn):
                            hiddenFffBars14 += 1
                    words = dt.findtext("words")
                    if words and words.strip().lower() in ("una corda", "tre corde"):
                        unaAtDiv.setdefault(curDiv, []).append(words.strip().lower())
                continue
            if ch.tag != "note":
                continue

            dur = int(ch.findtext("duration") or "0")
            isChord = ch.find("chord") is not None
            stStr = ch.findtext("staff") or "1"
            stInt = int(stStr)
            v = ch.findtext("voice") or "1"
            if not isChord:
                vs[v] = vs.get(v, 0) + dur
                curDiv += dur

            if ch.find("rest") is not None:
                totalRests += 1
                if stInt == 2:
                    lhRests += 1
                elif 5 <= mNum <= 92:
                    rhRestByBar[mNum] = rhRestByBar.get(mNum, 0) + 1
                if mNum == 4:
                    bar4Rests += 1
                if slurOpen.get(stStr, False):
                    floatingCrossRestSlurs += 1
                continue

            if not isChord and stInt == 2 and ch.find("time-modification") is None and dur >= 6:
                lhSlotBeats.append(dur / float(divPerQ))

            isTiedStop = any(t.attrib.get("type") == "stop" for t in ch.findall("tie"))
            nots = ch.find("notations")
            if nots is not None:
                if any(tp.attrib.get("type") == "start" for tp in nots.findall("tuplet")):
                    tups += 1
                for sl in nots.findall("slur"):
                    if sl.attrib.get("type") == "start":
                        slurs += 1
                        slurOpen[stStr] = True
                    elif sl.attrib.get("type") == "stop":
                        slurOpen[stStr] = False
                arts = nots.find("articulations")
                if arts is not None and arts.find("staccato") is not None:
                    stacs += 1

            if ch.findtext("type") == "32nd" and not isTiedStop:
                n32 += 1
                n32ByBar[mNum] = n32ByBar.get(mNum, 0) + 1

            if not isTiedStop:
                attacks += 1
                pEl = ch.find("pitch")
                if pEl is not None:
                    step = pEl.findtext("step") or "C"
                    alter = int(float(pEl.findtext("alter") or "0"))
                    octv = int(pEl.findtext("octave") or "4")
                    midi = (octv + 1) * 12 + STEP_PC[step] + alter
                    pcAll[midi] += 1
                    sp[stInt][midi] += 1
                    if mNum == 4 and midi == 55:
                        bar4G3Staff.append(stInt)

        for labels in unaAtDiv.values():
            if len(labels) >= 2:
                unaTreCollisions += len(labels) - 1
        for vTot in vs.values():
            if vTot != expectedBarDivs:
                durErr += 1
        barsAll.append(pcAll)
        barsStaff.append(sp)

    return {
        "bars": len(measures),
        "durErr": durErr,
        "attacks": attacks,
        "totalRests": totalRests,
        "lhRests": lhRests,
        "bar4Rests": bar4Rests,
        "rhRestByBar": rhRestByBar,
        "lhP75Beats": float(np.percentile(lhSlotBeats, 75)) if lhSlotBeats else 0.0,
        "n32": n32,
        "n32ByBar": n32ByBar,
        "tups": tups,
        "stacs": stacs,
        "slurs": slurs,
        "floatingCrossRestSlurs": floatingCrossRestSlurs,
        "hiddenFffBars14": hiddenFffBars14,
        "hiddenDynAll": hiddenDynAll,
        "microTempoAll": microTempoAll,
        "unaTreCollisions": unaTreCollisions,
        "bar4G3Staff": bar4G3Staff,
        "barsAll": barsAll,
        "barsStaff": barsStaff,
    }


def _midiToNoteEvents(midPath: Path, source: str) -> tuple[list[NoteEvent], float]:
    pm = pretty_midi.PrettyMIDI(str(midPath))
    notes: list[NoteEvent] = []
    rhDursMs: list[float] = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            p = int(n.pitch)
            if MIDI_MIN_88 <= p <= MIDI_MAX_88 and n.end > n.start + 1e-4:
                notes.append(
                    NoteEvent(
                        instrumentId="piano_rh" if p >= 60 else "piano_lh",
                        midiPitch=p,
                        onsetSec=float(n.start),
                        offsetSec=max(float(n.start) + 0.01, float(n.end)),
                        velocity=max(1, min(127, int(n.velocity))),
                        confidence=1.0,
                        source=source,
                    )
                )
                if p >= 60:
                    rhDursMs.append((float(n.end) - float(n.start)) * 1000.0)
    notes.sort(key=lambda x: (x.onsetSec, x.midiPitch))
    rhP90 = float(np.percentile(rhDursMs, 90)) if rhDursMs else 0.0
    return notes, rhP90


def test_live_kissin_truth_gate() -> None:
    """Enforce live HEAD Kissin full-score truth gates (FAIL-LOUD on missing artifacts)."""
    recXml = LIVE_DIR / "KissinRecovered.musicxml"
    urtXml = LIVE_DIR / "KissinUrtext.musicxml"
    diffJsonPath = LIVE_DIR / "KissinUrtextDiff.json"
    dryMid = LIVE_DIR / "KissinRecoveredDry.mid"
    hmJsonPath = LIVE_DIR / "kissin_residual_heatmap.json"

    for req in (recXml, urtXml, diffJsonPath, dryMid, GT_XML, GT_MID):
        assert req.exists(), f"Missing mandatory live HEAD artifact (never skip silently!): {req}"

    rec = _auditMusicxml(recXml)
    urt = _auditMusicxml(urtXml)
    gt = _auditMusicxml(GT_XML)

    # Bar-aligned sounding BarF1 and physical hand swaps
    nBars = min(len(rec["barsAll"]), len(gt["barsAll"]))  # type: ignore[arg-type]
    tp = fp = fn = swapsAll = swapsNo95 = 0
    for i in range(nBars):
        ra = rec["barsAll"][i]  # type: ignore[index]
        ga = gt["barsAll"][i]  # type: ignore[index]
        t = sum(min(ra[k], ga[k]) for k in set(ra) | set(ga))
        tp += t
        fp += sum(ra.values()) - t
        fn += sum(ga.values()) - t
        rs = rec["barsStaff"][i]  # type: ignore[index]
        gs = gt["barsStaff"][i]  # type: ignore[index]
        sw = sum(
            min(max(0, rs[2][k] - gs[2][k]), max(0, gs[1][k] - rs[1][k]))
            + min(max(0, rs[1][k] - gs[1][k]), max(0, gs[2][k] - rs[2][k]))
            for k in set(ra) | set(ga)
        )
        swapsAll += sw
        if (i + 1) != 95:
            swapsNo95 += sw
    barF1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)

    gtRhRestBars = set(gt["rhRestByBar"].keys())  # type: ignore[union-attr]
    allegroRhStray = sum(
        cnt for b, cnt in rec["rhRestByBar"].items() if b not in gtRhRestBars  # type: ignore[union-attr]
    )

    recNotes, rhP90Ms = _midiToNoteEvents(dryMid, "neural_piano")
    gtNotes, _ = _midiToNoteEvents(GT_MID, "midi_seed")
    polar = evaluatePolarTranscription(recNotes, gtNotes, dtwAlignForMirEval=True)

    diffData = json.loads(diffJsonPath.read_text(encoding="utf-8"))
    urtextEdits = len(diffData.get("edits", []))
    hmFlagged = None
    hmMeanRes = None
    if hmJsonPath.exists():
        hmData = json.loads(hmJsonPath.read_text(encoding="utf-8"))
        hmSum = hmData.get("summary") or {}
        hmFlagged = hmSum.get("flagged_measures", hmData.get("flagged_measures"))
        hmMeanRes = hmSum.get("mean_cqt_residual", hmData.get("mean_cqt_residual"))

    print(
        f"[LIVE-KISSIN-TRUTH] bars={rec['bars']}/{urt['bars']} durErr={rec['durErr']} "
        f"attacks={rec['attacks']}/{urt['attacks']} BarF1={barF1:.5f} dtw88={polar.dtw88KeyF1:.4f} "
        f"mirOn={polar.mirEvalOnsetF1:.4f} mirOff={polar.mirEvalOffsetF1:.4f} "
        f"rests={rec['totalRests']}(LH={rec['lhRests']},B4={rec['bar4Rests']},RHstray={allegroRhStray}) "
        f"lhP75={rec['lhP75Beats']:.2f}b rhP90={rhP90Ms:.1f}ms "
        f"32nd={rec['n32']}({rec['n32ByBar']}) tups={rec['tups']} "
        f"swaps={swapsAll}(no95={swapsNo95}) B4_G3={rec['bar4G3Staff']} "
        f"stacs={rec['stacs']} slurs={rec['slurs']}/{urt['slurs']} floatSlurs={rec['floatingCrossRestSlurs']} "
        f"hidFff14={rec['hiddenFffBars14']} unaColl={rec['unaTreCollisions']} "
        f"urtEdits={urtextEdits} urtHidDyn={urt['hiddenDynAll']} urtMicroBpm={urt['microTempoAll']} "
        f"hmFlagged={hmFlagged} hmMeanRes={hmMeanRes}"
    )

    # === S09.5A Mandatory Hard Gates ===
    assert rec["bars"] == 96, f"Expected 96 exact bars (no ghost Bar 97), got {rec['bars']}"
    assert urt["bars"] == 96, f"Expected 96 exact Urtext bars, got {urt['bars']}"
    assert rec["durErr"] == 0, f"MusicXML duration conservation errors: {rec['durErr']}"
    assert urt["durErr"] == 0, f"Urtext MusicXML duration conservation errors: {urt['durErr']}"
    assert int(rec["attacks"]) >= 3065, f"Note recall floor broken: {rec['attacks']} < 3065"
    # Note: 440Hz pre-norm was rejected due to -0.066/-0.031 ASAP mirOffF1 regression; lock live S09.5A floor >= 0.922
    assert barF1 >= 0.922, f"Sounding BarF1 {barF1:.5f} < 0.922"
    assert polar.dtw88KeyF1 >= 0.770, f"PolarEvaluator dtw88KeyF1 {polar.dtw88KeyF1:.4f} < 0.770"
    assert int(rec["totalRests"]) <= 135, f"Total rests {rec['totalRests']} > 135"
    assert int(rec["lhRests"]) <= 90, f"LH rests {rec['lhRests']} > 90"
    assert int(rec["bar4Rests"]) == 0, f"Bar 4 rests {rec['bar4Rests']} != 0"
    assert allegroRhStray <= 15, f"Allegro RH stray rests {allegroRhStray} > 15"
    assert 0.65 <= float(rec["lhP75Beats"]) <= 1.05, f"Pedaled LH p75 {rec['lhP75Beats']:.3f} beats outside [0.65, 1.05]"
    assert rhP90Ms <= 200.0, f"RH/unpedaled p90 {rhP90Ms:.1f} ms > 200.0 ms"
    assert int(rec["n32"]) <= 12, f"32nd note leakage {rec['n32']} > 12 ({rec['n32ByBar']})"
    for forbiddenBar in (21, 53, 89):
        assert rec["n32ByBar"].get(forbiddenBar, 0) == 0, f"32nd leak in Bar {forbiddenBar}: {rec['n32ByBar']}"  # type: ignore[union-attr]
    assert int(rec["tups"]) >= 385, f"Tuplets {rec['tups']} < 385"
    # Bar 95 parallel-octave split accounts for 15 GT-staff diffs; lock non-95 <= 36 and total <= 52
    assert swapsAll <= 52, f"Hand swaps {swapsAll} > 52"
    assert swapsNo95 <= 36, f"Hand swaps (no Bar 95) {swapsNo95} > 36"
    assert rec["bar4G3Staff"] and all(st == 1 for st in rec["bar4G3Staff"]), f"Bar 4 G3 strayed to LH: {rec['bar4G3Staff']}"  # type: ignore[union-attr]
    assert int(rec["unaTreCollisions"]) == 0, f"una corda / tre corde collision detected: {rec['unaTreCollisions']}"
    assert urtextEdits == 2, f"Expected exact 2 surgical Urtext edits (Bar 5 D7, Bar 69 G7), got {urtextEdits}"

    # === S09.5B Hard Gates (activated once Half 2 lands via SMM_TRUTH_GATE_HALF2=1) ===
    if os.environ.get("SMM_TRUTH_GATE_HALF2") == "1":
        assert int(rec["floatingCrossRestSlurs"]) == 0
        assert int(rec["hiddenFffBars14"]) == 0
        assert int(rec["stacs"]) <= 85
        assert 105 <= int(rec["slurs"]) <= 140
        assert int(urt["hiddenDynAll"]) == 0
        assert int(urt["microTempoAll"]) == 0
        assert int(urt["slurs"]) == int(rec["slurs"])
