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
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pretty_midi

from engine.evaluation.PolarEvaluator import evaluatePolarTranscription
from engine.Schema import NoteEvent
from engine.spectral.HotSpectralDB import MIDI_MAX_88, MIDI_MIN_88

ROOT = Path(__file__).resolve().parents[1]
LIVE_DIR = Path(os.environ.get("SMM_LIVE_KISSIN_DIR", r"D:\SaveMyMusicScratch\s14b_live"))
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
    pedTags = stackedPed = hpTotal = redNotes = 0
    redTiedColorOk = True
    redNoteBars: dict[int, list[int]] = {}
    visDynByBar: dict[int, list[str]] = {}
    midBarVisDyns: list[tuple[int, int, list[str]]] = []
    v6Bars: list[int] = []
    bar65B3Rests: list[tuple[int, int]] = []
    wordsByBar: dict[int, list[str]] = {}
    metrosByBar: dict[int, list[str]] = {}
    octStarts: list[tuple[int, int]] = []
    octActive: dict[str, dict[str, object]] = {}
    octSpans: list[dict[str, object]] = []
    bar53Pedals: list[tuple[int, str]] = []
    rhBassClefBars: list[int] = []
    slurB5Lh = tenutosB69Lh = 0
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
        pedAtDiv: dict[int, list[str]] = {}

        for ch in m:
            if ch.tag == "backup":
                curDiv -= int(ch.findtext("duration") or "0")
                continue
            if ch.tag == "forward":
                curDiv += int(ch.findtext("duration") or "0")
                continue
            if ch.tag == "attributes":
                for cl in ch.findall("clef"):
                    if cl.attrib.get("number") == "1" and cl.findtext("sign") == "F":
                        rhBassClefBars.append(mNum)
                continue
            if ch.tag == "sound":
                if "tempo" in ch.attrib:
                    microTempoAll += 1
                continue
            if ch.tag == "direction":
                dts = ch.findall("direction-type")
                snd = ch.find("sound")
                dirStaff = ch.findtext("staff") or "1"
                offsetDiv = int(round(float(ch.findtext("offset") or "0")))
                effDiv = curDiv + offsetDiv
                hasMetro = any(d.find("metronome") is not None for d in dts)
                if snd is not None and "tempo" in snd.attrib and not hasMetro:
                    microTempoAll += 1
                for dt in dts:
                    mt = dt.find("metronome")
                    if mt is not None:
                        pm = mt.findtext("per-minute")
                        if pm:
                            metrosByBar.setdefault(mNum, []).append(pm)
                    dyn = dt.find("dynamics")
                    if dyn is not None:
                        tags = [d.tag for d in dyn]
                        if dyn.attrib.get("print-object") == "no":
                            hiddenDynAll += 1
                            if mNum <= 4 and any(t in ("ff", "fff") for t in tags):
                                hiddenFffBars14 += 1
                        else:
                            visDynByBar.setdefault(mNum, []).extend(tags)
                            if curDiv > 0:
                                midBarVisDyns.append((mNum, curDiv, tags))
                    words = dt.findtext("words")
                    if words:
                        wl = words.strip().lower()
                        wordsByBar.setdefault(mNum, []).append(wl)
                        if wl in ("una corda", "tre corde"):
                            unaAtDiv.setdefault(effDiv, []).append(wl)
                    ped = dt.find("pedal")
                    if ped is not None:
                        pedTags += 1
                        pType = ped.attrib.get("type", "")
                        pedAtDiv.setdefault(effDiv, []).append(pType)
                        if mNum == 53:
                            bar53Pedals.append((effDiv, pType))
                    wdg = dt.find("wedge")
                    if wdg is not None and wdg.attrib.get("type") in ("crescendo", "diminuendo"):
                        hpTotal += 1
                    osh = dt.find("octave-shift")
                    if osh is not None:
                        oType = osh.attrib.get("type", "")
                        if oType in ("down", "up"):
                            octStarts.append((mNum, curDiv))
                            octActive[dirStaff] = {
                                "type": "8va" if oType == "down" else "8vb",
                                "start": (mNum, curDiv),
                                "pitches": [],
                            }
                        elif oType == "stop" and dirStaff in octActive:
                            spInfo = octActive.pop(dirStaff)
                            spInfo["end"] = (mNum, curDiv)
                            octSpans.append(spInfo)
                continue
            if ch.tag != "note":
                continue

            dur = int(ch.findtext("duration") or "0")
            isChord = ch.find("chord") is not None
            stStr = ch.findtext("staff") or "1"
            stInt = int(stStr)
            v = ch.findtext("voice") or "1"
            if v == "6" and mNum not in v6Bars:
                v6Bars.append(mNum)
            if ch.find("rest") is not None and mNum == 65 and stInt == 1 and 48 <= curDiv < 72:
                bar65B3Rests.append((curDiv, dur))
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
                        if mNum == 5 and stInt == 2:
                            slurB5Lh += 1
                    elif sl.attrib.get("type") == "stop":
                        slurOpen[stStr] = False
                arts = nots.find("articulations")
                if arts is not None and arts.find("staccato") is not None:
                    stacs += 1
                if arts is not None and arts.find("tenuto") is not None and mNum == 69 and stInt == 2:
                    tenutosB69Lh += 1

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
                    if stStr in octActive:
                        octActive[stStr]["pitches"].append(midi)  # type: ignore[union-attr]
                    if mNum == 4 and midi == 55:
                        bar4G3Staff.append(stInt)
                    if ch.attrib.get("color", "").upper() == "#CC0000":
                        redNotes += 1
                        redNoteBars.setdefault(mNum, []).append(midi)
            if ch.attrib.get("color", "").upper() == "#CC0000" and nots is not None:
                for td in nots.findall("tied"):
                    if td.attrib.get("color", "").upper() != "#CC0000":
                        redTiedColorOk = False

        for labels in unaAtDiv.values():
            if len(labels) >= 2:
                unaTreCollisions += len(labels) - 1
        for acts in pedAtDiv.values():
            if len(acts) >= 2:
                stackedPed += len(acts) - 1
        for vTot in vs.values():
            if vTot != expectedBarDivs:
                durErr += 1
        barsAll.append(pcAll)
        barsStaff.append(sp)

    unsafe8va = [
        (s["start"], s["end"], min(s["pitches"]))  # type: ignore[arg-type]
        for s in octSpans
        if s["type"] == "8va" and s["pitches"] and min(s["pitches"]) < 67  # type: ignore[arg-type]
    ]
    unsafe8vb = [
        (s["start"], s["end"], max(s["pitches"]))  # type: ignore[arg-type]
        for s in octSpans
        if s["type"] == "8vb" and s["pitches"] and max(s["pitches"]) > 45  # type: ignore[arg-type]
    ]
    metroWordConflicts = [
        (m, metrosByBar[m], wordsByBar.get(m, []))
        for m in sorted(metrosByBar)
        if any(any(k in w for k in ("accel", "rit", "rall")) for w in wordsByBar.get(m, []))
    ]
    allegroSemplice = [
        (m, ws) for m, ws in sorted(wordsByBar.items()) if m >= 5 and any("semplice" in w for w in ws)
    ]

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
        "pedTags": pedTags,
        "stackedPed": stackedPed,
        "hpTotal": hpTotal,
        "visDynByBar": visDynByBar,
        "midBarVisDyns": midBarVisDyns,
        "v6Bars": v6Bars,
        "bar65B3Rests": bar65B3Rests,
        "wordsByBar": wordsByBar,
        "metrosByBar": metrosByBar,
        "octStarts": octStarts,
        "octSpanCount": len(octSpans),
        "unclosedOctSpans": len(octActive),
        "unsafe8va": unsafe8va,
        "unsafe8vb": unsafe8vb,
        "metroWordConflicts": metroWordConflicts,
        "allegroSemplice": allegroSemplice,
        "bar53Pedals": bar53Pedals,
        "rhBassClefBars": rhBassClefBars,
        "slurB5Lh": slurB5Lh,
        "tenutosB69Lh": tenutosB69Lh,
        "bar4G3Staff": bar4G3Staff,
        "barsAll": barsAll,
        "barsStaff": barsStaff,
        "redNotes": redNotes,
        "redNoteBars": redNoteBars,
        "redTiedColorOk": redTiedColorOk,
    }


def _auditMsczRedPlayback(msczPath: Path) -> tuple[int, int]:
    """Return `(redNoteCount, mutedRedNoteCount)` directly from unzipped `.mscx` inside `.mscz`."""
    redCount = mutedCount = 0
    with zipfile.ZipFile(msczPath, "r") as zin:
        mscxName = next((n for n in zin.namelist() if n.lower().endswith(".mscx")), None)
        assert mscxName is not None, f"Missing .mscx inside {msczPath}"
        root = ET.fromstring(zin.read(mscxName))
    for noteEl in root.iter("Note"):
        isRed = any(
            c.attrib.get("r") == "204" and c.attrib.get("g") == "0" and c.attrib.get("b") == "0"
            for c in noteEl.findall("color")
        )
        if isRed:
            redCount += 1
            if noteEl.findtext("play") == "0":
                mutedCount += 1
    return redCount, mutedCount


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
        f"hidFff14={rec['hiddenFffBars14']} hidDyn={rec['hiddenDynAll']}/{urt['hiddenDynAll']} "
        f"hp={rec['hpTotal']}/{urt['hpTotal']} ped={rec['pedTags']}/{urt['pedTags']} "
        f"stackedPed={rec['stackedPed']}/{urt['stackedPed']} unaColl={rec['unaTreCollisions']} "
        f"urtEdits={urtextEdits} urtMicroBpm={urt['microTempoAll']} "
        f"slurB5Lh={urt['slurB5Lh']} tenB69Lh={urt['tenutosB69Lh']} "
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
    # Bar 95 parallel-octave split accounts for 15 GT-staff diffs; S14a tightens non-95 <= 30 and total <= 46
    assert swapsAll <= 46, f"Hand swaps {swapsAll} > 46"
    assert swapsNo95 <= 30, f"Hand swaps (no Bar 95) {swapsNo95} > 30"
    assert rec["bar4G3Staff"] and all(st == 1 for st in rec["bar4G3Staff"]), f"Bar 4 G3 strayed to LH: {rec['bar4G3Staff']}"  # type: ignore[union-attr]
    assert int(rec["unaTreCollisions"]) == 0, f"una corda / tre corde collision detected: {rec['unaTreCollisions']}"
    assert urtextEdits == 2, f"Expected exact 2 surgical Urtext edits (Bar 5 D7, Bar 69 G7), got {urtextEdits}"

    # === S09.5B Mandatory Hard Gates (Unconditionally Active) ===
    assert int(rec["floatingCrossRestSlurs"]) == 0, f"Floating cross-rest slurs: {rec['floatingCrossRestSlurs']}"
    assert int(urt["floatingCrossRestSlurs"]) == 0, f"Urtext floating cross-rest slurs: {urt['floatingCrossRestSlurs']}"
    assert int(rec["hiddenFffBars14"]) == 0, f"Hidden ff/fff in Bars 1-4: {rec['hiddenFffBars14']}"
    assert int(rec["hiddenDynAll"]) <= 50, f"Track A hidden dynamics {rec['hiddenDynAll']} > 50"
    assert int(rec["hpTotal"]) <= 34, f"Track A hairpins {rec['hpTotal']} > 34"
    assert int(rec["pedTags"]) <= 220, f"Track A pedal tags {rec['pedTags']} > 220"
    assert int(urt["pedTags"]) <= 160, f"Track B pedal tags {urt['pedTags']} > 160"
    assert int(rec["stackedPed"]) == 0, f"Track A stacked pedals: {rec['stackedPed']}"
    assert int(urt["stackedPed"]) == 0, f"Track B stacked pedals: {urt['stackedPed']}"
    assert int(rec["stacs"]) <= 85, f"Staccatos {rec['stacs']} > 85"
    # S14a removed 5 spurious short slurs (Bars 79/80 Voice-6 & Bars 19/92 hand swaps: 107 -> 102); preserve floor >= 100
    assert 100 <= int(rec["slurs"]) <= 140, f"Slurs {rec['slurs']} outside [100, 140]"
    assert int(urt["slurs"]) == int(rec["slurs"]), f"Urtext slur count mismatch: {urt['slurs']} != {rec['slurs']}"
    assert int(urt["slurB5Lh"]) >= 1, f"Collateral Bar 5 LH slur drop in Track B: {urt['slurB5Lh']}"
    assert int(urt["tenutosB69Lh"]) >= 1, f"Collateral Bar 69 LH tenuto drop in Track B: {urt['tenutosB69Lh']}"
    assert int(urt["hiddenDynAll"]) == 0, f"Track B hidden dynamics {urt['hiddenDynAll']} != 0"
    assert int(urt["microTempoAll"]) == 0, f"Track B micro-BPM jitter {urt['microTempoAll']} != 0"
    visDyn = rec["visDynByBar"]  # type: ignore[assignment]
    assert "ff" in visDyn.get(5, []), f"Bar 5 expected ff, got {visDyn.get(5)}"
    assert "mf" in visDyn.get(7, []), f"Bar 7 expected mf, got {visDyn.get(7)}"
    wordsByBar = rec["wordsByBar"]  # type: ignore[assignment]
    assert "mesto" in wordsByBar.get(1, []), f"Bar 1 expected 0-BYOK mesto, got {wordsByBar.get(1)}"
    assert "con fuoco" in wordsByBar.get(5, []), f"Bar 5 expected 0-BYOK con fuoco, got {wordsByBar.get(5)}"
    octStarts = rec["octStarts"]  # type: ignore[assignment]
    assert not any(m == 4 for m, _ in octStarts), f"8va leaked into Bar 4: {octStarts}"
    assert any(m == 5 and d == 0 for m, d in octStarts), f"Missing clean Bar 5 @0 8va start: {octStarts}"
    rhBass = set(rec["rhBassClefBars"])  # type: ignore[arg-type]
    for expectedBassBar in (8, 26, 72):
        assert expectedBassBar in rhBass, f"Expected RH Bass Clef in Bar {expectedBassBar}, got {sorted(rhBass)}"

    # === S12 / S13 Anti-Regression Gates (8va bounds, 0 Allegro semplice, 0 metro+accel conflicts, Bar 53 pedal) ===
    for tag, aud in (("TrackA", rec), ("TrackB", urt)):
        assert int(aud["octSpanCount"]) <= 22, f"{tag} fragmented octave spans: {aud['octSpanCount']} > 22"
        assert int(aud["unclosedOctSpans"]) == 0, f"{tag} unclosed octave spans: {aud['unclosedOctSpans']}"
        assert not aud["unsafe8va"], f"{tag} unsafe 8va span below G4(67): {aud['unsafe8va']}"
        assert not aud["unsafe8vb"], f"{tag} unsafe 8vb span above A2(45): {aud['unsafe8vb']}"
        assert not any(m == 55 for m, _ in aud["octStarts"]), f"{tag} Bar 55 broken 8va returned: {aud['octStarts']}"  # type: ignore[union-attr]
        assert not aud["allegroSemplice"], f"{tag} Allegro 'semplice' leaked: {aud['allegroSemplice']}"
        assert not aud["metroWordConflicts"], f"{tag} metronome+accel/rit conflict: {aud['metroWordConflicts']}"
        assert not aud["bar53Pedals"], f"{tag} Bar 53 LH pedal collision: {aud['bar53Pedals']}"

    # === S14a Anti-Regression Gates (H-01 mid-bar dynamics, H-05 Bar 94 cantabile, H-06 Voice-6 & Bar 65 B3) ===
    assert len(rec["midBarVisDyns"]) <= 2, f"TrackA mid-bar visible dynamics {rec['midBarVisDyns']}"  # type: ignore[arg-type]
    assert not rec["v6Bars"], f"TrackA Voice-6 colliding rest bars returned: {rec['v6Bars']}"
    assert not rec["bar65B3Rests"], f"TrackA Bar 65 Beat 3 extra rest returned: {rec['bar65B3Rests']}"
    assert not any("cantabile" in w for w in wordsByBar.get(94, [])), f"Bar 94 ff coda 'cantabile' leaked: {wordsByBar.get(94)}"

    # === S14b WP-E2 Track-A Firewall, Track-B Red-Note Sanity, durErr==0 & <play>0</play> Gates ===
    assert int(rec["redNotes"]) == 0, f"Track-A Firewall violated in KissinRecovered.musicxml: {rec['redNotes']} red notes"
    assert bool(urt["redTiedColorOk"]), "Track-B tied red note missing color=#CC0000 on <tied>"
    assert 0 <= int(urt["redNotes"]) <= 28, f"Track-B red notes {urt['redNotes']} exceeded solo fatigue cap (<= 28)"
    recMscz = LIVE_DIR / "KissinRecovered.mscz"
    urtMscz = LIVE_DIR / "KissinUrtext.mscz"
    assert recMscz.exists() and urtMscz.exists(), f"Missing live HEAD .mscz files: {recMscz}, {urtMscz}"
    recMsczRed, _ = _auditMsczRedPlayback(recMscz)
    urtMsczRed, urtMsczMuted = _auditMsczRedPlayback(urtMscz)
    assert recMsczRed == 0, f"Track-A Firewall violated in KissinRecovered.mscz: {recMsczRed} red notes"
    assert urtMsczRed == urtMsczMuted, f"Unmuted red notes in KissinUrtext.mscz: {urtMsczMuted}/{urtMsczRed} have <play>0</play>"
    assert "belief_ledger" in diffData, "Missing deterministic belief_ledger in KissinUrtextDiff.json"
    print(f"[LIVE-KISSIN-S14b] recRed={rec['redNotes']}(mscz={recMsczRed}) urtRed={urt['redNotes']}(mscz={urtMsczRed}, muted={urtMsczMuted}) redBars={urt['redNoteBars']}")


def test_ghp40_stacked_pedal_auditor_respects_musicxml_offset(tmp_path: Path) -> None:
    """[GHP-40] _auditMusicxml adds <offset> to effDiv = curDiv + offsetDiv before counting stackedPed."""
    xmlDistinct = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1"><measure number="1">
  <attributes><divisions>24</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
  <direction><direction-type><pedal type="start" line="yes"/></direction-type><staff>2</staff></direction>
  <direction><direction-type><pedal type="stop" line="yes"/></direction-type><offset>12</offset><staff>2</staff></direction>
  <note><pitch><step>C</step><octave>4</octave></pitch><duration>96</duration><voice>1</voice><staff>2</staff></note>
</measure></part></score-partwise>"""
    pDistinct = tmp_path / "ped_offset.musicxml"
    pDistinct.write_text(xmlDistinct, encoding="utf-8")
    assert _auditMusicxml(pDistinct)["stackedPed"] == 0

    xmlSame = xmlDistinct.replace("<offset>12</offset>", "<offset>0</offset>")
    pSame = tmp_path / "ped_same.musicxml"
    pSame.write_text(xmlSame, encoding="utf-8")
    assert _auditMusicxml(pSame)["stackedPed"] == 1

