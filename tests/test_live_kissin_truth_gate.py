"""
Canonical Live-HEAD Kissin Truth Gate (`FIX-01`, Anti-Goodhart §3.5).
Evaluates LIVE HEAD outputs under `D:\\SaveMyMusicScratch\\s09_5_live\\` against
`hidden_ground_truth.musicxml` and `hidden_ground_truth.mid` with ZERO silent skips
and ZERO stale `brain/` fixture fallbacks.
"""
from __future__ import annotations

import json
import math
import os
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pretty_midi

from engine.evaluation.EngravingForensicGate import evaluateEngravingForensics
from engine.evaluation.PolarEvaluator import evaluatePolarTranscription
from engine.Schema import NoteEvent
from engine.spectral.HotSpectralDB import MIDI_MAX_88, MIDI_MIN_88

ROOT = Path(__file__).resolve().parents[1]
GT_XML = ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / "hidden_ground_truth.musicxml"
GT_MID = ROOT / "data" / "blind_benchmarks" / "chopin_winter_wind" / "hidden_ground_truth.mid"
STEP_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _resolveLiveDir() -> Path:
    raw = os.environ.get("SMM_LIVE_KISSIN_DIR", "").strip()
    assert raw, (
        "SMM_LIVE_KISSIN_DIR must be explicitly set to a fresh live HEAD output directory "
        "(silent fallback to stale scratch directories is strictly prohibited)."
    )
    return Path(raw)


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

    durErr = totalRests = lhRests = bar4Rests = restSpans = lhRestSpans = attacks = n32 = tups = stacs = slurs = 0
    totalSilenceBeats = 0.0
    floatingCrossRestSlurs = hiddenFffBars14 = hiddenDynAll = microTempoAll = unaTreCollisions = 0
    pedTags = stackedPed = hpTotal = visHpTotal = hidHpTotal = redNotes = 0
    redTiedColorOk = True
    redNoteBars: dict[int, list[int]] = {}
    visDynByBar: dict[int, list[str]] = {}
    midBarVisDyns: list[tuple[int, int, list[str]]] = []
    v6Bars: list[int] = []
    bar65B3Rests: list[tuple[int, int]] = []
    wordsByBar: dict[int, list[str]] = {}
    metrosByBar: dict[int, list[str]] = {}
    octStarts: list[tuple[int, int]] = []
    octActive: dict[tuple[str, str], dict[str, object]] = {}
    octSpans: list[dict[str, object]] = []
    duplicateOctStarts = 0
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
        lastRestEnd: dict[tuple[int, str], int] = {}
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
                        if wdg.attrib.get("print-object") == "no":
                            hidHpTotal += 1
                        else:
                            visHpTotal += 1
                    osh = dt.find("octave-shift")
                    if osh is not None:
                        oType = osh.attrib.get("type", "")
                        oKey = (dirStaff, osh.attrib.get("number", "1"))
                        if oType in ("down", "up"):
                            if oKey in octActive:
                                duplicateOctStarts += 1
                            octStarts.append((mNum, curDiv))
                            octActive[oKey] = {
                                "type": "8va" if oType == "down" else "8vb",
                                "start": (mNum, curDiv),
                                "pitches": [],
                            }
                        elif oType == "stop" and oKey in octActive:
                            spInfo = octActive.pop(oKey)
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
                rStart = curDiv - dur
                totalRests += 1
                totalSilenceBeats += dur / float(divPerQ)
                if lastRestEnd.get((stInt, v), -1) != rStart:
                    restSpans += 1
                    if stInt == 2:
                        lhRestSpans += 1
                lastRestEnd[(stInt, v)] = curDiv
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
                    for (oSt, _), spInfo in octActive.items():
                        if oSt == stStr:
                            spInfo["pitches"].append(midi)  # type: ignore[union-attr]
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
        "restSpans": restSpans,
        "lhRestSpans": lhRestSpans,
        "totalSilenceBeats": round(totalSilenceBeats, 3),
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
        "visHpTotal": visHpTotal,
        "hidHpTotal": hidHpTotal,
        "visDynByBar": visDynByBar,
        "midBarVisDyns": midBarVisDyns,
        "v6Bars": v6Bars,
        "bar65B3Rests": bar65B3Rests,
        "wordsByBar": wordsByBar,
        "metrosByBar": metrosByBar,
        "octStarts": octStarts,
        "octSpanCount": len(octSpans),
        "unclosedOctSpans": len(octActive),
        "duplicateOctStarts": duplicateOctStarts,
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


def _auditWedgeCoherencyAndWave7Guards(xmlPath: Path) -> dict[str, object]:
    """Audit 96-bar dynamic/wedge coherency and Wave CP4D-7A/7B non-regression invariants."""
    dynRank = {"ppp": 1, "pp": 2, "p": 3, "mp": 4, "mf": 5, "f": 6, "ff": 7, "fff": 8}
    root = ET.parse(xmlPath).getroot()
    part = root.find("part")
    assert part is not None
    dynEvents: list[tuple[int, int, int, str, bool]] = []
    wedges: list[tuple[int, int, int, int, int, int, str, bool]] = []
    activeW: dict[str, tuple[int, int, int, str, bool]] = {}
    duplicateWedgeStarts = 0
    sameBarClashes: list[tuple[int, int]] = []
    b04HasGSharp = False
    b41ClefG2 = b43ClefG2 = False
    b87RhClean = False
    b95Divs = b95Notes = b96Notes = 0
    b53LhHighLeak = False
    divQ = 24
    for mIdx, m in enumerate(part.findall("measure")):
        bNum = mIdx + 1
        at = m.find("attributes")
        if at is not None and at.findtext("divisions"):
            divQ = int(at.findtext("divisions") or "24")
        if bNum == 95:
            b95Divs = divQ
        pos = 0
        barDynTicks: set[int] = set()
        barWdgTicks: set[int] = set()
        b87RhAt0: list[int] = []
        for ch in m:
            if ch.tag == "backup":
                pos -= int(ch.findtext("duration") or "0")
            elif ch.tag == "forward":
                pos += int(ch.findtext("duration") or "0")
            elif ch.tag == "attributes":
                for cl in ch.findall("clef"):
                    if cl.attrib.get("number") == "2" and cl.findtext("sign") == "G" and pos == 0:
                        if bNum == 41:
                            b41ClefG2 = True
                        elif bNum == 43:
                            b43ClefG2 = True
            elif ch.tag == "direction":
                off = int(round(float(ch.findtext("offset") or "0")))
                normPos = int(round((pos + off) * 24.0 / max(1, divQ)))
                normAbs = mIdx * 96 + normPos
                for dt in ch.findall("direction-type"):
                    dyn = dt.find("dynamics")
                    if dyn is not None:
                        tags = [c.tag for c in dyn if c.tag in dynRank]
                        if tags:
                            dynEvents.append((normAbs, bNum, normPos, tags[0], dyn.attrib.get("print-object") == "no"))
                            barDynTicks.add(normPos)
                    wdg = dt.find("wedge")
                    if wdg is not None:
                        wt = wdg.attrib.get("type", "")
                        num = wdg.attrib.get("number", "1")
                        isH = wdg.attrib.get("print-object") == "no"
                        barWdgTicks.add(normPos)
                        if wt in ("crescendo", "diminuendo"):
                            if num in activeW:
                                duplicateWedgeStarts += 1
                            activeW[num] = (normAbs, bNum, normPos, wt, isH)
                        elif wt == "stop" and num in activeW:
                            sa, sb, sp, swt, sish = activeW.pop(num)
                            wedges.append((sa, normAbs, sb, sp, bNum, normPos, swt, sish))
            elif ch.tag == "note":
                isCh = ch.find("chord") is not None
                isGr = ch.find("grace") is not None
                dur = int(ch.findtext("duration") or "0")
                npos = pos - dur if isCh else pos
                p = ch.find("pitch")
                if p is not None:
                    step = p.findtext("step") or "C"
                    alt = int(float(p.findtext("alter") or "0"))
                    octv = int(p.findtext("octave") or "4")
                    midi = (octv + 1) * 12 + STEP_PC[step] + alt
                    st = ch.findtext("staff") or "1"
                    if bNum == 4 and st == "1" and npos >= 72 and step == "G" and alt == 1 and octv == 3:
                        b04HasGSharp = True
                    if bNum == 53 and st == "2" and npos == 0 and midi >= 78:
                        b53LhHighLeak = True
                    if bNum == 87 and st == "1" and npos == 0:
                        b87RhAt0.append(midi)
                    if bNum == 95:
                        b95Notes += 1
                    elif bNum == 96:
                        b96Notes += 1
                if not (isCh or isGr):
                    pos += dur
        if bNum == 87:
            b87RhClean = b87RhAt0 == [101]
        for d in sorted(barDynTicks & barWdgTicks):
            sameBarClashes.append((bNum, d))

    inverted: list[tuple[int, int, int, int, str, str, str]] = []
    for sa, ea, sb, sp, eb, ep, wt, _ in wedges:
        ds = [e for e in dynEvents if e[0] <= sa]
        de = [e for e in dynEvents if e[0] <= ea]
        if ds and de:
            rs, re = dynRank[ds[-1][3]], dynRank[de[-1][3]]
            if (wt == "crescendo" and re < rs) or (wt == "diminuendo" and re > rs):
                inverted.append((sb, sp, eb, ep, wt, ds[-1][3], de[-1][3]))

    whipsaws = [
        (dynEvents[i - 1][1], dynEvents[i - 1][3], dynEvents[i][1], dynEvents[i][3])
        for i in range(1, len(dynEvents))
        if (dynEvents[i][0] - dynEvents[i - 1][0]) <= 24
        and (dynEvents[i][4] != dynEvents[i - 1][4])
        and dynEvents[i][3] != dynEvents[i - 1][3]
    ]
    return {
        "unclosedWedges": len(activeW),
        "duplicateWedgeStarts": duplicateWedgeStarts,
        "invertedWedges": inverted,
        "sameBarClashes": sameBarClashes,
        "whipsaws": whipsaws,
        "b04HasGSharp": b04HasGSharp,
        "b41ClefG2": b41ClefG2,
        "b43ClefG2": b43ClefG2,
        "b53LhHighLeak": b53LhHighLeak,
        "b87RhClean": b87RhClean,
        "b95Divs": b95Divs,
        "b95Notes": b95Notes,
        "b96Notes": b96Notes,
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
    """Enforce live HEAD Kissin full-score Recovered-only truth gates (FAIL-LOUD on missing artifacts or env)."""
    liveDir = _resolveLiveDir()
    recXml = liveDir / "KissinRecovered.musicxml"
    recMscz = liveDir / "KissinRecovered.mscz"
    urtXml = liveDir / "KissinUrtext.musicxml"
    urtMscz = liveDir / "KissinUrtext.mscz"
    diffJsonPath = liveDir / "KissinUrtextDiff.json"
    dryMid = liveDir / "KissinRecoveredDry.mid"
    hmJsonPath = liveDir / "kissin_residual_heatmap.json"

    for req in (recXml, recMscz, dryMid, GT_XML, GT_MID):
        assert req.exists(), f"Missing mandatory live HEAD artifact (never skip silently!): {req}"
    # Recovered-only non-emission contract (Urtext & Red-Note deactivated non-destructively):
    for forbidden in (urtXml, urtMscz, diffJsonPath):
        assert not forbidden.exists(), f"Deactivated Urtext artifact must NOT be emitted: {forbidden}"

    rec = _auditMusicxml(recXml)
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
    forensic = evaluateEngravingForensics(recXml)

    hmFlagged = None
    hmMeanRes = None
    if hmJsonPath.exists():
        hmData = json.loads(hmJsonPath.read_text(encoding="utf-8"))
        hmSum = hmData.get("summary") or {}
        hmFlagged = hmSum.get("flagged_measures", hmData.get("flagged_measures"))
        hmMeanRes = hmSum.get("mean_cqt_residual", hmData.get("mean_cqt_residual"))

    print(
        f"[LIVE-KISSIN-TRUTH] bars={rec['bars']} durErr={rec['durErr']} "
        f"attacks={rec['attacks']} BarF1={barF1:.5f} dtw88={polar.dtw88KeyF1:.4f} "
        f"mirOn={polar.mirEvalOnsetF1:.4f} mirOff={polar.mirEvalOffsetF1:.4f} "
        f"rests={rec['totalRests']}(LH={rec['lhRests']},B4={rec['bar4Rests']},RHstray={allegroRhStray}) "
        f"lhP75={rec['lhP75Beats']:.2f}b rhP90={rhP90Ms:.1f}ms "
        f"32nd={rec['n32']}({rec['n32ByBar']}) tups={rec['tups']} "
        f"swaps={swapsAll}(no95={swapsNo95}) B4_G3={rec['bar4G3Staff']} "
        f"stacs={rec['stacs']} slurs={rec['slurs']} floatSlurs={rec['floatingCrossRestSlurs']} "
        f"hidFff14={rec['hiddenFffBars14']} hidDyn={rec['hiddenDynAll']} "
        f"hp={rec['hpTotal']}(vis={rec['visHpTotal']},hid={rec['hidHpTotal']}) "
        f"dynWedgeOv={forensic.dynamicWedgeOverlaps} ledger5={forensic.ledger5PlusNotes} "
        f"ped={rec['pedTags']} stackedPed={rec['stackedPed']} "
        f"unaColl={rec['unaTreCollisions']} hmFlagged={hmFlagged} hmMeanRes={hmMeanRes}"
    )

    # === Track-A Recovered Mandatory Hard Gates (Zero Stale Hardcodes) ===
    assert rec["bars"] == 96, f"Expected 96 exact bars (no ghost Bar 97), got {rec['bars']}"
    assert rec["durErr"] == 0, f"MusicXML duration conservation errors: {rec['durErr']}"
    assert forensic.durErr == 0, f"ForensicGate duration conservation errors: {forensic.durErr}"
    assert forensic.dynamicWedgeOverlaps == 0, f"Dynamic-hairpin overlaps detected: {forensic.dynamicWedgeOverlaps}"
    assert forensic.gouldIllegalRests == 0, f"Gould illegal simple-meter rests: {forensic.gouldIllegalRests}"
    assert forensic.ledger5PlusNotes <= 18, f"Extreme 5+ ledger notes {forensic.ledger5PlusNotes} > 18"
    assert tp >= 2940, f"True-positive GT recall floor broken: tp={tp} < 2940"
    assert int(rec["attacks"]) >= 3055, f"Note recall sanity floor broken: {rec['attacks']} < 3055"
    assert barF1 >= 0.942, f"Sounding BarF1 {barF1:.5f} < 0.942"
    assert polar.dtw88KeyF1 >= 0.815, f"PolarEvaluator dtw88KeyF1 {polar.dtw88KeyF1:.4f} < 0.815"
    assert polar.mirEvalOnsetF1 >= 0.862, f"PolarEvaluator mirEvalOnsetF1 {polar.mirEvalOnsetF1:.4f} < 0.862"
    assert polar.mirEvalOffsetF1 >= 0.765, f"PolarEvaluator mirEvalOffsetF1 {polar.mirEvalOffsetF1:.4f} < 0.765"
    assert int(rec["restSpans"]) <= 105, f"Contiguous rest spans {rec['restSpans']} > 105"
    assert int(rec["lhRestSpans"]) <= 85, f"LH contiguous rest spans {rec['lhRestSpans']} > 85"
    assert float(rec["totalSilenceBeats"]) <= 90.0, f"Total silence {rec['totalSilenceBeats']} > 90.0 beats"
    assert int(rec["totalRests"]) <= 165, f"Total Gould-split rest tokens {rec['totalRests']} > 165"
    assert int(rec["lhRests"]) <= 135, f"LH Gould-split rest tokens {rec['lhRests']} > 135"
    assert allegroRhStray <= 15, f"Allegro RH stray rests {allegroRhStray} > 15"
    assert 0.65 <= float(rec["lhP75Beats"]) <= 1.05, f"Pedaled LH p75 {rec['lhP75Beats']:.3f} beats outside [0.65, 1.05]"
    assert rhP90Ms <= 200.0, f"RH/unpedaled p90 {rhP90Ms:.1f} ms > 200.0 ms"
    assert int(rec["n32"]) <= 12, f"32nd note leakage {rec['n32']} > 12 ({rec['n32ByBar']})"
    assert int(rec["tups"]) >= 375, f"Tuplets {rec['tups']} < 375"
    assert swapsAll <= 44, f"Hand swaps {swapsAll} > 44"
    assert swapsNo95 <= 30, f"Hand swaps (no Bar 95) {swapsNo95} > 30"
    assert int(rec["unaTreCollisions"]) == 0, f"una corda / tre corde collision detected: {rec['unaTreCollisions']}"

    assert int(rec["floatingCrossRestSlurs"]) == 0, f"Floating cross-rest slurs: {rec['floatingCrossRestSlurs']}"
    assert int(rec["hiddenFffBars14"]) == 0, f"Hidden ff/fff in Bars 1-4: {rec['hiddenFffBars14']}"
    assert int(rec["hiddenDynAll"]) <= 80, f"Track A hidden dynamics {rec['hiddenDynAll']} > 80"
    assert int(rec["visHpTotal"]) <= 24, f"Track A visible hairpins {rec['visHpTotal']} > 24"
    assert int(rec["hidHpTotal"]) > 0, f"Gradual hidden playback hairpins vanished: {rec['hidHpTotal']}"
    assert int(rec["hidHpTotal"]) <= 64, f"Track A hidden hairpins {rec['hidHpTotal']} > 64"
    assert int(rec["pedTags"]) <= 340, f"Track A pedal tags {rec['pedTags']} > 340"
    assert int(rec["stackedPed"]) == 0, f"Track A stacked pedals: {rec['stackedPed']}"
    assert int(rec["stacs"]) <= 85, f"Staccatos {rec['stacs']} > 85"
    assert 85 <= int(rec["slurs"]) <= 145, f"Slurs {rec['slurs']} outside [85, 145]"
    assert int(rec["octSpanCount"]) <= 24, f"TrackA fragmented octave spans: {rec['octSpanCount']} > 24"
    assert int(rec["unclosedOctSpans"]) == 0, f"TrackA unclosed octave spans: {rec['unclosedOctSpans']}"
    assert int(rec["duplicateOctStarts"]) == 0, f"TrackA overlapping duplicate octave-shift starts: {rec['duplicateOctStarts']}"
    assert not rec["unsafe8va"], f"TrackA unsafe 8va span below G4(67): {rec['unsafe8va']}"
    assert not rec["unsafe8vb"], f"TrackA unsafe 8vb span above A2(45): {rec['unsafe8vb']}"
    assert not rec["allegroSemplice"], f"TrackA Allegro 'semplice' leaked: {rec['allegroSemplice']}"
    assert not rec["metroWordConflicts"], f"TrackA metronome+accel/rit conflict: {rec['metroWordConflicts']}"
    assert len(rec["midBarVisDyns"]) <= 2, f"TrackA mid-bar visible dynamics {rec['midBarVisDyns']}"  # type: ignore[arg-type]
    assert not rec["bar65B3Rests"], f"TrackA Bar 65 Beat 3 extra rest returned: {rec['bar65B3Rests']}"
    assert forensic.spuriousKeyChanges == 0, f"Spurious printed key changes: {forensic.spuriousKeyChanges}"

    w7 = _auditWedgeCoherencyAndWave7Guards(recXml)
    assert w7["unclosedWedges"] == 0, f"Unclosed wedges at EOF: {w7['unclosedWedges']}"
    assert w7["duplicateWedgeStarts"] == 0, f"Duplicate unclosed wedge starts: {w7['duplicateWedgeStarts']}"
    if hmMeanRes is not None:
        assert math.isfinite(float(hmMeanRes)) and float(hmMeanRes) < 0.85, f"Residual heatmap degraded: {hmMeanRes}"
    assert not w7["invertedWedges"], f"Inverted-slope (DONGO) wedges detected: {w7['invertedWedges']}"
    with zipfile.ZipFile(recMscz, "r") as zin:
        mscxName = next(n for n in zin.namelist() if n.lower().endswith(".mscx") and "/" not in n)
        mscxRoot = ET.fromstring(zin.read(mscxName))
    badHpY = [
        o.attrib.get("y") for o in mscxRoot.findall(".//HairPin/Segment/offset")
        if o.attrib.get("y", "0") != "0"
    ]
    assert not badHpY, f"MSCX HairPin segments drifted off baseline (y!=0): {badHpY[:5]}"
    assert len(w7["whipsaws"]) <= 4, f"Too many <=1-beat Vis<->Hid whipsaws: {w7['whipsaws']}"  # type: ignore[arg-type]
    assert w7["b04HasGSharp"], "Bar 4 Beat 4 regressed away from G#3!"
    assert w7["b41ClefG2"] and w7["b43ClefG2"], f"B41/B43 opening LH treble clef regressed: {w7['b41ClefG2']}, {w7['b43ClefG2']}"
    assert not w7["b53LhHighLeak"], "Bar 53 Beat 1 leaked high RH treble note into LH!"
    assert w7["b87RhClean"], "Bar 87 Beat 1 RH stole LH E5 or drifted off pure F7!"
    assert int(w7["b95Divs"]) > 24 and int(w7["b95Notes"]) >= 45, f"Bar 95 cadenza regressed: divs={w7['b95Divs']} notes={w7['b95Notes']}"
    assert int(w7["b96Notes"]) == 2, f"Bar 96 final A6/A5 chord regressed: notes={w7['b96Notes']}"

    # === Track-A Firewall (0 red notes in Recovered XML & MSCZ) ===
    assert int(rec["redNotes"]) == 0, f"Track-A Firewall violated in KissinRecovered.musicxml: {rec['redNotes']} red notes"
    recMsczRed, _ = _auditMsczRedPlayback(recMscz)
    assert recMsczRed == 0, f"Track-A Firewall violated in KissinRecovered.mscz: {recMsczRed} red notes"
    print(f"[LIVE-KISSIN-RECOVERED-ONLY] recRed={rec['redNotes']}(mscz={recMsczRed}) urtextEmitted=0")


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

