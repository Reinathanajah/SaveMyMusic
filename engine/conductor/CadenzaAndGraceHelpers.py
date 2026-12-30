from __future__ import annotations

import numpy as np

from engine.Schema import CandidateNoteGraph, NoteEvent, OrnamentEvent

GRACE_STAGE_GAP_SEC: float = 0.012
_CADENZA_CLUSTER_GAP_SEC: float = 0.025


def _isCrushedStepwiseGracePair(prevNote: NoteEvent, curNote: NoteEvent, dt: float) -> bool:
    if dt < 0.004 or dt > GRACE_STAGE_GAP_SEC:
        return False
    dp = abs(int(curNote.midiPitch) - int(prevNote.midiPitch))
    if dp not in (1, 2) or int(prevNote.velocity) > int(curNote.velocity) - 4:
        return False
    if prevNote.notatedOffsetSec is not None and curNote.notatedOffsetSec is not None:
        pDur = max(0.0, float(prevNote.notatedOffsetSec) - float(prevNote.onsetSec))
        cDur = max(0.02, float(curNote.notatedOffsetSec) - float(curNote.onsetSec))
        return pDur <= max(0.065, 0.45 * cDur)
    return True


def _clusterGraceStageIndices(notes: list[NoteEvent], indices: list[int], gapSec: float = GRACE_STAGE_GAP_SEC) -> list[list[int]]:
    if not indices:
        return []
    ordered = sorted(indices, key=lambda idx: (float(notes[idx].onsetSec), notes[idx].midiPitch))
    clusters: list[list[int]] = [[ordered[0]]]
    for idx in ordered[1:]:
        dt = float(notes[idx].onsetSec) - float(notes[clusters[-1][0]].onsetSec)
        if dt <= gapSec and not (len(clusters[-1]) == 1 and _isCrushedStepwiseGracePair(notes[clusters[-1][0]], notes[idx], dt)):
            clusters[-1].append(idx)
        else:
            clusters.append([idx])
    return clusters


def _clusterOrderedIndices(notes: list[NoteEvent], indices: list[int], gapSec: float) -> list[list[int]]:
    if not indices:
        return []
    ordered = sorted(indices, key=lambda idx: (float(notes[idx].onsetSec), notes[idx].midiPitch))
    clusters: list[list[int]] = [[ordered[0]]]
    for idx in ordered[1:]:
        if float(notes[idx].onsetSec) - float(notes[clusters[-1][0]].onsetSec) <= gapSec:
            clusters[-1].append(idx)
        else:
            clusters.append([idx])
    return clusters


def _barForOnset(tSec: float, bounds: list[tuple[int, float, float]]) -> int:
    for bNum, _, bEnd in bounds:
        if tSec < bEnd - 0.015:
            return bNum
    return bounds[-1][0] if bounds else 1


def _localSpbAt(tSec: float, beatTimes: list[float], fallbackSpb: float) -> float:
    if len(beatTimes) < 2:
        return fallbackSpb
    idx = max(0, min(len(beatTimes) - 2, int(np.searchsorted(beatTimes, tSec, side="right")) - 1))
    dt = float(beatTimes[idx + 1] - beatTimes[idx])
    return dt if 0.15 <= dt <= 2.5 else fallbackSpb


def _collectBarDensityMetrics(
    notes: list[NoteEvent], byStaff: dict[str, list[int]], bounds: list[tuple[int, float, float]], beatsPerBar: float,
) -> tuple[
    dict[int, tuple[list[int], list[list[int]], int]],
    dict[tuple[str, int], tuple[list[int], list[list[int]]]],
    dict[str, float],
]:
    barAll: dict[int, tuple[list[int], list[list[int]], int]] = {}
    barStaff: dict[tuple[str, int], tuple[list[int], list[list[int]]]] = {}
    staffDensLists: dict[str, list[float]] = {iid: [] for iid in byStaff}
    bpbSafe = max(1.0, beatsPerBar)
    for bNum, bStart, bEnd in bounds:
        bAll = [i for i, n in enumerate(notes) if not n.isAdvisoryRedNote and (bStart - 0.015) <= float(n.onsetSec) < (bEnd - 0.015)]
        barAll[bNum] = (bAll, _clusterOrderedIndices(notes, bAll, _CADENZA_CLUSTER_GAP_SEC), sum(1 for i in bAll if int(notes[i].midiPitch) <= 48))
        for iid in byStaff:
            sIdxs = [i for i in bAll if notes[i].instrumentId == iid]
            sCls = _clusterOrderedIndices(notes, sIdxs, _CADENZA_CLUSTER_GAP_SEC)
            barStaff[(iid, bNum)] = (sIdxs, sCls)
            if sCls:
                staffDensLists[iid].append(len(sCls) / bpbSafe)
    medStaff = {iid: (float(np.median(vals)) if vals else 3.0) for iid, vals in staffDensLists.items()}
    return barAll, barStaff, medStaff


def _splitContiguousBarRuns(bars: list[int]) -> list[list[int]]:
    runs: list[list[int]] = []
    for bn in sorted(set(bars)):
        if runs and bn == runs[-1][-1] + 1:
            runs[-1].append(bn)
        else:
            runs.append([bn])
    return runs


def _runPitchSpanAndDirection(notes: list[NoteEvent], idxs: list[int]) -> tuple[int, str]:
    if not idxs:
        return 0, "up"
    ordered = sorted(idxs, key=lambda i: (float(notes[i].onsetSec), notes[i].midiPitch))
    pitches = [int(notes[i].midiPitch) for i in ordered]
    return max(pitches) - min(pitches), ("up" if pitches[-1] >= pitches[0] else "down")


def _isSoloBarCandidate(
    iid: str, bNum: int, byStaff: dict[str, list[int]],
    barAll: dict[int, tuple[list[int], list[list[int]], int]],
    barStaff: dict[tuple[str, int], tuple[list[int], list[list[int]]]],
    medDens: float, bpbSafe: float, minCl: int,
) -> bool:
    sCls = barStaff[(iid, bNum)][1]
    if len(sCls) < minCl:
        return False
    sd = len(sCls) / bpbSafe
    if sd < max(7.5, 2.1 * medDens) and sd < 10.0:
        return False
    otherCl = sum(len(barStaff[(o, bNum)][1]) for o in byStaff if o != iid)
    if otherCl > 1:
        return False
    return otherCl == 1 or barAll[bNum][2] == 0


def _attachSoloCompanionChord(
    hits: dict[tuple[str, int], tuple[list[int], str]],
    byStaff: dict[str, list[int]],
    barStaff: dict[tuple[str, int], tuple[list[int], list[list[int]]]],
    iid: str,
    bn: int,
    direction: str,
) -> None:
    for otherIid in byStaff:
        if otherIid == iid:
            continue
        oIdxs, oCls = barStaff[(otherIid, bn)]
        if len(oCls) == 1 and (otherIid, bn) not in hits:
            hits[(otherIid, bn)] = (oIdxs, direction)


def _detectSoloFreeCadenzaHits(
    notes: list[NoteEvent], byStaff: dict[str, list[int]], bounds: list[tuple[int, float, float]],
    barAll: dict[int, tuple[list[int], list[list[int]], int]],
    barStaff: dict[tuple[str, int], tuple[list[int], list[list[int]]]],
    medStaff: dict[str, float], beatsPerBar: float, legacyKeptBars: set[int],
) -> dict[tuple[str, int], tuple[list[int], str]]:
    bpbSafe = max(1.0, beatsPerBar)
    minCl = max(12, int(round(bpbSafe * 6.5)))
    hits: dict[tuple[str, int], tuple[list[int], str]] = {}
    for iid in byStaff:
        cands = [
            bNum for bNum, _, _ in bounds
            if bNum not in legacyKeptBars
            and _isSoloBarCandidate(iid, bNum, byStaff, barAll, barStaff, medStaff[iid], bpbSafe, minCl)
        ]
        for run in _splitContiguousBarRuns(cands):
            if not (1 <= len(run) <= 6):
                continue
            span, direction = _runPitchSpanAndDirection(notes, [i for bn in run for i in barStaff[(iid, bn)][0]])
            if span >= 18 or (len(run) == 1 and span >= 15):
                for bn in run:
                    hits[(iid, bn)] = (barStaff[(iid, bn)][0], direction)
                    _attachSoloCompanionChord(hits, byStaff, barStaff, iid, bn, direction)
    return hits


def _handSurges(nCls: int, dens: float, medDens: float) -> bool:
    return nCls >= 13 and (dens >= max(7.0, 2.2 * medDens) or dens >= 10.0)


def _uniquePcCount(notes: list[NoteEvent], idxs: list[int]) -> int:
    return len({int(notes[i].midiPitch) % 12 for i in idxs})


def _minStaffPitch(notes: list[NoteEvent], idxs: list[int]) -> int:
    return min((int(notes[i].midiPitch) for i in idxs), default=99)


def _resolveUpperLowerStaffIds(notes: list[NoteEvent], byStaff: dict[str, list[int]]) -> tuple[str, str] | None:
    if len(byStaff) < 2:
        return None
    for iid in sorted(byStaff):
        if iid.endswith("_rh") and f"{iid[:-3]}_lh" in byStaff:
            return iid, f"{iid[:-3]}_lh"
    if len(byStaff) == 2:
        ranked = sorted(
            byStaff.keys(),
            key=lambda s: float(np.mean([int(notes[i].midiPitch) for i in byStaff[s]])) if byStaff[s] else 60.0,
            reverse=True,
        )
        return ranked[0], ranked[1]
    return None


def _altHandBarFlags(
    notes: list[NoteEvent], bNum: int,
    barAll: dict[int, tuple[list[int], list[list[int]], int]],
    barStaff: dict[tuple[str, int], tuple[list[int], list[list[int]]]],
    medStaff: dict[str, float], beatsPerBar: float,
    upperId: str = "piano_rh", lowerId: str = "piano_lh",
) -> tuple[bool, bool, str]:
    bpbSafe = max(1.0, beatsPerBar)
    _, allCls, bass48 = barAll[bNum]
    if (len(allCls) / bpbSafe) < 7.0:
        return False, False, ""
    rhIdxs, rhCls = barStaff[(upperId, bNum)]
    lhIdxs, lhCls = barStaff[(lowerId, bNum)]
    rhD, lhD = len(rhCls) / bpbSafe, len(lhCls) / bpbSafe
    lhSurge = _handSurges(len(lhCls), lhD, medStaff[lowerId])
    rhSurge = _handSurges(len(rhCls), rhD, medStaff[upperId])
    leadHand = lowerId if lhSurge else (upperId if rhSurge else "")
    if not leadHand:
        return False, False, ""
    lhAnc = lhSurge and rhD >= 2.5 and _uniquePcCount(notes, rhIdxs) <= 4 and (bass48 == 0 or _minStaffPitch(notes, lhIdxs) >= 55)
    rhAnc = rhSurge and lhD >= 2.5 and _uniquePcCount(notes, lhIdxs) <= 4 and bass48 == 0
    return (lhAnc or rhAnc), True, leadHand


def _expandAltHandBars(anchors: dict[int, str], conts: dict[int, str]) -> list[int]:
    selected = set(anchors.keys())
    for bn, lead in conts.items():
        if bn not in selected and (anchors.get(bn - 1) == lead or anchors.get(bn + 1) == lead):
            selected.add(bn)
    return list(selected)


def _detectAltHandCadenzaHits(
    notes: list[NoteEvent], byStaff: dict[str, list[int]], bounds: list[tuple[int, float, float]],
    barAll: dict[int, tuple[list[int], list[list[int]], int]],
    barStaff: dict[tuple[str, int], tuple[list[int], list[list[int]]]],
    medStaff: dict[str, float], beatsPerBar: float, legacyKeptBars: set[int],
) -> dict[tuple[str, int], tuple[list[int], str]]:
    pair = _resolveUpperLowerStaffIds(notes, byStaff)
    if pair is None:
        return {}
    upperId, lowerId = pair
    anchors: dict[int, str] = {}
    conts: dict[int, str] = {}
    for bNum, _, _ in bounds:
        if bNum in legacyKeptBars:
            continue
        isAnc, isCont, lead = _altHandBarFlags(notes, bNum, barAll, barStaff, medStaff, beatsPerBar, upperId=upperId, lowerId=lowerId)
        if isAnc:
            anchors[bNum] = lead
        if isCont:
            conts[bNum] = lead
    hits: dict[tuple[str, int], tuple[list[int], str]] = {}
    for run in _splitContiguousBarRuns(_expandAltHandBars(anchors, conts)):
        if not (1 <= len(run) <= 5):
            continue
        span, direction = _runPitchSpanAndDirection(notes, [i for bn in run for i in barAll[bn][0]])
        if span < 18:
            continue
        for bn in run:
            for iid in (upperId, lowerId):
                sIdxs, sCls = barStaff[(iid, bn)]
                if len(sCls) >= 4:
                    hits[(iid, bn)] = (sIdxs, direction)
    return hits


def detectFreeCadenzaRuns(
    notes: list[NoteEvent], byStaff: dict[str, list[int]], bounds: list[tuple[int, float, float]],
    beatsPerBar: float, legacyKeptBars: set[int],
) -> dict[tuple[str, int], tuple[list[int], str]]:
    """Detect direction-independent solo and alternating-hand free cadenzas via density surge, bass loss, and harmony."""
    barAll, barStaff, medStaff = _collectBarDensityMetrics(notes, byStaff, bounds, beatsPerBar)
    soloHits = _detectSoloFreeCadenzaHits(notes, byStaff, bounds, barAll, barStaff, medStaff, beatsPerBar, legacyKeptBars)
    altHits = _detectAltHandCadenzaHits(notes, byStaff, bounds, barAll, barStaff, medStaff, beatsPerBar, legacyKeptBars)
    return {**altHits, **soloHits}


def _passesFlourishShape(notes: list[NoteEvent], burstCls: list[list[int]]) -> tuple[bool, str]:
    ps = [max(int(notes[i].midiPitch) for i in cl) for cl in burstCls]
    if (max(ps) - min(ps)) < 10:
        return False, "up"
    diffs = [ps[j + 1] - ps[j] for j in range(len(ps) - 1) if ps[j + 1] != ps[j]]
    turns = sum(1 for j in range(len(diffs) - 1) if diffs[j] * diffs[j + 1] < 0)
    ok = len(diffs) >= 3 and (turns / float(max(1, len(diffs) - 1))) <= 0.25
    return ok, ("up" if ps[-1] >= ps[0] else "down")


def _validateFlourishBurst(
    notes: list[NoteEvent], cls: list[list[int]], ts: list[float], otherArr: np.ndarray, k: int, e: int, spb: float,
) -> tuple[bool, str]:
    cnt = e - k + 1
    spanSec = ts[e] - ts[k]
    if not (6 <= cnt <= 14) or spanSec > 0.95 * spb or e + 1 >= len(cls):
        return False, "up"
    okShape, direction = _passesFlourishShape(notes, cls[k : e + 1])
    if not okShape:
        return False, "up"
    if otherArr.size and int(np.sum((otherArr >= ts[k] + 0.02) & (otherArr <= ts[e] - 0.02))) > 0:
        return False, "up"
    meanIoi = spanSec / float(max(1, cnt - 1))
    prevGap = (ts[k] - ts[k - 1]) if k > 0 else 9.9
    nextGap = ts[e + 1] - ts[e]
    afterHost = (ts[e + 2] - ts[e + 1]) if (e + 2 < len(cls)) else 9.9
    okGaps = prevGap >= max(0.075, 1.5 * meanIoi) and nextGap <= min(0.14, 0.30 * spb) and afterHost >= max(0.14, 0.30 * spb)
    return okGaps, direction


def _buildFlourishOrnament(
    graph: CandidateNoteGraph, instId: str, cls: list[list[int]], k: int, e: int,
    direction: str, bounds: list[tuple[int, float, float]], seq: int,
) -> OrnamentEvent:
    memIdxs = tuple(i for cl in cls[k : e + 1] for i in cl)
    hostCl = cls[e + 1]
    hostOn = min(float(graph.notes[i].onsetSec) for i in hostCl)
    hostTop = max(int(graph.notes[i].midiPitch) for i in hostCl)
    tFirst = float(graph.notes[cls[k][0]].onsetSec)
    return OrnamentEvent(
        ornamentId=f"orn_grc_{seq}", ornamentType="appoggiatura", instrumentId=instId,
        voice=int(graph.notes[memIdxs[0]].voice), startSec=round(tFirst, 4),
        endSec=round(max(tFirst + 0.02, hostOn), 4), anchorOnsetSec=round(hostOn, 4),
        memberNoteIndices=memIdxs, memberPitches=tuple(int(graph.notes[i].midiPitch) for i in memIdxs),
        direction=direction, slash=False, auxPitch=hostTop,
        realizedNoteCount=len(memIdxs), barNumber=_barForOnset(hostOn, bounds),
    )


def detectIsolatedFlourishes(
    graph: CandidateNoteGraph, byStaff: dict[str, list[int]],
    bounds: list[tuple[int, float, float]], fallbackSpb: float, seqStart: int,
) -> tuple[list[OrnamentEvent], set[int], int]:
    """Promote isolated 1-beat rapid monophonic flourishes (>=6 notes) into multi-note leading appoggiatura groups."""
    out: list[OrnamentEvent] = []
    claimed: set[int] = set()
    seq = seqStart
    for instId, idxs in byStaff.items():
        cls = _clusterOrderedIndices(graph.notes, idxs, GRACE_STAGE_GAP_SEC)
        ts = [float(graph.notes[cl[0]].onsetSec) for cl in cls]
        otherArr = np.asarray(
            sorted(float(graph.notes[i].onsetSec) for o, oIdxs in byStaff.items() if o != instId for i in oIdxs),
            dtype=np.float64,
        )
        k = 0
        while k < len(cls):
            spb = _localSpbAt(ts[k], graph.beatTimesSec, fallbackSpb)
            e = k
            while e + 1 < len(cls) and (ts[e + 1] - ts[e]) <= min(0.085, 0.20 * spb):
                e += 1
            ok, direction = _validateFlourishBurst(graph.notes, cls, ts, otherArr, k, e, spb)
            if ok:
                seq += 1
                orn = _buildFlourishOrnament(graph, instId, cls, k, e, direction, bounds, seq)
                claimed.update(orn.memberNoteIndices)
                out.append(orn)
                k = e + 2
                continue
            k += 1
    return out, claimed, seq


def _isInsideUniformFastRun(stageOnsets: list[float], idx: int, spb: float) -> bool:
    fastCap = min(0.16, 0.36 * spb)
    prevIoi = (stageOnsets[idx] - stageOnsets[idx - 1]) if idx > 0 else 9.9
    nextIoi = (stageOnsets[idx + 2] - stageOnsets[idx + 1]) if (idx + 2 < len(stageOnsets)) else 9.9
    if prevIoi > fastCap and nextIoi > fastCap:
        return False
    runLeft, cur = 0, idx
    while cur > 0 and (stageOnsets[cur] - stageOnsets[cur - 1]) <= fastCap:
        runLeft += 1
        cur -= 1
    runRight, cur = 0, idx + 1
    while cur + 1 < len(stageOnsets) and (stageOnsets[cur + 1] - stageOnsets[cur]) <= fastCap:
        runRight += 1
        cur += 1
    return (runLeft + runRight + 2) >= 4


def _passesStepwiseGraceGates(
    gVel: int, hVel: int, dt: float, gap: float, dwell: float,
    prevIoi: float, nextIoi: float, spb: float, barMedIoi: float | None,
) -> bool:
    minVel = max(24, int(round(0.48 * hVel)))
    if gVel < minVel or gVel > hVel + 12 or gap > min(0.045, 0.08 * spb):
        return False
    if dwell < max(2.2 * dt, 0.24 * spb):
        return False
    if prevIoi < max(2.0 * dt, min(0.16, 0.34 * spb)) or nextIoi < max(2.0 * dt, min(0.15, 0.30 * spb)):
        return False
    if barMedIoi is not None and barMedIoi < min(0.16, 0.32 * spb):
        return prevIoi >= min(0.22, 0.44 * spb) and nextIoi >= min(0.20, 0.40 * spb)
    return True


def _isBassOctaveGrace(
    gP: int, hostPitches: list[int], dt: float, prevIoi: float, hDur: float, nextIoi: float, spb: float,
) -> bool:
    if gP > 44 or (gP + 12) not in hostPitches:
        return False
    if not (0.015 <= dt <= min(0.38, 0.72 * spb)):
        return False
    return prevIoi >= max(0.36, 0.90 * spb) and hDur >= max(1.60 * spb, 0.65) and nextIoi >= max(1.20 * spb, 0.50)


def _matchStepwiseAcciaccatura(
    graceNote: NoteEvent, hostStage: list[NoteEvent], hostPitches: list[int],
    stageOnsets: list[float], idx: int, dt: float, hOn: float, hDur: float,
    prevIoi: float, nextIoi: float, spb: float, barMedIoi: float | None,
) -> tuple[str, bool, int] | None:
    gP = int(graceNote.midiPitch)
    stepTargets = [hp for hp in hostPitches if 1 <= abs(hp - gP) <= 2]
    maxDt = min(0.068, 0.145 * spb) if spb < 0.36 else min(0.085, 0.24 * spb)
    hVel = max(int(h.velocity) for h in hostStage)
    gNotDur = (
        max(0.0, float(graceNote.notatedOffsetSec) - float(graceNote.onsetSec))
        if graceNote.notatedOffsetSec is not None
        else dt
    )
    minDt = 0.004 if (gNotDur <= max(0.065, 0.40 * hDur) and int(graceNote.velocity) <= hVel - 4) else 0.014
    if not stepTargets or not (minDt <= dt <= maxDt):
        return None
    okGates = _passesStepwiseGraceGates(
        int(graceNote.velocity), hVel, dt, hOn - float(graceNote.offsetSec), max(hDur, nextIoi), prevIoi, nextIoi, spb, barMedIoi,
    )
    if not okGates or _isInsideUniformFastRun(stageOnsets, idx, spb):
        return None
    slash = dt <= min(0.065, 0.16 * spb)
    return ("acciaccatura" if slash else "appoggiatura"), slash, min(stepTargets, key=lambda hp: abs(hp - gP))


def matchDtAcciaccatura(
    graceNote: NoteEvent, hostStage: list[NoteEvent], stageOnsets: list[float],
    idx: int, spb: float, barMedIoi: float | None,
) -> tuple[str, bool, int] | None:
    """Classify a single leading grace via inter-onset interval dt (pedal-duration invariant) with fast-run guard."""
    gOn = float(graceNote.onsetSec)
    hOn = min(float(h.onsetSec) for h in hostStage)
    dt = hOn - gOn
    if dt < 0.004 or len(hostStage) > 4:
        return None
    hDur = max(float(h.offsetSec) - float(h.onsetSec) for h in hostStage)
    prevIoi = (gOn - stageOnsets[idx - 1]) if idx > 0 else 9.9
    nextIoi = (stageOnsets[idx + 2] - hOn) if (idx + 2 < len(stageOnsets)) else 9.9
    hostPitches = [int(h.midiPitch) for h in hostStage]
    stepHit = _matchStepwiseAcciaccatura(
        graceNote, hostStage, hostPitches, stageOnsets, idx, dt, hOn, hDur, prevIoi, nextIoi, spb, barMedIoi,
    )
    if stepHit is not None:
        return stepHit
    gP = int(graceNote.midiPitch)
    if _isBassOctaveGrace(gP, hostPitches, dt, prevIoi, hDur, nextIoi, spb):
        return "acciaccatura", True, gP + 12
    return None
