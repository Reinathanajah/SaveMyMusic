"""Wave-4 Higher-Order Ornament Promoter (`localSpb`-scaled arpeggiate, grace, cadenza; 0 onsetSec mutation)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from engine.conductor.NeuralOrnamentPrior import (
    DEFAULT_ORNAMENT_PRIOR_MODEL_PATH,
    isRegularMetronomicRun,
    ornamentStageUnaryBias,
    predictOrnamentPosteriors,
    resolveOrnamentLogPriors,
)
from engine.conductor.RoutingPolicy import ArchetypePhysicsProfile, resolvePresetPhysics
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent, OrnamentEvent
from engine.structure.BarGridSSOT import buildCanonicalBarWindows, localSpbAt
from engine.structure.BeatTracker import mapTimeToFractionalBeat

GRACE_STAGE_GAP_SEC: float = 0.012
_ARP_STAGE_GAP_SEC: float = 0.018
_CADENZA_CLUSTER_GAP_SEC: float = 0.025


def _resolveBarBounds(
    graph: CandidateNoteGraph,
    barBounds: list[tuple[int, float, float]] | None,
) -> list[tuple[int, float, float]]:
    if barBounds:
        return list(barBounds)
    wins = buildCanonicalBarWindows(
        beatTimesSec=graph.beatTimesSec,
        downbeatBeatIndices=graph.downbeatBeatIndices,
        timeSigNum=graph.timeSigNum,
        timeSigDen=graph.timeSigDen,
        tempoBpm=graph.tempoBpm,
        durationSec=graph.durationSec,
        leadInSec=float(graph.leadInSec),
    )
    return [(w.measureNumber, float(w.startSec), float(w.endSec)) for w in wins]


def _barForTime(tSec: float, bounds: list[tuple[int, float, float]]) -> int:
    for bNum, _, bEnd in bounds:
        if tSec < bEnd - 0.015:
            return bNum
    return bounds[-1][0] if bounds else 1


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


def _clusterGraceStageIndices(
    notes: list[NoteEvent],
    indices: list[int],
    gapSec: float = GRACE_STAGE_GAP_SEC,
) -> list[list[int]]:
    if not indices:
        return []
    ordered = sorted(indices, key=lambda idx: (float(notes[idx].onsetSec), notes[idx].midiPitch))
    clusters: list[list[int]] = [[ordered[0]]]
    for idx in ordered[1:]:
        dt = float(notes[idx].onsetSec) - float(notes[clusters[-1][0]].onsetSec)
        isCrushedGrace = (
            len(clusters[-1]) == 1
            and _isCrushedStepwiseGracePair(notes[clusters[-1][0]], notes[idx], dt)
        )
        if dt <= gapSec and not isCrushedGrace:
            clusters[-1].append(idx)
        else:
            clusters.append([idx])
    return clusters


def _clusterNoteIndices(notes: list[NoteEvent], indices: list[int], gapSec: float) -> list[list[int]]:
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


def _collectBarDensityMetrics(
    notes: list[NoteEvent],
    byStaff: dict[str, list[int]],
    bounds: list[tuple[int, float, float]],
    beatsPerBar: float,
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
        bAll = [i for i, n in enumerate(notes) if (bStart - 0.015) <= float(n.onsetSec) < (bEnd - 0.015)]
        allCls = _clusterNoteIndices(notes, bAll, _CADENZA_CLUSTER_GAP_SEC)
        bassCount = sum(1 for i in bAll if int(notes[i].midiPitch) <= 48)
        barAll[bNum] = (bAll, allCls, bassCount)
        for iid in byStaff:
            sIdxs = [i for i in bAll if notes[i].instrumentId == iid]
            sCls = _clusterNoteIndices(notes, sIdxs, _CADENZA_CLUSTER_GAP_SEC)
            barStaff[(iid, bNum)] = (sIdxs, sCls)
            if sCls:
                staffDensLists[iid].append(len(sCls) / bpbSafe)
    medStaff = {
        iid: (float(np.median(vals)) if vals else 3.0)
        for iid, vals in staffDensLists.items()
    }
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
    direction = "up" if pitches[-1] >= pitches[0] else "down"
    return max(pitches) - min(pitches), direction


def _isSoloBarCandidate(
    iid: str,
    bNum: int,
    byStaff: dict[str, list[int]],
    barAll: dict[int, tuple[list[int], list[list[int]], int]],
    barStaff: dict[tuple[str, int], tuple[list[int], list[list[int]]]],
    medDens: float,
    bpbSafe: float,
    minCl: int,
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
    notes: list[NoteEvent],
    byStaff: dict[str, list[int]],
    bounds: list[tuple[int, float, float]],
    barAll: dict[int, tuple[list[int], list[list[int]], int]],
    barStaff: dict[tuple[str, int], tuple[list[int], list[list[int]]]],
    medStaff: dict[str, float],
    beatsPerBar: float,
    legacyKeptBars: set[int],
) -> dict[tuple[str, int], tuple[list[int], str]]:
    bpbSafe = max(1.0, beatsPerBar)
    minCl = max(12, int(round(bpbSafe * 6.5)))
    hits: dict[tuple[str, int], tuple[list[int], str]] = {}
    for iid in byStaff:
        cands = [
            bNum
            for bNum, _, _ in bounds
            if bNum not in legacyKeptBars
            and _isSoloBarCandidate(iid, bNum, byStaff, barAll, barStaff, medStaff[iid], bpbSafe, minCl)
        ]
        for run in _splitContiguousBarRuns(cands):
            if not (1 <= len(run) <= 6):
                continue
            runIdxs = [i for bn in run for i in barStaff[(iid, bn)][0]]
            span, direction = _runPitchSpanAndDirection(notes, runIdxs)
            if span >= 18 or (len(run) == 1 and span >= 15):
                for bn in run:
                    hits[(iid, bn)] = (barStaff[(iid, bn)][0], direction)
                    _attachSoloCompanionChord(hits, byStaff, barStaff, iid, bn, direction)
    return hits


def _resolveUpperLowerStaffIds(
    notes: list[NoteEvent],
    byStaff: dict[str, list[int]],
) -> tuple[str, str] | None:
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


def _isSteadyZigZagCompanion(
    notes: list[NoteEvent],
    cls: list[list[int]],
    bpbSafe: float,
) -> bool:
    if (len(cls) / bpbSafe) < 4.5 or len(cls) < 8:
        return False
    turnRatio, _, _ = _contourTurnRatioAndSpan(notes, cls)
    return turnRatio > 0.45


def _altHandBarFlags(
    notes: list[NoteEvent],
    bNum: int,
    barAll: dict[int, tuple[list[int], list[list[int]], int]],
    barStaff: dict[tuple[str, int], tuple[list[int], list[list[int]]]],
    medStaff: dict[str, float],
    beatsPerBar: float,
    upperId: str = "piano_rh",
    lowerId: str = "piano_lh",
) -> tuple[bool, bool, str]:
    bpbSafe = max(1.0, beatsPerBar)
    _, allCls, bass48 = barAll[bNum]
    if (len(allCls) / bpbSafe) < 7.0:
        return False, False, ""
    rhIdxs, rhCls = barStaff[(upperId, bNum)]
    lhIdxs, lhCls = barStaff[(lowerId, bNum)]
    rhD = len(rhCls) / bpbSafe
    lhD = len(lhCls) / bpbSafe
    lhSurge = len(lhCls) >= 13 and (lhD >= max(7.0, 2.2 * medStaff[lowerId]) or lhD >= 10.0)
    rhSurge = len(rhCls) >= 13 and (rhD >= max(7.0, 2.2 * medStaff[upperId]) or rhD >= 10.0)
    if lhSurge:
        leadHand = lowerId
    elif rhSurge:
        leadHand = upperId
    else:
        return False, False, ""
    leadCls = lhCls if leadHand == lowerId else rhCls
    otherCls = rhCls if leadHand == lowerId else lhCls
    leadTurn, _, _ = _contourTurnRatioAndSpan(notes, leadCls)
    if leadTurn > 0.42 or _isSteadyZigZagCompanion(notes, otherCls, bpbSafe):
        return False, False, ""
    lhAnc = (
        lhSurge
        and rhD >= 2.5
        and len({int(notes[i].midiPitch) % 12 for i in rhIdxs}) <= 4
        and (bass48 == 0 or min((int(notes[i].midiPitch) for i in lhIdxs), default=99) >= 55)
    )
    rhAnc = (
        rhSurge
        and lhD >= 2.5
        and len({int(notes[i].midiPitch) % 12 for i in lhIdxs}) <= 4
        and bass48 == 0
    )
    return (lhAnc or rhAnc), True, leadHand


def _expandAltHandBars(anchors: dict[int, str], conts: dict[int, str]) -> list[int]:
    selected = set(anchors.keys())
    for bn, lead in conts.items():
        if bn not in selected and (anchors.get(bn - 1) == lead or anchors.get(bn + 1) == lead):
            selected.add(bn)
    return list(selected)


def _detectAltHandCadenzaHits(
    notes: list[NoteEvent],
    byStaff: dict[str, list[int]],
    bounds: list[tuple[int, float, float]],
    barAll: dict[int, tuple[list[int], list[list[int]], int]],
    barStaff: dict[tuple[str, int], tuple[list[int], list[list[int]]]],
    medStaff: dict[str, float],
    beatsPerBar: float,
    legacyKeptBars: set[int],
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
        isAnc, isCont, lead = _altHandBarFlags(
            notes, bNum, barAll, barStaff, medStaff, beatsPerBar, upperId=upperId, lowerId=lowerId,
        )
        if isAnc:
            anchors[bNum] = lead
        if isCont:
            conts[bNum] = lead
    hits: dict[tuple[str, int], tuple[list[int], str]] = {}
    for run in _splitContiguousBarRuns(_expandAltHandBars(anchors, conts)):
        if not (1 <= len(run) <= 5):
            continue
        runIdxs = [i for bn in run for i in barAll[bn][0]]
        span, direction = _runPitchSpanAndDirection(notes, runIdxs)
        if span < 18:
            continue
        for bn in run:
            for iid in (upperId, lowerId):
                sIdxs, sCls = barStaff[(iid, bn)]
                if len(sCls) >= 4:
                    hits[(iid, bn)] = (sIdxs, direction)
    return hits


def _detectFreeCadenzaRuns(
    notes: list[NoteEvent],
    byStaff: dict[str, list[int]],
    bounds: list[tuple[int, float, float]],
    beatsPerBar: float,
    legacyKeptBars: set[int],
) -> dict[tuple[str, int], tuple[list[int], str]]:
    """Detect direction-independent solo and alternating-hand free cadenzas via density surge, bass loss, and harmony."""
    barAll, barStaff, medStaff = _collectBarDensityMetrics(notes, byStaff, bounds, beatsPerBar)
    soloHits = _detectSoloFreeCadenzaHits(
        notes, byStaff, bounds, barAll, barStaff, medStaff, beatsPerBar, legacyKeptBars,
    )
    altHits = _detectAltHandCadenzaHits(
        notes, byStaff, bounds, barAll, barStaff, medStaff, beatsPerBar, legacyKeptBars,
    )
    return {**altHits, **soloHits}


def _passesFlourishShape(notes: list[NoteEvent], burstCls: list[list[int]]) -> tuple[bool, str]:
    ps = [max(int(notes[i].midiPitch) for i in cl) for cl in burstCls]
    if (max(ps) - min(ps)) < 10:
        return False, "up"
    diffs = [ps[j + 1] - ps[j] for j in range(len(ps) - 1) if ps[j + 1] != ps[j]]
    turns = sum(1 for j in range(len(diffs) - 1) if diffs[j] * diffs[j + 1] < 0)
    ok = len(diffs) >= 3 and (turns / float(max(1, len(diffs) - 1))) <= 0.25
    direction = "up" if ps[-1] >= ps[0] else "down"
    return ok, direction


def _validateFlourishBurst(
    notes: list[NoteEvent],
    cls: list[list[int]],
    ts: list[float],
    otherArr: np.ndarray,
    k: int,
    e: int,
    spb: float,
) -> tuple[bool, str]:
    cnt = e - k + 1
    spanSec = ts[e] - ts[k]
    if not (6 <= cnt <= 14) or spanSec > 0.95 * spb or e + 1 >= len(cls):
        return False, "up"
    okShape, direction = _passesFlourishShape(notes, cls[k : e + 1])
    if not okShape:
        return False, "up"
    if otherArr.size:
        overlapCount = int(np.sum((otherArr >= ts[k] + 0.02) & (otherArr <= ts[e] - 0.02)))
        if overlapCount > 0:
            return False, "up"
    meanIoi = spanSec / float(max(1, cnt - 1))
    prevGap = (ts[k] - ts[k - 1]) if k > 0 else 9.9
    nextGap = ts[e + 1] - ts[e]
    afterHost = (ts[e + 2] - ts[e + 1]) if (e + 2 < len(cls)) else 9.9
    okGaps = (
        prevGap >= max(0.075, 1.5 * meanIoi)
        and nextGap <= min(0.14, 0.30 * spb)
        and afterHost >= max(0.14, 0.30 * spb)
    )
    return okGaps, direction


def _buildFlourishOrnament(
    graph: CandidateNoteGraph,
    instId: str,
    cls: list[list[int]],
    k: int,
    e: int,
    direction: str,
    bounds: list[tuple[int, float, float]],
    seq: int,
) -> OrnamentEvent:
    memIdxs = tuple(i for cl in cls[k : e + 1] for i in cl)
    hostCl = cls[e + 1]
    hostOn = min(float(graph.notes[i].onsetSec) for i in hostCl)
    hostTop = max(int(graph.notes[i].midiPitch) for i in hostCl)
    tFirst = float(graph.notes[cls[k][0]].onsetSec)
    return OrnamentEvent(
        ornamentId=f"orn_grc_{seq}",
        ornamentType="appoggiatura",
        instrumentId=instId,
        voice=int(graph.notes[memIdxs[0]].voice),
        startSec=round(tFirst, 4),
        endSec=round(max(tFirst + 0.02, hostOn), 4),
        anchorOnsetSec=round(hostOn, 4),
        memberNoteIndices=memIdxs,
        memberPitches=tuple(int(graph.notes[i].midiPitch) for i in memIdxs),
        direction=direction,
        slash=False,
        auxPitch=hostTop,
        realizedNoteCount=len(memIdxs),
        barNumber=_barForTime(hostOn, bounds),
    )


def _detectIsolatedFlourishes(
    graph: CandidateNoteGraph,
    byStaff: dict[str, list[int]],
    bounds: list[tuple[int, float, float]],
    fallbackSpb: float,
    seqStart: int,
) -> tuple[list[OrnamentEvent], set[int], int]:
    """Promote isolated 1-beat rapid monophonic flourishes (>=6 notes) into multi-note leading appoggiatura groups."""
    out: list[OrnamentEvent] = []
    claimed: set[int] = set()
    seq = seqStart
    for instId, idxs in byStaff.items():
        cls = _clusterNoteIndices(graph.notes, idxs, GRACE_STAGE_GAP_SEC)
        ts = [float(graph.notes[cl[0]].onsetSec) for cl in cls]
        otherOnsets = sorted(
            float(graph.notes[i].onsetSec)
            for o, oIdxs in byStaff.items()
            if o != instId
            for i in oIdxs
        )
        otherArr = np.asarray(otherOnsets, dtype=np.float64)
        k = 0
        while k < len(cls):
            spb = localSpbAt(ts[k], graph.beatTimesSec, fallbackSpb)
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
    runLeft = 0
    cur = idx
    while cur > 0 and (stageOnsets[cur] - stageOnsets[cur - 1]) <= fastCap:
        runLeft += 1
        cur -= 1
    runRight = 0
    cur = idx + 1
    while cur + 1 < len(stageOnsets) and (stageOnsets[cur + 1] - stageOnsets[cur]) <= fastCap:
        runRight += 1
        cur += 1
    return (runLeft + runRight + 2) >= 4


def _passesStepwiseGraceGates(
    gVel: int,
    hVel: int,
    dt: float,
    gap: float,
    dwell: float,
    prevIoi: float,
    nextIoi: float,
    spb: float,
    barMedIoi: float | None,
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
    gP: int,
    hostPitches: list[int],
    dt: float,
    prevIoi: float,
    hDur: float,
    nextIoi: float,
    spb: float,
) -> bool:
    if gP > 44 or (gP + 12) not in hostPitches:
        return False
    if not (0.015 <= dt <= min(0.38, 0.72 * spb)):
        return False
    return prevIoi >= max(0.36, 0.90 * spb) and hDur >= max(1.60 * spb, 0.65) and nextIoi >= max(1.20 * spb, 0.50)


def _matchStepwiseAcciaccatura(
    graceNote: NoteEvent,
    hostStage: list[NoteEvent],
    hostPitches: list[int],
    stageOnsets: list[float],
    idx: int,
    dt: float,
    hOn: float,
    hDur: float,
    prevIoi: float,
    nextIoi: float,
    spb: float,
    barMedIoi: float | None,
) -> tuple[str, bool, int] | None:
    gP = int(graceNote.midiPitch)
    stepTargets = [hp for hp in hostPitches if 1 <= abs(hp - gP) <= 2]
    maxDt = min(0.068, 0.145 * spb) if spb < 0.36 else min(0.085, 0.24 * spb)
    hVel = max(int(h.velocity) for h in hostStage)
    if graceNote.notatedOffsetSec is not None:
        gNotDur = max(0.0, float(graceNote.notatedOffsetSec) - float(graceNote.onsetSec))
    else:
        gNotDur = dt
    isCrushed = gNotDur <= max(0.065, 0.40 * hDur) and int(graceNote.velocity) <= hVel - 4
    minDt = 0.004 if isCrushed else 0.014
    if not stepTargets or not (minDt <= dt <= maxDt):
        return None
    okGates = _passesStepwiseGraceGates(
        int(graceNote.velocity),
        hVel,
        dt,
        hOn - float(graceNote.offsetSec),
        max(hDur, nextIoi),
        prevIoi,
        nextIoi,
        spb,
        barMedIoi,
    )
    if not okGates or _isInsideUniformFastRun(stageOnsets, idx, spb):
        return None
    slash = dt <= min(0.065, 0.16 * spb)
    ornType = "acciaccatura" if slash else "appoggiatura"
    return ornType, slash, min(stepTargets, key=lambda hp: abs(hp - gP))


def _matchDtAcciaccatura(
    graceNote: NoteEvent,
    hostStage: list[NoteEvent],
    stageOnsets: list[float],
    idx: int,
    spb: float,
    barMedIoi: float | None,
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


def _nearestBeatAnchor(tFirst: float, tLast: float, beatTimes: list[float]) -> float:
    if not beatTimes:
        return round(tFirst, 4)
    arr = np.asarray(beatTimes, dtype=np.float64)
    distFirst = float(np.min(np.abs(arr - tFirst)))
    distLast = float(np.min(np.abs(arr - tLast)))
    return round(tFirst if distFirst <= distLast + 0.012 else tLast, 4)


def _sustainSpans(graph: CandidateNoteGraph) -> list[tuple[float, float]]:
    return sorted(
        (float(p.startSec), float(p.endSec))
        for p in graph.pedals
        if int(p.ccNumber) == 64 and float(p.endSec) > float(p.startSec)
    )


def _effectiveSoundingOffset(
    note: NoteEvent,
    sustainSpans: list[tuple[float, float]],
    nextSamePitchOnset: float | None,
) -> float:
    eff = float(note.offsetSec)
    tOn = float(note.onsetSec)
    for pStart, pEnd in sustainSpans:
        if pStart - 0.04 <= tOn <= pEnd:
            cappedEnd = pEnd if nextSamePitchOnset is None else min(pEnd, nextSamePitchOnset)
            return max(eff, cappedEnd)
    return eff


def _contourTurnRatioAndSpan(notes: list[NoteEvent], clusters: list[list[int]]) -> tuple[float, int, str]:
    topP = [max(notes[i].midiPitch for i in cl) for cl in clusters]
    if len(topP) < 3:
        return 1.0, 0, "none"
    span = max(topP) - min(topP)
    diffs = [topP[i + 1] - topP[i] for i in range(len(topP) - 1) if topP[i + 1] != topP[i]]
    if len(diffs) < 2:
        return 1.0, span, "none"
    turns = sum(1 for i in range(len(diffs) - 1) if diffs[i] * diffs[i + 1] < 0)
    direction = "up" if topP[-1] >= topP[0] else "down"
    return turns / float(len(diffs) - 1), span, direction


def _scanCadenzaCandidates(
    notes: list[NoteEvent],
    byStaff: dict[str, list[int]],
    bounds: list[tuple[int, float, float]],
    beatsPerBar: float,
    capClusters: int,
    companionMin: int,
) -> tuple[
    dict[tuple[str, int], tuple[list[int], str]],
    dict[tuple[str, int], tuple[list[int], int, float, int, str]],
]:
    bpbSafe = max(1.0, beatsPerBar)
    rawHits: dict[tuple[str, int], tuple[list[int], str]] = {}
    barStats: dict[tuple[str, int], tuple[list[int], int, float, int, str]] = {}
    barCls: dict[tuple[str, int], list[list[int]]] = {}
    for instId, idxs in byStaff.items():
        for bNum, bStart, bEnd in bounds:
            bIdxs = [i for i in idxs if (bStart - 0.015) <= float(notes[i].onsetSec) < (bEnd - 0.015)]
            if len(bIdxs) < min(8, companionMin):
                continue
            cls = _clusterNoteIndices(notes, bIdxs, _CADENZA_CLUSTER_GAP_SEC)
            barCls[(instId, bNum)] = cls
            if len(bIdxs) < companionMin:
                continue
            turnRatio, span, direction = _contourTurnRatioAndSpan(notes, cls)
            barStats[(instId, bNum)] = (bIdxs, len(cls), turnRatio, span, direction)
            minSpan = 24 if len(cls) == capClusters + 1 else 18
            maxTurn = 0.25 if len(cls) == capClusters + 1 else 0.35
            if len(cls) > capClusters and span >= minSpan and turnRatio <= maxTurn:
                rawHits[(instId, bNum)] = (bIdxs, direction)
    filteredHits = {
        (instId, bNum): hit
        for (instId, bNum), hit in rawHits.items()
        if not any(
            otherId != instId
            and (otherId, bNum) in barCls
            and _isSteadyZigZagCompanion(notes, barCls[(otherId, bNum)], bpbSafe)
            for otherId in byStaff
        )
    }
    return filteredHits, barStats


def _filterYoungGenPersistence(
    staffIds: list[str],
    rawHits: dict[tuple[str, int], tuple[list[int], str]],
) -> tuple[dict[tuple[str, int], tuple[list[int], str]], set[int]]:
    keptHits: dict[tuple[str, int], tuple[list[int], str]] = {}
    keptBars: set[int] = set()
    for instId in staffIds:
        hitNums = sorted(bNum for (iid, bNum) in rawHits if iid == instId)
        run: list[int] = []
        for bn in hitNums + [-1]:
            if run and bn == run[-1] + 1:
                run.append(bn)
                continue
            if 1 <= len(run) <= 2:
                for okBar in run:
                    keptHits[(instId, okBar)] = rawHits[(instId, okBar)]
                    keptBars.add(okBar)
            run = [bn] if bn > 0 else []
    return keptHits, keptBars


def _trimDetachedFinalCadenzaChord(
    notes: list[NoteEvent],
    bIdxs: list[int],
    bStart: float,
    bEnd: float,
    beatsPerBar: float,
    localSpb: float,
    beatTimesSec: list[float],
    tempoBpm: float,
) -> tuple[list[int], float]:
    """Keep a detached final coda chord past the cadenza bar boundary so it quantizes into the next bar."""
    cls = _clusterNoteIndices(notes, bIdxs, _CADENZA_CLUSTER_GAP_SEC)
    if len(cls) < 9:
        return bIdxs, bEnd
    onsets = [min(float(notes[i].onsetSec) for i in cl) for cl in cls]
    runIois = [onsets[j + 1] - onsets[j] for j in range(len(onsets) - 2) if (onsets[j + 1] - onsets[j]) > 0.005]
    if not runIois:
        return bIdxs, bEnd
    medIoi = float(np.median(runIois))
    useDyn = len(beatTimesSec) >= 2
    startBeat = mapTimeToFractionalBeat(bStart, beatTimesSec, tempoBpm) if useDyn else (bStart / max(1e-4, localSpb))
    nextBarBeat = startBeat + max(1.0, beatsPerBar) - 0.04
    effEnd = bEnd
    trimmed = 0
    while len(cls) >= 9 and trimmed < 2:
        lastOn = onsets[-1]
        prevOn = onsets[-2]
        gap = lastOn - prevOn
        lastBeat = mapTimeToFractionalBeat(lastOn, beatTimesSec, tempoBpm) if useDyn else (lastOn / max(1e-4, localSpb))
        pastBarBoundary = lastBeat >= nextBarBeat and gap >= max(0.25, 3.0 * medIoi)
        pitchJump = abs(max(int(notes[i].midiPitch) for i in cls[-1]) - max(int(notes[i].midiPitch) for i in cls[-2]))
        nearBarEndCadence = (
            len(cls) >= 16
            and lastBeat >= startBeat + 0.85 * max(1.0, beatsPerBar)
            and gap >= max(0.16, 2.8 * medIoi)
            and (len(cls[-1]) >= 2 or pitchJump >= 7)
        )
        if pastBarBoundary or nearBarEndCadence:
            effEnd = min(effEnd, lastOn - 0.02)
            cls.pop()
            onsets.pop()
            trimmed += 1
        else:
            break
    if trimmed == 0:
        return bIdxs, bEnd
    return [i for cl in cls for i in cl], max(bStart + 0.05, effEnd)


def _barNeuralCadenzaBiases(
    graph: CandidateNoteGraph,
    byStaff: dict[str, list[int]],
    bounds: list[tuple[int, float, float]],
    fallbackSpb: float,
    ornamentPriorPath: Path | None,
) -> dict[tuple[str, int], float]:
    """Compute per-(staff, bar) mean E-H4 class-3 (`free_cadenza`) Bayes-factor bias."""
    if ornamentPriorPath is None or not bounds:
        return {}
    logPriors = resolveOrnamentLogPriors(ornamentPriorPath)
    out: dict[tuple[str, int], float] = {}
    for instId, idxs in byStaff.items():
        stages = _clusterNoteIndices(graph.notes, idxs, _CADENZA_CLUSTER_GAP_SEC)
        if len(stages) < 8:
            continue
        stageProbs = predictOrnamentPosteriors(
            graph.notes, stages, graph.beatTimesSec, bounds, fallbackSpb, modelPath=ornamentPriorPath,
        )
        if stageProbs is None:
            continue
        byBarBiases: dict[int, list[float]] = {}
        for sIdx, st in enumerate(stages):
            tOn = min(float(graph.notes[i].onsetSec) for i in st)
            bNum = _barForTime(tOn, bounds)
            byBarBiases.setdefault(bNum, []).append(
                ornamentStageUnaryBias(stageProbs, sIdx, 3, logClassPriors=logPriors)
            )
        for bNum, vals in byBarBiases.items():
            out[(instId, bNum)] = float(np.mean(vals))
    return out


def _detectNeuralWideSweepCadenzaHits(
    notes: list[NoteEvent],
    byStaff: dict[str, list[int]],
    bounds: list[tuple[int, float, float]],
    barStats: dict[tuple[str, int], tuple[list[int], int, float, int, str]],
    neuralBiases: dict[tuple[str, int], float],
    existingHits: dict[tuple[str, int], tuple[list[int], str]],
    beatsPerBar: float,
    styleCadenzaBias: float = 0.0,
) -> dict[tuple[str, int], tuple[list[int], str]]:
    """Promote wide unidirectional cadenza sweeps backed by E-H4 class 3 or dual-hand >=30st octave sweeps."""
    bpbSafe = max(1.0, beatsPerBar)
    minSweepStages = max(16, int(round(bpbSafe * 4.25)))
    barClsByStaff: dict[tuple[str, int], list[list[int]]] = {}
    for (instId, bNum), (bIdxs, _, _, _, _) in barStats.items():
        barClsByStaff[(instId, bNum)] = _clusterNoteIndices(notes, bIdxs, _CADENZA_CLUSTER_GAP_SEC)
    barDensAll: dict[str, float] = {}
    for instId, idxs in byStaff.items():
        dens: list[float] = []
        for bNum, bStart, bEnd in bounds:
            st = barStats.get((instId, bNum))
            if st is not None:
                dens.append(st[1] / bpbSafe)
            else:
                bIdxs = [i for i in idxs if (bStart - 0.015) <= float(notes[i].onsetSec) < (bEnd - 0.015)]
                if bIdxs:
                    dens.append(len(_clusterNoteIndices(notes, bIdxs, _CADENZA_CLUSTER_GAP_SEC)) / bpbSafe)
        barDensAll[instId] = float(np.median(dens)) if dens else 3.0
    promoted: dict[tuple[str, int], tuple[list[int], str]] = {}
    for (instId, bNum), (bIdxs, nCls, turnRatio, span, direction) in barStats.items():
        if (instId, bNum) in existingHits or nCls < minSweepStages or turnRatio > 0.22:
            continue
        hasZigZagCompanion = any(
            oId != instId
            and (oId, bNum) in barClsByStaff
            and _isSteadyZigZagCompanion(notes, barClsByStaff[(oId, bNum)], bpbSafe)
            for oId in byStaff
        )
        if hasZigZagCompanion:
            continue
        nnBias = neuralBiases.get((instId, bNum), 0.0) + float(styleCadenzaBias)
        partnerAlsoSweeps = any(
            oId != instId
            and (oId, bNum) in barStats
            and barStats[(oId, bNum)][1] >= minSweepStages
            and barStats[(oId, bNum)][2] <= 0.22
            and barStats[(oId, bNum)][3] >= 24
            and barStats[(oId, bNum)][4] == direction
            for oId in byStaff
        )
        hasDensitySurge = (nCls / bpbSafe) >= 1.35 * barDensAll.get(instId, 3.0)
        neuralPass = (nnBias >= 0.12) and (span >= 26) and (hasDensitySurge or partnerAlsoSweeps)
        extremeUnisonSweep = (span >= 30) and (turnRatio <= 0.15) and partnerAlsoSweeps and (nnBias > -0.25)
        if neuralPass or extremeUnisonSweep:
            promoted[(instId, bNum)] = (bIdxs, direction)
    return promoted


def _detectCadenzaBars(
    graph: CandidateNoteGraph,
    bounds: list[tuple[int, float, float]],
    physicsByInst: dict[str, ArchetypePhysicsProfile] | None = None,
    ornamentPriorPath: Path | None = DEFAULT_ORNAMENT_PRIOR_MODEL_PATH,
    styleCadenzaBias: float = 0.0,
) -> tuple[list[OrnamentEvent], set[int]]:
    beatsPerBar = float(graph.timeSigNum) * (4.0 / float(max(1, graph.timeSigDen)))
    capClusters = int(round(beatsPerBar * 6.0)) + 1
    companionMin = int(round(beatsPerBar * 4.5))
    byStaff: dict[str, list[int]] = {}
    for idx, n in enumerate(graph.notes):
        prof = physicsByInst.get(n.instrumentId) if physicsByInst else None
        if prof is not None and not prof.allowCadenza:
            continue
        byStaff.setdefault(n.instrumentId, []).append(idx)
    if not byStaff:
        return [], set()
    fallbackSpb = 60.0 / max(20.0, float(graph.tempoBpm))
    neuralBiases = _barNeuralCadenzaBiases(graph, byStaff, bounds, fallbackSpb, ornamentPriorPath)
    rawHits, barStats = _scanCadenzaCandidates(graph.notes, byStaff, bounds, beatsPerBar, capClusters, companionMin)
    keptHits, keptBars = _filterYoungGenPersistence(list(byStaff.keys()), rawHits)
    for bNum in sorted(keptBars):
        for instId in byStaff:
            st = barStats.get((instId, bNum))
            if (
                (instId, bNum) not in keptHits
                and st is not None
                and st[1] >= companionMin
                and st[3] >= 18
                and st[2] <= 0.35
            ):
                keptHits[(instId, bNum)] = (st[0], st[4])
    keptHits = {
        **_detectFreeCadenzaRuns(graph.notes, byStaff, bounds, beatsPerBar, keptBars),
        **keptHits,
    }
    neuralSweepHits = _detectNeuralWideSweepCadenzaHits(
        graph.notes, byStaff, bounds, barStats, neuralBiases, keptHits, beatsPerBar,
        styleCadenzaBias=styleCadenzaBias,
    )
    keptHits.update(neuralSweepHits)
    boundsByBar = {bNum: (bStart, bEnd) for bNum, bStart, bEnd in bounds}
    lastBarNum = bounds[-1][0] if bounds else -1
    ornaments: list[OrnamentEvent] = []
    claimed: set[int] = set()
    for (instId, bNum), (bIdxs, direction) in sorted(keptHits.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        bStart, bEnd = boundsByBar[bNum]
        effIdxs = bIdxs
        effEnd = bEnd
        if bNum == lastBarNum:
            locSpb = localSpbAt(bStart, graph.beatTimesSec, fallbackSpb)
            effIdxs, effEnd = _trimDetachedFinalCadenzaChord(
                graph.notes, bIdxs, bStart, bEnd, beatsPerBar, locSpb, graph.beatTimesSec, float(graph.tempoBpm)
            )
        ordered = sorted(effIdxs, key=lambda i: (graph.notes[i].onsetSec, graph.notes[i].midiPitch))
        claimed.update(ordered)
        ornaments.append(
            OrnamentEvent(
                ornamentId=f"orn_cad_{bNum}_{instId}",
                ornamentType="cadenza_fioritura",
                instrumentId=instId,
                voice=int(graph.notes[ordered[0]].voice),
                startSec=round(bStart, 4),
                endSec=round(max(bStart + 0.05, effEnd), 4),
                anchorOnsetSec=round(bStart, 4),
                memberNoteIndices=tuple(ordered),
                memberPitches=tuple(int(graph.notes[i].midiPitch) for i in ordered),
                direction=direction if direction in ("up", "down") else "up",
                realizedNoteCount=len(ordered),
                barNumber=bNum,
            )
        )
    return ornaments, claimed


def _barMedianClusterIoi(
    notes: list[NoteEvent],
    stages: list[list[int]],
    bounds: list[tuple[int, float, float]],
) -> dict[int, float]:
    byBar: dict[int, list[float]] = {}
    for st in stages:
        t0 = float(notes[st[0]].onsetSec)
        byBar.setdefault(_barForTime(t0, bounds), []).append(t0)
    out: dict[int, float] = {}
    for bNum, ts in byBar.items():
        if len(ts) >= 8:
            pos = np.diff(sorted(ts))
            pos = pos[pos > 0.015]
            if len(pos):
                out[bNum] = float(np.percentile(pos, 75))
    return out


def _nextSamePitchLookup(notes: list[NoteEvent], staffIndices: list[int]) -> dict[int, float | None]:
    byPitch: dict[int, list[int]] = {}
    for idx in sorted(staffIndices, key=lambda i: notes[i].onsetSec):
        byPitch.setdefault(int(notes[idx].midiPitch), []).append(idx)
    lookup: dict[int, float | None] = {}
    for idxs in byPitch.values():
        for k, idx in enumerate(idxs):
            lookup[idx] = float(notes[idxs[k + 1]].onsetSec) if (k + 1 < len(idxs)) else None
    return lookup


def _arpTimeCaps(nPitches: int, span: int, spb: float) -> tuple[float, float]:
    if span >= 14 and nPitches >= 3:
        return min(0.22, 0.39 * spb), min(0.14, 0.26 * spb)
    if span > 12:
        return min(0.195, 0.39 * spb), min(0.13, 0.26 * spb)
    return min(0.14, 0.28 * spb), min(0.095, 0.19 * spb)


def _passesArpSpanShape(
    nStages: int,
    nPitches: int,
    span: int,
    direction: str,
    tRoll: float,
    minDelta: float,
    spb: float,
) -> bool:
    maxSpan = 24 if direction == "up" else 22
    if span > maxSpan or nPitches < 3 or nStages < 2:
        return False
    minNarrowRoll = max(0.038, min(0.055, 0.11 * spb))
    minNarrowStep = max(0.015, min(0.022, 0.044 * spb))
    if nStages == 2:
        minWideTwoStage = 0.024 if span >= 14 else minNarrowRoll
        return span > 12 and direction == "up" and tRoll >= minWideTwoStage
    if span <= 12:
        return tRoll >= minNarrowRoll and minDelta >= minNarrowStep
    return tRoll >= minNarrowRoll if direction == "down" else True


def _hasIsolatedHighLeak(
    notes: list[NoteEvent],
    chainStages: list[list[int]],
    stageOnsets: list[float],
) -> bool:
    if len(chainStages) < 2 or len(chainStages[-1]) != 1:
        return False
    topNote = notes[chainStages[-1][0]]
    lowerVels = [int(notes[i].velocity) for st in chainStages[:-1] for i in st]
    lastStep = stageOnsets[-1] - stageOnsets[-2]
    prevStep = (stageOnsets[-2] - stageOnsets[-3]) if len(chainStages) >= 3 else 0.0
    stepGate = max(0.06, 2.0 * max(0.015, prevStep)) if len(chainStages) >= 3 else 0.06
    topDur = max(0.0, float(topNote.offsetSec) - float(topNote.onsetSec))
    return int(topNote.velocity) <= max(lowerVels) - 25 and lastStep >= stepGate and topDur < 0.055


def _passesArpStreamRate(
    medDelta: float,
    barMedIoi: float | None,
    span: int,
    direction: str,
    spb: float,
) -> bool:
    if barMedIoi is None or barMedIoi > min(0.16, 0.30 * spb):
        return True
    if spb < 0.36 and barMedIoi <= 0.12:
        etaMax = 0.42
    elif barMedIoi <= min(0.14, 0.28 * spb):
        etaMax = 0.55
    else:
        etaMax = 0.90 if (span > 12 and direction == "up") else 0.65
    return (medDelta / max(1e-4, barMedIoi)) <= etaMax


def _checkArpTimingAndIsolation(
    stageOnsets: list[float],
    nPitches: int,
    span: int,
    direction: str,
    nextStageOnset: float | None,
    barMedIoi: float | None,
    spb: float,
) -> tuple[bool, float]:
    nStages = len(stageOnsets)
    deltas = [stageOnsets[k + 1] - stageOnsets[k] for k in range(nStages - 1)]
    tRoll = stageOnsets[-1] - stageOnsets[0]
    maxTotal, maxStep = _arpTimeCaps(nPitches, span, spb)
    minRoll = max(0.014, min(0.018, 0.036 * spb))
    if not (minRoll <= tRoll <= maxTotal) or max(deltas) > maxStep:
        return False, 0.0
    if not _passesArpSpanShape(nStages, nPitches, span, direction, tRoll, min(deltas), spb):
        return False, 0.0
    medDelta = float(np.median(deltas))
    if not _passesArpStreamRate(medDelta, barMedIoi, span, direction, spb):
        return False, 0.0
    if nextStageOnset is not None:
        nextGap = nextStageOnset - stageOnsets[-1]
        rollFactor = 0.95 if (span >= 14 and direction == "up") else 1.15
        minIsoGap = max(max(0.08, min(0.13, 0.26 * spb)), rollFactor * tRoll)
        minRatio = 1.6 if span > 12 else 2.2
        if nextGap < minIsoGap or (nextGap / max(0.015, medDelta)) < minRatio:
            return False, 0.0
    return True, tRoll


def _validateArpeggiateCandidate(
    notes: list[NoteEvent],
    chainStages: list[list[int]],
    direction: str,
    nextStageOnset: float | None,
    barMedIoi: float | None,
    sustainSpans: list[tuple[float, float]],
    nxtSamePitch: dict[int, float | None],
    spb: float,
) -> tuple[bool, float, float]:
    allIdxs = [i for st in chainStages for i in st]
    pitches = [int(notes[i].midiPitch) for i in allIdxs]
    if len(pitches) != len(set(pitches)) or len(pitches) < 2:
        return False, 0.0, 0.0
    span = max(pitches) - min(pitches)
    stageOnsets = [min(float(notes[i].onsetSec) for i in st) for st in chainStages]
    if _hasIsolatedHighLeak(notes, chainStages, stageOnsets):
        return False, 0.0, 0.0
    okTime, tRoll = _checkArpTimingAndIsolation(
        stageOnsets, len(pitches), span, direction, nextStageOnset, barMedIoi, spb,
    )
    if not okTime:
        return False, 0.0, 0.0
    effOffs = [_effectiveSoundingOffset(notes[i], sustainSpans, nxtSamePitch.get(i)) for i in allIdxs]
    stageOffs = [
        max(_effectiveSoundingOffset(notes[i], sustainSpans, nxtSamePitch.get(i)) for i in st)
        for st in chainStages
    ]
    minOn = min(stageOnsets)
    maxOn = max(stageOnsets)
    minEffOff = min(effOffs)
    maxEffOff = max(effOffs)
    chordDwell = maxEffOff - minOn
    if span > 12:
        maxStageGap = max(stageOnsets[j + 1] - stageOffs[j] for j in range(len(stageOnsets) - 1))
        okHold = (
            maxStageGap <= min(0.08, max(0.05, 0.13 * spb))
            and chordDwell >= max(0.08, 1.1 * tRoll)
        )
    else:
        okHold = (
            ((minEffOff - maxOn) / max(1e-4, chordDwell)) >= 0.50
            and chordDwell >= max(0.12, 1.8 * tRoll)
        )
    return (True, minOn, maxEffOff) if okHold else (False, 0.0, 0.0)


def _extendMonotonicRoll(
    notes: list[NoteEvent],
    stages: list[list[int]],
    startIdx: int,
    direction: str,
    spb: float,
) -> int:
    endIdx = startIdx
    seenPitches = {int(notes[i].midiPitch) for i in stages[startIdx]}
    t0 = min(float(notes[i].onsetSec) for i in stages[startIdx])
    maxTot = min(0.22, 0.39 * spb)
    maxStep = min(0.14, 0.26 * spb)
    minStep = max(0.014, min(0.018, 0.036 * spb))
    while endIdx + 1 < len(stages) and (endIdx - startIdx + 1) < 6:
        prevPs = [int(notes[i].midiPitch) for i in stages[endIdx]]
        nxtPs = [int(notes[i].midiPitch) for i in stages[endIdx + 1]]
        nxtSet = set(nxtPs)
        isMonotonic = (max(prevPs) < min(nxtPs)) if direction == "up" else (min(prevPs) > max(nxtPs))
        if (seenPitches & nxtSet) or not isMonotonic:
            break
        tNxt = min(float(notes[i].onsetSec) for i in stages[endIdx + 1])
        dt = tNxt - min(float(notes[i].onsetSec) for i in stages[endIdx])
        if not (minStep <= dt <= maxStep) or (tNxt - t0) > maxTot:
            break
        seenPitches |= nxtSet
        endIdx += 1
    return endIdx


def _detectStaffArpeggiates(
    graph: CandidateNoteGraph,
    instId: str,
    idxs: list[int],
    bounds: list[tuple[int, float, float]],
    sustainSpans: list[tuple[float, float]],
    fallbackSpb: float,
    seqStart: int,
    ornamentPriorPath: Path | None,
) -> tuple[list[OrnamentEvent], set[int], int]:
    stages = _clusterNoteIndices(graph.notes, idxs, _ARP_STAGE_GAP_SEC)
    if len(stages) < 2:
        return [], set(), seqStart
    if ornamentPriorPath is not None and len(stages) >= 4:
        stageProbs = predictOrnamentPosteriors(
            graph.notes, stages, graph.beatTimesSec, bounds, fallbackSpb, modelPath=ornamentPriorPath,
        )
    else:
        stageProbs = None
    logPriors = resolveOrnamentLogPriors(ornamentPriorPath) if stageProbs is not None else None
    barMedIoi = _barMedianClusterIoi(graph.notes, stages, bounds)
    nxtSame = _nextSamePitchLookup(graph.notes, idxs)
    out: list[OrnamentEvent] = []
    claimed: set[int] = set()
    arpSeq = seqStart
    k = 0
    while k + 1 < len(stages):
        tStage = min(float(graph.notes[i].onsetSec) for i in stages[k])
        spb = localSpbAt(tStage, graph.beatTimesSec, fallbackSpb)
        matched: tuple[OrnamentEvent, int] | None = None
        for direction in ("up", "down"):
            endK = _extendMonotonicRoll(graph.notes, stages, k, direction, spb)
            if endK <= k:
                continue
            chain = stages[k : endK + 1]
            tNext = min(float(graph.notes[i].onsetSec) for i in stages[endK + 1]) if (endK + 1 < len(stages)) else None
            bNum = _barForTime(tStage, bounds)
            bIoi = barMedIoi.get(bNum)
            ok, minOn, maxEffOff = _validateArpeggiateCandidate(
                graph.notes, chain, direction, tNext, bIoi, sustainSpans, nxtSame, spb,
            )
            if stageProbs is not None:
                biasSum = sum(
                    ornamentStageUnaryBias(stageProbs, s, 2, logClassPriors=logPriors)
                    for s in range(k, endK + 1)
                )
                nnBias = biasSum / float(endK - k + 1)
            else:
                nnBias = 0.0
            if ok and not (bIoi is not None and bIoi <= 0.16 and nnBias <= -0.32):
                memIdxs = tuple(
                    sorted(
                        (i for st in chain for i in st),
                        key=lambda x: (graph.notes[x].onsetSec, graph.notes[x].midiPitch),
                    )
                )
                anchor = _nearestBeatAnchor(
                    minOn, max(float(graph.notes[i].onsetSec) for i in memIdxs), graph.beatTimesSec,
                )
                orn = OrnamentEvent(
                    ornamentId=f"orn_arp_{arpSeq + 1}",
                    ornamentType="arpeggiate",
                    instrumentId=instId,
                    voice=int(graph.notes[memIdxs[0]].voice),
                    startSec=round(minOn, 4),
                    endSec=round(max(minOn + 0.04, maxEffOff), 4),
                    anchorOnsetSec=anchor,
                    memberNoteIndices=memIdxs,
                    memberPitches=tuple(int(graph.notes[i].midiPitch) for i in memIdxs),
                    direction=direction,
                    realizedNoteCount=len(memIdxs),
                    barNumber=bNum,
                )
                matched = (orn, endK)
                break
        if matched is None:
            k += 1
            continue
        arpSeq += 1
        claimed.update(matched[0].memberNoteIndices)
        out.append(matched[0])
        k = matched[1] + 1
    return out, claimed, arpSeq


def _tryBoundedGraceRescue(
    gNote: NoteEvent,
    hNotes: list[NoteEvent],
    stageOnsets: list[float],
    idx: int,
    spb: float,
    gBias: float,
    barMedIoi: float | None = None,
) -> tuple[str, bool, int] | None:
    if gBias < 0.14 or len(hNotes) > 4 or _isInsideUniformFastRun(stageOnsets, idx, spb):
        return None
    gP = int(gNote.midiPitch)
    stepTargets = [int(h.midiPitch) for h in hNotes if 1 <= abs(int(h.midiPitch) - gP) <= 2]
    hOn = min(float(h.onsetSec) for h in hNotes)
    dt = hOn - float(gNote.onsetSec)
    maxDt = min(0.068, 0.145 * spb) if spb < 0.36 else min(0.085, 0.24 * spb)
    if not stepTargets or not (0.014 <= dt <= maxDt):
        return None
    hVel = max(int(h.velocity) for h in hNotes)
    if not (max(24, int(round(0.45 * hVel))) <= int(gNote.velocity) <= hVel + 12):
        return None
    relax = 1.0 - min(0.25, gBias)
    prevIoi = (float(gNote.onsetSec) - stageOnsets[idx - 1]) if idx > 0 else 9.9
    nextIoi = (stageOnsets[idx + 2] - hOn) if (idx + 2 < len(stageOnsets)) else 9.9
    dwell = max(max(float(h.offsetSec) - float(h.onsetSec) for h in hNotes), nextIoi)
    if (hOn - float(gNote.offsetSec)) > min(0.055, 0.095 * spb) or dwell < max(1.8 * dt, 0.24 * relax * spb):
        return None
    minPrev = max(1.8 * dt, min(0.16, 0.34 * spb) * relax)
    minNext = max(1.8 * dt, min(0.15, 0.30 * spb) * relax)
    if prevIoi < minPrev or nextIoi < minNext:
        return None
    if barMedIoi is not None and barMedIoi < min(0.16, 0.32 * spb):
        if prevIoi < min(0.22, 0.44 * spb) or nextIoi < min(0.20, 0.40 * spb):
            return None
    slash = dt <= min(0.065, 0.16 * spb)
    ornType = "acciaccatura" if slash else "appoggiatura"
    return ornType, slash, min(stepTargets, key=lambda hp: abs(hp - gP))


def _detectStaffGraces(
    graph: CandidateNoteGraph,
    instId: str,
    idxs: list[int],
    bounds: list[tuple[int, float, float]],
    firstBarStart: float,
    fallbackSpb: float,
    seqStart: int,
    ornamentPriorPath: Path | None,
) -> tuple[list[OrnamentEvent], set[int], int]:
    stages = _clusterGraceStageIndices(graph.notes, idxs, GRACE_STAGE_GAP_SEC)
    if len(stages) < 2:
        return [], set(), seqStart
    if ornamentPriorPath is not None and len(stages) >= 4:
        stageProbs = predictOrnamentPosteriors(
            graph.notes, stages, graph.beatTimesSec, bounds, fallbackSpb, modelPath=ornamentPriorPath,
        )
    else:
        stageProbs = None
    logPriors = resolveOrnamentLogPriors(ornamentPriorPath) if stageProbs is not None else None
    barMedIoi = _barMedianClusterIoi(graph.notes, stages, bounds)
    stageOnsets = [min(float(graph.notes[i].onsetSec) for i in st) for st in stages]
    barStageCount: dict[int, int] = {}
    for tOn in stageOnsets:
        bn = _barForTime(tOn, bounds)
        barStageCount[bn] = barStageCount.get(bn, 0) + 1
    barGraceCount: dict[int, int] = {}
    out: list[OrnamentEvent] = []
    claimed: set[int] = set()
    gSeq = seqStart
    k = 0
    while k + 1 < len(stages):
        if len(stages[k]) != 1 or stageOnsets[k + 1] <= firstBarStart + 0.08:
            k += 1
            continue
        gIdx = stages[k][0]
        hNotes = [graph.notes[i] for i in stages[k + 1]]
        hOn = stageOnsets[k + 1]
        bNum = _barForTime(hOn, bounds)
        spb = localSpbAt(hOn, graph.beatTimesSec, fallbackSpb)
        totBar = barStageCount.get(bNum, 0)
        tooManyGraces = totBar >= 5 and (barGraceCount.get(bNum, 0) + 1) / float(totBar) > 0.30
        if isRegularMetronomicRun(stageOnsets, k, spb) or tooManyGraces:
            k += 1
            continue
        gBias = ornamentStageUnaryBias(stageProbs, k, 1, logClassPriors=logPriors)
        res = _matchDtAcciaccatura(graph.notes[gIdx], hNotes, stageOnsets, k, spb, barMedIoi.get(bNum))
        if res is not None and abs(res[2] - int(graph.notes[gIdx].midiPitch)) <= 2 and gBias <= -0.32:
            res = None
        if res is None:
            res = _tryBoundedGraceRescue(
                graph.notes[gIdx], hNotes, stageOnsets, k, spb, gBias, barMedIoi=barMedIoi.get(bNum),
            )
        if res is None:
            k += 1
            continue
        gSeq += 1
        claimed.add(gIdx)
        barGraceCount[bNum] = barGraceCount.get(bNum, 0) + 1
        gNote = graph.notes[gIdx]
        out.append(
            OrnamentEvent(
                ornamentId=f"orn_grc_{gSeq}",
                ornamentType=res[0],
                instrumentId=instId,
                voice=int(gNote.voice),
                startSec=round(float(gNote.onsetSec), 4),
                endSec=round(max(float(gNote.onsetSec) + 0.02, hOn), 4),
                anchorOnsetSec=round(hOn, 4),
                memberNoteIndices=(gIdx,),
                memberPitches=(int(gNote.midiPitch),),
                slash=res[1],
                auxPitch=res[2],
                realizedNoteCount=1,
                barNumber=bNum,
            )
        )
        k += 2
    return out, claimed, gSeq


def _detectStaffMelodicOrnaments(
    graph: CandidateNoteGraph,
    instId: str,
    idxs: list[int],
    bounds: list[tuple[int, float, float]],
    fallbackSpb: float,
    seqStart: int,
    ornamentPriorPath: Path | None,
) -> tuple[list[OrnamentEvent], set[int], int]:
    """Detect realized trills, mordents, turns, and tremolos gated by musical geometry + E-H4 v2 class 4/5."""
    stages = _clusterGraceStageIndices(graph.notes, idxs, GRACE_STAGE_GAP_SEC)
    if len(stages) < 3:
        return [], set(), seqStart
    stageProbs = (
        predictOrnamentPosteriors(
            graph.notes, stages, graph.beatTimesSec, bounds, fallbackSpb, modelPath=ornamentPriorPath,
        )
        if (ornamentPriorPath is not None and len(stages) >= 4)
        else None
    )
    logPriors = resolveOrnamentLogPriors(ornamentPriorPath) if stageProbs is not None else None
    onsets = [min(float(graph.notes[i].onsetSec) for i in st) for st in stages]
    out: list[OrnamentEvent] = []
    claimed: set[int] = set()
    seq = seqStart
    k = 0
    nSt = len(stages)
    while k + 2 < nSt:
        if len(stages[k]) != 1:
            k += 1
            continue
        spb = localSpbAt(onsets[k], graph.beatTimesSec, fallbackSpb)
        p0 = int(graph.notes[stages[k][0]].midiPitch)
        maxOscStep = min(0.095, 0.22 * spb)

        # 1. Trill (`trill`): >=4 alternating semitone/whole-tone single-note stages (never collapses wide leaps)
        if k + 3 < nSt and len(stages[k + 1]) == 1:
            p1 = int(graph.notes[stages[k + 1][0]].midiPitch)
            iv = abs(p1 - p0)
            if 1 <= iv <= 2 and (onsets[k + 1] - onsets[k]) <= maxOscStep:
                endK = k + 1
                while endK + 1 < nSt and len(stages[endK + 1]) == 1:
                    expectedP = p0 if ((endK + 1 - k) % 2 == 0) else p1
                    dt = onsets[endK + 1] - onsets[endK]
                    if int(graph.notes[stages[endK + 1][0]].midiPitch) != expectedP or dt > maxOscStep:
                        break
                    endK += 1
                runLen = endK - k + 1
                trillBias = (
                    float(np.mean([ornamentStageUnaryBias(stageProbs, s, 4, logClassPriors=logPriors) for s in range(k, endK + 1)]))
                    if (stageProbs is not None and stageProbs.shape[1] >= 5)
                    else 0.0
                )
                minStages = 4 if trillBias >= 0.12 else 5
                if runLen >= minStages and trillBias > -0.35:
                    memIdxs = tuple(stages[s][0] for s in range(k, endK + 1))
                    t0 = float(graph.notes[memIdxs[0]].onsetSec)
                    t1 = max(float(graph.notes[i].offsetSec) for i in memIdxs)
                    seq += 1
                    out.append(OrnamentEvent(
                        ornamentId=f"orn_osc_{seq}",
                        ornamentType="trill",
                        instrumentId=instId,
                        voice=int(graph.notes[memIdxs[0]].voice),
                        startSec=round(t0, 4),
                        endSec=round(max(t0 + 0.05, t1), 4),
                        anchorOnsetSec=round(t0, 4),
                        memberNoteIndices=memIdxs,
                        memberPitches=tuple(int(graph.notes[i].midiPitch) for i in memIdxs),
                        auxPitch=min(p0, p1),
                        realizedNoteCount=len(memIdxs),
                        barNumber=_barForTime(t0, bounds),
                    ))
                    claimed.update(memIdxs)
                    k = endK + 1
                    continue

        # 2. Single-pitch rapid tremolo (`tremolo_single`): >=6 ultra-rapid same-pitch attacks
        if k + 5 < nSt and all(len(stages[k + j]) == 1 and int(graph.notes[stages[k + j][0]].midiPitch) == p0 for j in range(6)):
            endK = k
            maxSingleDt = min(0.080, 0.18 * spb)
            while endK + 1 < nSt and len(stages[endK + 1]) == 1 and int(graph.notes[stages[endK + 1][0]].midiPitch) == p0 and (onsets[endK + 1] - onsets[endK]) <= maxSingleDt:
                endK += 1
            if (endK - k + 1) >= 6:
                memIdxs = tuple(stages[s][0] for s in range(k, endK + 1))
                t0 = float(graph.notes[memIdxs[0]].onsetSec)
                t1 = max(float(graph.notes[i].offsetSec) for i in memIdxs)
                seq += 1
                out.append(OrnamentEvent(
                    ornamentId=f"orn_trm_{seq}",
                    ornamentType="tremolo_single",
                    instrumentId=instId,
                    voice=int(graph.notes[memIdxs[0]].voice),
                    startSec=round(t0, 4),
                    endSec=round(max(t0 + 0.05, t1), 4),
                    anchorOnsetSec=round(t0, 4),
                    memberNoteIndices=memIdxs,
                    memberPitches=(p0,) * len(memIdxs),
                    auxPitch=p0,
                    realizedNoteCount=len(memIdxs),
                    barNumber=_barForTime(t0, bounds),
                ))
                claimed.update(memIdxs)
                k = endK + 1
                continue

        # 3. Turn (`turn` / `inverted_turn`) and Mordent (`mordent` / `inverted_mordent`) gated by E-H4 class 5
        maxQuick = min(0.082, 0.18 * spb)
        mordBias = (
            ornamentStageUnaryBias(stageProbs, k, 5, logClassPriors=logPriors)
            if (stageProbs is not None and stageProbs.shape[1] >= 6)
            else 0.0
        )
        if mordBias >= 0.05 and not isRegularMetronomicRun(onsets, k, spb):
            if k + 3 < nSt and all(len(stages[k + j]) == 1 for j in range(4)):
                ps4 = [int(graph.notes[stages[k + j][0]].midiPitch) for j in range(4)]
                dts3 = [onsets[k + j + 1] - onsets[k + j] for j in range(3)]
                nxtGap4 = (onsets[k + 4] - onsets[k + 3]) if (k + 4 < nSt) else 9.9
                dHold4 = max(float(graph.notes[stages[k + 3][0]].offsetSec) - onsets[k + 3], nxtGap4)
                isStdTurn = ps4[1] == ps4[3] and 1 <= (ps4[0] - ps4[1]) <= 2 and 1 <= (ps4[1] - ps4[2]) <= 2
                isInvTurn = ps4[1] == ps4[3] and 1 <= (ps4[1] - ps4[0]) <= 2 and 1 <= (ps4[2] - ps4[1]) <= 2
                if (isStdTurn or isInvTurn) and max(dts3) <= maxQuick and dHold4 >= max(2.2 * max(dts3), 0.22 * spb):
                    memIdxs = tuple(stages[k + j][0] for j in range(4))
                    t0 = onsets[k]
                    t1 = max(float(graph.notes[i].offsetSec) for i in memIdxs)
                    seq += 1
                    out.append(OrnamentEvent(
                        ornamentId=f"orn_trn_{seq}",
                        ornamentType="turn" if isStdTurn else "inverted_turn",
                        instrumentId=instId,
                        voice=int(graph.notes[memIdxs[0]].voice),
                        startSec=round(t0, 4),
                        endSec=round(max(t0 + 0.05, t1), 4),
                        anchorOnsetSec=round(t0, 4),
                        memberNoteIndices=memIdxs,
                        memberPitches=tuple(ps4),
                        auxPitch=ps4[3],
                        realizedNoteCount=4,
                        barNumber=_barForTime(t0, bounds),
                    ))
                    claimed.update(memIdxs)
                    k += 4
                    continue
            if all(len(stages[k + j]) == 1 for j in range(3)):
                ps3 = [int(graph.notes[stages[k + j][0]].midiPitch) for j in range(3)]
                dt1, dt2 = onsets[k + 1] - onsets[k], onsets[k + 2] - onsets[k + 1]
                nxtGap3 = (onsets[k + 3] - onsets[k + 2]) if (k + 3 < nSt) else 9.9
                dHold3 = max(float(graph.notes[stages[k + 2][0]].offsetSec) - onsets[k + 2], nxtGap3)
                if ps3[0] == ps3[2] and 1 <= abs(ps3[1] - ps3[0]) <= 2 and max(dt1, dt2) <= maxQuick and dHold3 >= max(2.2 * max(dt1, dt2), 0.22 * spb):
                    memIdxs = tuple(stages[k + j][0] for j in range(3))
                    t0 = onsets[k]
                    t1 = max(float(graph.notes[i].offsetSec) for i in memIdxs)
                    seq += 1
                    out.append(OrnamentEvent(
                        ornamentId=f"orn_mrd_{seq}",
                        ornamentType="inverted_mordent" if ps3[1] > ps3[0] else "mordent",
                        instrumentId=instId,
                        voice=int(graph.notes[memIdxs[0]].voice),
                        startSec=round(t0, 4),
                        endSec=round(max(t0 + 0.05, t1), 4),
                        anchorOnsetSec=round(t0, 4),
                        memberNoteIndices=memIdxs,
                        memberPitches=tuple(ps3),
                        auxPitch=ps3[0],
                        realizedNoteCount=3,
                        barNumber=_barForTime(t0, bounds),
                    ))
                    claimed.update(memIdxs)
                    k += 3
                    continue
        k += 1
    return out, claimed, seq


def promoteHigherOrderOrnaments(
    graph: CandidateNoteGraph,
    *,
    barBounds: list[tuple[int, float, float]] | None = None,
    ornamentPriorPath: Path | None = DEFAULT_ORNAMENT_PRIOR_MODEL_PATH,
    preset: InstrumentationPreset | None = None,
    styleCadenzaBias: float = 0.0,
) -> tuple[CandidateNoteGraph, list[OrnamentEvent]]:
    """Higher-Order Ornament Promoter (`localSpb`-scaled arpeggiate, grace, cadenza; 0 onsetSec mutation)."""
    if not graph.notes:
        return graph, []
    physicsByInst = resolvePresetPhysics(preset)
    bounds = _resolveBarBounds(graph, barBounds)
    sustainSpans = _sustainSpans(graph)
    cadOrns, cadClaimed = _detectCadenzaBars(
        graph,
        bounds,
        physicsByInst=physicsByInst,
        ornamentPriorPath=ornamentPriorPath,
        styleCadenzaBias=styleCadenzaBias,
    )
    fallbackSpb = 60.0 / max(20.0, float(graph.tempoBpm))
    byStaffArp: dict[str, list[int]] = {}
    for idx, n in enumerate(graph.notes):
        if idx in cadClaimed:
            continue
        prof = physicsByInst.get(n.instrumentId)
        if prof is not None and not prof.allowArpeggiate:
            continue
        byStaffArp.setdefault(n.instrumentId, []).append(idx)
    arpOrns: list[OrnamentEvent] = []
    arpClaimed: set[int] = set()
    arpSeq = 0
    for instId, idxs in byStaffArp.items():
        stOrns, stClaimed, arpSeq = _detectStaffArpeggiates(
            graph, instId, idxs, bounds, sustainSpans, fallbackSpb, arpSeq, ornamentPriorPath,
        )
        arpOrns.extend(stOrns)
        arpClaimed.update(stClaimed)
    byStaffMel: dict[str, list[int]] = {}
    for idx, n in enumerate(graph.notes):
        if idx in cadClaimed or idx in arpClaimed:
            continue
        prof = physicsByInst.get(n.instrumentId)
        if prof is not None and prof.isUnpitched:
            continue
        byStaffMel.setdefault(n.instrumentId, []).append(idx)
    melOrns: list[OrnamentEvent] = []
    melClaimed: set[int] = set()
    melSeq = 0
    for instId, idxs in byStaffMel.items():
        stOrns, stClaimed, melSeq = _detectStaffMelodicOrnaments(
            graph, instId, idxs, bounds, fallbackSpb, melSeq, ornamentPriorPath,
        )
        melOrns.extend(stOrns)
        melClaimed.update(stClaimed)
    byStaffGrc: dict[str, list[int]] = {
        instId: [i for i in idxs if i not in melClaimed] for instId, idxs in byStaffMel.items()
    }
    grcOrns, grcClaimed, gSeq = _detectIsolatedFlourishes(graph, byStaffGrc, bounds, fallbackSpb, 0)
    firstBarStart = bounds[0][1] if bounds else 0.0
    for instId, idxs in byStaffGrc.items():
        remaining = [i for i in idxs if i not in grcClaimed]
        stOrns, stClaimed, gSeq = _detectStaffGraces(
            graph, instId, remaining, bounds, firstBarStart, fallbackSpb, gSeq, ornamentPriorPath,
        )
        grcOrns.extend(stOrns)
        grcClaimed.update(stClaimed)
    allOrns = sorted(cadOrns + arpOrns + melOrns + grcOrns, key=lambda o: (o.startSec, o.instrumentId, o.ornamentId))
    idxToOrnId = {mIdx: orn.ornamentId for orn in allOrns for mIdx in orn.memberNoteIndices}
    updatedNotes = [
        n.model_copy(update={"ornamentId": idxToOrnId[i]}) if i in idxToOrnId else n
        for i, n in enumerate(graph.notes)
    ]
    updatedGraph = graph.model_copy(
        update={
            "notes": updatedNotes,
            "ornaments": allOrns,
        }
    )
    return updatedGraph, allOrns
