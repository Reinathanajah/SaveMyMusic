from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from engine.conductor.BeamingRules import BeamableToken, computeMeasureBeams
from engine.export.DurationDecomposer import (
    MUSESCORE_FERMATA_STRETCH,
    _VALID_DYNAMICS,
    _MeasureEvent,
    _computeTupletMarks,
    _decomposeWithMidpoint,
    computeTokenEffectiveTempo,
)
from engine.export.NoteXMLBuilder import (
    _appendDynamicDirection,
    _appendNoteElement,
    _appendOctaveShiftDirection,
    _appendPedalDirection,
    _appendTempoChangeDirection,
    _appendTempoWordDirection,
    _appendWedgeDirection,
)
from engine.Schema import TempoChangeEvent


_PEDAL_PAIR_REDUCE: dict[tuple[str, str], str | None] = {
    ("start", "stop"): None,
    ("change", "stop"): "stop",
    ("stop", "start"): "change",
    ("start", "change"): "start",
    ("change", "change"): "change",
    ("start", "start"): "start",
    ("stop", "stop"): "stop",
    ("stop", "change"): "change",
    ("change", "start"): "change",
}


def _reducePedalActionsAtDiv(actions: list[str]) -> list[str]:
    """Atomically collapse multiple pedal actions at the same `posDiv` (0 stacked `| ^` marks)."""
    cur: str | None = None
    for act in actions:
        if cur is None:
            cur = act
        else:
            cur = _PEDAL_PAIR_REDUCE.get((cur, act), act)
    return [cur] if cur is not None else []


def _findSlurAttackChunkIdx(plan: list[tuple], lastIdx: int) -> int:
    atkIdx = lastIdx
    leadPitch = plan[lastIdx][10][0][0]
    while atkIdx > 0 and not plan[atkIdx - 1][0] and plan[atkIdx][10][0][2]:
        prevSpecs = plan[atkIdx - 1][10]
        if not prevSpecs or prevSpecs[0][0] != leadPitch:
            break
        atkIdx -= 1
    return atkIdx


def _closeOpenSlurBeforeRest(ctx: _MeasureEmitContext, plan: list[tuple]) -> None:
    """R10 hard rest-barrier & EOF slur closer: close on last pitched note or cancel 1-note orphan start."""
    if ctx.slurState is None or not ctx.slurState[0]:
        return
    lastIdx = next((k for k in range(len(plan) - 1, -1, -1) if not plan[k][0] and plan[k][10]), -1)
    if lastIdx >= 0:
        atkIdx = _findSlurAttackChunkIdx(plan, lastIdx)
        atkSpec = plan[atkIdx][10][0]
        if atkSpec[5] and not atkSpec[6]:
            plan[atkIdx][10][0] = (*atkSpec[:5], False, atkSpec[6], *atkSpec[7:])
        else:
            endSpec = plan[lastIdx][10][0]
            plan[lastIdx][10][0] = (*endSpec[:6], True, *endSpec[7:])
    ctx.slurState[0] = False


@dataclass
class _MeasureEmitContext:
    measureEl: ET.Element
    measureDivs: int
    voice: int
    timeSigNum: int
    timeSigDen: int
    divisions: int
    staffNum: int | None
    keyFifths: int
    keyMode: str
    emitDynamics: bool
    slurNumber: int
    emitNoteVelocity: bool
    fermataEnd: bool
    tempoChangeEvent: TempoChangeEvent | None
    fallbackMeasureBpm: float
    fermataStretch: float
    dynState: list[str | None] | None
    slurState: list[bool] | None
    activeWedgeState: list[bool] | None
    lastSoundTempo: list[float | None] | None
    lastPlaybackDyn: list[str | None] | None
    pEvts: dict[int, list[str]]
    oEvts: dict[int, list[str]]
    uEvts: dict[int, list[str]]
    tEvts: dict[int, float]
    hdEvts: dict[int, str]
    wStarts: dict[int, tuple[str, bool]]
    wStops: dict[int, bool]
    closeSlurAtMeasureEnd: bool = False
    usedPDivs: set[int] = field(default_factory=set)
    usedODivs: set[int] = field(default_factory=set)
    usedUDivs: set[int] = field(default_factory=set)
    usedHdDivs: set[int] = field(default_factory=set)
    usedWedgeStarts: set[int] = field(default_factory=set)
    usedWedgeStops: set[int] = field(default_factory=set)

    def emitTokenTempo(self, tokIdxCur: int, posDiv: int, durDivs: int, isFerm: bool) -> None:
        if tokIdxCur == 0 and self.tempoChangeEvent is not None:
            effBpm = (
                computeTokenEffectiveTempo(
                    posDiv, durDivs, self.tEvts, self.divisions,
                    float(self.tempoChangeEvent.tempoBpm), isFerm, self.fermataStretch,
                )
                if self.tEvts
                else float(self.tempoChangeEvent.tempoBpm)
            )
            _appendTempoChangeDirection(
                self.measureEl, float(self.tempoChangeEvent.tempoBpm),
                label=self.tempoChangeEvent.label, staffNum=self.staffNum, playbackTempoBpm=effBpm,
            )
            if self.lastSoundTempo is not None:
                self.lastSoundTempo[0] = None if isFerm else effBpm
            return
        if not self.tEvts:
            return
        effBpm = computeTokenEffectiveTempo(
            posDiv, durDivs, self.tEvts, self.divisions, self.fallbackMeasureBpm, isFerm, self.fermataStretch
        )
        prevBpm = self.lastSoundTempo[0] if self.lastSoundTempo is not None else None
        if prevBpm is None or isFerm or abs(effBpm - prevBpm) >= 0.20:
            ET.SubElement(self.measureEl, "sound", tempo=f"{effBpm:.2f}")
            if self.lastSoundTempo is not None:
                self.lastSoundTempo[0] = None if isFerm else effBpm

    def emitInlineDirectionsUpTo(self, posDiv: int) -> None:
        for d in sorted(self.oEvts):
            if d <= posDiv and d not in self.usedODivs:
                for act in self.oEvts[d]:
                    _appendOctaveShiftDirection(self.measureEl, act, staffNum=self.staffNum)
                self.usedODivs.add(d)
        pendingPeds: list[str] = []
        for d in sorted(self.pEvts):
            if d <= posDiv and d not in self.usedPDivs:
                pendingPeds.extend(self.pEvts[d])
                self.usedPDivs.add(d)
        for pAct in _reducePedalActionsAtDiv(pendingPeds):
            _appendPedalDirection(self.measureEl, pAct, staffNum=self.staffNum)
        for d in sorted(self.uEvts):
            if d <= posDiv and d not in self.usedUDivs:
                for uTxt in self.uEvts[d]:
                    _appendTempoWordDirection(self.measureEl, uTxt, staffNum=self.staffNum, placement="below")
                self.usedUDivs.add(d)

    def collectWedgesUpTo(self, posDiv: int, collectStarts: bool = True) -> tuple[list[tuple[str, bool]], list[bool]]:
        startsNow: list[tuple[str, bool]] = []
        if collectStarts:
            for wDiv in sorted(self.wStarts):
                if wDiv <= posDiv and wDiv not in self.usedWedgeStarts:
                    startsNow.append(self.wStarts[wDiv])
                    self.usedWedgeStarts.add(wDiv)
        stopsNow: list[bool] = []
        for sDiv in sorted(self.wStops):
            if sDiv <= posDiv and sDiv not in self.usedWedgeStops:
                stopsNow.append(self.wStops[sDiv])
                self.usedWedgeStops.add(sDiv)
        return startsNow, stopsNow

    def emitWedgeStops(self, stops: list[bool]) -> None:
        for stopHid in stops:
            _appendWedgeDirection(self.measureEl, "stop", staffNum=self.staffNum, hidden=stopHid)
            if self.activeWedgeState is not None:
                self.activeWedgeState[0] = False

    def emitWedgeStarts(self, starts: list[tuple[str, bool]], skipIfActive: bool = True) -> None:
        for wt, wHid in starts:
            if skipIfActive and self.activeWedgeState is not None and self.activeWedgeState[0]:
                continue
            _appendWedgeDirection(self.measureEl, wt, staffNum=self.staffNum, hidden=wHid)
            if self.activeWedgeState is not None:
                self.activeWedgeState[0] = True


def _emitEmptyVoiceMeasure(ctx: _MeasureEmitContext) -> None:
    if ctx.slurState is not None and ctx.slurState[0]:
        ctx.slurState[0] = False
    ctx.emitTokenTempo(0, 0, ctx.measureDivs, isFerm=False)
    ctx.emitInlineDirectionsUpTo(0)
    ctx.emitWedgeStops([ctx.wStops[d] for d in sorted(ctx.wStops) if d <= 0])
    ctx.emitWedgeStarts([ctx.wStarts[d] for d in sorted(ctx.wStarts)], skipIfActive=False)
    _appendNoteElement(ctx.measureEl, None, ctx.measureDivs, "whole", 0, ctx.voice, staffNum=ctx.staffNum, measureRest=True)
    ctx.emitInlineDirectionsUpTo(ctx.measureDivs + 1)
    ctx.emitWedgeStops([ctx.wStops[d] for d in sorted(ctx.wStops) if d > 0])


def _appendRestGap(
    ctx: _MeasureEmitContext,
    cursor: int,
    gapDivs: int,
    collectStarts: bool,
    emittedTokens: list[BeamableToken],
    plan: list[tuple],
) -> int:
    _closeOpenSlurBeforeRest(ctx, plan)
    for d, nt, dots, isTrip, tNorm in _decomposeWithMidpoint(
        cursor, gapDivs, ctx.measureDivs, ctx.timeSigNum, ctx.timeSigDen, isRest=True
    ):
        rPreW, rPreStops = ctx.collectWedgesUpTo(cursor, collectStarts=collectStarts)
        emittedTokens.append(BeamableToken(cursor, d, nt, isRest=True))
        plan.append((True, cursor, d, nt, dots, isTrip, tNorm, None, rPreW, rPreStops, []))
        cursor += d
    return cursor


def _resolveLeadDynAndSlur(ctx: _MeasureEmitContext, lead: _MeasureEvent) -> tuple[str | None, bool, bool]:
    if lead[8]:
        return None, False, False
    emitDyn: str | None = None
    if ctx.emitDynamics and ctx.dynState is not None and not lead[3] and lead[5] in _VALID_DYNAMICS and ctx.dynState[0] != lead[5]:
        emitDyn = lead[5]
        ctx.dynState[0] = lead[5]
    slurStart = slurStop = False
    if ctx.slurState is not None and not lead[3]:
        if lead[6] == "legato" and not ctx.slurState[0]:
            slurStart, ctx.slurState[0] = True, True
        elif lead[6] != "legato" and ctx.slurState[0]:
            slurStop, ctx.slurState[0] = True, False
    return emitDyn, slurStart, slurStop


def _buildChunkChordSpecs(
    chordGroup: list[_MeasureEvent],
    cIdx: int,
    nChunks: int,
    emitNoteVelocity: bool,
    slurStartFlag: bool,
    slurStopFlag: bool,
) -> list[tuple]:
    specs: list[tuple] = []
    for nIdx, (_, _, cPitch, cTStop, cTStart, _, cArt, cVel, cRed) in enumerate(chordGroup):
        tsStop = (cIdx == 0 and cTStop) or (cIdx > 0)
        tsStart = (cIdx < nChunks - 1) or (cIdx == nChunks - 1 and cTStart)
        dynPct = (
            round(max(24.0, min(142.0, (float(cVel) / 90.0) * 100.0)), 1)
            if (emitNoteVelocity and cIdx == 0 and not tsStop)
            else None
        )
        specs.append(
            (
                cPitch, tsStart, tsStop, nIdx > 0, cArt if cIdx == 0 else "none",
                slurStartFlag and cIdx == 0 and nIdx == 0,
                slurStopFlag and cIdx == 0 and nIdx == 0,
                dynPct, bool(cRed),
            )
        )
    return specs


def _collectSimultaneousChordGroup(
    events: list[_MeasureEvent],
    idx: int,
    cursor: int,
    s: int,
    measureDivs: int,
) -> tuple[list[_MeasureEvent], int]:
    j = idx + 1
    byPitch: dict[int, _MeasureEvent] = {events[idx][2]: events[idx]}
    while j < len(events) and max(cursor, min(measureDivs, events[j][0])) == s:
        ev = events[j]
        if ev[2] not in byPitch or ev[1] > byPitch[ev[2]][1]:
            byPitch[ev[2]] = ev
        j += 1
    return sorted(byPitch.values(), key=lambda x: (bool(x[8]), -x[2])), j


def _buildVoicePlan(
    ctx: _MeasureEmitContext,
    events: list[_MeasureEvent],
) -> tuple[list[BeamableToken], list[tuple]]:
    events.sort(key=lambda e: (e[0], bool(e[8]), -e[2]))
    emittedTokens: list[BeamableToken] = []
    plan: list[tuple] = []
    cursor, idx, seenUntied = 0, 0, False

    while idx < len(events) and cursor < ctx.measureDivs:
        s = max(cursor, min(ctx.measureDivs, events[idx][0]))
        if s >= ctx.measureDivs:
            break
        if s > cursor:
            cursor = _appendRestGap(ctx, cursor, s - cursor, seenUntied, emittedTokens, plan)

        chordGroup, j = _collectSimultaneousChordGroup(events, idx, cursor, s, ctx.measureDivs)
        nextStart = max(cursor, min(ctx.measureDivs, events[j][0])) if j < len(events) else ctx.measureDivs
        endSlot = min(ctx.measureDivs, nextStart, max(c[1] for c in chordGroup))
        dur = min(ctx.measureDivs - cursor, max(3, endSlot - cursor))
        if dur < 3:
            idx = j
            continue

        lead = chordGroup[0]
        emitDyn, slStart, slStop = _resolveLeadDynAndSlur(ctx, lead)
        if not lead[3]:
            seenUntied = True
        chunks = _decomposeWithMidpoint(cursor, dur, ctx.measureDivs, ctx.timeSigNum, ctx.timeSigDen, isRest=False)
        for cIdx, (cDivs, cType, cDots, isTrip, tNorm) in enumerate(chunks):
            preW, preStops = ctx.collectWedgesUpTo(cursor, collectStarts=seenUntied) if cIdx == 0 else ([], [])
            specs = _buildChunkChordSpecs(chordGroup, cIdx, len(chunks), ctx.emitNoteVelocity, slStart, slStop)
            emittedTokens.append(BeamableToken(cursor, cDivs, cType, isRest=False))
            plan.append((False, cursor, cDivs, cType, cDots, isTrip, tNorm, emitDyn if cIdx == 0 else None, preW, preStops, specs))
            cursor += cDivs
        idx = j

    if cursor < ctx.measureDivs:
        _appendRestGap(ctx, cursor, ctx.measureDivs - cursor, True, emittedTokens, plan)
    if ctx.closeSlurAtMeasureEnd:
        _closeOpenSlurBeforeRest(ctx, plan)
    return emittedTokens, plan


def _popHiddenDynUpTo(ctx: _MeasureEmitContext, tokPosDiv: int) -> str | None:
    targetHd: str | None = None
    for dHd in sorted(ctx.hdEvts):
        if dHd <= tokPosDiv and dHd not in ctx.usedHdDivs:
            if ctx.hdEvts[dHd]:
                targetHd = ctx.hdEvts[dHd]
            ctx.usedHdDivs.add(dHd)
    return targetHd


def _latestHiddenDyn(hdEvts: dict[int, str], tokPosDiv: int) -> str | None:
    bestDiv: int | None = None
    bestVal: str | None = None
    for dHd, val in hdEvts.items():
        if dHd <= tokPosDiv and val and (bestDiv is None or dHd > bestDiv):
            bestDiv, bestVal = dHd, val
    return bestVal


def _maybeEmitHiddenPlaybackDyn(
    ctx: _MeasureEmitContext,
    tokPosDiv: int,
    emitDyn: str | None,
    wedgeJustStopped: bool,
) -> None:
    if not ctx.hdEvts or ctx.lastPlaybackDyn is None:
        return
    targetHd = _popHiddenDynUpTo(ctx, tokPosDiv)
    if targetHd is None and (emitDyn is not None or wedgeJustStopped):
        targetHd = _latestHiddenDyn(ctx.hdEvts, tokPosDiv)
    if targetHd is None:
        return
    if ctx.activeWedgeState is not None and ctx.activeWedgeState[0]:
        return
    needsEmit = targetHd != ctx.lastPlaybackDyn[0]
    if not needsEmit and wedgeJustStopped:
        needsEmit = emitDyn != targetHd
    if needsEmit:
        _appendDynamicDirection(ctx.measureEl, targetHd, staffNum=ctx.staffNum, hidden=True)
        ctx.lastPlaybackDyn[0] = targetHd


def _neighborNotePitches(plan: list[tuple], tokIdx: int) -> tuple[list[int], list[int]]:
    prevP = next(([cs[0] for cs in plan[i][10]] for i in range(tokIdx - 1, -1, -1) if not plan[i][0] and plan[i][10]), [])
    nextP = next(([cs[0] for cs in plan[i][10]] for i in range(tokIdx + 1, len(plan)) if not plan[i][0] and plan[i][10]), [])
    return prevP, nextP


def _passingToneMelodicDir(cPitch: int, isChord: bool, nChord: int, prevP: list[int], nextP: list[int]) -> int:
    if isChord or nChord > 2:
        return 0
    if (cPitch - 1) in prevP and (cPitch + 1) in nextP:
        return 1
    if (cPitch + 1) in prevP and (cPitch - 1) in nextP:
        return -1
    return 0


def _emitPlannedToken(
    ctx: _MeasureEmitContext,
    plan: list[tuple],
    tokIdx: int,
    beamMap: list[list[tuple[int, str]]],
    tupletMarks: list[str | None],
    tupletNormTypes: list[str | None],
    tupletRatios: list[tuple[int, int]],
    lastNoteTokIdx: int,
) -> None:
    isRest, tokPosDiv, cDivs, cType, cDots, isTrip, _, emitDyn, preWedges, preWStops, chordSpecs = plan[tokIdx]
    isFermTok = (not isRest) and ctx.fermataEnd and (tokIdx == lastNoteTokIdx)
    ctx.emitTokenTempo(tokIdx, tokPosDiv, cDivs, isFerm=isFermTok)
    ctx.emitInlineDirectionsUpTo(tokPosDiv)
    ctx.emitWedgeStops(preWStops)
    if emitDyn is not None:
        _appendDynamicDirection(ctx.measureEl, emitDyn, staffNum=ctx.staffNum)
        if ctx.lastPlaybackDyn is not None:
            ctx.lastPlaybackDyn[0] = emitDyn
    _maybeEmitHiddenPlaybackDyn(ctx, tokPosDiv, emitDyn, bool(preWStops))
    ctx.emitWedgeStarts(preWedges, skipIfActive=True)

    tMark, tNorm = tupletMarks[tokIdx], tupletNormTypes[tokIdx]
    tAct, tNor = tupletRatios[tokIdx]
    if isRest:
        _appendNoteElement(
            ctx.measureEl, None, cDivs, cType, cDots, ctx.voice,
            isTriplet=isTrip, tripletNormalType=tNorm, tupletMark=tMark,
            tupletActual=tAct, tupletNormal=tNor, staffNum=ctx.staffNum,
        )
        return

    tokBeams = beamMap[tokIdx]
    prevP, nextP = _neighborNotePitches(plan, tokIdx)
    for cPitch, tsStart, tsStop, isChord, cArt, slStart, slStop, dynPct, isRed in chordSpecs:
        mDir = _passingToneMelodicDir(cPitch, isChord, len(chordSpecs), prevP, nextP)
        _appendNoteElement(
            ctx.measureEl, cPitch, cDivs, cType, cDots, ctx.voice,
            tieStart=tsStart, tieStop=tsStop, chord=isChord, articulation=cArt,
            slurStart=slStart, slurStop=slStop, slurNumber=ctx.slurNumber,
            isTriplet=isTrip, tripletNormalType=tNorm, tupletMark=tMark if not isChord else None,
            tupletActual=tAct, tupletNormal=tNor, fermata=isFermTok and not isChord,
            beams=tokBeams if not isChord else None, staffNum=ctx.staffNum,
            keyFifths=ctx.keyFifths, keyMode=ctx.keyMode, playbackDynamicsPct=dynPct, melodicDir=mDir,
            isAdvisoryRedNote=isRed,
        )


def _emitVoiceMeasure(
    measureEl: ET.Element,
    events: list[_MeasureEvent],
    measureDivs: int,
    voice: int,
    timeSigNum: int = 4,
    timeSigDen: int = 4,
    divisions: int = 24,
    dynState: list[str | None] | None = None,
    slurState: list[bool] | None = None,
    wedgeStarts: dict[int, tuple[str, bool]] | None = None,
    wedgeStops: dict[int, bool] | None = None,
    activeWedgeState: list[bool] | None = None,
    pedalEvents: dict[int, list[str]] | None = None,
    octaveEvents: dict[int, list[str]] | None = None,
    unaCordaEvents: dict[int, list[str]] | None = None,
    fermataEnd: bool = False,
    staffNum: int | None = None,
    keyFifths: int = 0,
    keyMode: str = "major",
    emitDynamics: bool = True,
    slurNumber: int = 1,
    hiddenBeatTempos: dict[int, float] | None = None,
    lastSoundTempo: list[float | None] | None = None,
    hiddenBeatDynamics: dict[int, str] | None = None,
    lastPlaybackDyn: list[str | None] | None = None,
    emitNoteVelocity: bool = True,
    tempoChangeEvent: TempoChangeEvent | None = None,
    fallbackMeasureBpm: float = 100.0,
    fermataStretch: float = MUSESCORE_FERMATA_STRETCH,
    closeSlurAtMeasureEnd: bool = False,
) -> None:
    """Emit a strictly sequential, gap-filled MusicXML voice stream for one measure."""
    ctx = _MeasureEmitContext(
        measureEl=measureEl, measureDivs=measureDivs, voice=voice, timeSigNum=timeSigNum,
        timeSigDen=timeSigDen, divisions=divisions, staffNum=staffNum, keyFifths=keyFifths,
        keyMode=keyMode, emitDynamics=emitDynamics, slurNumber=slurNumber,
        emitNoteVelocity=emitNoteVelocity, fermataEnd=fermataEnd,
        tempoChangeEvent=tempoChangeEvent, fallbackMeasureBpm=fallbackMeasureBpm,
        fermataStretch=fermataStretch, dynState=dynState, slurState=slurState,
        activeWedgeState=activeWedgeState, lastSoundTempo=lastSoundTempo,
        lastPlaybackDyn=lastPlaybackDyn, pEvts=pedalEvents or {}, oEvts=octaveEvents or {},
        uEvts=unaCordaEvents or {}, tEvts=hiddenBeatTempos or {}, hdEvts=hiddenBeatDynamics or {},
        wStarts=wedgeStarts or {}, wStops=wedgeStops or {},
        closeSlurAtMeasureEnd=closeSlurAtMeasureEnd,
    )
    if not events:
        _emitEmptyVoiceMeasure(ctx)
        return

    emittedTokens, plan = _buildVoicePlan(ctx, events)
    beamMap = computeMeasureBeams(emittedTokens, timeSigNum=timeSigNum, timeSigDen=timeSigDen, divisions=divisions)
    tupletMarks, tupletNormTypes, tupletRatios = _computeTupletMarks(plan)
    lastNoteTokIdx = (
        next((ti for ti in range(len(plan) - 1, -1, -1) if not plan[ti][0]), -1) if fermataEnd else -1
    )
    for tokIdx in range(len(plan)):
        _emitPlannedToken(ctx, plan, tokIdx, beamMap, tupletMarks, tupletNormTypes, tupletRatios, lastNoteTokIdx)

    ctx.emitInlineDirectionsUpTo(measureDivs + 1)
    remStarts, remStops = ctx.collectWedgesUpTo(measureDivs + 1)
    ctx.emitWedgeStops(remStops)
    ctx.emitWedgeStarts(remStarts, skipIfActive=False)
