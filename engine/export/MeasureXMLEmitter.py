from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from engine.conductor.BeamingRules import BeamableToken, computeMeasureBeams
from engine.export.DurationDecomposer import (
    MUSESCORE_FERMATA_STRETCH, _VALID_DYNAMICS, _MeasureEvent,
    _computeTupletMarks, _decomposeWithMidpoint, computeTokenEffectiveTempo,
)
from engine.export.EngravingLayoutPass import (
    emitMidBarClefsUpTo, isRestCoveredBySecondary, reducePedalActionsAtDiv as _reducePedalActionsAtDiv,
    resolveChordArticulation, resolveChunkSlurFlags, resolveMultiVoiceStemAndSlur, resolveTokenTupletStyle,
)
from engine.export.HarmonicPitchSpeller import spellMeasurePlan
from engine.export.NoteXMLBuilder import (
    _appendDynamicDirection, _appendHiddenTempoDirection, _appendNoteElement, _appendOctaveShiftDirection,
    _appendPedalDirection, _appendTempoChangeDirection, _appendTempoWordDirection, _appendWedgeDirection,
)
from engine.export.OrnamentXMLBuilder import appendLeadingGraces, attachArpeggiateToLastNote
from engine.Schema import GraceNoteSpec, TempoChangeEvent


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
    """R10 hard rest-barrier & EOF slur closer: close on last black pitched note (never on rests)."""
    if ctx.slurState is None or not ctx.slurState[0]:
        return
    lastIdx = next(
        (k for k in range(len(plan) - 1, -1, -1) if not plan[k][0] and plan[k][10] and not plan[k][10][0][8]), -1
    )
    if lastIdx >= 0:
        atkIdx = _findSlurAttackChunkIdx(plan, lastIdx)
        atkSpec = plan[atkIdx][10][0]
        endSpec = plan[lastIdx][10][0]
        if atkSpec[5] and not atkSpec[6]:
            plan[atkIdx][10][0] = (*atkSpec[:5], False, atkSpec[6], *atkSpec[7:])
        elif endSpec[5] and not endSpec[6]:
            plan[lastIdx][10][0] = (*endSpec[:5], False, endSpec[6], *endSpec[7:])
        else:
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
    activeWedgeHidden: list[bool | None] | None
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
    arpMap: dict[tuple[int, int], tuple[str, int]] = field(default_factory=dict)
    graceMap: dict[int, list[GraceNoteSpec]] = field(default_factory=dict)
    trEvts: dict[int, str] = field(default_factory=dict)
    scoreKeyFifths: int | None = None
    openOctaveByStaff: dict[int | None, tuple[str, int]] | None = None
    midBarClefs: dict[int, tuple[str, str]] = field(default_factory=dict)
    sharedTupletBeats: set[int] = field(default_factory=set)
    tupletSimileState: list[object] | None = None
    wedgeStaffNum: int | None = None
    hideFillerRests: bool = False
    multiVoiceOverlaps: list[tuple[int, int]] = field(default_factory=list)
    secActiveSpans: list[tuple[int, int]] = field(default_factory=list)
    measureOnsetDivs: set[int] = field(default_factory=set)
    accidentalState: dict[tuple[int | None, str, int], int] = field(default_factory=dict)
    spelledByTok: dict[int, list[tuple[str, int, int]]] = field(default_factory=dict)
    usedPDivs: set[int] = field(default_factory=set)
    usedODivs: set[int] = field(default_factory=set)
    usedUDivs: set[int] = field(default_factory=set)
    usedHdDivs: set[int] = field(default_factory=set)
    usedTrDivs: set[int] = field(default_factory=set)
    usedMidClefs: set[int] = field(default_factory=set)
    usedWedgeStarts: set[int] = field(default_factory=set)
    usedWedgeStops: set[int] = field(default_factory=set)

    def _fermataSegDivs(self, posDiv: int, durDivs: int, isFerm: bool) -> int | None:
        if not isFerm or not self.measureOnsetDivs:
            return None
        nxt = min((d for d in self.measureOnsetDivs if posDiv < d < posDiv + durDivs), default=0)
        return (nxt - posDiv) if nxt > posDiv else None

    def _recordSoundTempo(self, effBpm: float, isFerm: bool) -> None:
        if self.lastSoundTempo is not None:
            self.lastSoundTempo[0] = None if isFerm else effBpm

    def emitTokenTempo(self, tokIdxCur: int, posDiv: int, durDivs: int, isFerm: bool, isRest: bool = False) -> None:
        if isRest and (tokIdxCur > 0 or self.tempoChangeEvent is None):
            return
        segDivs = self._fermataSegDivs(posDiv, durDivs, isFerm)
        if tokIdxCur == 0 and self.tempoChangeEvent is not None:
            effBpm = computeTokenEffectiveTempo(posDiv, durDivs, self.tEvts, self.divisions, float(self.tempoChangeEvent.tempoBpm), isFerm, self.fermataStretch, fermataSegDivs=segDivs)
            _appendTempoChangeDirection(self.measureEl, float(self.tempoChangeEvent.tempoBpm), label=self.tempoChangeEvent.label, staffNum=self.staffNum, playbackTempoBpm=effBpm, timeSigNum=self.timeSigNum, timeSigDen=self.timeSigDen)
            self._recordSoundTempo(effBpm, isFerm)
            return
        if not self.tEvts:
            return
        effBpm = computeTokenEffectiveTempo(posDiv, durDivs, self.tEvts, self.divisions, self.fallbackMeasureBpm, isFerm, self.fermataStretch, fermataSegDivs=segDivs)
        prevBpm = self.lastSoundTempo[0] if self.lastSoundTempo is not None else None
        if prevBpm is None or isFerm or abs(effBpm - prevBpm) >= 0.20:
            ET.SubElement(self.measureEl, "sound", tempo=f"{effBpm:.2f}")
            self._recordSoundTempo(effBpm, isFerm)

    def _emitOffsetDirections(
        self, evts: dict[int, list[str]], used: set[int], posDiv: int, cursorDiv: int, isPedal: bool,
    ) -> None:
        for d in sorted(evts):
            if d <= posDiv and d not in used:
                suppressNeg = self.fermataEnd and (not isPedal) and cursorDiv >= self.measureDivs
                offDiv = 0 if (suppressNeg or d >= cursorDiv) else (d - cursorDiv)
                if isPedal:
                    for pAct in _reducePedalActionsAtDiv(evts[d]):
                        _appendPedalDirection(self.measureEl, pAct, staffNum=self.staffNum, offsetDivs=offDiv)
                else:
                    for uTxt in evts[d]:
                        _appendTempoWordDirection(self.measureEl, uTxt, staffNum=self.staffNum, placement="below", offsetDivs=offDiv)
                used.add(d)

    def emitInlineDirectionsUpTo(self, posDiv: int, curCursorDiv: int | None = None) -> None:
        cursorDiv = posDiv if curCursorDiv is None else curCursorDiv
        emitMidBarClefsUpTo(self.measureEl, self.staffNum, self.midBarClefs, self.usedMidClefs, posDiv)
        for d in sorted(self.oEvts):
            if d <= posDiv and d not in self.usedODivs:
                for act in self.oEvts[d]:
                    _appendOctaveShiftDirection(self.measureEl, act, staffNum=self.staffNum, openOctaveByStaff=self.openOctaveByStaff)
                self.usedODivs.add(d)
        self._emitOffsetDirections(self.pEvts, self.usedPDivs, posDiv, cursorDiv, isPedal=True)
        self._emitOffsetDirections(self.uEvts, self.usedUDivs, posDiv, cursorDiv, isPedal=False)

    def emitTransientDynsUpTo(self, posDiv: int, printedAtDiv: bool = False) -> None:
        for d in sorted(self.trEvts):
            if d <= posDiv and d not in self.usedTrDivs:
                self.usedTrDivs.add(d)
                if printedAtDiv and d == posDiv:
                    continue
                mark = self.trEvts[d]
                _appendDynamicDirection(self.measureEl, mark, staffNum=self.staffNum)
                if mark in ("fp", "sfp") and self.lastPlaybackDyn is not None:
                    self.lastPlaybackDyn[0] = "p"

    def collectChronologicalWedgesUpTo(self, posDiv: int, collectStarts: bool = True) -> list[tuple[int, int, object]]:
        """Collect `(div, kind, payload)` where `kind=0` is stop and `kind=1` is start, sorted chronologically."""
        items: list[tuple[int, int, object]] = []
        for sDiv in sorted(self.wStops):
            if sDiv <= posDiv and sDiv not in self.usedWedgeStops:
                items.append((sDiv, 0, self.wStops[sDiv]))
                self.usedWedgeStops.add(sDiv)
        if collectStarts:
            for wDiv in sorted(self.wStarts):
                if wDiv <= posDiv and wDiv not in self.usedWedgeStarts:
                    items.append((wDiv, 1, self.wStarts[wDiv]))
                    self.usedWedgeStarts.add(wDiv)
        items.sort(key=lambda x: (x[0], x[1]))
        return items


def _popHiddenDynUpTo(ctx: _MeasureEmitContext, tokPosDiv: int) -> str | None:
    targetHd: str | None = None
    for dHd in sorted(ctx.hdEvts):
        if dHd <= tokPosDiv and dHd not in ctx.usedHdDivs:
            if ctx.hdEvts[dHd]:
                targetHd = ctx.hdEvts[dHd]
            ctx.usedHdDivs.add(dHd)
    return targetHd


def _maybeEmitHiddenPlaybackDyn(
    ctx: _MeasureEmitContext, tokPosDiv: int, emitDyn: str | None, offsetDivs: int = 0,
) -> None:
    if not ctx.hdEvts or ctx.lastPlaybackDyn is None or (ctx.activeWedgeState is not None and ctx.activeWedgeState[0]):
        return
    hasPendingTr = tokPosDiv in ctx.trEvts and tokPosDiv not in ctx.usedTrDivs
    if emitDyn is not None or hasPendingTr:
        _popHiddenDynUpTo(ctx, tokPosDiv)
        return
    targetHd = _popHiddenDynUpTo(ctx, tokPosDiv)
    if targetHd is not None and targetHd != ctx.lastPlaybackDyn[0]:
        _appendDynamicDirection(ctx.measureEl, targetHd, staffNum=ctx.staffNum, hidden=True, offsetDivs=offsetDivs)
        ctx.lastPlaybackDyn[0] = targetHd


def _emitVisibleDyn(ctx: _MeasureEmitContext, emitDyn: str) -> None:
    _appendDynamicDirection(ctx.measureEl, emitDyn, staffNum=ctx.staffNum)
    if ctx.lastPlaybackDyn is not None:
        ctx.lastPlaybackDyn[0] = emitDyn


def _emitWedgeStop(ctx: _MeasureEmitContext, wStaff: int | None, payload: object, offsetDivs: int) -> None:
    if ctx.activeWedgeState is not None and not ctx.activeWedgeState[0]:
        return
    openHid = ctx.activeWedgeHidden[0] if (ctx.activeWedgeHidden is not None and ctx.activeWedgeHidden[0] is not None) else bool(payload)
    _appendWedgeDirection(ctx.measureEl, "stop", staffNum=wStaff, hidden=bool(openHid), offsetDivs=offsetDivs)
    if ctx.activeWedgeState is not None:
        ctx.activeWedgeState[0] = False
    if ctx.activeWedgeHidden is not None:
        ctx.activeWedgeHidden[0] = None


def _emitWedgeStart(ctx: _MeasureEmitContext, wStaff: int | None, wt: str, wHid: bool, offsetDivs: int) -> None:
    if ctx.activeWedgeState is not None and ctx.activeWedgeState[0]:
        return
    _appendWedgeDirection(ctx.measureEl, wt, staffNum=wStaff, hidden=wHid, offsetDivs=offsetDivs)
    if ctx.activeWedgeState is not None:
        ctx.activeWedgeState[0] = True
    if ctx.activeWedgeHidden is not None:
        ctx.activeWedgeHidden[0] = wHid


def _emitWedgeAndDynGroup(
    ctx: _MeasureEmitContext, posDiv: int, wedges: list[tuple[int, int, object]], emitDyn: str | None,
    emitHiddenDyn: bool = True, offsetDivs: int = 0,
) -> None:
    wStaff, dynEmitted = ctx.wedgeStaffNum, False
    for wDiv, kind, payload in wedges:
        if kind == 0:
            _emitWedgeStop(ctx, wStaff, payload, offsetDivs)
            continue
        wt, wHid = payload  # type: ignore[misc]
        if emitDyn is not None and not dynEmitted:
            _emitVisibleDyn(ctx, emitDyn); dynEmitted = True
        if emitHiddenDyn or wDiv < ctx.measureDivs:
            _maybeEmitHiddenPlaybackDyn(ctx, wDiv, emitDyn if (not wHid or wDiv == posDiv) else None, offsetDivs=offsetDivs)
        ctx.emitTransientDynsUpTo(wDiv, printedAtDiv=dynEmitted)
        _emitWedgeStart(ctx, wStaff, str(wt), bool(wHid), offsetDivs)
    if emitDyn is not None and not dynEmitted:
        _emitVisibleDyn(ctx, emitDyn)
    if emitHiddenDyn:
        _maybeEmitHiddenPlaybackDyn(ctx, posDiv, emitDyn, offsetDivs=offsetDivs)


def _collectEmptyMeasureCutDivs(ctx: _MeasureEmitContext) -> list[int]:
    cuts = {d for m in (ctx.oEvts, ctx.hdEvts, ctx.wStarts, ctx.wStops) for d in m if 0 < d < ctx.measureDivs}
    if len(set(ctx.tEvts.values())) > 1:
        cuts.update(d for d in ctx.tEvts if 0 < d < ctx.measureDivs)
    return sorted(cuts)


def _emitOffsetEmptyCut(ctx: _MeasureEmitContext, cutDiv: int) -> None:
    if cutDiv in ctx.tEvts:
        effBpm = computeTokenEffectiveTempo(cutDiv, ctx.divisions, ctx.tEvts, ctx.divisions, ctx.fallbackMeasureBpm, False, ctx.fermataStretch)
        prevBpm = ctx.lastSoundTempo[0] if ctx.lastSoundTempo is not None else None
        if prevBpm is None or abs(effBpm - prevBpm) >= 0.20:
            _appendHiddenTempoDirection(ctx.measureEl, effBpm, staffNum=ctx.staffNum, offsetDivs=cutDiv)
            if ctx.lastSoundTempo is not None:
                ctx.lastSoundTempo[0] = effBpm
    if cutDiv in ctx.oEvts and cutDiv not in ctx.usedODivs:
        for act in ctx.oEvts[cutDiv]:
            _appendOctaveShiftDirection(ctx.measureEl, act, staffNum=ctx.staffNum, openOctaveByStaff=ctx.openOctaveByStaff, offsetDivs=cutDiv)
        ctx.usedODivs.add(cutDiv)
    _emitWedgeAndDynGroup(ctx, cutDiv, ctx.collectChronologicalWedgesUpTo(cutDiv, collectStarts=True), None, offsetDivs=cutDiv)


def _emitEmptyVoiceMeasure(ctx: _MeasureEmitContext) -> None:
    if ctx.slurState is not None and ctx.slurState[0]:
        ctx.slurState[0] = False
    ctx.emitTokenTempo(0, 0, ctx.measureDivs, isFerm=ctx.fermataEnd)
    ctx.emitInlineDirectionsUpTo(0)
    _emitWedgeAndDynGroup(ctx, 0, ctx.collectChronologicalWedgesUpTo(0, collectStarts=True), None)
    for cutDiv in _collectEmptyMeasureCutDivs(ctx):
        _emitOffsetEmptyCut(ctx, cutDiv)
    _appendNoteElement(ctx.measureEl, None, ctx.measureDivs, "whole", 0, ctx.voice, fermata=ctx.fermataEnd, staffNum=ctx.staffNum, measureRest=True)
    ctx.emitInlineDirectionsUpTo(ctx.measureDivs + 1, curCursorDiv=ctx.measureDivs)
    _emitWedgeAndDynGroup(ctx, ctx.measureDivs, ctx.collectChronologicalWedgesUpTo(ctx.measureDivs + 1, collectStarts=True), None, emitHiddenDyn=False)


def _appendRestGap(
    ctx: _MeasureEmitContext, cursor: int, gapDivs: int, collectStarts: bool,
    emittedTokens: list[BeamableToken], plan: list[tuple],
) -> int:
    _closeOpenSlurBeforeRest(ctx, plan)
    for d, nt, dots, isTrip, tNorm in _decomposeWithMidpoint(cursor, gapDivs, ctx.measureDivs, ctx.timeSigNum, ctx.timeSigDen, isRest=True, divisions=ctx.divisions):
        wEvents = ctx.collectChronologicalWedgesUpTo(cursor, collectStarts=collectStarts)
        emittedTokens.append(BeamableToken(cursor, d, nt, isRest=True))
        plan.append((True, cursor, d, nt, dots, isTrip, tNorm, None, wEvents, [], []))
        cursor += d
    return cursor


def _resolveSlurTransition(ctx: _MeasureEmitContext, art: str, plan: list[tuple]) -> tuple[bool, bool]:
    if ctx.slurState is None:
        return False, False
    isOpen = ctx.slurState[0]
    if art == "legato" and not isOpen:
        ctx.slurState[0] = True; return True, False
    if not isOpen or art == "legato":
        return False, False
    if art in ("staccato", "staccatissimo") and any(not p[0] and p[10] and not p[10][0][8] for p in plan):
        _closeOpenSlurBeforeRest(ctx, plan); return False, False
    ctx.slurState[0] = False; return False, True


def _resolveLeadDynAndSlur(ctx: _MeasureEmitContext, chordGroup: list[_MeasureEvent], plan: list[tuple]) -> tuple[str | None, bool, bool]:
    lead = chordGroup[0]
    if lead[8] or lead[3]:
        return None, False, False
    emitDyn: str | None = None
    if ctx.emitDynamics and ctx.dynState is not None and lead[5] in _VALID_DYNAMICS and ctx.dynState[0] != lead[5]:
        emitDyn = lead[5]; ctx.dynState[0] = lead[5]
    chordArt = resolveChordArticulation(chordGroup) if len(chordGroup) > 1 else str(lead[6])
    slurArt = chordArt if chordArt in ("staccato", "staccatissimo") else (
        "legato" if any(str(ev[6]) == "legato" for ev in chordGroup) else str(lead[6])
    )
    slurStart, slurStop = _resolveSlurTransition(ctx, slurArt, plan)
    return emitDyn, slurStart, slurStop


def _computeNoteDynPct(cVel: int, emitNoteVelocity: bool, isFirstChunk: bool, tsStop: bool) -> float | None:
    if not (emitNoteVelocity and isFirstChunk and not tsStop):
        return None
    return round(max(24.0, min(142.0, (float(cVel) / 90.0) * 100.0)), 1)


def _buildSingleNoteSpec(
    ev: _MeasureEvent, nIdx: int, cIdx: int, nChunks: int, emitNoteVelocity: bool,
    slurStartFlag: bool, slurStopFlag: bool, allowTieFromPrev: bool, allowTieToNext: bool, leadArt: str,
) -> tuple:
    _, _, cPitch, cTStop, cTStart, _, _, cVel, cRed = ev
    isFirst, isLast, isLead = (cIdx == 0), (cIdx == nChunks - 1), (nIdx == 0)
    tsStop, tsStart = ((not isFirst) or (cTStop and allowTieFromPrev)), ((not isLast) or (cTStart and allowTieToNext))
    dynPct = _computeNoteDynPct(cVel, emitNoteVelocity, isFirst, tsStop)
    rawArt = leadArt if isLead else "none"
    effArt = rawArt if (isFirst and not (rawArt in ("staccato", "staccatissimo") and tsStart)) else "none"
    slStart, slStop = resolveChunkSlurFlags(slurStartFlag, slurStopFlag, isFirst, isLast, isLead, nChunks, tsStart, tsStop)
    return (cPitch, tsStart, tsStop, not isLead, effArt, slStart, slStop, dynPct, bool(cRed))


def _buildChunkChordSpecs(
    chordGroup: list[_MeasureEvent], cIdx: int, nChunks: int, emitNoteVelocity: bool,
    slurStartFlag: bool, slurStopFlag: bool, allowTieFromPrev: bool, allowTieToNext: bool,
) -> list[tuple]:
    leadArt = resolveChordArticulation(chordGroup) if len(chordGroup) > 1 else str(chordGroup[0][6])
    return [_buildSingleNoteSpec(ev, i, cIdx, nChunks, emitNoteVelocity, slurStartFlag, slurStopFlag, allowTieFromPrev, allowTieToNext, leadArt) for i, ev in enumerate(chordGroup)]


def _collectSimultaneousChordGroup(
    events: list[_MeasureEvent], idx: int, cursor: int, s: int, measureDivs: int,
) -> tuple[list[_MeasureEvent], int]:
    j = idx + 1
    byPitch: dict[int, _MeasureEvent] = {events[idx][2]: events[idx]}
    while j < len(events) and max(cursor, min(measureDivs, events[j][0])) == s:
        ev = events[j]
        prev = byPitch.get(ev[2])
        if prev is None or (bool(prev[8]) and not bool(ev[8])) or (bool(prev[8]) == bool(ev[8]) and ev[1] > prev[1]):
            byPitch[ev[2]] = ev
        j += 1
    return sorted(byPitch.values(), key=lambda x: (bool(x[8]), -x[2])), j


def _buildVoicePlan(ctx: _MeasureEmitContext, events: list[_MeasureEvent]) -> tuple[list[BeamableToken], list[tuple]]:
    ordered = sorted(events, key=lambda e: (e[0], bool(e[8]), -e[2]))
    emittedTokens: list[BeamableToken] = []
    plan: list[tuple] = []
    cursor, idx = 0, 0

    while idx < len(ordered) and cursor < ctx.measureDivs:
        s = max(cursor, min(ctx.measureDivs, ordered[idx][0]))
        if s >= ctx.measureDivs:
            break
        if s > cursor:
            cursor = _appendRestGap(ctx, cursor, s - cursor, True, emittedTokens, plan)

        chordGroup, j = _collectSimultaneousChordGroup(ordered, idx, cursor, s, ctx.measureDivs)
        nextStart = max(cursor, min(ctx.measureDivs, ordered[j][0])) if j < len(ordered) else ctx.measureDivs
        endSlot = min(ctx.measureDivs, nextStart, max(c[1] for c in chordGroup))
        dur = min(ctx.measureDivs - cursor, max(1, endSlot - cursor))
        if dur <= 0:
            idx = j
            continue

        emitDyn, slStart, slStop = _resolveLeadDynAndSlur(ctx, chordGroup, plan)
        allowFromPrev, allowToNext = (cursor == 0), ((cursor + dur) >= ctx.measureDivs)
        chunks = _decomposeWithMidpoint(cursor, dur, ctx.measureDivs, ctx.timeSigNum, ctx.timeSigDen, isRest=False, divisions=ctx.divisions)
        for cIdx, (cDivs, cType, cDots, isTrip, tNorm) in enumerate(chunks):
            wEvents = ctx.collectChronologicalWedgesUpTo(cursor, collectStarts=True) if cIdx == 0 else []
            specs = _buildChunkChordSpecs(
                chordGroup, cIdx, len(chunks), ctx.emitNoteVelocity, slStart, slStop, allowFromPrev, allowToNext
            )
            emittedTokens.append(BeamableToken(cursor, cDivs, cType, isRest=False, breakBefore=(cursor in ctx.midBarClefs)))
            plan.append((False, cursor, cDivs, cType, cDots, isTrip, tNorm, emitDyn if cIdx == 0 else None, wEvents, [], specs))
            cursor += cDivs
        idx = j

    if cursor < ctx.measureDivs:
        _appendRestGap(ctx, cursor, ctx.measureDivs - cursor, True, emittedTokens, plan)
    if ctx.closeSlurAtMeasureEnd:
        _closeOpenSlurBeforeRest(ctx, plan)
    return emittedTokens, plan


def _emitChordNotes(
    ctx: _MeasureEmitContext, tokIdx: int, tokPosDiv: int, cDivs: int, cType: str, cDots: int,
    isTrip: bool, tMark: str | None, tNorm: str | None, tAct: int, tNor: int,
    tokBeams: list[tuple[int, str]], isFermTok: bool, tPlace: str | None, tShow: str | None,
    chordSpecs: list[tuple],
) -> None:
    stemDir, slurPlace = resolveMultiVoiceStemAndSlur(tokPosDiv, cDivs, ctx.hideFillerRests, ctx.multiVoiceOverlaps)
    if ctx.graceMap and tokPosDiv in ctx.graceMap and chordSpecs and not chordSpecs[0][2]:
        appendLeadingGraces(ctx.measureEl, ctx.graceMap[tokPosDiv], ctx.voice, ctx.staffNum, ctx.keyFifths, ctx.keyMode, scoreKeyFifths=ctx.scoreKeyFifths)
    spList = ctx.spelledByTok.get(tokIdx, ())
    for idxC, (cPitch, tsStart, tsStop, isChord, cArt, slStart, slStop, dynPct, isRed) in enumerate(chordSpecs):
        spPitch = spList[idxC] if idxC < len(spList) else None
        _appendNoteElement(
            ctx.measureEl, cPitch, cDivs, cType, cDots, ctx.voice,
            tieStart=tsStart, tieStop=tsStop, chord=isChord, articulation=cArt,
            slurStart=slStart, slurStop=slStop, slurNumber=ctx.slurNumber,
            isTriplet=isTrip, tripletNormalType=tNorm, tupletMark=tMark if not isChord else None,
            tupletActual=tAct, tupletNormal=tNor, fermata=isFermTok and not isChord,
            beams=tokBeams if not isChord else None, staffNum=ctx.staffNum,
            keyFifths=ctx.keyFifths, keyMode=ctx.keyMode, playbackDynamicsPct=dynPct,
            isAdvisoryRedNote=isRed, scoreKeyFifths=ctx.scoreKeyFifths, accidentalState=ctx.accidentalState,
            tupletPlacement=tPlace, tupletShowNumber=tShow, stemDir=stemDir, slurPlacement=slurPlace,
            spelledPitch=spPitch,
        )
        arpSpec = ctx.arpMap.get((tokPosDiv, cPitch)) if (ctx.arpMap and not tsStop) else None
        if arpSpec is not None:
            attachArpeggiateToLastNote(ctx.measureEl, arpSpec[0], arpSpec[1])


def _emitPlannedToken(
    ctx: _MeasureEmitContext, plan: list[tuple], tokIdx: int, beamMap: list[list[tuple[int, str]]],
    tupletMarks: list[str | None], tupletNormTypes: list[str | None],
    tupletRatios: list[tuple[int, int]], lastNoteTokIdx: int,
) -> None:
    isRest, tokPosDiv, cDivs, cType, cDots, isTrip, _, emitDyn, wEvents, _, chordSpecs = plan[tokIdx]
    isFermTok = ctx.fermataEnd and (tokIdx == lastNoteTokIdx)
    ctx.emitTokenTempo(tokIdx, tokPosDiv, cDivs, isFerm=isFermTok, isRest=isRest)
    ctx.emitInlineDirectionsUpTo(tokPosDiv)
    deferHiddenForVis = isRest and any(
        (not p[0]) and p[7] is not None and tokPosDiv < p[1] <= (tokPosDiv + ctx.divisions)
        for p in plan[tokIdx + 1 :]
    )
    _emitWedgeAndDynGroup(ctx, tokPosDiv, wEvents, emitDyn, emitHiddenDyn=not deferHiddenForVis)
    ctx.emitTransientDynsUpTo(tokPosDiv, printedAtDiv=(emitDyn is not None))
    tMark, tNorm = tupletMarks[tokIdx], tupletNormTypes[tokIdx]
    tAct, tNor = tupletRatios[tokIdx]
    tokBeams = beamMap[tokIdx]
    tPlace, tShow = resolveTokenTupletStyle(
        ctx.staffNum, ctx.divisions, ctx.sharedTupletBeats, ctx.tupletSimileState,
        isRest, isTrip, tMark, tokPosDiv, tokBeams, tAct, tNor, plan=plan, tokIdx=tokIdx, tupletMarks=tupletMarks,
    )
    if isRest:
        hideThisRest = ctx.hideFillerRests or isRestCoveredBySecondary(tokPosDiv, cDivs, ctx.secActiveSpans)
        _appendNoteElement(ctx.measureEl, None, cDivs, cType, cDots, ctx.voice, isTriplet=isTrip, tripletNormalType=tNorm, tupletMark=tMark, tupletActual=tAct, tupletNormal=tNor, fermata=isFermTok, staffNum=ctx.staffNum, tupletPlacement=tPlace, tupletShowNumber=tShow, hideRest=hideThisRest)
        return
    _emitChordNotes(ctx, tokIdx, tokPosDiv, cDivs, cType, cDots, isTrip, tMark, tNorm, tAct, tNor, tokBeams, isFermTok, tPlace, tShow, chordSpecs)


def _validateMeasureGrid(measureDivs: int, divisions: int) -> None:
    if isinstance(measureDivs, bool) or int(measureDivs) <= 0 or isinstance(divisions, bool) or int(divisions) <= 0:
        raise ValueError(f"measureDivs/divisions must be positive, got {measureDivs!r}/{divisions!r}")


def _resolveFermataTokenIdx(plan: list[tuple], fermataEnd: bool) -> int:
    if not fermataEnd or not plan:
        return -1
    idx = next((ti for ti in range(len(plan) - 1, -1, -1) if not plan[ti][0]), -1)
    return (len(plan) - 1) if idx == -1 else idx


def _d(val: dict | None) -> dict:
    return {} if val is None else val


def _emitVoiceMeasure(
    measureEl: ET.Element, events: list[_MeasureEvent], measureDivs: int, voice: int,
    timeSigNum: int = 4, timeSigDen: int = 4, divisions: int = 24,
    dynState: list[str | None] | None = None, slurState: list[bool] | None = None,
    wedgeStarts: dict[int, tuple[str, bool]] | None = None, wedgeStops: dict[int, bool] | None = None,
    activeWedgeState: list[bool] | None = None, pedalEvents: dict[int, list[str]] | None = None,
    octaveEvents: dict[int, list[str]] | None = None, unaCordaEvents: dict[int, list[str]] | None = None,
    fermataEnd: bool = False, staffNum: int | None = None, keyFifths: int = 0, keyMode: str = "major",
    emitDynamics: bool = True, slurNumber: int = 1, hiddenBeatTempos: dict[int, float] | None = None,
    lastSoundTempo: list[float | None] | None = None, hiddenBeatDynamics: dict[int, str] | None = None,
    lastPlaybackDyn: list[str | None] | None = None, emitNoteVelocity: bool = True,
    tempoChangeEvent: TempoChangeEvent | None = None, fallbackMeasureBpm: float = 100.0,
    fermataStretch: float = MUSESCORE_FERMATA_STRETCH, closeSlurAtMeasureEnd: bool = False,
    arpMap: dict[tuple[int, int], tuple[str, int]] | None = None, graceMap: dict[int, list[GraceNoteSpec]] | None = None,
    transientDyns: dict[int, str] | None = None, scoreKeyFifths: int | None = None,
    openOctaveByStaff: dict[int | None, tuple[str, int]] | None = None, midBarClefs: dict[int, tuple[str, str]] | None = None,
    sharedTupletBeats: set[int] | None = None, tupletSimileState: list[object] | None = None,
    wedgeStaffNum: int | None = None, accidentalState: dict[tuple[int | None, str, int], int] | None = None,
    hideFillerRests: bool = False, multiVoiceOverlaps: list[tuple[int, int]] | None = None,
    softDnaSummary: object | None = None, activeWedgeHidden: list[bool | None] | None = None,
    measureOnsetDivs: set[int] | None = None, secActiveSpans: list[tuple[int, int]] | None = None,
) -> None:
    _validateMeasureGrid(measureDivs, divisions)
    ctx = _MeasureEmitContext(
        measureEl=measureEl, measureDivs=measureDivs, voice=voice, timeSigNum=timeSigNum, timeSigDen=timeSigDen,
        divisions=divisions, staffNum=staffNum, keyFifths=keyFifths, keyMode=keyMode, emitDynamics=emitDynamics,
        slurNumber=slurNumber, emitNoteVelocity=emitNoteVelocity, fermataEnd=fermataEnd, tempoChangeEvent=tempoChangeEvent,
        fallbackMeasureBpm=fallbackMeasureBpm, fermataStretch=fermataStretch, dynState=dynState, slurState=slurState,
        activeWedgeState=activeWedgeState, activeWedgeHidden=activeWedgeHidden, lastSoundTempo=lastSoundTempo,
        lastPlaybackDyn=lastPlaybackDyn, pEvts=_d(pedalEvents), oEvts=_d(octaveEvents), uEvts=_d(unaCordaEvents),
        tEvts=_d(hiddenBeatTempos), hdEvts=_d(hiddenBeatDynamics), wStarts=_d(wedgeStarts), wStops=_d(wedgeStops),
        closeSlurAtMeasureEnd=closeSlurAtMeasureEnd, arpMap=_d(arpMap), graceMap=_d(graceMap), trEvts=_d(transientDyns),
        scoreKeyFifths=scoreKeyFifths, openOctaveByStaff=openOctaveByStaff, midBarClefs=_d(midBarClefs),
        sharedTupletBeats=set() if sharedTupletBeats is None else sharedTupletBeats, tupletSimileState=tupletSimileState,
        wedgeStaffNum=(staffNum if wedgeStaffNum is None else wedgeStaffNum), hideFillerRests=hideFillerRests,
        multiVoiceOverlaps=[] if multiVoiceOverlaps is None else multiVoiceOverlaps,
        secActiveSpans=[] if secActiveSpans is None else secActiveSpans,
        measureOnsetDivs=set() if measureOnsetDivs is None else measureOnsetDivs, accidentalState=_d(accidentalState),
    )
    if not events:
        _emitEmptyVoiceMeasure(ctx); return
    emittedTokens, plan = _buildVoicePlan(ctx, events)
    ctx.spelledByTok = spellMeasurePlan(plan, keyFifths=ctx.keyFifths, keyMode=ctx.keyMode, softDnaSummary=softDnaSummary)
    beamMap = computeMeasureBeams(emittedTokens, timeSigNum=timeSigNum, timeSigDen=timeSigDen, divisions=divisions)
    tupletMarks, tupletNormTypes, tupletRatios = _computeTupletMarks(plan, timeSigNum=timeSigNum, timeSigDen=timeSigDen, divisions=divisions)
    lastNoteTokIdx = _resolveFermataTokenIdx(plan, fermataEnd)
    for tokIdx in range(len(plan)):
        _emitPlannedToken(ctx, plan, tokIdx, beamMap, tupletMarks, tupletNormTypes, tupletRatios, lastNoteTokIdx)
    ctx.emitInlineDirectionsUpTo(measureDivs + 1, curCursorDiv=measureDivs)
    _emitWedgeAndDynGroup(ctx, measureDivs, ctx.collectChronologicalWedgesUpTo(measureDivs + 1, collectStarts=True), None, emitHiddenDyn=False)
