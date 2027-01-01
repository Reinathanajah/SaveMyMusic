"""Measure-level MusicXML voice emitter (exact duration conservation, beaming, tuplets, slurs, pedals, clefs)."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from engine.conductor.BeamingRules import BeamableToken, computeMeasureBeams
from engine.export.DurationDecomposer import (
    _VALID_DYNAMICS, _MeasureEvent,
    _computeTupletMarks, _decomposeWithMidpoint, computeTokenEffectiveTempo,
)
from engine.export.EngravingLayoutPass import (
    emitMidBarClefsUpTo, isRestCoveredBySecondary, reducePedalActionsAtDiv as _reducePedalActionsAtDiv,
    resolveChordArticulation, resolveChunkSlurFlags, resolveMultiVoiceStemAndSlur, resolveTokenTupletStyle,
    syncChunkSlurState,
)
from engine.export.HarmonicPitchSpeller import spellMeasurePlan
from engine.export.NoteXMLBuilder import (
    _appendDynamicDirection, _appendNoteElement, _appendOctaveShiftDirection,
    _appendPedalDirection, _appendTempoChangeDirection, _appendTempoWordDirection, _appendWedgeDirection,
)
from engine.export.OrnamentXMLBuilder import appendLeadingGraces, attachArpeggiateToLastNote, attachNoteOrnamentToLastNote
from engine.Schema import GraceNoteSpec, TempoChangeEvent


def _findSlurAttackChunkIdx(plan: list[tuple], lastIdx: int) -> int:
    atkIdx = lastIdx
    leadPitch = plan[lastIdx][9][0][0]
    while atkIdx > 0 and not plan[atkIdx - 1][0] and plan[atkIdx][9][0][2]:
        prevSpecs = plan[atkIdx - 1][9]
        if not prevSpecs or prevSpecs[0][0] != leadPitch:
            break
        atkIdx -= 1
    return atkIdx


def _closeOpenSlurBeforeRest(ctx: _MeasureEmitContext, plan: list[tuple]) -> None:
    if ctx.slurState is None or not ctx.slurState[0]:
        return
    lastIdx = next((k for k in range(len(plan) - 1, -1, -1) if not plan[k][0] and plan[k][9]), -1)
    if lastIdx >= 0:
        atkIdx = _findSlurAttackChunkIdx(plan, lastIdx)
        atkSpec = plan[atkIdx][9][0]
        endSpec = plan[lastIdx][9][0]
        if atkSpec[5] and not atkSpec[6]:
            plan[atkIdx][9][0] = (*atkSpec[:5], False, atkSpec[6], *atkSpec[7:])
        elif endSpec[5] and not endSpec[6]:
            plan[lastIdx][9][0] = (*endSpec[:5], False, endSpec[6], *endSpec[7:])
        else:
            plan[lastIdx][9][0] = (*endSpec[:6], True, *endSpec[7:])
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
    arpMap: dict[tuple[int, int], tuple[str, int]] = field(default_factory=dict)
    graceMap: dict[int, list[GraceNoteSpec]] = field(default_factory=dict)
    noteOrnMap: dict[tuple[int, int], str] = field(default_factory=dict)
    slurActionMap: dict[int, str] = field(default_factory=dict)
    transientDynMap: dict[int, str] = field(default_factory=dict)
    microtoneMap: dict[tuple[int, int], float] = field(default_factory=dict)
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
    isUnpitched: bool = False
    styleTpcBias: dict[int, float] | None = None
    accidentalState: dict[tuple[int | None, str, int], float] = field(default_factory=dict)
    spelledByTok: dict[int, list[tuple[str, int, int]]] = field(default_factory=dict)
    usedPDivs: set[int] = field(default_factory=set)
    usedODivs: set[int] = field(default_factory=set)
    usedUDivs: set[int] = field(default_factory=set)
    usedHdDivs: set[int] = field(default_factory=set)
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
        if isRest and tokIdxCur > 0:
            return
        if isRest and self.tempoChangeEvent is None and not self.tEvts:
            return
        segDivs = self._fermataSegDivs(posDiv, durDivs, isFerm)
        if tokIdxCur == 0 and self.tempoChangeEvent is not None:
            effBpm = computeTokenEffectiveTempo(posDiv, durDivs, self.tEvts, self.divisions, float(self.tempoChangeEvent.tempoBpm), isFerm, fermataSegDivs=segDivs)
            _appendTempoChangeDirection(self.measureEl, float(self.tempoChangeEvent.tempoBpm), label=self.tempoChangeEvent.label, staffNum=self.staffNum, playbackTempoBpm=effBpm, timeSigNum=self.timeSigNum, timeSigDen=self.timeSigDen)
            self._recordSoundTempo(effBpm, isFerm)
            return
        if not self.tEvts:
            return
        effBpm = computeTokenEffectiveTempo(posDiv, durDivs, self.tEvts, self.divisions, self.fallbackMeasureBpm, isFerm, fermataSegDivs=segDivs)
        prevBpm = self.lastSoundTempo[0] if self.lastSoundTempo is not None else None
        if prevBpm is None or isFerm or abs(effBpm - prevBpm) >= 0.20:
            ET.SubElement(self.measureEl, "sound", tempo=f"{effBpm:.2f}")
            self._recordSoundTempo(effBpm, isFerm)

    def _emitOffsetDirections(self, evts: dict[int, list[str]], used: set[int], posDiv: int, cursorDiv: int, isPedal: bool) -> None:
        for d in sorted(evts):
            if d <= posDiv and d not in used:
                offDiv = max(0, d - cursorDiv)
                if isPedal:
                    for pAct in _reducePedalActionsAtDiv(evts[d]):
                        _appendPedalDirection(self.measureEl, pAct, staffNum=self.staffNum, offsetDivs=offDiv)
                else:
                    for uTxt in evts[d]:
                        _appendTempoWordDirection(self.measureEl, uTxt, staffNum=self.staffNum, placement="below", offsetDivs=offDiv)
                used.add(d)

    def emitSpanInteriorDirections(self, spanStartDiv: int, spanEndDiv: int) -> None:
        """Emit mid-token pedal/una_corda events BEFORE the note/rest with strictly positive `<offset>`."""
        for d in sorted(self.pEvts):
            if spanStartDiv < d < spanEndDiv and d not in self.usedPDivs:
                offDiv = d - spanStartDiv
                for pAct in _reducePedalActionsAtDiv(self.pEvts[d]):
                    _appendPedalDirection(self.measureEl, pAct, staffNum=self.staffNum, offsetDivs=offDiv)
                self.usedPDivs.add(d)
        for d in sorted(self.uEvts):
            if spanStartDiv < d < spanEndDiv and d not in self.usedUDivs:
                offDiv = d - spanStartDiv
                for uTxt in self.uEvts[d]:
                    _appendTempoWordDirection(self.measureEl, uTxt, staffNum=self.staffNum, placement="below", offsetDivs=offDiv)
                self.usedUDivs.add(d)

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

    def collectChronologicalWedgesUpTo(self, posDiv: int, collectStarts: bool = True) -> list[tuple[int, int, object]]:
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


def _popHiddenDynUpTo(ctx: _MeasureEmitContext, posDiv: int) -> str | None:
    targetHd: str | None = None
    for dHd in sorted(ctx.hdEvts):
        if dHd <= posDiv and dHd not in ctx.usedHdDivs:
            cand = ctx.hdEvts[dHd]
            if cand in _VALID_DYNAMICS:
                targetHd = cand
            ctx.usedHdDivs.add(dHd)
    return targetHd


def _maybeEmitHiddenPlaybackDyn(
    ctx: _MeasureEmitContext,
    posDiv: int,
    suppressForVisible: bool,
    offsetDivs: int = 0,
) -> None:
    if not ctx.hdEvts or ctx.lastPlaybackDyn is None:
        return
    targetHd = _popHiddenDynUpTo(ctx, posDiv)
    if ctx.activeWedgeState is not None and ctx.activeWedgeState[0]:
        return
    if suppressForVisible or targetHd is None:
        return
    if targetHd != ctx.lastPlaybackDyn[0]:
        _appendDynamicDirection(
            ctx.measureEl,
            targetHd,
            staffNum=ctx.staffNum,
            hidden=True,
            offsetDivs=offsetDivs,
        )
        ctx.lastPlaybackDyn[0] = targetHd


def _emitWedgeAndDynGroup(
    ctx: _MeasureEmitContext,
    wedges: list[tuple[int, int, object]],
    emitDyn: str | None,
    posDiv: int = 0,
    emitHiddenDyn: bool = True,
    offsetDivs: int = 0,
) -> bool:
    wStaff = ctx.wedgeStaffNum
    dynEmitted = False

    def _canEmitPendingDyn() -> bool:
        if emitDyn is None or dynEmitted:
            return False
        if ctx.dynState is not None and ctx.dynState[0] == emitDyn:
            return False
        sameStaffOpen = ctx.activeWedgeState is not None and ctx.activeWedgeState[0] and (wStaff == ctx.staffNum)
        return not sameStaffOpen

    for wDiv, kind, payload in wedges:
        if kind == 0:
            _popHiddenDynUpTo(ctx, wDiv - 1)
            if ctx.activeWedgeState is None or ctx.activeWedgeState[0]:
                _appendWedgeDirection(
                    ctx.measureEl,
                    "stop",
                    staffNum=wStaff,
                    hidden=bool(payload),
                    offsetDivs=offsetDivs,
                )
                if ctx.activeWedgeState is not None:
                    ctx.activeWedgeState[0] = False
            continue
        wt, isHid = payload  # type: ignore[misc]
        if _canEmitPendingDyn() and emitDyn is not None:
            _appendDynamicDirection(ctx.measureEl, emitDyn, staffNum=ctx.staffNum)
            if ctx.dynState is not None:
                ctx.dynState[0] = emitDyn
            if ctx.lastPlaybackDyn is not None:
                ctx.lastPlaybackDyn[0] = emitDyn
            dynEmitted = True
        if emitHiddenDyn:
            _maybeEmitHiddenPlaybackDyn(ctx, wDiv, suppressForVisible=dynEmitted, offsetDivs=offsetDivs)
        if ctx.activeWedgeState is None or not ctx.activeWedgeState[0]:
            _appendWedgeDirection(
                ctx.measureEl,
                str(wt),
                staffNum=wStaff,
                hidden=bool(isHid),
                offsetDivs=offsetDivs,
            )
            if ctx.activeWedgeState is not None:
                ctx.activeWedgeState[0] = True
    if _canEmitPendingDyn() and emitDyn is not None:
        _appendDynamicDirection(ctx.measureEl, emitDyn, staffNum=ctx.staffNum)
        if ctx.dynState is not None:
            ctx.dynState[0] = emitDyn
        if ctx.lastPlaybackDyn is not None:
            ctx.lastPlaybackDyn[0] = emitDyn
        dynEmitted = True
    if emitHiddenDyn:
        _maybeEmitHiddenPlaybackDyn(ctx, posDiv, suppressForVisible=dynEmitted, offsetDivs=offsetDivs)
    return dynEmitted


def _emitEmptyVoiceMeasure(ctx: _MeasureEmitContext) -> None:
    if ctx.slurState is not None and ctx.slurState[0]:
        ctx.slurState[0] = False
    ctx.emitTokenTempo(0, 0, ctx.measureDivs, isFerm=ctx.fermataEnd, isRest=True)
    ctx.emitInlineDirectionsUpTo(0)
    _emitWedgeAndDynGroup(ctx, ctx.collectChronologicalWedgesUpTo(0, collectStarts=True), None, posDiv=0, emitHiddenDyn=False)
    cutDivs = sorted({d for m in (ctx.oEvts, ctx.wStarts, ctx.wStops, ctx.tEvts) for d in m if 0 < d < ctx.measureDivs})
    for cutDiv in cutDivs:
        if cutDiv in ctx.tEvts:
            bpm = computeTokenEffectiveTempo(cutDiv, max(1, ctx.measureDivs - cutDiv), ctx.tEvts, ctx.divisions, ctx.fallbackMeasureBpm, False)
            prevBpm = ctx.lastSoundTempo[0] if ctx.lastSoundTempo is not None else None
            if prevBpm is None or abs(bpm - prevBpm) >= 0.20:
                dEl = ET.SubElement(ctx.measureEl, "direction")
                ET.SubElement(ET.SubElement(dEl, "direction-type"), "words", **{"print-object": "no"})
                ET.SubElement(dEl, "offset").text = str(cutDiv)
                ET.SubElement(dEl, "sound", tempo=f"{bpm:.2f}")
                ctx._recordSoundTempo(bpm, False)
        if cutDiv in ctx.oEvts and cutDiv not in ctx.usedODivs:
            for act in ctx.oEvts[cutDiv]:
                _appendOctaveShiftDirection(ctx.measureEl, act, staffNum=ctx.staffNum, openOctaveByStaff=ctx.openOctaveByStaff, offsetDivs=cutDiv)
            ctx.usedODivs.add(cutDiv)
        _emitWedgeAndDynGroup(ctx, ctx.collectChronologicalWedgesUpTo(cutDiv, collectStarts=True), None, posDiv=cutDiv, emitHiddenDyn=False, offsetDivs=cutDiv)
    ctx.emitSpanInteriorDirections(0, ctx.measureDivs)
    _appendNoteElement(ctx.measureEl, None, ctx.measureDivs, "whole", 0, ctx.voice, fermata=ctx.fermataEnd, staffNum=ctx.staffNum, measureRest=True)
    ctx.emitInlineDirectionsUpTo(ctx.measureDivs + 1, curCursorDiv=ctx.measureDivs)
    _emitWedgeAndDynGroup(ctx, ctx.collectChronologicalWedgesUpTo(ctx.measureDivs + 1, collectStarts=True), None, posDiv=ctx.measureDivs, emitHiddenDyn=False)


def _appendRestGap(
    ctx: _MeasureEmitContext, cursor: int, gapDivs: int, emittedTokens: list[BeamableToken], plan: list[tuple],
) -> int:
    _closeOpenSlurBeforeRest(ctx, plan)
    for d, nt, dots, isTrip, tNorm in _decomposeWithMidpoint(cursor, gapDivs, ctx.measureDivs, ctx.timeSigNum, ctx.timeSigDen, isRest=True, divisions=ctx.divisions):
        wEvents = ctx.collectChronologicalWedgesUpTo(cursor, collectStarts=True)
        emittedTokens.append(BeamableToken(cursor, d, nt, isRest=True))
        plan.append((True, cursor, d, nt, dots, isTrip, tNorm, None, wEvents, []))
        cursor += d
    return cursor


def _resolveLeadDynAndSlur(ctx: _MeasureEmitContext, chordGroup: list[_MeasureEvent], plan: list[tuple]) -> tuple[str | None, bool, bool]:
    lead = chordGroup[0]
    if lead[3]:
        return None, False, False
    emitDyn: str | None = None
    if ctx.emitDynamics and ctx.dynState is not None and lead[5] in _VALID_DYNAMICS:
        emitDyn = lead[5]
    if ctx.slurState is None:
        return emitDyn, False, False
    slAct = ctx.slurActionMap.get(int(lead[0]), "none")
    isOpen = ctx.slurState[0]
    if slAct == "start":
        if isOpen:
            if any(not p[0] and p[9] for p in plan):
                _closeOpenSlurBeforeRest(ctx, plan)
                ctx.slurState[0] = True
                return emitDyn, True, False
            ctx.slurState[0] = True
            return emitDyn, True, True
        ctx.slurState[0] = True
        return emitDyn, True, False
    if slAct == "continue":
        if not isOpen:
            ctx.slurState[0] = True
            return emitDyn, True, False
        return emitDyn, False, False
    if slAct == "stop":
        if isOpen:
            ctx.slurState[0] = False
            return emitDyn, False, True
        return emitDyn, False, False
    chordArt = resolveChordArticulation(chordGroup) if len(chordGroup) > 1 else str(lead[6])
    if chordArt in ("staccato", "staccatissimo"):
        slurArt = chordArt
    elif any(str(ev[6]) == "legato" for ev in chordGroup):
        slurArt = "legato"
    else:
        slurArt = str(lead[6])
    if slurArt == "legato" and not isOpen:
        ctx.slurState[0] = True
        return emitDyn, True, False
    if not isOpen or slurArt == "legato":
        return emitDyn, False, False
    if slurArt in ("staccato", "staccatissimo") and any(not p[0] and p[9] for p in plan):
        _closeOpenSlurBeforeRest(ctx, plan)
        return emitDyn, False, False
    ctx.slurState[0] = False
    return emitDyn, False, True


def _buildChunkChordSpecs(
    chordGroup: list[_MeasureEvent], cIdx: int, nChunks: int, emitNoteVelocity: bool,
    slurStartFlag: bool, slurStopFlag: bool, allowTieFromPrev: bool, allowTieToNext: bool,
    microtoneMap: dict[tuple[int, int], float] | None = None,
) -> list[tuple]:
    leadArt = resolveChordArticulation(chordGroup) if len(chordGroup) > 1 else str(chordGroup[0][6])
    specs = []
    for nIdx, ev in enumerate(chordGroup):
        evStart, _, cPitch, cTStop, cTStart, _, _, cVel = ev
        isFirst = cIdx == 0
        isLast = cIdx == nChunks - 1
        isLead = nIdx == 0
        tsStop = (not isFirst) or (cTStop and allowTieFromPrev)
        tsStart = (not isLast) or (cTStart and allowTieToNext)
        dynPct = round(max(24.0, min(142.0, (float(cVel) / 90.0) * 100.0)), 1) if (emitNoteVelocity and isFirst and not tsStop) else None
        rawArt = leadArt if isLead else "none"
        effArt = rawArt if (isFirst and not (rawArt in ("staccato", "staccatissimo") and tsStart)) else "none"
        slStart, slStop = resolveChunkSlurFlags(slurStartFlag, slurStopFlag, isLast, isLead, nChunks, tsStart, tsStop)
        mAlt = float(microtoneMap.get((evStart, cPitch), 0.0)) if microtoneMap else 0.0
        specs.append((cPitch, tsStart, tsStop, not isLead, effArt, slStart, slStop, dynPct, mAlt))
    return specs


def _buildVoicePlan(ctx: _MeasureEmitContext, events: list[_MeasureEvent]) -> tuple[list[BeamableToken], list[tuple]]:
    ordered = sorted(events, key=lambda e: (e[0], -e[2]))
    emittedTokens: list[BeamableToken] = []
    plan: list[tuple] = []
    cursor = 0
    idx = 0
    while idx < len(ordered) and cursor < ctx.measureDivs:
        s = max(cursor, min(ctx.measureDivs, ordered[idx][0]))
        if s >= ctx.measureDivs:
            break
        if s > cursor:
            cursor = _appendRestGap(ctx, cursor, s - cursor, emittedTokens, plan)
        j = idx + 1
        byPitch: dict[int, _MeasureEvent] = {ordered[idx][2]: ordered[idx]}
        while j < len(ordered) and max(cursor, min(ctx.measureDivs, ordered[j][0])) == s:
            ev = ordered[j]
            if ev[2] not in byPitch or ev[1] > byPitch[ev[2]][1]:
                byPitch[ev[2]] = ev
            j += 1
        chordGroup = sorted(byPitch.values(), key=lambda x: -x[2])
        nextStart = max(cursor, min(ctx.measureDivs, ordered[j][0])) if j < len(ordered) else ctx.measureDivs
        dur = min(ctx.measureDivs - cursor, max(1, min(ctx.measureDivs, nextStart, max(c[1] for c in chordGroup)) - cursor))
        if dur <= 0:
            idx = j
            continue
        emitDyn, slStart, slStop = _resolveLeadDynAndSlur(ctx, chordGroup, plan)
        allowFromPrev = cursor == 0
        allowToNext = (cursor + dur) >= ctx.measureDivs
        chunks = _decomposeWithMidpoint(cursor, dur, ctx.measureDivs, ctx.timeSigNum, ctx.timeSigDen, isRest=False, divisions=ctx.divisions)
        for cIdx, (cDivs, cType, cDots, isTrip, tNorm) in enumerate(chunks):
            wEvents = ctx.collectChronologicalWedgesUpTo(cursor, collectStarts=True) if cIdx == 0 else []
            specs = _buildChunkChordSpecs(
                chordGroup, cIdx, len(chunks), ctx.emitNoteVelocity, slStart, slStop, allowFromPrev, allowToNext,
                microtoneMap=ctx.microtoneMap,
            )
            emittedTokens.append(BeamableToken(cursor, cDivs, cType, isRest=False, breakBefore=(cursor in ctx.midBarClefs)))
            plan.append((False, cursor, cDivs, cType, cDots, isTrip, tNorm, emitDyn if cIdx == 0 else None, wEvents, specs))
            cursor += cDivs
        syncChunkSlurState(ctx.slurState, slStart, slStop, plan, len(chunks))
        idx = j
    if cursor < ctx.measureDivs:
        _appendRestGap(ctx, cursor, ctx.measureDivs - cursor, emittedTokens, plan)
    if ctx.closeSlurAtMeasureEnd:
        _closeOpenSlurBeforeRest(ctx, plan)
    return emittedTokens, plan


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
    closeSlurAtMeasureEnd: bool = False,
    arpMap: dict[tuple[int, int], tuple[str, int]] | None = None,
    graceMap: dict[int, list[GraceNoteSpec]] | None = None,
    noteOrnMap: dict[tuple[int, int], str] | None = None,
    slurActionMap: dict[int, str] | None = None,
    transientDynMap: dict[int, str] | None = None,
    microtoneMap: dict[tuple[int, int], float] | None = None,
    scoreKeyFifths: int | None = None,
    openOctaveByStaff: dict[int | None, tuple[str, int]] | None = None,
    midBarClefs: dict[int, tuple[str, str]] | None = None,
    sharedTupletBeats: set[int] | None = None,
    tupletSimileState: list[object] | None = None,
    wedgeStaffNum: int | None = None,
    hideFillerRests: bool = False,
    multiVoiceOverlaps: list[tuple[int, int]] | None = None,
    measureOnsetDivs: set[int] | None = None,
    secActiveSpans: list[tuple[int, int]] | None = None,
    isUnpitched: bool = False,
    styleTpcBias: dict[int, float] | None = None,
) -> None:
    if isinstance(measureDivs, bool) or int(measureDivs) <= 0 or isinstance(divisions, bool) or int(divisions) <= 0:
        raise ValueError(f"measureDivs/divisions must be positive, got {measureDivs!r}/{divisions!r}")
    ctx = _MeasureEmitContext(
        measureEl=measureEl, measureDivs=measureDivs, voice=voice, timeSigNum=timeSigNum, timeSigDen=timeSigDen,
        divisions=divisions, staffNum=staffNum, keyFifths=keyFifths, keyMode=keyMode, emitDynamics=emitDynamics,
        slurNumber=slurNumber, emitNoteVelocity=emitNoteVelocity, fermataEnd=fermataEnd, tempoChangeEvent=tempoChangeEvent,
        fallbackMeasureBpm=fallbackMeasureBpm, dynState=dynState, slurState=slurState,
        activeWedgeState=activeWedgeState, lastSoundTempo=lastSoundTempo, lastPlaybackDyn=lastPlaybackDyn,
        pEvts=pedalEvents or {}, oEvts=octaveEvents or {}, uEvts=unaCordaEvents or {},
        tEvts=hiddenBeatTempos or {}, hdEvts=hiddenBeatDynamics or {}, wStarts=wedgeStarts or {}, wStops=wedgeStops or {},
        closeSlurAtMeasureEnd=closeSlurAtMeasureEnd, arpMap=arpMap or {}, graceMap=graceMap or {},
        noteOrnMap=noteOrnMap or {}, slurActionMap=slurActionMap or {}, transientDynMap=transientDynMap or {},
        microtoneMap=microtoneMap or {},
        scoreKeyFifths=scoreKeyFifths, openOctaveByStaff=openOctaveByStaff, midBarClefs=midBarClefs or {},
        sharedTupletBeats=set() if sharedTupletBeats is None else sharedTupletBeats, tupletSimileState=tupletSimileState,
        wedgeStaffNum=(staffNum if wedgeStaffNum is None else wedgeStaffNum), hideFillerRests=hideFillerRests,
        multiVoiceOverlaps=[] if multiVoiceOverlaps is None else multiVoiceOverlaps,
        secActiveSpans=[] if secActiveSpans is None else secActiveSpans,
        measureOnsetDivs=set() if measureOnsetDivs is None else measureOnsetDivs,
        isUnpitched=isUnpitched,
        styleTpcBias=styleTpcBias,
        accidentalState={},
    )
    if not events:
        _emitEmptyVoiceMeasure(ctx)
        return
    emittedTokens, plan = _buildVoicePlan(ctx, events)
    ctx.spelledByTok = (
        {}
        if ctx.isUnpitched
        else spellMeasurePlan(plan, keyFifths=ctx.keyFifths, keyMode=ctx.keyMode, styleTpcBias=ctx.styleTpcBias)
    )
    beamMap = computeMeasureBeams(emittedTokens, timeSigNum=timeSigNum, timeSigDen=timeSigDen, divisions=divisions)
    tupletMarks, tupletNormTypes, tupletRatios = _computeTupletMarks(plan, timeSigNum=timeSigNum, timeSigDen=timeSigDen, divisions=divisions)
    lastNoteTokIdx = -1
    if fermataEnd and plan:
        lastNoteTokIdx = next((ti for ti in range(len(plan) - 1, -1, -1) if not plan[ti][0]), len(plan) - 1)
    for tokIdx in range(len(plan)):
        isRest, tokPosDiv, cDivs, cType, cDots, isTrip, _, emitDyn, wEvents, chordSpecs = plan[tokIdx]
        isFermTok = ctx.fermataEnd and (tokIdx == lastNoteTokIdx)
        ctx.emitTokenTempo(tokIdx, tokPosDiv, cDivs, isFerm=isFermTok, isRest=isRest)
        ctx.emitInlineDirectionsUpTo(tokPosDiv)
        ctx.emitSpanInteriorDirections(tokPosDiv, tokPosDiv + cDivs)
        dynEmittedHere = _emitWedgeAndDynGroup(ctx, wEvents, emitDyn, posDiv=tokPosDiv, emitHiddenDyn=(not isRest))
        tMark = tupletMarks[tokIdx]
        tNorm = tupletNormTypes[tokIdx]
        tAct, tNor = tupletRatios[tokIdx]
        tokBeams = beamMap[tokIdx]
        tPlace, tShow = resolveTokenTupletStyle(
            ctx.staffNum,
            ctx.divisions,
            ctx.sharedTupletBeats,
            ctx.tupletSimileState,
            isRest,
            isTrip,
            tMark,
            tokPosDiv,
            tokBeams,
            tAct,
            tNor,
        )
        if isRest:
            hideThisRest = ctx.hideFillerRests or isRestCoveredBySecondary(tokPosDiv, cDivs, ctx.secActiveSpans)
            _appendNoteElement(ctx.measureEl, None, cDivs, cType, cDots, ctx.voice, isTriplet=isTrip, tripletNormalType=tNorm, tupletMark=tMark, tupletActual=tAct, tupletNormal=tNor, fermata=isFermTok, staffNum=ctx.staffNum, tupletPlacement=tPlace, tupletShowNumber=tShow, hideRest=hideThisRest)
            continue
        stemDir, slurPlace = resolveMultiVoiceStemAndSlur(tokPosDiv, cDivs, ctx.hideFillerRests, ctx.multiVoiceOverlaps)
        if (not dynEmittedHere) and ctx.transientDynMap and tokPosDiv in ctx.transientDynMap and chordSpecs and not chordSpecs[0][2]:
            _appendDynamicDirection(ctx.measureEl, ctx.transientDynMap[tokPosDiv], staffNum=ctx.staffNum)
        if ctx.graceMap and tokPosDiv in ctx.graceMap and chordSpecs and not chordSpecs[0][2]:
            appendLeadingGraces(ctx.measureEl, ctx.graceMap[tokPosDiv], ctx.voice, ctx.staffNum, ctx.keyFifths, ctx.keyMode, scoreKeyFifths=ctx.scoreKeyFifths)
        spList = ctx.spelledByTok.get(tokIdx, ())
        for idxC, (cPitch, tsStart, tsStop, isChord, cArt, slStart, slStop, dynPct, mAlt) in enumerate(chordSpecs):
            _appendNoteElement(
                ctx.measureEl, cPitch, cDivs, cType, cDots, ctx.voice,
                tieStart=tsStart, tieStop=tsStop, chord=isChord, articulation=cArt, slurStart=slStart, slurStop=slStop,
                slurNumber=ctx.slurNumber, isTriplet=isTrip, tripletNormalType=tNorm, tupletMark=tMark if not isChord else None,
                tupletActual=tAct, tupletNormal=tNor, fermata=isFermTok and not isChord, beams=tokBeams if not isChord else None,
                staffNum=ctx.staffNum, keyFifths=ctx.keyFifths, keyMode=ctx.keyMode, playbackDynamicsPct=dynPct,
                scoreKeyFifths=ctx.scoreKeyFifths, accidentalState=ctx.accidentalState,
                tupletPlacement=tPlace, tupletShowNumber=tShow, stemDir=stemDir, slurPlacement=slurPlace,
                spelledPitch=spList[idxC] if idxC < len(spList) else None,
                isUnpitched=ctx.isUnpitched,
                microtoneAlter=mAlt,
            )
            arpSpec = ctx.arpMap.get((tokPosDiv, cPitch)) if (ctx.arpMap and not tsStop) else None
            if arpSpec is not None:
                attachArpeggiateToLastNote(ctx.measureEl, arpSpec[0], arpSpec[1])
            noteOrn = ctx.noteOrnMap.get((tokPosDiv, cPitch)) if (ctx.noteOrnMap and not tsStop) else None
            if noteOrn is not None:
                attachNoteOrnamentToLastNote(ctx.measureEl, noteOrn)
    ctx.emitInlineDirectionsUpTo(measureDivs + 1, curCursorDiv=measureDivs)
    _emitWedgeAndDynGroup(ctx, ctx.collectChronologicalWedgesUpTo(measureDivs + 1, collectStarts=True), None, posDiv=measureDivs, emitHiddenDyn=False)
