"""Zero-Loss Beat-Relative Per-Staff DP Rhythm Quantizer."""
from __future__ import annotations

import math
from dataclasses import dataclass

from engine.conductor.GridViterbiDP import (
    DIVISIONS_PER_QUARTER,
    GridName,
    _GRID_STEPS,
    _snapBeatPosToGrid,
    precomputeBilateralPartnerGrids,
    resolvePairedHandMap,
    selectOptimalBeatGridsDp,
)
from engine.conductor.RoutingPolicy import isPedaledInstrumentId
from engine.conductor.VoiceSlotCleaner import _cleanVoiceSlots
from engine.Config import ConductorConfig
from engine.coupled.DomainFusionContract import resolveLocalSplitPitch
from engine.Schema import CandidateNoteGraph, GraceNoteSpec, NoteEvent, OrnamentEvent, QuantizedSlot
from engine.structure.BarGridSSOT import (
    MeasureDivGrid,
    beatsPerBarForMeter,
    buildMeasureDivGrid,
    buildQuarterBeatTimes,
    divToMeasureAndRel,
    localSpbAt,
)
from engine.structure.BeatTracker import mapTimeToFractionalBeat

__all__ = [
    "BarlineSegment",
    "DIVISIONS_PER_QUARTER",
    "GridName",
    "quantizeGraphDp",
    "selectOptimalBeatGridsDp",
    "splitSlotAcrossBarlines",
]


@dataclass(frozen=True)
class BarlineSegment:
    measureIndex: int
    startDiv: int
    endDiv: int
    midiPitch: int
    tiedFromPrev: bool
    tiedToNext: bool
    dynamic: str
    articulation: str
    gridName: GridName
    velocity: int = 80


def _validateQuantizeInputs(graph: CandidateNoteGraph, divisionsPerQuarter: int) -> tuple[float, list[float]]:
    if int(graph.timeSigNum) <= 0 or int(graph.timeSigDen) <= 0:
        raise ValueError(f"Invalid time signature: {graph.timeSigNum}/{graph.timeSigDen}")
    if not math.isfinite(graph.tempoBpm) or float(graph.tempoBpm) <= 0.0:
        raise ValueError(f"tempoBpm must be finite and > 0, got {graph.tempoBpm!r}")
    if int(divisionsPerQuarter) <= 0:
        raise ValueError(f"divisionsPerQuarter must be > 0, got {divisionsPerQuarter!r}")
    bts = [float(t) for t in graph.beatTimesSec]
    for idx, tVal in enumerate(bts):
        if not math.isfinite(tVal):
            raise ValueError(f"Non-finite beatTimesSec[{idx}] = {tVal!r}")
        if idx > 0 and tVal < bts[idx - 1]:
            raise ValueError(f"Non-monotonic beatTimesSec at idx {idx}: {tVal} < {bts[idx - 1]}")
    return 60.0 / max(20.0, float(graph.tempoBpm)), bts


def _packCadenzaOrnamentSlots(
    cadNotes: list[NoteEvent],
    orn: OrnamentEvent,
    measureDivs: int,
    divGrid: MeasureDivGrid | None = None,
) -> list[tuple[QuantizedSlot, float]]:
    ordered = sorted(cadNotes, key=lambda n: (n.onsetSec, n.midiPitch))
    if not ordered:
        return []
    if divGrid is not None:
        mIdx = max(0, min(len(divGrid.measureStartDivs) - 1, int(orn.barNumber) - 1))
        barStartDiv = divGrid.measureStartDivs[mIdx]
        barDivs = divGrid.measureDivsList[mIdx]
    else:
        barStartDiv = max(0, (int(orn.barNumber) - 1) * measureDivs)
        barDivs = measureDivs
    barEndDiv = barStartDiv + barDivs
    t0 = float(orn.startSec)
    tSpan = max(0.05, float(orn.endSec) - t0)
    out: list[tuple[QuantizedSlot, float]] = []
    for idx, n in enumerate(ordered):
        rel = max(0.0, min(0.999, (float(n.onsetSec) - t0) / tSpan))
        sDiv = min(barEndDiv - 1, barStartDiv + int(round(rel * max(1, barDivs - 1))))
        if idx + 1 < len(ordered):
            nxtRel = max(rel, min(1.0, (float(ordered[idx + 1].onsetSec) - t0) / tSpan))
            eDiv = max(sDiv + 1, min(barEndDiv, barStartDiv + int(round(nxtRel * barDivs))))
        else:
            eDiv = barEndDiv
        slot = QuantizedSlot(
            instrumentId=n.instrumentId,
            voice=n.voice,
            midiPitch=n.midiPitch,
            startDiv=sDiv,
            endDiv=eDiv,
            gridName="1/32",
            dynamic=n.dynamic,
            articulation="none",
            velocity=n.velocity,
            ornamentId=orn.ornamentId,
            isCueSized=True,
            microtoneAlter=n.microtoneAlter,
        )
        out.append((slot, float(n.onsetSec)))
    return out


def _attachLeadingGraces(
    slotPairs: list[tuple[QuantizedSlot, float]],
    graceEntries: list[tuple[NoteEvent, OrnamentEvent]],
    secPerBeat: float = 0.5,
    quarterBts: list[float] | None = None,
    beatGrids: list[GridName] | None = None,
    tempoBpm: float = 120.0,
    useDynamic: bool = False,
) -> list[tuple[QuantizedSlot, float]]:
    if not graceEntries:
        return slotPairs
    updated = list(slotPairs)
    for gNote, orn in graceEntries:
        localSpb = localSpbAt(
            float(orn.anchorOnsetSec), quarterBts if useDynamic else None, secPerBeat, minSpb=0.12, maxSpb=3.0
        )
        maxDt = min(0.38, 0.72 * localSpb)
        bestIdx = -1
        bestRank = (2, 2, 999.0)
        for idx, (sl, rawOn) in enumerate(updated):
            if sl.startDiv < 0 or sl.instrumentId != gNote.instrumentId:
                continue
            dt = abs(rawOn - float(orn.anchorOnsetSec))
            if dt <= maxDt:
                voicePenalty = 0 if sl.voice == gNote.voice else 1
                pitchPenalty = 0 if (orn.auxPitch is None or sl.midiPitch == orn.auxPitch) else 1
                rank = (voicePenalty, pitchPenalty, dt)
                if rank < bestRank:
                    bestRank = rank
                    bestIdx = idx
        if bestIdx >= 0:
            hostSl, hostRaw = updated[bestIdx]
            spec = GraceNoteSpec(
                midiPitch=gNote.midiPitch,
                slash=bool(orn.slash),
                velocity=gNote.velocity,
                onsetSec=round(float(gNote.onsetSec), 4),
                durationSec=round(max(0.01, gNote.durationSec), 4),
            )
            sortedGraces = sorted([*hostSl.leadingGraces, spec], key=lambda g: (g.onsetSec, g.midiPitch))
            updated[bestIdx] = (hostSl.model_copy(update={"leadingGraces": sortedGraces}), hostRaw)
        else:
            if useDynamic and quarterBts:
                b0 = max(0.0, mapTimeToFractionalBeat(gNote.onsetSec, quarterBts, tempoBpm))
            else:
                b0 = max(0.0, float(gNote.onsetSec) / max(1e-4, secPerBeat))
            if beatGrids:
                sDiv, sGrid = _snapBeatPosToGrid(b0, beatGrids)
            else:
                sDiv = max(0, int(round(b0 * DIVISIONS_PER_QUARTER / 6.0)) * 6)
                sGrid = "1/16"
            step = _GRID_STEPS[sGrid]
            fallbackSlot = QuantizedSlot(
                instrumentId=gNote.instrumentId,
                voice=gNote.voice,
                midiPitch=gNote.midiPitch,
                startDiv=sDiv,
                endDiv=sDiv + step,
                gridName=sGrid,
                dynamic=gNote.dynamic,
                articulation="none",
                velocity=gNote.velocity,
                microtoneAlter=gNote.microtoneAlter,
            )
            updated.append((fallbackSlot, float(gNote.onsetSec)))
    return updated


_COLLAPSIBLE_NOTE_ORNAMENTS: frozenset[str] = frozenset({
    "trill", "mordent", "inverted_mordent", "turn", "inverted_turn", "tremolo_single",
})


def _partitionStaffOrnamentNotes(
    instNotes: list[NoteEvent],
    ornById: dict[str, OrnamentEvent],
) -> tuple[
    list[NoteEvent],
    dict[tuple[str, int, int, float], OrnamentEvent],
    list[tuple[NoteEvent, OrnamentEvent]],
    dict[str, list[NoteEvent]],
    dict[tuple[str, int, int, float], OrnamentEvent],
]:
    normalNotes: list[NoteEvent] = []
    arpMetaByKey: dict[tuple[str, int, int, float], OrnamentEvent] = {}
    graceEntries: list[tuple[NoteEvent, OrnamentEvent]] = []
    cadById: dict[str, list[NoteEvent]] = {}
    noteOrnGroups: dict[str, list[NoteEvent]] = {}
    noteOrnMetaByKey: dict[tuple[str, int, int, float], OrnamentEvent] = {}
    for n in instNotes:
        orn = ornById.get(n.ornamentId) if n.ornamentId else None
        if orn is not None and orn.ornamentType == "cadenza_fioritura":
            cadById.setdefault(orn.ornamentId, []).append(n)
        elif orn is not None and orn.ornamentType in ("acciaccatura", "appoggiatura"):
            graceEntries.append((n, orn))
        elif orn is not None and orn.ornamentType == "arpeggiate":
            anc = float(orn.anchorOnsetSec)
            newOff = max(anc + 0.04, float(n.offsetSec))
            normalNotes.append(
                n.model_copy(
                    update={"onsetSec": anc, "offsetSec": newOff, "rawDurationSec": round(newOff - anc, 4)}
                )
            )
            arpMetaByKey[(n.instrumentId, n.voice, n.midiPitch, round(anc, 4))] = orn
        elif orn is not None and orn.ornamentType in _COLLAPSIBLE_NOTE_ORNAMENTS:
            noteOrnGroups.setdefault(orn.ornamentId, []).append(n)
        else:
            normalNotes.append(n)
    for oid, grp in noteOrnGroups.items():
        orn = ornById[oid]
        ordered = sorted(grp, key=lambda x: (x.onsetSec, x.midiPitch))
        lead = ordered[0]
        mainPitch = int(orn.auxPitch) if (orn.auxPitch is not None and orn.ornamentType in ("trill", "mordent", "inverted_mordent", "turn", "inverted_turn")) else int(lead.midiPitch)
        tStart = round(float(orn.startSec), 4)
        tEnd = round(max(tStart + 0.05, float(orn.endSec)), 4)
        maxVel = max(int(x.velocity) for x in ordered)
        collapsed = lead.model_copy(
            update={
                "midiPitch": mainPitch,
                "onsetSec": tStart,
                "offsetSec": tEnd,
                "rawDurationSec": round(tEnd - tStart, 4),
                "velocity": maxVel,
                "articulation": "none",
            }
        )
        normalNotes.append(collapsed)
        noteOrnMetaByKey[(collapsed.instrumentId, collapsed.voice, collapsed.midiPitch, tStart)] = orn
    normalNotes.sort(key=lambda x: (x.onsetSec, -x.midiPitch))
    return normalNotes, arpMetaByKey, graceEntries, cadById, noteOrnMetaByKey


def _computeTotalBeats(
    graph: CandidateNoteGraph,
    useDynamic: bool,
    secPerBeat: float,
    quarterBeatTimes: list[float] | None = None,
) -> int:
    bts = quarterBeatTimes if quarterBeatTimes is not None else list(graph.beatTimesSec)
    maxT = max(float(graph.durationSec), max((float(n.offsetSec) for n in graph.notes), default=0.0), secPerBeat)
    if useDynamic and len(bts) >= 2:
        return max(4, len(bts), int(math.ceil(mapTimeToFractionalBeat(maxT, bts, graph.tempoBpm))))
    return max(1, int(math.ceil(maxT / secPerBeat)))


def _quantizeInstrumentStaff(
    instNotes: list[NoteEvent],
    graph: CandidateNoteGraph,
    quarterBts: list[float],
    totalBeats: int,
    measureDivs: int,
    secPerBeat: float,
    useDynamic: bool,
    sustainSpans: list[tuple[float, float]],
    ccfg: ConductorConfig,
    partnerBeatGrids: list[GridName] | None = None,
    partnerBeatAttacks: list[list[float]] | None = None,
    divGrid: MeasureDivGrid | None = None,
) -> tuple[list[tuple[QuantizedSlot, float]], list[GridName]]:
    ornById = {o.ornamentId: o for o in graph.ornaments}
    normalNotes, arpMetaByKey, graceEntries, cadById, noteOrnMetaByKey = _partitionStaffOrnamentNotes(instNotes, ornById)
    beatGrids = selectOptimalBeatGridsDp(
        normalNotes,
        graph.tempoBpm,
        totalBeats,
        cfg=ccfg,
        beatTimesSec=quarterBts if useDynamic else None,
        partnerBeatGrids=partnerBeatGrids,
        partnerBeatAttacks=partnerBeatAttacks,
    )
    byVoice: dict[int, list[tuple[float, float, NoteEvent, int, int, GridName]]] = {}
    for n in normalNotes:
        if useDynamic:
            b0 = max(0.0, mapTimeToFractionalBeat(n.onsetSec, quarterBts, graph.tempoBpm))
            b1 = max(b0 + 1e-4, mapTimeToFractionalBeat(n.offsetSec, quarterBts, graph.tempoBpm))
        else:
            b0 = max(0.0, n.onsetSec / secPerBeat)
            b1 = max(b0 + 1e-4, n.offsetSec / secPerBeat)
        sDiv, sGrid = _snapBeatPosToGrid(b0, beatGrids)
        eDiv, _ = _snapBeatPosToGrid(b1, beatGrids)
        byVoice.setdefault(n.voice, []).append(
            (n.onsetSec, n.offsetSec, n, sDiv, max(sDiv + _GRID_STEPS[sGrid], eDiv), sGrid)
        )

    slotPairs: list[tuple[QuantizedSlot, float]] = []
    for vItems in byVoice.values():
        cleaned = _cleanVoiceSlots(
            vItems,
            measureDivs,
            beatGrids,
            beatTimesSec=quarterBts if useDynamic else None,
            tempoBpm=graph.tempoBpm,
            sustainSpansSec=sustainSpans,
            divGrid=divGrid,
        )
        for sl, rawOn in cleaned:
            key = (sl.instrumentId, sl.voice, sl.midiPitch, round(rawOn, 4))
            arpOrn = arpMetaByKey.get(key)
            if arpOrn is not None:
                sl = sl.model_copy(
                    update={
                        "ornamentId": arpOrn.ornamentId,
                        "arpeggiateDirection": arpOrn.direction,
                        "arpeggiateNumber": 1,
                    }
                )
            noteOrn = noteOrnMetaByKey.get(key)
            if noteOrn is not None:
                sl = sl.model_copy(
                    update={
                        "ornamentId": noteOrn.ornamentId,
                        "noteOrnament": noteOrn.ornamentType,
                    }
                )
            slotPairs.append((sl, rawOn))
    slotPairs = _attachLeadingGraces(
        slotPairs,
        graceEntries,
        secPerBeat=secPerBeat,
        quarterBts=quarterBts,
        beatGrids=beatGrids,
        tempoBpm=graph.tempoBpm,
        useDynamic=useDynamic,
    )
    for cadId, cNotes in cadById.items():
        slotPairs.extend(_packCadenzaOrnamentSlots(cNotes, ornById[cadId], measureDivs, divGrid=divGrid))
    return slotPairs, beatGrids


def _dedupPianoCrossHandSlots(
    allSlotPairs: list[tuple[QuantizedSlot, float]],
    splitPitch: float = 60.0,
) -> list[QuantizedSlot]:
    seenCrossHand: dict[tuple[int, int], list[tuple[str, float, int]]] = {}
    deduped: list[QuantizedSlot] = []
    ordered = sorted(
        allSlotPairs,
        key=lambda p: (
            p[0].startDiv,
            p[0].midiPitch,
            0 if ((p[0].instrumentId == "piano_rh") == (float(p[0].midiPitch) >= float(splitPitch))) else 1,
            p[0].voice,
            -p[0].endDiv,
            p[1],
        ),
    )
    for sl, rawOn in ordered:
        if sl.instrumentId in ("piano_rh", "piano_lh"):
            key = (sl.startDiv, sl.midiPitch)
            slDur = sl.endDiv - sl.startDiv
            isFastTuplet = sl.gridName in ("1/24", "1/12") and slDur <= 8
            isCrossHandDup = any(
                oInst != sl.instrumentId
                and abs(rawOn - oOn) <= 0.025
                and not (isFastTuplet and oDur >= 18)
                for oInst, oOn, oDur in seenCrossHand.get(key, ())
            )
            if isCrossHandDup:
                continue
            seenCrossHand.setdefault(key, []).append((sl.instrumentId, rawOn, slDur))
        deduped.append(sl)
    return deduped


def _alignBarBoundarySlotDynamics(
    slots: list[QuantizedSlot],
    measureDivs: int,
    divGrid: MeasureDivGrid | None = None,
) -> list[QuantizedSlot]:
    if not slots or measureDivs <= 0:
        return slots
    byBar: dict[tuple[str, int], list[int]] = {}
    for idx, sl in enumerate(slots):
        mIdx = divToMeasureAndRel(sl.startDiv, divGrid)[0] if divGrid is not None else (sl.startDiv // measureDivs)
        byBar.setdefault((sl.instrumentId, mIdx), []).append(idx)
    for idxs in byBar.values():
        idxs.sort(key=lambda i: (slots[i].startDiv, slots[i].voice, -slots[i].midiPitch))
    orig = list(slots)
    out = list(slots)
    for (instId, mIdx), idxs in sorted(byBar.items()):
        if len(idxs) < 2:
            continue
        curBarDivs = divGrid.measureDivsList[mIdx] if (divGrid is not None and mIdx < len(divGrid.measureDivsList)) else measureDivs
        barStart = divGrid.measureStartDivs[mIdx] if (divGrid is not None and mIdx < len(divGrid.measureStartDivs)) else (mIdx * measureDivs)
        earlyLim = min(8, max(1, curBarDivs // 12))
        lateStart = curBarDivs - earlyLim
        midDyns = {orig[i].dynamic for i in idxs if earlyLim <= (orig[i].startDiv - barStart) < lateStart}
        if len(midDyns) != 1:
            continue
        barDyn = next(iter(midDyns))
        prevIdxs = byBar.get((instId, mIdx - 1), [])
        nextIdxs = byBar.get((instId, mIdx + 1), [])
        prevDyn = orig[prevIdxs[-1]].dynamic if prevIdxs else None
        nextDyn = orig[nextIdxs[0]].dynamic if nextIdxs else None
        for i in idxs:
            rel = orig[i].startDiv - barStart
            isEarlySpill = rel < earlyLim and prevDyn is not None and orig[i].dynamic == prevDyn != barDyn
            isLateSpill = rel >= lateStart and nextDyn is not None and orig[i].dynamic == nextDyn != barDyn
            if isEarlySpill or isLateSpill:
                out[i] = out[i].model_copy(update={"dynamic": barDyn})
    return out


def _scaleSlotsToDivisions(slots: list[QuantizedSlot], divisionsPerQuarter: int) -> list[QuantizedSlot]:
    if divisionsPerQuarter == DIVISIONS_PER_QUARTER:
        return slots
    ratio = float(divisionsPerQuarter) / float(DIVISIONS_PER_QUARTER)
    scaled: list[QuantizedSlot] = []
    for sl in slots:
        sNew = max(0, int(round(sl.startDiv * ratio)))
        eNew = max(sNew + 1, int(round(sl.endDiv * ratio)))
        scaled.append(sl.model_copy(update={"startDiv": sNew, "endDiv": eNew}))
    return scaled


def quantizeGraphDp(
    graph: CandidateNoteGraph,
    cfg: ConductorConfig | None = None,
    divisionsPerQuarter: int = DIVISIONS_PER_QUARTER,
) -> tuple[CandidateNoteGraph, list[GridName]]:
    """Zero-Loss Beat-Relative Per-Staff DP Rhythm Quantizer."""
    ccfg = cfg or ConductorConfig()
    secPerBeat, rawBts = _validateQuantizeInputs(graph, divisionsPerQuarter)
    useDynamic = len(rawBts) >= 2
    quarterBts, beatsPerMeasure = buildQuarterBeatTimes(
        rawBts,
        graph.timeSigNum,
        graph.timeSigDen,
        secPerBeat,
        downbeatBeatIndices=graph.downbeatBeatIndices or None,
        timeSigChanges=graph.timeSigChanges or None,
    )
    internalMeasureDivs = max(1, int(round(beatsPerMeasure * DIVISIONS_PER_QUARTER)))
    totalBeats = _computeTotalBeats(graph, useDynamic, secPerBeat, quarterBeatTimes=quarterBts)
    if not graph.notes:
        return graph, ["1/16"] * totalBeats
    divGrid: MeasureDivGrid | None = None
    if graph.timeSigChanges:
        minBpb = min(
            [beatsPerMeasure] + [beatsPerBarForMeter(c.timeSigNum, c.timeSigDen) for c in graph.timeSigChanges]
        )
        nEst = max(
            1,
            int(math.ceil(float(totalBeats) / max(0.5, minBpb))) + 4,
            max(int(c.measureNumber) for c in graph.timeSigChanges) + 2,
        )
        divGrid = buildMeasureDivGrid(nEst, DIVISIONS_PER_QUARTER, graph.timeSigNum, graph.timeSigDen, graph.timeSigChanges)
    sustainSpans = sorted(
        (float(p.startSec), float(p.endSec))
        for p in graph.pedals
        if p.pedalType == "sustain"
        and math.isfinite(p.startSec)
        and math.isfinite(p.endSec)
        and p.endSec > p.startSec
    )
    byInst: dict[str, list[NoteEvent]] = {}
    for n in graph.notes:
        byInst.setdefault(n.instrumentId, []).append(n)
    sortedInsts = sorted(byInst.keys())
    pairMap = resolvePairedHandMap(sortedInsts)
    ornById = {o.ornamentId: o for o in graph.ornaments}
    if pairMap:
        partnerNormals = {iid: _partitionStaffOrnamentNotes(byInst[iid], ornById)[0] for iid in pairMap}
        prePartner = precomputeBilateralPartnerGrids(
            partnerNormals,
            pairMap,
            graph.tempoBpm,
            totalBeats,
            ccfg,
            quarterBts if useDynamic else None,
        )
    else:
        prePartner = {}
    allSlotPairs: list[tuple[QuantizedSlot, float]] = []
    primaryGrids: list[GridName] = ["1/16"] * totalBeats
    for idxI, instId in enumerate(sortedInsts):
        pId = pairMap.get(instId)
        pGrids, pAtts = prePartner.get(pId, (None, None)) if pId is not None else (None, None)
        staffPairs, beatGrids = _quantizeInstrumentStaff(
            byInst[instId],
            graph,
            quarterBts,
            totalBeats,
            internalMeasureDivs,
            secPerBeat,
            useDynamic,
            sustainSpans if isPedaledInstrumentId(instId) else [],
            ccfg,
            partnerBeatGrids=pGrids,
            partnerBeatAttacks=pAtts,
            divGrid=divGrid,
        )
        if idxI == 0:
            primaryGrids = beatGrids
        allSlotPairs.extend(staffPairs)
    if {"piano_rh", "piano_lh"}.issubset(set(sortedInsts)):
        allSlots = _dedupPianoCrossHandSlots(allSlotPairs, splitPitch=resolveLocalSplitPitch(graph))
    else:
        allSlots = [sl for sl, _ in allSlotPairs]
    allSlots.sort(key=lambda s: (s.instrumentId, s.voice, s.startDiv, -s.midiPitch, -s.endDiv))
    allSlots = _scaleSlotsToDivisions(
        _alignBarBoundarySlotDynamics(allSlots, internalMeasureDivs, divGrid=divGrid),
        divisionsPerQuarter,
    )
    return graph.model_copy(update={"quantizedSlots": allSlots}), primaryGrids


def splitSlotAcrossBarlines(
    slot: QuantizedSlot,
    measureDivs: int,
    totalMeasures: int,
    divGrid: MeasureDivGrid | None = None,
) -> list[BarlineSegment]:
    """Deterministically split any quantized note slot crossing barlines with exact tie flags."""
    if measureDivs <= 0:
        raise ValueError(f"measureDivs must be > 0, got {measureDivs!r}")
    if totalMeasures <= 0:
        return []
    segs: list[BarlineSegment] = []
    origStart = max(0, int(slot.startDiv))
    cur = origStart
    end = max(origStart + 1, int(slot.endDiv))
    nLimit = min(totalMeasures, len(divGrid.measureStartDivs)) if divGrid is not None else totalMeasures
    while cur < end:
        if divGrid is not None:
            if cur >= divGrid.totalDivs:
                break
            mIdx, _ = divToMeasureAndRel(cur, divGrid)
            if mIdx >= nLimit:
                break
            barStart = divGrid.measureStartDivs[mIdx]
            barEnd = barStart + divGrid.measureDivsList[mIdx]
        else:
            mIdx = cur // measureDivs
            if mIdx >= nLimit:
                break
            barStart = mIdx * measureDivs
            barEnd = barStart + measureDivs
        segEnd = min(end, barEnd)
        segs.append(
            BarlineSegment(
                measureIndex=mIdx,
                startDiv=cur - barStart,
                endDiv=segEnd - barStart,
                midiPitch=slot.midiPitch,
                tiedFromPrev=cur > origStart,
                tiedToNext=segEnd < end and (mIdx + 1) < nLimit,
                dynamic=slot.dynamic,
                articulation=slot.articulation,
                gridName=slot.gridName,
                velocity=slot.velocity,
            )
        )
        cur = segEnd
    return segs
