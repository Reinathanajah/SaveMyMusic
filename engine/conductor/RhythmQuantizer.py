from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

from engine.conductor.GridGateRules import alignNoteOnsetsWithCardPriors
from engine.conductor.GridViterbiDP import (
    DIVISIONS_PER_QUARTER,
    GridName,
    _GRID_BASE_PENALTY,
    _GRID_STEPS,
    _GRIDS,
    _clusterBeatNoteAttacks,
    _snapBeatFractionError,
    _snapBeatPosToGrid,
    _snapDivToOwnBeatGrid,
    precomputeBilateralPartnerGrids,
    resolvePairedHandMap,
    selectOptimalBeatGridsDp,
)
from engine.conductor.VoiceSlotCleaner import (
    _CLEAN_DUR_DIVS,
    _alignEqualCardinalityBeatClusters,
    _cleanVoiceSlots,
    _roundIsolatedDuration,
    _shouldMergeIntoChord,
)
from engine.Config import ConductorConfig
from engine.coupled.DomainFusionContract import resolveLocalSplitPitch
from engine.Schema import CandidateNoteGraph, GraceNoteSpec, NoteEvent, OrnamentEvent, QuantizedSlot
from engine.structure.BarGridSSOT import interpBeatTime, resolveBeatStepForMeter
from engine.structure.BeatTracker import mapTimeToFractionalBeat

__all__ = [
    "BarlineSegment", "DIVISIONS_PER_QUARTER", "GridName", "_CLEAN_DUR_DIVS",
    "_GRID_BASE_PENALTY", "_GRID_STEPS", "_GRIDS", "_alignEqualCardinalityBeatClusters",
    "_cleanVoiceSlots", "_clusterBeatNoteAttacks", "_roundIsolatedDuration", "_shouldMergeIntoChord",
    "_snapBeatFractionError", "_snapBeatPosToGrid", "_snapDivToOwnBeatGrid",
    "quantizeGraphDp", "selectOptimalBeatGridsDp", "splitSlotAcrossBarlines",
]

_PEDALED_INST_TOKENS: tuple[str, ...] = (
    "piano", "pno", "keyboard", "harp", "celesta", "harpsichord", "organ",
)


@dataclass(frozen=True)
class BarlineSegment:
    measureIndex: int  # 0-based measure index
    startDiv: int  # relative to measure start `[0, measureDivs)`
    endDiv: int  # relative to measure start `(0, measureDivs]`
    midiPitch: int
    tiedFromPrev: bool
    tiedToNext: bool
    dynamic: str
    articulation: str
    gridName: GridName
    velocity: int = 80
    isAdvisoryRedNote: bool = False


def _isPedaledInstrument(instrumentId: str) -> bool:
    """Return True only for keyboard/harp instruments physically affected by CC64 sustain."""
    low = instrumentId.lower()
    return any(tok in low for tok in _PEDALED_INST_TOKENS)


def _validateQuantizeInputs(graph: CandidateNoteGraph, divisionsPerQuarter: int) -> tuple[float, list[float]]:
    """Fail-loud validation for meter, tempo, `divisionsPerQuarter`, and monotonic `beatTimesSec`."""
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


def _normalizeBeatGridToQuarters(
    bts: list[float],
    timeSigNum: int,
    timeSigDen: int,
    secPerBeat: float,
    downbeatBeatIndices: list[int] | None = None,
) -> tuple[list[float], float, list[int] | None]:
    """
    Convert compound-meter beat grids (e.g., `6/8` dotted-quarter beats) into quarter-note
    beat timestamps preserving rubato so `measureDivs = timeSigNum * (4/timeSigDen) * divisions`
    aligns 1:1 with barlines.
    """
    quarterBeatsPerMeasure = float(timeSigNum) * (4.0 / float(timeSigDen))
    rawDbs = list(downbeatBeatIndices) if downbeatBeatIndices else None
    if len(bts) < 2:
        return bts, quarterBeatsPerMeasure, rawDbs
    stepBeats = resolveBeatStepForMeter(timeSigNum, timeSigDen, bts, secPerBeat, None)
    scaleToQuarter = quarterBeatsPerMeasure / max(0.25, stepBeats)
    if abs(scaleToQuarter - 1.0) <= 1e-4:
        return bts, quarterBeatsPerMeasure, rawDbs
    nQuarterSteps = max(2, int(math.floor((len(bts) - 1) * scaleToQuarter)) + 1)
    qBts = [interpBeatTime(bts, k / scaleToQuarter, secPerBeat) for k in range(nQuarterSteps)]
    scaledDbs = [int(round(db * scaleToQuarter)) for db in rawDbs] if rawDbs is not None else None
    return qBts, quarterBeatsPerMeasure, scaledDbs


def _computeTotalBeats(
    graph: CandidateNoteGraph,
    useDynamic: bool,
    secPerBeat: float,
    quarterBeatTimes: list[float] | None = None,
) -> int:
    """Compute full piece beat span including trailing notes past `beatTimesSec[-1]`."""
    bts = quarterBeatTimes if quarterBeatTimes is not None else list(graph.beatTimesSec)
    maxT = max(
        float(graph.durationSec),
        max((float(n.offsetSec) for n in graph.notes), default=0.0),
        secPerBeat,
    )
    if useDynamic and len(bts) >= 2:
        tailBeat = mapTimeToFractionalBeat(maxT, bts, graph.tempoBpm)
        return max(4, len(bts), int(math.ceil(tailBeat)))
    return max(1, int(math.ceil(maxT / secPerBeat)))


def _packCadenzaOrnamentSlots(
    cadNotes: list[NoteEvent],
    orn: OrnamentEvent,
    measureDivs: int,
) -> list[tuple[QuantizedSlot, float]]:
    ordered = sorted(cadNotes, key=lambda n: (n.onsetSec, n.midiPitch))
    if not ordered:
        return []
    barStartDiv = max(0, (int(orn.barNumber) - 1) * measureDivs)
    barEndDiv = barStartDiv + measureDivs
    t0, tSpan = float(orn.startSec), max(0.05, float(orn.endSec) - float(orn.startSec))
    out: list[tuple[QuantizedSlot, float]] = []
    for idx, n in enumerate(ordered):
        rel = max(0.0, min(0.999, (float(n.onsetSec) - t0) / tSpan))
        sDiv = min(barEndDiv - 1, barStartDiv + int(round(rel * max(1, measureDivs - 1))))
        if idx + 1 < len(ordered):
            nxtRel = max(rel, min(1.0, (float(ordered[idx + 1].onsetSec) - t0) / tSpan))
            eDiv = max(sDiv + 1, min(barEndDiv, barStartDiv + int(round(nxtRel * measureDivs))))
        else:
            eDiv = barEndDiv
        sl = QuantizedSlot(
            instrumentId=n.instrumentId, voice=n.voice, midiPitch=n.midiPitch,
            startDiv=sDiv, endDiv=eDiv, gridName="1/32", dynamic=n.dynamic,
            articulation="none", velocity=n.velocity, isAdvisoryRedNote=n.isAdvisoryRedNote,
            ornamentId=orn.ornamentId, isCueSized=True,
        )
        out.append((sl, float(n.onsetSec)))
    return out


def _localSpbAt(tSec: float, quarterBts: list[float] | None, fallbackSpb: float) -> float:
    if not quarterBts or len(quarterBts) < 2:
        return fallbackSpb
    idx = max(0, min(len(quarterBts) - 2, bisect.bisect_right(quarterBts, tSec) - 1))
    dt = float(quarterBts[idx + 1]) - float(quarterBts[idx])
    return dt if 0.12 <= dt <= 3.0 else fallbackSpb


def _findGraceHostIndex(
    updated: list[tuple[QuantizedSlot, float]], gNote: NoteEvent, orn: OrnamentEvent, maxDt: float,
) -> int:
    bestIdx, bestRank = -1, (2, 2, 999.0)
    for idx, (sl, rawOn) in enumerate(updated):
        if sl.startDiv < 0 or sl.instrumentId != gNote.instrumentId:
            continue
        dt = abs(rawOn - float(orn.anchorOnsetSec))
        if dt <= maxDt:
            rank = (0 if sl.voice == gNote.voice else 1, 0 if (orn.auxPitch is None or sl.midiPitch == orn.auxPitch) else 1, dt)
            if rank < bestRank:
                bestRank, bestIdx = rank, idx
    return bestIdx


def _fallbackGraceSlot(
    gNote: NoteEvent, secPerBeat: float, quarterBts: list[float] | None,
    beatGrids: list[GridName] | None, beatsPerMeasure: float, tempoBpm: float, useDynamic: bool,
) -> tuple[QuantizedSlot, float]:
    b0 = max(0.0, mapTimeToFractionalBeat(gNote.onsetSec, quarterBts, tempoBpm)) if (useDynamic and quarterBts) else max(0.0, float(gNote.onsetSec) / max(1e-4, secPerBeat))
    if beatGrids:
        sDiv, sGrid = _snapBeatPosToGrid(b0, beatGrids, beatsPerMeasure=beatsPerMeasure, isRunNote=True)
        step = _GRID_STEPS[sGrid]
    else:
        sGrid, step = "1/16", _GRID_STEPS["1/16"]
        sDiv = max(0, int(round(b0 * DIVISIONS_PER_QUARTER / float(step))) * step)
    sl = QuantizedSlot(
        instrumentId=gNote.instrumentId, voice=gNote.voice, midiPitch=gNote.midiPitch,
        startDiv=sDiv, endDiv=sDiv + step, gridName=sGrid, dynamic=gNote.dynamic,
        articulation="none", velocity=gNote.velocity, isAdvisoryRedNote=gNote.isAdvisoryRedNote,
    )
    return sl, float(gNote.onsetSec)


def _attachLeadingGraces(
    slotPairs: list[tuple[QuantizedSlot, float]], graceEntries: list[tuple[NoteEvent, OrnamentEvent]],
    secPerBeat: float = 0.5, quarterBts: list[float] | None = None, beatGrids: list[GridName] | None = None,
    beatsPerMeasure: float = 4.0, tempoBpm: float = 120.0, useDynamic: bool = False,
) -> list[tuple[QuantizedSlot, float]]:
    if not graceEntries:
        return slotPairs
    updated = list(slotPairs)
    for gNote, orn in graceEntries:
        localSpb = _localSpbAt(float(orn.anchorOnsetSec), quarterBts if useDynamic else None, secPerBeat)
        bestIdx = _findGraceHostIndex(updated, gNote, orn, min(0.38, 0.72 * localSpb))
        if bestIdx >= 0:
            hostSl, hostRaw = updated[bestIdx]
            spec = GraceNoteSpec(
                midiPitch=gNote.midiPitch, slash=bool(orn.slash), velocity=gNote.velocity,
                onsetSec=round(float(gNote.onsetSec), 4), durationSec=round(max(0.01, gNote.durationSec), 4),
            )
            graces = sorted([*hostSl.leadingGraces, spec], key=lambda g: (g.onsetSec, g.midiPitch))
            updated[bestIdx] = (hostSl.model_copy(update={"leadingGraces": graces}), hostRaw)
        else:
            updated.append(_fallbackGraceSlot(gNote, secPerBeat, quarterBts, beatGrids, beatsPerMeasure, tempoBpm, useDynamic))
    return updated


def _partitionStaffOrnamentNotes(
    instNotes: list[NoteEvent], ornById: dict[str, OrnamentEvent],
) -> tuple[list[NoteEvent], dict[tuple[str, int, int, float], OrnamentEvent], list[tuple[NoteEvent, OrnamentEvent]], dict[str, list[NoteEvent]]]:
    normalNotes: list[NoteEvent] = []
    arpMetaByKey: dict[tuple[str, int, int, float], OrnamentEvent] = {}
    graceEntries: list[tuple[NoteEvent, OrnamentEvent]] = []
    cadById: dict[str, list[NoteEvent]] = {}
    for n in instNotes:
        orn = ornById.get(n.ornamentId) if n.ornamentId else None
        if orn is not None and orn.ornamentType == "cadenza_fioritura":
            cadById.setdefault(orn.ornamentId, []).append(n)
        elif orn is not None and orn.ornamentType in ("acciaccatura", "appoggiatura"):
            graceEntries.append((n, orn))
        elif orn is not None and orn.ornamentType == "arpeggiate":
            anc = float(orn.anchorOnsetSec)
            newOff = max(anc + 0.04, float(n.offsetSec))
            aligned = n.model_copy(update={"onsetSec": anc, "offsetSec": newOff, "rawDurationSec": round(newOff - anc, 4)})
            normalNotes.append(aligned)
            arpMetaByKey[(n.instrumentId, n.voice, n.midiPitch, round(anc, 4))] = orn
        else:
            normalNotes.append(n)
    return normalNotes, arpMetaByKey, graceEntries, cadById


def _stampCleanedSlotMetadata(
    cleaned: list[tuple[QuantizedSlot, float]],
    redNoteKeys: set[tuple[str, int, int, float]],
    arpMetaByKey: dict[tuple[str, int, int, float], OrnamentEvent],
) -> list[tuple[QuantizedSlot, float]]:
    out: list[tuple[QuantizedSlot, float]] = []
    for sl, rawOn in cleaned:
        key = (sl.instrumentId, sl.voice, sl.midiPitch, round(rawOn, 4))
        upd: dict[str, object] = {}
        if key in redNoteKeys:
            upd["isAdvisoryRedNote"] = True
        arpOrn = arpMetaByKey.get(key)
        if arpOrn is not None:
            upd["ornamentId"] = arpOrn.ornamentId
            upd["arpeggiateDirection"] = arpOrn.direction
            upd["arpeggiateNumber"] = 1
        out.append((sl.model_copy(update=upd) if upd else sl, rawOn))
    return out


def _quantizeInstrumentStaff(
    instNotes: list[NoteEvent], graph: CandidateNoteGraph, quarterBts: list[float],
    totalBeats: int, measureDivs: int, beatsPerMeasure: float, secPerBeat: float,
    useDynamic: bool, sustainSpans: list[tuple[float, float]], ccfg: ConductorConfig,
    scaledDownbeats: list[int] | None = None, partnerBeatGrids: list[GridName] | None = None,
    partnerBeatAttacks: list[list[float]] | None = None,
    barNodeGridPriors: dict[int, dict[str, float]] | None = None,
    barNodeCardPriors: dict[int, float] | None = None,
    bh1PairProbs: dict[tuple[int, int], float] | None = None,
) -> tuple[list[tuple[QuantizedSlot, float]], list[GridName]]:
    ornById = {o.ornamentId: o for o in graph.ornaments}
    normalNotes, arpMetaByKey, graceEntries, cadById = _partitionStaffOrnamentNotes(instNotes, ornById)
    beatGrids = selectOptimalBeatGridsDp(
        normalNotes, graph.tempoBpm, totalBeats, cfg=ccfg, beatTimesSec=quarterBts if useDynamic else None,
        populisPreferredGrids=graph.populisPreferredGrids or None, beatsPerMeasure=beatsPerMeasure,
        downbeatBeatIndices=scaledDownbeats, partnerBeatGrids=partnerBeatGrids, partnerBeatAttacks=partnerBeatAttacks,
        barNodeGridPriors=barNodeGridPriors, barNodeChordCardPriors=barNodeCardPriors, bh1PairProbs=bh1PairProbs,
    )
    alignedOn = alignNoteOnsetsWithCardPriors(
        normalNotes, barNodeCardPriors, quarterBts, graph.tempoBpm, secPerBeat, useDynamic, beatsPerMeasure, scaledDownbeats,
        bh1PairProbs=bh1PairProbs,
    ) if barNodeCardPriors else {}
    redNoteKeys = {(n.instrumentId, n.voice, n.midiPitch, round(float(n.onsetSec), 4)) for n in normalNotes if n.isAdvisoryRedNote}
    byVoice: dict[int, list[tuple[float, float, NoteEvent, int, int, GridName]]] = {}
    for nIdx, n in enumerate(normalNotes):
        effOn = alignedOn.get(nIdx, n.onsetSec)
        b0 = max(0.0, mapTimeToFractionalBeat(effOn, quarterBts, graph.tempoBpm)) if useDynamic else max(0.0, effOn / secPerBeat)
        b1 = max(b0 + 1e-4, mapTimeToFractionalBeat(n.offsetSec, quarterBts, graph.tempoBpm) if useDynamic else (n.offsetSec / secPerBeat))
        sDiv, sGrid = _snapBeatPosToGrid(b0, beatGrids, beatsPerMeasure=beatsPerMeasure, isRunNote=((b1 - b0) < 0.35))
        eDiv, _ = _snapBeatPosToGrid(b1, beatGrids, beatsPerMeasure=beatsPerMeasure)
        byVoice.setdefault(n.voice, []).append((effOn, n.offsetSec, n, sDiv, max(sDiv + _GRID_STEPS[sGrid], eDiv), sGrid))

    slotPairs: list[tuple[QuantizedSlot, float]] = []
    for vItems in byVoice.values():
        cleaned = _cleanVoiceSlots(
            vItems, measureDivs, beatGrids, beatTimesSec=quarterBts if useDynamic else None,
            tempoBpm=graph.tempoBpm, sustainSpansSec=sustainSpans, softDnaSummary=graph.softDnaSummary,
        )
        slotPairs.extend(_stampCleanedSlotMetadata(cleaned, redNoteKeys, arpMetaByKey))
    slotPairs = _attachLeadingGraces(
        slotPairs, graceEntries, secPerBeat=secPerBeat, quarterBts=quarterBts,
        beatGrids=beatGrids, beatsPerMeasure=beatsPerMeasure, tempoBpm=graph.tempoBpm, useDynamic=useDynamic,
    )
    for cadId, cNotes in cadById.items():
        slotPairs.extend(_packCadenzaOrnamentSlots(cNotes, ornById[cadId], measureDivs))
    return slotPairs, beatGrids


def _pianoHandPriority(sl: QuantizedSlot, splitPitch: float = 60.0) -> int:
    naturalRh = float(sl.midiPitch) >= float(splitPitch)
    return 0 if ((sl.instrumentId == "piano_rh") == naturalRh) else 1


def _dedupPianoCrossHandSlots(
    allSlotPairs: list[tuple[QuantizedSlot, float]],
    splitPitch: float = 60.0,
) -> list[QuantizedSlot]:
    """
    Drop ONLY true simultaneous CROSS-HAND duplicate triggers (`<= 25 ms` apart between
    `piano_rh` and `piano_lh`), while preserving valid same-hand polyphonic voice unisons.
    """
    seenCrossHand: dict[tuple[int, int], list[tuple[str, float, int]]] = {}
    deduped: list[QuantizedSlot] = []
    ordered = sorted(
        allSlotPairs,
        key=lambda p: (p[0].startDiv, p[0].midiPitch, _pianoHandPriority(p[0], splitPitch), p[0].voice, -p[0].endDiv, p[1]),
    )
    for sl, rawOn in ordered:
        if sl.instrumentId in ("piano_rh", "piano_lh"):
            key = (sl.startDiv, sl.midiPitch)
            prior = seenCrossHand.get(key, ())
            slDur = sl.endDiv - sl.startDiv
            isFastTupletStart = sl.gridName in ("1/24", "1/12") and slDur <= 8
            isDup = any(
                oInst != sl.instrumentId and abs(rawOn - oOn) <= 0.025 and not (isFastTupletStart and oDur >= 18)
                for oInst, oOn, oDur in prior
            )
            if isDup:
                continue
            seenCrossHand.setdefault(key, []).append((sl.instrumentId, rawOn, slDur))
        deduped.append(sl)
    return deduped


def _fixOneBarBoundaryDynamics(
    orig: list[QuantizedSlot],
    out: list[QuantizedSlot],
    idxs: list[int],
    prevIdxs: list[int],
    nextIdxs: list[int],
    measureDivs: int,
    earlyLim: int,
) -> None:
    if len(idxs) < 2:
        return
    lateStart = measureDivs - earlyLim
    midDyns = {orig[i].dynamic for i in idxs if earlyLim <= (orig[i].startDiv % measureDivs) < lateStart}
    if len(midDyns) != 1:
        return
    barDyn = next(iter(midDyns))
    prevDyn = orig[prevIdxs[-1]].dynamic if prevIdxs else None
    nextDyn = orig[nextIdxs[0]].dynamic if nextIdxs else None
    for i in idxs:
        rel = orig[i].startDiv % measureDivs
        if (rel < earlyLim and prevDyn is not None and orig[i].dynamic == prevDyn != barDyn) or (
            rel >= lateStart and nextDyn is not None and orig[i].dynamic == nextDyn != barDyn
        ):
            out[i] = out[i].model_copy(update={"dynamic": barDyn})


def _alignBarBoundarySlotDynamics(
    slots: list[QuantizedSlot],
    measureDivs: int,
) -> list[QuantizedSlot]:
    """
    Snap ONLY tight quantization boundary-spill slots (`<= 4` divs from barline carrying an
    adjacent bar's dynamic) using chronological bar ordering and an immutable snapshot so
    genuine Beat-1/Beat-4 crescendos and subito markings are never erased.
    """
    if not slots or measureDivs <= 0:
        return slots
    byBar: dict[tuple[str, int], list[int]] = {}
    for idx, sl in enumerate(slots):
        byBar.setdefault((sl.instrumentId, sl.startDiv // measureDivs), []).append(idx)
    for idxs in byBar.values():
        idxs.sort(key=lambda i: (slots[i].startDiv, slots[i].voice, -slots[i].midiPitch))

    orig = list(slots)
    out = list(slots)
    earlyLim = min(8, max(1, measureDivs // 12))
    for (instId, mIdx), idxs in sorted(byBar.items()):
        _fixOneBarBoundaryDynamics(
            orig, out, idxs, byBar.get((instId, mIdx - 1), []), byBar.get((instId, mIdx + 1), []), measureDivs, earlyLim
        )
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


def _extractSustainSpans(pedals: list) -> list[tuple[float, float]]:
    return sorted(
        (float(p.startSec), float(p.endSec))
        for p in pedals
        if p.pedalType == "sustain" and math.isfinite(p.startSec) and math.isfinite(p.endSec) and p.endSec > p.startSec
    )


def _extractBarNodePriors(graph: CandidateNoteGraph) -> tuple[dict[int, dict[str, float]] | None, dict[int, float] | None]:
    bp = graph.barNodePriors
    return (None, None) if bp is None else (bp.gridBiases or None, bp.chordCardPriors or None)


def _buildPrePartnerGrids(
    byInst: dict[str, list[NoteEvent]], runInsts: list[str], pairMap: dict[str, str],
    graph: CandidateNoteGraph, quarterBts: list[float], scaledDownbeats: list[int] | None,
    totalBeats: int, beatsPerMeasure: float, useDynamic: bool, ccfg: ConductorConfig,
    bnGridPriors: dict[int, dict[str, float]] | None, bnCardPriors: dict[int, float] | None,
    targetInstIds: set[str] | None, bh1PairProbs: dict[tuple[int, int], float] | None = None,
) -> dict[str, tuple[list[GridName], list[list[float]]]]:
    needPre = {pairMap[i]: i for i in runInsts if i in pairMap} if targetInstIds else pairMap
    if not needPre:
        return {}
    ornById = {o.ornamentId: o for o in graph.ornaments}
    normByInst = {iid: _partitionStaffOrnamentNotes(byInst[iid], ornById)[0] for iid in needPre}
    return precomputeBilateralPartnerGrids(
        normByInst, needPre, graph.tempoBpm, totalBeats, ccfg,
        quarterBts if useDynamic else None, graph.populisPreferredGrids or None,
        beatsPerMeasure, scaledDownbeats, barNodeGridPriors=bnGridPriors,
        barNodeChordCardPriors=bnCardPriors, bh1PairProbs=bh1PairProbs,
    )


def _quantizeAllStaves(
    graph: CandidateNoteGraph, quarterBts: list[float], scaledDownbeats: list[int] | None,
    totalBeats: int, internalMeasureDivs: int, beatsPerMeasure: float, secPerBeat: float,
    useDynamic: bool, sustainSpans: list[tuple[float, float]], ccfg: ConductorConfig,
    targetInstIds: set[str] | None = None, bh1PairProbs: dict[tuple[int, int], float] | None = None,
) -> tuple[list[QuantizedSlot], list[GridName]]:
    byInst: dict[str, list[NoteEvent]] = {}
    for n in graph.notes:
        byInst.setdefault(n.instrumentId, []).append(n)
    sortedInsts = sorted(byInst.keys())
    runInsts = [i for i in sortedInsts if i in targetInstIds] if targetInstIds else sortedInsts
    pairMap = resolvePairedHandMap(sortedInsts)
    bnGridPriors, bnCardPriors = _extractBarNodePriors(graph)
    prePartner = _buildPrePartnerGrids(
        byInst, runInsts, pairMap, graph, quarterBts, scaledDownbeats,
        totalBeats, beatsPerMeasure, useDynamic, ccfg, bnGridPriors, bnCardPriors, targetInstIds, bh1PairProbs=bh1PairProbs,
    )
    allSlotPairs: list[tuple[QuantizedSlot, float]] = []
    primaryGrids: list[GridName] = ["1/16"] * totalBeats
    for idxI, instId in enumerate(runInsts):
        pId = pairMap.get(instId)
        pGrids, pAtts = prePartner.get(pId, (None, None)) if pId is not None else (None, None)
        staffPairs, beatGrids = _quantizeInstrumentStaff(
            byInst[instId], graph, quarterBts, totalBeats, internalMeasureDivs, beatsPerMeasure, secPerBeat,
            useDynamic, sustainSpans if _isPedaledInstrument(instId) else [], ccfg,
            scaledDownbeats=scaledDownbeats, partnerBeatGrids=pGrids, partnerBeatAttacks=pAtts,
            barNodeGridPriors=bnGridPriors, barNodeCardPriors=bnCardPriors, bh1PairProbs=bh1PairProbs,
        )
        if idxI == 0:
            primaryGrids = beatGrids
        allSlotPairs.extend(staffPairs)
    if {"piano_rh", "piano_lh"}.issubset(set(runInsts)):
        return _dedupPianoCrossHandSlots(allSlotPairs, splitPitch=resolveLocalSplitPitch(0, graph)), primaryGrids
    return [sl for sl, _ in allSlotPairs], primaryGrids


def quantizeGraphDp(
    graph: CandidateNoteGraph, cfg: ConductorConfig | None = None,
    divisionsPerQuarter: int = DIVISIONS_PER_QUARTER, targetInstIds: set[str] | None = None,
    bh1PairProbs: dict[tuple[int, int], float] | None = None,
) -> tuple[CandidateNoteGraph, list[GridName]]:
    """Sprint 6 Zero-Loss Beat-Relative Per-Staff DP Rhythm Quantizer."""
    ccfg = cfg or ConductorConfig()
    secPerBeat, rawBts = _validateQuantizeInputs(graph, divisionsPerQuarter)
    useDynamic = len(rawBts) >= 2
    quarterBts, beatsPerMeasure, scaledDownbeats = _normalizeBeatGridToQuarters(
        rawBts, graph.timeSigNum, graph.timeSigDen, secPerBeat, graph.downbeatBeatIndices,
    )
    internalMeasureDivs = max(1, int(round(beatsPerMeasure * DIVISIONS_PER_QUARTER)))
    totalBeats = _computeTotalBeats(graph, useDynamic, secPerBeat, quarterBeatTimes=quarterBts)
    if not ccfg.enableDpQuantizer or not graph.notes:
        return graph, ["1/16"] * totalBeats
    sustainSpans = _extractSustainSpans(graph.pedals)
    allSlots, primaryGrids = _quantizeAllStaves(
        graph, quarterBts, scaledDownbeats, totalBeats, internalMeasureDivs, beatsPerMeasure,
        secPerBeat, useDynamic, sustainSpans, ccfg, targetInstIds=targetInstIds, bh1PairProbs=bh1PairProbs,
    )
    allSlots.sort(key=lambda s: (s.instrumentId, s.voice, s.startDiv, -s.midiPitch, -s.endDiv, bool(s.isAdvisoryRedNote)))
    allSlots = _scaleSlotsToDivisions(_alignBarBoundarySlotDynamics(allSlots, internalMeasureDivs), divisionsPerQuarter)
    return graph.model_copy(update={"quantizedSlots": allSlots}), primaryGrids


def splitSlotAcrossBarlines(slot: QuantizedSlot, measureDivs: int, totalMeasures: int) -> list[BarlineSegment]:
    """Deterministically split any quantized note slot crossing barlines with exact tie flags."""
    if measureDivs <= 0:
        raise ValueError(f"measureDivs must be > 0, got {measureDivs!r}")
    if totalMeasures <= 0:
        return []
    segs: list[BarlineSegment] = []
    origStart = max(0, int(slot.startDiv))
    cur, end = origStart, max(origStart + 1, int(slot.endDiv))
    while cur < end:
        mIdx = cur // measureDivs
        if mIdx >= totalMeasures:
            break
        segEnd = min(end, (mIdx + 1) * measureDivs)
        segs.append(BarlineSegment(
            measureIndex=mIdx, startDiv=cur - mIdx * measureDivs, endDiv=segEnd - mIdx * measureDivs,
            midiPitch=slot.midiPitch, tiedFromPrev=cur > origStart,
            tiedToNext=segEnd < end and (mIdx + 1) < totalMeasures, dynamic=slot.dynamic,
            articulation=slot.articulation, gridName=slot.gridName,
            velocity=slot.velocity, isAdvisoryRedNote=slot.isAdvisoryRedNote,
        ))
        cur = segEnd
    return segs
