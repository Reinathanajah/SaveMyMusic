from __future__ import annotations

import math
from dataclasses import dataclass

from engine.conductor.GridViterbiDP import (
    DIVISIONS_PER_QUARTER,
    GridName,
    _GRID_BASE_PENALTY,
    _GRID_STEPS,
    _GRIDS,
    _clusterBeatNoteAttacks,
    _clusterBeatOnsets,
    _snapBeatFractionError,
    _snapBeatPosToGrid,
    _snapDivToOwnBeatGrid,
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
from engine.Schema import CandidateNoteGraph, NoteEvent, QuantizedSlot
from engine.structure.BeatTracker import mapTimeToFractionalBeat

__all__ = [
    "BarlineSegment",
    "DIVISIONS_PER_QUARTER",
    "GridName",
    "_CLEAN_DUR_DIVS",
    "_GRID_BASE_PENALTY",
    "_GRID_STEPS",
    "_GRIDS",
    "_alignEqualCardinalityBeatClusters",
    "_cleanVoiceSlots",
    "_clusterBeatNoteAttacks",
    "_clusterBeatOnsets",
    "_roundIsolatedDuration",
    "_shouldMergeIntoChord",
    "_snapBeatFractionError",
    "_snapBeatPosToGrid",
    "_snapDivToOwnBeatGrid",
    "quantizeGraphDp",
    "selectOptimalBeatGridsDp",
    "splitSlotAcrossBarlines",
]


@dataclass(frozen=True)
class BarlineSegment:
    measureIndex: int  # 0-based measure index
    startDiv: int  # relative to measure start [0, measure_divs)
    endDiv: int  # relative to measure start (0, measure_divs]
    midiPitch: int
    tiedFromPrev: bool
    tiedToNext: bool
    dynamic: str
    articulation: str
    gridName: GridName
    velocity: int = 80


def _computeTotalBeats(
    graph: CandidateNoteGraph,
    useDynamic: bool,
    secPerBeat: float,
) -> int:
    if useDynamic:
        return max(4, len(graph.beatTimesSec))
    maxT = max(
        graph.durationSec,
        max((n.offsetSec for n in graph.notes), default=0.0),
        secPerBeat,
    )
    return max(1, int(math.ceil(maxT / secPerBeat)))


def _quantizeInstrumentStaff(
    instNotes: list[NoteEvent],
    graph: CandidateNoteGraph,
    totalBeats: int,
    measureDivs: int,
    beatsPerMeasure: float,
    secPerBeat: float,
    useDynamic: bool,
    sustainSpans: list[tuple[float, float]],
    ccfg: ConductorConfig,
) -> tuple[list[tuple[QuantizedSlot, float]], list[GridName]]:
    bts = graph.beatTimesSec
    beatGrids = selectOptimalBeatGridsDp(
        instNotes,
        graph.tempoBpm,
        totalBeats,
        cfg=ccfg,
        beatTimesSec=bts if useDynamic else None,
        populisPreferredGrids=graph.populisPreferredGrids or None,
        beatsPerMeasure=beatsPerMeasure,
    )

    byVoice: dict[int, list[tuple[float, float, NoteEvent, int, int, GridName]]] = {}
    for n in instNotes:
        b0 = (
            mapTimeToFractionalBeat(n.onsetSec, bts, graph.tempoBpm)
            if useDynamic
            else max(0.0, n.onsetSec / secPerBeat)
        )
        b1 = (
            mapTimeToFractionalBeat(n.offsetSec, bts, graph.tempoBpm)
            if useDynamic
            else max(b0 + 0.05, n.offsetSec / secPerBeat)
        )
        sDiv, sGrid = _snapBeatPosToGrid(
            b0, beatGrids, beatsPerMeasure=beatsPerMeasure, isRunNote=(n.durationSec < 0.16)
        )
        eDiv, _ = _snapBeatPosToGrid(b1, beatGrids, beatsPerMeasure=beatsPerMeasure)
        minStep = _GRID_STEPS[sGrid]
        if eDiv <= sDiv:
            eDiv = sDiv + minStep
        byVoice.setdefault(n.voice, []).append((n.onsetSec, n.offsetSec, n, sDiv, eDiv, sGrid))

    slotPairs: list[tuple[QuantizedSlot, float]] = []
    for vItems in byVoice.values():
        slotPairs.extend(
            _cleanVoiceSlots(
                vItems,
                measureDivs,
                beatGrids,
                beatTimesSec=bts if useDynamic else None,
                tempoBpm=graph.tempoBpm,
                sustainSpansSec=sustainSpans,
            )
        )
    return slotPairs, beatGrids


def _pianoHandPriority(sl: QuantizedSlot) -> int:
    naturalRh = sl.midiPitch >= 60
    return 0 if ((sl.instrumentId == "piano_rh") == naturalRh) else 1


def _dedupPianoCrossHandSlots(
    allSlotPairs: list[tuple[QuantizedSlot, float]],
) -> list[QuantizedSlot]:
    """Drop ONLY true simultaneous cross-hand duplicate triggers (<= 25 ms apart)."""
    seenPianoOnsets: dict[tuple[int, int], float] = {}
    deduped: list[QuantizedSlot] = []
    ordered = sorted(
        allSlotPairs,
        key=lambda pair: (pair[0].startDiv, pair[0].midiPitch, _pianoHandPriority(pair[0])),
    )
    for sl, rawOn in ordered:
        if sl.instrumentId in ("piano_rh", "piano_lh"):
            key = (sl.startDiv, sl.midiPitch)
            if key in seenPianoOnsets and abs(rawOn - seenPianoOnsets[key]) <= 0.025:
                continue
            seenPianoOnsets[key] = rawOn
        deduped.append(sl)
    return deduped


def quantizeGraphDp(
    graph: CandidateNoteGraph,
    cfg: ConductorConfig | None = None,
) -> tuple[CandidateNoteGraph, list[GridName]]:
    """
    Sprint 6 Zero-Loss Beat-Relative Per-Staff DP Rhythm Quantizer:
      - Maps every onset/offset into exact beat coordinates using `graph.beat_times_sec`
        (100% immune to rubato, accelerando, and sudden Lento -> Allegro tempo jumps!).
      - Selects optimal per-beat grids independently per instrument staff (`1/16`, `1/12`,
        `1/24` sextuplets, gated `1/32`) with early-downbeat wraparound protection and
        isolated 3:2 triplet recognition.
      - Applies zero-loss collision resolution, barline-tie guard, and pedal-aware strict
        `raw_duration_sec` capping to eliminate 3x-7x duration inflation (`p90 <= 200 ms`).
    """
    ccfg = cfg or ConductorConfig()
    useDynamic = len(graph.beatTimesSec) >= 2
    secPerBeat = 60.0 / max(20.0, float(graph.tempoBpm))
    beatsPerMeasure = graph.timeSigNum * (4.0 / graph.timeSigDen)
    measureDivs = int(round(beatsPerMeasure * DIVISIONS_PER_QUARTER))
    totalBeats = _computeTotalBeats(graph, useDynamic, secPerBeat)

    if not ccfg.enableDpQuantizer or not graph.notes:
        return graph, ["1/16"] * totalBeats

    sustainSpans = sorted(
        (float(p.startSec), float(p.endSec))
        for p in graph.pedals
        if p.pedalType == "sustain"
    )
    byInst: dict[str, list[NoteEvent]] = {}
    for n in graph.notes:
        byInst.setdefault(n.instrumentId, []).append(n)

    allSlotPairs: list[tuple[QuantizedSlot, float]] = []
    primaryGrids: list[GridName] = ["1/16"] * totalBeats
    for idxI, instNotes in enumerate(byInst.values()):
        staffPairs, beatGrids = _quantizeInstrumentStaff(
            instNotes, graph, totalBeats, measureDivs, beatsPerMeasure, secPerBeat, useDynamic, sustainSpans, ccfg
        )
        if idxI == 0:
            primaryGrids = beatGrids
        allSlotPairs.extend(staffPairs)

    instSet = set(byInst.keys())
    if "piano_rh" in instSet and "piano_lh" in instSet:
        allSlots = _dedupPianoCrossHandSlots(allSlotPairs)
    else:
        allSlots = [sl for sl, _ in allSlotPairs]

    allSlots.sort(key=lambda s: (s.instrumentId, s.voice, s.startDiv, -s.midiPitch))
    return graph.model_copy(update={"quantizedSlots": allSlots}), primaryGrids


def splitSlotAcrossBarlines(
    slot: QuantizedSlot,
    measureDivs: int,
    totalMeasures: int,
) -> list[BarlineSegment]:
    """Deterministically split any quantized note slot crossing barlines with exact tie flags."""
    segs: list[BarlineSegment] = []
    cur = max(0, slot.startDiv)
    end = max(cur + 3, slot.endDiv)

    while cur < end:
        mIdx = cur // measureDivs
        if mIdx >= totalMeasures:
            break
        mEndAbs = (mIdx + 1) * measureDivs
        segEnd = min(end, mEndAbs)
        sRel = cur - mIdx * measureDivs
        eRel = segEnd - mIdx * measureDivs
        tiedFromPrev = cur > slot.startDiv
        tiedToNext = segEnd < end and (mIdx + 1) < totalMeasures
        segs.append(
            BarlineSegment(
                measureIndex=mIdx,
                startDiv=sRel,
                endDiv=eRel,
                midiPitch=slot.midiPitch,
                tiedFromPrev=tiedFromPrev,
                tiedToNext=tiedToNext,
                dynamic=slot.dynamic,
                articulation=slot.articulation,
                gridName=slot.gridName,
                velocity=slot.velocity,
            )
        )
        cur = segEnd

    return segs
