"""Phrase-dynamics and voicing velocity shaper for solo piano."""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from pydantic import Field

from engine.conductor.ChordClusterSSOT import clusterNotesByOnset
from engine.conductor.RoutingPolicy import (
    EnsembleTier,
    FeatureRoutingPlan,
    InstrumentArchetype,
    PitchFrontendMode,
    classifyInstrumentArchetype,
    planFeatureRouting,
)
from engine.coupled.PosteriorAttributeFuser import fuseVelocityA9A20, indexPosteriorsByPitch, matchPosteriorRecord
from engine.coupled.StateTensor import StateTensor
from engine.ingress.FFmpegLoader import toMonoFiniteFloat32
from engine.Schema import CamelModel, CandidateNoteGraph, InstrumentationPreset, NoteEvent
from engine.structure.BarGridSSOT import canonicalBarBeatRanges, canonicalBarBoundsFromGraph, canonicalMedianBeatsPerBar
from engine.synthesis.PhraseDynamics import estimatePhraseDynamics

__all__ = [
    "EnsembleTier",
    "FeatureRoutingPlan",
    "GlobalControllerReport",
    "InstrumentArchetype",
    "PitchFrontendMode",
    "classifyInstrumentArchetype",
    "planFeatureRouting",
    "runGlobalController",
]


class GlobalControllerReport(CamelModel):
    """Minimal telemetry from `GlobalController`."""

    totalBars: int = Field(default=0, ge=0)
    totalBeats: int = Field(default=0, ge=0)
    printedDynamicChanges: int = Field(default=0, ge=0)
    velocitySpreadP90P10: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)


def _flagGroupTopVoices(indices: list[int], notes: list[NoteEvent], out: list[bool]) -> None:
    ordered = sorted(indices, key=lambda i: (notes[i].onsetSec, -notes[i].midiPitch))
    for cluster in clusterNotesByOnset(ordered, windowSec=0.032, onsetKey=lambda i: notes[i].onsetSec):
        maxPitch = max(notes[i].midiPitch for i in cluster)
        for i in cluster:
            if notes[i].midiPitch == maxPitch:
                out[i] = True


def _flagTopVoiceNotes(notes: list[NoteEvent], isMultiInst: bool = False) -> list[bool]:
    isTopVoice = [False] * len(notes)
    if not notes:
        return isTopVoice
    if isMultiInst:
        byInst: dict[str, list[int]] = {}
        for idx, n in enumerate(notes):
            byInst.setdefault(n.instrumentId, []).append(idx)
        for idxs in byInst.values():
            _flagGroupTopVoices(idxs, notes, isTopVoice)
    else:
        _flagGroupTopVoices(list(range(len(notes))), notes, isTopVoice)
    return isTopVoice


def _noteVoicingDelta(instrumentId: str, isTop: bool, isTwoHandPiano: bool) -> float:
    if isTwoHandPiano:
        if isTop:
            return 3.0
        return 1.0 if instrumentId.endswith("_rh") else 0.0
    return 2.0 if isTop else 0.0


def _noteBeatIndex(
    onsetSec: float,
    beatStarts: np.ndarray,
    beatSpans: list[tuple[float, float]],
    maxIdx: int,
) -> int:
    if not beatSpans or maxIdx < 0:
        return 0
    kBeat = max(0, min(maxIdx, int(np.searchsorted(beatStarts, onsetSec, side="right")) - 1))
    if kBeat + 1 < len(beatSpans):
        bT0, bT1 = beatSpans[kBeat]
        if onsetSec >= bT1 - 0.045 * max(0.05, bT1 - bT0):
            kBeat = min(maxIdx, kBeat + 1)
    return kBeat


def _validateBeatSpansAndRms(beatSpans: list[tuple[float, float]], smoothBeatRmsDb: np.ndarray) -> None:
    if not np.all(np.isfinite(smoothBeatRmsDb)):
        raise ValueError("Non-finite value in smoothBeatRmsDb")
    prevStart = -math.inf
    for t0, t1 in beatSpans:
        if not (math.isfinite(t0) and math.isfinite(t1)) or t1 < t0 or t0 < prevStart:
            raise ValueError(f"beatSpans must be finite and monotonically non-decreasing, got ({t0}, {t1})")
        prevStart = t0


def _shapeConnectedNoteVelocities(
    ergNotes: list[NoteEvent],
    beatSpans: list[tuple[float, float]],
    smoothBeatRmsDb: np.ndarray,
    printedBarDyns: list[str],
    nBars: int,
    beatsPerBar: int,
    isTwoHandPiano: bool,
    stateTensor: StateTensor | None = None,
    nPresetInstruments: int = 1,
    flagTopVoiceFn: Callable[..., list[bool]] = _flagTopVoiceNotes,
) -> list[NoteEvent]:
    if not ergNotes:
        return []
    if not beatSpans or smoothBeatRmsDb.size == 0:
        return [n.model_copy() for n in ergNotes]
    _validateBeatSpansAndRms(beatSpans, smoothBeatRmsDb)
    maxBeatIdx = min(len(beatSpans), int(smoothBeatRmsDb.size)) - 1
    bpb = max(1, beatsPerBar)
    nBarsSafe = max(1, nBars)
    bP06 = float(np.percentile(smoothBeatRmsDb, 6))
    rawSpan = float(np.percentile(smoothBeatRmsDb, 95)) - bP06
    spanTrust = float(np.clip(rawSpan / 18.0, 0.0, 1.0))
    relSpan = max(6.0, rawSpan)
    beatStarts = np.array([s[0] for s in beatSpans[: maxBeatIdx + 1]], dtype=np.float64)
    isTopVoice = flagTopVoiceFn(ergNotes, isMultiInst=(not isTwoHandPiano) and nPresetInstruments > 1)
    postIdx = (
        indexPosteriorsByPitch(stateTensor.posteriors)
        if (stateTensor is not None and stateTensor.posteriors)
        else None
    )

    finalNotes: list[NoteEvent] = []
    for idxN, n in enumerate(ergNotes):
        kBeat = _noteBeatIndex(n.onsetSec, beatStarts, beatSpans, maxBeatIdx)
        mI = max(0, min(nBarsSafe - 1, kBeat // bpb))
        bT0, bT1 = beatSpans[kBeat]
        frac = float(np.clip((n.onsetSec - bT0) / max(0.05, bT1 - bT0), 0.0, 1.0))
        nxtK = min(maxBeatIdx, kBeat + 1)
        eDb = float((1.0 - frac) * smoothBeatRmsDb[kBeat] + frac * smoothBeatRmsDb[nxtK])
        absNorm = float(np.clip((eDb + 48.0) / 36.0, 0.0, 1.0))
        relNorm = float(np.clip((eDb - bP06) / relSpan, 0.0, 1.0))
        acousticTarget = 32.0 + 88.0 * ((1.0 - 0.5 * spanTrust) * absNorm + 0.5 * spanTrust * relNorm)
        rawV = float(n.rawVelocity if n.rawVelocity is not None else n.velocity)
        rec = matchPosteriorRecord(n.midiPitch, float(n.onsetSec), postIdx) if postIdx is not None else None
        voicingDelta = _noteVoicingDelta(n.instrumentId, isTopVoice[idxN], isTwoHandPiano)
        vFinal = fuseVelocityA9A20(rawV, acousticTarget, voicingDelta, rec)
        barDyn = printedBarDyns[mI] if mI < len(printedBarDyns) else n.dynamic
        finalNotes.append(n.model_copy(update={"velocity": vFinal, "dynamic": barDyn}))
    return finalNotes


def _measureBeatSpansAndRms(
    audio: np.ndarray,
    sampleRate: int,
    beatTimesSec: list[float],
    durationSec: float,
    tempoBpm: float,
) -> tuple[list[tuple[float, float]], np.ndarray]:
    spb = 60.0 / max(20.0, float(tempoBpm))
    if len(beatTimesSec) >= 2:
        spans = [
            (float(beatTimesSec[i]), max(float(beatTimesSec[i]) + 0.05, float(beatTimesSec[i + 1])))
            for i in range(len(beatTimesSec) - 1)
        ]
        lastEnd = max(spans[-1][1], float(durationSec))
        if lastEnd > float(beatTimesSec[-1]) + 0.05:
            spans.append((float(beatTimesSec[-1]), lastEnd))
    else:
        nBeats = max(1, int(round(max(spb, float(durationSec)) / spb)))
        spans = [(k * spb, min(max(spb, float(durationSec)), (k + 1) * spb)) for k in range(nBeats)]
    mono = toMonoFiniteFloat32(audio).astype(np.float64, copy=False)
    rmsDb = np.full(len(spans), -48.0, dtype=np.float64)
    nSamp = len(mono)
    for k, (t0, t1) in enumerate(spans):
        s0 = max(0, min(nSamp, int(round(t0 * sampleRate))))
        s1 = max(s0 + 1, min(nSamp, int(round(t1 * sampleRate))))
        if s0 < nSamp and s1 > s0:
            rms = float(np.sqrt(np.mean(mono[s0:s1] ** 2)))
            rmsDb[k] = 20.0 * float(np.log10(max(rms, 1e-6)))
    return spans, rmsDb


def _extractPrintedBarDyns(notes: list[NoteEvent], barBounds: list[tuple[int, float, float]]) -> tuple[list[str], int]:
    nBars = max(1, len(barBounds))
    out = ["mf"] * nBars
    for mIdx, (_, t0, t1) in enumerate(barBounds):
        barDyns = [n.dynamic for n in notes if t0 - 1e-4 <= n.onsetSec < t1 + 1e-4]
        if barDyns:
            out[mIdx] = barDyns[0]
        elif mIdx > 0:
            out[mIdx] = out[mIdx - 1]
    changes = sum(1 for i in range(1, len(out)) if out[i] != out[i - 1])
    return out, changes


def runGlobalController(
    graph: CandidateNoteGraph,
    audio: np.ndarray,
    preset: InstrumentationPreset,
    sampleRate: int = 44100,
    stateTensor: StateTensor | None = None,
) -> tuple[CandidateNoteGraph, GlobalControllerReport]:
    """Phrase-dynamics and voicing velocity shaper."""
    if graph.timeSigDen <= 0 or graph.timeSigNum <= 0:
        raise ValueError(f"Invalid time signature {graph.timeSigNum}/{graph.timeSigDen}")
    dynNotes, _ = estimatePhraseDynamics(
        notes=graph.notes,
        audio=audio,
        preset=preset,
        sampleRate=sampleRate,
        tempoBpm=graph.tempoBpm,
        timeSigNum=graph.timeSigNum,
        timeSigDen=graph.timeSigDen,
        beatTimesSec=graph.beatTimesSec or None,
    )
    barBounds = canonicalBarBoundsFromGraph(graph)
    beatSpans, beatRmsDb = _measureBeatSpansAndRms(
        audio, sampleRate, graph.beatTimesSec, graph.durationSec, graph.tempoBpm
    )
    barBeatRanges = canonicalBarBeatRanges(barBounds, graph.beatTimesSec, len(beatSpans))
    beatsPerBar = canonicalMedianBeatsPerBar(barBeatRanges, int(graph.timeSigNum), int(graph.timeSigDen))
    nBars = max(1, len(barBounds))
    printedBarDyns, dynChanges = _extractPrintedBarDyns(dynNotes, barBounds)
    isSoloTwoStaff = len(preset.instruments) == 2 and {i.id for i in preset.instruments} == {"piano_rh", "piano_lh"}
    shapedNotes = _shapeConnectedNoteVelocities(
        dynNotes,
        beatSpans,
        beatRmsDb,
        printedBarDyns,
        nBars,
        beatsPerBar,
        isSoloTwoStaff,
        stateTensor=stateTensor,
        nPresetInstruments=(1 if isSoloTwoStaff else len(preset.instruments)),
        flagTopVoiceFn=_flagTopVoiceNotes,
    )
    counts = {inst.id: 0 for inst in preset.instruments}
    for n in shapedNotes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    if len(shapedNotes) >= 4:
        vArr = np.array([n.velocity for n in shapedNotes], dtype=np.float64)
        velSpread = round(float(np.percentile(vArr, 90) - np.percentile(vArr, 10)), 1)
    else:
        velSpread = 0.0
    rep = GlobalControllerReport(
        totalBars=nBars,
        totalBeats=len(beatSpans),
        printedDynamicChanges=dynChanges,
        velocitySpreadP90P10=velSpread,
    )
    beatTemposBpm = [round(float(np.clip(60.0 / max(0.10, t1 - t0), 30.0, 260.0)), 2) for t0, t1 in beatSpans]
    updated = graph.model_copy(
        update={
            "notes": shapedNotes,
            "notesPerInstrument": counts,
            "beatTemposBpm": beatTemposBpm,
            "globalControllerReport": rep.model_dump(),
        }
    )
    return updated, rep
