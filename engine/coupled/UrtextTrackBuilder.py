from __future__ import annotations

import copy
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from engine.conductor.GlobalController import _flagTopVoiceNotes, _noteVoicingDelta, reconcileHairpinsToCalibratedDynamics
from engine.conductor.PopulisConsensus import ONSET_CLUSTER_WINDOW_SEC, _inferGridFromDensity
from engine.conductor.RhythmQuantizer import DIVISIONS_PER_QUARTER, quantizeGraphDp
from engine.coupled.DampedBeliefReinforcement import runDampedBeliefReinforcement
from engine.coupled.RedNoteSlotOverlay import applyRedNoteSlotOverlay
from engine.coupled.ScoreMotifGraph import ScoreMotifGraph
from engine.coupled.UrtextArbitrator import UrtextArbitrationResult, arbitrateUrtextGraph
from engine.export.ScoreXMLAssembler import _computeTotalMeasures, _isGrandStaffPiano
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent, OctaveShiftEvent, QuantizedSlot
from engine.spectral.PianoHandSplitter import reassignPianoHandsOnNotes
from engine.structure.BarGridSSOT import CanonicalBarWindow, beatsPerBarForMeter, buildCanonicalBarWindows, interpBeatTime, resolveBeatStepForMeter
from engine.structure.BeatTracker import mapTimeToFractionalBeat
from engine.structure.FormAnalyzer import detectOctaveShifts
from engine.synthesis.ArticulationFSM import applyArticulationFsm

if TYPE_CHECKING:
    from engine.calibration.DeTailStore import DeTailStore
    from engine.conductor.RoutingPolicy import FeatureRoutingPlan
    from engine.Config import EngineConfig
    from engine.dna.DNASolver import SongDNAProfile
    from engine.ingress.HallReverb import HallAcousticProfile
    from engine.ropetree.OrchestrationPrior import OrchestrationPrior

_BARLINE_ANTICIPATION_BEATS: float = 0.045
_EDIT_ARTICULATION_RADIUS_SEC: float = 0.05
_SLOT_MATCH_TOL_BEATS: float = 0.25
_TAIL_OVERSHOOT_SNAP_DIVS: int = 6
_PIANO_HAND_IDS: frozenset[str] = frozenset({"piano_rh", "piano_lh"})
_FORK_LIST_FIELDS: tuple[str, ...] = (
    "notes", "quantizedSlots", "octaveShifts", "residualBars", "hairpins", "tempoCurves", "tempoChanges",
    "beatTimesSec", "downbeatBeatIndices", "regimeBoundariesSec", "expressions", "pedals", "formMarkers",
    "beatTemposBpm", "beatPlaybackDynamics",
)
_FORK_DICT_FIELDS: tuple[str, ...] = ("notesPerInstrument", "instrumentGains", "populisPreferredGrids", "populisMotifAnchors", "barLocalKeys")
_FORK_DEEP_FIELDS: tuple[str, ...] = ("hallProfile", "sphereProfile", "globalControllerReport", "featureRoutingPlan")


@dataclass(frozen=True)
class UrtextTrackBuildOutput:
    """Result of building Track B (`Urtext`) from frozen pre-quantization Track A."""
    graphB: CandidateNoteGraph
    arbitration: UrtextArbitrationResult
    diffPayload: dict[str, Any]
    totalMeasuresA: int
    elapsedMs: float
    tailElapsedMs: float = 0.0


def toPascalStem(stem: str) -> str:
    """Convert any filename stem cleanly into deterministic Transkun-aligned PascalCase."""
    tokens = [tok for tok in re.split(r"[^A-Za-z0-9]+", str(stem).strip()) if tok]
    if not tokens:
        return "Score"
    return "".join((t[0].upper() + t[1:]) if (any(c.isupper() for c in t) and any(c.islower() for c in t)) else (t[0].upper() + t[1:].lower()) for t in tokens)


def _canonicalizeJson(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _canonicalizeJson(obj[k]) for k in sorted(obj.keys())}
    return [_canonicalizeJson(v) for v in obj] if isinstance(obj, list) else obj


def _canonicalizeBeliefLedger(beliefLedger: dict[str, Any] | None) -> dict[str, Any]:
    canon = _canonicalizeJson(dict(beliefLedger or {"schema_version": "1.0", "status": "abstained", "accepted_count": 0, "entries": []}))
    if isinstance(canon.get("entries"), list):
        canon["entries"] = sorted(canon["entries"], key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False))
    return canon


def buildDeterministicUrtextDiff(
    stem: str, trackANoteCount: int, trackBNoteCount: int, totalMeasuresA: int, arb: UrtextArbitrationResult,
    *, beliefLedger: dict[str, Any] | None = None, redNotes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build byte-deterministic `<PascalStem>UrtextDiff.json` payload (ZERO UUID or timestamps)."""
    orderedEdits = sorted(arb.edits, key=lambda e: (e.measure, e.onsetSec, e.droppedPitch, e.action))
    orderedRed = sorted(
        (_canonicalizeJson(dict(r)) for r in (redNotes or ())),
        key=lambda r: (int(r.get("measure", 0)), int(r.get("beat", 0)), int(r.get("slot", 0)), str(r.get("instrument", "")), int(r.get("voice", 1)), int(r.get("pitch", 0)), int(r.get("start_div", 0)), int(r.get("end_div", 0))),
    )
    return _canonicalizeJson({
        "schema_version": "1.0", "piece_stem": toPascalStem(stem), "archetype": arb.archetype, "mode": arb.mode, "applied": bool(arb.applied),
        "idiom_priors": arb.idiomPriors.model_dump(), "piece_cluster_rate": round(float(arb.pieceClusterRate), 5),
        "track_a_note_count": int(trackANoteCount), "track_b_note_count": int(trackBNoteCount), "total_measures": int(totalMeasuresA),
        "edits_applied": len(orderedEdits), "edits": [e.model_dump() for e in orderedEdits], "red_notes_applied": len(orderedRed),
        "red_notes": orderedRed, "belief_ledger": _canonicalizeBeliefLedger(beliefLedger),
    })


def writeUrtextDiffJson(outPath: Path, payload: dict[str, Any]) -> Path:
    """Persist deterministic Urtext diff JSON with stable key ordering and trailing newline."""
    outPath.parent.mkdir(parents=True, exist_ok=True)
    outPath.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return outPath


def _buildCanonicalWindowsForGraph(graph: CandidateNoteGraph) -> list[CanonicalBarWindow]:
    dur = max(float(graph.durationSec), max((float(n.offsetSec) for n in graph.notes), default=0.0))
    return buildCanonicalBarWindows(graph.beatTimesSec, graph.downbeatBeatIndices, int(graph.timeSigNum), int(graph.timeSigDen), float(graph.tempoBpm), dur, leadInSec=float(graph.leadInSec))


def _vectorizedMeasures(notes: list[NoteEvent], starts: np.ndarray, nBars: int, barSpbs: np.ndarray | None = None) -> np.ndarray:
    """Map notes to 1-based canonical bars using tempo-relative BarGridSSOT anticipation (+0.045 beats)."""
    if not notes:
        return np.empty(0, dtype=np.int32)
    onsets = np.fromiter((n.onsetSec for n in notes), dtype=np.float64, count=len(notes))
    tol: np.ndarray | float = _BARLINE_ANTICIPATION_BEATS * barSpbs[np.clip(np.searchsorted(starts, onsets, side="right"), 1, nBars) - 1] if (barSpbs is not None and len(barSpbs) == nBars) else 0.025
    return np.clip(np.searchsorted(starts, onsets + tol, side="right"), 1, nBars).astype(np.int32)


def _normalizeQuarterBeats(graph: CandidateNoteGraph, beatsPerMeasure: float) -> tuple[list[float], list[int], float]:
    spb = 60.0 / max(20.0, float(graph.tempoBpm))
    rawBts, rawDbs = [float(t) for t in graph.beatTimesSec], [int(i) for i in graph.downbeatBeatIndices]
    if len(rawBts) < 2:
        return rawBts, rawDbs, spb
    scale = beatsPerMeasure / max(0.25, resolveBeatStepForMeter(int(graph.timeSigNum), int(graph.timeSigDen), rawBts, spb, None))
    if abs(scale - 1.0) <= 1e-4:
        return rawBts, rawDbs, spb
    nSteps = max(2, int(math.floor((len(rawBts) - 1) * scale)) + 1)
    return [interpBeatTime(rawBts, k / scale, spb) for k in range(nSteps)], [int(round(db * scale)) for db in rawDbs], spb


def _buildSpanBeatTimes(quarterBts: list[float], bStart: int, targetEnd: int, spb: float) -> list[float]:
    count, origin = max(2, targetEnd - bStart), (float(quarterBts[0]) if quarterBts else 0.0)
    raw = [interpBeatTime(quarterBts, float(bStart + k), spb) for k in range(count)] if len(quarterBts) >= 2 else [origin + float(bStart + k) * spb for k in range(count)]
    out: list[float] = [raw[0]]
    for t in raw[1:]:
        out.append(t if t > out[-1] + 1e-4 else out[-1] + max(1e-4, spb))
    return out


def _touchedNoteSlotBars(
    nt: NoteEvent, quarterBts: list[float], spb: float, tempoBpm: float,
    slots: list[QuantizedSlot], beatsPerMeasure: float, measureDivs: int, totalMeasuresA: int,
) -> set[int]:
    b0 = mapTimeToFractionalBeat(nt.onsetSec, quarterBts, tempoBpm) if len(quarterBts) >= 2 else max(0.0, nt.onsetSec / spb)
    bars = {
        max(1, min(totalMeasuresA, int(math.floor(b0 + _BARLINE_ANTICIPATION_BEATS) // beatsPerMeasure) + 1)),
        max(1, min(totalMeasuresA, int(round(b0 * DIVISIONS_PER_QUARTER) // measureDivs) + 1)),
    }
    for sl in slots:
        if sl.instrumentId == nt.instrumentId and sl.midiPitch == nt.midiPitch and abs((sl.startDiv / float(DIVISIONS_PER_QUARTER)) - b0) <= _SLOT_MATCH_TOL_BEATS:
            bars.add(max(1, min(totalMeasuresA, (sl.startDiv // measureDivs) + 1)))
    return bars


def _expandBoundaryEditedMeasures(
    editedMeasures: set[int], touchedNotes: list[NoteEvent], trackAPostRms: CandidateNoteGraph,
    beatsPerMeasure: float, measureDivs: int, totalMeasuresA: int,
) -> set[int]:
    quarterBts, _, spb = _normalizeQuarterBeats(trackAPostRms, beatsPerMeasure)
    slotBars: set[int] = set()
    for nt in touchedNotes:
        slotBars.update(_touchedNoteSlotBars(nt, quarterBts, spb, float(trackAPostRms.tempoBpm), trackAPostRms.quantizedSlots, beatsPerMeasure, measureDivs, totalMeasuresA))
    return slotBars if slotBars else {max(1, min(totalMeasuresA, m)) for m in editedMeasures}


def _windowsOverlappingSlotBars(windows: list[CanonicalBarWindow], slotBars: set[int], graph: CandidateNoteGraph, beatsPerMeasure: float) -> set[int]:
    if not windows or not slotBars:
        return set()
    qBts, _, spb = _normalizeQuarterBeats(graph, beatsPerMeasure)
    spans = [(interpBeatTime(qBts, (m - 1) * beatsPerMeasure, spb), interpBeatTime(qBts, m * beatsPerMeasure, spb)) for m in slotBars]
    return {w.measureNumber for w in windows if _overlapsAnySpan(w.startSec, w.endSec, spans)}


def _mergeHaloSpans(editedMeasures: set[int], nBars: int) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for lo, hi in sorted((max(1, m - 1), min(nBars, m + 1)) for m in editedMeasures):
        if merged and lo <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def _applyHaloVoicing(
    haloNotes: list[NoteEvent], haloMeas: np.ndarray, editedMeasures: set[int],
    isGrandPiano: bool, bothHandsEdited: bool, repairedKeys: set[tuple[str, int, float]],
) -> list[NoteEvent]:
    isTop = _flagTopVoiceNotes(haloNotes)
    repPitchOnsets = {(p, t) for _, p, t in repairedKeys} if bothHandsEdited else set()
    out: list[NoteEvent] = []
    for idx, nt in enumerate(haloNotes):
        tKey = round(float(nt.onsetSec), 4)
        isRep = (nt.instrumentId, nt.midiPitch, tKey) in repairedKeys or (bothHandsEdited and nt.instrumentId in _PIANO_HAND_IDS and (nt.midiPitch, tKey) in repPitchOnsets)
        if not (int(haloMeas[idx]) in editedMeasures and isTop[idx] and isRep):
            out.append(nt)
            continue
        vel = max(1, min(127, int(nt.velocity) + max(0, int(round(_noteVoicingDelta(nt.instrumentId, True, isGrandPiano))) - 1)))
        out.append(nt if vel == nt.velocity else nt.model_copy(update={"velocity": vel, "rawVelocity": vel}))
    return out


def _buildOrigArtMaps(touched: list[NoteEvent]) -> tuple[dict[tuple[str, int, int, float], str], dict[tuple[int, int, float], str]]:
    exact, swap, ambiguous = {}, {}, set()
    for n in touched:
        tKey = round(float(n.onsetSec), 4)
        exact[(n.instrumentId, n.voice, n.midiPitch, tKey)] = n.articulation
        sKey = (n.voice, n.midiPitch, tKey)
        if sKey in swap and swap[sKey] != n.articulation:
            ambiguous.add(sKey)
        else:
            swap[sKey] = n.articulation
    for sKey in ambiguous:
        swap.pop(sKey, None)
    return exact, swap


def _lookupOrigArt(nt: NoteEvent, exact: dict[tuple[str, int, int, float], str], swap: dict[tuple[int, int, float], str], useSwap: bool) -> str | None:
    tKey = round(float(nt.onsetSec), 4)
    art = exact.get((nt.instrumentId, nt.voice, nt.midiPitch, tKey))
    return swap.get((nt.voice, nt.midiPitch, tKey)) if (art is None and useSwap) else art


def _restoreUntouchedArticulations(
    refinedNotes: list[NoteEvent], origArtExact: dict[tuple[str, int, int, float], str],
    origArtSwap: dict[tuple[int, int, float], str], editedOnsetsByStream: dict[tuple[str, int], list[float]], bothHandsEdited: bool,
) -> list[NoteEvent]:
    pianoOnsets = [t for (inst, _), ts in editedOnsetsByStream.items() if inst in _PIANO_HAND_IDS for t in ts] if bothHandsEdited else []
    out: list[NoteEvent] = []
    for nt in refinedNotes:
        useSwap = bothHandsEdited and nt.instrumentId in _PIANO_HAND_IDS
        onsets = pianoOnsets if useSwap else editedOnsetsByStream.get((nt.instrumentId, nt.voice), ())
        origArt = _lookupOrigArt(nt, origArtExact, origArtSwap, useSwap)
        if origArt is not None and nt.articulation != origArt and not any(abs(float(nt.onsetSec) - tEd) <= _EDIT_ARTICULATION_RADIUS_SEC for tEd in onsets):
            out.append(nt.model_copy(update={"articulation": origArt}))
        else:
            out.append(nt)
    return out


def _splitSpanNotes(spanNotes: list[NoteEvent], isPianoSpan: bool, editedStreams: set[tuple[str, int]]) -> tuple[list[NoteEvent], list[NoteEvent]]:
    touched, untouched = [], []
    for n in spanNotes:
        (touched if ((n.instrumentId in _PIANO_HAND_IDS) if isPianoSpan else ((n.instrumentId, n.voice) in editedStreams)) else untouched).append(n)
    return touched, untouched


def _refineSingleHaloSpan(
    spanNotes: list[NoteEvent], editedMeasures: set[int], starts: np.ndarray, nBars: int, barSpbs: np.ndarray | None,
    trackAPostRms: CandidateNoteGraph, preset: InstrumentationPreset, cfg: "EngineConfig", store: "DeTailStore | None",
    prior: "OrchestrationPrior | None", rt60Sec: float, isGrandPiano: bool, bothHandsEdited: bool,
    repairedKeys: set[tuple[str, int, float]], editedStreams: set[tuple[str, int]], editedOnsetsByStream: dict[tuple[str, int], list[float]],
) -> tuple[list[NoteEvent], list[NoteEvent]]:
    isPianoSpan = isGrandPiano and bothHandsEdited
    touched, untouched = _splitSpanNotes(spanNotes, isPianoSpan, editedStreams)
    origArtExact, origArtSwap = _buildOrigArtMaps(touched)
    if isPianoSpan and touched:
        touched = reassignPianoHandsOnNotes(touched, rhId="piano_rh", lhId="piano_lh", beamWidth=8, prior=prior)
    if touched:
        touched = applyArticulationFsm(notes=touched, tempoBpm=trackAPostRms.tempoBpm, synthCfg=cfg.synthesis, store=store, presetName=preset.name, hallRt60Sec=rt60Sec, pedals=trackAPostRms.pedals)
        touched = _restoreUntouchedArticulations(touched, origArtExact, origArtSwap, editedOnsetsByStream, bothHandsEdited)
        touched = _applyHaloVoicing(touched, _vectorizedMeasures(touched, starts, nBars, barSpbs), editedMeasures, isGrandPiano, bothHandsEdited, repairedKeys)
    combined = sorted(untouched + touched, key=lambda n: (n.onsetSec, n.instrumentId, n.voice, -n.midiPitch))
    spliced = [n for n, m in zip(combined, _vectorizedMeasures(combined, starts, nBars, barSpbs).tolist()) if m in editedMeasures]
    haloCtx = [n for n, m in zip(spanNotes, _vectorizedMeasures(spanNotes, starts, nBars, barSpbs).tolist()) if m not in editedMeasures] + spliced
    haloCtx.sort(key=lambda n: (n.onsetSec, n.instrumentId, n.voice, -n.midiPitch))
    return haloCtx, spliced


def _refineDirtyWindowNotes(
    editedNotes: list[NoteEvent], editedMeasures: set[int], starts: np.ndarray, nBars: int, trackAPostRms: CandidateNoteGraph,
    preset: InstrumentationPreset, cfg: "EngineConfig", store: "DeTailStore | None", prior: "OrchestrationPrior | None", rt60Sec: float,
    repairedKeys: set[tuple[str, int, float]], editedStreams: set[tuple[str, int]], editedOnsetsByStream: dict[tuple[str, int], list[float]], barSpbs: np.ndarray | None = None,
) -> tuple[list[NoteEvent], dict[tuple[int, int], list[NoteEvent]]]:
    measArr = _vectorizedMeasures(editedNotes, starts, nBars, barSpbs).tolist()
    isGrandPiano, bothHandsEdited, haloBySpan, splicedEdited = _isGrandStaffPiano(preset), _PIANO_HAND_IDS.issubset({s[0] for s in editedStreams}), {}, []
    for lo, hi in _mergeHaloSpans(editedMeasures, nBars):
        spanNotes = [n for n, m in zip(editedNotes, measArr) if lo <= m <= hi]
        haloCtx, spliced = _refineSingleHaloSpan(
            spanNotes, editedMeasures, starts, nBars, barSpbs, trackAPostRms, preset, cfg, store, prior,
            rt60Sec, isGrandPiano, bothHandsEdited, repairedKeys, editedStreams, editedOnsetsByStream,
        )
        splicedEdited.extend(spliced)
        haloBySpan[(lo, hi)] = haloCtx
    finalNotes = sorted([n for n, m in zip(editedNotes, measArr) if m not in editedMeasures] + splicedEdited, key=lambda n: (n.onsetSec, n.instrumentId, n.voice, -n.midiPitch))
    return finalNotes, haloBySpan


def _countUniqueAttackClusters(notes: list[NoteEvent], windowSec: float = ONSET_CLUSTER_WINDOW_SEC) -> int:
    if not notes:
        return 0
    onsets = sorted(float(n.onsetSec) for n in notes)
    clusters, anchor = 1, onsets[0]
    for t in onsets[1:]:
        if t - anchor > windowSec:
            clusters, anchor = clusters + 1, t
    return clusters


def _refreshEditedBarPopulisGrids(
    graphB: CandidateNoteGraph, editedMeasures: set[int], starts: np.ndarray, nBars: int,
    windows: list[CanonicalBarWindow] | None = None,
) -> dict[int, str]:
    """Refresh Populis preferred grids on edited bars from unique rhythmic attack clusters (not raw chord notes)."""
    prefGrids = dict(graphB.populisPreferredGrids)
    barSpbs = np.array([w.secPerBeat for w in windows], dtype=np.float64) if windows and len(windows) == nBars else None
    defaultBeats = max(1.0, beatsPerBarForMeter(int(graphB.timeSigNum), int(graphB.timeSigDen)))
    beatsByBar = {w.measureNumber: max(0.25, float(w.actualBeatsInBar)) for w in (windows or ())}
    notesByBarInst: dict[int, dict[str, list[NoteEvent]]] = {}
    for n, mNum in zip(graphB.notes, _vectorizedMeasures(graphB.notes, starts, nBars, barSpbs).tolist()):
        if mNum in editedMeasures:
            notesByBarInst.setdefault(mNum, {}).setdefault(n.instrumentId, []).append(n)
    for mNum, instMap in notesByBarInst.items():
        prefGrids[mNum] = _inferGridFromDensity(max(_countUniqueAttackClusters(g) for g in instMap.values()) / beatsByBar.get(mNum, defaultBeats))
    return prefGrids


def _spanBeatBounds(spanNotes: list[NoteEvent], quarterBts: list[float], spb: float, tempoBpm: float, lo: int, hi: int, beatsPerMeasure: float) -> tuple[int, int]:
    useDyn = len(quarterBts) >= 2
    minB = min(mapTimeToFractionalBeat(n.onsetSec, quarterBts, tempoBpm) if useDyn else (n.onsetSec / spb) for n in spanNotes)
    maxB = max(mapTimeToFractionalBeat(n.offsetSec, quarterBts, tempoBpm) if useDyn else (n.offsetSec / spb) for n in spanNotes)
    bStart = max(0, min(int(math.floor((lo - 1) * beatsPerMeasure + 1e-6)), int(math.floor(minB))))
    return bStart, max(bStart + 2, int(math.ceil(hi * beatsPerMeasure - 1e-6)) + 1, int(math.ceil(maxB)) + 2)


def _quantizeDirtySpanSlots(
    graphB: CandidateNoteGraph, spanNotes: list[NoteEvent], lo: int, hi: int, editedMeasures: set[int],
    beatsPerMeasure: float, measureDivs: int, cfg: "EngineConfig", maxTotalDivs: int | None = None,
) -> list[QuantizedSlot]:
    """Quantize a dirty bar halo using BarGridSSOT extrapolated quarter beats (never drops when bEnd-bStart < 2)."""
    if not spanNotes or not cfg.conductor.enableDpQuantizer:
        return []
    quarterBts, scaledDbs, spb = _normalizeQuarterBeats(graphB, beatsPerMeasure)
    bStart, targetEnd = _spanBeatBounds(spanNotes, quarterBts, spb, float(graphB.tempoBpm), lo, hi, beatsPerMeasure)
    spanBts = _buildSpanBeatTimes(quarterBts, bStart, targetEnd, spb)
    baseBar = int(math.floor(bStart / max(0.25, beatsPerMeasure) + 1e-6)) + 1
    nSubBars = max(1, int(math.ceil((targetEnd - bStart) / max(0.25, beatsPerMeasure))))
    subGraph = graphB.model_copy(update={
        "notes": spanNotes, "quantizedSlots": [], "beatTimesSec": spanBts, "leadInSec": 0.0,
        "downbeatBeatIndices": [db - bStart for db in scaledDbs if bStart <= db < targetEnd],
        "durationSec": max(spanBts[-1], max((float(n.offsetSec) for n in spanNotes), default=spanBts[-1]), 0.1),
        "populisPreferredGrids": {k: graphB.populisPreferredGrids[baseBar + k - 1] for k in range(1, nSubBars + 1) if (baseBar + k - 1) in graphB.populisPreferredGrids},
    })
    qSub, _ = quantizeGraphDp(subGraph, cfg=cfg.conductor)
    shiftDiv, out = bStart * DIVISIONS_PER_QUARTER, []
    for sl in qSub.quantizedSlots:
        sAbs, eAbs = sl.startDiv + shiftDiv, sl.endDiv + shiftDiv
        if maxTotalDivs is not None and maxTotalDivs <= sAbs < maxTotalDivs + _TAIL_OVERSHOOT_SNAP_DIVS:
            sAbs, eAbs = max(0, maxTotalDivs - max(3, min(_TAIL_OVERSHOOT_SNAP_DIVS, eAbs - sAbs))), maxTotalDivs
        if ((sAbs // measureDivs) + 1) in editedMeasures:
            out.append(sl.model_copy(update={"startDiv": sAbs, "endDiv": max(sAbs + 1, eAbs)}))
    return out


def _clampAndSortLockedSlots(merged: list[QuantizedSlot], maxTotalDivs: int) -> list[QuantizedSlot]:
    clamped = [
        sl if min(maxTotalDivs, sl.endDiv) == sl.endDiv else sl.model_copy(update={"endDiv": min(maxTotalDivs, sl.endDiv)})
        for sl in merged if sl.startDiv < maxTotalDivs and min(maxTotalDivs, sl.endDiv) > sl.startDiv
    ]
    clamped.sort(key=lambda s: (s.instrumentId, s.voice, s.startDiv, -s.midiPitch))
    return clamped


def _slotMatchesDirtyTarget(sl: QuantizedSlot, editedInsts: set[str], editedStreams: set[tuple[str, int]] | None, bothHandsEdited: bool) -> bool:
    if bothHandsEdited:
        return sl.instrumentId in (editedInsts | _PIANO_HAND_IDS)
    return ((sl.instrumentId, sl.voice) in editedStreams) if editedStreams is not None else (sl.instrumentId in editedInsts)


def _requantizeEditedBarsLocked(
    graphB: CandidateNoteGraph, trackAPostRms: CandidateNoteGraph, haloBySpan: dict[tuple[int, int], list[NoteEvent]],
    editedMeasures: set[int], editedInsts: set[str], beatsPerMeasure: float, measureDivs: int, totalMeasuresA: int,
    cfg: "EngineConfig", editedStreams: set[tuple[str, int]] | None = None, bothHandsEdited: bool = False,
) -> list[QuantizedSlot]:
    if not cfg.conductor.enableDpQuantizer:
        return []
    maxTotalDivs = totalMeasuresA * measureDivs
    if not (trackAPostRms.quantizedSlots and haloBySpan):
        return _clampAndSortLockedSlots(list(quantizeGraphDp(graphB, cfg=cfg.conductor)[0].quantizedSlots), maxTotalDivs)
    merged = [
        sl for sl in trackAPostRms.quantizedSlots
        if (((sl.startDiv // measureDivs) + 1) not in editedMeasures) or (not _slotMatchesDirtyTarget(sl, editedInsts, editedStreams, bothHandsEdited))
    ]
    for (lo, hi), spanNotes in haloBySpan.items():
        if spanNotes:
            newSlots = _quantizeDirtySpanSlots(graphB, spanNotes, lo, hi, editedMeasures, beatsPerMeasure, measureDivs, cfg, maxTotalDivs=maxTotalDivs)
            merged.extend(sl for sl in newSlots if _slotMatchesDirtyTarget(sl, editedInsts, editedStreams, bothHandsEdited))
    return _clampAndSortLockedSlots(merged, maxTotalDivs)


def _shallowForkGraph(src: CandidateNoteGraph, **overrides: Any) -> CandidateNoteGraph:
    """Copy-on-Write Track-B fork with zero mutable container aliasing against Track A."""
    base: dict[str, Any] = {f: list(getattr(src, f)) for f in _FORK_LIST_FIELDS if f not in overrides}
    base.update({f: dict(getattr(src, f)) for f in _FORK_DICT_FIELDS if f not in overrides})
    for f in _FORK_DEEP_FIELDS:
        if f not in overrides:
            base[f] = copy.deepcopy(val) if (val := getattr(src, f)) is not None else None
    base.update(overrides)
    return src.model_copy(update=base)


def _resolveAlignedPostRms(preNotes: list[NoteEvent], postNotes: list[NoteEvent]) -> tuple[list[NoteEvent] | None, dict[tuple[str, int, int, float], NoteEvent]]:
    if len(postNotes) == len(preNotes) and all(a.midiPitch == b.midiPitch and a.instrumentId == b.instrumentId and abs(a.onsetSec - b.onsetSec) <= 1e-4 for a, b in zip(preNotes, postNotes)):
        return postNotes, {}
    return None, {(n.instrumentId, n.voice, n.midiPitch, round(float(n.onsetSec), 4)): n for n in postNotes}


def _applyPostRmsCalibration(nt: NoteEvent, idx: int, alignedNotes: list[NoteEvent] | None, calLookup: dict[tuple[str, int, int, float], NoteEvent]) -> NoteEvent:
    cal = alignedNotes[idx] if alignedNotes is not None else calLookup.get((nt.instrumentId, nt.voice, nt.midiPitch, round(float(nt.onsetSec), 4)))
    if cal is None or (cal.dynamic == nt.dynamic and cal.velocity == nt.velocity and cal.rawVelocity == nt.rawVelocity):
        return nt
    return nt.model_copy(update={"dynamic": cal.dynamic, "velocity": cal.velocity, "rawVelocity": cal.rawVelocity})


def _partitionArbitratedNotes(
    trackAPreQuant: CandidateNoteGraph, trackAPostRms: CandidateNoteGraph, arb: UrtextArbitrationResult,
) -> tuple[list[NoteEvent], set[tuple[str, int, float]], set[tuple[str, int]], dict[tuple[str, int], list[float]], list[NoteEvent]]:
    removedSet, keptSet = set(arb.removedNoteIndices), set(arb.keptNoteIndices)
    aligned, calLookup = _resolveAlignedPostRms(trackAPreQuant.notes, trackAPostRms.notes)
    editedStreams, editedOnsetsByStream, editedNotes, touchedOrigNotes, repairedKeys = set(), {}, [], [], set()
    for idx, rawNt in enumerate(trackAPreQuant.notes):
        if idx in removedSet or idx in keptSet:
            sKey = (rawNt.instrumentId, rawNt.voice)
            editedStreams.add(sKey)
            editedOnsetsByStream.setdefault(sKey, []).append(float(rawNt.onsetSec))
            touchedOrigNotes.append(rawNt)
        if idx in removedSet:
            continue
        nt = _applyPostRmsCalibration(rawNt, idx, aligned, calLookup)
        if idx in keptSet:
            nt = nt.model_copy(update={"source": "urtext_repaired"})
            repairedKeys.add((nt.instrumentId, nt.midiPitch, round(float(nt.onsetSec), 4)))
        editedNotes.append(nt)
    return editedNotes, repairedKeys, editedStreams, editedOnsetsByStream, touchedOrigNotes


def _countNotesByInstrument(finalNotes: list[NoteEvent], preset: InstrumentationPreset) -> dict[str, int]:
    counts: dict[str, int] = {inst.id: 0 for inst in preset.instruments}
    for n in finalNotes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    return counts


def _applyWpE2RedNoteOverlay(
    trackAPostRms: CandidateNoteGraph, graphB: CandidateNoteGraph, arb: UrtextArbitrationResult,
    cfg: "EngineConfig", routingPlan: "FeatureRoutingPlan", totalMeasuresA: int, stateTensor: Any | None,
) -> tuple[CandidateNoteGraph, dict[str, Any], list[dict[str, Any]]]:
    if not getattr(cfg.export, "enableRedNoteImputation", True):
        return graphB, {"schema_version": "1.0", "status": "disabled", "accepted_count": 0, "entries": []}, []
    if stateTensor is None:
        return graphB, {"schema_version": "1.0", "status": "no_acoustic_state", "accepted_count": 0, "entries": []}, []
    bpOut = runDampedBeliefReinforcement(graphB, arb, stateTensor=stateTensor, totalMeasures=totalMeasuresA, isTutti=(getattr(routingPlan, "ensembleTier", "") == "tier_3_orchestra"))
    ovOut = applyRedNoteSlotOverlay(trackAPostRms, graphB, bpOut.decisions, totalMeasuresA)
    ledger = dict(bpOut.ledger)
    ledger["overlay_mode_counts"], ledger["overlaid_count"] = dict(sorted(ovOut.modeCounts.items())), len(ovOut.records)
    redPayload = [
        {"measure": r.decision.measureNumber, "beat": r.decision.beatInBar, "slot": r.decision.slotIndex, "instrument": r.decision.instrumentId,
         "voice": r.voice, "pitch": r.decision.midiPitch, "start_div": r.startDiv, "end_div": r.endDiv, "overlay_mode": r.overlayMode,
         "source": r.decision.sourceKind, "acoustic_channel": r.decision.acousticChannel, "z_score": r.decision.acousticZScore,
         "bp_delta_nats": r.decision.bpDeltaNats, "prob": r.decision.posteriorProb, "witness_bars": list(r.decision.witnessBars), "reason": r.decision.reason}
        for r in ovOut.records
    ]
    return ovOut.graphB, ledger, redPayload


def _overlapsAnySpan(startSec: float, endSec: float, spans: list[tuple[float, float]]) -> bool:
    return any(startSec < hi - 1e-4 and endSec > lo + 1e-4 for lo, hi in spans)


def _overlapsSameShift(shift: OctaveShiftEvent, others: list[OctaveShiftEvent]) -> bool:
    return any(f.instrumentId == shift.instrumentId and f.shiftType == shift.shiftType and shift.startSec < f.endSec - 1e-4 and shift.endSec > f.startSec + 1e-4 for f in others)


def _mergeDirtyOctaveShifts(
    origShifts: list[OctaveShiftEvent], freshShifts: list[OctaveShiftEvent], windows: list[CanonicalBarWindow], dirtyMeasures: set[int],
) -> list[OctaveShiftEvent]:
    dirtySpans = [(w.startSec, w.endSec) for w in windows if w.measureNumber in dirtyMeasures]
    if not dirtySpans:
        return list(origShifts)
    keptFresh = [s for s in freshShifts if _overlapsAnySpan(s.startSec, s.endSec, dirtySpans)]
    merged = [s for s in origShifts if (not _overlapsAnySpan(s.startSec, s.endSec, dirtySpans)) and (not _overlapsSameShift(s, keptFresh))] + keptFresh
    merged.sort(key=lambda s: (s.instrumentId, s.startSec, s.endSec, s.shiftType))
    return merged


def _syncPostOverlayAttributes(
    graphB: CandidateNoteGraph, trackAPostRms: CandidateNoteGraph, preset: InstrumentationPreset,
    windows: list[CanonicalBarWindow], editedMeasures: set[int], redPayload: list[dict[str, Any]],
) -> CandidateNoteGraph:
    redMeasures = {int(r["measure"]) for r in redPayload}
    dirtyMeasures, updates = editedMeasures | redMeasures, {}
    if redMeasures:
        starts = np.array([w.startSec for w in windows], dtype=np.float64) if windows else np.array([0.0])
        updates["populisPreferredGrids"] = _refreshEditedBarPopulisGrids(graphB, redMeasures, starts, max(1, len(windows)), windows=windows)
        updates["notesPerInstrument"] = _countNotesByInstrument(graphB.notes, preset)
    if dirtyMeasures:
        evalGraph = graphB.model_copy(update={"notes": [n.model_copy(update={"isAdvisoryRedNote": False, "source": "nmf"}) if n.isAdvisoryRedNote else n for n in graphB.notes]}) if redMeasures else graphB
        updates["octaveShifts"] = _mergeDirtyOctaveShifts(trackAPostRms.octaveShifts, detectOctaveShifts(evalGraph, preset), windows, dirtyMeasures)
    return reconcileHairpinsToCalibratedDynamics(graphB.model_copy(update=updates) if updates else graphB)


def _extractHotSpectralDb(stateTensor: Any) -> Any:
    slots = getattr(stateTensor, "slots", None)
    return slots.get("hotSpectralDb") if hasattr(slots, "get") else None


def buildUrtextTrackB(
    trackAPreQuant: CandidateNoteGraph, trackAPostRms: CandidateNoteGraph, preset: InstrumentationPreset,
    cfg: "EngineConfig", routingPlan: "FeatureRoutingPlan", stem: str, store: "DeTailStore | None" = None,
    prior: "OrchestrationPrior | None" = None, hallProf: "HallAcousticProfile | None" = None,
    songDna: "SongDNAProfile | None" = None, motifGraph: ScoreMotifGraph | None = None, styleOverride: str | None = None,
    stateTensor: Any | None = None,
) -> UrtextTrackBuildOutput:
    """Build Track B (`Urtext`) via unidirectional post-freeze fork + Minimal Phase-3 Tail + WP-E2 Stage 3.3b."""
    t0 = time.perf_counter()
    beatsPerMeasure = beatsPerBarForMeter(int(trackAPostRms.timeSigNum), int(trackAPostRms.timeSigDen))
    measureDivs = max(1, int(round(beatsPerMeasure * DIVISIONS_PER_QUARTER)))
    totalMeasuresA, windows = _computeTotalMeasures(trackAPostRms, measureDivs, beatsPerMeasure), _buildCanonicalWindowsForGraph(trackAPostRms)
    arb = arbitrateUrtextGraph(trackAPreQuant, routingPlan, songDna=songDna, motifGraph=motifGraph, styleOverride=styleOverride, stateTensor=stateTensor, hotDb=_extractHotSpectralDb(stateTensor))
    tTail0, editedMeasures = time.perf_counter(), set()
    if not arb.edits:
        graphB = _shallowForkGraph(trackAPostRms)
    else:
        editedNotes, repairedKeys, editedStreams, editedOnsetsByStream, touchedOrig = _partitionArbitratedNotes(trackAPreQuant, trackAPostRms, arb)
        starts = np.array([w.startSec for w in windows], dtype=np.float64) if windows else np.array([0.0])
        barSpbs = np.array([w.secPerBeat for w in windows], dtype=np.float64) if windows else None
        editedSlotMeasures = _expandBoundaryEditedMeasures({e.measure for e in arb.edits}, touchedOrig, trackAPostRms, beatsPerMeasure, measureDivs, totalMeasuresA)
        editedMeasures = {e.measure for e in arb.edits} | _windowsOverlappingSlotBars(windows, editedSlotMeasures, trackAPostRms, beatsPerMeasure)
        rt60Sec = float(hallProf.rt60Sec) if hallProf is not None else float((trackAPostRms.hallProfile or {}).get("rt60_sec", 0.0))
        finalNotes, haloBySpan = _refineDirtyWindowNotes(
            editedNotes, editedMeasures, starts, max(1, len(windows)), trackAPostRms, preset, cfg, store, prior,
            rt60Sec, repairedKeys, editedStreams, editedOnsetsByStream, barSpbs=barSpbs,
        )
        graphB = _shallowForkGraph(trackAPostRms, notes=finalNotes, notesPerInstrument=_countNotesByInstrument(finalNotes, preset))
        prefGrids = _refreshEditedBarPopulisGrids(graphB, editedMeasures, starts, max(1, len(windows)), windows=windows)
        editedInsts = {inst for inst, _ in editedStreams}
        lockedSlots = _requantizeEditedBarsLocked(
            graphB.model_copy(update={"populisPreferredGrids": prefGrids}), trackAPostRms, haloBySpan, editedSlotMeasures,
            editedInsts, beatsPerMeasure, measureDivs, totalMeasuresA, cfg, editedStreams=editedStreams, bothHandsEdited=_PIANO_HAND_IDS.issubset(editedInsts),
        )
        graphB = graphB.model_copy(update={"populisPreferredGrids": prefGrids, "quantizedSlots": lockedSlots})

    graphB, beliefLedger, redPayload = _applyWpE2RedNoteOverlay(trackAPostRms, graphB, arb, cfg, routingPlan, totalMeasuresA, stateTensor)
    graphB = _syncPostOverlayAttributes(graphB, trackAPostRms, preset, windows, editedMeasures, redPayload)
    diffPayload = buildDeterministicUrtextDiff(stem, len(trackAPostRms.notes), len(graphB.notes), totalMeasuresA, arb, beliefLedger=beliefLedger, redNotes=redPayload)
    now = time.perf_counter()
    return UrtextTrackBuildOutput(graphB, arb, diffPayload, totalMeasuresA, round((now - t0) * 1000.0, 2), round((now - tTail0) * 1000.0, 2))
