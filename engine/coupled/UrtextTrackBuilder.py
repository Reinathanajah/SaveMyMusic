from __future__ import annotations

import json
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from engine.conductor.GlobalController import (
    _flagTopVoiceNotes,
    _noteVoicingDelta,
    reconcileHairpinsToCalibratedDynamics,
)
from engine.conductor.PopulisConsensus import _inferGridFromDensity
from engine.conductor.RhythmQuantizer import DIVISIONS_PER_QUARTER, quantizeGraphDp
from engine.coupled.DampedBeliefReinforcement import runDampedBeliefReinforcement
from engine.coupled.RedNoteSlotOverlay import applyRedNoteSlotOverlay
from engine.coupled.ScoreMotifGraph import ScoreMotifGraph
from engine.coupled.UrtextArbitrator import (
    UrtextArbitrationResult,
    arbitrateUrtextGraph,
    computeBarBounds,
)
from engine.export.ScoreXMLAssembler import _computeTotalMeasures, _isGrandStaffPiano
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent, QuantizedSlot
from engine.spectral.PianoHandSplitter import reassignPianoHandsOnNotes
from engine.structure.FormAnalyzer import detectOctaveShifts
from engine.synthesis.ArticulationFSM import applyArticulationFsm

if TYPE_CHECKING:
    from engine.calibration.DeTailStore import DeTailStore
    from engine.conductor.RoutingPolicy import FeatureRoutingPlan
    from engine.Config import EngineConfig
    from engine.dna.DNASolver import SongDNAProfile
    from engine.ingress.HallReverb import HallAcousticProfile
    from engine.ropetree.OrchestrationPrior import OrchestrationPrior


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
    return "".join(
        (tok[0].upper() + tok[1:]) if (any(c.isupper() for c in tok) and any(c.islower() for c in tok))
        else (tok[0].upper() + tok[1:].lower())
        for tok in tokens
    )


def buildDeterministicUrtextDiff(
    stem: str, trackANoteCount: int, trackBNoteCount: int, totalMeasuresA: int, arb: UrtextArbitrationResult,
    *, beliefLedger: dict[str, Any] | None = None, redNotes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build byte-deterministic `<PascalStem>UrtextDiff.json` payload (ZERO UUID or timestamps)."""
    orderedEdits = sorted(arb.edits, key=lambda e: (e.measure, e.onsetSec, e.droppedPitch, e.action))
    orderedRed = list(redNotes or ())
    return {
        "schema_version": "1.0",
        "piece_stem": toPascalStem(stem),
        "archetype": arb.archetype,
        "mode": arb.mode,
        "applied": bool(arb.applied),
        "idiom_priors": arb.idiomPriors.model_dump(),
        "piece_cluster_rate": round(float(arb.pieceClusterRate), 5),
        "track_a_note_count": int(trackANoteCount),
        "track_b_note_count": int(trackBNoteCount),
        "total_measures": int(totalMeasuresA),
        "edits_applied": len(orderedEdits),
        "edits": [e.model_dump() for e in orderedEdits],
        "red_notes_applied": len(orderedRed),
        "red_notes": orderedRed,
        "belief_ledger": beliefLedger or {"schema_version": "1.0", "status": "abstained", "accepted_count": 0, "entries": []},
    }


def writeUrtextDiffJson(outPath: Path, payload: dict[str, Any]) -> Path:
    """Persist deterministic Urtext diff JSON with stable key ordering and trailing newline."""
    outPath.parent.mkdir(parents=True, exist_ok=True)
    outPath.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return outPath


def _vectorizedMeasures(notes: list[NoteEvent], starts: np.ndarray, nBars: int) -> np.ndarray:
    if not notes:
        return np.empty(0, dtype=np.int32)
    onsets = np.fromiter((n.onsetSec for n in notes), dtype=np.float64, count=len(notes))
    return np.clip(np.searchsorted(starts, onsets + 0.025, side="right"), 1, nBars).astype(np.int32)


def _mergeHaloSpans(editedMeasures: set[int], nBars: int) -> list[tuple[int, int]]:
    spans = sorted((max(1, m - 1), min(nBars, m + 1)) for m in editedMeasures)
    merged: list[tuple[int, int]] = []
    for lo, hi in spans:
        if merged and lo <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def _applyHaloVoicing(
    haloNotes: list[NoteEvent], haloMeas: np.ndarray, editedMeasures: set[int],
    printedDyns: dict[int, str], isGrandPiano: bool, repairedKeys: set[tuple[int, float]],
) -> list[NoteEvent]:
    isTop = _flagTopVoiceNotes(haloNotes)
    out: list[NoteEvent] = []
    for idx, nt in enumerate(haloNotes):
        mNum = int(haloMeas[idx])
        if mNum not in editedMeasures:
            out.append(nt)
            continue
        dyn = printedDyns.get(mNum, nt.dynamic)
        vel = nt.velocity
        if (nt.midiPitch, nt.onsetSec) in repairedKeys and isTop[idx]:
            lift = int(round(_noteVoicingDelta(nt.instrumentId, True, isGrandPiano)))
            vel = max(1, min(127, int(nt.velocity) + max(0, lift - 1)))
        out.append(nt if (dyn == nt.dynamic and vel == nt.velocity) else nt.model_copy(update={"dynamic": dyn, "velocity": vel}))
    return out


def _collectEditedBarDyns(
    trackAPostRms: CandidateNoteGraph, editedMeasures: set[int], starts: np.ndarray, nBars: int,
) -> dict[int, str]:
    aMeas = _vectorizedMeasures(trackAPostRms.notes, starts, nBars)
    perBarDyn: dict[int, Counter[str]] = {}
    for idx, mNum in enumerate(aMeas):
        if int(mNum) in editedMeasures:
            perBarDyn.setdefault(int(mNum), Counter())[trackAPostRms.notes[idx].dynamic] += 1
    return {m: c.most_common(1)[0][0] for m, c in perBarDyn.items()}


def _restoreUntouchedArticulations(
    refinedNotes: list[NoteEvent],
    origArtMap: dict[tuple[str, int, float], str],
    editedOnsetsByStream: dict[tuple[str, int], list[float]],
) -> list[NoteEvent]:
    """Preserve Track-A DualBandInterpolator articulations on clusters outside ±0.05s of any Urtext edit."""
    out: list[NoteEvent] = []
    for nt in refinedNotes:
        onsets = editedOnsetsByStream.get((nt.instrumentId, nt.voice), ())
        nearEdit = any(abs(float(nt.onsetSec) - tEd) <= 0.05 for tEd in onsets)
        origArt = origArtMap.get((nt.instrumentId, nt.midiPitch, round(float(nt.onsetSec), 4)))
        if (not nearEdit) and origArt is not None and nt.articulation != origArt:
            out.append(nt.model_copy(update={"articulation": origArt}))
        else:
            out.append(nt)
    return out


def _refineSingleHaloSpan(
    spanNotes: list[NoteEvent],
    editedMeasures: set[int],
    starts: np.ndarray,
    nBars: int,
    trackAPostRms: CandidateNoteGraph,
    preset: InstrumentationPreset,
    cfg: "EngineConfig",
    store: "DeTailStore | None",
    prior: "OrchestrationPrior | None",
    rt60Sec: float,
    printedDyns: dict[int, str],
    isGrandPiano: bool,
    bothHandsEdited: bool,
    repairedKeys: set[tuple[int, float]],
    editedStreams: set[tuple[str, int]],
    editedOnsetsByStream: dict[tuple[str, int], list[float]],
) -> tuple[list[NoteEvent], list[NoteEvent]]:
    touched = [n for n in spanNotes if (n.instrumentId, n.voice) in editedStreams]
    untouched = [n for n in spanNotes if (n.instrumentId, n.voice) not in editedStreams]
    origArtMap = {(n.instrumentId, n.midiPitch, round(float(n.onsetSec), 4)): n.articulation for n in touched}
    if isGrandPiano and bothHandsEdited and touched:
        touched = reassignPianoHandsOnNotes(touched, rhId="piano_rh", lhId="piano_lh", beamWidth=8, prior=prior)
    if touched:
        touched = applyArticulationFsm(
            notes=touched, tempoBpm=trackAPostRms.tempoBpm, synthCfg=cfg.synthesis,
            store=store, presetName=preset.name, hallRt60Sec=rt60Sec, pedals=trackAPostRms.pedals,
        )
        touched = _restoreUntouchedArticulations(touched, origArtMap, editedOnsetsByStream)
        tMeas = _vectorizedMeasures(touched, starts, nBars)
        touched = _applyHaloVoicing(touched, tMeas, editedMeasures, printedDyns, isGrandPiano, repairedKeys)
    combined = sorted(untouched + touched, key=lambda n: (n.onsetSec, n.instrumentId, -n.midiPitch))
    combMeas = _vectorizedMeasures(combined, starts, nBars)
    spliced = [combined[i] for i in range(len(combined)) if int(combMeas[i]) in editedMeasures]
    return combined, spliced


def _refineDirtyWindowNotes(
    editedNotes: list[NoteEvent], editedMeasures: set[int], starts: np.ndarray, nBars: int,
    trackAPostRms: CandidateNoteGraph, preset: InstrumentationPreset, cfg: "EngineConfig",
    store: "DeTailStore | None", prior: "OrchestrationPrior | None", rt60Sec: float,
    repairedKeys: set[tuple[int, float]],
    editedStreams: set[tuple[str, int]],
    editedOnsetsByStream: dict[tuple[str, int], list[float]],
) -> tuple[list[NoteEvent], dict[tuple[int, int], list[NoteEvent]]]:
    """Surgically refine ONLY edited `(instrumentId, voice)` streams; copy untouched hands verbatim (<15 ms)."""
    measArr = _vectorizedMeasures(editedNotes, starts, nBars)
    printedDyns = _collectEditedBarDyns(trackAPostRms, editedMeasures, starts, nBars)
    isGrandPiano = _isGrandStaffPiano(preset)
    bothHandsEdited = {"piano_rh", "piano_lh"}.issubset({s[0] for s in editedStreams})
    haloBySpan: dict[tuple[int, int], list[NoteEvent]] = {}
    splicedEdited: list[NoteEvent] = []
    for lo, hi in _mergeHaloSpans(editedMeasures, nBars):
        spanNotes = [editedNotes[i] for i in range(len(editedNotes)) if lo <= int(measArr[i]) <= hi]
        combined, spliced = _refineSingleHaloSpan(
            spanNotes, editedMeasures, starts, nBars, trackAPostRms, preset, cfg, store, prior,
            rt60Sec, printedDyns, isGrandPiano, bothHandsEdited, repairedKeys, editedStreams, editedOnsetsByStream,
        )
        splicedEdited.extend(spliced)
        haloBySpan[(lo, hi)] = combined
    finalNotes = [editedNotes[i] for i in range(len(editedNotes)) if int(measArr[i]) not in editedMeasures]
    finalNotes.extend(splicedEdited)
    finalNotes.sort(key=lambda n: (n.onsetSec, n.instrumentId, -n.midiPitch))
    return finalNotes, haloBySpan


def _refreshEditedBarPopulisGrids(
    graphB: CandidateNoteGraph, editedMeasures: set[int], starts: np.ndarray, nBars: int,
) -> dict[int, str]:
    prefGrids = dict(graphB.populisPreferredGrids)
    beatsPerBar = max(1.0, float(graphB.timeSigNum) * (4.0 / max(1, int(graphB.timeSigDen))))
    measArr = _vectorizedMeasures(graphB.notes, starts, nBars)
    countsByBarInst: dict[int, dict[str, int]] = {}
    for idx, n in enumerate(graphB.notes):
        mNum = int(measArr[idx])
        if mNum in editedMeasures:
            bm = countsByBarInst.setdefault(mNum, {})
            bm[n.instrumentId] = bm.get(n.instrumentId, 0) + 1
    for mNum, instCounts in countsByBarInst.items():
        prefGrids[mNum] = _inferGridFromDensity(max(instCounts.values()) / beatsPerBar)
    return prefGrids


def _quantizeDirtySpanSlots(
    graphB: CandidateNoteGraph, spanNotes: list[NoteEvent], lo: int, hi: int,
    editedMeasures: set[int], beatsPerMeasure: float, measureDivs: int, cfg: "EngineConfig",
) -> list[QuantizedSlot]:
    bts = graphB.beatTimesSec
    bStart = int(round((lo - 1) * beatsPerMeasure))
    bEnd = min(len(bts), int(round(hi * beatsPerMeasure)) + 1)
    if len(bts) < 2 or bEnd - bStart < 2:
        return []
    subPref = {
        m - lo + 1: graphB.populisPreferredGrids[m]
        for m in range(lo, hi + 1) if m in graphB.populisPreferredGrids
    }
    subGraph = graphB.model_copy(update={
        "notes": spanNotes, "quantizedSlots": [], "beatTimesSec": bts[bStart:bEnd], "populisPreferredGrids": subPref,
    })
    qSub, _ = quantizeGraphDp(subGraph, cfg=cfg.conductor)
    shiftDiv = bStart * DIVISIONS_PER_QUARTER
    return [
        sl.model_copy(update={"startDiv": sl.startDiv + shiftDiv, "endDiv": sl.endDiv + shiftDiv})
        for sl in qSub.quantizedSlots if (((sl.startDiv + shiftDiv) // measureDivs) + 1) in editedMeasures
    ]


def _clampAndSortLockedSlots(merged: list[QuantizedSlot], maxTotalDivs: int) -> list[QuantizedSlot]:
    clamped = [
        sl if min(maxTotalDivs, sl.endDiv) == sl.endDiv else sl.model_copy(update={"endDiv": min(maxTotalDivs, sl.endDiv)})
        for sl in merged if sl.startDiv < maxTotalDivs and min(maxTotalDivs, sl.endDiv) > sl.startDiv
    ]
    clamped.sort(key=lambda s: (s.instrumentId, s.voice, s.startDiv, -s.midiPitch))
    return clamped


def _requantizeEditedBarsLocked(
    graphB: CandidateNoteGraph, trackAPostRms: CandidateNoteGraph,
    haloBySpan: dict[tuple[int, int], list[NoteEvent]], editedMeasures: set[int],
    editedInsts: set[str], beatsPerMeasure: float, measureDivs: int, totalMeasuresA: int, cfg: "EngineConfig",
) -> list[QuantizedSlot]:
    """Re-quantize only edited instruments inside dirty bar slices; copy untouched hands verbatim from Track A."""
    maxTotalDivs = totalMeasuresA * measureDivs
    if not (trackAPostRms.quantizedSlots and len(graphB.beatTimesSec) >= 2 and haloBySpan):
        qFull, _ = quantizeGraphDp(graphB, cfg=cfg.conductor)
        return _clampAndSortLockedSlots(list(qFull.quantizedSlots), maxTotalDivs)

    merged = [
        sl for sl in trackAPostRms.quantizedSlots
        if (((sl.startDiv // measureDivs) + 1) not in editedMeasures) or (sl.instrumentId not in editedInsts)
    ]
    for (lo, hi), spanNotes in haloBySpan.items():
        if spanNotes:
            newSlots = _quantizeDirtySpanSlots(graphB, spanNotes, lo, hi, editedMeasures, beatsPerMeasure, measureDivs, cfg)
            merged.extend(sl for sl in newSlots if sl.instrumentId in editedInsts)
    return _clampAndSortLockedSlots(merged, maxTotalDivs)


def _shallowForkGraph(src: CandidateNoteGraph, **overrides: Any) -> CandidateNoteGraph:
    """Copy-on-Write Track-B fork (<1 ms vs 400 ms Pydantic deep copy); never mutates Track A."""
    base: dict[str, Any] = {
        "notes": list(src.notes), "quantizedSlots": [], "octaveShifts": [],
        "notesPerInstrument": dict(src.notesPerInstrument),
        "populisPreferredGrids": dict(src.populisPreferredGrids),
        "populisMotifAnchors": dict(src.populisMotifAnchors),
        "beatPlaybackDynamics": list(src.beatPlaybackDynamics), "hairpins": list(src.hairpins),
    }
    base.update(overrides)
    return src.model_copy(update=base)


def _partitionArbitratedNotes(
    trackAPreQuant: CandidateNoteGraph,
    arb: UrtextArbitrationResult,
) -> tuple[list[NoteEvent], set[tuple[int, float]], set[tuple[str, int]], dict[tuple[str, int], list[float]]]:
    removedSet, keptSet = set(arb.removedNoteIndices), set(arb.keptNoteIndices)
    editedStreams: set[tuple[str, int]] = set()
    editedOnsetsByStream: dict[tuple[str, int], list[float]] = {}
    editedNotes: list[NoteEvent] = []
    repairedKeys: set[tuple[int, float]] = set()
    for idx, nt in enumerate(trackAPreQuant.notes):
        if idx in removedSet or idx in keptSet:
            sKey = (nt.instrumentId, nt.voice)
            editedStreams.add(sKey)
            editedOnsetsByStream.setdefault(sKey, []).append(float(nt.onsetSec))
        if idx in removedSet:
            continue
        if idx in keptSet:
            nt = nt.model_copy(update={"source": "urtext_repaired"})
            repairedKeys.add((nt.midiPitch, nt.onsetSec))
        editedNotes.append(nt)
    return editedNotes, repairedKeys, editedStreams, editedOnsetsByStream


def _countNotesByInstrument(finalNotes: list[NoteEvent], preset: InstrumentationPreset) -> dict[str, int]:
    counts: dict[str, int] = {inst.id: 0 for inst in preset.instruments}
    for n in finalNotes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    return counts


def _applyWpE2RedNoteOverlay(
    trackAPostRms: CandidateNoteGraph, graphB: CandidateNoteGraph, arb: UrtextArbitrationResult,
    cfg: "EngineConfig", routingPlan: "FeatureRoutingPlan", totalMeasuresA: int, stateTensor: Any | None,
) -> tuple[CandidateNoteGraph, dict[str, Any], list[dict[str, Any]]]:
    """Run WP-E2 Constructive Belief Reinforcement + Dual-Mode Stage 3.3b post-quantization overlay."""
    if not getattr(cfg.export, "enableRedNoteImputation", True):
        return graphB, {"schema_version": "1.0", "status": "disabled", "accepted_count": 0, "entries": []}, []
    if stateTensor is None:
        return graphB, {"schema_version": "1.0", "status": "no_acoustic_state", "accepted_count": 0, "entries": []}, []
    bpOut = runDampedBeliefReinforcement(
        graphB, arb, stateTensor=stateTensor, totalMeasures=totalMeasuresA,
        isTutti=(getattr(routingPlan, "ensembleTier", "") == "tier_3_orchestra"),
    )
    ovOut = applyRedNoteSlotOverlay(trackAPostRms, graphB, bpOut.decisions, totalMeasuresA)
    ledger = dict(bpOut.ledger)
    ledger["overlay_mode_counts"] = dict(sorted(ovOut.modeCounts.items()))
    ledger["overlaid_count"] = len(ovOut.records)
    redPayload = [
        {
            "measure": r.decision.measureNumber, "beat": r.decision.beatInBar, "slot": r.decision.slotIndex,
            "instrument": r.decision.instrumentId, "voice": r.voice, "pitch": r.decision.midiPitch,
            "start_div": r.startDiv, "end_div": r.endDiv, "overlay_mode": r.overlayMode,
            "source": r.decision.sourceKind, "acoustic_channel": r.decision.acousticChannel,
            "z_score": r.decision.acousticZScore, "bp_delta_nats": r.decision.bpDeltaNats,
            "prob": r.decision.posteriorProb, "witness_bars": list(r.decision.witnessBars),
            "reason": r.decision.reason,
        }
        for r in ovOut.records
    ]
    return ovOut.graphB, ledger, redPayload


def buildUrtextTrackB(
    trackAPreQuant: CandidateNoteGraph, trackAPostRms: CandidateNoteGraph, preset: InstrumentationPreset,
    cfg: "EngineConfig", routingPlan: "FeatureRoutingPlan", stem: str, store: "DeTailStore | None" = None,
    prior: "OrchestrationPrior | None" = None, hallProf: "HallAcousticProfile | None" = None,
    songDna: "SongDNAProfile | None" = None, motifGraph: ScoreMotifGraph | None = None, styleOverride: str | None = None,
    stateTensor: Any | None = None,
) -> UrtextTrackBuildOutput:
    """Build Track B (`Urtext`) via unidirectional post-freeze fork + Minimal Phase-3 Tail + WP-E2 Stage 3.3b."""
    t0 = time.perf_counter()
    beatsPerMeasure = float(trackAPostRms.timeSigNum) * (4.0 / max(1, int(trackAPostRms.timeSigDen)))
    measureDivs = int(round(beatsPerMeasure * DIVISIONS_PER_QUARTER))
    totalMeasuresA = _computeTotalMeasures(trackAPostRms, measureDivs, beatsPerMeasure)

    arb = arbitrateUrtextGraph(trackAPreQuant, routingPlan, songDna=songDna, motifGraph=motifGraph, styleOverride=styleOverride)
    tTail0 = time.perf_counter()
    if not arb.edits:
        graphB = _shallowForkGraph(trackAPostRms, quantizedSlots=list(trackAPostRms.quantizedSlots), octaveShifts=list(trackAPostRms.octaveShifts))
    else:
        editedNotes, repairedKeys, editedStreams, editedOnsetsByStream = _partitionArbitratedNotes(trackAPreQuant, arb)
        bounds = computeBarBounds(trackAPreQuant)
        starts = np.array([b[1] for b in bounds], dtype=np.float64) if bounds else np.array([0.0])
        nBars, editedMeasures = max(1, len(bounds)), {e.measure for e in arb.edits}
        rt60Sec = float(hallProf.rt60Sec) if hallProf is not None else float((trackAPreQuant.hallProfile or {}).get("rt60_sec", 0.0))
        finalNotes, haloBySpan = _refineDirtyWindowNotes(
            editedNotes, editedMeasures, starts, nBars, trackAPostRms, preset, cfg, store, prior, rt60Sec,
            repairedKeys, editedStreams, editedOnsetsByStream,
        )
        graphB = _shallowForkGraph(
            trackAPreQuant, notes=finalNotes, notesPerInstrument=_countNotesByInstrument(finalNotes, preset),
            beatPlaybackDynamics=list(trackAPostRms.beatPlaybackDynamics), hairpins=list(trackAPostRms.hairpins),
        )
        prefGrids = _refreshEditedBarPopulisGrids(graphB, editedMeasures, starts, nBars)
        graphB = graphB.model_copy(update={"octaveShifts": detectOctaveShifts(graphB, preset), "populisPreferredGrids": prefGrids})
        graphB = reconcileHairpinsToCalibratedDynamics(graphB)
        editedInsts = {inst for inst, _ in editedStreams}
        lockedSlots = _requantizeEditedBarsLocked(
            graphB, trackAPostRms, haloBySpan, editedMeasures, editedInsts, beatsPerMeasure, measureDivs, totalMeasuresA, cfg,
        )
        graphB = graphB.model_copy(update={"quantizedSlots": lockedSlots})

    graphB, beliefLedger, redPayload = _applyWpE2RedNoteOverlay(
        trackAPostRms, graphB, arb, cfg, routingPlan, totalMeasuresA, stateTensor,
    )
    diffPayload = buildDeterministicUrtextDiff(
        stem, len(trackAPostRms.notes), len(graphB.notes), totalMeasuresA, arb,
        beliefLedger=beliefLedger, redNotes=redPayload,
    )
    now = time.perf_counter()
    return UrtextTrackBuildOutput(graphB, arb, diffPayload, totalMeasuresA, round((now - t0) * 1000.0, 2), round((now - tTail0) * 1000.0, 2))
