from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import Field

from engine.coupled.ScoreMotifGraph import ScoreMotifGraph, buildScoreMotifGraph
from engine.Schema import CamelModel, CandidateNoteGraph, FrozenCamelModel, NoteEvent
from engine.structure.BarGridSSOT import beatsPerBarForMeter, canonicalBarBoundsFromGraph, resolveBeatStepForMeter

if TYPE_CHECKING:
    from engine.dna.DNASolver import SongDNAProfile

_BARLINE_ANTICIPATION_SEC = 0.025


class IdiomPriorTuple(FrozenCamelModel):
    """4 decoupled idiomatic priors (`rhoVert`, `rhoMel`, `rhoImp`, `rhoOdd`) in `[0, 1]^4`."""
    rhoVert: float = Field(ge=0.0, le=1.0)
    rhoMel: float = Field(ge=0.0, le=1.0)
    rhoImp: float = Field(ge=0.0, le=1.0)
    rhoOdd: float = Field(ge=0.0, le=1.0)


_RAW_PRIORS: dict[str, tuple[float, float, float, float]] = {
    "bach": (0.04, 0.18, 0.02, 0.02), "mozart": (0.03, 0.15, 0.02, 0.02), "chopin": (0.06, 0.45, 0.04, 0.04),
    "liszt": (0.08, 0.55, 0.05, 0.05), "mahler": (0.12, 0.58, 0.05, 0.08), "extended_modern": (0.38, 0.72, 0.15, 0.30),
    "jazz_bebop": (0.35, 0.75, 0.85, 0.12), "jazz_modal": (0.42, 0.68, 0.82, 0.20), "jazz_free": (0.65, 0.88, 0.95, 0.45),
    "prog_metal": (0.35, 0.65, 0.25, 0.85), "bartok_cluster": (0.58, 0.70, 0.10, 0.45), "atonal_serial": (0.62, 0.90, 0.12, 0.35),
    "unknown": (0.10, 0.35, 0.10, 0.10),
}
IDIOM_PRIOR_TABLE: dict[str, IdiomPriorTuple] = {
    k: IdiomPriorTuple(rhoVert=v[0], rhoMel=v[1], rhoImp=v[2], rhoOdd=v[3]) for k, v in _RAW_PRIORS.items()
}


class UrtextEditRecord(CamelModel):
    """Single verified Stage-1A Urtext edit emitted into deterministic `UrtextDiff.json`."""
    measure: int = Field(ge=1)
    slotIndex: int = Field(ge=0)
    instrumentId: str
    action: Literal["delete_split_key"] = "delete_split_key"
    droppedPitch: int = Field(ge=21, le=108)
    keptPitch: int = Field(ge=21, le=108)
    onsetSec: float = Field(ge=0.0)
    offsetSec: float = Field(gt=0.0)
    dtOnMs: float = Field(ge=0.0)
    dtOffMs: float = Field(ge=0.0)
    localMonophony: float = Field(ge=0.0, le=1.0)
    witnessCount: int = Field(ge=0)
    witnessBars: list[int] = Field(default_factory=list)
    contraCount: int = Field(default=0, ge=0)
    pieceClusterRate: float = Field(ge=0.0, le=1.0)
    logOddsNats: float
    posteriorProb: float = Field(ge=0.0, le=1.0)


class UrtextArbitrationResult(CamelModel):
    """Complete Stage-1A 6-Gate Urtext Arbitration decision ledger."""
    applied: bool = False
    archetype: str = "hammered_plucked_poly"
    mode: str = "off"
    idiomPriors: IdiomPriorTuple = Field(default_factory=lambda: IDIOM_PRIOR_TABLE["unknown"])
    pieceClusterRate: float = 0.0
    edits: list[UrtextEditRecord] = Field(default_factory=list)
    removedNoteIndices: list[int] = Field(default_factory=list)
    keptNoteIndices: list[int] = Field(default_factory=list)


_BarIndex = tuple[dict[tuple[int, str], list[list[int]]], dict[tuple[int, str], float], dict[tuple[int, str], np.ndarray], int, int]


def _isOddMeter(timeSigNum: int, timeSigDen: int) -> bool:
    """Return True for irregular/additive meters (5/4, 7/8, 15/8, 5/16) and False for standard binary/compound meters."""
    beatsPerBarForMeter(timeSigNum, timeSigDen)
    num, den = int(timeSigNum), int(timeSigDen)
    if num in (1, 2, 3, 4) or (num == 8 and den == 8):
        return False
    return not (den in (4, 8, 16) and num in (6, 9, 12))


def _resolveMotifBeatsPerBar(graph: CandidateNoteGraph) -> int:
    spb = 60.0 / max(20.0, float(graph.tempoBpm))
    step = resolveBeatStepForMeter(int(graph.timeSigNum), int(graph.timeSigDen), graph.beatTimesSec, spb, None)
    return max(1, int(round(step)))


def computeBarBounds(graph: CandidateNoteGraph) -> list[tuple[int, float, float]]:
    """Compute exact 1-based `(measureNumber, startSec, endSec)` spans via `BarGridSSOT`."""
    maxNoteEnd = max((float(n.offsetSec) for n in graph.notes if math.isfinite(float(n.offsetSec))), default=0.0)
    return canonicalBarBoundsFromGraph(graph, minDurationSec=maxNoteEnd)


def _clusterBarHandSlots(noteIndices: list[int], notes: list[NoteEvent]) -> tuple[list[list[int]], float]:
    if not noteIndices:
        return [], 0.15
    ordered = sorted(noteIndices, key=lambda i: (notes[i].onsetSec, notes[i].midiPitch))
    sepDts: list[float] = []
    anchorT = notes[ordered[0]].onsetSec
    for i in ordered[1:]:
        dt = notes[i].onsetSec - anchorT
        if dt > 0.015:
            sepDts.append(dt)
            anchorT = notes[i].onsetSec
    localIoi = float(np.median(sepDts)) if sepDts else 0.15
    tol = min(0.015, max(0.004, 0.28 * localIoi))
    slots: list[list[int]] = [[ordered[0]]]
    slotT = notes[ordered[0]].onsetSec
    for i in ordered[1:]:
        if (notes[i].onsetSec - slotT) <= tol:
            slots[-1].append(i)
        else:
            slots.append([i])
            slotT = notes[i].onsetSec
    return slots, localIoi


def _accompanimentChroma(barIndices: list[int], handId: str, notes: list[NoteEvent]) -> np.ndarray:
    vec = np.zeros(12, dtype=np.float64)
    for idx in barIndices:
        if notes[idx].instrumentId != handId:
            vec[notes[idx].midiPitch % 12] += max(0.02, float(notes[idx].offsetSec - notes[idx].onsetSec))
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-9 else vec


def _groupValidNotesByBar(notes: list[NoteEvent], bounds: list[tuple[int, float, float]]) -> dict[int, list[int]]:
    nBars = len(bounds)
    byBar: dict[int, list[int]] = {m: [] for m in range(1, nBars + 1)}
    validIdxs = [i for i, n in enumerate(notes) if math.isfinite(float(n.onsetSec)) and math.isfinite(float(n.offsetSec))]
    if not validIdxs or nBars <= 0:
        return byBar
    starts = np.array([b[1] for b in bounds], dtype=np.float64)
    onsets = np.fromiter((notes[i].onsetSec for i in validIdxs), dtype=np.float64, count=len(validIdxs))
    meas = np.clip(np.searchsorted(starts, onsets + _BARLINE_ANTICIPATION_SEC, side="right"), 1, nBars)
    for idx, mNum in zip(validIdxs, meas.tolist()):
        byBar[mNum].append(idx)
    return byBar


def _indexBarHands(notes: list[NoteEvent], bounds: list[tuple[int, float, float]]) -> _BarIndex:
    byBar = _groupValidNotesByBar(notes, bounds)
    handSlots, handIoi, accByBarHand, totSlots, totM2 = {}, {}, {}, 0, 0
    for mNum, barIdxs in byBar.items():
        hands: dict[str, list[int]] = {}
        for idx in barIdxs:
            hands.setdefault(notes[idx].instrumentId, []).append(idx)
        for handId, hIdxs in hands.items():
            slots, localIoi = _clusterBarHandSlots(hIdxs, notes)
            handSlots[(mNum, handId)], handIoi[(mNum, handId)] = slots, localIoi
            accByBarHand[(mNum, handId)] = _accompanimentChroma(barIdxs, handId, notes)
            totSlots += len(slots)
            totM2 += sum(1 for sl in slots if len(sl) == 2 and abs(notes[sl[0]].midiPitch - notes[sl[1]].midiPitch) in (1, 2))
    return handSlots, handIoi, accByBarHand, totSlots, totM2


def _computeSequentialityWithCache(
    graph: CandidateNoteGraph,
    motifGraph: ScoreMotifGraph | None = None,
    bounds: list[tuple[int, float, float]] | None = None,
    barIndex: _BarIndex | None = None,
) -> dict[str, float]:
    oddMeter = 1.0 if _isOddMeter(graph.timeSigNum, graph.timeSigDen) else 0.0
    if not graph.notes:
        return {"motifRepeatFrac": 0.0, "oddMeterFrac": oddMeter, "verticalClusterRate": 0.0, "pcEntropy": 0.0}
    pcs = np.bincount([n.midiPitch % 12 for n in graph.notes], minlength=12).astype(np.float64)
    probs = pcs / max(1.0, float(pcs.sum()))
    nz = probs[probs > 0.0]
    pcEntropy = float(-np.sum(nz * np.log2(nz)) / math.log2(12.0))
    effBounds = bounds if bounds is not None else computeBarBounds(graph)
    bpb = _resolveMotifBeatsPerBar(graph)
    mg = (
        motifGraph
        if (motifGraph is not None and motifGraph.nMeasures == len(effBounds))
        else buildScoreMotifGraph(graph.notes, len(effBounds), graph.beatTimesSec, graph.tempoBpm, bpb)
    )
    repBars = sum(1 for m in range(1, len(effBounds) + 1) if mg.candidateBarsForMeasure(m))
    motifRepeatFrac = repBars / float(max(1, len(effBounds)))
    _, _, _, totSlots, totM2 = barIndex if barIndex is not None else _indexBarHands(graph.notes, effBounds)
    vertRate = totM2 / float(max(1, totSlots))
    return {
        "motifRepeatFrac": round(motifRepeatFrac, 4), "oddMeterFrac": oddMeter,
        "verticalClusterRate": round(vertRate, 4), "pcEntropy": round(pcEntropy, 4),
    }


def computeSequentialityPrior(graph: CandidateNoteGraph, motifGraph: ScoreMotifGraph | None = None) -> dict[str, float]:
    """H-05: Zero-shot sequentiality features separating sequential classical from Jazz/Prog/Modern."""
    return _computeSequentialityWithCache(graph, motifGraph=motifGraph)


def _blendSequentialityIntoPriors(
    base: IdiomPriorTuple,
    graph: CandidateNoteGraph,
    motifGraph: ScoreMotifGraph | None,
    bounds: list[tuple[int, float, float]] | None = None,
    barIndex: _BarIndex | None = None,
) -> IdiomPriorTuple:
    seq = _computeSequentialityWithCache(graph, motifGraph=motifGraph, bounds=bounds, barIndex=barIndex)
    rhoOdd = max(base.rhoOdd, 0.85 if seq["oddMeterFrac"] > 0.0 else base.rhoOdd)
    rhoVert = max(base.rhoVert, min(0.75, seq["verticalClusterRate"] * 6.0))
    if seq["motifRepeatFrac"] < 0.20 and seq["pcEntropy"] >= 0.88:
        impBoost = 0.45
    elif seq["oddMeterFrac"] > 0.0 and seq["motifRepeatFrac"] < 0.45:
        impBoost = 0.25
    else:
        impBoost = 0.0
    rhoImp = min(0.95, max(base.rhoImp, impBoost))
    return IdiomPriorTuple(rhoVert=round(rhoVert, 4), rhoMel=base.rhoMel, rhoImp=round(rhoImp, 4), rhoOdd=round(rhoOdd, 4))


def _resolveBaseIdiomPrior(songDna: "SongDNAProfile | None", styleOverride: str | None) -> IdiomPriorTuple:
    if styleOverride is not None and styleOverride != "":
        key = str(styleOverride).strip().lower()
        if key not in IDIOM_PRIOR_TABLE:
            raise ValueError(f"Unknown styleOverride {styleOverride!r}; expected one of {sorted(IDIOM_PRIOR_TABLE)}")
        return IDIOM_PRIOR_TABLE[key]
    if songDna is not None and songDna.composerAffinity:
        acc, totW = np.zeros(4, dtype=np.float64), 0.0
        for label, weight in songDna.composerAffinity.items():
            w = max(0.0, float(weight))
            normLabel = str(label).strip().lower()
            if w > 0.0 and normLabel in _RAW_PRIORS:
                acc += w * np.array(_RAW_PRIORS[normLabel], dtype=np.float64)
                totW += w
        if totW > 1e-6:
            v = acc / totW
            return IdiomPriorTuple(rhoVert=round(v[0], 4), rhoMel=round(v[1], 4), rhoImp=round(v[2], 4), rhoOdd=round(v[3], 4))
    if songDna is not None and songDna.dominantStyle:
        domKey = str(songDna.dominantStyle).strip().lower()
        if domKey in IDIOM_PRIOR_TABLE:
            return IDIOM_PRIOR_TABLE[domKey]
    return IDIOM_PRIOR_TABLE["unknown"]


def resolveIdiomPriors(
    songDna: "SongDNAProfile | None" = None,
    styleOverride: str | None = None,
    graph: CandidateNoteGraph | None = None,
    motifGraph: ScoreMotifGraph | None = None,
) -> IdiomPriorTuple:
    """Resolve 4 decoupled idiomatic priors (`rhoVert`, `rhoMel`, `rhoImp`, `rhoOdd`) from DNA + sequentiality."""
    base = _resolveBaseIdiomPrior(songDna, styleOverride)
    return _blendSequentialityIntoPriors(base, graph, motifGraph) if graph is not None else base
