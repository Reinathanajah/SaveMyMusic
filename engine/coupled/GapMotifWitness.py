from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
import math
from typing import Literal

import numpy as np

from engine.coupled.UrtextArbitrator import computeBarBounds
from engine.Schema import CandidateNoteGraph, NoteEvent
from engine.structure.BeatTracker import mapTimeToFractionalBeat
WitnessSourceKind = Literal[
    "S1_subset4", "S2A_alternating_pivot", "S2B_cyclic_ostinato", "S2C_octave_cell", "S3_vertical_octave",
]
MAX_POSTING_CAP, MIN_BEAT_ACC_CHROMA_COS, MIN_GAP_IOI_RATIO, MIN_WITNESS_COUNT, SLOT_CLUSTER_SEC = 64, 0.72, 1.55, 2, 0.024
_SUBSET4_IDX6, _SUBSET4_IDX5 = tuple(combinations(range(6), 4)), tuple(combinations(range(5), 4))

@dataclass(frozen=True)
class GapWitnessProposal:
    """Gap-tolerant symbolic witness proposal (Channel S) for a missing attack or vertical chord partner."""
    measureNumber: int
    beatInBar: int
    slotIndex: int
    instrumentId: str
    midiPitch: int
    onsetSec: float
    expectedDurSec: float
    sourceKind: WitnessSourceKind
    witnessCount: int
    contraCount: int
    witnessBars: tuple[int, ...]
    transpositionSemitones: int
    structuralConfidence: float
    reason: str


@dataclass(frozen=True)
class _BeatSlot:
    onsetSec: float
    pitches: tuple[int, ...]
    leadPitch: int

@dataclass
class _BeatRec:
    mNum: int
    beatInBar: int
    instId: str
    startSec: float
    endSec: float
    slots: list[_BeatSlot]
    slotIoi: float
    accChroma: np.ndarray

def _clusterBeatNotes(beatNotes: list[NoteEvent]) -> list[_BeatSlot]:
    if not beatNotes:
        return []
    ordered = sorted(beatNotes, key=lambda n: (float(n.onsetSec), int(n.midiPitch)))
    clusters, anchor = [[ordered[0]]], float(ordered[0].onsetSec)
    for n in ordered[1:]:
        if float(n.onsetSec) - anchor <= SLOT_CLUSTER_SEC:
            clusters[-1].append(n)
        else:
            clusters.append([n])
            anchor = float(n.onsetSec)
    return [_BeatSlot(float(np.median([float(x.onsetSec) for x in cl])), (ps := tuple(sorted({int(x.midiPitch) for x in cl}))), ps[-1]) for cl in clusters]

def _beatAccChroma(allNotes: list[NoteEvent], instId: str, t0: float, t1: float) -> np.ndarray:
    vec = np.zeros(12, dtype=np.float64)
    for n in allNotes:
        if n.instrumentId != instId and float(n.onsetSec) < t1 - 0.02 and float(n.offsetSec) > t0 + 0.02:
            vec[int(n.midiPitch) % 12] += max(0.02, min(t1, float(n.offsetSec)) - max(t0, float(n.onsetSec)))
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-9 else vec

def _chromaOk(cA: np.ndarray, cB: np.ndarray, deltaP: int) -> bool:
    hasA, hasB = float(np.linalg.norm(cA)) > 1e-6, float(np.linalg.norm(cB)) > 1e-6
    return True if (not hasA and not hasB) else (False if hasA != hasB else float(np.dot(np.roll(cA, deltaP % 12), cB)) >= MIN_BEAT_ACC_CHROMA_COS)

def _packOneBeatInst(bAbs: int, bpb: int, instId: str, t0: float, t1: float, instNotes: list[NoteEvent], barPool: list[NoteEvent]) -> _BeatRec:
    slots = _clusterBeatNotes(instNotes)
    dts = [slots[k + 1].onsetSec - slots[k].onsetSec for k in range(len(slots) - 1) if slots[k + 1].onsetSec > slots[k].onsetSec + 1e-3]
    ioi = float(np.median(dts)) if dts else max(0.04, (t1 - t0) / max(1, len(slots)))
    return _BeatRec((bAbs // bpb) + 1, bAbs % bpb, instId, t0, t1, slots, ioi, _beatAccChroma(barPool, instId, t0, t1))

def _buildBeatRecords(graph: CandidateNoteGraph) -> tuple[list[_BeatRec], dict[tuple[int, int, str], _BeatRec]]:
    bpb = max(1, int(round(graph.timeSigNum * (4.0 / max(1, int(graph.timeSigDen))))))
    bts, spb = graph.beatTimesSec, 60.0 / max(20.0, float(graph.tempoBpm))
    useDyn = len(bts) >= 2
    nTotal, tailStep = max(len(computeBarBounds(graph)) * bpb, len(bts)), (float(bts[-1] - bts[-2]) if useDyn else spb)
    byBeat, byBar = defaultdict(list), defaultdict(list)
    for n in graph.notes:
        bp = mapTimeToFractionalBeat(float(n.onsetSec), bts, graph.tempoBpm) if useDyn else max(0.0, float(n.onsetSec) / spb)
        bAbs = max(0, min(nTotal - 1, int(math.floor(max(0.0, bp) + 0.045))))
        byBeat[bAbs].append(n)
        byBar[bAbs // bpb].append(n)
    recs, recMap = [], {}
    for bAbs, bNotes in sorted(byBeat.items()):
        t0 = float(bts[bAbs]) if (useDyn and bAbs < len(bts)) else bAbs * spb
        t1 = max(t0 + 0.08, float(bts[bAbs + 1]) if (useDyn and bAbs + 1 < len(bts)) else (t0 + tailStep))
        barPool = byBar.get(bAbs // bpb, bNotes)
        byInst: dict[str, list[NoteEvent]] = defaultdict(list)
        for n in bNotes:
            byInst[n.instrumentId].append(n)
        for instId, instNotes in byInst.items():
            r = _packOneBeatInst(bAbs, bpb, instId, t0, t1, instNotes, barPool)
            recs.append(r)
            recMap[(r.mNum, r.beatInBar, instId)] = r
    return recs, recMap

def _detectGapSlots(rec: _BeatRec, targetN: int, refIoi: float) -> list[tuple[int, float]]:
    nObs, need = len(rec.slots), targetN - len(rec.slots)
    if need <= 0 or nObs < 3 or refIoi <= 0.015:
        return []
    thresh = MIN_GAP_IOI_RATIO * refIoi
    gaps = [(0, max(rec.startSec, rec.slots[0].onsetSec - refIoi))] if (rec.slots[0].onsetSec - rec.startSec >= thresh) else []
    shift = len(gaps)
    for k in range(nObs - 1):
        dt = rec.slots[k + 1].onsetSec - rec.slots[k].onsetSec
        if dt >= thresh:
            nHere = min(need - len(gaps), max(1, int(round(dt / refIoi)) - 1))
            gaps.extend((k + shift + j, rec.slots[k].onsetSec + j * (dt / float(nHere + 1))) for j in range(1, nHere + 1) if k + shift + j < targetN)
            shift += nHere
    if len(gaps) < need and (rec.endSec - rec.slots[-1].onsetSec) >= thresh:
        gaps.append((targetN - 1, min(rec.endSec - 0.02, rec.slots[-1].onsetSec + refIoi)))
    return gaps if len(gaps) == need else []

def _buildSubset4Index(recs: list[_BeatRec]) -> dict[tuple, list[_BeatRec]]:
    idx: dict[tuple, list[_BeatRec]] = defaultdict(list)
    for r in recs:
        if (nS := len(r.slots)) not in (5, 6):
            continue
        ps = [s.leadPitch for s in r.slots]
        for sub in (_SUBSET4_IDX6 if nS == 6 else _SUBSET4_IDX5):
            post = idx[(r.instId, nS, sub, ps[sub[1]] - ps[sub[0]], ps[sub[2]] - ps[sub[0]], ps[sub[3]] - ps[sub[0]])]
            if len(post) < MAX_POSTING_CAP:
                post.append(r)
    return idx

def _voteSubsetPeers(rec: _BeatRec, peers: list[_BeatRec], obsPos: list[int], obsP: list[int], sub0: int, mSlot: int) -> tuple[int, set[int], int] | None:
    votes: dict[int, set[int]] = defaultdict(set)
    transMap: dict[int, int] = {}
    for peer in peers:
        if peer.mNum == rec.mNum:
            continue
        dp = obsP[0] - peer.slots[sub0].leadPitch
        if not all(peer.slots[pos].leadPitch + dp == obsP[k] for k, pos in enumerate(obsPos)) or not _chromaOk(rec.accChroma, peer.accChroma, dp):
            continue
        if 21 <= (candP := peer.slots[mSlot].leadPitch + dp) <= 108:
            votes[candP].add(peer.mNum)
            transMap[candP] = dp
    if len(votes) != 1:
        return None
    candP, witBars = next(iter(votes.items()))
    return (candP, witBars, transMap[candP]) if len(witBars) >= MIN_WITNESS_COUNT else None


def _refIoiForRec(r: _BeatRec, recMap: dict[tuple[int, int, str], _BeatRec]) -> float:
    nbrs = [b.slotIoi for nb in (r.beatInBar - 1, r.beatInBar + 1) if (b := recMap.get((r.mNum, nb, r.instId))) is not None and len(b.slots) >= 5]
    return float(np.median(nbrs)) if nbrs else r.slotIoi

def _proposeSource1ForRec(r: _BeatRec, recMap: dict[tuple[int, int, str], _BeatRec], sIdx: dict[tuple, list[_BeatRec]]) -> list[GapWitnessProposal]:
    refIoi = _refIoiForRec(r, recMap)
    tgtN, gaps = next(((t, g) for t in (6, 5) if t > len(r.slots) and (g := _detectGapSlots(r, t, refIoi))), (0, []))
    if not gaps:
        return []
    obsPos, obsP = [pos for pos in range(tgtN) if pos not in {g[0] for g in gaps}], [s.leadPitch for s in r.slots]
    peers = sIdx.get((r.instId, tgtN, tuple(obsPos[:4]), obsP[1] - obsP[0], obsP[2] - obsP[0], obsP[3] - obsP[0]))
    if not peers:
        return []
    out: list[GapWitnessProposal] = []
    for mSlot, estOn in gaps:
        if (res := _voteSubsetPeers(r, peers, obsPos, obsP, obsPos[0], mSlot)) is not None:
            candP, wBars, dp = res
            out.append(GapWitnessProposal(r.mNum, r.beatInBar, mSlot, r.instId, candP, round(estOn, 4), round(refIoi, 4), "S1_subset4", len(wBars), 0, tuple(sorted(wBars)), dp, round(min(0.95, 0.72 + 0.06 * min(4, len(wBars))), 4), f"S1 4-subset ({len(wBars)} bars)"))
    return out

def _evalPivot(r: _BeatRec, mSlot: int, estOn: float, barIoi: float, slotP: dict[int, int], recMap: dict[tuple[int, int, str], _BeatRec]) -> GapWitnessProposal | None:
    parity = mSlot % 2
    pivs = [p for pos, p in slotP.items() if pos % 2 == parity]
    for adjB in (r.beatInBar - 1, r.beatInBar + 1):
        adj = recMap.get((r.mNum, adjB, r.instId))
        if adj is not None and len(adj.slots) == 6:
            pivs.extend(adj.slots[k].leadPitch for k in range(parity, 6, 2))
    return GapWitnessProposal(r.mNum, r.beatInBar, mSlot, r.instId, pivs[0], round(estOn, 4), round(barIoi, 4), "S2A_alternating_pivot", len(pivs), 0, (r.mNum,), 0, 0.88, f"S2A pivot ({len(pivs)} slots)") if (len(pivs) >= 3 and len(set(pivs)) == 1) else None

def _evalOctaveCell(r: _BeatRec, mSlot: int, estOn: float, barIoi: float, slotP: dict[int, int]) -> GapWitnessProposal | None:
    diffs = [r.slots[k + 1].leadPitch - r.slots[k].leadPitch for k in range(len(r.slots) - 1)]
    octPairs = sum(1 for d in diffs if abs(d) == 12)
    if octPairs < 2 or (mSlot - 1) not in slotP or (mSlot + 1) not in slotP or slotP[mSlot - 1] != slotP[mSlot + 1]:
        return None
    candOct = slotP[mSlot - 1] + (12 if 12 in diffs else -12)
    return GapWitnessProposal(r.mNum, r.beatInBar, mSlot, r.instId, candOct, round(estOn, 4), round(barIoi, 4), "S2C_octave_cell", octPairs + 1, 0, (r.mNum,), 0, 0.84, f"S2C +-12 octave ({octPairs} pairs)") if 21 <= candOct <= 108 else None

def _evalCyclicOstinato(r: _BeatRec, mSlot: int, estOn: float, barIoi: float, slotP: dict[int, int], recMap: dict[tuple[int, int, str], _BeatRec]) -> GapWitnessProposal | None:
    flat: list[int | None] = []
    tgtIdx = -1
    for bIdx in range(4):
        br = recMap.get((r.mNum, bIdx, r.instId))
        if bIdx == r.beatInBar:
            tgtIdx = len(flat) + mSlot
            flat.extend(slotP.get(pos) for pos in range(6))
        else:
            flat.extend([s.leadPitch for s in br.slots] if (br is not None and len(br.slots) == 6) else [None] * 6)
    for period in (4, 6, 12):
        vals = [flat[j] for j in range(tgtIdx % period, len(flat), period) if j != tgtIdx and flat[j] is not None]
        if len(vals) >= 2 and len(set(vals)) == 1:
            return GapWitnessProposal(r.mNum, r.beatInBar, mSlot, r.instId, int(vals[0]), round(estOn, 4), round(barIoi, 4), "S2B_cyclic_ostinato", len(vals), 0, (r.mNum,), 0, 0.85, f"S2B period-{period} ostinato ({len(vals)} cycles)")
    return None

def _evalSource2Rec(r: _BeatRec, barIoi: float, recMap: dict[tuple[int, int, str], _BeatRec]) -> list[GapWitnessProposal]:
    gaps = _detectGapSlots(r, 6, barIoi) if len(r.slots) in (4, 5) else []
    if not gaps:
        return []
    slotP = {pos: r.slots[k].leadPitch for k, pos in enumerate(p for p in range(6) if p not in {g[0] for g in gaps})}
    out: list[GapWitnessProposal] = []
    for mSlot, estOn in gaps:
        prop = _evalPivot(r, mSlot, estOn, barIoi, slotP, recMap) or _evalOctaveCell(r, mSlot, estOn, barIoi, slotP) or _evalCyclicOstinato(r, mSlot, estOn, barIoi, slotP, recMap)
        if prop is not None:
            out.append(prop)
    return out

def _proposeSource2Bar(bRecs: list[_BeatRec], recMap: dict[tuple[int, int, str], _BeatRec]) -> list[GapWitnessProposal]:
    fullIois = [r.slotIoi for r in bRecs if len(r.slots) >= 5]
    if not fullIois:
        return []
    barIoi = float(np.median(fullIois))
    return [p for r in bRecs for p in _evalSource2Rec(r, barIoi, recMap)]

def _voteVerticalSlot(r: _BeatRec, sIdx: int, peers: list[_BeatRec]) -> GapWitnessProposal | None:
    sl, p0 = r.slots[sIdx], r.slots[0].leadPitch
    votes: dict[int, set[int]] = defaultdict(set)
    transMap: dict[int, int] = {}
    for peer in peers:
        if peer.mNum == r.mNum:
            continue
        dp = p0 - peer.slots[0].leadPitch
        if not _chromaOk(r.accChroma, peer.accChroma, dp):
            continue
        pSet = {p + dp for p in peer.slots[sIdx].pitches if 21 <= p + dp <= 108}
        miss = pSet - set(sl.pitches)
        if len(miss) == 1 and set(sl.pitches).issubset(pSet):
            cP = next(iter(miss))
            votes[cP].add(peer.mNum)
            transMap[cP] = dp
    if len(votes) != 1:
        return None
    cP, wBars = next(iter(votes.items()))
    return GapWitnessProposal(r.mNum, r.beatInBar, sIdx, r.instId, cP, round(sl.onsetSec, 4), round(r.slotIoi, 4), "S3_vertical_octave", len(wBars), 0, tuple(sorted(wBars)), transMap[cP], 0.86, f"S3 vertical octave ({len(wBars)} bars)") if len(wBars) >= MIN_WITNESS_COUNT else None

def _proposeSource3Rec(r: _BeatRec, peers: list[_BeatRec]) -> list[GapWitnessProposal]:
    if len(peers) < MIN_WITNESS_COUNT + 1:
        return []
    return [prop for sIdx, sl in enumerate(r.slots) if len(sl.pitches) == 1 and (prop := _voteVerticalSlot(r, sIdx, peers)) is not None]

def _buildVerticalSigIndex(recs: list[_BeatRec]) -> dict[tuple, list[_BeatRec]]:
    sigIdx: dict[tuple, list[_BeatRec]] = defaultdict(list)
    for r in recs:
        if len(r.slots) >= 2:
            ps = [s.leadPitch for s in r.slots]
            post = sigIdx[(r.instId, len(r.slots), tuple(p - ps[0] for p in ps[1:]))]
            if len(post) < MAX_POSTING_CAP:
                post.append(r)
    return sigIdx

def _proposeSource3(recs: list[_BeatRec], byBar: dict[tuple[str, int], list[_BeatRec]]) -> list[GapWitnessProposal]:
    sigIdx, out = _buildVerticalSigIndex(recs), []
    for (instId, _), bRecs in sorted(byBar.items()):
        allSl = [s for r in bRecs for s in r.slots]
        if len(allSl) < 4 or sum(1 for s in allSl if len(s.pitches) >= 2) < max(3, int(math.ceil(0.60 * len(allSl)))):
            continue
        for r in bRecs:
            if len(r.slots) >= 2:
                ps = [s.leadPitch for s in r.slots]
                out.extend(_proposeSource3Rec(r, sigIdx.get((instId, len(r.slots), tuple(p - ps[0] for p in ps[1:])), [])))
    return out


def findGapMotifWitnesses(graph: CandidateNoteGraph, *, rhoImp: float = 0.0, rhoOdd: float = 0.0) -> list[GapWitnessProposal]:
    """H-07 Gap-Tolerant Motif Witness Engine (Sources 1, 2A/2B/2C, 3; sibling to untouched ScoreMotifGraph)."""
    if not graph.notes or rhoImp >= 0.40 or rhoOdd >= 0.50:
        return []
    recs, recMap = _buildBeatRecords(graph)
    if not recs:
        return []
    sIdx, byBar = _buildSubset4Index(recs), defaultdict(list)
    for r in recs:
        byBar[(r.instId, r.mNum)].append(r)
    raw = [p for r in recs if len(r.slots) in (4, 5) for p in _proposeSource1ForRec(r, recMap, sIdx)]
    for bRecs in byBar.values():
        raw.extend(_proposeSource2Bar(bRecs, recMap))
    raw.extend(_proposeSource3(recs, byBar))
    best: dict[tuple[int, int, int, str, int], GapWitnessProposal] = {}
    for prop in raw:
        key = (prop.measureNumber, prop.beatInBar, prop.slotIndex, prop.instrumentId, prop.midiPitch)
        if key not in best or (prop.structuralConfidence, prop.witnessCount) > (best[key].structuralConfidence, best[key].witnessCount):
            best[key] = prop
    return sorted(best.values(), key=lambda p: (p.measureNumber, p.beatInBar, p.slotIndex, p.instrumentId, p.midiPitch))
