from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
import math
from typing import Literal

import numpy as np

from engine.Config import PRESETS_DIR, loadPreset
from engine.Schema import CandidateNoteGraph, InstrumentationPreset, NoteEvent
from engine.structure.BarGridSSOT import beatsPerBarForMeter, buildCanonicalBarWindows, interpBeatTime, resolveBeatStepForMeter
from engine.structure.BeatTracker import mapTimeToFractionalBeat

WitnessSourceKind = Literal[
    "S1_subset4", "S2A_alternating_pivot", "S2B_cyclic_ostinato", "S2C_octave_cell", "S3_vertical_octave",
]
MAX_POSTING_CAP = 64
MIN_BEAT_ACC_CHROMA_COS = 0.72
MIN_GAP_IOI_RATIO = 1.55
MIN_LEAD_GAP_IOI_RATIO = 0.75
MIN_WITNESS_COUNT = 2
SLOT_CLUSTER_SEC = 0.024
DEFAULT_PITCH_RANGE: tuple[int, int] = (21, 108)
_SUBSET4_IDX6 = tuple(combinations(range(6), 4))
_SUBSET4_IDX5 = tuple(combinations(range(5), 4))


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
    durSec: float = 0.08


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


def _resolvePitchRanges(graph: CandidateNoteGraph, preset: InstrumentationPreset | None) -> dict[str, tuple[int, int]]:
    eff = preset if preset is not None else (loadPreset(graph.presetName) if (PRESETS_DIR / f"{graph.presetName}.json").exists() else None)
    return {inst.id: (int(inst.midiMin), int(inst.midiMax)) for inst in eff.instruments} if eff is not None else {}


def _clusterBeatNotes(beatNotes: list[NoteEvent]) -> list[_BeatSlot]:
    if not beatNotes:
        return []
    ordered = sorted(beatNotes, key=lambda n: (float(n.onsetSec), int(n.midiPitch)))
    clusters: list[list[NoteEvent]] = [[ordered[0]]]
    anchor = float(ordered[0].onsetSec)
    for n in ordered[1:]:
        if float(n.onsetSec) - anchor <= SLOT_CLUSTER_SEC:
            clusters[-1].append(n)
        else:
            clusters.append([n])
            anchor = float(n.onsetSec)
    out: list[_BeatSlot] = []
    for cl in clusters:
        ps = tuple(sorted({int(x.midiPitch) for x in cl}))
        durSec = float(np.median([max(0.03, float(x.offsetSec) - float(x.onsetSec)) for x in cl]))
        out.append(_BeatSlot(float(np.median([float(x.onsetSec) for x in cl])), ps, ps[-1], durSec))
    return out


def _beatAccChroma(allNotes: list[NoteEvent], instId: str, t0: float, t1: float) -> np.ndarray:
    vec = np.zeros(12, dtype=np.float64)
    for n in allNotes:
        if n.instrumentId != instId and float(n.onsetSec) < t1 - 0.02 and float(n.offsetSec) > t0 + 0.02:
            vec[int(n.midiPitch) % 12] += max(0.02, min(t1, float(n.offsetSec)) - max(t0, float(n.onsetSec)))
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-9 else vec


def _chromaOk(cA: np.ndarray, cB: np.ndarray, deltaP: int) -> bool:
    """Verify accompaniment chroma alignment where `deltaP = pTarget - pPeer` (roll target `cA` by `-deltaP`)."""
    hasA, hasB = float(np.linalg.norm(cA)) > 1e-6, float(np.linalg.norm(cB)) > 1e-6
    if not hasA and not hasB:
        return True
    if hasA != hasB:
        return False
    return float(np.dot(np.roll(cA, (-int(deltaP)) % 12), cB)) >= MIN_BEAT_ACC_CHROMA_COS


def _packOneBeatInst(mNum: int, beatInBar: int, instId: str, t0: float, t1: float, instNotes: list[NoteEvent], barPool: list[NoteEvent]) -> _BeatRec:
    slots = _clusterBeatNotes(instNotes)
    dts = [slots[k + 1].onsetSec - slots[k].onsetSec for k in range(len(slots) - 1) if slots[k + 1].onsetSec > slots[k].onsetSec + 1e-3]
    ioi = float(np.median(dts)) if dts else max(0.04, (t1 - t0) / max(1, len(slots)))
    return _BeatRec(mNum, beatInBar, instId, t0, t1, slots, ioi, _beatAccChroma(barPool, instId, t0, t1))


def _mapBeatToCanonicalBar(
    bAbs: int, t0: float, t1: float, winStarts: np.ndarray, winStartBeats: list[int], bpb: int,
) -> tuple[int, int]:
    if winStarts.size == 0:
        return (bAbs // bpb) + 1, bAbs % bpb
    tProbe = t0 + 0.25 * max(0.02, t1 - t0)
    wIdx = max(0, min(int(winStarts.size) - 1, int(np.searchsorted(winStarts, tProbe, side="right")) - 1))
    return wIdx + 1, max(0, bAbs - winStartBeats[wIdx])


def _collectBeatBuckets(
    graph: CandidateNoteGraph, bts: list[float], useDyn: bool, beatSec: float, nTotal: int,
    winStarts: np.ndarray, winStartBeats: list[int], bpb: int,
) -> tuple[dict[int, list[NoteEvent]], dict[int, list[NoteEvent]], dict[int, tuple[float, float, int, int]]]:
    byBeat: dict[int, list[NoteEvent]] = defaultdict(list)
    byBar: dict[int, list[NoteEvent]] = defaultdict(list)
    beatSpans: dict[int, tuple[float, float, int, int]] = {}
    for n in graph.notes:
        if not (math.isfinite(float(n.onsetSec)) and math.isfinite(float(n.offsetSec))):
            continue
        bp = mapTimeToFractionalBeat(float(n.onsetSec), bts, graph.tempoBpm) if useDyn else max(0.0, float(n.onsetSec) / beatSec)
        bAbs = max(0, min(nTotal - 1, int(math.floor(max(0.0, bp) + 0.045))))
        if bAbs not in beatSpans:
            t0 = interpBeatTime(bts, float(bAbs), beatSec) if useDyn else float(bAbs) * beatSec
            t1 = max(t0 + 0.08, interpBeatTime(bts, float(bAbs + 1), beatSec) if useDyn else float(bAbs + 1) * beatSec)
            mNum, beatInBar = _mapBeatToCanonicalBar(bAbs, t0, t1, winStarts, winStartBeats, bpb)
            beatSpans[bAbs] = (t0, t1, mNum, beatInBar)
        byBeat[bAbs].append(n)
        byBar[beatSpans[bAbs][2]].append(n)
    return byBeat, byBar, beatSpans


def _buildBeatRecords(graph: CandidateNoteGraph) -> tuple[list[_BeatRec], dict[tuple[int, int, str], _BeatRec], int]:
    quarterBpb = beatsPerBarForMeter(int(graph.timeSigNum), int(graph.timeSigDen))
    spb, bts = 60.0 / max(20.0, float(graph.tempoBpm)), graph.beatTimesSec
    useDyn = len(bts) >= 2
    stepBeats = resolveBeatStepForMeter(int(graph.timeSigNum), int(graph.timeSigDen), bts, spb, None)
    bpb, beatSec = max(1, int(round(stepBeats))), spb * (quarterBpb / max(0.25, stepBeats))
    maxEnd = max((float(n.offsetSec) for n in graph.notes if math.isfinite(float(n.offsetSec))), default=0.0)
    windows = buildCanonicalBarWindows(bts, graph.downbeatBeatIndices, int(graph.timeSigNum), int(graph.timeSigDen), float(graph.tempoBpm), max(float(graph.durationSec), maxEnd), leadInSec=float(graph.leadInSec))
    winStarts = np.array([w.startSec for w in windows], dtype=np.float64)
    winStartBeats = [int(round(mapTimeToFractionalBeat(w.startSec, bts, graph.tempoBpm))) if useDyn else int(round(w.startSec / beatSec)) for w in windows]
    nTotal = max(1, len(windows) * bpb, len(bts))
    byBeat, byBar, beatSpans = _collectBeatBuckets(graph, bts, useDyn, beatSec, nTotal, winStarts, winStartBeats, bpb)
    recs, recMap = [], {}
    for bAbs, bNotes in sorted(byBeat.items()):
        t0, t1, mNum, beatInBar = beatSpans[bAbs]
        barPool = byBar.get(mNum - 1, []) + byBar.get(mNum, bNotes)
        byInst: dict[str, list[NoteEvent]] = defaultdict(list)
        for n in bNotes:
            byInst[n.instrumentId].append(n)
        for instId, instNotes in sorted(byInst.items()):
            r = _packOneBeatInst(mNum, beatInBar, instId, t0, t1, instNotes, barPool)
            recs.append(r)
            recMap[(r.mNum, r.beatInBar, instId)] = r
    return recs, recMap, bpb


def _detectLeadingGaps(rec: _BeatRec, need: int, refIoi: float) -> list[tuple[int, float]]:
    leadDt = rec.slots[0].onsetSec - rec.startSec
    if leadDt < MIN_LEAD_GAP_IOI_RATIO * refIoi:
        return []
    nLead = min(need, max(1, int(round(leadDt / refIoi))))
    step = leadDt / float(nLead) if nLead > 1 else refIoi
    return [(j, max(rec.startSec, min(rec.startSec + j * step, rec.slots[0].onsetSec - 0.005 * (nLead - j)))) for j in range(nLead)]


def _detectTrailingGaps(rec: _BeatRec, targetN: int, rem: int, refIoi: float) -> list[tuple[int, float]]:
    tailDt = rec.endSec - rec.slots[-1].onsetSec
    if rem <= 0 or tailDt < (float(rem) + 0.55) * refIoi:
        return []
    startSlot, gaps, prevT = targetN - rem, [], rec.slots[-1].onsetSec
    for j in range(1, rem + 1):
        estT = min(rec.endSec - 0.005 * (rem - j + 1), rec.slots[-1].onsetSec + j * refIoi)
        if estT <= prevT + 0.005:
            return []
        gaps.append((startSlot + j - 1, estT))
        prevT = estT
    return gaps


def _detectGapSlots(rec: _BeatRec, targetN: int, refIoi: float) -> list[tuple[int, float]]:
    nObs, need = len(rec.slots), targetN - len(rec.slots)
    if need <= 0 or nObs < 3 or refIoi <= 0.015:
        return []
    gaps = _detectLeadingGaps(rec, need, refIoi)
    shift, thresh = len(gaps), MIN_GAP_IOI_RATIO * refIoi
    for k in range(nObs - 1):
        dt = rec.slots[k + 1].onsetSec - rec.slots[k].onsetSec
        if dt >= thresh and len(gaps) < need:
            nHere = min(need - len(gaps), max(1, int(round(dt / refIoi)) - 1))
            for j in range(1, nHere + 1):
                if (slotPos := k + shift + j) < targetN:
                    gaps.append((slotPos, rec.slots[k].onsetSec + j * (dt / float(nHere + 1))))
            shift += nHere
    if len(gaps) < need:
        gaps.extend(_detectTrailingGaps(rec, targetN, need - len(gaps), refIoi))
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


def _voteSubsetPeers(
    rec: _BeatRec, peers: list[_BeatRec], obsPos: list[int], obsP: list[int], sub0: int, mSlot: int, pitchRange: tuple[int, int],
) -> tuple[int, set[int], int] | None:
    loMidi, hiMidi = pitchRange
    votes: dict[int, set[int]] = defaultdict(set)
    transMap: dict[int, int] = {}
    for peer in peers:
        if peer.mNum == rec.mNum:
            continue
        dp = obsP[0] - peer.slots[sub0].leadPitch
        if not all(peer.slots[pos].leadPitch + dp == obsP[k] for k, pos in enumerate(obsPos)) or not _chromaOk(rec.accChroma, peer.accChroma, dp):
            continue
        candP = peer.slots[mSlot].leadPitch + dp
        if loMidi <= candP <= hiMidi:
            votes[candP].add(peer.mNum)
            transMap[candP] = dp
    if len(votes) != 1:
        return None
    candP, witBars = next(iter(votes.items()))
    return (candP, witBars, transMap[candP]) if len(witBars) >= MIN_WITNESS_COUNT else None


def _refIoiForRec(r: _BeatRec, recMap: dict[tuple[int, int, str], _BeatRec]) -> float:
    nbrs = [b.slotIoi for nb in (r.beatInBar - 1, r.beatInBar + 1) if (b := recMap.get((r.mNum, nb, r.instId))) is not None and len(b.slots) >= 5]
    return float(np.median(nbrs)) if nbrs else r.slotIoi


def _proposeSource1ForRec(
    r: _BeatRec, recMap: dict[tuple[int, int, str], _BeatRec], sIdx: dict[tuple, list[_BeatRec]], pitchRange: tuple[int, int],
) -> list[GapWitnessProposal]:
    refIoi = _refIoiForRec(r, recMap)
    for tgtN in (6, 5):
        if tgtN <= len(r.slots) or not (gaps := _detectGapSlots(r, tgtN, refIoi)):
            continue
        obsPos = [pos for pos in range(tgtN) if pos not in {g[0] for g in gaps}]
        obsP = [s.leadPitch for s in r.slots]
        peers = sIdx.get((r.instId, tgtN, tuple(obsPos[:4]), obsP[1] - obsP[0], obsP[2] - obsP[0], obsP[3] - obsP[0]))
        if not peers:
            continue
        out: list[GapWitnessProposal] = []
        for mSlot, estOn in gaps:
            if (res := _voteSubsetPeers(r, peers, obsPos, obsP, obsPos[0], mSlot, pitchRange)) is not None:
                candP, wBars, dp = res
                conf = round(min(0.95, 0.72 + 0.06 * min(4, len(wBars))), 4)
                out.append(GapWitnessProposal(r.mNum, r.beatInBar, mSlot, r.instId, candP, round(estOn, 4), round(refIoi, 4), "S1_subset4", len(wBars), 0, tuple(sorted(wBars)), dp, conf, f"S1 4-subset ({len(wBars)} bars)"))
        if out:
            return out
    return []


def _evalPivot(
    r: _BeatRec, mSlot: int, estOn: float, barIoi: float, slotP: dict[int, int],
    recMap: dict[tuple[int, int, str], _BeatRec], pitchRange: tuple[int, int] = DEFAULT_PITCH_RANGE,
) -> GapWitnessProposal | None:
    parity = mSlot % 2
    pivs = [p for pos, p in slotP.items() if pos % 2 == parity]
    for adjB in (r.beatInBar - 1, r.beatInBar + 1):
        adj = recMap.get((r.mNum, adjB, r.instId))
        if adj is not None and len(adj.slots) == 6:
            pivs.extend(adj.slots[k].leadPitch for k in range(parity, 6, 2))
    loMidi, hiMidi = pitchRange
    if len(pivs) >= 3 and len(set(pivs)) == 1 and loMidi <= pivs[0] <= hiMidi:
        return GapWitnessProposal(r.mNum, r.beatInBar, mSlot, r.instId, pivs[0], round(estOn, 4), round(barIoi, 4), "S2A_alternating_pivot", min(3, len(pivs)), 0, (), 0, 0.88, f"S2A pivot ({len(pivs)} slots)")
    return None


def _octaveCellNeighbor(mSlot: int, slotP: dict[int, int], nAdjOct: int) -> int | None:
    if 0 < mSlot < 5:
        if (mSlot - 1) in slotP and (mSlot + 1) in slotP and slotP[mSlot - 1] == slotP[mSlot + 1]:
            return slotP[mSlot - 1]
        return None
    if mSlot == 0 and 1 in slotP and nAdjOct >= 3:
        return slotP[1]
    if mSlot == 5 and 4 in slotP and nAdjOct >= 3:
        return slotP[4]
    return None


def _evalOctaveCell(
    r: _BeatRec, mSlot: int, estOn: float, barIoi: float, slotP: dict[int, int],
    pitchRange: tuple[int, int] = DEFAULT_PITCH_RANGE,
) -> GapWitnessProposal | None:
    """Recover missing pitch in a +-12 octave oscillation cell using exact parity-mate sign (no self-witness)."""
    nAdjOct = sum(1 for pos in range(5) if pos in slotP and (pos + 1) in slotP and abs(slotP[pos + 1] - slotP[pos]) == 12)
    if nAdjOct < 2:
        return None
    nbrP = _octaveCellNeighbor(mSlot, slotP, nAdjOct)
    if nbrP is None:
        return None
    samePar = [slotP[pos] for pos in sorted(slotP) if pos % 2 == mSlot % 2]
    if len(samePar) < 2 or len(set(samePar)) != 1 or abs(samePar[0] - nbrP) != 12:
        return None
    candOct, (loMidi, hiMidi) = samePar[0], pitchRange
    if not (loMidi <= candOct <= hiMidi):
        return None
    return GapWitnessProposal(r.mNum, r.beatInBar, mSlot, r.instId, candOct, round(estOn, 4), round(barIoi, 4), "S2C_octave_cell", min(3, nAdjOct + 1), 0, (), 0, 0.84, f"S2C +-12 octave ({nAdjOct} pairs)")


def _isPeriodOstinatoConsistent(flat: list[int | None], period: int, tgtOff: int) -> bool:
    matched = 0
    for off in range(period):
        if off == tgtOff:
            continue
        oVals = [flat[j] for j in range(off, len(flat), period) if flat[j] is not None]
        if len(oVals) >= 2:
            if len(set(oVals)) != 1:
                return False
            matched += 1
    return matched >= max(2, period // 2)


def _flattenBarOstinato(
    r: _BeatRec, mSlot: int, slotP: dict[int, int], recMap: dict[tuple[int, int, str], _BeatRec], bpb: int,
) -> tuple[list[int | None], int]:
    flat: list[int | None] = []
    tgtIdx = -1
    for bIdx in range(max(1, int(bpb), r.beatInBar + 1)):
        br = recMap.get((r.mNum, bIdx, r.instId))
        if bIdx == r.beatInBar:
            tgtIdx = len(flat) + mSlot
            flat.extend(slotP.get(pos) for pos in range(6))
        else:
            flat.extend([s.leadPitch for s in br.slots] if (br is not None and len(br.slots) == 6) else [None] * 6)
    return flat, tgtIdx


def _evalCyclicOstinato(
    r: _BeatRec, mSlot: int, estOn: float, barIoi: float, slotP: dict[int, int],
    recMap: dict[tuple[int, int, str], _BeatRec], bpb: int = 4,
    pitchRange: tuple[int, int] = DEFAULT_PITCH_RANGE,
) -> GapWitnessProposal | None:
    """Recover missing slot in a verified cyclic ostinato across all beats of the bar (safe for bpb > 4)."""
    flat, tgtIdx = _flattenBarOstinato(r, mSlot, slotP, recMap, bpb)
    if tgtIdx < 0:
        return None
    loMidi, hiMidi = pitchRange
    for period in (4, 6, 12):
        tgtOff = tgtIdx % period
        vals = [flat[j] for j in range(tgtOff, len(flat), period) if j != tgtIdx and flat[j] is not None]
        if len(vals) >= 2 and len(set(vals)) == 1 and _isPeriodOstinatoConsistent(flat, period, tgtOff):
            candP = int(vals[0])
            if loMidi <= candP <= hiMidi:
                return GapWitnessProposal(r.mNum, r.beatInBar, mSlot, r.instId, candP, round(estOn, 4), round(barIoi, 4), "S2B_cyclic_ostinato", min(3, len(vals)), 0, (), 0, 0.85, f"S2B period-{period} ostinato ({len(vals)} cycles)")
    return None


def _evalSource2Rec(r: _BeatRec, barIoi: float, recMap: dict[tuple[int, int, str], _BeatRec], bpb: int, pitchRange: tuple[int, int]) -> list[GapWitnessProposal]:
    gaps = _detectGapSlots(r, 6, barIoi) if len(r.slots) in (4, 5) else []
    if not gaps:
        return []
    slotP = {pos: r.slots[k].leadPitch for k, pos in enumerate(p for p in range(6) if p not in {g[0] for g in gaps})}
    out: list[GapWitnessProposal] = []
    for mSlot, estOn in gaps:
        prop = _evalPivot(r, mSlot, estOn, barIoi, slotP, recMap, pitchRange) or _evalOctaveCell(r, mSlot, estOn, barIoi, slotP, pitchRange) or _evalCyclicOstinato(r, mSlot, estOn, barIoi, slotP, recMap, bpb=bpb, pitchRange=pitchRange)
        if prop is not None:
            out.append(prop)
    return out


def _proposeSource2Bar(bRecs: list[_BeatRec], recMap: dict[tuple[int, int, str], _BeatRec], bpb: int, pitchRange: tuple[int, int]) -> list[GapWitnessProposal]:
    fullIois = [r.slotIoi for r in bRecs if len(r.slots) >= 5]
    if not fullIois:
        return []
    barIoi = float(np.median(fullIois))
    return [p for r in bRecs for p in _evalSource2Rec(r, barIoi, recMap, bpb, pitchRange)]


def _rhythmicGridSlotIndex(r: _BeatRec, sl: _BeatSlot) -> int:
    """Map an observed slot onset into the same rhythmic beat-grid index coordinate as S1/S2."""
    beatDur = max(0.05, r.endSec - r.startSec)
    rel = max(0.0, min(0.999, (sl.onsetSec - r.startSec) / beatDur))
    if len(r.slots) >= 7 or r.slotIoi <= beatDur / 6.8:
        gridN = 8
    elif len(r.slots) in (5, 6) or r.slotIoi <= beatDur / 4.8:
        gridN = 6
    else:
        gridN = 4
    return max(0, min(gridN - 1, int(round(rel * gridN))))


def _peerVoicingMatches(r: _BeatRec, peer: _BeatRec, skipIdx: int, dp: int) -> bool:
    for k, otherSl in enumerate(r.slots):
        if k == skipIdx:
            continue
        peerP = {p + dp for p in peer.slots[k].pitches}
        if not set(otherSl.pitches).issubset(peerP):
            return False
    return True


def _voteVerticalSlot(
    r: _BeatRec, sIdx: int, peers: list[_BeatRec], voiceEnd: Literal["top", "bot"], pitchRange: tuple[int, int],
) -> GapWitnessProposal | None:
    sl = r.slots[sIdx]
    anchor0 = r.slots[0].pitches[-1] if voiceEnd == "top" else r.slots[0].pitches[0]
    loMidi, hiMidi = pitchRange
    votes: dict[int, set[int]] = defaultdict(set)
    contraBars: set[int] = set()
    transMap: dict[int, int] = {}
    slSet = set(sl.pitches)
    for peer in peers:
        if peer.mNum == r.mNum:
            continue
        dp = anchor0 - (peer.slots[0].pitches[-1] if voiceEnd == "top" else peer.slots[0].pitches[0])
        if not _chromaOk(r.accChroma, peer.accChroma, dp) or not _peerVoicingMatches(r, peer, sIdx, dp):
            continue
        pSet = {p + dp for p in peer.slots[sIdx].pitches if loMidi <= p + dp <= hiMidi}
        if pSet == slSet:
            contraBars.add(peer.mNum)
        elif len(miss := pSet - slSet) == 1 and slSet.issubset(pSet):
            cP = next(iter(miss))
            votes[cP].add(peer.mNum)
            transMap[cP] = dp
    if contraBars or len(votes) != 1:
        return None
    cP, wBars = next(iter(votes.items()))
    if len(wBars) < MIN_WITNESS_COUNT:
        return None
    return GapWitnessProposal(r.mNum, r.beatInBar, _rhythmicGridSlotIndex(r, sl), r.instId, cP, round(sl.onsetSec, 4), round(sl.durSec, 4), "S3_vertical_octave", len(wBars), 0, tuple(sorted(wBars)), transMap[cP], 0.86, f"S3 vertical {voiceEnd}-anchor ({len(wBars)} bars)")


def _buildVerticalSigIndex(recs: list[_BeatRec]) -> dict[tuple, list[_BeatRec]]:
    sigIdx: dict[tuple, list[_BeatRec]] = defaultdict(list)
    for r in recs:
        if len(r.slots) < 2:
            continue
        for endTag, ps in (("top", [s.pitches[-1] for s in r.slots]), ("bot", [s.pitches[0] for s in r.slots])):
            post = sigIdx[(endTag, r.instId, len(r.slots), tuple(p - ps[0] for p in ps[1:]))]
            if len(post) < MAX_POSTING_CAP:
                post.append(r)
    return sigIdx


def _proposeSource3Rec(r: _BeatRec, sigIdx: dict[tuple, list[_BeatRec]], pitchRange: tuple[int, int]) -> list[GapWitnessProposal]:
    if not any(len(s.pitches) >= 2 for s in r.slots):
        return []
    topPs, botPs = [s.pitches[-1] for s in r.slots], [s.pitches[0] for s in r.slots]
    peersTop = sigIdx.get(("top", r.instId, len(r.slots), tuple(p - topPs[0] for p in topPs[1:])), [])
    peersBot = sigIdx.get(("bot", r.instId, len(r.slots), tuple(p - botPs[0] for p in botPs[1:])), [])
    out: list[GapWitnessProposal] = []
    for sIdx, sl in enumerate(r.slots):
        if len(sl.pitches) != 1:
            continue
        for peers, endTag in ((peersTop, "top"), (peersBot, "bot")):
            if len(peers) >= MIN_WITNESS_COUNT + 1 and (prop := _voteVerticalSlot(r, sIdx, peers, endTag, pitchRange)) is not None:
                out.append(prop)
    return out


def _proposeSource3(recs: list[_BeatRec], byBar: dict[tuple[str, int], list[_BeatRec]], pitchRanges: dict[str, tuple[int, int]]) -> list[GapWitnessProposal]:
    sigIdx, out = _buildVerticalSigIndex(recs), []
    for (instId, _), bRecs in sorted(byBar.items()):
        allSl = [s for r in bRecs for s in r.slots]
        if len(allSl) < 4 or sum(1 for s in allSl if len(s.pitches) >= 2) < max(3, int(math.ceil(0.60 * len(allSl)))):
            continue
        pRange = pitchRanges.get(instId, DEFAULT_PITCH_RANGE)
        for r in bRecs:
            if len(r.slots) >= 2:
                out.extend(_proposeSource3Rec(r, sigIdx, pRange))
    return out


def _buildExistingOnsetIndex(notes: list[NoteEvent]) -> dict[tuple[str, int], list[float]]:
    byKey: dict[tuple[str, int], list[float]] = defaultdict(list)
    for n in notes:
        if math.isfinite(float(n.onsetSec)):
            byKey[(n.instrumentId, int(n.midiPitch))].append(float(n.onsetSec))
    for ts in byKey.values():
        ts.sort()
    return byKey


def _hasExistingCollision(prop: GapWitnessProposal, existingIndex: dict[tuple[str, int], list[float]]) -> bool:
    ts = existingIndex.get((prop.instrumentId, int(prop.midiPitch)))
    if not ts:
        return False
    tol = max(SLOT_CLUSTER_SEC, min(0.030, 0.45 * float(prop.expectedDurSec)))
    pos = bisect_left(ts, float(prop.onsetSec))
    return (pos > 0 and abs(float(prop.onsetSec) - ts[pos - 1]) <= tol) or (pos < len(ts) and abs(ts[pos] - float(prop.onsetSec)) <= tol)


def findGapMotifWitnesses(
    graph: CandidateNoteGraph, *, rhoImp: float = 0.0, rhoOdd: float = 0.0, preset: InstrumentationPreset | None = None,
) -> list[GapWitnessProposal]:
    """H-07 Gap-Tolerant Motif Witness Engine (Sources 1, 2A/2B/2C, 3; sibling to untouched ScoreMotifGraph)."""
    if not graph.notes or rhoImp >= 0.40 or rhoOdd >= 0.50:
        return []
    recs, recMap, bpb = _buildBeatRecords(graph)
    if not recs:
        return []
    pitchRanges, sIdx, byBar = _resolvePitchRanges(graph, preset), _buildSubset4Index(recs), defaultdict(list)
    for r in recs:
        byBar[(r.instId, r.mNum)].append(r)
    raw = [p for r in recs if len(r.slots) in (4, 5) for p in _proposeSource1ForRec(r, recMap, sIdx, pitchRanges.get(r.instId, DEFAULT_PITCH_RANGE))]
    for (instId, _), bRecs in sorted(byBar.items()):
        raw.extend(_proposeSource2Bar(bRecs, recMap, bpb, pitchRanges.get(instId, DEFAULT_PITCH_RANGE)))
    raw.extend(_proposeSource3(recs, byBar, pitchRanges))
    existingIndex = _buildExistingOnsetIndex(graph.notes)
    best: dict[tuple[int, int, int, str, int], GapWitnessProposal] = {}
    for prop in raw:
        loMidi, hiMidi = pitchRanges.get(prop.instrumentId, DEFAULT_PITCH_RANGE)
        if not (loMidi <= prop.midiPitch <= hiMidi) or _hasExistingCollision(prop, existingIndex):
            continue
        key = (prop.measureNumber, prop.beatInBar, prop.slotIndex, prop.instrumentId, prop.midiPitch)
        if key not in best or (prop.structuralConfidence, prop.witnessCount) > (best[key].structuralConfidence, best[key].witnessCount):
            best[key] = prop
    return sorted(best.values(), key=lambda p: (p.measureNumber, p.beatInBar, p.slotIndex, p.instrumentId, p.midiPitch))
