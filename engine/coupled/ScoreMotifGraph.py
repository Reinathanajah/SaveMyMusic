from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from engine.Schema import NoteEvent
from engine.structure.BarGridSSOT import buildCanonicalBarWindows

HUB_MIN_DF, HUB_MAX_DF, HUB_OSTINATO_EXEMPLARS = 2, 32, 6
FO_MIN_LRS, FO_MIN_CHROMA_COS, _ONSET_CLUSTER_SEC = 5, 0.85, 0.020

# 9-class melodic contour lookup for chromatic interval dp in [-15..+16] (indexed by dp + 15).
_CONTOUR9_LUT = np.array(
    [0] * 8 + [1] * 3 + [2] * 2 + [3] * 2 + [4] + [5] * 2 + [6] * 2 + [7] * 3 + [8] * 9,
    dtype=np.uint32,
)


def encodeExactQ4Key(pitches5: Sequence[int], iois4: Sequence[float]) -> int:
    """Encode q=4 chromatic (5b) + relative log2-IOI (3b) key with canonical leading rBin=3."""
    if len(pitches5) < 5 or len(iois4) < 4:
        raise ValueError("encodeExactQ4Key requires >= 5 pitches and >= 4 IOIs")
    key = 0
    for j in range(4):
        dp = max(-15, min(16, int(pitches5[j + 1]) - int(pitches5[j]))) + 15
        prevIoi = max(1e-3, float(iois4[j - 1] if j > 0 else iois4[0]))
        curIoi = max(1e-3, float(iois4[j]))
        rBin = max(0, min(7, int(round(2.0 * math.log2(curIoi / prevIoi))) + 3))
        key = (key << 8) | ((dp << 3) | rBin)
    return int(key)


def encodeContourQ5Key(pitches6: Sequence[int], iois5: Sequence[float]) -> int:
    """Encode q=5 9-class contour x 3-class coarse rhythm base-27 key with canonical leading r3=1."""
    if len(pitches6) < 6 or len(iois5) < 5:
        raise ValueError("encodeContourQ5Key requires >= 6 pitches and >= 5 IOIs")
    key = 0
    for j in range(5):
        dpIdx = max(-15, min(16, int(pitches6[j + 1]) - int(pitches6[j]))) + 15
        c9 = int(_CONTOUR9_LUT[dpIdx])
        prevIoi = max(1e-3, float(iois5[j - 1] if j > 0 else iois5[0]))
        ratio = max(1e-3, float(iois5[j])) / prevIoi
        r3 = 0 if ratio < 0.72 else (2 if ratio > 1.38 else 1)
        key = key * 27 + (c9 * 3 + r3)
    return int(key)


@dataclass(slots=True)
class ScoreMotifGraph:
    """Flat SoA motif lattice u=(m-1)*I+i with O(1) dual hashes, per-inst CSR hubs, and verified Factor Oracle."""

    nMeasures: int
    nInsts: int
    instNames: tuple[str, ...]
    instToIdx: dict[str, int]
    barActiveInstMask: tuple[int, ...]
    prevActive: np.ndarray
    nextActive: np.ndarray
    nodeNoteCount: np.ndarray
    nodeChroma: np.ndarray
    barChroma: np.ndarray
    exactKeyToHub: dict[int, int]
    contourKeyToHub: dict[int, int]
    nExactHubs: int
    hubIndptr: np.ndarray
    hubNodes: np.ndarray
    nodeHubIndptr: np.ndarray
    nodeHubs: np.ndarray
    foSrcNode: np.ndarray
    foDstNode: np.ndarray
    foLen: np.ndarray
    foDeltaPitch: np.ndarray
    foChromaCos: np.ndarray
    barFoIndptr: np.ndarray
    barFoPeers: np.ndarray
    nSelectiveHubs: int = 0
    ostinatoExactKeyToHub: dict[int, int] = field(default_factory=dict)
    ostinatoContourKeyToHub: dict[int, int] = field(default_factory=dict)

    @property
    def nNodes(self) -> int: return self.nMeasures * self.nInsts

    @property
    def nHubs(self) -> int: return max(0, int(self.hubIndptr.size) - 1)

    def nodeId(self, measureNumber: int, instIdx: int) -> int: return (measureNumber - 1) * self.nInsts + instIdx

    def measureOf(self, u: int) -> int:
        if self.nInsts <= 0: raise ValueError("ScoreMotifGraph has 0 instruments")
        return (u // self.nInsts) + 1
    def instOf(self, u: int) -> int:
        if self.nInsts <= 0: raise ValueError("ScoreMotifGraph has 0 instruments")
        return u % self.nInsts

    def temporalPrev(self, u: int) -> int: return u - self.nInsts if u >= self.nInsts else -1
    def temporalNext(self, u: int) -> int: return (u + self.nInsts) if (u + self.nInsts) < self.nNodes else -1
    def verticalSlice(self, measureNumber: int) -> slice:
        base = (measureNumber - 1) * self.nInsts
        return slice(base, base + self.nInsts)

    def lookupExactHub(self, key: int, *, includeOstinato: bool = False) -> int:
        h = self.exactKeyToHub.get(key, -1)
        return h if (h >= 0 or not includeOstinato) else self.ostinatoExactKeyToHub.get(key, -1)
    def lookupContourHub(self, key: int, *, includeOstinato: bool = False) -> int:
        h = self.contourKeyToHub.get(key, -1)
        return h if (h >= 0 or not includeOstinato) else self.ostinatoContourKeyToHub.get(key, -1)
    def hubMembers(self, hubIdx: int) -> np.ndarray: return self.hubNodes[int(self.hubIndptr[hubIdx]) : int(self.hubIndptr[hubIdx + 1])]
    def nodeHubSlice(self, u: int) -> np.ndarray: return self.nodeHubs[int(self.nodeHubIndptr[u]) : int(self.nodeHubIndptr[u + 1])]

    def ramBytes(self) -> int:
        arrays = (self.prevActive, self.nextActive, self.nodeNoteCount, self.nodeChroma, self.barChroma, self.hubIndptr, self.hubNodes, self.nodeHubIndptr, self.nodeHubs, self.foSrcNode, self.foDstNode, self.foLen, self.foDeltaPitch, self.foChromaCos, self.barFoIndptr, self.barFoPeers)
        dictLen = len(self.exactKeyToHub) + len(self.contourKeyToHub) + len(self.ostinatoExactKeyToHub) + len(self.ostinatoContourKeyToHub)
        return sum(int(a.nbytes) for a in arrays) + len(self.barActiveInstMask) * 32 + 64 * dictLen

    def _accumulateHubVotes(
        self, measureNumber: int, minSeparation: int, earlierOnly: bool, votes: dict[int, int], *, ostinatoOnly: bool = False,
    ) -> None:
        nI, nExact, nSel = self.nInsts, self.nExactHubs, self.nSelectiveHubs
        hPtr, hNodes, nhPtr, nhHubs = self.hubIndptr, self.hubNodes, self.nodeHubIndptr, self.nodeHubs
        u0 = (measureNumber - 1) * nI
        for u in range(u0, u0 + nI):
            for h in nhHubs[int(nhPtr[u]) : int(nhPtr[u + 1])].tolist():
                if (h < nSel) == ostinatoOnly:
                    continue
                weight = 2 if h < nExact else 1
                for node in hNodes[int(hPtr[h]) : int(hPtr[h + 1])].tolist():
                    pm = (node // nI) + 1
                    if _passesSeparation(pm, measureNumber, minSeparation, earlierOnly):
                        votes[pm] = votes.get(pm, 0) + weight

    def candidateBarsForMeasure(
        self, measureNumber: int, minSeparation: int = 4, earlierOnly: bool = False, maxCandidates: int = HUB_MAX_DF,
    ) -> list[int]:
        """O(1) bounded motif witness bars: Factor Oracle + selective hubs first, subsampled ostinato fallback."""
        if measureNumber < 1 or measureNumber > self.nMeasures or self.nInsts == 0:
            return []
        votes: dict[int, int] = {}
        for pm in self.barFoPeers[int(self.barFoIndptr[measureNumber - 1]) : int(self.barFoIndptr[measureNumber])].tolist():
            if _passesSeparation(pm, measureNumber, minSeparation, earlierOnly):
                votes[pm] = votes.get(pm, 0) + 4
        self._accumulateHubVotes(measureNumber, minSeparation, earlierOnly, votes, ostinatoOnly=False)
        cap = maxCandidates
        if len(votes) < 4 and self.nSelectiveHubs < self.nHubs:
            self._accumulateHubVotes(measureNumber, minSeparation, earlierOnly, votes, ostinatoOnly=True)
            cap = min(maxCandidates, HUB_OSTINATO_EXEMPLARS)
        return [m for m, _ in sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[:cap]] if votes else []


def _passesSeparation(candM: int, curM: int, minSep: int, earlierOnly: bool) -> bool:
    return (candM != curM) and ((candM <= curM - minSep) if earlierOnly else (abs(candM - curM) >= minSep))


def _computeActiveLinks(activeMask: np.ndarray, nMeasures: int, nInsts: int) -> tuple[np.ndarray, np.ndarray]:
    v = nMeasures * nInsts
    if v == 0:
        e = np.empty(0, dtype=np.int32)
        return e, e
    act2d, nodeGrid = activeMask.reshape(nMeasures, nInsts), np.arange(v, dtype=np.int32).reshape(nMeasures, nInsts)
    prevIncl = np.maximum.accumulate(np.where(act2d, nodeGrid, -1), axis=0)
    prevAct = np.full((nMeasures, nInsts), -1, dtype=np.int32)
    sentinel = np.int32(v + 1)
    nextIncl = np.minimum.accumulate(np.where(act2d, nodeGrid, sentinel)[::-1], axis=0)[::-1]
    nextAct = np.full((nMeasures, nInsts), -1, dtype=np.int32)
    if nMeasures > 1:
        prevAct[1:] = prevIncl[:-1]
        nextAct[:-1] = np.where(nextIncl[1:] < sentinel, nextIncl[1:], -1)
    return prevAct.ravel(), nextAct.ravel()


def _buildBarActiveInstMask(active: np.ndarray, nMeasures: int, nInsts: int) -> tuple[int, ...]:
    if nInsts <= 0:
        return (0,) * nMeasures
    act2d = active.reshape(nMeasures, nInsts)
    if nInsts <= 63:
        maskArr = np.zeros(nMeasures, dtype=np.uint64)
        for i in range(nInsts):
            maskArr |= act2d[:, i].astype(np.uint64) << np.uint64(i)
        return tuple(int(v) for v in maskArr.tolist())
    barMaskList = [0] * nMeasures
    nzM, nzI = np.nonzero(act2d)
    for mIdx, iIdx in zip(nzM.tolist(), nzI.tolist()):
        barMaskList[mIdx] |= 1 << iIdx
    return tuple(barMaskList)


def _buildLatticeFeatures(
    instIdx: np.ndarray, measureIdx: np.ndarray, pitches: np.ndarray, weights: np.ndarray, nMeasures: int, nInsts: int,
) -> tuple[tuple[int, ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    v, uAll = nMeasures * nInsts, measureIdx * nInsts + instIdx
    counts = np.clip(np.bincount(uAll, minlength=v), 0, 65535).astype(np.uint16)
    active = counts > 0
    barMask = _buildBarActiveInstMask(active, nMeasures, nInsts)
    prevAct, nextAct = _computeActiveLinks(active, nMeasures, nInsts)
    nodeCh, barCh = np.zeros((v, 12), dtype=np.float32), np.zeros((nMeasures, 12), dtype=np.float32)
    if uAll.size > 0:
        pcs = (pitches % 12).astype(np.int32)
        np.add.at(nodeCh, (uAll, pcs), weights)
        np.add.at(barCh, (measureIdx, pcs), weights)
    nodeCh = np.divide(nodeCh, np.maximum(np.linalg.norm(nodeCh, axis=1, keepdims=True), 1e-9)).astype(np.float16)
    barCh = np.divide(barCh, np.maximum(np.linalg.norm(barCh, axis=1, keepdims=True), 1e-9)).astype(np.float16)
    return barMask, prevAct, nextAct, counts, nodeCh, barCh


def _selectTopVoiceInCloseClusters(sStream: np.ndarray, sOn: np.ndarray, sPit: np.ndarray) -> np.ndarray:
    """Anchor-based onset-cluster top-voice selector: keeps highest pitch per <=20ms chord, never chain-collapses runs."""
    n = sStream.size
    keep = np.ones(n, dtype=bool)
    if n <= 1:
        return keep
    close = (sStream[1:] == sStream[:-1]) & ((sOn[1:] - sOn[:-1]) <= _ONSET_CLUSTER_SEC)
    if not np.any(close):
        return keep
    idx = 0
    while idx < n:
        if idx + 1 >= n or not close[idx]:
            idx += 1
            continue
        curStream, anchorT, bestIdx, bestPit, j = sStream[idx], sOn[idx], idx, sPit[idx], idx + 1
        while j < n and sStream[j] == curStream and (sOn[j] - anchorT) <= _ONSET_CLUSTER_SEC:
            if sPit[j] > bestPit:
                bestPit, bestIdx = sPit[j], j
            j += 1
        keep[idx:j] = False
        keep[bestIdx] = True
        idx = j
    return keep


def _resolveStreamIds(instIdx: np.ndarray, nInsts: int, voices: np.ndarray | None) -> tuple[np.ndarray, int]:
    if voices is not None and voices.size == instIdx.size and np.any(voices != voices[0]):
        vSpan = int(np.max(voices)) + 2
        streamKey = instIdx.astype(np.int64) * vSpan + np.maximum(0, voices.astype(np.int64))
        _, streamId = np.unique(streamKey, return_inverse=True)
        return streamId.astype(np.int32), int(np.max(streamId)) + 1
    return instIdx.astype(np.int32, copy=False), max(1, nInsts)


def _extractAttackStreams(
    instIdx: np.ndarray, onsetSec: np.ndarray, pitches: np.ndarray, measureIdx: np.ndarray,
    nInsts: int, voices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized per-(instrument, voice) top-voice extraction with strict stream-isolated `prevIois`."""
    if instIdx.size == 0:
        e32, e8 = np.empty(0, dtype=np.int32), np.empty(0, dtype=np.uint8)
        return e32, e32, e32, e8, e8, np.zeros(1, dtype=np.int32)
    streamId, nStreams = _resolveStreamIds(instIdx, nInsts, voices)
    order = np.lexsort((-pitches, onsetSec, streamId))
    sStream, sInst, sOn, sPit, sMeas = streamId[order], instIdx[order], onsetSec[order], pitches[order], measureIdx[order]
    keep = _selectTopVoiceInCloseClusters(sStream, sOn, sPit)
    aStream, aInst, aOn, aPit, aMeas = sStream[keep], sInst[keep], sOn[keep], sPit[keep], sMeas[keep]
    aNode = (aMeas * nInsts + aInst).astype(np.int32)
    streamIndptr = np.zeros(nStreams + 1, dtype=np.int32)
    np.cumsum(np.bincount(aStream, minlength=nStreams), out=streamIndptr[1:])
    if aPit.size < 2:
        e8 = np.empty(0, dtype=np.uint8)
        return aPit.astype(np.int32), aNode, np.empty(0, dtype=np.int32), e8, e8, streamIndptr
    dpUnclipped = (aPit[1:] - aPit[:-1]).astype(np.int32)
    dpU = (np.clip(dpUnclipped, -15, 16) + 15).astype(np.uint32)
    iois = np.maximum(1e-3, aOn[1:] - aOn[:-1])
    prevIois = np.concatenate((iois[:1], iois[:-1]))
    starts = streamIndptr[:-1]
    validStarts = starts[starts < iois.size]
    prevIois[validStarts] = iois[validStarts]
    ratios = iois / prevIois
    r8 = np.clip(np.rint(2.0 * np.log2(ratios)).astype(np.int32) + 3, 0, 7).astype(np.uint32)
    r3 = np.where(ratios < 0.72, 0, np.where(ratios > 1.38, 2, 1)).astype(np.uint32)
    return aPit.astype(np.int32), aNode, dpUnclipped, ((dpU << 3) | r8).astype(np.uint8), (_CONTOUR9_LUT[dpU] * 3 + r3).astype(np.uint8), streamIndptr


def _collectWindowHashes(
    aNode: np.ndarray, exactSym: np.ndarray, contourSym: np.ndarray, streamIndptr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract q=4 & q=5 window keys 100% aligned with `encodeExactQ4Key` (rBin0=3) and `encodeContourQ5Key` (r3_0=1)."""
    eKeysList, eNodesList, cKeysList, cNodesList = [], [], [], []
    for s, e in zip(streamIndptr[:-1].tolist(), streamIndptr[1:].tolist()):
        length = e - s
        if length >= 5:
            sym = exactSym[s : e - 1].astype(np.uint32)
            sym0 = (sym[:-3] & np.uint32(0xF8)) | np.uint32(3)
            eKeysList.append((sym0 << 24) | (sym[1:-2] << 16) | (sym[2:-1] << 8) | sym[3:])
            eNodesList.append(aNode[s : e - 4])
        if length >= 6:
            cs = contourSym[s : e - 1].astype(np.uint32)
            cs0 = (cs[:-4] // np.uint32(3)) * np.uint32(3) + np.uint32(1)
            cKeysList.append((((cs0 * 27 + cs[1:-3]) * 27 + cs[2:-2]) * 27 + cs[3:-1]) * 27 + cs[4:])
            cNodesList.append(aNode[s : e - 5])
    emptyU, emptyI = np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.int32)
    return (
        np.concatenate(eKeysList) if eKeysList else emptyU,
        np.concatenate(eNodesList) if eNodesList else emptyI,
        np.concatenate(cKeysList) if cKeysList else emptyU,
        np.concatenate(cNodesList) if cNodesList else emptyI,
    )


def _packCappedHubs(
    keys: np.ndarray, nodes: np.ndarray, nInsts: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deduplicate per-inst `(instIdx, key, node)`, keep selective hubs 2<=df<=32, and stride-subsample df>32 hubs."""
    eU, eI = np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.int32)
    if keys.size == 0 or nInsts <= 0: return eU, np.zeros(1, dtype=np.int32), eI, eI, eI, np.empty(0, dtype=bool)
    if int(np.min(nodes)) < 0: raise ValueError(f"Negative node id in _packCappedHubs: {int(np.min(nodes))}")
    instKey = ((nodes % nInsts).astype(np.uint64) << np.uint64(32)) | keys.astype(np.uint64)
    ordIdx = np.lexsort((nodes, instKey))
    sIK, sNodes = instKey[ordIdx], nodes[ordIdx]
    uniqMask = np.concatenate(([True], (sIK[1:] != sIK[:-1]) | (sNodes[1:] != sNodes[:-1])))
    uIK, uNodes = sIK[uniqMask], sNodes[uniqMask]
    cuts = np.flatnonzero(np.diff(uIK)) + 1
    starts, ends = np.concatenate(([0], cuts)), np.concatenate((cuts, [uIK.size]))
    counts = ends - starts
    normMask, ostIdxs = (counts >= HUB_MIN_DF) & (counts <= HUB_MAX_DF), np.flatnonzero(counts > HUB_MAX_DF)
    if not np.any(normMask) and ostIdxs.size == 0: return eU, np.zeros(1, dtype=np.int32), eI, eI, eI, np.empty(0, dtype=bool)
    nNorm = int(np.sum(normMask))
    normKeys = (uIK[starts[normMask]] & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    normCounts = counts[normMask].astype(np.int32)
    normNodes = uNodes[np.repeat(normMask, counts)]
    normHubIds = np.repeat(np.arange(nNorm, dtype=np.int32), normCounts)
    ostKeys, ostCounts, ostExemps, ostAllNodes, ostHubIds = [], [], [], [], []
    for kOff, gIdx in enumerate(ostIdxs.tolist()):
        st, en, cnt = int(starts[gIdx]), int(ends[gIdx]), int(counts[gIdx])
        ostKeys.append(int(uIK[st] & np.uint64(0xFFFFFFFF)))
        ostCounts.append(HUB_OSTINATO_EXEMPLARS)
        ostExemps.append(uNodes[st + np.linspace(0, cnt - 1, HUB_OSTINATO_EXEMPLARS, dtype=np.int64)])
        ostAllNodes.append(uNodes[st:en])
        ostHubIds.append(np.full(cnt, nNorm + kOff, dtype=np.int32))
    hubKeys = np.concatenate((normKeys, np.array(ostKeys, dtype=np.uint32))) if ostKeys else normKeys
    hubCounts = np.concatenate((normCounts, np.array(ostCounts, dtype=np.int32))) if ostKeys else normCounts
    indptr = np.zeros(hubCounts.size + 1, dtype=np.int32)
    np.cumsum(hubCounts, out=indptr[1:])
    return (
        hubKeys, indptr,
        np.concatenate([normNodes, *ostExemps]) if ostExemps else normNodes,
        np.concatenate([normNodes, *ostAllNodes]) if ostAllNodes else normNodes,
        np.concatenate([normHubIds, *ostHubIds]) if ostHubIds else normHubIds,
        np.concatenate((np.ones(nNorm, dtype=bool), np.zeros(len(ostKeys), dtype=bool))),
    )


def _concatNonEmpty(parts: Sequence[np.ndarray], dtype: type) -> np.ndarray:
    nonEmpty = [a for a in parts if a.size]
    return np.concatenate(nonEmpty) if nonEmpty else np.empty(0, dtype=dtype)


def _keyMap(keys: np.ndarray, offset: int) -> dict[int, int]:
    return {int(k): offset + idx for idx, k in enumerate(keys.tolist())}


def _buildUnifiedHubCsr(
    eKeys: np.ndarray, eNodes: np.ndarray, cKeys: np.ndarray, cNodes: np.ndarray, nNodes: int, nInsts: int,
) -> tuple[dict[int, int], dict[int, int], dict[int, int], dict[int, int], int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ehKeys, ehPtr, ehNodes, eNhNodes, eNhHubs, eSel = _packCappedHubs(eKeys, eNodes, nInsts)
    chKeys, chPtr, chNodes, cNhNodes, cNhHubs, cSel = _packCappedHubs(cKeys, cNodes, nInsts)
    nSelE, nOstE = int(np.sum(eSel)), int(eSel.size - np.sum(eSel))
    nSelC, nOstC = int(np.sum(cSel)), int(cSel.size - np.sum(cSel))
    nSelTot = nSelE + nSelC
    exactMap, contourMap = _keyMap(ehKeys[:nSelE], 0), _keyMap(chKeys[:nSelC], nSelE)
    ostExactMap, ostContourMap = _keyMap(ehKeys[nSelE:], nSelTot), _keyMap(chKeys[nSelC:], nSelTot + nOstE)
    eMap = np.concatenate((np.arange(nSelE, dtype=np.int32), np.arange(nSelTot, nSelTot + nOstE, dtype=np.int32)))
    cMap = np.concatenate((np.arange(nSelE, nSelTot, dtype=np.int32), np.arange(nSelTot + nOstE, nSelTot + nOstE + nOstC, dtype=np.int32)))
    allCounts = _concatNonEmpty((np.diff(ehPtr[: nSelE + 1]), np.diff(chPtr[: nSelC + 1]), np.diff(ehPtr[nSelE:]), np.diff(chPtr[nSelC:])), np.int32)
    hubIndptr = np.zeros(allCounts.size + 1, dtype=np.int32)
    if allCounts.size:
        np.cumsum(allCounts, out=hubIndptr[1:])
    eSplit, cSplit = int(ehPtr[nSelE]), int(chPtr[nSelC])
    hubNodes = _concatNonEmpty((ehNodes[:eSplit], chNodes[:cSplit], ehNodes[eSplit:], chNodes[cSplit:]), np.int32)
    allNhNodes = _concatNonEmpty((eNhNodes, cNhNodes), np.int32)
    allNhHubs = _concatNonEmpty((eMap[eNhHubs], cMap[cNhHubs]), np.int32)
    nodeHubIndptr = np.zeros(nNodes + 1, dtype=np.int32)
    if allNhNodes.size == 0:
        return exactMap, contourMap, ostExactMap, ostContourMap, nSelE, nSelTot, hubIndptr, hubNodes, nodeHubIndptr, np.empty(0, dtype=np.int32)
    order = np.argsort(allNhNodes, kind="mergesort")
    np.cumsum(np.bincount(allNhNodes[order], minlength=nNodes), out=nodeHubIndptr[1:])
    return exactMap, contourMap, ostExactMap, ostContourMap, nSelE, nSelTot, hubIndptr, hubNodes, nodeHubIndptr, allNhHubs[order]


def _buildFactorOracleArrays(symList: list[int]) -> tuple[list[int], list[int]]:
    """Online Factor Oracle returning exact `(sfx, lrs)` without first-repeat collapse."""
    nT = len(symList)
    trans: list[dict[int, int]] = [{} for _ in range(nT + 1)]
    sfx, lrs = [0] * (nT + 1), [0] * (nT + 1)
    sfx[0] = -1
    prevSfx, prevLrs = -1, 0
    for i, ch in enumerate(symList, 1):
        trans[i - 1][ch] = i
        k, s = prevSfx, -1
        while k >= 0:
            tk = trans[k]
            s = tk.get(ch, -1)
            if s >= 0:
                break
            tk[ch] = i
            k = sfx[k]
        if s >= 0:
            sfx[i] = s
            curLrs = (prevLrs + 1) if (s > 0 and s - 1 == prevSfx) else _commonSuffixLen(symList, i, s)
            lrs[i] = curLrs
            prevSfx, prevLrs = s, curLrs
        else:
            prevSfx, prevLrs = 0, 0
    return sfx, lrs


def _commonSuffixLen(symList: list[int], i: int, s: int) -> int:
    d, lim = 1, min(i, s)
    while d < lim and symList[i - 1 - d] == symList[s - 1 - d]:
        d += 1
    return d


def _isVerifiedOraclePeak(i: int, nT: int, lrs: list[int], sfx: list[int], dpArr: np.ndarray) -> tuple[int, int] | None:
    """Verify Factor Oracle peak allowing genuine periodic ostinatos (`i - s >= FO_MIN_LRS`) on unclipped intervals."""
    L, s = lrs[i], sfx[i]
    sep = i - s
    effL = min(L, sep)
    if sep < FO_MIN_LRS or effL < FO_MIN_LRS or s < effL or (i < nT and lrs[i + 1] > L):
        return None
    return (effL, s) if np.array_equal(dpArr[i - effL : i], dpArr[s - effL : s]) else None


def _runStreamFactorOracle(
    symList: list[int], dpArr: np.ndarray, pitArr: np.ndarray, nodeArr: np.ndarray, nodeChroma32: np.ndarray,
    outSrc: list[int], outDst: list[int], outLen: list[int], outDp: list[int], outCos: list[float],
) -> None:
    nT = len(symList)
    if nT < FO_MIN_LRS:
        return
    sfx, lrs = _buildFactorOracleArrays(symList)
    for i in range(FO_MIN_LRS, nT + 1):
        if lrs[i] < FO_MIN_LRS or (peak := _isVerifiedOraclePeak(i, nT, lrs, sfx, dpArr)) is None:
            continue
        L, s = peak
        uDst, uSrc = int(nodeArr[i]), int(nodeArr[s])
        if uDst == uSrc:
            continue
        shift = int(pitArr[i] - pitArr[s])
        cCos = float(np.dot(nodeChroma32[uDst], np.roll(nodeChroma32[uSrc], shift % 12)))
        if cCos >= FO_MIN_CHROMA_COS:
            outSrc.append(uSrc); outDst.append(uDst); outLen.append(min(65535, L)); outDp.append(max(-127, min(127, shift))); outCos.append(cCos)


def _extractVerifiedFactorOracles(
    aPit: np.ndarray, aNode: np.ndarray, dpUnclipped: np.ndarray, exactSym: np.ndarray,
    streamIndptr: np.ndarray, nodeChroma: np.ndarray, nMeasures: int, nInsts: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nodeCh32 = nodeChroma.astype(np.float32, copy=False)
    oSrc, oDst, oLen, oDp, oCos = [], [], [], [], []
    for s, e in zip(streamIndptr[:-1].tolist(), streamIndptr[1:].tolist()):
        if e - s > FO_MIN_LRS:
            _runStreamFactorOracle(
                exactSym[s : e - 1].tolist(), dpUnclipped[s : e - 1], aPit[s:e], aNode[s:e],
                nodeCh32, oSrc, oDst, oLen, oDp, oCos,
            )
    foSrc, foDst = np.array(oSrc, dtype=np.int32), np.array(oDst, dtype=np.int32)
    foLen, foDp = np.array(oLen, dtype=np.uint16), np.array(oDp, dtype=np.int8)
    foCos = np.array(oCos, dtype=np.float16)
    barFoPtr = np.zeros(nMeasures + 1, dtype=np.int32)
    if foSrc.size == 0 or nInsts == 0:
        return foSrc, foDst, foLen, foDp, foCos, barFoPtr, np.empty(0, dtype=np.int32)
    mSrc, mDst = (foSrc // nInsts) + 1, (foDst // nInsts) + 1
    pairM, pairP = np.concatenate((mDst, mSrc)), np.concatenate((mSrc, mDst))
    pairKey = (pairM.astype(np.int64) << 32) | pairP.astype(np.int64)
    _, uniqIdx = np.unique(pairKey, return_index=True)
    pairM, pairP = pairM[uniqIdx], pairP[uniqIdx]
    ordM = np.argsort(pairM, kind="mergesort")
    np.cumsum(np.bincount(pairM[ordM] - 1, minlength=nMeasures), out=barFoPtr[1:])
    return foSrc, foDst, foLen, foDp, foCos, barFoPtr, pairP[ordM].astype(np.int32)


def _validateBuildArrays(
    instIdx: np.ndarray, measureIdx: np.ndarray, onsetSec: np.ndarray, pitches: np.ndarray, weights: np.ndarray,
) -> None:
    n = instIdx.size
    if not (measureIdx.size == n and onsetSec.size == n and pitches.size == n and weights.size == n):
        raise ValueError("All array inputs to buildScoreMotifGraphFromArrays must share identical length")
    if n > 0 and not np.all(np.isfinite(onsetSec)):
        raise ValueError("onsetSec contains non-finite (NaN/Inf) values")


def buildScoreMotifGraphFromArrays(
    instIdx: np.ndarray, measureIdx: np.ndarray, onsetSec: np.ndarray,
    pitches: np.ndarray, weights: np.ndarray, nMeasures: int, instNames: Sequence[str],
    *, voices: np.ndarray | None = None,
) -> ScoreMotifGraph:
    """Build flat SoA ScoreMotifGraph directly from contiguous NumPy arrays (<0.5s on 150k-note symphony)."""
    _validateBuildArrays(instIdx, measureIdx, onsetSec, pitches, weights)
    nM, names = max(1, int(nMeasures)), tuple(instNames)
    nI, instToIdx = len(names), {name: i for i, name in enumerate(names)}
    barMask, prevAct, nextAct, counts, nodeCh, barCh = _buildLatticeFeatures(instIdx, measureIdx, pitches, weights, nM, nI)
    aPit, aNode, dpUncl, exactSym, contSym, streamPtr = _extractAttackStreams(instIdx, onsetSec, pitches, measureIdx, nI, voices=voices)
    eKeys, eNodes, cKeys, cNodes = _collectWindowHashes(aNode, exactSym, contSym, streamPtr)
    exMap, ctMap, oExMap, oCtMap, nEx, nSel, hPtr, hNodes, nhPtr, nhHubs = _buildUnifiedHubCsr(eKeys, eNodes, cKeys, cNodes, nM * nI, nI)
    foSrc, foDst, foLen, foDp, foCos, bFoPtr, bFoPeers = _extractVerifiedFactorOracles(aPit, aNode, dpUncl, exactSym, streamPtr, nodeCh, nM, nI)
    return ScoreMotifGraph(
        nMeasures=nM, nInsts=nI, instNames=names, instToIdx=instToIdx, barActiveInstMask=barMask,
        prevActive=prevAct, nextActive=nextAct, nodeNoteCount=counts, nodeChroma=nodeCh, barChroma=barCh,
        exactKeyToHub=exMap, contourKeyToHub=ctMap, nExactHubs=nEx, hubIndptr=hPtr, hubNodes=hNodes,
        nodeHubIndptr=nhPtr, nodeHubs=nhHubs, foSrcNode=foSrc, foDstNode=foDst, foLen=foLen,
        foDeltaPitch=foDp, foChromaCos=foCos, barFoIndptr=bFoPtr, barFoPeers=bFoPeers,
        nSelectiveHubs=nSel, ostinatoExactKeyToHub=oExMap, ostinatoContourKeyToHub=oCtMap,
    )


def _noteWeight(nt: NoteEvent) -> float:
    dur = float(nt.durationSec if nt.durationSec > 0.0 else (nt.rawDurationSec or 0.05))
    vel = float(nt.velocity if nt.velocity > 0 else (nt.rawVelocity or 64))
    return max(0.05, dur) * (0.5 + vel / 127.0)


def _mapOnsetsToMeasures(
    onsetSec: np.ndarray, nMeasures: int, beatTimesSec: Sequence[float], tempoBpm: float, beatsPerBar: int,
    *, downbeatBeatIndices: Sequence[int] = (), timeSigNum: int | None = None, timeSigDen: int = 4,
) -> np.ndarray:
    """Map note onsets to 0-based measure indices via `BarGridSSOT` (handles odd meters, downbeats, and tail)."""
    if onsetSec.size == 0:
        return np.empty(0, dtype=np.int32)
    tsNum = int(timeSigNum) if timeSigNum is not None else max(1, int(beatsPerBar))
    tsDen = int(timeSigDen) if timeSigNum is not None else 4
    totalSec = max(float(np.max(onsetSec)) + 0.1, float(nMeasures) * (tsNum * (4.0 / max(1, tsDen))) * (60.0 / max(20.0, float(tempoBpm))))
    wins = buildCanonicalBarWindows(beatTimesSec, downbeatBeatIndices, tsNum, tsDen, float(tempoBpm), totalSec)
    if not wins:
        return np.zeros(onsetSec.size, dtype=np.int32)
    starts = np.fromiter((w.startSec for w in wins), dtype=np.float64, count=len(wins))
    return np.clip(np.searchsorted(starts, onsetSec + 0.025, side="right") - 1, 0, nMeasures - 1).astype(np.int32)


def buildScoreMotifGraph(
    notes: Sequence[NoteEvent], nBars: int, beatTimesSec: Sequence[float] = (),
    tempoBpm: float = 120.0, beatsPerBar: int = 4,
    *, downbeatBeatIndices: Sequence[int] = (), timeSigNum: int | None = None, timeSigDen: int = 4,
) -> ScoreMotifGraph:
    """Build ScoreMotifGraph from NoteEvent list using O(log B) `BarGridSSOT` bar mapping & voice isolation."""
    nM = max(1, int(nBars))
    if not notes:
        eI = np.empty(0, dtype=np.int32)
        return buildScoreMotifGraphFromArrays(eI, eI, np.empty(0, dtype=np.float64), eI, np.empty(0, dtype=np.float32), nM, ())
    names = tuple(sorted({n.instrumentId for n in notes}))
    iMap, n = {name: i for i, name in enumerate(names)}, len(notes)
    instIdx = np.fromiter((iMap[nt.instrumentId] for nt in notes), dtype=np.int32, count=n)
    voices = np.fromiter((int(nt.voice) for nt in notes), dtype=np.int32, count=n)
    onsetSec = np.fromiter((nt.onsetSec for nt in notes), dtype=np.float64, count=n)
    pitches = np.fromiter((nt.midiPitch for nt in notes), dtype=np.int32, count=n)
    weights = np.fromiter((_noteWeight(nt) for nt in notes), dtype=np.float32, count=n)
    measIdx = _mapOnsetsToMeasures(onsetSec, nM, beatTimesSec, tempoBpm, beatsPerBar, downbeatBeatIndices=downbeatBeatIndices, timeSigNum=timeSigNum, timeSigDen=timeSigDen)
    return buildScoreMotifGraphFromArrays(instIdx, measIdx, onsetSec, pitches, weights, nM, names, voices=voices)
