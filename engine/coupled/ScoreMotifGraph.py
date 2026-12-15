from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from engine.Schema import NoteEvent

HUB_MIN_DF = 2
HUB_MAX_DF = 32
FO_MIN_LRS = 5
FO_MIN_CHROMA_COS = 0.85
_ONSET_CLUSTER_SEC = 0.032

# 9-class melodic contour lookup for chromatic interval dp in [-15..+16] (indexed by dp + 15).
_CONTOUR9_LUT = np.array(
    [0] * 8 + [1] * 3 + [2] * 2 + [3] * 2 + [4] + [5] * 2 + [6] * 2 + [7] * 3 + [8] * 9,
    dtype=np.uint32,
)


def encodeExactQ4Key(pitches5: Sequence[int], iois4: Sequence[float]) -> int:
    """Bijective uint32 q=4 exact chromatic (5b) + coarse log2-IOI (3b) key (0 collisions)."""
    if len(pitches5) < 5 or len(iois4) < 4:
        raise ValueError("encodeExactQ4Key requires >= 5 pitches and >= 4 IOIs")
    key = 0
    for j in range(4):
        dp = max(-15, min(16, int(pitches5[j + 1]) - int(pitches5[j]))) + 15
        prevIoi = max(1e-3, float(iois4[j - 1] if j > 0 else iois4[0]))
        curIoi = max(1e-3, float(iois4[j]))
        rBin = max(0, min(7, int(round(2.0 * np.log2(curIoi / prevIoi))) + 3))
        key = (key << 8) | ((dp << 3) | rBin)
    return int(key)


def encodeContourQ5Key(pitches6: Sequence[int], iois5: Sequence[float]) -> int:
    """Bijective uint32 q=5 9-class contour x 3-class coarse rhythm base-27 key (< 27^5 < 2^24)."""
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
    """Flat SoA motif lattice u=(m-1)*I+i with O(1) dual hashes, CSR hubs, and verified Factor Oracle."""

    nMeasures: int
    nInsts: int
    instNames: tuple[str, ...]
    instToIdx: dict[str, int]
    barActiveInstMask: np.ndarray   # uint32[M]
    prevActive: np.ndarray          # int32[V]
    nextActive: np.ndarray          # int32[V]
    nodeNoteCount: np.ndarray       # uint16[V]
    nodeChroma: np.ndarray          # float16[V, 12]
    barChroma: np.ndarray           # float16[M, 12]
    exactKeyToHub: dict[int, int]
    contourKeyToHub: dict[int, int]
    nExactHubs: int
    hubIndptr: np.ndarray           # int32[H + 1]
    hubNodes: np.ndarray            # int32[E]
    nodeHubIndptr: np.ndarray       # int32[V + 1]
    nodeHubs: np.ndarray            # int32[E]
    foSrcNode: np.ndarray           # int32[R]
    foDstNode: np.ndarray           # int32[R]
    foLen: np.ndarray               # uint16[R]
    foDeltaPitch: np.ndarray        # int8[R]
    foChromaCos: np.ndarray         # float16[R]
    barFoIndptr: np.ndarray         # int32[M + 1]
    barFoPeers: np.ndarray          # int32[R2]

    @property
    def nNodes(self) -> int:
        return self.nMeasures * self.nInsts

    @property
    def nHubs(self) -> int:
        return max(0, int(self.hubIndptr.size) - 1)

    def nodeId(self, measureNumber: int, instIdx: int) -> int:
        return (measureNumber - 1) * self.nInsts + instIdx

    def measureOf(self, u: int) -> int:
        return (u // self.nInsts) + 1

    def instOf(self, u: int) -> int:
        return u % self.nInsts

    def temporalPrev(self, u: int) -> int:
        return u - self.nInsts if u >= self.nInsts else -1

    def temporalNext(self, u: int) -> int:
        nxt = u + self.nInsts
        return nxt if nxt < self.nNodes else -1

    def verticalSlice(self, measureNumber: int) -> slice:
        base = (measureNumber - 1) * self.nInsts
        return slice(base, base + self.nInsts)

    def lookupExactHub(self, key: int) -> int:
        return self.exactKeyToHub.get(key, -1)

    def lookupContourHub(self, key: int) -> int:
        return self.contourKeyToHub.get(key, -1)

    def hubMembers(self, hubIdx: int) -> np.ndarray:
        return self.hubNodes[int(self.hubIndptr[hubIdx]) : int(self.hubIndptr[hubIdx + 1])]

    def nodeHubSlice(self, u: int) -> np.ndarray:
        return self.nodeHubs[int(self.nodeHubIndptr[u]) : int(self.nodeHubIndptr[u + 1])]

    def ramBytes(self) -> int:
        arrays = (
            self.barActiveInstMask, self.prevActive, self.nextActive, self.nodeNoteCount,
            self.nodeChroma, self.barChroma, self.hubIndptr, self.hubNodes,
            self.nodeHubIndptr, self.nodeHubs, self.foSrcNode, self.foDstNode,
            self.foLen, self.foDeltaPitch, self.foChromaCos, self.barFoIndptr, self.barFoPeers,
        )
        dictOverhead = 64 * (len(self.exactKeyToHub) + len(self.contourKeyToHub))
        return sum(int(a.nbytes) for a in arrays) + dictOverhead

    def _accumulateHubVotes(
        self, measureNumber: int, minSeparation: int, earlierOnly: bool, votes: dict[int, int],
    ) -> None:
        u0 = (measureNumber - 1) * self.nInsts
        for u in range(u0, u0 + self.nInsts):
            for hPos in range(int(self.nodeHubIndptr[u]), int(self.nodeHubIndptr[u + 1])):
                h = int(self.nodeHubs[hPos])
                weight = 2 if h < self.nExactHubs else 1
                for mPos in range(int(self.hubIndptr[h]), int(self.hubIndptr[h + 1])):
                    pm = (int(self.hubNodes[mPos]) // self.nInsts) + 1
                    if _passesSeparation(pm, measureNumber, minSeparation, earlierOnly):
                        votes[pm] = votes.get(pm, 0) + weight

    def candidateBarsForMeasure(
        self, measureNumber: int, minSeparation: int = 4, earlierOnly: bool = False, maxCandidates: int = HUB_MAX_DF,
    ) -> list[int]:
        """O(1) bounded motif witness bars via CSR hubs + verified Factor Oracle links."""
        if measureNumber < 1 or measureNumber > self.nMeasures or self.nInsts == 0:
            return []
        votes: dict[int, int] = {}
        for pIdx in range(int(self.barFoIndptr[measureNumber - 1]), int(self.barFoIndptr[measureNumber])):
            pm = int(self.barFoPeers[pIdx])
            if _passesSeparation(pm, measureNumber, minSeparation, earlierOnly):
                votes[pm] = votes.get(pm, 0) + 4
        self._accumulateHubVotes(measureNumber, minSeparation, earlierOnly, votes)
        if not votes:
            return []
        return [m for m, _ in sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[:maxCandidates]]


def _passesSeparation(candM: int, curM: int, minSep: int, earlierOnly: bool) -> bool:
    return (candM <= curM - minSep) if earlierOnly else (abs(candM - curM) >= minSep)


def _computeActiveLinks(activeMask: np.ndarray, nMeasures: int, nInsts: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized O(V) prevActive/nextActive computation for O(1) multi-bar rest skipping."""
    v = nMeasures * nInsts
    if v == 0:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty
    act2d = activeMask.reshape(nMeasures, nInsts)
    nodeGrid = np.arange(v, dtype=np.int32).reshape(nMeasures, nInsts)

    seenPrev = np.where(act2d, nodeGrid, -1)
    prevIncl = np.maximum.accumulate(seenPrev, axis=0)
    prevAct = np.full((nMeasures, nInsts), -1, dtype=np.int32)
    if nMeasures > 1:
        prevAct[1:] = prevIncl[:-1]

    sentinel = np.int32(v + 1)
    seenNext = np.where(act2d, nodeGrid, sentinel)
    nextIncl = np.minimum.accumulate(seenNext[::-1], axis=0)[::-1]
    nextAct = np.full((nMeasures, nInsts), -1, dtype=np.int32)
    if nMeasures > 1:
        nxtRaw = nextIncl[1:]
        nextAct[:-1] = np.where(nxtRaw < sentinel, nxtRaw, -1)
    return prevAct.ravel(), nextAct.ravel()


def _buildLatticeFeatures(
    instIdx: np.ndarray, measureIdx: np.ndarray, pitches: np.ndarray,
    weights: np.ndarray, nMeasures: int, nInsts: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    v = nMeasures * nInsts
    uAll = measureIdx * nInsts + instIdx
    counts = np.bincount(uAll, minlength=v).astype(np.uint16)
    active = counts > 0
    barMask = np.zeros(nMeasures, dtype=np.uint32)
    if nInsts > 0:
        act2d = active.reshape(nMeasures, nInsts)
        for i in range(min(32, nInsts)):
            barMask |= act2d[:, i].astype(np.uint32) << np.uint32(i)
    prevAct, nextAct = _computeActiveLinks(active, nMeasures, nInsts)
    nodeCh = np.zeros((v, 12), dtype=np.float32)
    barCh = np.zeros((nMeasures, 12), dtype=np.float32)
    if uAll.size > 0:
        pcs = (pitches % 12).astype(np.int32)
        np.add.at(nodeCh, (uAll, pcs), weights)
        np.add.at(barCh, (measureIdx, pcs), weights)
    nodeCh = np.divide(nodeCh, np.maximum(np.linalg.norm(nodeCh, axis=1, keepdims=True), 1e-9)).astype(np.float16)
    barCh = np.divide(barCh, np.maximum(np.linalg.norm(barCh, axis=1, keepdims=True), 1e-9)).astype(np.float16)
    return barMask, prevAct, nextAct, counts, nodeCh, barCh


def _extractAttackStreams(
    instIdx: np.ndarray, onsetSec: np.ndarray, pitches: np.ndarray, measureIdx: np.ndarray, nInsts: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized top-voice onset-cluster deduplication and transition encoding per stream."""
    if instIdx.size == 0:
        empty32 = np.empty(0, dtype=np.int32)
        return empty32, empty32, empty32, np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.uint8), np.zeros(nInsts + 1, dtype=np.int32)
    order = np.lexsort((-pitches, onsetSec, instIdx))
    sInst, sOn, sPit, sMeas = instIdx[order], onsetSec[order], pitches[order], measureIdx[order]
    keep = np.ones(sInst.size, dtype=bool)
    if sInst.size > 1:
        keep[1:] = (sInst[1:] != sInst[:-1]) | ((sOn[1:] - sOn[:-1]) > _ONSET_CLUSTER_SEC)
    aInst, aOn, aPit, aMeas = sInst[keep], sOn[keep], sPit[keep], sMeas[keep]
    aNode = (aMeas * nInsts + aInst).astype(np.int32)
    streamIndptr = np.zeros(nInsts + 1, dtype=np.int32)
    np.cumsum(np.bincount(aInst, minlength=nInsts), out=streamIndptr[1:])
    if aPit.size < 2:
        return aPit.astype(np.int32), aNode, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.uint8), streamIndptr
    dpRaw = np.clip(aPit[1:] - aPit[:-1], -15, 16).astype(np.int32)
    dpU = (dpRaw + 15).astype(np.uint32)
    iois = np.maximum(1e-3, aOn[1:] - aOn[:-1])
    prevIois = np.concatenate((iois[:1], iois[:-1]))
    ratios = iois / prevIois
    r8 = np.clip(np.rint(2.0 * np.log2(ratios)).astype(np.int32) + 3, 0, 7).astype(np.uint32)
    r3 = np.where(ratios < 0.72, 0, np.where(ratios > 1.38, 2, 1)).astype(np.uint32)
    return aPit.astype(np.int32), aNode, dpRaw, ((dpU << 3) | r8).astype(np.uint8), (_CONTOUR9_LUT[dpU] * 3 + r3).astype(np.uint8), streamIndptr


def _collectWindowHashes(
    aNode: np.ndarray,
    exactSym: np.ndarray,
    contourSym: np.ndarray,
    streamIndptr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    eKeysList, eNodesList, cKeysList, cNodesList = [], [], [], []
    for s, e in zip(streamIndptr[:-1].tolist(), streamIndptr[1:].tolist()):
        length = e - s
        if length >= 5:
            t0, t1 = s, e - 1
            sym = exactSym[t0:t1].astype(np.uint32)
            k4 = (sym[:-3] << 24) | (sym[1:-2] << 16) | (sym[2:-1] << 8) | sym[3:]
            eKeysList.append(k4)
            eNodesList.append(aNode[s : e - 4])
        if length >= 6:
            t0, t1 = s, e - 1
            cs = contourSym[t0:t1].astype(np.uint32)
            k5 = (((cs[:-4] * 27 + cs[1:-3]) * 27 + cs[2:-2]) * 27 + cs[3:-1]) * 27 + cs[4:]
            cKeysList.append(k5)
            cNodesList.append(aNode[s : e - 5])
    emptyU = np.empty(0, dtype=np.uint32)
    emptyI = np.empty(0, dtype=np.int32)
    return (
        np.concatenate(eKeysList) if eKeysList else emptyU,
        np.concatenate(eNodesList) if eNodesList else emptyI,
        np.concatenate(cKeysList) if cKeysList else emptyU,
        np.concatenate(cNodesList) if cNodesList else emptyI,
    )


def _packCappedHubs(keys: np.ndarray, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deduplicate (key, node) and retain IDF-capped hubs 2 <= B <= 32 in contiguous CSR."""
    if keys.size == 0:
        return np.empty(0, dtype=np.uint32), np.zeros(1, dtype=np.int32), np.empty(0, dtype=np.int32)
    packed = (keys.astype(np.uint64) << np.uint64(32)) | nodes.astype(np.uint64)
    packed.sort(kind="quicksort")
    uniq = packed[np.concatenate(([True], packed[1:] != packed[:-1]))]
    uKeys = (uniq >> np.uint64(32)).astype(np.uint32)
    uNodes = (uniq & np.uint64(0xFFFFFFFF)).astype(np.int32)
    cuts = np.flatnonzero(np.diff(uKeys)) + 1
    starts = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [uKeys.size]))
    counts = ends - starts
    keepH = (counts >= HUB_MIN_DF) & (counts <= HUB_MAX_DF)
    if not np.any(keepH):
        return np.empty(0, dtype=np.uint32), np.zeros(1, dtype=np.int32), np.empty(0, dtype=np.int32)
    kStarts, kCounts = starts[keepH], counts[keepH]
    hubKeys = uKeys[kStarts]
    indptr = np.zeros(kCounts.size + 1, dtype=np.int32)
    np.cumsum(kCounts, out=indptr[1:])
    keepMask = np.repeat(keepH, counts)
    return hubKeys, indptr, uNodes[keepMask]


def _buildUnifiedHubCsr(
    eKeys: np.ndarray,
    eNodes: np.ndarray,
    cKeys: np.ndarray,
    cNodes: np.ndarray,
    nNodes: int,
) -> tuple[dict[int, int], dict[int, int], int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ehKeys, ehPtr, ehNodes = _packCappedHubs(eKeys, eNodes)
    chKeys, chPtr, chNodes = _packCappedHubs(cKeys, cNodes)
    nExact = int(ehKeys.size)
    nCont = int(chKeys.size)
    exactMap = {int(k): idx for idx, k in enumerate(ehKeys.tolist())}
    contourMap = {int(k): nExact + idx for idx, k in enumerate(chKeys.tolist())}

    hubIndptr = np.concatenate((ehPtr, chPtr[1:] + int(ehPtr[-1]))) if nCont > 0 else ehPtr
    hubNodes = np.concatenate((ehNodes, chNodes)) if (ehNodes.size or chNodes.size) else np.empty(0, dtype=np.int32)
    nodeHubIndptr = np.zeros(nNodes + 1, dtype=np.int32)
    if hubNodes.size == 0:
        return exactMap, contourMap, nExact, hubIndptr, hubNodes, nodeHubIndptr, np.empty(0, dtype=np.int32)
    hubSizes = np.diff(hubIndptr)
    hubIdsPerEdge = np.repeat(np.arange(nExact + nCont, dtype=np.int32), hubSizes)
    order = np.argsort(hubNodes, kind="mergesort")
    sortedNodes = hubNodes[order]
    nodeHubs = hubIdsPerEdge[order]
    np.cumsum(np.bincount(sortedNodes, minlength=nNodes), out=nodeHubIndptr[1:])
    return exactMap, contourMap, nExact, hubIndptr, hubNodes, nodeHubIndptr, nodeHubs


def _buildFactorOracleArrays(symList: list[int]) -> tuple[list[int], list[int]]:
    """Online Factor Oracle construction returning (sfx, lrs); discards transient transition dicts."""
    nT = len(symList)
    trans: list[dict[int, int]] = [{} for _ in range(nT + 1)]
    sfx = [0] * (nT + 1)
    sfx[0] = -1
    lrs = [0] * (nT + 1)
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
            curLrs = (prevLrs + 1) if (s > 0 and s - 1 == prevSfx) else (min(lrs[k], lrs[s - 1]) + 1)
            lrs[i] = curLrs
            prevSfx, prevLrs = s, curLrs
        else:
            prevSfx, prevLrs = 0, 0
    return sfx, lrs


def _isVerifiedOraclePeak(i: int, nT: int, lrs: list[int], sfx: list[int], dpArr: np.ndarray) -> tuple[int, int] | None:
    L, s = lrs[i], sfx[i]
    if s < L or (i - s) < L or (i < nT and lrs[i + 1] > L):
        return None
    return (L, s) if np.array_equal(dpArr[i - L : i], dpArr[s - L : s]) else None


def _runStreamFactorOracle(
    symList: list[int], dpArr: np.ndarray, pitArr: np.ndarray, nodeArr: np.ndarray, nodeChroma32: np.ndarray,
    outSrc: list[int], outDst: list[int], outLen: list[int], outDp: list[int], outCos: list[float],
) -> None:
    """Verify every Factor Oracle lrs>=5 peak by exact Delta-p + chroma>=0.85 (0% FO FP)."""
    nT = len(symList)
    if nT < FO_MIN_LRS:
        return
    sfx, lrs = _buildFactorOracleArrays(symList)
    for i in range(FO_MIN_LRS, nT + 1):
        if lrs[i] < FO_MIN_LRS:
            continue
        peak = _isVerifiedOraclePeak(i, nT, lrs, sfx, dpArr)
        if peak is None:
            continue
        L, s = peak
        uDst, uSrc = int(nodeArr[i]), int(nodeArr[s])
        if uDst == uSrc:
            continue
        shift = int(pitArr[i] - pitArr[s])
        cCos = float(np.dot(nodeChroma32[uDst], np.roll(nodeChroma32[uSrc], shift % 12)))
        if cCos >= FO_MIN_CHROMA_COS:
            outSrc.append(uSrc)
            outDst.append(uDst)
            outLen.append(L)
            outDp.append(max(-127, min(127, shift)))
            outCos.append(cCos)


def _extractVerifiedFactorOracles(
    aPit: np.ndarray, aNode: np.ndarray, dpRaw: np.ndarray, exactSym: np.ndarray,
    streamIndptr: np.ndarray, nodeChroma: np.ndarray, nMeasures: int, nInsts: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nodeCh32 = nodeChroma.astype(np.float32, copy=False)
    oSrc, oDst, oLen, oDp, oCos = [], [], [], [], []
    for s, e in zip(streamIndptr[:-1].tolist(), streamIndptr[1:].tolist()):
        if e - s > FO_MIN_LRS:
            _runStreamFactorOracle(
                exactSym[s : e - 1].tolist(), dpRaw[s : e - 1], aPit[s:e], aNode[s:e],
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
    ordM = np.argsort(pairM, kind="mergesort")
    np.cumsum(np.bincount(pairM[ordM] - 1, minlength=nMeasures), out=barFoPtr[1:])
    return foSrc, foDst, foLen, foDp, foCos, barFoPtr, pairP[ordM].astype(np.int32)


def buildScoreMotifGraphFromArrays(
    instIdx: np.ndarray, measureIdx: np.ndarray, onsetSec: np.ndarray,
    pitches: np.ndarray, weights: np.ndarray, nMeasures: int, instNames: Sequence[str],
) -> ScoreMotifGraph:
    """Build flat SoA ScoreMotifGraph directly from contiguous NumPy arrays (<0.5s on 150k-note symphony)."""
    nM, names = max(1, int(nMeasures)), tuple(instNames)
    nI = len(names)
    instToIdx = {name: i for i, name in enumerate(names)}
    barMask, prevAct, nextAct, counts, nodeCh, barCh = _buildLatticeFeatures(instIdx, measureIdx, pitches, weights, nM, nI)
    aPit, aNode, dpRaw, exactSym, contourSym, streamPtr = _extractAttackStreams(instIdx, onsetSec, pitches, measureIdx, nI)
    eKeys, eNodes, cKeys, cNodes = _collectWindowHashes(aNode, exactSym, contourSym, streamPtr)
    exactMap, contourMap, nExact, hPtr, hNodes, nhPtr, nhHubs = _buildUnifiedHubCsr(eKeys, eNodes, cKeys, cNodes, nM * nI)
    foSrc, foDst, foLen, foDp, foCos, bFoPtr, bFoPeers = _extractVerifiedFactorOracles(aPit, aNode, dpRaw, exactSym, streamPtr, nodeCh, nM, nI)
    return ScoreMotifGraph(
        nMeasures=nM, nInsts=nI, instNames=names, instToIdx=instToIdx,
        barActiveInstMask=barMask, prevActive=prevAct, nextActive=nextAct,
        nodeNoteCount=counts, nodeChroma=nodeCh, barChroma=barCh,
        exactKeyToHub=exactMap, contourKeyToHub=contourMap, nExactHubs=nExact,
        hubIndptr=hPtr, hubNodes=hNodes, nodeHubIndptr=nhPtr, nodeHubs=nhHubs,
        foSrcNode=foSrc, foDstNode=foDst, foLen=foLen, foDeltaPitch=foDp,
        foChromaCos=foCos, barFoIndptr=bFoPtr, barFoPeers=bFoPeers,
    )


def _noteWeight(nt: NoteEvent) -> float:
    dur = float(nt.rawDurationSec if nt.rawDurationSec is not None else nt.durationSec)
    vel = float(nt.rawVelocity if nt.rawVelocity is not None else nt.velocity)
    return max(0.05, dur) * (0.5 + vel / 127.0)


def _mapOnsetsToMeasures(
    onsetSec: np.ndarray, nMeasures: int, beatTimesSec: Sequence[float], tempoBpm: float, beatsPerBar: int,
) -> np.ndarray:
    bpb = max(1, int(beatsPerBar))
    if len(beatTimesSec) >= 2:
        bts = np.asarray(beatTimesSec, dtype=np.float64)
        beatIdx = np.clip(np.searchsorted(bts, onsetSec + 0.025, side="right") - 1, 0, len(bts) - 1)
        return np.clip(beatIdx // bpb, 0, nMeasures - 1).astype(np.int32)
    barSec = bpb * (60.0 / max(20.0, float(tempoBpm)))
    return np.clip((onsetSec / max(0.2, barSec)).astype(np.int32), 0, nMeasures - 1)


def buildScoreMotifGraph(
    notes: Sequence[NoteEvent], nBars: int, beatTimesSec: Sequence[float] = (),
    tempoBpm: float = 120.0, beatsPerBar: int = 4,
) -> ScoreMotifGraph:
    """Build ScoreMotifGraph from NoteEvent list using O(log B) vectorized bar mapping."""
    nM = max(1, int(nBars))
    if not notes:
        emptyI = np.empty(0, dtype=np.int32)
        return buildScoreMotifGraphFromArrays(emptyI, emptyI, np.empty(0, dtype=np.float64), emptyI, np.empty(0, dtype=np.float32), nM, ())
    names = tuple(sorted({n.instrumentId for n in notes}))
    iMap = {name: i for i, name in enumerate(names)}
    n = len(notes)
    instIdx = np.fromiter((iMap[nt.instrumentId] for nt in notes), dtype=np.int32, count=n)
    onsetSec = np.fromiter((nt.onsetSec for nt in notes), dtype=np.float64, count=n)
    pitches = np.fromiter((nt.midiPitch for nt in notes), dtype=np.int32, count=n)
    weights = np.fromiter((_noteWeight(nt) for nt in notes), dtype=np.float32, count=n)
    measIdx = _mapOnsetsToMeasures(onsetSec, nM, beatTimesSec, tempoBpm, beatsPerBar)
    return buildScoreMotifGraphFromArrays(instIdx, measIdx, onsetSec, pitches, weights, nM, names)
