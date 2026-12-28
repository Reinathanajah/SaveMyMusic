from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import struct

import numpy as np

from engine.dna.BitstringCodec import (
    MASK_ALL, MASK_BASIS1, MASK_BASIS2, MASK_BASIS3,
    _W_NORM_BASIS1, _W_NORM_BASIS2, _W_NORM_BASIS3,
)
from engine.dna.CSRIndexIO import (
    CSR_CACHE_MAGIC, CSR_CACHE_VERSION,
    DIM_FULL as _DIM_FULL, DIM_IVF as _DIM_IVF, FULL_ACTIVE_MASK as _FULL_ACTIVE_MASK,
    HEADER_STRUCT as _HEADER_STRUCT, _unpackCsrArrays, computeActiveMaskInt,
    csrCachePathForDigest, readCsrBinaryPayload, resolveCsrCacheDir,
    weightsFromActiveMask, writeCsrBinaryPayload,
)

_W_NORM_48 = np.concatenate([_W_NORM_BASIS1, _W_NORM_BASIS2, _W_NORM_BASIS3]).astype(np.float32)
_SQRT_W_48 = np.sqrt(_W_NORM_48).astype(np.float32)
_WEIGHT_HASH_BYTES = hashlib.sha256(_W_NORM_48.tobytes() + struct.pack("<II", _DIM_FULL, _DIM_IVF)).digest()[:16]
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_CLASSICAL_ERA_NAMES: frozenset[str] = frozenset({
    "baroque", "classical", "romantic_lyric", "romantic_virtuoso",
    "late_romantic", "modern_extended", "romantic", "modern",
})
_SWITCHBAR_MAX_FAMILY_DIST: float = 0.48
_SWITCHBAR_MIN_MARGIN: float = 0.05


def _validateBasisMask(basisMask: int) -> int:
    if isinstance(basisMask, bool) or not isinstance(basisMask, (int, np.integer)):
        raise ValueError(f"basisMask must be an integer, got {type(basisMask).__name__}")
    maskInt = int(basisMask)
    if maskInt <= 0 or maskInt > MASK_ALL:
        raise ValueError(f"basisMask must be in [1, {MASK_ALL:#x}], got {maskInt}")
    return maskInt


def _validateTopK(topK: int | None, *, allowNone: bool) -> int | None:
    if topK is None:
        if allowNone:
            return None
        raise ValueError("topK must be a positive integer, got None")
    if isinstance(topK, bool) or not isinstance(topK, (int, np.integer)) or int(topK) <= 0:
        raise ValueError(f"topK must be a positive integer, got {topK}")
    return int(topK)


def _fitIvfCentroids(xIvf: np.ndarray, nClusters: int, nIters: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic vectorized NumPy Lloyd k-means over [N, 32] float32 symbolic vectors."""
    if not bool(np.all(np.isfinite(xIvf))):
        raise ValueError("_fitIvfCentroids received non-finite values in xIvf")
    n = xIvf.shape[0]
    if nClusters <= 1 or n <= nClusters:
        c0 = np.mean(xIvf, axis=0, keepdims=True).astype(np.float32) if n > 0 else np.zeros((1, _DIM_IVF), dtype=np.float32)
        return c0, np.zeros(n, dtype=np.int32)
    initIdx = np.linspace(0, n - 1, nClusters, dtype=np.int64)
    centroids = xIvf[initIdx].astype(np.float32, copy=True)
    xNormSq = np.sum(xIvf * xIvf, axis=1, keepdims=True)
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(max(1, nIters)):
        cNormSq = np.sum(centroids * centroids, axis=1)[None, :]
        labels = np.argmin(xNormSq + cNormSq - 2.0 * (xIvf @ centroids.T), axis=1).astype(np.int32)
        counts = np.bincount(labels, minlength=nClusters).astype(np.float32)
        sums = np.zeros_like(centroids)
        np.add.at(sums, labels, xIvf)
        nonEmpty = counts > 0
        centroids[nonEmpty] = sums[nonEmpty] / counts[nonEmpty, None]
    cNormSq = np.sum(centroids * centroids, axis=1)[None, :]
    labels = np.argmin(xNormSq + cNormSq - 2.0 * (xIvf @ centroids.T), axis=1).astype(np.int32)
    return centroids, labels


@dataclass(slots=True)
class CSRHotIndex:
    """Contiguous float16 CSR-IVF index over variance-masked 48D bar footprint vectors."""

    digest: str
    styleNames: tuple[str, ...]
    eraNames: tuple[str, ...]
    uX: np.ndarray
    nodeIds: np.ndarray
    styleIdx: np.ndarray
    mortonU24: np.ndarray
    bitstringU64: np.ndarray
    instFamily: np.ndarray
    measureNumber: np.ndarray
    noteCount: np.ndarray
    normSqB1: np.ndarray
    normSqB2: np.ndarray
    normSqB3: np.ndarray
    centroids: np.ndarray
    indptr: np.ndarray
    activeMaskInt: int = _FULL_ACTIVE_MASK
    activeWeights48: np.ndarray = field(init=False)
    sqrtActiveW48: np.ndarray = field(init=False)
    wSumByBasis: tuple[float, float, float] = field(init=False)

    def __post_init__(self) -> None:
        self.activeWeights48, self.sqrtActiveW48, self.wSumByBasis = weightsFromActiveMask(
            int(self.activeMaskInt), _W_NORM_48,
        )

    @property
    def nNodes(self) -> int:
        return int(self.uX.shape[0])

    @property
    def nStyles(self) -> int:
        return len(self.styleNames)

    @property
    def activeDimCount(self) -> int:
        return int(np.count_nonzero(self.activeWeights48 > 0.0))

    def _maskSlicesAndWeightSum(self, basisMask: int) -> tuple[np.ndarray, float, tuple[bool, bool, bool]]:
        maskInt = _validateBasisMask(basisMask)
        useB1, useB2, useB3 = bool(maskInt & MASK_BASIS1), bool(maskInt & MASK_BASIS2), bool(maskInt & MASK_BASIS3)
        cols: list[np.ndarray] = []
        wSum = 0.0
        if useB1:
            cols.append(np.arange(0, 20, dtype=np.intp))
            wSum += self.wSumByBasis[0]
        if useB2:
            cols.append(np.arange(20, 32, dtype=np.intp))
            wSum += self.wSumByBasis[1]
        if useB3:
            cols.append(np.arange(32, 48, dtype=np.intp))
            wSum += self.wSumByBasis[2]
        if not cols:
            raise ValueError(f"basisMask={maskInt:#x} activates no basis dimensions")
        return np.concatenate(cols), max(1e-12, wSum), (useB1, useB2, useB3)

    def _shouldUseIvf(self, basisMask: int, nprobe: int) -> bool:
        kc = self.centroids.shape[0]
        return (
            self.nNodes > 4096 and kc > 1 and nprobe < kc
            and bool(basisMask & MASK_BASIS1) and bool(basisMask & MASK_BASIS2)
        )

    def _resolveAllowedPool(
        self, allowedStyles: set[str] | frozenset[str] | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        if allowedStyles is None:
            return None, None
        if len(allowedStyles) == 0:
            raise ValueError("allowedStyles cannot be empty; pass None for all shelves")
        allowedIdx = [i for i, name in enumerate(self.styleNames) if name in allowedStyles]
        if not allowedIdx:
            return np.zeros(self.nNodes, dtype=bool), np.empty(0, dtype=np.int32)
        if len(allowedIdx) == self.nStyles:
            return None, None
        mask = np.isin(self.styleIdx, np.array(allowedIdx, dtype=np.uint16))
        return mask, np.flatnonzero(mask).astype(np.int32)

    def _buildRowPool(self, dRow: np.ndarray, nonEmpty: np.ndarray, kEff: int, minPoolSize: int) -> np.ndarray:
        kc = self.centroids.shape[0]
        topC = np.argpartition(dRow, kEff - 1)[:kEff] if kEff < kc else np.flatnonzero(nonEmpty)
        chosen = np.sort(topC).tolist()
        slices = [
            np.arange(int(self.indptr[c]), int(self.indptr[c + 1]), dtype=np.int32)
            for c in chosen if self.indptr[c + 1] > self.indptr[c]
        ]
        pool = np.concatenate(slices) if slices else np.arange(self.nNodes, dtype=np.int32)
        if minPoolSize <= 0 or pool.size >= minPoolSize:
            return pool
        used = set(chosen)
        extra: list[np.ndarray] = [pool]
        total = int(pool.size)
        for c in np.argsort(dRow).tolist():
            if not nonEmpty[c] or c in used:
                continue
            s0, s1 = int(self.indptr[c]), int(self.indptr[c + 1])
            if s1 > s0:
                extra.append(np.arange(s0, s1, dtype=np.int32))
                total += s1 - s0
                if total >= minPoolSize:
                    break
        return np.sort(np.concatenate(extra)) if total >= minPoolSize else np.arange(self.nNodes, dtype=np.int32)

    def _selectPerQueryPools(self, qWeighted: np.ndarray, nprobe: int, minPoolSize: int = 0) -> list[np.ndarray]:
        """Select deterministic per-query candidate pools from non-empty clusters."""
        n = self.nNodes
        nonEmpty = self.indptr[1:] > self.indptr[:-1]
        nNonEmpty = int(np.sum(nonEmpty))
        if nNonEmpty == 0:
            full = np.arange(n, dtype=np.int32)
            return [full for _ in range(qWeighted.shape[0])]
        qIvf = qWeighted[:, :_DIM_IVF]
        cNormSq = np.sum(self.centroids * self.centroids, axis=1)[None, :]
        qNormSq = np.sum(qIvf * qIvf, axis=1, keepdims=True)
        dSq = qNormSq + cNormSq - 2.0 * (qIvf @ self.centroids.T)
        dSq[:, ~nonEmpty] = np.inf
        kEff = min(nNonEmpty, max(1, int(nprobe)))
        return [self._buildRowPool(dSq[b], nonEmpty, kEff, minPoolSize) for b in range(qWeighted.shape[0])]

    def _iterRowPoolsAndDists(
        self, qRaw48: np.ndarray, maskInt: int, nprobe: int, minPoolSize: int,
        allowMask: np.ndarray | None, allowedPool: np.ndarray | None,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        useIvf = self._shouldUseIvf(maskInt, nprobe)
        if allowedPool is not None and (not useIvf or allowedPool.size <= 4096):
            dists = self._computeMaskedDistMatrix(qRaw48, maskInt, allowedPool)
            return [(allowedPool, dists[b]) for b in range(qRaw48.shape[0])]
        if useIvf:
            qWFull = qRaw48.astype(np.float32, copy=False) * self.sqrtActiveW48[None, :]
            pools = self._selectPerQueryPools(qWFull, nprobe, minPoolSize=minPoolSize)
            needMin = min(int(allowedPool.size), max(1, minPoolSize)) if allowedPool is not None else max(1, minPoolSize)
            rows: list[tuple[np.ndarray, np.ndarray]] = []
            for b, pool in enumerate(pools):
                if allowMask is not None and allowedPool is not None:
                    sub = pool[allowMask[pool]]
                    pool = sub if sub.size >= needMin else allowedPool
                rows.append((pool, self._computeMaskedDistMatrix(qRaw48[b : b + 1], maskInt, pool)[0]))
            return rows
        fullPool = np.arange(self.nNodes, dtype=np.int32)
        dists = self._computeMaskedDistMatrix(qRaw48, maskInt, fullPool)
        return [(fullPool, dists[b]) for b in range(qRaw48.shape[0])]

    def _computeMaskedDistMatrix(self, qRaw48: np.ndarray, basisMask: int, poolIdx: np.ndarray) -> np.ndarray:
        """Single-GEMM Q @ U_x.T returning variance-masked symbolic internalNorm matrix [B, C] in [0, 1]."""
        cols, wSum, (useB1, useB2, useB3) = self._maskSlicesAndWeightSum(basisMask)
        nQ = qRaw48.shape[0]
        if poolIdx.size == 0:
            return np.zeros((nQ, 0), dtype=np.float32)
        qW = (qRaw48.astype(np.float32, copy=False) * self.sqrtActiveW48[None, :])[:, cols]
        uSub = self.uX[poolIdx][:, cols].astype(np.float32, copy=False)
        qNormSq = np.sum(qW * qW, axis=1, keepdims=True)
        uNormSq = np.zeros(poolIdx.size, dtype=np.float32)
        if useB1:
            uNormSq += self.normSqB1[poolIdx]
        if useB2:
            uNormSq += self.normSqB2[poolIdx]
        if useB3:
            uNormSq += self.normSqB3[poolIdx]
        dSq = np.maximum(0.0, qNormSq + uNormSq[None, :] - 2.0 * (qW @ uSub.T))
        return np.clip(np.sqrt(dSq / np.float32(wSum)) * np.float32(1.8), 0.0, 1.0)

    def _maskedHammingBatch(self, qU64: np.ndarray, candU64: np.ndarray, basisMask: int) -> np.ndarray:
        maskInt = _validateBasisMask(basisMask)
        activeBits = maskInt.bit_count()
        xorVals = (candU64 ^ qU64) & np.uint64(maskInt)
        pop = _POPCOUNT_LUT[xorVals.view(np.uint8).reshape(*candU64.shape, 8)].sum(axis=-1)
        return np.round(pop.astype(np.float32) / float(activeBits), 5)

    def _rankRowTopK(
        self, poolIdx: np.ndarray, rowD: np.ndarray, qU64Val: int, basisMask: int, kEff: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact deterministic tie-breaking by (roundedNorm, maskedHamming, nodeId)."""
        rowRound = np.round(rowD, 5)
        cutoff = float(np.partition(rowRound, kEff - 1)[kEff - 1]) if kEff < poolIdx.size else float(np.max(rowRound))
        candPos = np.flatnonzero(rowRound <= cutoff + 1e-7)
        cIdx = poolIdx[candPos]
        cNorm = rowRound[candPos]
        cHam = self._maskedHammingBatch(np.uint64(qU64Val), self.bitstringU64[cIdx], basisMask)
        order = np.lexsort((self.nodeIds[cIdx], cHam, cNorm))[:kEff]
        return cIdx[order], cNorm[order], cHam[order]

    def _scoreRowPerIdiom(
        self, poolIdx: np.ndarray, rowD: np.ndarray, invDen: float,
        kReq: int | None, qU64Val: int, basisMask: int,
    ) -> np.ndarray:
        rowOut = np.zeros(self.nStyles, dtype=np.float64)
        if kReq is not None:
            kEff = min(poolIdx.size, kReq)
            cIdx, cNorm, _ = self._rankRowTopK(poolIdx, rowD, qU64Val, basisMask, kEff)
            np.add.at(rowOut, self.styleIdx[cIdx], np.exp((cNorm.astype(np.float64) ** 2) * invDen))
            return rowOut
        poolStyles = self.styleIdx[poolIdx]
        sims = np.exp((rowD.astype(np.float64) ** 2) * invDen)
        for s in range(self.nStyles):
            cols = np.flatnonzero(poolStyles == s)
            if cols.size == 1:
                rowOut[s] = float(sims[cols[0]])
            elif cols.size > 1:
                top2 = np.partition(sims[cols], -2)[-2:]
                rowOut[s] = 0.5 * float(top2[0] + top2[1])
        return rowOut

    def computeShelfCentroids(self) -> tuple[np.ndarray, np.ndarray]:
        """Return empirical per-style symbolic centroids [S, 32] (Basis1+Basis2) and node counts [S]."""
        nS = self.nStyles
        centroids = np.zeros((nS, _DIM_IVF), dtype=np.float32)
        counts = np.zeros(nS, dtype=np.int32)
        if self.nNodes == 0 or nS == 0:
            return centroids, counts
        counts = np.bincount(self.styleIdx.astype(np.intp), minlength=nS).astype(np.int32)
        np.add.at(centroids, self.styleIdx.astype(np.intp), self.uX[:, :_DIM_IVF].astype(np.float32))
        nonEmpty = counts > 0
        centroids[nonEmpty] /= counts[nonEmpty, None].astype(np.float32)
        return centroids, counts

    def queryBatchTopK(
        self, qRaw48: np.ndarray, qU64: np.ndarray, basisMask: int = MASK_ALL,
        topK: int = 8, nprobe: int = 16, allowedStyles: set[str] | frozenset[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (csrIdx [B, K], symNorm [B, K], maskedHamming [B, K]) sorted by (norm, hamming, nodeId)."""
        maskInt = _validateBasisMask(basisMask)
        kReq = _validateTopK(topK, allowNone=False)
        assert kReq is not None
        if not bool(np.all(np.isfinite(qRaw48))):
            raise ValueError("qRaw48 must contain only finite values")
        allowMask, allowedPool = self._resolveAllowedPool(allowedStyles)
        nQ = qRaw48.shape[0]
        availNodes = int(allowedPool.size) if allowedPool is not None else self.nNodes
        if availNodes == 0 or nQ == 0:
            return np.empty((nQ, 0), dtype=np.int32), np.empty((nQ, 0), dtype=np.float32), np.empty((nQ, 0), dtype=np.float32)
        kEff = min(kReq, availNodes)
        rows = self._iterRowPoolsAndDists(qRaw48, maskInt, nprobe, kEff, allowMask, allowedPool)
        outIdx, outNorm, outHam = np.empty((nQ, kEff), dtype=np.int32), np.empty((nQ, kEff), dtype=np.float32), np.empty((nQ, kEff), dtype=np.float32)
        for b, (pool, rowD) in enumerate(rows):
            outIdx[b], outNorm[b], outHam[b] = self._rankRowTopK(pool, rowD, int(qU64[b]), maskInt, kEff)
        return outIdx, outNorm, outHam

    def queryBatchPerIdiom(
        self, qRaw48: np.ndarray, qU64: np.ndarray, basisMask: int = MASK_ALL,
        similarityTau: float = 0.22, nprobe: int = 16, topK: int | None = None,
        allowedStyles: set[str] | frozenset[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Deterministic per-idiom kernel scores [B, S] + uniform top-1 hit, optionally restricted to allowedStyles."""
        maskInt = _validateBasisMask(basisMask)
        kReq = _validateTopK(topK, allowNone=True)
        if not bool(np.all(np.isfinite(qRaw48))):
            raise ValueError("qRaw48 must contain only finite values")
        allowMask, allowedPool = self._resolveAllowedPool(allowedStyles)
        nQ, nS = qRaw48.shape[0], self.nStyles
        perIdiom = np.zeros((nQ, nS), dtype=np.float64)
        top1Idx = np.full(nQ, -1, dtype=np.int32)
        top1Norm = np.ones(nQ, dtype=np.float64)
        top1Ham = np.ones(nQ, dtype=np.float64)
        availNodes = int(allowedPool.size) if allowedPool is not None else self.nNodes
        if availNodes == 0 or nQ == 0 or nS == 0:
            return perIdiom, top1Idx, top1Norm, top1Ham
        invDen = -0.5 / (max(1e-4, float(similarityTau)) ** 2)
        effMinPool = min(kReq, availNodes) if kReq is not None else min(16, availNodes)
        for b, (pool, rowD) in enumerate(self._iterRowPoolsAndDists(qRaw48, maskInt, nprobe, effMinPool, allowMask, allowedPool)):
            qU64Val = int(qU64[b])
            idx1, nrm1, ham1 = self._rankRowTopK(pool, rowD, qU64Val, maskInt, 1)
            top1Idx[b], top1Norm[b], top1Ham[b] = int(idx1[0]), float(nrm1[0]), float(ham1[0])
            perIdiom[b] = self._scoreRowPerIdiom(pool, rowD, invDen, kReq, qU64Val, maskInt)
        return perIdiom, top1Idx, top1Norm, top1Ham


def _groupStylesByMacroFamily(index: CSRHotIndex, counts: np.ndarray) -> dict[str, list[int]]:
    families: dict[str, list[int]] = {}
    for sIdx, (st, era) in enumerate(zip(index.styleNames, index.eraNames)):
        if int(counts[sIdx]) <= 0:
            continue
        eraLow = str(era).strip().lower()
        fam = "classical" if eraLow in _CLASSICAL_ERA_NAMES else (eraLow if eraLow not in ("", "external") else str(st).strip().lower())
        families.setdefault(fam, []).append(sIdx)
    return families


def selectActiveStyleShelves(
    index: CSRHotIndex, qRaw48: np.ndarray, explicitAllowed: set[str] | frozenset[str] | None = None,
) -> set[str] | None:
    """Data-driven multi-shelf Switchbar routing strictly by empirical shelf centroids."""
    if explicitAllowed is not None:
        if len(explicitAllowed) == 0:
            raise ValueError("allowedStyles cannot be empty; pass None for all shelves")
        return set(explicitAllowed)
    if index.nNodes == 0 or qRaw48.shape[0] == 0:
        return None
    centroids, counts = index.computeShelfCentroids()
    families = _groupStylesByMacroFamily(index, counts)
    if len(families) <= 1:
        return None
    wSumB1 = max(1e-12, index.wSumByBasis[0])
    qW = qRaw48[:, :20].astype(np.float32, copy=False) * index.sqrtActiveW48[None, :20]
    cB1 = centroids[:, :20]
    qNormSq = np.sum(qW * qW, axis=1, keepdims=True)
    cNormSq = np.sum(cB1 * cB1, axis=1)[None, :]
    dSq = np.maximum(0.0, qNormSq + cNormSq - 2.0 * (qW @ cB1.T))
    dists = np.clip(np.sqrt(dSq / np.float32(wSumB1)) * np.float32(1.8), 0.0, 1.0)
    dists[:, counts <= 0] = np.inf
    ranked = sorted((float(np.median(np.min(dists[:, sIdxs], axis=1))), fam, sIdxs) for fam, sIdxs in families.items())
    bestMed, _, bestIdxs = ranked[0]
    if bestMed <= _SWITCHBAR_MAX_FAMILY_DIST and (ranked[1][0] - bestMed) >= _SWITCHBAR_MIN_MARGIN:
        return {index.styleNames[s] for s in bestIdxs}
    return None


def buildCsrIndex(
    digest: str, styleNames: list[str], eraNames: list[str], rawVec48: np.ndarray,
    nodeIds: np.ndarray, styleIdx: np.ndarray, mortonU24: np.ndarray,
    bitstringU64: np.ndarray, instFamily: np.ndarray, measureNumber: np.ndarray, noteCount: np.ndarray,
) -> CSRHotIndex:
    """Build variance-masked CSR-sorted float16 IVF index from raw [N, 48] float32 footprint matrix."""
    if len(styleNames) != len(eraNames):
        raise ValueError(f"styleNames ({len(styleNames)}) and eraNames ({len(eraNames)}) length mismatch")
    n = int(rawVec48.shape[0])
    activeMaskInt = computeActiveMaskInt(rawVec48) if n > 0 else _FULL_ACTIVE_MASK
    _, sqrtActiveW, _ = weightsFromActiveMask(activeMaskInt, _W_NORM_48)
    weighted = (rawVec48.astype(np.float32, copy=False) * sqrtActiveW[None, :]) if n > 0 else np.empty((0, _DIM_FULL), dtype=np.float32)
    kc = min(256, max(1, n // 128)) if n >= 512 else 1
    centroids, labels = _fitIvfCentroids(weighted[:, :_DIM_IVF], kc)
    order = np.argsort(labels, kind="mergesort") if n > 0 else np.empty(0, dtype=np.intp)
    counts = np.bincount(labels, minlength=kc).astype(np.int32) if n > 0 else np.zeros(kc, dtype=np.int32)
    indptr = np.zeros(kc + 1, dtype=np.int32)
    np.cumsum(counts, out=indptr[1:])
    uX = weighted[order].astype(np.float16)
    uX32 = uX.astype(np.float32)
    return CSRHotIndex(
        digest=digest, styleNames=tuple(styleNames), eraNames=tuple(eraNames), uX=uX,
        nodeIds=nodeIds[order].astype(np.int32, copy=False), styleIdx=styleIdx[order].astype(np.uint16, copy=False),
        mortonU24=mortonU24[order].astype(np.uint32, copy=False), bitstringU64=bitstringU64[order].astype(np.uint64, copy=False),
        instFamily=instFamily[order].astype(np.uint8, copy=False), measureNumber=measureNumber[order].astype(np.uint16, copy=False),
        noteCount=noteCount[order].astype(np.uint16, copy=False),
        normSqB1=np.sum(uX32[:, 0:20] ** 2, axis=1, dtype=np.float32),
        normSqB2=np.sum(uX32[:, 20:32] ** 2, axis=1, dtype=np.float32),
        normSqB3=np.sum(uX32[:, 32:48] ** 2, axis=1, dtype=np.float32),
        centroids=centroids.astype(np.float32, copy=False), indptr=indptr, activeMaskInt=activeMaskInt,
    )


def saveCsrCache(index: CSRHotIndex, cachePath: Path) -> None:
    """Persist CSRHotIndex to a checksummed binary file with JSON metadata, active dim mask, and weight hash."""
    arrays = (
        index.uX, index.nodeIds, index.styleIdx, index.mortonU24, index.bitstringU64,
        index.instFamily, index.measureNumber, index.noteCount,
        index.normSqB1, index.normSqB2, index.normSqB3, index.centroids, index.indptr,
    )
    writeCsrBinaryPayload(
        cachePath, index.digest, _WEIGHT_HASH_BYTES, index.styleNames, index.eraNames,
        index.activeMaskInt, arrays, index.nNodes, int(index.centroids.shape[0]),
    )


def loadCsrCache(cachePath: Path, expectedDigest: str, expectedTotalNodes: int) -> CSRHotIndex | None:
    """Load checksummed CSRHotIndex cache; returns None cleanly on any corruption or mismatch."""
    res = readCsrBinaryPayload(cachePath, expectedDigest, _WEIGHT_HASH_BYTES, expectedTotalNodes)
    if res is None:
        return None
    digest, styleNames, eraNames, activeMaskInt, loaded, centroids, indptr = res
    return CSRHotIndex(
        digest=digest, styleNames=styleNames, eraNames=eraNames,
        centroids=centroids, indptr=indptr, activeMaskInt=activeMaskInt, **loaded,
    )


def viterbiStyleTrajectory(obsCost: np.ndarray, trans: np.ndarray) -> tuple[np.ndarray, list[int], float, np.ndarray]:
    """Exact vectorized NumPy forward+backward min-sum Viterbi DP."""
    nBars, nStyles = obsCost.shape
    distFwd = np.empty((nBars, nStyles), dtype=np.float64)
    parent = np.full((nBars, nStyles), -1, dtype=np.int32)
    distFwd[0] = obsCost[0]
    for b in range(1, nBars):
        cand = distFwd[b - 1, :, None] + trans
        pBest = np.argmin(cand, axis=0)
        parent[b] = pBest
        distFwd[b] = cand[pBest, np.arange(nStyles)] + obsCost[b]
    bestLast = int(np.argmin(distFwd[nBars - 1]))
    pathIdx = [0] * nBars
    cur = bestLast
    for b in range(nBars - 1, -1, -1):
        pathIdx[b] = cur
        cur = int(parent[b, cur]) if b > 0 else -1
    distBwd = np.empty((nBars, nStyles), dtype=np.float64)
    distBwd[nBars - 1] = obsCost[nBars - 1]
    for b in range(nBars - 2, -1, -1):
        distBwd[b] = obsCost[b] + np.min(trans + distBwd[b + 1, None, :], axis=1)
    return distFwd, pathIdx, float(distFwd[nBars - 1, bestLast]), distBwd


__all__ = [
    "CSR_CACHE_MAGIC", "CSR_CACHE_VERSION", "CSRHotIndex", "_HEADER_STRUCT", "_unpackCsrArrays",
    "buildCsrIndex", "csrCachePathForDigest", "loadCsrCache", "resolveCsrCacheDir",
    "saveCsrCache", "selectActiveStyleShelves", "viterbiStyleTrajectory",
]
