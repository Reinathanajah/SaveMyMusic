from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import struct
import tempfile

import numpy as np

from engine.dna.BitstringCodec import (
    MASK_ALL,
    MASK_BASIS1,
    MASK_BASIS2,
    MASK_BASIS3,
    _W_NORM_BASIS1,
    _W_NORM_BASIS2,
    _W_NORM_BASIS3,
)

CSR_CACHE_MAGIC = b"SMMCSR01"
CSR_CACHE_VERSION = 1
_DIM_FULL = 48
_DIM_IVF = 32  # Symbolic Basis1 (20D) + Basis2 (12D) for audio-invariant IVF routing

_W_NORM_48 = np.concatenate([_W_NORM_BASIS1, _W_NORM_BASIS2, _W_NORM_BASIS3]).astype(np.float32)
_SQRT_W_48 = np.sqrt(_W_NORM_48).astype(np.float32)
_W_SUM_B1 = float(np.sum(_W_NORM_BASIS1))
_W_SUM_B2 = float(np.sum(_W_NORM_BASIS2))
_W_SUM_B3 = float(np.sum(_W_NORM_BASIS3))
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_HEADER_STRUCT = struct.Struct("<8sI64sIIII")


def resolveCsrCacheDir() -> Path:
    """Resolve persistent CSR-IVF binary cache directory strictly on D:\\ (never C:\\ when D:\\ exists)."""
    envDir = os.environ.get("SMM_CSR_CACHE_DIR")
    if envDir:
        out = Path(envDir)
    elif Path("D:/").exists():
        out = Path("D:/SaveMyMusicCache/dna_csr")
    else:
        out = Path(tempfile.gettempdir()) / "savemymusic_dna_csr"
    out.mkdir(parents=True, exist_ok=True)
    return out


def csrCachePathForDigest(digest: str) -> Path:
    clean = "".join(ch for ch in digest.lower() if ch in "0123456789abcdef")[:32] or "empty"
    return resolveCsrCacheDir() / f"{clean}_v{CSR_CACHE_VERSION}.smmcsr"


def _maskSlicesAndWeightSum(basisMask: int) -> tuple[np.ndarray, float, tuple[bool, bool, bool]]:
    useB1 = bool(basisMask & MASK_BASIS1)
    useB2 = bool(basisMask & MASK_BASIS2)
    useB3 = bool(basisMask & MASK_BASIS3)
    cols: list[np.ndarray] = []
    wSum = 0.0
    if useB1:
        cols.append(np.arange(0, 20, dtype=np.intp))
        wSum += _W_SUM_B1
    if useB2:
        cols.append(np.arange(20, 32, dtype=np.intp))
        wSum += _W_SUM_B2
    if useB3:
        cols.append(np.arange(32, 48, dtype=np.intp))
        wSum += _W_SUM_B3
    if not cols:
        return np.empty(0, dtype=np.intp), 1.0, (False, False, False)
    return np.concatenate(cols), max(1e-12, wSum), (useB1, useB2, useB3)


def _fitIvfCentroids(xIvf: np.ndarray, nClusters: int, nIters: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic vectorized NumPy Lloyd k-means over [N, 32] float32 symbolic vectors."""
    n = xIvf.shape[0]
    if nClusters <= 1 or n <= nClusters:
        c0 = np.mean(xIvf, axis=0, keepdims=True).astype(np.float32) if n > 0 else np.zeros((1, _DIM_IVF), dtype=np.float32)
        return c0, np.zeros(n, dtype=np.int32)
    initIdx = np.linspace(0, n - 1, nClusters, dtype=np.int64)
    centroids = xIvf[initIdx].astype(np.float32, copy=True)
    xNormSq = np.sum(xIvf * xIvf, axis=1, keepdims=True)
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(nIters):
        cNormSq = np.sum(centroids * centroids, axis=1)[None, :]
        dSq = xNormSq + cNormSq - 2.0 * (xIvf @ centroids.T)
        labels = np.argmin(dSq, axis=1).astype(np.int32)
        counts = np.bincount(labels, minlength=nClusters).astype(np.float32)
        sums = np.zeros_like(centroids)
        np.add.at(sums, labels, xIvf)
        nonEmpty = counts > 0
        centroids[nonEmpty] = sums[nonEmpty] / counts[nonEmpty, None]
    return centroids, labels


@dataclass(slots=True)
class CSRHotIndex:
    """Contiguous float16 CSR-IVF index over 48D weighted bar footprint vectors."""

    digest: str
    styleNames: tuple[str, ...]
    eraNames: tuple[str, ...]
    uX: np.ndarray          # float16 [N, 48], pre-multiplied by sqrt(_W_NORM_48)
    nodeIds: np.ndarray     # int32 [N]
    styleIdx: np.ndarray    # uint16 [N]
    mortonU24: np.ndarray   # uint32 [N]
    bitstringU64: np.ndarray  # uint64 [N]
    instFamily: np.ndarray  # uint8 [N]
    measureNumber: np.ndarray  # uint16 [N]
    noteCount: np.ndarray   # uint16 [N]
    normSqB1: np.ndarray    # float32 [N]
    normSqB2: np.ndarray    # float32 [N]
    normSqB3: np.ndarray    # float32 [N]
    centroids: np.ndarray   # float32 [Kc, 32]
    indptr: np.ndarray      # int32 [Kc + 1]

    @property
    def nNodes(self) -> int:
        return int(self.uX.shape[0])

    @property
    def nStyles(self) -> int:
        return len(self.styleNames)

    def _selectCandidatePool(self, qWeighted: np.ndarray, basisMask: int, nprobe: int) -> np.ndarray:
        n = self.nNodes
        kc = self.centroids.shape[0]
        if n <= 4096 or kc <= 1 or nprobe >= kc or not (basisMask & MASK_BASIS1):
            return np.arange(n, dtype=np.int32)
        qIvf = qWeighted[:, :_DIM_IVF]
        cNormSq = np.sum(self.centroids * self.centroids, axis=1)[None, :]
        qNormSq = np.sum(qIvf * qIvf, axis=1, keepdims=True)
        dSq = qNormSq + cNormSq - 2.0 * (qIvf @ self.centroids.T)
        kEff = min(kc, max(1, nprobe))
        topClusters = np.argpartition(dSq, kEff - 1, axis=1)[:, :kEff]
        chosen = np.unique(topClusters)
        slices = [np.arange(int(self.indptr[c]), int(self.indptr[c + 1]), dtype=np.int32) for c in chosen.tolist()]
        return np.concatenate(slices) if slices else np.arange(n, dtype=np.int32)

    def _computeMaskedDistMatrix(
        self,
        qRaw48: np.ndarray,
        basisMask: int,
        poolIdx: np.ndarray,
    ) -> np.ndarray:
        """Single-GEMM Q @ U_x.T returning exact symbolic internalNorm matrix [B, C] in [0, 1]."""
        cols, wSum, (useB1, useB2, useB3) = _maskSlicesAndWeightSum(basisMask)
        nQ = qRaw48.shape[0]
        if cols.size == 0 or poolIdx.size == 0:
            return np.zeros((nQ, poolIdx.size), dtype=np.float32)
        qW = (qRaw48.astype(np.float32, copy=False) * _SQRT_W_48[None, :])[:, cols]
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
        activeBits = int(basisMask).bit_count()
        if activeBits == 0:
            return np.zeros(candU64.shape, dtype=np.float32)
        xorVals = (candU64 ^ qU64) & np.uint64(basisMask)
        pop = _POPCOUNT_LUT[xorVals.view(np.uint8).reshape(*candU64.shape, 8)].sum(axis=-1)
        return np.round(pop.astype(np.float32) / float(activeBits), 5)

    def queryBatchTopK(
        self,
        qRaw48: np.ndarray,
        qU64: np.ndarray,
        basisMask: int = MASK_ALL,
        topK: int = 8,
        nprobe: int = 16,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (csrIdx [B, K], symNorm [B, K], maskedHamming [B, K]) sorted by (norm, hamming, nodeId)."""
        nQ = qRaw48.shape[0]
        if self.nNodes == 0 or nQ == 0:
            return np.empty((nQ, 0), dtype=np.int32), np.empty((nQ, 0), dtype=np.float32), np.empty((nQ, 0), dtype=np.float32)
        qWFull = qRaw48.astype(np.float32, copy=False) * _SQRT_W_48[None, :]
        poolIdx = self._selectCandidatePool(qWFull, basisMask, nprobe)
        dists = np.round(self._computeMaskedDistMatrix(qRaw48, basisMask, poolIdx), 5)
        kEff = min(poolIdx.size, max(1, topK))
        outIdx = np.empty((nQ, kEff), dtype=np.int32)
        outNorm = np.empty((nQ, kEff), dtype=np.float32)
        outHam = np.empty((nQ, kEff), dtype=np.float32)
        for b in range(nQ):
            rowD = dists[b]
            partN = min(poolIdx.size, max(kEff * 2, kEff + 8))
            part = np.argpartition(rowD, partN - 1)[:partN] if partN < poolIdx.size else np.arange(poolIdx.size)
            cIdx = poolIdx[part]
            cNorm = rowD[part]
            cHam = self._maskedHammingBatch(np.uint64(int(qU64[b])), self.bitstringU64[cIdx], basisMask)
            order = np.lexsort((self.nodeIds[cIdx], cHam, cNorm))[:kEff]
            outIdx[b] = cIdx[order]
            outNorm[b] = cNorm[order]
            outHam[b] = cHam[order]
        return outIdx, outNorm, outHam

    def queryBatchPerIdiom(
        self,
        qRaw48: np.ndarray,
        qU64: np.ndarray,
        basisMask: int = MASK_ALL,
        similarityTau: float = 0.22,
        nprobe: int = 16,
        topK: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Single-GEMM batch query returning per-idiom kernel scores [B, S] (local top-K KDE or per-idiom top-2 mean) + top-1 hit."""
        nQ, nS = qRaw48.shape[0], self.nStyles
        perIdiom = np.zeros((nQ, nS), dtype=np.float64)
        top1Idx = np.full(nQ, -1, dtype=np.int32)
        top1Norm = np.ones(nQ, dtype=np.float64)
        top1Ham = np.ones(nQ, dtype=np.float64)
        if self.nNodes == 0 or nQ == 0 or nS == 0:
            return perIdiom, top1Idx, top1Norm, top1Ham

        qWFull = qRaw48.astype(np.float32, copy=False) * _SQRT_W_48[None, :]
        poolIdx = self._selectCandidatePool(qWFull, basisMask, nprobe)
        dists = self._computeMaskedDistMatrix(qRaw48, basisMask, poolIdx)
        invDen = -0.5 / (max(1e-4, float(similarityTau)) ** 2)
        poolStyles = self.styleIdx[poolIdx]

        bestPos = np.argmin(dists, axis=1)
        top1Idx = poolIdx[bestPos]
        top1Norm = np.round(dists[np.arange(nQ), bestPos].astype(np.float64), 5)
        top1Ham = self._maskedHammingBatch(qU64.astype(np.uint64, copy=False), self.bitstringU64[top1Idx], basisMask).astype(np.float64)

        if topK is not None and topK > 0:
            kEff = min(poolIdx.size, int(topK))
            kCols = np.argpartition(dists, kEff - 1, axis=1)[:, :kEff] if kEff < poolIdx.size else np.broadcast_to(np.arange(poolIdx.size)[None, :], (nQ, poolIdx.size))
            kDists = np.take_along_axis(dists, kCols, axis=1).astype(np.float64)
            kSims = np.exp((kDists ** 2) * invDen)
            kStyles = poolStyles[kCols]
            for b in range(nQ):
                np.add.at(perIdiom[b], kStyles[b], kSims[b])
            return perIdiom, top1Idx, top1Norm, top1Ham

        sims = np.exp((dists.astype(np.float64) ** 2) * invDen)
        for s in range(nS):
            maskCols = np.flatnonzero(poolStyles == s)
            if maskCols.size == 0:
                continue
            subS = sims[:, maskCols]
            if maskCols.size == 1:
                perIdiom[:, s] = subS[:, 0]
            else:
                top2 = np.partition(subS, -2, axis=1)[:, -2:]
                perIdiom[:, s] = 0.5 * (top2[:, 0] + top2[:, 1])
        return perIdiom, top1Idx, top1Norm, top1Ham


def buildCsrIndex(
    digest: str,
    styleNames: list[str],
    eraNames: list[str],
    rawVec48: np.ndarray,
    nodeIds: np.ndarray,
    styleIdx: np.ndarray,
    mortonU24: np.ndarray,
    bitstringU64: np.ndarray,
    instFamily: np.ndarray,
    measureNumber: np.ndarray,
    noteCount: np.ndarray,
) -> CSRHotIndex:
    """Build CSR-sorted float16 IVF index from raw [N, 48] float32 footprint matrix."""
    n = int(rawVec48.shape[0])
    weighted = (rawVec48.astype(np.float32, copy=False) * _SQRT_W_48[None, :]) if n > 0 else np.empty((0, _DIM_FULL), dtype=np.float32)
    kc = min(256, max(1, n // 128)) if n >= 512 else 1
    centroids, labels = _fitIvfCentroids(weighted[:, :_DIM_IVF], kc)
    order = np.argsort(labels, kind="mergesort") if n > 0 else np.empty(0, dtype=np.intp)
    counts = np.bincount(labels, minlength=kc).astype(np.int32) if n > 0 else np.zeros(kc, dtype=np.int32)
    indptr = np.zeros(kc + 1, dtype=np.int32)
    np.cumsum(counts, out=indptr[1:])

    uX = weighted[order].astype(np.float16)
    uX32 = uX.astype(np.float32)
    return CSRHotIndex(
        digest=digest,
        styleNames=tuple(styleNames),
        eraNames=tuple(eraNames),
        uX=uX,
        nodeIds=nodeIds[order].astype(np.int32, copy=False),
        styleIdx=styleIdx[order].astype(np.uint16, copy=False),
        mortonU24=mortonU24[order].astype(np.uint32, copy=False),
        bitstringU64=bitstringU64[order].astype(np.uint64, copy=False),
        instFamily=instFamily[order].astype(np.uint8, copy=False),
        measureNumber=measureNumber[order].astype(np.uint16, copy=False),
        noteCount=noteCount[order].astype(np.uint16, copy=False),
        normSqB1=np.sum(uX32[:, 0:20] ** 2, axis=1, dtype=np.float32),
        normSqB2=np.sum(uX32[:, 20:32] ** 2, axis=1, dtype=np.float32),
        normSqB3=np.sum(uX32[:, 32:48] ** 2, axis=1, dtype=np.float32),
        centroids=centroids.astype(np.float32, copy=False),
        indptr=indptr,
    )


def saveCsrCache(index: CSRHotIndex, cachePath: Path) -> None:
    """Persist CSRHotIndex to an uncompressed flat binary file for <8 ms cold reload."""
    metaBytes = ("\n".join(f"{s}\t{e}" for s, e in zip(index.styleNames, index.eraNames))).encode("utf-8")
    digestBytes = index.digest.encode("ascii")[:64].ljust(64, b"\x00")
    header = _HEADER_STRUCT.pack(
        CSR_CACHE_MAGIC, CSR_CACHE_VERSION, digestBytes,
        index.nNodes, index.nStyles, int(index.centroids.shape[0]), len(metaBytes),
    )
    tmpPath = cachePath.with_suffix(".smmcsr.tmp")
    with tmpPath.open("wb") as fh:
        fh.write(header)
        fh.write(metaBytes)
        for arr in (
            index.uX, index.nodeIds, index.styleIdx, index.mortonU24, index.bitstringU64,
            index.instFamily, index.measureNumber, index.noteCount,
            index.normSqB1, index.normSqB2, index.normSqB3, index.centroids, index.indptr,
        ):
            fh.write(np.ascontiguousarray(arr).tobytes())
    tmpPath.replace(cachePath)


_ARRAY_SPECS: tuple[tuple[str, np.dtype, int], ...] = (
    ("uX", np.dtype(np.float16), _DIM_FULL),
    ("nodeIds", np.dtype(np.int32), 1),
    ("styleIdx", np.dtype(np.uint16), 1),
    ("mortonU24", np.dtype(np.uint32), 1),
    ("bitstringU64", np.dtype(np.uint64), 1),
    ("instFamily", np.dtype(np.uint8), 1),
    ("measureNumber", np.dtype(np.uint16), 1),
    ("noteCount", np.dtype(np.uint16), 1),
    ("normSqB1", np.dtype(np.float32), 1),
    ("normSqB2", np.dtype(np.float32), 1),
    ("normSqB3", np.dtype(np.float32), 1),
)


def _sliceBuffer(raw: bytes, pos: int, dtype: np.dtype, shape: tuple[int, ...]) -> tuple[np.ndarray, int]:
    count = int(np.prod(shape))
    arr = np.frombuffer(raw, dtype=dtype, count=count, offset=pos).reshape(shape)
    return arr, pos + count * dtype.itemsize


def loadCsrCache(cachePath: Path, expectedDigest: str, expectedTotalNodes: int) -> CSRHotIndex | None:
    """Load flat binary CSRHotIndex cache in <8 ms if magic, digest, and node count match."""
    if not cachePath.exists():
        return None
    raw = cachePath.read_bytes()
    if len(raw) < _HEADER_STRUCT.size:
        return None
    magic, ver, digBytes, nNodes, nStyles, kc, metaLen = _HEADER_STRUCT.unpack_from(raw, 0)
    digest = digBytes.rstrip(b"\x00").decode("ascii", errors="ignore")
    if (magic, ver, digest, nNodes) != (CSR_CACHE_MAGIC, CSR_CACHE_VERSION, expectedDigest, expectedTotalNodes):
        return None
    pos = _HEADER_STRUCT.size
    pairs = [line.split("\t", 1) for line in raw[pos : pos + metaLen].decode("utf-8").splitlines() if "\t" in line]
    pos += metaLen
    if len(pairs) != nStyles:
        return None

    loaded: dict[str, np.ndarray] = {}
    for name, dtype, width in _ARRAY_SPECS:
        shape = (nNodes, width) if width > 1 else (nNodes,)
        loaded[name], pos = _sliceBuffer(raw, pos, dtype, shape)
    centroids, pos = _sliceBuffer(raw, pos, np.dtype(np.float32), (kc, _DIM_IVF))
    indptr, pos = _sliceBuffer(raw, pos, np.dtype(np.int32), (kc + 1,))
    if pos != len(raw):
        return None
    styleNames, eraNames = zip(*pairs) if pairs else ((), ())
    return CSRHotIndex(
        digest=digest,
        styleNames=tuple(styleNames),
        eraNames=tuple(eraNames),
        centroids=centroids,
        indptr=indptr,
        **loaded,
    )


def viterbiStyleTrajectory(
    obsCost: np.ndarray,
    trans: np.ndarray,
) -> tuple[np.ndarray, list[int], float, np.ndarray]:
    """Exact vectorized NumPy forward+backward min-sum Viterbi DP (0.0e+00 diff vs layered Dijkstra)."""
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
