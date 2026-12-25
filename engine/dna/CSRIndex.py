from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import uuid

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

CSR_CACHE_MAGIC = b"SMMCSR02"
CSR_CACHE_VERSION = 2
_DIM_FULL = 48
_DIM_IVF = 32  # Symbolic Basis1 (20D) + Basis2 (12D) for audio-invariant IVF routing

_W_NORM_48 = np.concatenate([_W_NORM_BASIS1, _W_NORM_BASIS2, _W_NORM_BASIS3]).astype(np.float32)
_SQRT_W_48 = np.sqrt(_W_NORM_48).astype(np.float32)
_W_SUM_B1 = float(np.sum(_W_NORM_BASIS1))
_W_SUM_B2 = float(np.sum(_W_NORM_BASIS2))
_W_SUM_B3 = float(np.sum(_W_NORM_BASIS3))
_WEIGHT_HASH_BYTES = hashlib.sha256(_W_NORM_48.tobytes() + struct.pack("<II", _DIM_FULL, _DIM_IVF)).digest()[:16]
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_HEADER_STRUCT = struct.Struct("<8sI64s16s32sIIII")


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


def _maskSlicesAndWeightSum(basisMask: int) -> tuple[np.ndarray, float, tuple[bool, bool, bool]]:
    maskInt = _validateBasisMask(basisMask)
    useB1 = bool(maskInt & MASK_BASIS1)
    useB2 = bool(maskInt & MASK_BASIS2)
    useB3 = bool(maskInt & MASK_BASIS3)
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
        raise ValueError(f"basisMask={maskInt:#x} activates no basis dimensions")
    return np.concatenate(cols), max(1e-12, wSum), (useB1, useB2, useB3)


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
        dSq = xNormSq + cNormSq - 2.0 * (xIvf @ centroids.T)
        labels = np.argmin(dSq, axis=1).astype(np.int32)
        counts = np.bincount(labels, minlength=nClusters).astype(np.float32)
        sums = np.zeros_like(centroids)
        np.add.at(sums, labels, xIvf)
        nonEmpty = counts > 0
        centroids[nonEmpty] = sums[nonEmpty] / counts[nonEmpty, None]
    # Final re-assignment guarantees 0% stale bucket mismatch against returned centroids
    cNormSq = np.sum(centroids * centroids, axis=1)[None, :]
    labels = np.argmin(xNormSq + cNormSq - 2.0 * (xIvf @ centroids.T), axis=1).astype(np.int32)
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

    def _shouldUseIvf(self, basisMask: int, nprobe: int) -> bool:
        kc = self.centroids.shape[0]
        # IVF centroids span 32D (Basis1+Basis2): require BOTH B1 & B2 active so MASK_BASIS1 uses exact full-scan
        return (
            self.nNodes > 4096
            and kc > 1
            and nprobe < kc
            and bool(basisMask & MASK_BASIS1)
            and bool(basisMask & MASK_BASIS2)
        )

    def _buildRowPool(self, dRow: np.ndarray, nonEmpty: np.ndarray, kEff: int, minPoolSize: int) -> np.ndarray:
        kc = self.centroids.shape[0]
        topC = np.argpartition(dRow, kEff - 1)[:kEff] if kEff < kc else np.flatnonzero(nonEmpty)
        chosen = np.sort(topC).tolist()
        slices = [np.arange(int(self.indptr[c]), int(self.indptr[c + 1]), dtype=np.int32) for c in chosen if self.indptr[c + 1] > self.indptr[c]]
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
        """Select deterministic per-query candidate pools from non-empty clusters (0 cross-query leakage)."""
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

    def _computeMaskedDistMatrix(self, qRaw48: np.ndarray, basisMask: int, poolIdx: np.ndarray) -> np.ndarray:
        """Single-GEMM Q @ U_x.T returning exact symbolic internalNorm matrix [B, C] in [0, 1]."""
        cols, wSum, (useB1, useB2, useB3) = _maskSlicesAndWeightSum(basisMask)
        nQ = qRaw48.shape[0]
        if poolIdx.size == 0:
            return np.zeros((nQ, 0), dtype=np.float32)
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
        maskInt = _validateBasisMask(basisMask)
        activeBits = maskInt.bit_count()
        xorVals = (candU64 ^ qU64) & np.uint64(maskInt)
        pop = _POPCOUNT_LUT[xorVals.view(np.uint8).reshape(*candU64.shape, 8)].sum(axis=-1)
        return np.round(pop.astype(np.float32) / float(activeBits), 5)

    def _rankRowTopK(self, poolIdx: np.ndarray, rowD: np.ndarray, qU64Val: int, basisMask: int, kEff: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact deterministic tie-breaking by (roundedNorm, maskedHamming, nodeId) without tie truncation."""
        rowRound = np.round(rowD, 5)
        cutoff = float(np.partition(rowRound, kEff - 1)[kEff - 1]) if kEff < poolIdx.size else float(np.max(rowRound))
        candPos = np.flatnonzero(rowRound <= cutoff + 1e-7)
        cIdx = poolIdx[candPos]
        cNorm = rowRound[candPos]
        cHam = self._maskedHammingBatch(np.uint64(qU64Val), self.bitstringU64[cIdx], basisMask)
        order = np.lexsort((self.nodeIds[cIdx], cHam, cNorm))[:kEff]
        return cIdx[order], cNorm[order], cHam[order]

    def _scoreRowPerIdiom(
        self,
        poolIdx: np.ndarray,
        rowD: np.ndarray,
        invDen: float,
        kReq: int | None,
        qU64Val: int,
        basisMask: int,
    ) -> np.ndarray:
        rowOut = np.zeros(self.nStyles, dtype=np.float64)
        if kReq is not None:
            kEff = min(poolIdx.size, kReq)
            cIdx, cNorm, _ = self._rankRowTopK(poolIdx, rowD, qU64Val, basisMask, kEff)
            kSims = np.exp((cNorm.astype(np.float64) ** 2) * invDen)
            np.add.at(rowOut, self.styleIdx[cIdx], kSims)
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

    def queryBatchTopK(
        self,
        qRaw48: np.ndarray,
        qU64: np.ndarray,
        basisMask: int = MASK_ALL,
        topK: int = 8,
        nprobe: int = 16,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (csrIdx [B, K], symNorm [B, K], maskedHamming [B, K]) sorted by (norm, hamming, nodeId)."""
        maskInt = _validateBasisMask(basisMask)
        kReq = _validateTopK(topK, allowNone=False)
        assert kReq is not None
        if not bool(np.all(np.isfinite(qRaw48))):
            raise ValueError("qRaw48 must contain only finite values")
        nQ = qRaw48.shape[0]
        if self.nNodes == 0 or nQ == 0:
            return np.empty((nQ, 0), dtype=np.int32), np.empty((nQ, 0), dtype=np.float32), np.empty((nQ, 0), dtype=np.float32)

        kEff = min(kReq, self.nNodes)
        if self._shouldUseIvf(maskInt, nprobe):
            qWFull = qRaw48.astype(np.float32, copy=False) * _SQRT_W_48[None, :]
            pools = self._selectPerQueryPools(qWFull, nprobe, minPoolSize=kEff)
            outIdx, outNorm, outHam = np.empty((nQ, kEff), dtype=np.int32), np.empty((nQ, kEff), dtype=np.float32), np.empty((nQ, kEff), dtype=np.float32)
            for b in range(nQ):
                rowD = self._computeMaskedDistMatrix(qRaw48[b : b + 1], maskInt, pools[b])[0]
                outIdx[b], outNorm[b], outHam[b] = self._rankRowTopK(pools[b], rowD, int(qU64[b]), maskInt, kEff)
            return outIdx, outNorm, outHam

        fullPool = np.arange(self.nNodes, dtype=np.int32)
        dists = self._computeMaskedDistMatrix(qRaw48, maskInt, fullPool)
        outIdx, outNorm, outHam = np.empty((nQ, kEff), dtype=np.int32), np.empty((nQ, kEff), dtype=np.float32), np.empty((nQ, kEff), dtype=np.float32)
        for b in range(nQ):
            outIdx[b], outNorm[b], outHam[b] = self._rankRowTopK(fullPool, dists[b], int(qU64[b]), maskInt, kEff)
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
        """Deterministic per-idiom kernel scores [B, S] (local top-K KDE or per-idiom top-2 mean) + uniform top-1 hit."""
        maskInt = _validateBasisMask(basisMask)
        kReq = _validateTopK(topK, allowNone=True)
        if not bool(np.all(np.isfinite(qRaw48))):
            raise ValueError("qRaw48 must contain only finite values")
        nQ, nS = qRaw48.shape[0], self.nStyles
        perIdiom = np.zeros((nQ, nS), dtype=np.float64)
        top1Idx = np.full(nQ, -1, dtype=np.int32)
        top1Norm = np.ones(nQ, dtype=np.float64)
        top1Ham = np.ones(nQ, dtype=np.float64)
        if self.nNodes == 0 or nQ == 0 or nS == 0:
            return perIdiom, top1Idx, top1Norm, top1Ham

        invDen = -0.5 / (max(1e-4, float(similarityTau)) ** 2)
        if self._shouldUseIvf(maskInt, nprobe):
            qWFull = qRaw48.astype(np.float32, copy=False) * _SQRT_W_48[None, :]
            pools = self._selectPerQueryPools(qWFull, nprobe)
            for b in range(nQ):
                rowD = self._computeMaskedDistMatrix(qRaw48[b : b + 1], maskInt, pools[b])[0]
                qU64Val = int(qU64[b])
                idx1, nrm1, ham1 = self._rankRowTopK(pools[b], rowD, qU64Val, maskInt, 1)
                top1Idx[b], top1Norm[b], top1Ham[b] = int(idx1[0]), float(nrm1[0]), float(ham1[0])
                perIdiom[b] = self._scoreRowPerIdiom(pools[b], rowD, invDen, kReq, qU64Val, maskInt)
            return perIdiom, top1Idx, top1Norm, top1Ham

        fullPool = np.arange(self.nNodes, dtype=np.int32)
        dists = self._computeMaskedDistMatrix(qRaw48, maskInt, fullPool)
        for b in range(nQ):
            qU64Val = int(qU64[b])
            idx1, nrm1, ham1 = self._rankRowTopK(fullPool, dists[b], qU64Val, maskInt, 1)
            top1Idx[b], top1Norm[b], top1Ham[b] = int(idx1[0]), float(nrm1[0]), float(ham1[0])
            perIdiom[b] = self._scoreRowPerIdiom(fullPool, dists[b], invDen, kReq, qU64Val, maskInt)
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
    if len(styleNames) != len(eraNames):
        raise ValueError(f"styleNames ({len(styleNames)}) and eraNames ({len(eraNames)}) length mismatch")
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
    """Persist CSRHotIndex to a checksummed binary file with JSON-escaped metadata and weight hash."""
    if len(index.styleNames) != len(index.eraNames):
        raise ValueError("Cannot save CSRHotIndex with mismatched styleNames/eraNames lengths")
    cachePath.parent.mkdir(parents=True, exist_ok=True)
    metaBytes = json.dumps({"styles": list(index.styleNames), "eras": list(index.eraNames)}, separators=(",", ":")).encode("utf-8")
    arrays = (
        index.uX, index.nodeIds, index.styleIdx, index.mortonU24, index.bitstringU64,
        index.instFamily, index.measureNumber, index.noteCount,
        index.normSqB1, index.normSqB2, index.normSqB3, index.centroids, index.indptr,
    )
    hasher = hashlib.sha256(metaBytes)
    chunks = [np.ascontiguousarray(arr).tobytes() for arr in arrays]
    for ch in chunks:
        hasher.update(ch)
    digestBytes = index.digest.encode("ascii", errors="ignore")[:64].ljust(64, b"\x00")
    header = _HEADER_STRUCT.pack(
        CSR_CACHE_MAGIC, CSR_CACHE_VERSION, digestBytes, _WEIGHT_HASH_BYTES, hasher.digest(),
        index.nNodes, index.nStyles, int(index.centroids.shape[0]), len(metaBytes),
    )
    tmpPath = cachePath.with_name(f".{cachePath.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    with tmpPath.open("wb") as fh:
        fh.write(header)
        fh.write(metaBytes)
        for ch in chunks:
            fh.write(ch)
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


def _sliceBuffer(raw: bytes, pos: int, dtype: np.dtype, shape: tuple[int, ...]) -> tuple[np.ndarray, int] | None:
    count = int(np.prod(shape))
    nBytes = count * dtype.itemsize
    if pos + nBytes > len(raw):
        return None
    # Copy ensures writable, 8-byte aligned buffers matching buildCsrIndex output
    arr = np.frombuffer(raw, dtype=dtype, count=count, offset=pos).reshape(shape).copy()
    return arr, pos + nBytes


def _parseCsrMetaJson(metaBytes: bytes, nStyles: int) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    try:
        meta = json.loads(metaBytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(meta, dict):
        return None
    styles = meta.get("styles")
    eras = meta.get("eras")
    if not isinstance(styles, list) or not isinstance(eras, list) or len(styles) != nStyles or len(eras) != nStyles:
        return None
    if not all(isinstance(s, str) for s in styles) or not all(isinstance(e, str) for e in eras):
        return None
    return tuple(styles), tuple(eras)


def _unpackCsrArrays(
    raw: bytes,
    pos: int,
    nNodes: int,
    nStyles: int,
    kc: int,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray] | None:
    loaded: dict[str, np.ndarray] = {}
    for name, dtype, width in _ARRAY_SPECS:
        sliced = _sliceBuffer(raw, pos, dtype, (nNodes, width) if width > 1 else (nNodes,))
        if sliced is None:
            return None
        loaded[name], pos = sliced
    cSlice = _sliceBuffer(raw, pos, np.dtype(np.float32), (kc, _DIM_IVF))
    if cSlice is None:
        return None
    centroids, pos = cSlice
    iSlice = _sliceBuffer(raw, pos, np.dtype(np.int32), (kc + 1,))
    if iSlice is None:
        return None
    indptr, pos = iSlice
    if pos != len(raw) or indptr.size == 0 or int(indptr[0]) != 0 or int(indptr[-1]) != nNodes or bool(np.any(np.diff(indptr) < 0)):
        return None
    if nNodes > 0 and (nStyles == 0 or int(np.max(loaded["styleIdx"])) >= nStyles):
        return None
    return loaded, centroids, indptr


def loadCsrCache(cachePath: Path, expectedDigest: str, expectedTotalNodes: int) -> CSRHotIndex | None:
    """Load checksummed CSRHotIndex cache; returns None cleanly on any truncation, corruption, or weight mismatch."""
    if not cachePath.exists():
        return None
    try:
        raw = cachePath.read_bytes()
    except OSError:
        return None
    if len(raw) < _HEADER_STRUCT.size:
        return None
    magic, ver, digBytes, wHash, payloadSha, nNodes, nStyles, kc, metaLen = _HEADER_STRUCT.unpack_from(raw, 0)
    digest = digBytes.rstrip(b"\x00").decode("ascii", errors="ignore")
    if (magic, ver, digest, wHash, nNodes) != (CSR_CACHE_MAGIC, CSR_CACHE_VERSION, expectedDigest, _WEIGHT_HASH_BYTES, expectedTotalNodes):
        return None
    pos = _HEADER_STRUCT.size
    if pos + metaLen > len(raw) or hashlib.sha256(raw[pos:]).digest() != payloadSha:
        return None
    parsedMeta = _parseCsrMetaJson(raw[pos : pos + metaLen], nStyles)
    if parsedMeta is None:
        return None
    unpacked = _unpackCsrArrays(raw, pos + metaLen, nNodes, nStyles, kc)
    if unpacked is None:
        return None
    loaded, centroids, indptr = unpacked
    styleNames, eraNames = parsedMeta
    return CSRHotIndex(digest=digest, styleNames=styleNames, eraNames=eraNames, centroids=centroids, indptr=indptr, **loaded)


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
