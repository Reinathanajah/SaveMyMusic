from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from engine.dna.BitstringCodec import MASK_ALL, MASK_BASIS1
from engine.dna.CSRIndex import (
    _fitIvfCentroids,
    buildCsrIndex,
    loadCsrCache,
    saveCsrCache,
)


def _makeIndex(
    rawVec48: np.ndarray,
    styleIdx: np.ndarray,
    *,
    styleNames: list[str] | None = None,
    eraNames: list[str] | None = None,
    bitstringU64: np.ndarray | None = None,
    digest: str = "a" * 64,
):
    n = rawVec48.shape[0]
    sNames = styleNames if styleNames is not None else ["bach", "chopin", "extended_modern"]
    eNames = eraNames if eraNames is not None else ["baroque", "romantic_lyric", "modern_extended"]
    u64 = bitstringU64 if bitstringU64 is not None else np.arange(n, dtype=np.uint64)
    return buildCsrIndex(
        digest=digest,
        styleNames=sNames,
        eraNames=eNames,
        rawVec48=rawVec48.astype(np.float32),
        nodeIds=np.arange(1, n + 1, dtype=np.int32),
        styleIdx=styleIdx.astype(np.uint16),
        mortonU24=np.arange(n, dtype=np.uint32),
        bitstringU64=u64.astype(np.uint64),
        instFamily=np.zeros(n, dtype=np.uint8),
        measureNumber=np.ones(n, dtype=np.uint16),
        noteCount=np.full(n, 8, dtype=np.uint16),
    )


def test_fx156_1_empty_cluster_fallback_batch_determinism_labels_sync_and_nan_ivf() -> None:
    """[FX156.1 / F-01, F-03, F-04] Empty clusters don't crash/0-hit, batch queries are 100% deterministic, labels sync & NaN rejected."""
    rng = np.random.default_rng(120)

    # (a) Dead-centroid / empty-cluster trap (4800 repeated bars @ 0.8 + 200 varied bars @ 0.2)
    rawRep = np.empty((5000, 48), dtype=np.float32)
    rawRep[:4800] = 0.8
    rawRep[4800:] = 0.2 + rng.uniform(-0.02, 0.02, size=(200, 48)).astype(np.float32)
    sIdxRep = np.zeros(5000, dtype=np.uint16)
    sIdxRep[4800:] = 1
    idxRep = _makeIndex(rawRep, sIdxRep)

    qLow = np.full((1, 48), 0.2, dtype=np.float32)
    qU64 = np.zeros(1, dtype=np.uint64)
    for nprobe in (1, 4):
        per, top1, norm1, ham1 = idxRep.queryBatchPerIdiom(qLow, qU64, basisMask=MASK_ALL, nprobe=nprobe)
        assert top1[0] >= 0 and norm1[0] < 0.15 and float(np.max(per[0])) > 0.0
        cIdx, cNorm, cHam = idxRep.queryBatchTopK(qLow, qU64, basisMask=MASK_ALL, topK=8, nprobe=nprobe)
        assert cIdx.shape == (1, 8) and cNorm.shape == (1, 8) and cHam.shape == (1, 8)

    # (b) Batch-size determinism: Q[0:1] MUST match row 0 of Q[0:10] identically
    rawDet = rng.uniform(0.0, 1.0, size=(5120, 48)).astype(np.float32)
    sIdxDet = (np.arange(5120) % 3).astype(np.uint16)
    idxDet = _makeIndex(rawDet, sIdxDet)
    qBatch = rng.uniform(0.0, 1.0, size=(10, 48)).astype(np.float32)
    qU64Batch = rng.integers(0, 1 << 32, size=10, dtype=np.uint64)

    kIdx1, kNorm1, kHam1 = idxDet.queryBatchTopK(qBatch[:1], qU64Batch[:1], basisMask=MASK_ALL, topK=5, nprobe=4)
    kIdxB, kNormB, kHamB = idxDet.queryBatchTopK(qBatch, qU64Batch, basisMask=MASK_ALL, topK=5, nprobe=4)
    assert np.array_equal(kIdx1[0], kIdxB[0]), f"Batch non-determinism in TopK: {kIdx1[0]} vs {kIdxB[0]}"
    assert np.array_equal(kNorm1[0], kNormB[0]) and np.array_equal(kHam1[0], kHamB[0])

    p1, t1, n1, h1 = idxDet.queryBatchPerIdiom(qBatch[:1], qU64Batch[:1], basisMask=MASK_ALL, nprobe=4, topK=16)
    pB, tB, nB, hB = idxDet.queryBatchPerIdiom(qBatch, qU64Batch, basisMask=MASK_ALL, nprobe=4, topK=16)
    assert np.allclose(p1[0], pB[0], atol=0.0) and t1[0] == tB[0] and n1[0] == nB[0] and h1[0] == hB[0]

    # (c) _fitIvfCentroids final label re-assignment (0% wrong bucket) + NaN/Inf rejection
    xIvf = rng.uniform(0.0, 1.0, size=(5000, 32)).astype(np.float32)
    centroids, labels = _fitIvfCentroids(xIvf, nClusters=39, nIters=5)
    dSq = np.sum((xIvf[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    bestLabels = np.argmin(dSq, axis=1)
    mismatches = int(np.sum(labels != bestLabels))
    assert mismatches == 0, f"Stale labels after final centroid update: {mismatches}/5000 mismatched"

    xNan = xIvf[:200].copy()
    xNan[50, 0] = float("nan")
    with pytest.raises(ValueError):
        _fitIvfCentroids(xNan, nClusters=8)

    xInf = xIvf[:200].copy()
    xInf[10, 3] = float("inf")
    with pytest.raises(ValueError):
        _fitIvfCentroids(xInf, nClusters=8)


def test_fx156_2_mask_basis1_ivf_routing_uniform_tiebreak_and_param_validation() -> None:
    """[FX156.2 / F-02, F-06, F-07] MASK_BASIS1 routing accuracy, uniform tie-break, and strict basisMask/topK guards."""
    rng = np.random.default_rng(77)

    # (a) MASK_BASIS1 routing: exact B1 match with opposing B2 must NOT be starved by 32D IVF
    n = 5120
    raw = np.zeros((n, 48), dtype=np.float32)
    sIdx = np.zeros(n, dtype=np.uint16)
    raw[:2550, :20] = rng.uniform(0.0, 0.35, size=(2550, 20))
    raw[:2550, 20:32] = 0.0
    sIdx[:2550] = 0  # bach
    raw[2550:5100, :20] = rng.uniform(0.65, 1.0, size=(2550, 20))
    raw[2550:5100, 20:32] = 0.0
    sIdx[2550:5100] = 1  # chopin
    # Rare style 'extended_modern' has EXACT Basis1 == 0.50, but Basis2 == 1.0 (opposing query's Basis2 == 0.0!)
    raw[5100:, :20] = 0.50
    raw[5100:, 20:32] = 1.0
    sIdx[5100:] = 2
    idxB1 = _makeIndex(raw, sIdx)

    qB1 = np.zeros((1, 48), dtype=np.float32)
    qB1[0, :20] = 0.50
    qU64 = np.zeros(1, dtype=np.uint64)
    per, top1, norm1, _ = idxB1.queryBatchPerIdiom(qB1, qU64, basisMask=MASK_BASIS1, nprobe=4)
    assert norm1[0] < 0.01, f"MASK_BASIS1 missed exact B1 match: top1Norm={norm1[0]}"
    assert idxB1.styleNames[int(idxB1.styleIdx[top1[0]])] == "extended_modern"
    assert per[0, 2] > 0.90, f"Rare style starved under MASK_BASIS1: perIdiom={per[0]}"

    # (b) Tie-break parity between queryBatchTopK and queryBatchPerIdiom (no argpartition truncation!)
    rawTie = np.full((50, 48), 0.5, dtype=np.float32)
    sTie = np.zeros(50, dtype=np.uint16)
    u64Tie = np.full(50, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    u64Tie[49] = np.uint64(0)  # nodeId=50 has Hamming=0.0 while all 49 others have Hamming=1.0
    idxTie = _makeIndex(rawTie, sTie, bitstringU64=u64Tie)

    qTie = np.full((1, 48), 0.5, dtype=np.float32)
    kIdx, _, kHam = idxTie.queryBatchTopK(qTie, np.zeros(1, dtype=np.uint64), basisMask=MASK_ALL, topK=1)
    assert int(idxTie.nodeIds[kIdx[0, 0]]) == 50 and float(kHam[0, 0]) == 0.0

    _, pTop1, _, pHam1 = idxTie.queryBatchPerIdiom(qTie, np.zeros(1, dtype=np.uint64), basisMask=MASK_ALL)
    assert int(idxTie.nodeIds[pTop1[0]]) == 50 and float(pHam1[0]) == 0.0

    # (c) Strict validation of basisMask (<=0 / -1) and topK (<=0)
    for badMask in (0, -1, 1 << 65):
        with pytest.raises(ValueError):
            idxTie.queryBatchTopK(qTie, np.zeros(1, dtype=np.uint64), basisMask=badMask, topK=1)
        with pytest.raises(ValueError):
            idxTie.queryBatchPerIdiom(qTie, np.zeros(1, dtype=np.uint64), basisMask=badMask)

    for badK in (0, -2):
        with pytest.raises(ValueError):
            idxTie.queryBatchTopK(qTie, np.zeros(1, dtype=np.uint64), basisMask=MASK_ALL, topK=badK)
        with pytest.raises(ValueError):
            idxTie.queryBatchPerIdiom(qTie, np.zeros(1, dtype=np.uint64), basisMask=MASK_ALL, topK=badK)


def test_fx156_3_smmcsr_sha256_weight_hash_json_escape_and_corrupt_return_none(tmp_path: Path) -> None:
    """[FX156.3 / F-05] .smmcsr SHA-256 payload + weight-hash verification, safe JSON metadata, and graceful None on corruption."""
    rng = np.random.default_rng(99)
    raw = rng.uniform(0.0, 1.0, size=(64, 48)).astype(np.float32)
    sIdx = (np.arange(64) % 2).astype(np.uint16)
    styles = ["my\tstyle", "line\nbreak"]
    eras = ["era\t1", "era\n2"]
    idx = _makeIndex(raw, sIdx, styleNames=styles, eraNames=eras, digest="b" * 64)

    cp = tmp_path / "subdir" / "safe.smmcsr"
    saveCsrCache(idx, cp)
    loaded = loadCsrCache(cp, "b" * 64, 64)
    assert loaded is not None
    assert list(loaded.styleNames) == styles
    assert list(loaded.eraNames) == eras
    assert loaded.bitstringU64.ctypes.data % 8 == 0

    rawBytes = cp.read_bytes()

    # (1) 1-byte bit-flip in payload MUST be rejected by SHA-256 checksum -> return None
    flipped = bytearray(rawBytes)
    flipped[-20] ^= 0xFF
    pFlip = tmp_path / "flipped.smmcsr"
    pFlip.write_bytes(bytes(flipped))
    assert loadCsrCache(pFlip, "b" * 64, 64) is None, "Payload bit-flip slipped past loadCsrCache!"

    # (2) Truncated cache file MUST return None (NOT crash ValueError!)
    pTrunc = tmp_path / "trunc.smmcsr"
    pTrunc.write_bytes(rawBytes[:-10])
    assert loadCsrCache(pTrunc, "b" * 64, 64) is None

    # (3) Corrupt UTF-8 / JSON metadata bytes MUST return None (NOT crash UnicodeDecodeError!)
    badMeta = bytearray(rawBytes)
    for pos in range(min(len(badMeta), 260)):
        if badMeta[pos : pos + 2] == b"my":
            badMeta[pos : pos + 2] = b"\xff\xfe"
            break
    pUtf = tmp_path / "bad_utf.smmcsr"
    pUtf.write_bytes(bytes(badMeta))
    assert loadCsrCache(pUtf, "b" * 64, 64) is None

    # (4) Weight-hash mismatch in header MUST invalidate cache -> return None
    badWeight = bytearray(rawBytes)
    badWeight[76] ^= 0xFF  # offset 8+4+64 = 76 -> 16-byte _WEIGHT_HASH_BYTES
    pW = tmp_path / "bad_weight.smmcsr"
    pW.write_bytes(bytes(badWeight))
    assert loadCsrCache(pW, "b" * 64, 64) is None


def test_rf2b4_26_27_batch_independent_topk_nan_guard_kde_tiebreak_and_zero_styles(tmp_path: Path) -> None:
    """[RF2B4-26|27] Independent batch kEff on sparse IVF cluster, NaN fail-loud, KDE tie-break parity, & nStyles==0 guard."""
    from engine.dna.CSRIndex import _HEADER_STRUCT, _unpackCsrArrays

    rng = np.random.default_rng(2026)
    n = 5000
    raw = np.zeros((n, 48), dtype=np.float32)
    raw[:4998] = rng.uniform(0.0, 0.25, size=(4998, 48)).astype(np.float32)
    raw[4998:] = 0.98
    sIdx = np.zeros(n, dtype=np.uint16)
    sIdx[4998:] = 1
    idx = _makeIndex(raw, sIdx)

    qDense = np.full((1, 48), 0.12, dtype=np.float32)
    qSparse = np.full((1, 48), 0.98, dtype=np.float32)
    qBoth = np.vstack([qDense, qSparse])
    uBoth = np.zeros(2, dtype=np.uint64)

    soloIdx, _, _ = idx.queryBatchTopK(qDense, uBoth[:1], basisMask=MASK_ALL, topK=8, nprobe=1)
    batchIdx, _, _ = idx.queryBatchTopK(qBoth, uBoth, basisMask=MASK_ALL, topK=8, nprobe=1)
    assert soloIdx.shape == (1, 8) and batchIdx.shape == (2, 8), f"Sparse peer truncated batch kEff: {batchIdx.shape}"
    assert np.array_equal(soloIdx[0], batchIdx[0]), "Row 0 TopK differed when paired with sparse query!"

    qNan = qDense.copy()
    qNan[0, 3] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        idx.queryBatchTopK(qNan, uBoth[:1], basisMask=MASK_ALL, topK=4)
    with pytest.raises(ValueError, match="finite"):
        idx.queryBatchPerIdiom(qNan, uBoth[:1], basisMask=MASK_ALL, topK=4)

    rawTie = np.full((60, 48), 0.5, dtype=np.float32)
    sTie = np.zeros(60, dtype=np.uint16)
    sTie[59] = 1
    uTie = np.full(60, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    uTie[59] = np.uint64(0)
    idxTie = _makeIndex(rawTie, sTie, bitstringU64=uTie)
    perTie, top1Tie, _, _ = idxTie.queryBatchPerIdiom(
        np.full((1, 48), 0.5, dtype=np.float32), np.zeros(1, dtype=np.uint64), basisMask=MASK_ALL, topK=1,
    )
    assert int(idxTie.styleIdx[top1Tie[0]]) == 1
    assert perTie[0, 1] > 0.0 and perTie[0, 0] == 0.0, f"KDE topK=1 disagreed with top1 tie-break: {perTie[0]}"

    cp = tmp_path / "zero_styles.smmcsr"
    saveCsrCache(idxTie, cp)
    rawCache = cp.read_bytes()
    _, _, _, _, _, nNodes, _, kc, metaLen = _HEADER_STRUCT.unpack_from(rawCache, 0)
    assert _unpackCsrArrays(rawCache, _HEADER_STRUCT.size + metaLen, nNodes, 0, kc) is None

