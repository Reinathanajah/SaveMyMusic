from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from engine.dna.BitstringCodec import (
    MASK_ALL,
    MASK_BASIS1,
    _C_BASIS1,
    _makeHyperplanes,
    computeInternalNorm,
    decodeMortonU24,
    encodeBitstringU64,
    encodeMortonU24,
    maskedHammingDistance,
)
from engine.dna.Schema import (
    BarFootprintNode,
    Basis1MelodicVector,
    Basis2OrnamentVector,
    Basis3SoundVector,
    LaplaceComplexShard,
)


def _nodeFromB1Array(arr: np.ndarray, *, pieceId: str = "p", unchecked: bool = False) -> BarFootprintNode:
    a = [float(x) for x in arr]
    kwargs = dict(
        noteDensity=a[0],
        pitchCenterNorm=a[1],
        pitchSpanNorm=a[2],
        contourUpRatio=a[3],
        contourDownRatio=a[4],
        contourRepeatRatio=a[5],
        stepwiseRatio=a[6],
        leapRatio=a[7],
        chromaticRatio=a[8],
        harmonicTension=a[9],
        syncopationRatio=a[10],
        tripletRatio=a[11],
        polyphonyRatio=a[12],
        pitchClassEntropy=a[13],
        intervalHist6=tuple(a[14:20]),
    )
    b1 = Basis1MelodicVector.model_construct(**kwargs) if unchecked else Basis1MelodicVector(**kwargs)
    b2 = Basis2OrnamentVector()
    b3 = Basis3SoundVector()
    shard = LaplaceComplexShard()
    if unchecked:
        return BarFootprintNode.model_construct(
            pieceId=pieceId,
            styleLabel="test",
            instrumentId="violin",
            measureNumber=1,
            startSec=0.0,
            endSec=2.0,
            basis1=b1,
            basis2=b2,
            basis3=b3,
            laplaceShard=shard,
            bitstringU64=0,
            mortonU24=0,
        )
    return BarFootprintNode(
        pieceId=pieceId,
        styleLabel="test",
        instrumentId="violin",
        measureNumber=1,
        startSec=0.0,
        endSec=2.0,
        noteCount=8,
        basis1=b1,
        basis2=b2,
        basis3=b3,
        laplaceShard=shard,
        bitstringU64=0,
        mortonU24=0,
    )


def test_fx152_1_import_bitstring_codec_does_not_load_librosa() -> None:
    """[FX152.1|FATAL] Importing BitstringCodec must NOT eagerly import LaplaceShard or librosa."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import engine.dna.BitstringCodec; "
            "assert 'librosa' not in sys.modules, 'librosa eagerly imported'; "
            "assert 'engine.dna.LaplaceShard' not in sys.modules, 'LaplaceShard eagerly imported'",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Eager librosa/LaplaceShard avalanche:\n{proc.stderr}"


def test_fx152_2_masked_hamming_nan_guards_and_internal_norm_weights() -> None:
    """[FX152.2|FATAL] Reject invalid masks (<0, 0, >64-bit), reject NaN/Inf across 3 funcs, validate computeInternalNorm."""
    # 1. maskedHammingDistance mask guards: mask=-1 must NOT return 64.0; mask=0 & >64-bit must raise ValueError
    for badMask in (-1, 0, (1 << 65) - 1, (1 << 128) - 1):
        with pytest.raises(ValueError):
            maskedHammingDistance(0, MASK_ALL, mask=badMask)

    # 2. NaN / Inf rejected across encodeBitstringU64, encodeMortonU24, and computeInternalNorm
    nanArr = _C_BASIS1.copy()
    nanArr[8] = float("nan")
    nanNode = _nodeFromB1Array(nanArr, unchecked=True)
    goodNode = _nodeFromB1Array(_C_BASIS1.copy())

    with pytest.raises(ValueError):
        encodeBitstringU64(nanNode.basis1, nanNode.basis2, nanNode.basis3)
    with pytest.raises(ValueError):
        encodeMortonU24(nanNode.basis1, nanNode.basis2, nanNode.basis3)
    with pytest.raises(ValueError):
        computeInternalNorm(nanNode, goodNode, basisMask=MASK_BASIS1, wSym=1.0, wComplex=0.0)

    # 3. computeInternalNorm rejects negative weights, basisMask=0, and effective totalW == 0 (opposite bars != 0.0!)
    barLow = _nodeFromB1Array(np.zeros(20, dtype=np.float64), pieceId="low")
    barHighArr = np.zeros(20, dtype=np.float64)
    barHighArr[0], barHighArr[1], barHighArr[2] = 1.0, 1.0, 1.0
    barHighArr[3], barHighArr[6], barHighArr[8], barHighArr[9], barHighArr[10] = 1.0, 1.0, 1.0, 1.0, 1.0
    barHigh = _nodeFromB1Array(barHighArr, pieceId="high")
    with pytest.raises(ValueError):
        computeInternalNorm(barLow, barHigh, basisMask=MASK_BASIS1, wSym=0.0, wComplex=0.35)
    with pytest.raises(ValueError):
        computeInternalNorm(barLow, barHigh, basisMask=0, wSym=0.65, wComplex=0.35)
    with pytest.raises(ValueError):
        computeInternalNorm(barLow, barHigh, basisMask=MASK_ALL, wSym=-0.5, wComplex=0.5)

    # 4. decodeMortonU24 rejects negative / >= 2^24 keys
    with pytest.raises(ValueError):
        decodeMortonU24(-1)
    with pytest.raises(ValueError):
        decodeMortonU24(1 << 24)


def test_fx152_3_qr_orthogonal_hyperplanes_and_origin_singularity() -> None:
    """[FX152.3|FATAL] _makeHyperplanes uses QR orthogonalization and SimHash eliminates origin/ray singularity."""
    # 1. Square/undercomplete block (nBits <= dim): strictly orthonormal rows (max |cos| < 1e-10)
    Hsq = _makeHyperplanes(seed=314159, dim=20, nBits=20)
    assert Hsq.shape == (20, 20)
    gramSq = Hsq @ Hsq.T
    offDiagSq = np.abs(gramSq - np.eye(20))
    assert float(np.max(offDiagSq)) < 1e-10, f"Primary QR block not orthogonal: max |off-diag|={float(np.max(offDiagSq))}"

    # Overcomplete (nBits > dim): first `dim` rows strictly orthogonal & overflow block strictly orthogonal
    Hov = _makeHyperplanes(seed=271828, dim=12, nBits=20)
    assert Hov.shape == (20, 12)
    offPrimary = np.abs(Hov[:12] @ Hov[:12].T - np.eye(12))
    offSecond = np.abs(Hov[12:] @ Hov[12:].T - np.eye(8))
    assert float(np.max(offPrimary)) < 1e-10 and float(np.max(offSecond)) < 1e-10

    # 2. Origin singularity fix: _C_BASIS1 + 1e-6 vs _C_BASIS1 - 1e-6 (diff=2e-6) MUST have Hamming ~ 0.0 (NOT 1.0!)
    nPlus = _nodeFromB1Array(np.clip(_C_BASIS1 + 1e-6, 0.0, 1.0))
    nMinus = _nodeFromB1Array(np.clip(_C_BASIS1 - 1e-6, 0.0, 1.0))
    uPlus = encodeBitstringU64(nPlus.basis1, nPlus.basis2, nPlus.basis3)
    uMinus = encodeBitstringU64(nMinus.basis1, nMinus.basis2, nMinus.basis3)
    hOrigin = maskedHammingDistance(uPlus, uMinus, MASK_BASIS1)
    assert hOrigin <= 0.05, f"SimHash origin singularity: diff=2e-6 produced Hamming={hOrigin:.5f} (expected <= 0.05)"

    # 3. Ray-invariance collapse fix: mild vs extreme point along same ray from _C_BASIS1 must NOT collide at Hamming=0.0
    vMild = _C_BASIS1.copy()
    vMild[8], vMild[9] = 0.151, 0.151
    vExt = _C_BASIS1.copy()
    vExt[8], vExt[9] = 0.990, 0.990
    nMild = _nodeFromB1Array(vMild)
    nExt = _nodeFromB1Array(vExt)
    hRay = maskedHammingDistance(
        encodeBitstringU64(nMild.basis1, nMild.basis2, nMild.basis3),
        encodeBitstringU64(nExt.basis1, nExt.basis2, nExt.basis3),
        MASK_BASIS1,
    )
    assert hRay >= 0.15, f"SimHash ray-invariance collapse: chrom 0.151 vs 0.990 collided at Hamming={hRay:.5f}"
