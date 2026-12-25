from __future__ import annotations

import math

import numpy as np

from engine.dna.Schema import (
    BarFootprintNode,
    Basis1MelodicVector,
    Basis2OrnamentVector,
    Basis3SoundVector,
)

# Bit-partition layout of 64-bit Locality-Preserving Bar Bitstring:
#   [ bits 63..40 : Basis 1 Melodic (24 bits) ]
#   [ bits 39..20 : Basis 2 Ornament/Effect/Mixer (20 bits) ]
#   [ bits 19..0  : Basis 3 Instrument/Sound Domain (20 bits) ]
MASK_BASIS1: int = ((1 << 24) - 1) << 40
MASK_BASIS2: int = ((1 << 20) - 1) << 20
MASK_BASIS3: int = (1 << 20) - 1
MASK_MELODY_ORNAMENT: int = MASK_BASIS1 | MASK_BASIS2
MASK_ALL: int = (1 << 64) - 1
_MORTON_U24_MAX: int = (1 << 24) - 1
# Homogeneous lifting coordinate eliminating SimHash origin singularity and ray-invariance collapse
_SIMHASH_ORIGIN_BIAS: float = 0.25


def _makeHyperplanes(seed: int, dim: int, nBits: int) -> np.ndarray:
    """Generate deterministic block-QR orthogonalized unit hyperplanes `[nBits, dim]`."""
    if int(dim) < 1 or int(nBits) < 1:
        raise ValueError(f"dim and nBits must be >= 1, got dim={dim}, nBits={nBits}")
    rng = np.random.default_rng(seed)
    blocks: list[np.ndarray] = []
    remaining = int(nBits)
    while remaining > 0:
        k = min(int(dim), remaining)
        mat = rng.standard_normal((int(dim), int(dim))).astype(np.float64)
        q, r = np.linalg.qr(mat)
        signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
        qHaar = q * signs[None, :]
        blocks.append(qHaar[:, :k].T)
        remaining -= k
    H = np.vstack(blocks)
    norms = np.linalg.norm(H, axis=1, keepdims=True) + 1e-12
    return H / norms


# Lifted QR hyperplanes in R^(dim + 1) to pair with the homogeneous `_SIMHASH_ORIGIN_BIAS` coordinate
_H_BASIS1 = _makeHyperplanes(seed=314159, dim=21, nBits=24)
_H_BASIS2 = _makeHyperplanes(seed=271828, dim=13, nBits=20)
_H_BASIS3 = _makeHyperplanes(seed=161803, dim=17, nBits=20)

# Centering offsets so sparse [0, 1] musical ratios span all sign quadrants cleanly
_C_BASIS1 = np.array(
    [0.35, 0.50, 0.30, 0.33, 0.33, 0.20, 0.50, 0.20, 0.15, 0.15, 0.15, 0.10, 0.15, 0.45] + [0.16] * 6,
    dtype=np.float64,
)
_C_BASIS2 = np.array(
    [0.55, 0.15, 0.15, 0.15, 0.20, 0.25, 0.15, 0.15, 0.10, 0.50, 0.50, 0.60],
    dtype=np.float64,
)
_C_BASIS3 = np.array(
    [0.20, 0.20, 0.20, 0.20, 0.20, 0.47, 0.48, 0.28, 0.85, 0.55, 0.40, 0.32, 0.26, 0.22, 0.19, 0.16],
    dtype=np.float64,
)
_W_BASIS3 = np.array(
    [1.0, 1.0, 1.0, 1.0, 1.0, 2.6, 2.6, 1.8] + [0.85] * 8,
    dtype=np.float64,
)


def _validateFiniteVec(vec: np.ndarray, expectedDim: int, label: str) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.shape != (expectedDim,):
        raise ValueError(f"{label} expected shape ({expectedDim},), got {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{label} contains non-finite values (NaN or Inf)")
    return arr


def _simhashBits(
    vec: np.ndarray,
    hyperplanes: np.ndarray,
    center: np.ndarray,
    weights: np.ndarray | None = None,
) -> int:
    arr = _validateFiniteVec(vec, int(center.shape[0]), "SimHash input vector")
    centered = arr - center
    if weights is not None:
        centered = centered * weights
    lifted = np.empty(int(center.shape[0]) + 1, dtype=np.float64)
    lifted[:-1] = centered
    lifted[-1] = _SIMHASH_ORIGIN_BIAS
    dots = hyperplanes @ lifted
    bits = 0
    for i, val in enumerate(dots):
        if val >= 0.0:
            bits |= 1 << i
    return bits


def encodeBitstringU64(
    b1: Basis1MelodicVector,
    b2: Basis2OrnamentVector,
    b3: Basis3SoundVector,
) -> int:
    """
    Encode the 3-basis planar bar vector into a deterministic 64-bit partitioned
    Locality-Preserving QR-SimHash bitstring supporting O(1) bitwise basis masking.
    """
    h1 = _simhashBits(b1.toArray(), _H_BASIS1, _C_BASIS1)
    h2 = _simhashBits(b2.toArray(), _H_BASIS2, _C_BASIS2)
    h3 = _simhashBits(b3.toArray(), _H_BASIS3, _C_BASIS3, _W_BASIS3)
    return (h1 << 40) | (h2 << 20) | h3


def _validateU64Mask(mask: int, name: str = "mask") -> int:
    if isinstance(mask, bool) or not isinstance(mask, int):
        raise ValueError(f"{name} must be an integer bitmask, got {type(mask).__name__}")
    if mask <= 0 or mask > MASK_ALL:
        raise ValueError(f"{name} must be in [1, 2^64 - 1], got {mask}")
    return mask


def maskedHammingDistance(aU64: int, bU64: int, mask: int = MASK_ALL) -> float:
    """Normalized Hamming distance strictly in `[0.0, 1.0]` restricted to valid unmasked 64-bit basis bits."""
    validMask = _validateU64Mask(mask, "mask")
    activeBits = validMask.bit_count()
    diff = ((int(aU64) & MASK_ALL) ^ (int(bU64) & MASK_ALL)) & validMask
    return round(diff.bit_count() / float(activeBits), 5)


def _spread8To24(x: int) -> int:
    """Spread 8 bits of `x` across every 3rd bit position of a 24-bit integer."""
    v = x & 0xFF
    out = 0
    for bit in range(8):
        if (v >> bit) & 1:
            out |= 1 << (3 * bit)
    return out


def _compact24To8(m: int) -> int:
    out = 0
    for bit in range(8):
        if (m >> (3 * bit)) & 1:
            out |= 1 << bit
    return out


def encodeMortonU24(
    b1: Basis1MelodicVector,
    b2: Basis2OrnamentVector,
    b3: Basis3SoundVector,
) -> int:
    """
    Encode 3-basis scalar coordinates onto a 24-bit 3D Morton Z-Order space-filling curve
    key in `[0, 2^24 - 1]`, rejecting any non-finite (`NaN`/`Inf`) coordinate fail-loud.
    """
    _validateFiniteVec(b1.toArray(), 20, "encodeMortonU24.basis1")
    _validateFiniteVec(b2.toArray(), 12, "encodeMortonU24.basis2")
    _validateFiniteVec(b3.toArray(), 16, "encodeMortonU24.basis3")
    s1 = float(
        np.clip(
            0.30 * b1.chromaticRatio
            + 0.25 * b1.harmonicTension
            + 0.20 * b1.noteDensity
            + 0.15 * b1.pitchSpanNorm
            + 0.10 * b1.leapRatio,
            0.0,
            1.0,
        )
    )
    s2 = float(
        np.clip(
            0.30 * b2.dynamicLevelNorm
            + 0.25 * b2.legatoRatio
            + 0.20 * (1.0 - b2.staccatoRatio)
            + 0.15 * b2.durationDutyCycle
            + 0.10 * max(b2.hasCrescendo, b2.hasDiminuendo),
            0.0,
            1.0,
        )
    )
    s3 = float(
        np.clip(
            0.45 * b3.registerNorm
            + 0.35 * b3.spectralCentroidLogNorm
            + 0.20 * b3.tailDecayNorm,
            0.0,
            1.0,
        )
    )
    q1, q2, q3 = int(round(s1 * 255.0)), int(round(s2 * 255.0)), int(round(s3 * 255.0))
    return (_spread8To24(q1) << 2) | (_spread8To24(q2) << 1) | _spread8To24(q3)


def decodeMortonU24(morton: int) -> tuple[int, int, int]:
    """Inverse of `encodeMortonU24` -> `(q1, q2, q3)` each in `0..255`."""
    if isinstance(morton, bool) or not isinstance(morton, int) or not (0 <= morton <= _MORTON_U24_MAX):
        raise ValueError(f"morton key must be an integer in [0, {_MORTON_U24_MAX}], got {morton!r}")
    return _compact24To8(morton >> 2), _compact24To8(morton >> 1), _compact24To8(morton)


# Musical harmonic-idiom saliency weights for Basis 1 (20D): emphasize chromaticRatio (idx 8) & harmonicTension (idx 9)
_W_NORM_BASIS1 = np.ones(20, dtype=np.float64)
_W_NORM_BASIS1[3:8] = 1.0 / 3.0
_W_NORM_BASIS1[8] = 8.0
_W_NORM_BASIS1[9] = 8.0
_W_NORM_BASIS1[14:20] = 1.0 / 3.0
_W_NORM_BASIS2 = np.ones(12, dtype=np.float64)
_W_NORM_BASIS3 = np.ones(16, dtype=np.float64)


def _collectMaskedBasisArrays(
    nodeA: BarFootprintNode,
    nodeB: BarFootprintNode,
    validMask: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    partsA: list[np.ndarray] = []
    partsB: list[np.ndarray] = []
    partsW: list[np.ndarray] = []
    specs = (
        (MASK_BASIS1, nodeA.basis1.toArray(), nodeB.basis1.toArray(), _W_NORM_BASIS1, 20, "basis1"),
        (MASK_BASIS2, nodeA.basis2.toArray(), nodeB.basis2.toArray(), _W_NORM_BASIS2, 12, "basis2"),
        (MASK_BASIS3, nodeA.basis3.toArray(), nodeB.basis3.toArray(), _W_NORM_BASIS3, 16, "basis3"),
    )
    for maskBit, arrA, arrB, wArr, dim, lbl in specs:
        if validMask & maskBit:
            partsA.append(_validateFiniteVec(arrA, dim, f"nodeA.{lbl}"))
            partsB.append(_validateFiniteVec(arrB, dim, f"nodeB.{lbl}"))
            partsW.append(wArr)
    if not partsA:
        raise ValueError(f"basisMask {validMask:#x} activates zero basis domains")
    return np.concatenate(partsA), np.concatenate(partsB), np.concatenate(partsW)


def computeInternalNorm(
    nodeA: BarFootprintNode,
    nodeB: BarFootprintNode,
    basisMask: int = MASK_ALL,
    wSym: float = 0.65,
    wComplex: float = 0.35,
) -> float:
    """
    Internal Norm Bridge combining masked 3-basis continuous vector distance +
    lazy-imported Laplace complex acoustic shard distance into a smooth `[0.0, 1.0]` metric.
    """
    validMask = _validateU64Mask(basisMask, "basisMask")
    if not (math.isfinite(wSym) and math.isfinite(wComplex)) or wSym < 0.0 or wComplex < 0.0:
        raise ValueError(f"wSym and wComplex must be finite and >= 0.0, got wSym={wSym}, wComplex={wComplex}")

    effWComplex = float(wComplex) if (validMask & (MASK_BASIS2 | MASK_BASIS3)) else 0.0
    totalW = float(wSym) + effWComplex
    if totalW <= 0.0:
        raise ValueError(
            f"Effective weight (wSym + effWComplex) must be > 0.0 for basisMask={validMask:#x}, "
            f"got wSym={wSym}, wComplex={wComplex}"
        )

    va, vb, vw = _collectMaskedBasisArrays(nodeA, nodeB, validMask)
    symDist = float(np.sqrt(np.sum(vw * ((va - vb) ** 2)) / max(1e-12, float(np.sum(vw)))))
    symDist = float(np.clip(symDist * 1.8, 0.0, 1.0))

    cDist = 0.0
    if effWComplex > 0.0:
        from engine.dna.LaplaceShard import complexShardDistance

        cDist = float(complexShardDistance(nodeA.laplaceShard, nodeB.laplaceShard))
        if not math.isfinite(cDist):
            raise ValueError(f"complexShardDistance returned non-finite value: {cDist!r}")

    return round(float(np.clip((float(wSym) * symDist + effWComplex * cDist) / totalW, 0.0, 1.0)), 5)
