from __future__ import annotations

import numpy as np

from engine.dna.LaplaceShard import complexShardDistance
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

# Deterministic orthogonal-like SimHash projection hyperplanes (invariant across all distributions!)
def _makeHyperplanes(seed: int, dim: int, nBits: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    H = rng.standard_normal((nBits, dim)).astype(np.float64)
    norms = np.linalg.norm(H, axis=1, keepdims=True) + 1e-12
    return H / norms


_H_BASIS1 = _makeHyperplanes(seed=314159, dim=20, nBits=24)
_H_BASIS2 = _makeHyperplanes(seed=271828, dim=12, nBits=20)
_H_BASIS3 = _makeHyperplanes(seed=161803, dim=16, nBits=20)

# Centering offsets so sparse [0, 1] musical ratios span all sign quadrants cleanly
_C_BASIS1 = np.array(
    [0.35, 0.50, 0.30, 0.33, 0.33, 0.20, 0.50, 0.20, 0.15, 0.15, 0.15, 0.10, 0.15, 0.45]
    + [0.16] * 6,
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
# Balanced semantic block scaling for Basis 3 so family (5D), register+centroid+decay (3D),
# and H1..H8 overtone fingerprint (8D) contribute equally to the 20-bit sound domain hash.
_W_BASIS3 = np.array(
    [1.0, 1.0, 1.0, 1.0, 1.0, 2.6, 2.6, 1.8] + [0.85] * 8,
    dtype=np.float64,
)


def _simhashBits(
    vec: np.ndarray,
    hyperplanes: np.ndarray,
    center: np.ndarray,
    weights: np.ndarray | None = None,
) -> int:
    centered = vec.astype(np.float64) - center
    if weights is not None:
        centered = centered * weights
    dots = hyperplanes @ centered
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
    Locality-Preserving SimHash bitstring supporting O(1) bitwise basis masking.
    """
    h1 = _simhashBits(b1.toArray(), _H_BASIS1, _C_BASIS1)
    h2 = _simhashBits(b2.toArray(), _H_BASIS2, _C_BASIS2)
    h3 = _simhashBits(b3.toArray(), _H_BASIS3, _C_BASIS3, _W_BASIS3)
    return (h1 << 40) | (h2 << 20) | h3


def maskedHammingDistance(aU64: int, bU64: int, mask: int = MASK_ALL) -> float:
    """Normalized Hamming distance in [0.0, 1.0] restricted strictly to unmasked basis bits."""
    activeBits = mask.bit_count()
    if activeBits == 0:
        return 0.0
    diff = (aU64 ^ bU64) & mask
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
    key in [0, 2^24 - 1], preserving 3D spatial locality inside a Van Emde Boas integer universe.
    """
    # Principal continuous summary per basis in [0, 1] -> quantized 8-bit [0, 255]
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
    q1 = int(round(s1 * 255.0))
    q2 = int(round(s2 * 255.0))
    q3 = int(round(s3 * 255.0))
    return (_spread8To24(q1) << 2) | (_spread8To24(q2) << 1) | _spread8To24(q3)


def decodeMortonU24(morton: int) -> tuple[int, int, int]:
    """Inverse of `encode_morton_u24` -> (q1, q2, q3) each in 0..255."""
    q1 = _compact24To8(morton >> 2)
    q2 = _compact24To8(morton >> 1)
    q3 = _compact24To8(morton)
    return q1, q2, q3


# Musical harmonic-idiom saliency weights for Basis 1 (20D): emphasize chromatic_ratio (idx 8)
# and harmonic_tension (idx 9) so diatonic Baroque bars never outrank polychordal modern bars
# purely due to shared concert-hall reverberation or register proximity.
_W_NORM_BASIS1 = np.ones(20, dtype=np.float64)
_W_NORM_BASIS1[8] = 8.0
_W_NORM_BASIS1[9] = 8.0
_W_NORM_BASIS2 = np.ones(12, dtype=np.float64)
_W_NORM_BASIS3 = np.ones(16, dtype=np.float64)


def computeInternalNorm(
    nodeA: BarFootprintNode,
    nodeB: BarFootprintNode,
    basisMask: int = MASK_ALL,
    wSym: float = 0.65,
    wComplex: float = 0.35,
) -> float:
    """
    Internal Norm Bridge combining masked 3-basis continuous vector distance +
    Laplace complex acoustic shard distance ||z_a - z_b||_C into a smooth [0.0, 1.0] metric.
    """
    partsA: list[np.ndarray] = []
    partsB: list[np.ndarray] = []
    partsW: list[np.ndarray] = []
    if basisMask & MASK_BASIS1:
        partsA.append(nodeA.basis1.toArray())
        partsB.append(nodeB.basis1.toArray())
        partsW.append(_W_NORM_BASIS1)
    if basisMask & MASK_BASIS2:
        partsA.append(nodeA.basis2.toArray())
        partsB.append(nodeB.basis2.toArray())
        partsW.append(_W_NORM_BASIS2)
    if basisMask & MASK_BASIS3:
        partsA.append(nodeA.basis3.toArray())
        partsB.append(nodeB.basis3.toArray())
        partsW.append(_W_NORM_BASIS3)

    if partsA:
        va = np.concatenate(partsA).astype(np.float64)
        vb = np.concatenate(partsB).astype(np.float64)
        vw = np.concatenate(partsW).astype(np.float64)
        # Weighted RMS feature distance normalized to [0, 1]
        symDist = float(np.sqrt(np.sum(vw * ((va - vb) ** 2)) / max(1e-12, float(np.sum(vw)))))
        symDist = float(np.clip(symDist * 1.8, 0.0, 1.0))
    else:
        symDist = 0.0

    # Laplace complex poles encode articulation damping (Basis 2) and overtone timbre (Basis 3).
    # When a caller masks strictly to Basis 1 (pure melodic/harmonic structure), exclude complex shard.
    effWComplex = wComplex if (basisMask & (MASK_BASIS2 | MASK_BASIS3)) else 0.0
    cDist = complexShardDistance(nodeA.laplaceShard, nodeB.laplaceShard) if effWComplex > 0.0 else 0.0
    totalW = max(1e-9, wSym + effWComplex)
    return round(float(np.clip((wSym * symDist + effWComplex * cDist) / totalW, 0.0, 1.0)), 5)
