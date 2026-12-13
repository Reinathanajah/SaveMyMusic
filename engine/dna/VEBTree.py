from __future__ import annotations

import struct
import zlib

import numpy as np

from engine.dna.Schema import (
    BarFootprintNode,
    Basis1MelodicVector,
    Basis2OrnamentVector,
    Basis3SoundVector,
    LaplaceComplexShard,
)

_PACKED_FLOAT_COUNT = 75
_PACKED_STRUCT = struct.Struct(f"<{_PACKED_FLOAT_COUNT}f")


class SparseVEBTree:
    """
    Lazy/Sparse Van Emde Boas integer universe tree over U = 2^bits (default U = 2^24).
    Supports O(log log U) insert, membership, exact predecessor, and exact successor
    without eagerly allocating empty clusters.
    """

    __slots__ = ("bits", "lowBits", "highBits", "lowMask", "min", "max", "mask", "summary", "clusters")

    def __init__(self, bits: int = 24) -> None:
        if bits < 1 or bits > 30:
            raise ValueError(f"SparseVEBTree bits must be in [1, 30], got {bits}")
        self.bits = bits
        self.lowBits = bits // 2
        self.highBits = bits - self.lowBits
        self.lowMask = (1 << self.lowBits) - 1
        self.min: int | None = None
        self.max: int | None = None
        self.mask: int = 0
        self.summary: SparseVEBTree | None = None
        self.clusters: dict[int, SparseVEBTree] | None = None

    def _checkKey(self, x: int) -> None:
        if x < 0 or x >= (1 << self.bits):
            raise ValueError(f"Key {x} out of vEB universe [0, {(1 << self.bits) - 1}]")

    def _insertBase4(self, x: int) -> None:
        self.mask |= 1 << x
        if self.min is None:
            self.min = self.max = x
            return
        self.min = min(self.min, x)
        self.max = x if self.max is None else max(self.max, x)

    def insert(self, x: int) -> None:
        self._checkKey(x)
        if self.bits <= 4:
            self._insertBase4(x)
            return
        if self.min is None:
            self.min = self.max = x
            return
        if x == self.min or x == self.max:
            return
        if x < self.min:
            x, self.min = self.min, x
        h, l = x >> self.lowBits, x & self.lowMask
        if self.clusters is None:
            self.clusters = {}
        cluster = self.clusters.get(h)
        if cluster is None:
            cluster = SparseVEBTree(self.lowBits)
            self.clusters[h] = cluster
            if self.summary is None:
                self.summary = SparseVEBTree(self.highBits)
            self.summary.insert(h)
        cluster.insert(l)
        if self.max is None or x > self.max:
            self.max = x

    def member(self, x: int) -> bool:
        if x < 0 or x >= (1 << self.bits) or self.min is None:
            return False
        if self.bits <= 4:
            return bool((self.mask >> x) & 1)
        if x == self.min or x == self.max:
            return True
        if x < self.min or (self.max is not None and x > self.max) or self.clusters is None:
            return False
        cluster = self.clusters.get(x >> self.lowBits)
        return False if cluster is None else cluster.member(x & self.lowMask)

    def _successorRecursive(self, x: int) -> int | None:
        h, l = x >> self.lowBits, x & self.lowMask
        cluster = self.clusters.get(h) if self.clusters is not None else None
        if cluster is not None and cluster.max is not None and l < cluster.max:
            offset = cluster.successor(l)
            return ((h << self.lowBits) | offset) if offset is not None else None
        succC = self.summary.successor(h) if self.summary is not None else None
        if succC is None or self.clusters is None:
            return None
        offset = self.clusters[succC].min
        return ((succC << self.lowBits) | offset) if offset is not None else None

    def successor(self, x: int) -> int | None:
        if self.min is None or self.max is None or x >= self.max:
            return None
        if x < self.min:
            return self.min
        if self.bits <= 4:
            above = self.mask >> (x + 1)
            return None if above == 0 else (x + 1 + (above & -above).bit_length() - 1)
        return self._successorRecursive(x)

    def _predecessorRecursive(self, x: int) -> int | None:
        h, l = x >> self.lowBits, x & self.lowMask
        cluster = self.clusters.get(h) if self.clusters is not None else None
        if cluster is not None and cluster.min is not None and l > cluster.min:
            offset = cluster.predecessor(l)
            return ((h << self.lowBits) | offset) if offset is not None else None
        predC = self.summary.predecessor(h) if self.summary is not None else None
        if predC is None or self.clusters is None:
            return self.min
        offset = self.clusters[predC].max
        return self.min if offset is None else ((predC << self.lowBits) | offset)

    def predecessor(self, x: int) -> int | None:
        if self.min is None or self.max is None or x <= self.min:
            return None
        if x > self.max:
            return self.max
        if self.bits <= 4:
            below = self.mask & ((1 << x) - 1)
            return None if below == 0 else (below.bit_length() - 1)
        return self._predecessorRecursive(x)

    def kNearestKeys(self, queryKey: int, k: int) -> list[int]:
        """Retrieve up to `k` distinct keys closest in integer distance to `query_key`."""
        if k <= 0 or self.min is None:
            return []
        q = max(0, min((1 << self.bits) - 1, int(queryKey)))
        out: list[int] = [q] if self.member(q) else []
        left, right = self.predecessor(q), self.successor(q)
        while len(out) < k and (left is not None or right is not None):
            pickLeft = right is None or (left is not None and (q - left) <= (right - q))
            if pickLeft and left is not None:
                out.append(left)
                left = self.predecessor(left)
            elif right is not None:
                out.append(right)
                right = self.successor(right)
        return out


def packNodeBlob(node: BarFootprintNode) -> bytes:
    """Serialize a BarFootprintNode's 48D planar vector + 27D Laplace shard into compressed binary."""
    vec48 = node.planarVector48().astype(np.float32)
    sh = node.laplaceShard
    vals = [
        *vec48.tolist(), *sh.magnitudes, *sh.dampingSigmas, *sh.freqModDomega,
        sh.onsetSharpness, sh.meanDampingSigma, sh.meanVibratoCents,
    ]
    return zlib.compress(_PACKED_STRUCT.pack(*vals), level=6)


def unpackNodeBlob(
    blob: bytes,
    styleLabel: str,
    measureNumber: int,
    noteCount: int,
    mortonU24: int,
    bitstringU64: int,
    instrumentFamily: int,
) -> BarFootprintNode:
    """Reconstruct a verified BarFootprintNode from its compiled blackbox binary blob."""
    vals = _PACKED_STRUCT.unpack(zlib.decompress(blob))
    b1 = Basis1MelodicVector(
        noteDensity=float(vals[0]), pitchCenterNorm=float(vals[1]), pitchSpanNorm=float(vals[2]),
        contourUpRatio=float(vals[3]), contourDownRatio=float(vals[4]), contourRepeatRatio=float(vals[5]),
        stepwiseRatio=float(vals[6]), leapRatio=float(vals[7]), chromaticRatio=float(vals[8]),
        harmonicTension=float(vals[9]), syncopationRatio=float(vals[10]), tripletRatio=float(vals[11]),
        polyphonyRatio=float(vals[12]), pitchClassEntropy=float(vals[13]), intervalHist6=[float(v) for v in vals[14:20]],
    )
    b2 = Basis2OrnamentVector(
        dynamicLevelNorm=float(vals[20]), dynamicVariance=float(vals[21]), hasCrescendo=float(vals[22]),
        hasDiminuendo=float(vals[23]), staccatoRatio=float(vals[24]), legatoRatio=float(vals[25]),
        tenutoRatio=float(vals[26]), accentRatio=float(vals[27]), appoggiaturaRatio=float(vals[28]),
        tempoCurveNorm=float(vals[29]), mixerGainNorm=float(vals[30]), durationDutyCycle=float(vals[31]),
    )
    b3 = Basis3SoundVector(
        familyOnehot5=[float(v) for v in vals[32:37]], registerNorm=float(vals[37]),
        spectralCentroidLogNorm=float(vals[38]), tailDecayNorm=float(vals[39]), harmonicProfile8=[float(v) for v in vals[40:48]],
    )
    shard = LaplaceComplexShard(
        magnitudes=[float(v) for v in vals[48:56]], dampingSigmas=[float(v) for v in vals[56:64]],
        freqModDomega=[float(v) for v in vals[64:72]], onsetSharpness=float(vals[72]),
        meanDampingSigma=float(vals[73]), meanVibratoCents=float(vals[74]),
    )
    famNames = ("strings", "woodwinds", "brass", "percussion", "keyboard")
    famTag = famNames[instrumentFamily] if 0 <= instrumentFamily < len(famNames) else "strings"
    return BarFootprintNode(
        pieceId="blackbox", styleLabel=styleLabel, measureNumber=max(1, int(measureNumber)),
        instrumentId=f"{famTag}_exemplar", startSec=0.0, endSec=1.0, noteCount=max(0, int(noteCount)),
        basis1=b1, basis2=b2, basis3=b3, laplaceShard=shard, bitstringU64=bitstringU64, mortonU24=mortonU24,
    )
