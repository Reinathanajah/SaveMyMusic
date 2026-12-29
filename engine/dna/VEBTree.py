from __future__ import annotations

from collections.abc import Sequence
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


def nextPowerOfTwo(n: int) -> int:
    """Return smallest power-of-2 universe size U >= max(2, n)."""
    val = max(2, int(n))
    return 1 << (val - 1).bit_length()


class _VebNode:
    """Sparse recursive van Emde Boas tree over [0, U) with O(log log U) ops."""

    __slots__ = ("u", "lowerBits", "lowerMask", "minVal", "maxVal", "summary", "clusters")

    def __init__(self, universeSize: int) -> None:
        bits = (max(2, int(universeSize)) - 1).bit_length()
        self.u: int = 1 << bits
        self.lowerBits: int = bits // 2
        self.lowerMask: int = (1 << self.lowerBits) - 1
        self.minVal: int | None = None
        self.maxVal: int | None = None
        self.summary: _VebNode | None = None
        self.clusters: dict[int, _VebNode] = {}

    def _high(self, x: int) -> int:
        return x >> self.lowerBits

    def _low(self, x: int) -> int:
        return x & self.lowerMask

    def _index(self, hi: int, lo: int) -> int:
        return (hi << self.lowerBits) | lo

    def member(self, x: int) -> bool:
        if self.minVal is None or x < self.minVal or x > self.maxVal:
            return False
        if x == self.minVal or x == self.maxVal:
            return True
        if self.u <= 2:
            return False
        cl = self.clusters.get(self._high(x))
        return cl.member(self._low(x)) if cl is not None else False

    def insert(self, x: int) -> None:
        if self.minVal is None:
            self.minVal = self.maxVal = x
            return
        if x == self.minVal or x == self.maxVal:
            return
        if x < self.minVal:
            x, self.minVal = self.minVal, x
        if self.u > 2:
            hi, lo = self._high(x), self._low(x)
            cl = self.clusters.get(hi)
            if cl is None:
                upperSize = 1 << ((self.u.bit_length() - 1) - self.lowerBits)
                if self.summary is None:
                    self.summary = _VebNode(max(2, upperSize))
                self.summary.insert(hi)
                cl = _VebNode(max(2, 1 << self.lowerBits))
                self.clusters[hi] = cl
            cl.insert(lo)
        if x > self.maxVal:
            self.maxVal = x

    def successor(self, x: int) -> int | None:
        if self.minVal is None or x >= self.maxVal:
            return None
        if self.u <= 2:
            return 1 if (x == 0 and self.maxVal == 1) else None
        if x < self.minVal:
            return self.minVal
        hi, lo = self._high(x), self._low(x)
        cl = self.clusters.get(hi)
        if cl is not None and cl.maxVal is not None and lo < cl.maxVal:
            offset = cl.successor(lo)
            return self._index(hi, offset) if offset is not None else None
        if self.summary is None:
            return None
        succCluster = self.summary.successor(hi)
        if succCluster is None:
            return None
        target = self.clusters[succCluster]
        return self._index(succCluster, target.minVal) if target.minVal is not None else None

    def predecessor(self, x: int) -> int | None:
        if self.minVal is None or x <= self.minVal:
            return None
        if self.u <= 2:
            return 0 if (x == 1 and self.minVal == 0) else None
        if x > self.maxVal:
            return self.maxVal
        hi, lo = self._high(x), self._low(x)
        cl = self.clusters.get(hi)
        if cl is not None and cl.minVal is not None and lo > cl.minVal:
            offset = cl.predecessor(lo)
            return self._index(hi, offset) if offset is not None else None
        predCluster = self.summary.predecessor(hi) if self.summary is not None else None
        if predCluster is None:
            return self.minVal if x > self.minVal else None
        target = self.clusters[predCluster]
        return self._index(predCluster, target.maxVal) if target.maxVal is not None else self.minVal


class RootedVebHierarchy:
    """Rooted Bar-1 van Emde Boas section, motif-class, and reprise-bridge hierarchy."""

    def __init__(self, totalBars: int, universeSize: int | None = None) -> None:
        self.totalBars: int = max(1, int(totalBars))
        rawU = nextPowerOfTwo(self.totalBars) if universeSize is None else nextPowerOfTwo(universeSize)
        if rawU < self.totalBars:
            raise ValueError(f"universeSize ({rawU}) must be >= totalBars ({self.totalBars})")
        self.universeSize: int = rawU
        self._root = _VebNode(self.universeSize)
        self._rootsOrdered: set[int] = set()
        self.motifClasses: dict[int, tuple[int, ...]] = {}
        self.exemplarByClass: dict[int, int] = {}
        self.repriseBridges: list[tuple[int, int, int, int, float]] = []
        self.insert(1)

    def _validateBar(self, barNumber: int) -> int:
        b = int(barNumber)
        if isinstance(barNumber, bool) or b < 1 or b > self.universeSize:
            raise ValueError(f"barNumber must be in [1, {self.universeSize}], got {barNumber!r}")
        return b

    def insert(self, barNumber: int) -> None:
        b = self._validateBar(barNumber)
        self._root.insert(b - 1)
        self._rootsOrdered.add(b)

    def member(self, barNumber: int) -> bool:
        b = self._validateBar(barNumber)
        return self._root.member(b - 1)

    def successor(self, barNumber: int) -> int | None:
        b = self._validateBar(barNumber)
        res = self._root.successor(b - 1)
        return (res + 1) if res is not None else None

    def predecessor(self, barNumber: int) -> int | None:
        b = self._validateBar(barNumber)
        res = self._root.predecessor(b - 1)
        return (res + 1) if res is not None else None

    def sectionForBar(self, barNumber: int) -> int:
        b = self._validateBar(barNumber)
        if self._root.member(b - 1):
            return b
        pred = self._root.predecessor(b - 1)
        return (pred + 1) if pred is not None else 1

    def sectionSubRoots(self) -> tuple[int, ...]:
        return tuple(sorted(self._rootsOrdered))

    def registerMotifClass(self, classId: int, bars: Sequence[int], exemplarBar: int) -> None:
        cleanBars = tuple(sorted({self._validateBar(b) for b in bars}))
        if not cleanBars:
            raise ValueError("Motif class must contain at least one bar")
        self.motifClasses[int(classId)] = cleanBars
        self.exemplarByClass[int(classId)] = self._validateBar(exemplarBar)
