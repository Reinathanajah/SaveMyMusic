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
