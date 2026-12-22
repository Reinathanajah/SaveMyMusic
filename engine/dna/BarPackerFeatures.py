from __future__ import annotations

import math

import numpy as np

from engine.dna.Schema import (
    Basis1MelodicVector,
    Basis2OrnamentVector,
    Basis3SoundVector,
)
from engine.Schema import (
    DeTailRecord,
    HairpinEvent,
    InstrumentSpec,
    NoteEvent,
    TempoCurveEvent,
)

_DYN_TO_NORM: dict[str, float] = {
    "pp": 0.0,
    "p": 0.2,
    "mp": 0.4,
    "mf": 0.6,
    "f": 0.8,
    "ff": 1.0,
}

_FAMILY_INDEX: dict[str, int] = {
    "strings": 0,
    "woodwinds": 1,
    "brass": 2,
    "percussion": 3,
    "keyboard": 4,
}

_FAMILY_HARMONIC_ROLLOFF: dict[str, float] = {
    "strings": 0.80,
    "woodwinds": 1.05,
    "brass": 0.65,
    "percussion": 1.20,
    "keyboard": 0.90,
}

_MAJOR_SCALE_PCS = {0, 2, 4, 5, 7, 9, 11}
_MINOR_SCALE_PCS = {0, 2, 3, 5, 7, 8, 10, 11}  # includes harmonic leading tone


def _diatonicPcsForKey(keyFifths: int, keyMode: str) -> set[int]:
    if keyMode == "minor":
        tonicPc = (9 + 7 * keyFifths) % 12
        base = _MINOR_SCALE_PCS
    else:
        tonicPc = (7 * keyFifths) % 12
        base = _MAJOR_SCALE_PCS
    return {(tonicPc + p) % 12 for p in base}


def _intervalHistBucket(ad: int) -> int:
    if ad == 0:
        return 0
    if ad <= 2:
        return 1
    if ad <= 4:
        return 2
    if ad <= 6:
        return 3
    return 4 if ad == 7 else 5


def _computeContourAndIntervals(
    seq: list[NoteEvent],
) -> tuple[float, float, float, float, float, list[float]]:
    v1 = [x for x in seq if x.voice == 1] or seq
    nTrans = max(0, len(v1) - 1)
    if nTrans == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, [0.0] * 6

    up = down = rep = stepwise = leap = 0
    hist = [0] * 6
    for i in range(nTrans):
        d = v1[i + 1].midiPitch - v1[i].midiPitch
        ad = abs(d)
        if d > 0:
            up += 1
        elif d < 0:
            down += 1
        else:
            rep += 1
        if 1 <= ad <= 2:
            stepwise += 1
        elif ad >= 5:
            leap += 1
        hist[_intervalHistBucket(ad)] += 1

    return (
        up / nTrans,
        down / nTrans,
        rep / nTrans,
        stepwise / nTrans,
        leap / nTrans,
        [round(c / nTrans, 6) for c in hist],
    )


def _computeHarmonicTension(seq: list[NoteEvent], allBarNotes: list[NoteEvent]) -> float:
    """Vectorized vertical dissonance ratio (m2/tritone/M7 = 1.0, M2/m7 = 0.45) over simultaneous overlaps > 40 ms."""
    nA, nB = len(seq), len(allBarNotes)
    if nA == 0 or nB == 0:
        return 0.0
    pA = np.fromiter((x.midiPitch for x in seq), dtype=np.int16, count=nA)[:, None]
    pB = np.fromiter((x.midiPitch for x in allBarNotes), dtype=np.int16, count=nB)[None, :]
    onA = np.fromiter((x.onsetSec for x in seq), dtype=np.float64, count=nA)[:, None]
    onB = np.fromiter((x.onsetSec for x in allBarNotes), dtype=np.float64, count=nB)[None, :]
    offA = np.fromiter((x.offsetSec for x in seq), dtype=np.float64, count=nA)[:, None]
    offB = np.fromiter((x.offsetSec for x in allBarNotes), dtype=np.float64, count=nB)[None, :]

    overlap = (np.minimum(offA, offB) - np.maximum(onA, onB)) > 0.04
    instA = np.array([x.instrumentId for x in seq], dtype=object)[:, None]
    instB = np.array([x.instrumentId for x in allBarNotes], dtype=object)[None, :]
    sameNote = (instA == instB) & (pA == pB)
    valid = overlap & (~sameNote)
    pairCount = int(np.count_nonzero(valid))
    if pairCount == 0:
        return 0.0
    ic = np.abs(pA - pB) % 12
    hard = valid & ((ic == 1) | (ic == 6) | (ic == 11))
    soft = valid & ((ic == 2) | (ic == 10))
    tensionHits = float(np.count_nonzero(hard)) + 0.45 * float(np.count_nonzero(soft))
    return min(1.0, tensionHits / float(pairCount))


def _computeSyncopationRatio(seq: list[NoteEvent], barStart: float, secPerBeat: float) -> float:
    spb = max(1e-4, secPerBeat)
    offBeat = 0
    for x in seq:
        relBeat = max(0.0, (x.onsetSec - barStart) / spb)
        if abs(relBeat - round(relBeat)) >= 0.18:
            offBeat += 1
    return offBeat / float(len(seq))


def _computePitchClassEntropy(pitches: list[int]) -> float:
    pcCounts = np.zeros(12, dtype=np.float64)
    for p in pitches:
        pcCounts[p % 12] += 1.0
    probs = pcCounts[pcCounts > 0] / float(len(pitches))
    return float(-np.sum(probs * np.log2(probs)) / math.log2(12.0))


def computeLogNoteDensity(noteCount: int, beatsPerBar: float) -> float:
    """Log-scaled note density in [0, 1] preserving separation above 4 notes/beat (up to 12+ notes/beat)."""
    notesPerBeat = float(max(0, noteCount)) / max(0.5, float(beatsPerBar))
    return min(1.0, math.log1p(notesPerBeat) / math.log1p(12.0))


def computeOnsetClusterPolyphony(seq: list[NoteEvent], clusterWindowSec: float = 0.035) -> float:
    """True polyphony ratio combining multi-voice fraction (>=2 distinct voices) and onset-cluster chords."""
    n = len(seq)
    if n == 0:
        return 0.0
    voices = {x.voice for x in seq}
    minV = min(voices)
    voicePoly = (sum(1 for x in seq if x.voice > minV) / float(n)) if len(voices) >= 2 else 0.0
    weightedChordNotes = 0.0
    clusterStart = seq[0].onsetSec
    clusterSize = 1
    for x in seq[1:]:
        if (x.onsetSec - clusterStart) <= clusterWindowSec:
            clusterSize += 1
        else:
            if clusterSize >= 2:
                weightedChordNotes += min(1.0, (clusterSize - 1) / 3.0) * clusterSize
            clusterStart = x.onsetSec
            clusterSize = 1
    if clusterSize >= 2:
        weightedChordNotes += min(1.0, (clusterSize - 1) / 3.0) * clusterSize
    chordPoly = weightedChordNotes / float(n)
    return min(1.0, max(voicePoly, chordPoly))


def computeRelRegisterNorm(pitches: list[int], spec: InstrumentSpec) -> float:
    """Instrument-relative register position (mean(p) - midiMin) / (midiMax - midiMin) in [0, 1]."""
    if not pitches:
        return 0.5
    span = max(1.0, float(spec.midiMax - spec.midiMin))
    return float(np.clip((float(np.mean(pitches)) - float(spec.midiMin)) / span, 0.0, 1.0))


def _buildBasis1(
    barNotes: list[NoteEvent],
    allBarNotes: list[NoteEvent],
    barStart: float,
    secPerBeat: float,
    beatsPerBar: float,
    diatonicPcs: set[int],
    tripletFraction: float,
) -> Basis1MelodicVector:
    if not barNotes:
        return Basis1MelodicVector()

    seq = sorted(barNotes, key=lambda n: (n.onsetSec, -n.midiPitch))
    n = len(seq)
    pitches = [x.midiPitch for x in seq]

    noteDensity = computeLogNoteDensity(n, beatsPerBar)
    pitchCenterNorm = float(np.clip((float(np.mean(pitches)) - 21.0) / 87.0, 0.0, 1.0))
    pitchSpanNorm = min(1.0, (max(pitches) - min(pitches)) / 24.0)

    contourUp, contourDown, contourRep, stepwiseRatio, leapRatio, histNorm = (
        _computeContourAndIntervals(seq)
    )
    nonDiatonic = sum(1 for p in pitches if (p % 12) not in diatonicPcs)
    chromaticRatio = nonDiatonic / float(n)
    harmonicTension = _computeHarmonicTension(seq, allBarNotes)
    syncopationRatio = _computeSyncopationRatio(seq, barStart, secPerBeat)
    polyphonyRatio = computeOnsetClusterPolyphony(seq)
    entropy = _computePitchClassEntropy(pitches)

    return Basis1MelodicVector(
        noteDensity=round(noteDensity, 4),
        pitchCenterNorm=round(pitchCenterNorm, 4),
        pitchSpanNorm=round(pitchSpanNorm, 4),
        contourUpRatio=round(contourUp, 6),
        contourDownRatio=round(contourDown, 6),
        contourRepeatRatio=round(contourRep, 6),
        stepwiseRatio=round(stepwiseRatio, 6),
        leapRatio=round(leapRatio, 6),
        chromaticRatio=round(chromaticRatio, 4),
        harmonicTension=round(harmonicTension, 4),
        syncopationRatio=round(syncopationRatio, 4),
        tripletRatio=round(float(np.clip(tripletFraction, 0.0, 1.0)), 4),
        polyphonyRatio=round(polyphonyRatio, 4),
        pitchClassEntropy=round(float(np.clip(entropy, 0.0, 1.0)), 4),
        intervalHist6=histNorm,
    )


def _detectBarHairpins(
    hairpins: list[HairpinEvent],
    instId: str,
    barStart: float,
    barEnd: float,
) -> tuple[float, float]:
    hasCresc = 0.0
    hasDim = 0.0
    for hp in hairpins:
        if hp.instrumentId == instId and hp.startSec < barEnd and hp.endSec > barStart:
            if hp.wedgeType == "crescendo":
                hasCresc = 1.0
            else:
                hasDim = 1.0
    return hasCresc, hasDim


def _detectBarTempoNorm(
    tempoCurves: list[TempoCurveEvent],
    barStart: float,
    barEnd: float,
) -> float:
    for tc in tempoCurves:
        if tc.startSec < barEnd and tc.endSec > barStart:
            return 0.0 if tc.label == "rit." else 1.0
    return 0.5


def _computeArticulationRatios(barNotes: list[NoteEvent]) -> tuple[float, float, float, float, float]:
    counts: dict[str, int] = {}
    for x in barNotes:
        counts[x.articulation] = counts.get(x.articulation, 0) + 1
    invN = 1.0 / float(len(barNotes))
    return (
        counts.get("staccato", 0) * invN,
        counts.get("legato", 0) * invN,
        counts.get("tenuto", 0) * invN,
        counts.get("accent", 0) * invN,
        counts.get("appoggiatura", 0) * invN,
    )


def _buildBasis2(
    barNotes: list[NoteEvent],
    barStart: float,
    barEnd: float,
    instId: str,
    hairpins: list[HairpinEvent],
    tempoCurves: list[TempoCurveEvent],
    mixerGain: float,
) -> Basis2OrnamentVector:
    barDur = max(1e-4, barEnd - barStart)
    if not barNotes:
        return Basis2OrnamentVector()

    dynVals = [_DYN_TO_NORM.get(x.dynamic, 0.6) for x in barNotes]
    dynMean = float(np.mean(dynVals))
    dynVar = min(1.0, float(np.std(dynVals)) * 2.5)
    hasCresc, hasDim = _detectBarHairpins(hairpins, instId, barStart, barEnd)
    stacc, leg, ten, acc, app = _computeArticulationRatios(barNotes)
    tempoNorm = _detectBarTempoNorm(tempoCurves, barStart, barEnd)
    gainLog = float(np.clip(0.5 + 0.25 * math.log2(max(0.25, min(2.5, mixerGain))), 0.0, 1.0))
    covered = sum(
        max(0.0, min(barEnd, x.offsetSec) - max(barStart, x.onsetSec)) for x in barNotes
    )
    duty = min(1.0, covered / barDur)
    dutyRounded = max(1e-4, round(duty, 4)) if covered > 0.0 else 0.0

    return Basis2OrnamentVector(
        dynamicLevelNorm=round(dynMean, 4),
        dynamicVariance=round(dynVar, 4),
        hasCrescendo=hasCresc,
        hasDiminuendo=hasDim,
        staccatoRatio=round(stacc, 4),
        legatoRatio=round(leg, 4),
        tenutoRatio=round(ten, 4),
        accentRatio=round(acc, 4),
        appoggiaturaRatio=round(app, 4),
        tempoCurveNorm=tempoNorm,
        mixerGainNorm=round(gainLog, 4),
        durationDutyCycle=dutyRounded,
    )


def _deterministicFamilyHarmonics(family: str) -> list[float]:
    """Audio-invariant deterministic harmonic decay template (prevents Basis3 live-audio domain shift)."""
    exp = _FAMILY_HARMONIC_ROLLOFF.get(family, 0.85)
    return [round(1.0 / ((k + 1) ** exp), 4) for k in range(8)]


def _buildBasis3(
    spec: InstrumentSpec,
    barNotes: list[NoteEvent],
    recMap: dict[tuple[str, int], DeTailRecord],
) -> Basis3SoundVector:
    famOh = [0.0] * 5
    famOh[_FAMILY_INDEX.get(spec.family, 0)] = 1.0

    regMid = 0.5 * (spec.midiMin + spec.midiMax)
    registerNorm = float(np.clip((regMid - 21.0) / 87.0, 0.0, 1.0))

    centroids: list[float] = []
    decays: list[float] = []
    hVecs: list[list[float]] = []
    for n in barNotes:
        rec = recMap.get((spec.id, n.midiPitch))
        if rec is not None:
            centroids.append(rec.spectralCentroidHz)
            decays.append(rec.tailDecaySec)
            if rec.harmonicRatios:
                hVecs.append((rec.harmonicRatios + [0.0] * 8)[:8])

    fallbackH8 = _deterministicFamilyHarmonics(spec.family)
    if centroids:
        cHz = float(np.mean(centroids))
        centroidNorm = float(np.clip(math.log2(max(50.0, cHz) / 50.0) / 7.5, 0.0, 1.0))
        tailNorm = float(np.clip(float(np.mean(decays)) / 1.5, 0.0, 1.0))
        h8 = [round(float(np.mean([hv[k] for hv in hVecs])), 4) for k in range(8)] if hVecs else fallbackH8
    else:
        fEst = 440.0 * (2.0 ** ((regMid - 69.0) / 12.0)) * 2.0
        centroidNorm = float(np.clip(math.log2(max(50.0, fEst) / 50.0) / 7.5, 0.0, 1.0))
        tailNorm = 0.30 if spec.family in ("strings", "brass") else 0.18
        h8 = fallbackH8

    return Basis3SoundVector(
        familyOnehot5=famOh,
        registerNorm=round(registerNorm, 4),
        spectralCentroidLogNorm=round(centroidNorm, 4),
        tailDecayNorm=round(tailNorm, 4),
        harmonicProfile8=h8,
    )
