from __future__ import annotations

from collections import Counter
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

# Full 8-level dynamic scale ppp..fff evenly spaced in [0, 1]
_DYN_TO_NORM: dict[str, float] = {
    "ppp": 0.0 / 7.0,
    "pp": 1.0 / 7.0,
    "p": 2.0 / 7.0,
    "mp": 3.0 / 7.0,
    "mf": 4.0 / 7.0,
    "f": 5.0 / 7.0,
    "ff": 6.0 / 7.0,
    "fff": 7.0 / 7.0,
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

_FAMILY_FALLBACK_TAIL: dict[str, float] = {
    "strings": 0.30,
    "woodwinds": 0.18,
    "brass": 0.30,
    "percussion": 0.45,
    "keyboard": 0.45,
}

_MAJOR_SCALE_PCS = {0, 2, 4, 5, 7, 9, 11}
_MINOR_SCALE_PCS = {0, 2, 3, 5, 7, 8, 9, 10, 11}  # natural + harmonic + melodic minor (matches DNABridge)


def _diatonicPcsForKey(keyFifths: int, keyMode: str) -> set[int]:
    if str(keyMode).strip().lower() == "minor":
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


def _clusterTopPitches(notes: list[NoteEvent], clusterWindowSec: float = 0.035) -> list[int]:
    """Collapse simultaneous chord attacks into chronological top-voice pitches (eliminates chord sawtooth)."""
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: (n.onsetSec, -n.midiPitch))
    pitches: list[int] = []
    cStart = ordered[0].onsetSec
    cTop = ordered[0].midiPitch
    for x in ordered[1:]:
        if (x.onsetSec - cStart) <= clusterWindowSec:
            if x.midiPitch > cTop:
                cTop = x.midiPitch
        else:
            pitches.append(cTop)
            cStart = x.onsetSec
            cTop = x.midiPitch
    pitches.append(cTop)
    return pitches


def _selectContourPitchStream(seq: list[NoteEvent], clusterWindowSec: float = 0.035) -> list[int]:
    byVoice: dict[int, list[NoteEvent]] = {}
    for x in seq:
        byVoice.setdefault(x.voice, []).append(x)
    clustersByVoice = {v: _clusterTopPitches(ns, clusterWindowSec) for v, ns in byVoice.items()}
    v1 = clustersByVoice.get(1, [])
    if len(v1) >= 2:
        return v1
    if clustersByVoice:
        bestVoice = max(clustersByVoice, key=lambda v: (len(clustersByVoice[v]), -v))
        if len(clustersByVoice[bestVoice]) >= 2:
            return clustersByVoice[bestVoice]
    return _clusterTopPitches(seq, clusterWindowSec)


def _computeContourAndIntervals(
    seq: list[NoteEvent],
    clusterWindowSec: float = 0.035,
) -> tuple[float, float, float, float, float, list[float]]:
    leadPitches = _selectContourPitchStream(seq, clusterWindowSec)
    nTrans = max(0, len(leadPitches) - 1)
    if nTrans == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, [0.0] * 6

    up = down = rep = stepwise = leap = 0
    hist = [0] * 6
    for i in range(nTrans):
        d = leadPitches[i + 1] - leadPitches[i]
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


def _splitSeqAndOtherNotes(seq: list[NoteEvent], allBarNotes: list[NoteEvent]) -> list[NoteEvent]:
    seqKeys = Counter((x.instrumentId, x.midiPitch, x.onsetSec, x.offsetSec, x.voice) for x in seq)
    other: list[NoteEvent] = []
    for x in allBarNotes:
        k = (x.instrumentId, x.midiPitch, x.onsetSec, x.offsetSec, x.voice)
        if seqKeys[k] > 0:
            seqKeys[k] -= 1
        else:
            other.append(x)
    return other


def _pairTensionStats(notesA: list[NoteEvent], notesB: list[NoteEvent], upperTriOnly: bool) -> tuple[int, float]:
    nA, nB = len(notesA), len(notesB)
    if nA == 0 or nB == 0:
        return 0, 0.0
    pA = np.fromiter((x.midiPitch for x in notesA), dtype=np.int16, count=nA)[:, None]
    pB = np.fromiter((x.midiPitch for x in notesB), dtype=np.int16, count=nB)[None, :]
    onA = np.fromiter((x.onsetSec for x in notesA), dtype=np.float64, count=nA)[:, None]
    onB = np.fromiter((x.onsetSec for x in notesB), dtype=np.float64, count=nB)[None, :]
    offA = np.fromiter((x.offsetSec for x in notesA), dtype=np.float64, count=nA)[:, None]
    offB = np.fromiter((x.offsetSec for x in notesB), dtype=np.float64, count=nB)[None, :]
    instA = np.array([x.instrumentId for x in notesA], dtype=object)[:, None]
    instB = np.array([x.instrumentId for x in notesB], dtype=object)[None, :]

    valid = ((np.minimum(offA, offB) - np.maximum(onA, onB)) > 0.04) & (~((instA == instB) & (pA == pB)))
    if upperTriOnly:
        valid = np.triu(valid, k=1)
    pairCount = int(np.count_nonzero(valid))
    if pairCount == 0:
        return 0, 0.0
    ic = np.abs(pA - pB) % 12
    hard = valid & ((ic == 1) | (ic == 6) | (ic == 11))
    soft = valid & ((ic == 2) | (ic == 10))
    return pairCount, float(np.count_nonzero(hard)) + 0.45 * float(np.count_nonzero(soft))


def _computeHarmonicTension(seq: list[NoteEvent], allBarNotes: list[NoteEvent]) -> float:
    """Vectorized vertical dissonance ratio over unique unordered pairs (i < j intra-inst + cross-inst)."""
    if not seq or not allBarNotes:
        return 0.0
    otherNotes = _splitSeqAndOtherNotes(seq, allBarNotes)
    pIntra, hIntra = _pairTensionStats(seq, seq, upperTriOnly=True)
    pCross, hCross = _pairTensionStats(seq, otherNotes, upperTriOnly=False)
    totalPairs = pIntra + pCross
    if totalPairs == 0:
        return 0.0
    return min(1.0, (hIntra + hCross) / float(totalPairs))


def _clusterAttackSpans(notes: list[NoteEvent], barStart: float, spb: float, clusterWin: float = 0.035) -> list[tuple[float, float]]:
    ordered = sorted(notes, key=lambda n: n.onsetSec)
    spans: list[tuple[float, float]] = []
    cStart = ordered[0].onsetSec
    cEnd = ordered[0].offsetSec
    for x in ordered[1:]:
        if (x.onsetSec - cStart) <= clusterWin:
            cEnd = max(cEnd, x.offsetSec)
        else:
            spans.append(((cStart - barStart) / spb, (cEnd - barStart) / spb))
            cStart, cEnd = x.onsetSec, x.offsetSec
    spans.append(((cStart - barStart) / spb, (cEnd - barStart) / spb))
    return spans


def _computeSyncopationRatio(seq: list[NoteEvent], barStart: float, secPerBeat: float) -> float:
    """True syncopation ratio: off-beat attacks sustaining across an unattacked integer beat boundary."""
    if not seq:
        return 0.0
    spb = max(1e-4, float(secPerBeat)) if math.isfinite(secPerBeat) else 0.5
    inBar = [x for x in seq if x.onsetSec >= barStart - 0.02]
    if not inBar:
        return 0.0
    spans = _clusterAttackSpans(inBar, barStart, spb)
    attackedBeats = {int(round(sB)) for sB, _ in spans if abs(sB - round(sB)) <= 0.12}
    syncCount = 0
    for sB, eB in spans:
        if abs(sB - round(sB)) < 0.15:
            continue
        nextBeat = int(math.floor(sB)) + 1
        if eB >= (float(nextBeat) + 0.10) and nextBeat not in attackedBeats:
            syncCount += 1
    return syncCount / float(len(spans))


def _computePitchClassEntropy(pitches: list[int]) -> float:
    if not pitches:
        return 0.0
    pcCounts = np.zeros(12, dtype=np.float64)
    for p in pitches:
        pcCounts[p % 12] += 1.0
    probs = pcCounts[pcCounts > 0] / float(len(pitches))
    val = float(-np.sum(probs * np.log2(probs)) / math.log2(12.0))
    return 0.0 if val <= 1e-12 else val


def computeLogNoteDensity(noteCount: int, beatsPerBar: float) -> float:
    """Log-scaled note density in [0, 1] preserving separation above 4 notes/beat (up to 12+ notes/beat)."""
    bpb = float(beatsPerBar)
    if not math.isfinite(bpb):
        raise ValueError(f"beatsPerBar must be finite, got {beatsPerBar!r}")
    notesPerBeat = float(max(0, noteCount)) / max(0.5, bpb)
    return min(1.0, math.log1p(notesPerBeat) / math.log1p(12.0))


def _computeOverlapPolyphony(ordered: list[NoteEvent]) -> float:
    n = len(ordered)
    if n < 2:
        return 0.0
    on = np.fromiter((x.onsetSec for x in ordered), dtype=np.float64, count=n)
    off = np.fromiter((x.offsetSec for x in ordered), dtype=np.float64, count=n)
    dur = np.maximum(0.0, off - on)
    ovDur = np.minimum(off[:, None], off[None, :]) - np.maximum(on[:, None], on[None, :])
    ov = ovDur > np.maximum(0.08, 0.35 * np.minimum(dur[:, None], dur[None, :]))
    np.fill_diagonal(ov, False)
    counts = np.count_nonzero(ov, axis=1)
    return float(np.mean(np.minimum(1.0, counts / 3.0)))


def computeOnsetClusterPolyphony(seq: list[NoteEvent], clusterWindowSec: float = 0.035) -> float:
    """True polyphony ratio combining symmetric multi-voice balance, onset-cluster chords, and sustained overlaps."""
    n = len(seq)
    if n == 0:
        return 0.0
    ordered = sorted(seq, key=lambda x: (x.onsetSec, x.offsetSec, -x.midiPitch))
    overlapPoly = _computeOverlapPolyphony(ordered)
    voiceCounts = Counter(x.voice for x in ordered)
    voicePoly = ((n - max(voiceCounts.values())) / float(n)) if (len(voiceCounts) >= 2 and overlapPoly > 0.0) else 0.0

    weightedChordNotes = 0.0
    clusterStart = ordered[0].onsetSec
    clusterSize = 1
    for x in ordered[1:]:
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
    return min(1.0, max(voicePoly, chordPoly, overlapPoly))


def computeRelRegisterNorm(pitches: list[int], spec: InstrumentSpec) -> float:
    """Instrument-relative register position (mean(p) - midiMin) / (midiMax - midiMin) in [0, 1]."""
    if not pitches:
        return 0.5
    vals = [float(p) for p in pitches]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("pitches must contain only finite values")
    span = max(1.0, float(spec.midiMax - spec.midiMin))
    return float(np.clip((float(np.mean(vals)) - float(spec.midiMin)) / span, 0.0, 1.0))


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
        if hp.hidden:
            continue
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
    bestOverlap = 0.0
    bestNorm = 0.5
    for tc in tempoCurves:
        ov = min(barEnd, tc.endSec) - max(barStart, tc.startSec)
        if ov > bestOverlap:
            bestOverlap = ov
            lbl = str(tc.label).strip().lower()
            bestNorm = 0.0 if lbl.startswith("rit") or lbl.startswith("rall") else 1.0
    return bestNorm


def _computeArticulationRatios(barNotes: list[NoteEvent]) -> tuple[float, float, float, float, float]:
    if not barNotes:
        return 0.0, 0.0, 0.0, 0.0, 0.0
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


def _intervalUnionSec(barNotes: list[NoteEvent], barStart: float, barEnd: float) -> float:
    spans = sorted(
        (max(barStart, x.onsetSec), min(barEnd, x.offsetSec))
        for x in barNotes
        if min(barEnd, x.offsetSec) > max(barStart, x.onsetSec)
    )
    if not spans:
        return 0.0
    total = 0.0
    curS, curE = spans[0]
    for s, e in spans[1:]:
        if s <= curE:
            curE = max(curE, e)
        else:
            total += curE - curS
            curS, curE = s, e
    return total + (curE - curS)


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

    defaultDyn = _DYN_TO_NORM["mf"]
    dynVals = [_DYN_TO_NORM.get(x.dynamic, defaultDyn) for x in barNotes]
    dynMean = float(np.mean(dynVals))
    dynVar = min(1.0, float(np.std(dynVals)) * 2.5)
    hasCresc, hasDim = _detectBarHairpins(hairpins, instId, barStart, barEnd)
    stacc, leg, ten, acc, app = _computeArticulationRatios(barNotes)
    tempoNorm = _detectBarTempoNorm(tempoCurves, barStart, barEnd)
    safeGain = float(mixerGain) if (math.isfinite(mixerGain) and mixerGain > 0.0) else 1.0
    gainLog = float(np.clip(0.5 + 0.25 * math.log2(max(0.25, min(2.5, safeGain))), 0.0, 1.0))
    covered = _intervalUnionSec(barNotes, barStart, barEnd)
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


def _sanitizeHarmonicProfile(rawRatios: list[float], fallbackH8: list[float]) -> list[float]:
    padded = (list(rawRatios) + [0.0] * 8)[:8]
    return [
        float(np.clip(float(v), 0.0, 1.0)) if math.isfinite(float(v)) else fallbackH8[k]
        for k, v in enumerate(padded)
    ]


def _buildBasis3(
    spec: InstrumentSpec,
    barNotes: list[NoteEvent],
    recMap: dict[tuple[str, int], DeTailRecord],
) -> Basis3SoundVector:
    famOh = [0.0] * 5
    famOh[_FAMILY_INDEX.get(spec.family, 0)] = 1.0

    actualMid = float(np.mean([n.midiPitch for n in barNotes])) if barNotes else 0.5 * (spec.midiMin + spec.midiMax)
    registerNorm = float(np.clip((actualMid - 21.0) / 87.0, 0.0, 1.0))

    fallbackH8 = _deterministicFamilyHarmonics(spec.family)
    fallbackTail = _FAMILY_FALLBACK_TAIL.get(spec.family, 0.18)
    centroids: list[float] = []
    decays: list[float] = []
    hVecs: list[list[float]] = []

    for n in barNotes:
        rec = recMap.get((spec.id, n.midiPitch))
        if rec is not None and math.isfinite(rec.spectralCentroidHz) and rec.spectralCentroidHz > 0.0 and math.isfinite(rec.tailDecaySec):
            centroids.append(float(rec.spectralCentroidHz))
            decays.append(max(0.0, float(rec.tailDecaySec)))
            hVecs.append(_sanitizeHarmonicProfile(rec.harmonicRatios, fallbackH8) if rec.harmonicRatios else fallbackH8)
        else:
            centroids.append(440.0 * (2.0 ** ((n.midiPitch - 69.0) / 12.0)) * 2.0)
            decays.append(fallbackTail * 1.5)
            hVecs.append(fallbackH8)

    if centroids:
        cHz = float(np.mean(centroids))
        centroidNorm = float(np.clip(math.log2(max(50.0, cHz) / 50.0) / 7.5, 0.0, 1.0))
        tailNorm = float(np.clip(float(np.mean(decays)) / 1.5, 0.0, 1.0))
        h8 = [round(float(np.mean([hv[k] for hv in hVecs])), 4) for k in range(8)]
    else:
        fEst = 440.0 * (2.0 ** ((actualMid - 69.0) / 12.0)) * 2.0
        centroidNorm = float(np.clip(math.log2(max(50.0, fEst) / 50.0) / 7.5, 0.0, 1.0))
        tailNorm = fallbackTail
        h8 = fallbackH8

    return Basis3SoundVector(
        familyOnehot5=famOh,
        registerNorm=round(registerNorm, 4),
        spectralCentroidLogNorm=round(centroidNorm, 4),
        tailDecayNorm=round(tailNorm, 4),
        harmonicProfile8=h8,
    )
