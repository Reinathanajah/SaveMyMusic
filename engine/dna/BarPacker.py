from __future__ import annotations

import math

import numpy as np

from engine.calibration.DeTailStore import DeTailStore
from engine.Config import CQTConfig
from engine.dna.BitstringCodec import encodeBitstringU64, encodeMortonU24
from engine.dna.LaplaceShard import extractLaplaceShard
from engine.dna.Schema import (
    BarFootprintNode,
    Basis1MelodicVector,
    Basis2OrnamentVector,
    Basis3SoundVector,
)
from engine.Schema import (
    CandidateNoteGraph,
    DeTailRecord,
    HairpinEvent,
    InstrumentSpec,
    InstrumentationPreset,
    NoteEvent,
    TempoCurveEvent,
)
from engine.spectral.CQTNMF import computePhaseInvariantCqt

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

# Major & minor diatonic pitch-class sets relative to tonic 0
_MAJOR_SCALE_PCS = {0, 2, 4, 5, 7, 9, 11}
_MINOR_SCALE_PCS = {0, 2, 3, 5, 7, 8, 10, 11}  # includes harmonic leading tone

# Sharp/dissonant harmonic interval classes (m2=1, tritone=6, M7=11)
_TENSION_INTERVALS = {1, 6, 11}
_SOFT_TENSION_INTERVALS = {2, 10}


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
        [round(c / nTrans, 4) for c in hist],
    )


def _computeHarmonicTension(seq: list[NoteEvent], allBarNotes: list[NoteEvent]) -> float:
    tensionHits = 0.0
    pairCount = 0
    for a in seq:
        for b in allBarNotes:
            if b is a or (b.instrumentId == a.instrumentId and b.midiPitch == a.midiPitch):
                continue
            if min(a.offsetSec, b.offsetSec) - max(a.onsetSec, b.onsetSec) <= 0.04:
                continue
            ic = abs(a.midiPitch - b.midiPitch) % 12
            pairCount += 1
            if ic in _TENSION_INTERVALS:
                tensionHits += 1.0
            elif ic in _SOFT_TENSION_INTERVALS:
                tensionHits += 0.45
    return min(1.0, tensionHits / pairCount) if pairCount > 0 else 0.0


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

    noteDensity = min(1.0, (n / max(1.0, beatsPerBar)) / 4.0)
    pitchCenterNorm = float(np.clip((float(np.mean(pitches)) - 21.0) / 87.0, 0.0, 1.0))
    pitchSpanNorm = min(1.0, (max(pitches) - min(pitches)) / 24.0)

    contourUp, contourDown, contourRep, stepwiseRatio, leapRatio, histNorm = (
        _computeContourAndIntervals(seq)
    )
    nonDiatonic = sum(1 for p in pitches if (p % 12) not in diatonicPcs)
    chromaticRatio = nonDiatonic / float(n)
    harmonicTension = _computeHarmonicTension(seq, allBarNotes)
    syncopationRatio = _computeSyncopationRatio(seq, barStart, secPerBeat)
    polyphonyRatio = min(1.0, sum(1 for x in seq if x.voice > 1) / float(n))
    entropy = _computePitchClassEntropy(pitches)

    return Basis1MelodicVector(
        noteDensity=round(noteDensity, 4),
        pitchCenterNorm=round(pitchCenterNorm, 4),
        pitchSpanNorm=round(pitchSpanNorm, 4),
        contourUpRatio=round(contourUp, 4),
        contourDownRatio=round(contourDown, 4),
        contourRepeatRatio=round(contourRep, 4),
        stepwiseRatio=round(stepwiseRatio, 4),
        leapRatio=round(leapRatio, 4),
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

    # Map mixer gain [0.25 .. 2.5] -> log2 normalized around 0.5
    gainLog = float(np.clip(0.5 + 0.25 * math.log2(max(0.25, min(2.5, mixerGain))), 0.0, 1.0))

    # Sounding duty cycle across this bar
    covered = sum(
        max(0.0, min(barEnd, x.offsetSec) - max(barStart, x.onsetSec)) for x in barNotes
    )
    duty = min(1.0, covered / barDur)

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
        durationDutyCycle=round(duty, 4),
    )


def _buildBasis3(
    spec: InstrumentSpec,
    barNotes: list[NoteEvent],
    recMap: dict[tuple[str, int], DeTailRecord],
    shardMags: list[float],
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

    if centroids:
        cHz = float(np.mean(centroids))
        centroidNorm = float(np.clip(math.log2(max(50.0, cHz) / 50.0) / 7.5, 0.0, 1.0))
        tailNorm = float(np.clip(float(np.mean(decays)) / 1.5, 0.0, 1.0))
        h8 = [round(float(np.mean([hv[k] for hv in hVecs])), 4) for k in range(8)] if hVecs else shardMags
    else:
        # Clean deterministic estimate from instrument register + Laplace shard harmonic profile
        fEst = 440.0 * (2.0 ** ((regMid - 69.0) / 12.0)) * 2.0
        centroidNorm = float(np.clip(math.log2(max(50.0, fEst) / 50.0) / 7.5, 0.0, 1.0))
        tailNorm = 0.30 if spec.family in ("strings", "brass") else 0.18
        h8 = [round(float(x), 4) for x in shardMags]

    return Basis3SoundVector(
        familyOnehot5=famOh,
        registerNorm=round(registerNorm, 4),
        spectralCentroidLogNorm=round(centroidNorm, 4),
        tailDecayNorm=round(tailNorm, 4),
        harmonicProfile8=h8,
    )


def _loadDetailRecordMap(
    store: DeTailStore | None,
    presetName: str,
    dynamicKey: str,
) -> dict[tuple[str, int], DeTailRecord]:
    if store is None:
        return {}
    try:
        _, _, recs, _ = store.loadBasisMatrix(presetName, dynamic=dynamicKey)
        return {(r.instrumentId, r.midiPitch): r for r in recs}
    except RuntimeError:
        return {}


def _buildTripletCounts(graph: CandidateNoteGraph, beatsPerBar: float) -> dict[tuple[int, str], list[int]]:
    measureDivs = max(1, int(round(beatsPerBar * 24)))
    tripletCounts: dict[tuple[int, str], list[int]] = {}
    for slot in graph.quantizedSlots:
        mNum = (slot.startDiv // measureDivs) + 1
        bucket = tripletCounts.setdefault((mNum, slot.instrumentId), [0, 0])
        bucket[1] += 1
        if slot.gridName in ("1/12", "1/24"):
            bucket[0] += 1
    return tripletCounts


def _buildDynamicBarWindows(
    graph: CandidateNoteGraph,
    beatsPerBar: float,
    secPerBeat: float,
    totalSec: float,
) -> list[tuple[int, float, float, float]]:
    bts = [float(b) for b in graph.beatTimesSec]
    stride = max(1, int(round(beatsPerBar)))
    dbIdxs = (
        list(graph.downbeatBeatIndices)
        if graph.downbeatBeatIndices
        else list(range(0, len(bts), stride))
    )
    if dbIdxs and dbIdxs[0] > 0:
        dbIdxs = [0] + dbIdxs

    windows: list[tuple[int, float, float, float]] = []
    for idxI, bStartIdx in enumerate(dbIdxs):
        if bStartIdx >= len(bts):
            break
        t0W = 0.0 if idxI == 0 else bts[bStartIdx]
        if idxI + 1 < len(dbIdxs) and dbIdxs[idxI + 1] < len(bts):
            bEndIdx = dbIdxs[idxI + 1]
            t1W = bts[bEndIdx]
            nB = max(1, bEndIdx - bStartIdx)
        else:
            localSpb = (
                (bts[bStartIdx] - bts[max(0, bStartIdx - stride)]) / max(1, min(stride, bStartIdx))
                if bStartIdx > 0
                else secPerBeat
            )
            localSpb = float(np.clip(localSpb, 0.22, 2.0))
            t1W = max(totalSec, bts[bStartIdx] + stride * localSpb)
            nB = stride
        if t1W <= t0W + 0.05:
            continue
        spbW = max(0.20, (t1W - t0W) / float(nB))
        windows.append((len(windows) + 1, t0W, t1W, spbW))
    return windows


def _buildBarWindows(
    graph: CandidateNoteGraph,
    beatsPerBar: float,
    barSec: float,
    secPerBeat: float,
    totalSec: float,
    totalBars: int,
) -> list[tuple[int, float, float, float]]:
    if len(graph.beatTimesSec) >= max(4, int(round(beatsPerBar))):
        return _buildDynamicBarWindows(graph, beatsPerBar, secPerBeat, totalSec)
    return [(bIdx + 1, bIdx * barSec, (bIdx + 1) * barSec, secPerBeat) for bIdx in range(totalBars)]


def _sliceBarNotes(
    sortedNotes: list[NoteEvent],
    noteStarts: np.ndarray,
    t0: float,
    t1: float,
) -> list[NoteEvent]:
    if not sortedNotes:
        return []
    # Notes starting before t1 and ending after t0 (allow 8s lookback for sustained notes)
    loIdx = int(np.searchsorted(noteStarts, t0 - 8.0, side="left"))
    hiIdx = int(np.searchsorted(noteStarts, t1 - 1e-4, side="right"))
    return [
        n for n in sortedNotes[loIdx:hiIdx]
        if n.onsetSec < t1 - 1e-4 and n.offsetSec > t0 + 1e-4
    ]


def _extractBarAudioAndCqt(
    mNum: int,
    t0: float,
    t1: float,
    audio: np.ndarray | None,
    sampleRate: int,
    ccfg: CQTConfig,
    barAudioSlices: dict[int, np.ndarray] | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    seg: np.ndarray | None = None
    if barAudioSlices is not None and mNum in barAudioSlices:
        cand = barAudioSlices[mNum]
        if len(cand) > 512:
            seg = cand
    elif audio is not None and len(audio) > 0:
        a0 = max(0, int(round(t0 * sampleRate)))
        a1 = min(len(audio), int(round(t1 * sampleRate)))
        if a1 > a0 + 512:
            seg = audio[a0:a1]

    if seg is None or float(np.max(np.abs(seg))) < 1e-5:
        return None, None
    return seg, computePhaseInvariantCqt(seg, ccfg)


def _packInstrumentBarNode(
    spec: InstrumentSpec,
    instNotes: list[NoteEvent],
    allBarNotes: list[NoteEvent],
    mNum: int,
    t0: float,
    t1: float,
    barSpb: float,
    beatsPerBar: float,
    diatonicPcs: set[int],
    tripletCounts: dict[tuple[int, str], list[int]],
    graph: CandidateNoteGraph,
    barAudio: np.ndarray | None,
    barCqt: np.ndarray | None,
    sampleRate: int,
    ccfg: CQTConfig,
    recMap: dict[tuple[str, int], DeTailRecord],
    pieceId: str,
    styleLabel: str,
) -> BarFootprintNode:
    tc = tripletCounts.get((mNum, spec.id))
    tripFrac = (tc[0] / float(tc[1])) if tc and tc[1] > 0 else 0.0
    b1 = _buildBasis1(
        barNotes=instNotes, allBarNotes=allBarNotes, barStart=t0,
        secPerBeat=barSpb, beatsPerBar=beatsPerBar,
        diatonicPcs=diatonicPcs, tripletFraction=tripFrac,
    )
    gain = 1.0 if graph.mixerBypassed else float(graph.instrumentGains.get(spec.id, 1.0))
    b2 = _buildBasis2(
        barNotes=instNotes, barStart=t0, barEnd=t1, instId=spec.id,
        hairpins=graph.hairpins, tempoCurves=graph.tempoCurves, mixerGain=gain,
    )
    shard = extractLaplaceShard(
        barAudio, sampleRate, instNotes, cqtCfg=ccfg,
        precomputedCqt=barCqt, recMap=recMap, instrumentId=spec.id,
    )
    b3 = _buildBasis3(spec, instNotes, recMap, shard.magnitudes)
    return BarFootprintNode(
        pieceId=pieceId,
        styleLabel=styleLabel,
        measureNumber=mNum,
        instrumentId=spec.id,
        startSec=round(t0, 4),
        endSec=round(t1, 4),
        noteCount=len(instNotes),
        basis1=b1,
        basis2=b2,
        basis3=b3,
        laplaceShard=shard,
        bitstringU64=encodeBitstringU64(b1, b2, b3),
        mortonU24=encodeMortonU24(b1, b2, b3),
    )


def packGraphToBarFootprints(
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    audio: np.ndarray | None = None,
    sampleRate: int = 44100,
    store: DeTailStore | None = None,
    dynamicKey: str = "mf",
    cqtCfg: CQTConfig | None = None,
    pieceId: str = "target",
    styleLabel: str = "unknown",
    includeEmptyBars: bool = False,
    barAudioSlices: dict[int, np.ndarray] | None = None,
) -> list[BarFootprintNode]:
    """Pack every active (measure, instrument) into a 3-Basis + Laplace BarFootprintNode."""
    ccfg = cqtCfg or CQTConfig(sampleRate=sampleRate)
    secPerBeat = 60.0 / max(20.0, float(graph.tempoBpm))
    beatsPerBar = graph.timeSigNum * (4.0 / graph.timeSigDen)
    barSec = beatsPerBar * secPerBeat
    totalSec = max(graph.durationSec, max((n.offsetSec for n in graph.notes), default=barSec))
    totalBars = max(1, int(math.ceil(totalSec / max(1e-4, barSec))))
    diatonicPcs = _diatonicPcsForKey(graph.keyFifths, graph.keyMode)
    recMap = _loadDetailRecordMap(store, preset.name, dynamicKey)
    tripletCounts = _buildTripletCounts(graph, beatsPerBar)
    barWindows = _buildBarWindows(graph, beatsPerBar, barSec, secPerBeat, totalSec, totalBars)
    sortedNotes = sorted(graph.notes, key=lambda n: n.onsetSec)
    noteStarts = np.array([n.onsetSec for n in sortedNotes], dtype=np.float64) if sortedNotes else np.zeros(0)

    footprints: list[BarFootprintNode] = []
    for mNum, t0, t1, barSpb in barWindows:
        allBarNotes = _sliceBarNotes(sortedNotes, noteStarts, t0, t1)
        if not allBarNotes and not includeEmptyBars:
            continue
        barAudio, barCqt = _extractBarAudioAndCqt(mNum, t0, t1, audio, sampleRate, ccfg, barAudioSlices)
        for spec in preset.instruments:
            instNotes = [n for n in allBarNotes if n.instrumentId == spec.id]
            if not instNotes and not includeEmptyBars:
                continue
            footprints.append(
                _packInstrumentBarNode(
                    spec=spec, instNotes=instNotes, allBarNotes=allBarNotes,
                    mNum=mNum, t0=t0, t1=t1, barSpb=barSpb, beatsPerBar=beatsPerBar,
                    diatonicPcs=diatonicPcs, tripletCounts=tripletCounts, graph=graph,
                    barAudio=barAudio, barCqt=barCqt, sampleRate=sampleRate, ccfg=ccfg,
                    recMap=recMap, pieceId=pieceId, styleLabel=styleLabel,
                )
            )
    return footprints
