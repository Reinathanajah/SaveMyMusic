from __future__ import annotations

import math

import numpy as np
from pydantic import Field

from engine.conductor.TempoWaveSmoother import _noteBarIndex
from engine.coupled.ScoreMotifGraph import ScoreMotifGraph, buildScoreMotifGraph
from engine.Schema import CamelModel, NoteEvent


class PopulisBarDescriptor(CamelModel):
    measureNumber: int = Field(ge=1)
    chainId: int = Field(ge=0)
    dominantGrid: str = "1/16"
    noteCount: int = 0
    medianIoiSec: float = 0.25
    polyphonyRatio: float = 1.0
    similarityToPrev: float = 0.0
    motifAnchorBar: int | None = None


def _clusterNotesForErgonomics(work: list[NoteEvent]) -> list[list[int]]:
    order = sorted(range(len(work)), key=lambda i: (work[i].onsetSec, work[i].midiPitch))
    clusters: list[list[int]] = []
    cur: list[int] = [order[0]]
    tRef = work[order[0]].onsetSec
    for idx in order[1:]:
        if work[idx].onsetSec - tRef <= 0.032:
            cur.append(idx)
        else:
            cur.sort(key=lambda i: work[i].midiPitch)
            clusters.append(cur)
            cur = [idx]
            tRef = work[idx].onsetSec
    cur.sort(key=lambda i: work[i].midiPitch)
    clusters.append(cur)
    return clusters


def _splitParallelOctaveRuns(
    work: list[NoteEvent],
    clusters: list[list[int]],
    cTimes: list[float],
) -> int:
    nCl = len(clusters)
    isOct = [
        len(cl) == 2
        and (
            11 <= (work[cl[1]].midiPitch - work[cl[0]].midiPitch) <= 13
            or 23 <= (work[cl[1]].midiPitch - work[cl[0]].midiPitch) <= 25
        )
        for cl in clusters
    ]
    fixed = 0
    i = 0
    while i < nCl:
        if not isOct[i]:
            i += 1
            continue
        j = i + 1
        while j < nCl and isOct[j]:
            dt = cTimes[j] - cTimes[j - 1]
            dp = work[clusters[j][1]].midiPitch - work[clusters[j - 1][1]].midiPitch
            if dt <= 0.17 and 1 <= abs(dp) <= 4:
                j += 1
            else:
                break
        if j - i >= 3:
            fixed += _applyOctaveRunSplit(work, clusters, cTimes, i, j)
        i = max(i + 1, j)
    return fixed


def _applyOctaveRunSplit(
    work: list[NoteEvent],
    clusters: list[list[int]],
    cTimes: list[float],
    i: int,
    j: int,
) -> int:
    iois = [cTimes[k] - cTimes[k - 1] for k in range(i + 1, j)]
    durTgt = max(0.035, min(0.22, 0.95 * (float(np.median(iois)) if iois else 0.08)))
    fixed = 0
    for k in range(i, j):
        loIdx, hiIdx = clusters[k][0], clusters[k][1]
        if work[loIdx].instrumentId != "piano_lh" or work[hiIdx].instrumentId != "piano_rh":
            work[loIdx] = work[loIdx].model_copy(update={"instrumentId": "piano_lh"})
            work[hiIdx] = work[hiIdx].model_copy(update={"instrumentId": "piano_rh"})
            fixed += 1
        tAvg = round(0.5 * (work[loIdx].onsetSec + work[hiIdx].onsetSec), 4)
        for idxPair in (loIdx, hiIdx):
            if work[idxPair].durationSec < 0.035 or abs(work[idxPair].onsetSec - tAvg) > 0.008:
                work[idxPair] = work[idxPair].model_copy(
                    update={
                        "onsetSec": tAvg,
                        "offsetSec": round(max(tAvg + 0.030, max(work[idxPair].offsetSec, tAvg + durTgt)), 4),
                    }
                )
    return fixed


def _repairIsolatedHandFlips(work: list[NoteEvent], clusters: list[list[int]], i: int, j: int, dirs: list[int]) -> int:
    domDir = 1 if sum(dirs) >= 0 else -1
    if sum(1 for d in dirs if d == domDir) / float(len(dirs)) < 0.78:
        return 0
    flips = 0
    for k in range(i + 1, j - 1):
        idxN = clusters[k][0]
        prevH = work[clusters[k - 1][0]].instrumentId
        if prevH == work[clusters[k + 1][0]].instrumentId and work[idxN].instrumentId != prevH:
            work[idxN] = work[idxN].model_copy(update={"instrumentId": prevH})
            flips += 1
    return flips


def _smoothMonophonicScaleHandFlips(
    work: list[NoteEvent],
    clusters: list[list[int]],
    cTimes: list[float],
) -> int:
    nCl = len(clusters)
    flips = 0
    i = 0
    while i < nCl:
        if len(clusters[i]) != 1:
            i += 1
            continue
        j = i + 1
        dirs: list[int] = []
        while j < nCl and len(clusters[j]) == 1:
            dt = cTimes[j] - cTimes[j - 1]
            dp = work[clusters[j][0]].midiPitch - work[clusters[j - 1][0]].midiPitch
            if dt <= 0.14 and 1 <= abs(dp) <= 3:
                dirs.append(1 if dp > 0 else -1)
                j += 1
            else:
                break
        if j - i >= 6 and dirs:
            flips += _repairIsolatedHandFlips(work, clusters, i, j, dirs)
        i = max(i + 1, j)
    return flips


def _enforceScalarRunErgonomics(
    notes: list[NoteEvent],
    isTwoHandPiano: bool,
) -> tuple[list[NoteEvent], int, int]:
    """Generalized Populis Scalar-Run & Two-Hand Ergonomics Engine."""
    if not notes or not isTwoHandPiano:
        return notes, 0, 0
    work = [n.model_copy() for n in notes]
    clusters = _clusterNotesForErgonomics(work)
    cTimes = [float(np.mean([work[i].onsetSec for i in cl])) for cl in clusters]
    octFixed = _splitParallelOctaveRuns(work, clusters, cTimes)
    flipsFixed = _smoothMonophonicScaleHandFlips(work, clusters, cTimes)
    work.sort(key=lambda n: (n.onsetSec, n.instrumentId, -n.midiPitch))
    return work, octFixed, flipsFixed


def _inferGridFromDensity(maxInstPerBeat: float) -> str:
    if 4.9 <= maxInstPerBeat <= 7.2:
        return "1/24"
    if maxInstPerBeat > 7.2:
        return "1/32"
    if 2.65 <= maxInstPerBeat <= 3.45:
        return "1/12"
    return "1/16"


def _barChromaAndInstGroups(bNotes: list[NoteEvent]) -> tuple[np.ndarray, dict[str, int], dict[str, list[NoteEvent]]]:
    chroma = np.zeros(12, dtype=np.float64)
    instCounts: dict[str, int] = {}
    byInst: dict[str, list[NoteEvent]] = {}
    for n in bNotes:
        rD = float(n.rawDurationSec) if n.rawDurationSec is not None else float(n.durationSec)
        rV = int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity)
        chroma[n.midiPitch % 12] += float(max(0.05, rD)) * (0.5 + rV / 127.0)
        instCounts[n.instrumentId] = instCounts.get(n.instrumentId, 0) + 1
        byInst.setdefault(n.instrumentId, []).append(n)
    cNorm = float(np.linalg.norm(chroma))
    if cNorm > 1e-9:
        chroma /= cNorm
    return chroma, instCounts, byInst


def _countInstClusterAttacks(grpS: list[NoteEvent]) -> int:
    if not grpS:
        return 0
    nCl, t0 = 1, grpS[0].onsetSec
    for n in grpS[1:]:
        if n.onsetSec - t0 > 0.032:
            nCl += 1
            t0 = n.onsetSec
    return nCl


def _computeBarThematicFeatures(
    bNotes: list[NoteEvent],
    beatsPerBar: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, tuple[int, float, float]]:
    if not bNotes:
        return np.zeros(16), np.zeros(12), np.zeros(4), "1/16", (0, 0.5, 0.0)

    chroma, _instCounts, byInst = _barChromaAndInstGroups(bNotes)
    instIois: list[float] = []
    maxInstClusters = 0
    for grp in byInst.values():
        grpS = sorted(grp, key=lambda x: x.onsetSec)
        maxInstClusters = max(maxInstClusters, _countInstClusterAttacks(grpS))
        for k in range(1, len(grpS)):
            dt = grpS[k].onsetSec - grpS[k - 1].onsetSec
            if dt > 0.025:
                instIois.append(dt)
    maxInstPerBeat = maxInstClusters / float(max(1, beatsPerBar))
    medIoi = float(np.median(instIois)) if instIois else 0.40

    onsetsS = sorted(n.onsetSec for n in bNotes)
    nCl, t0 = 1, onsetsS[0]
    for t in onsetsS[1:]:
        if t - t0 > 0.032:
            nCl += 1
            t0 = t
    polyRatio = len(bNotes) / float(max(1, nCl))

    pitchesOrd = [n.midiPitch for n in sorted(bNotes, key=lambda x: x.onsetSec)]
    slopeNorm = math.tanh((pitchesOrd[-1] - pitchesOrd[0]) / 24.0) if len(pitchesOrd) >= 2 else 0.0
    tex = np.array(
        [min(1.0, maxInstPerBeat / 6.5), min(1.0, medIoi / 0.50), min(1.0, polyRatio / 4.0), 0.5 + 0.5 * slopeNorm],
        dtype=np.float64,
    )
    tNorm = float(np.linalg.norm(tex))
    texUnit = tex / tNorm if tNorm > 1e-9 else tex
    fullV = np.concatenate([0.55 * chroma, 0.45 * texUnit])
    fNorm = float(np.linalg.norm(fullV))
    return (
        fullV / fNorm if fNorm > 1e-9 else fullV,
        chroma,
        texUnit,
        _inferGridFromDensity(maxInstPerBeat),
        (len(bNotes), medIoi, polyRatio),
    )


def _findMotifAnchor(
    mNum: int,
    barVecs: dict[int, np.ndarray],
    barChromas: dict[int, np.ndarray],
    barTexVecs: dict[int, np.ndarray],
    motifGraph: ScoreMotifGraph | None = None,
) -> int | None:
    if mNum < 1 or float(np.linalg.norm(barVecs[mNum])) <= 0.1:
        return None
    bestS = 0.85
    anchor: int | None = None
    cCur, tCur = barChromas[mNum], barTexVecs[mNum]
    earlierOnly = mNum >= 8
    candBars = (
        motifGraph.candidateBarsForMeasure(mNum, minSeparation=4, earlierOnly=earlierOnly)
        if motifGraph is not None
        else ([m for m in range(1, mNum - 3)] if earlierOnly else [m for m in barVecs if abs(m - mNum) >= 4])
    )
    for prevM in candBars:
        sEff = float(np.dot(barVecs[mNum], barVecs[prevM]))
        tSimP = float(np.dot(tCur, barTexVecs[prevM]))
        if tSimP >= 0.94 and float(np.linalg.norm(barChromas[prevM])) > 0.1:
            maxRot = max(float(np.dot(np.roll(cCur, sh), barChromas[prevM])) for sh in range(12))
            if maxRot >= 0.88:
                sEff = max(sEff, 0.55 * maxRot + 0.45 * tSimP)
        if sEff > bestS:
            bestS = sEff
            anchor = prevM
    return anchor


def _clearBarStaccatoGlitches(bIdxs: list[int], workNotes: list[NoteEvent]) -> int:
    """Clear isolated rapid staccato glitches per instrument stream (B20: never cross-instrument nxtDt)."""
    byInst: dict[str, list[int]] = {}
    for idxN in bIdxs:
        byInst.setdefault(workNotes[idxN].instrumentId, []).append(idxN)
    cleared = 0
    for grp in byInst.values():
        grp.sort(key=lambda i: workNotes[i].onsetSec)
        for pos, idxN in enumerate(grp):
            if workNotes[idxN].articulation != "staccato":
                continue
            nxtDt = workNotes[grp[pos + 1]].onsetSec - workNotes[idxN].onsetSec if pos + 1 < len(grp) else 0.5
            if 0.02 < nxtDt <= 0.13 and workNotes[idxN].velocity < 112:
                workNotes[idxN] = workNotes[idxN].model_copy(update={"articulation": "none"})
                cleared += 1
    return cleared


def _clearChainStaccatoGlitches(
    ch: list[int],
    barNotesIdx: dict[int, list[int]],
    workNotes: list[NoteEvent],
) -> int:
    chainIdxs = [i for mNum in ch for i in barNotesIdx.get(mNum, [])]
    if len(chainIdxs) < 24:
        return 0
    nonStacc = sum(1 for i in chainIdxs if workNotes[i].articulation != "staccato")
    if nonStacc / float(len(chainIdxs)) < 0.85:
        return 0
    return sum(_clearBarStaccatoGlitches(barNotesIdx.get(mNum, []), workNotes) for mNum in ch)


def _propagateChainConsensus(
    chains: list[list[int]],
    barInferredGrid: dict[int, str],
    barNotesIdx: dict[int, list[int]],
    descriptors: list[PopulisBarDescriptor],
    workNotes: list[NoteEvent],
) -> tuple[dict[int, str], int]:
    preferredGrids: dict[int, str] = {}
    artGlitchesCleared = 0
    for ch in chains:
        if len(ch) < 2:
            m0 = ch[0]
            anch = descriptors[m0 - 1].motifAnchorBar
            if anch is not None and anch in preferredGrids:
                preferredGrids[m0] = descriptors[m0 - 1].dominantGrid = preferredGrids[anch]
            continue
        votes: dict[str, int] = {}
        for mNum in ch:
            g = barInferredGrid[mNum]
            votes[g] = votes.get(g, 0) + 1
        topGrid, topCnt = max(votes.items(), key=lambda kv: kv[1])
        if topCnt / float(len(ch)) >= 0.55:
            for mNum in ch:
                preferredGrids[mNum] = descriptors[mNum - 1].dominantGrid = topGrid
        if len(ch) >= 3:
            artGlitchesCleared += _clearChainStaccatoGlitches(ch, barNotesIdx, workNotes)

    for desc in descriptors:
        mNum, anch = desc.measureNumber, desc.motifAnchorBar
        if anch is not None and anch in preferredGrids:
            if mNum not in preferredGrids or barInferredGrid.get(mNum) == preferredGrids[anch]:
                preferredGrids[mNum] = desc.dominantGrid = preferredGrids[anch]
    return preferredGrids, artGlitchesCleared


def _indexNotesByBarAndFeatures(
    notes: list[NoteEvent],
    nBars: int,
    beatTimesSec: list[float],
    tempoBpm: float,
    beatsPerBar: int,
) -> tuple[
    dict[int, list[int]],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[int, str],
    dict[int, tuple[int, float, float]],
]:
    barNotesIdx: dict[int, list[int]] = {m: [] for m in range(1, nBars + 1)}
    for idxN, n in enumerate(notes):
        mNum = min(nBars, _noteBarIndex(n.onsetSec, beatTimesSec, tempoBpm, beatsPerBar))
        barNotesIdx.setdefault(mNum, []).append(idxN)
    barVecs: dict[int, np.ndarray] = {}
    barChromas: dict[int, np.ndarray] = {}
    barTexVecs: dict[int, np.ndarray] = {}
    barInferredGrid: dict[int, str] = {}
    barStats: dict[int, tuple[int, float, float]] = {}
    for mNum in range(1, nBars + 1):
        bNotes = [notes[i] for i in barNotesIdx.get(mNum, [])]
        fv, ch, tv, g, st = _computeBarThematicFeatures(bNotes, beatsPerBar)
        barVecs[mNum], barChromas[mNum], barTexVecs[mNum] = fv, ch, tv
        barInferredGrid[mNum], barStats[mNum] = g, st
    return barNotesIdx, barVecs, barChromas, barTexVecs, barInferredGrid, barStats


def _runPopulisNodeConsensus(
    notes: list[NoteEvent],
    nBars: int,
    beatTimesSec: list[float],
    tempoBpm: float,
    beatsPerBar: int,
    suddenBars: set[int],
    motifGraph: ScoreMotifGraph | None = None,
) -> tuple[list[NoteEvent], dict[int, str], list[PopulisBarDescriptor], int]:
    """Populis Node: 16D thematic descriptors, chains, O(1) ScoreMotifGraph reprises, and consensus grids."""
    graph = motifGraph if motifGraph is not None else buildScoreMotifGraph(
        notes=notes, nBars=nBars, beatTimesSec=beatTimesSec, tempoBpm=tempoBpm, beatsPerBar=beatsPerBar,
    )
    barNotesIdx, barVecs, barChromas, barTexVecs, barInferredGrid, barStats = _indexNotesByBarAndFeatures(
        notes, nBars, beatTimesSec, tempoBpm, beatsPerBar,
    )

    descriptors: list[PopulisBarDescriptor] = []
    chains: list[list[int]] = []
    curChain: list[int] = []
    chainId = 0
    for mNum in range(1, nBars + 1):
        simPrev = 0.0
        if mNum > 1 and (mNum - 1) not in suddenBars:
            simPrev = max(
                float(np.dot(barVecs[mNum], barVecs[mNum - 1])),
                0.92 * float(np.dot(barTexVecs[mNum], barTexVecs[mNum - 1])),
            )
        if curChain and (mNum - 1) not in suddenBars and simPrev >= 0.80:
            curChain.append(mNum)
        else:
            if curChain:
                chains.append(curChain)
                chainId += 1
            curChain = [mNum]
        nc, mioi, pr = barStats[mNum]
        descriptors.append(
            PopulisBarDescriptor(
                measureNumber=mNum,
                chainId=chainId,
                dominantGrid=barInferredGrid[mNum],
                noteCount=nc,
                medianIoiSec=round(mioi, 4),
                polyphonyRatio=round(pr, 2),
                similarityToPrev=round(simPrev, 3),
                motifAnchorBar=_findMotifAnchor(mNum, barVecs, barChromas, barTexVecs, motifGraph=graph),
            )
        )
    if curChain:
        chains.append(curChain)

    workNotes = [n.model_copy() for n in notes]
    preferredGrids, artCleared = _propagateChainConsensus(
        chains, barInferredGrid, barNotesIdx, descriptors, workNotes
    )
    return workNotes, preferredGrids, descriptors, artCleared
