from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import ConfigDict, Field

from engine.conductor.TempoWaveSmoother import _noteBarIndex
from engine.coupled.ScoreMotifGraph import ScoreMotifGraph, buildScoreMotifGraph
from engine.Schema import CamelModel, NoteEvent

GridLabel = Literal["1/16", "1/12", "1/24", "1/32"]
ONSET_CLUSTER_WINDOW_SEC: float = 0.032
GRID_PRIORITY: dict[str, int] = {"1/16": 0, "1/12": 1, "1/24": 2, "1/32": 3}


class PopulisBarDescriptor(CamelModel):
    model_config = ConfigDict(**{**CamelModel.model_config, "validate_assignment": True})

    measureNumber: int = Field(ge=1)
    chainId: int = Field(ge=0)
    dominantGrid: GridLabel = "1/16"
    noteCount: int = Field(default=0, ge=0)
    medianIoiSec: float = Field(default=0.25, ge=0.0, allow_inf_nan=False)
    polyphonyRatio: float = Field(default=1.0, ge=0.0, allow_inf_nan=False)
    similarityToPrev: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    motifAnchorBar: int | None = Field(default=None, ge=1)


def _validateNoteTimesFinite(notes: list[NoteEvent]) -> None:
    for n in notes:
        if not math.isfinite(n.onsetSec) or not math.isfinite(n.offsetSec):
            raise ValueError(f"Non-finite note timing: onset={n.onsetSec}, offset={n.offsetSec}")
        if n.rawDurationSec is not None and not math.isfinite(n.rawDurationSec):
            raise ValueError(f"Non-finite rawDurationSec: {n.rawDurationSec}")


def _clusterIndicesByOnset(
    notes: list[NoteEvent],
    indices: list[int],
    windowSec: float = ONSET_CLUSTER_WINDOW_SEC,
) -> list[list[int]]:
    if not indices:
        return []
    order = sorted(indices, key=lambda i: (notes[i].onsetSec, notes[i].midiPitch))
    clusters: list[list[int]] = []
    cur: list[int] = [order[0]]
    tRef = notes[order[0]].onsetSec
    for idx in order[1:]:
        if notes[idx].onsetSec - tRef <= windowSec:
            cur.append(idx)
        else:
            cur.sort(key=lambda i: notes[i].midiPitch)
            clusters.append(cur)
            cur = [idx]
            tRef = notes[idx].onsetSec
    cur.sort(key=lambda i: notes[i].midiPitch)
    clusters.append(cur)
    return clusters


def _clusterNotesForErgonomics(work: list[NoteEvent]) -> list[list[int]]:
    return _clusterIndicesByOnset(work, list(range(len(work))))


def _resolveTwoStaffPair(work: list[NoteEvent]) -> tuple[str, str] | None:
    insts = {n.instrumentId for n in work}
    if "piano_lh" in insts or "piano_rh" in insts:
        return "piano_lh", "piano_rh"
    for inst in sorted(insts):
        if inst.endswith("_lh"):
            return inst, f"{inst[:-3]}_rh"
        if inst.endswith("_rh"):
            return f"{inst[:-3]}_lh", inst
    return None


def _splitParallelOctaveRuns(
    work: list[NoteEvent],
    clusters: list[list[int]],
    cTimes: list[float],
    lhId: str,
    rhId: str,
) -> int:
    nCl = len(clusters)
    isOct = [
        len(cl) == 2 and (work[cl[1]].midiPitch - work[cl[0]].midiPitch) in (12, 24)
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
            dpHi = work[clusters[j][1]].midiPitch - work[clusters[j - 1][1]].midiPitch
            dpLo = work[clusters[j][0]].midiPitch - work[clusters[j - 1][0]].midiPitch
            if dt <= 0.17 and dpHi == dpLo and 1 <= abs(dpHi) <= 4:
                j += 1
            else:
                break
        if j - i >= 3:
            interval = work[clusters[i][1]].midiPitch - work[clusters[i][0]].midiPitch
            handsInRun = {work[idx].instrumentId for k in range(i, j) for idx in clusters[k]}
            if interval == 24 or len(handsInRun) > 1:
                fixed += _applyOctaveRunSplit(work, clusters, cTimes, i, j, lhId, rhId)
        i = max(i + 1, j)
    return fixed


def _applyOctaveRunSplit(
    work: list[NoteEvent],
    clusters: list[list[int]],
    cTimes: list[float],
    i: int,
    j: int,
    lhId: str,
    rhId: str,
) -> int:
    iois = [cTimes[k] - cTimes[k - 1] for k in range(i + 1, j)]
    durTgt = max(0.035, min(0.22, 0.95 * (float(np.median(iois)) if iois else 0.08)))
    fixed = 0
    for k in range(i, j):
        loIdx, hiIdx = clusters[k][0], clusters[k][1]
        if work[loIdx].instrumentId != lhId or work[hiIdx].instrumentId != rhId:
            work[loIdx] = work[loIdx].model_copy(update={"instrumentId": lhId})
            work[hiIdx] = work[hiIdx].model_copy(update={"instrumentId": rhId})
            fixed += 1
        tAvg = round(0.5 * (work[loIdx].onsetSec + work[hiIdx].onsetSec), 4)
        nextStart = cTimes[k + 1] - 0.005 if k + 1 < len(cTimes) else None
        for idxPair in (loIdx, hiIdx):
            if work[idxPair].durationSec < 0.035 or abs(work[idxPair].onsetSec - tAvg) > 0.008:
                candOff = max(tAvg + 0.030, max(work[idxPair].offsetSec, tAvg + durTgt))
                if nextStart is not None:
                    candOff = min(candOff, max(tAvg + 0.015, nextStart))
                newOff = round(max(tAvg + 0.005, candOff), 4)
                work[idxPair] = work[idxPair].model_copy(update={"onsetSec": tAvg, "offsetSec": newOff})
    return fixed


def _repairIsolatedHandFlips(work: list[NoteEvent], clusters: list[list[int]], i: int, j: int, dirs: list[int]) -> int:
    domDir = 1 if sum(dirs) >= 0 else -1
    if sum(1 for d in dirs if d == domDir) / float(len(dirs)) < 0.78:
        return 0
    origHands = [work[clusters[k][0]].instrumentId for k in range(i, j)]
    if len(origHands) >= 4:
        altCount = sum(1 for m in range(1, len(origHands)) if origHands[m] != origHands[m - 1])
        if altCount / float(len(origHands) - 1) >= 0.70:
            return 0
    flips = 0
    for m in range(1, len(origHands) - 1):
        if origHands[m - 1] == origHands[m + 1] and origHands[m] != origHands[m - 1]:
            idxN = clusters[i + m][0]
            work[idxN] = work[idxN].model_copy(update={"instrumentId": origHands[m - 1]})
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


def _runPairErgonomics(pairNotes: list[NoteEvent], lhId: str, rhId: str) -> tuple[int, int]:
    clusters = _clusterNotesForErgonomics(pairNotes)
    cTimes = [float(np.mean([pairNotes[i].onsetSec for i in cl])) for cl in clusters]
    octFixed = _splitParallelOctaveRuns(pairNotes, clusters, cTimes, lhId, rhId)
    if octFixed > 0:
        clusters = _clusterNotesForErgonomics(pairNotes)
        cTimes = [float(np.mean([pairNotes[i].onsetSec for i in cl])) for cl in clusters]
    return octFixed, _smoothMonophonicScaleHandFlips(pairNotes, clusters, cTimes)


def _enforceScalarRunErgonomics(notes: list[NoteEvent], isTwoHandPiano: bool) -> tuple[list[NoteEvent], int, int]:
    """Generalized Populis Scalar-Run & Two-Hand Ergonomics Engine."""
    _validateNoteTimesFinite(notes)
    if not notes or not isTwoHandPiano:
        return [n.model_copy() for n in notes], 0, 0
    copied = [n.model_copy() for n in notes]
    twoStaff = _resolveTwoStaffPair([n for n in copied if not n.isAdvisoryRedNote])
    if twoStaff is None:
        return copied, 0, 0
    pairSet = {twoStaff[0], twoStaff[1]}
    pairNotes: list[NoteEvent] = []
    otherNotes: list[NoteEvent] = []
    for n in copied:
        (pairNotes if (not n.isAdvisoryRedNote and n.instrumentId in pairSet) else otherNotes).append(n)
    octFixed, flipsFixed = _runPairErgonomics(pairNotes, twoStaff[0], twoStaff[1]) if pairNotes else (0, 0)
    out = pairNotes + otherNotes
    out.sort(key=lambda n: (n.onsetSec, n.instrumentId, -n.midiPitch))
    return out, octFixed, flipsFixed


def _inferGridFromDensity(
    maxInstPerBeat: float,
    ioisSec: list[float] | None = None,
    tempoBpm: float = 120.0,
) -> GridLabel:
    if ioisSec is not None:
        if maxInstPerBeat < 1.5:
            return "1/16"
        spb = 60.0 / max(20.0, float(tempoBpm))
        subIois = [dt for dt in ioisSec if 0.03 * spb < dt <= 0.60 * spb]
        if not subIois:
            return "1/16"
        subdivRatio = spb / float(np.median(subIois))
        if subdivRatio > 7.10:
            return "1/32"
        if 4.95 <= subdivRatio <= 7.10:
            return "1/24" if (float(tempoBpm) < 175.0 or maxInstPerBeat >= 4.75) else "1/16"
        if 2.60 <= subdivRatio <= 3.35:
            return "1/12"
        return "1/16"
    if maxInstPerBeat > 7.2:
        return "1/32"
    if 5.0 <= maxInstPerBeat <= 7.0:
        return "1/24"
    if 2.75 <= maxInstPerBeat <= 3.25:
        return "1/12"
    return "1/16"


def _barChromaAndInstGroups(bNotes: list[NoteEvent]) -> tuple[np.ndarray, dict[str, list[NoteEvent]]]:
    chroma = np.zeros(12, dtype=np.float64)
    byInst: dict[str, list[NoteEvent]] = {}
    for n in bNotes:
        effDur = float(n.durationSec)
        effVel = int(n.velocity)
        chroma[n.midiPitch % 12] += float(max(0.05, effDur)) * (0.5 + effVel / 127.0)
        byInst.setdefault(n.instrumentId, []).append(n)
    cNorm = float(np.linalg.norm(chroma))
    if cNorm > 1e-9:
        chroma /= cNorm
    return chroma, byInst


def _textureSimilarity(tA: np.ndarray, tB: np.ndarray) -> float:
    if float(np.linalg.norm(tA)) <= 1e-9 or float(np.linalg.norm(tB)) <= 1e-9:
        return 0.0
    return float(math.exp(-3.0 * float(np.linalg.norm(tA - tB))))


def _collectInstAttackIois(
    byInst: dict[str, list[NoteEvent]], windowSec: float = ONSET_CLUSTER_WINDOW_SEC,
) -> tuple[int, list[float]]:
    instIois: list[float] = []
    maxInstClusters = 0
    for grp in byInst.values():
        grpClusters = _clusterIndicesByOnset(grp, list(range(len(grp))), windowSec=windowSec)
        maxInstClusters = max(maxInstClusters, len(grpClusters))
        cOnsets = [float(np.mean([grp[i].onsetSec for i in cl])) for cl in grpClusters]
        for k in range(1, len(cOnsets)):
            dt = cOnsets[k] - cOnsets[k - 1]
            if dt > 0.020:
                instIois.append(dt)
    return maxInstClusters, instIois


def _computeBarThematicFeatures(
    bNotes: list[NoteEvent],
    beatsPerBar: int,
    tempoBpm: float = 120.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, GridLabel, tuple[int, float, float]]:
    if beatsPerBar <= 0 or not math.isfinite(tempoBpm) or tempoBpm <= 0.0:
        raise ValueError(f"Invalid beatsPerBar={beatsPerBar} or tempoBpm={tempoBpm}")
    effNotes = [n for n in bNotes if not n.isAdvisoryRedNote]
    _validateNoteTimesFinite(effNotes)
    if not effNotes:
        return np.zeros(16), np.zeros(12), np.zeros(4), "1/16", (0, 0.5, 0.0)

    spb = 60.0 / float(tempoBpm)
    clusterWin = min(ONSET_CLUSTER_WINDOW_SEC, 0.08 * spb)
    chroma, byInst = _barChromaAndInstGroups(effNotes)
    maxInstClusters, instIois = _collectInstAttackIois(byInst, windowSec=clusterWin)
    maxInstPerBeat = maxInstClusters / float(beatsPerBar)
    medIoi = float(np.median(instIois)) if instIois else min(0.40, spb)

    allClusters = _clusterIndicesByOnset(effNotes, list(range(len(effNotes))), windowSec=clusterWin)
    polyRatio = len(effNotes) / float(max(1, len(allClusters)))
    cMeanPitches = [float(np.mean([effNotes[i].midiPitch for i in cl])) for cl in allClusters]
    slopeNorm = math.tanh((cMeanPitches[-1] - cMeanPitches[0]) / 24.0) if len(cMeanPitches) >= 2 else 0.0
    texRaw = np.array(
        [
            min(1.0, maxInstPerBeat / 8.0),
            min(1.0, medIoi / spb),
            min(1.0, polyRatio / 4.0),
            0.5 + 0.5 * slopeNorm,
        ],
        dtype=np.float64,
    )
    fullV = np.concatenate([0.55 * chroma, 0.45 * texRaw])
    fNorm = float(np.linalg.norm(fullV))
    grid = _inferGridFromDensity(maxInstPerBeat, ioisSec=instIois, tempoBpm=tempoBpm)
    return (
        fullV / fNorm if fNorm > 1e-9 else fullV,
        chroma,
        texRaw,
        grid,
        (len(effNotes), medIoi, polyRatio),
    )


def _motifCandidateBars(mNum: int, barVecs: dict[int, np.ndarray], motifGraph: ScoreMotifGraph | None) -> list[int]:
    earlierOnly = mNum >= 8
    if motifGraph is not None:
        return list(motifGraph.candidateBarsForMeasure(mNum, minSeparation=4, earlierOnly=earlierOnly))
    return list(range(1, mNum - 3)) if earlierOnly else [m for m in barVecs if abs(m - mNum) >= 4]


def _scoreMotifCandidate(cCur: np.ndarray, tCur: np.ndarray, cPrev: np.ndarray, tPrev: np.ndarray) -> float:
    tSimP = _textureSimilarity(tCur, tPrev)
    sEff = 0.55 * float(np.dot(cCur, cPrev)) + 0.45 * tSimP
    if tSimP >= 0.94 and float(np.linalg.norm(cPrev)) > 0.1:
        maxRot = max(float(np.dot(np.roll(cCur, sh), cPrev)) for sh in range(12))
        if maxRot >= 0.88:
            sEff = max(sEff, 0.55 * maxRot + 0.45 * tSimP)
    return sEff


def _findMotifAnchor(
    mNum: int, barVecs: dict[int, np.ndarray], barChromas: dict[int, np.ndarray],
    barTexVecs: dict[int, np.ndarray], motifGraph: ScoreMotifGraph | None = None,
) -> int | None:
    if mNum < 1 or mNum not in barVecs or float(np.linalg.norm(barVecs[mNum])) <= 0.1:
        return None
    bestS, anchor = 0.85, None
    cCur, tCur = barChromas[mNum], barTexVecs[mNum]
    for prevM in _motifCandidateBars(mNum, barVecs, motifGraph):
        if prevM not in barVecs or prevM == mNum:
            continue
        sEff = _scoreMotifCandidate(cCur, tCur, barChromas[prevM], barTexVecs[prevM])
        if sEff > bestS:
            bestS, anchor = sEff, prevM
    return anchor


def _clearInstBarStaccatoGlitches(grp: list[int], workNotes: list[NoteEvent]) -> int:
    chords = _clusterIndicesByOnset(workNotes, grp)
    if not chords:
        return 0
    chordStacc = [[i for i in ch if workNotes[i].articulation == "staccato"] for ch in chords]
    if len(chords) >= 4 and (sum(map(bool, chordStacc)) / float(len(chords))) >= 0.50:
        return 0
    cleared = 0
    for pos, staccIdxs in enumerate(chordStacc):
        if not staccIdxs:
            continue
        tCur = workNotes[chords[pos][0]].onsetSec
        nxtDt = workNotes[chords[pos + 1][0]].onsetSec - tCur if pos + 1 < len(chords) else 0.5
        if 0.02 < nxtDt <= 0.13 and max(workNotes[i].velocity for i in staccIdxs) < 112:
            for idxN in staccIdxs:
                workNotes[idxN] = workNotes[idxN].model_copy(update={"articulation": "none"})
                cleared += 1
    return cleared


def _clearBarStaccatoGlitches(bIdxs: list[int], workNotes: list[NoteEvent]) -> int:
    """Clear isolated rapid staccato glitches per instrument chord-atomically (B20)."""
    byInst: dict[str, list[int]] = {}
    for idxN in bIdxs:
        if not workNotes[idxN].isAdvisoryRedNote:
            byInst.setdefault(workNotes[idxN].instrumentId, []).append(idxN)
    return sum(_clearInstBarStaccatoGlitches(grp, workNotes) for grp in byInst.values())


def _clearChainStaccatoGlitches(
    ch: list[int],
    barNotesIdx: dict[int, list[int]],
    workNotes: list[NoteEvent],
) -> int:
    chainIdxs = [i for mNum in ch for i in barNotesIdx.get(mNum, []) if not workNotes[i].isAdvisoryRedNote]
    if len(chainIdxs) < 24:
        return 0
    nonStacc = sum(1 for i in chainIdxs if workNotes[i].articulation != "staccato")
    if nonStacc / float(len(chainIdxs)) < 0.85:
        return 0
    return sum(_clearBarStaccatoGlitches(barNotesIdx.get(mNum, []), workNotes) for mNum in ch)


def _propagateChainConsensus(
    chains: list[list[int]],
    barInferredGrid: dict[int, GridLabel],
    barNotesIdx: dict[int, list[int]],
    descriptors: list[PopulisBarDescriptor],
    workNotes: list[NoteEvent],
) -> tuple[dict[int, GridLabel], int]:
    preferredGrids: dict[int, GridLabel] = {}
    artGlitchesCleared = 0
    for ch in chains:
        if len(ch) < 2:
            m0 = ch[0]
            anch = descriptors[m0 - 1].motifAnchorBar
            if anch is not None and anch in preferredGrids:
                preferredGrids[m0] = descriptors[m0 - 1].dominantGrid = preferredGrids[anch]
            continue
        votes: dict[GridLabel, int] = {}
        for mNum in ch:
            g = barInferredGrid[mNum]
            votes[g] = votes.get(g, 0) + 1
        topGrid, topCnt = min(votes.items(), key=lambda kv: (-kv[1], GRID_PRIORITY.get(kv[0], 99)))
        if topCnt / float(len(ch)) >= 0.55:
            for mNum in ch:
                preferredGrids[mNum] = descriptors[mNum - 1].dominantGrid = topGrid
        if len(ch) >= 3:
            artGlitchesCleared += _clearChainStaccatoGlitches(ch, barNotesIdx, workNotes)

    for desc in descriptors:
        mNum, anch = desc.measureNumber, desc.motifAnchorBar
        if anch is not None and anch in preferredGrids and mNum not in preferredGrids:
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
    dict[int, GridLabel],
    dict[int, tuple[int, float, float]],
]:
    barNotesIdx: dict[int, list[int]] = {m: [] for m in range(1, nBars + 1)}
    for idxN, n in enumerate(notes):
        if n.isAdvisoryRedNote:
            continue
        mNum = max(1, min(nBars, _noteBarIndex(n.onsetSec, beatTimesSec, tempoBpm, beatsPerBar)))
        barNotesIdx.setdefault(mNum, []).append(idxN)
    barVecs: dict[int, np.ndarray] = {}
    barChromas: dict[int, np.ndarray] = {}
    barTexVecs: dict[int, np.ndarray] = {}
    barInferredGrid: dict[int, GridLabel] = {}
    barStats: dict[int, tuple[int, float, float]] = {}
    for mNum in range(1, nBars + 1):
        bNotes = [notes[i] for i in barNotesIdx.get(mNum, [])]
        b0, b1 = (mNum - 1) * beatsPerBar, mNum * beatsPerBar
        barBpm = (60.0 * beatsPerBar) / (beatTimesSec[b1] - beatTimesSec[b0]) if (b1 < len(beatTimesSec) and (beatTimesSec[b1] - beatTimesSec[b0]) >= 0.25) else tempoBpm
        fv, ch, tv, g, st = _computeBarThematicFeatures(bNotes, beatsPerBar, tempoBpm=barBpm)
        barVecs[mNum], barChromas[mNum], barTexVecs[mNum] = fv, ch, tv
        barInferredGrid[mNum], barStats[mNum] = g, st
    return barNotesIdx, barVecs, barChromas, barTexVecs, barInferredGrid, barStats


def _adjacentBarSimilarity(
    mNum: int,
    barChromas: dict[int, np.ndarray],
    barTexVecs: dict[int, np.ndarray],
    barInferredGrid: dict[int, GridLabel],
) -> float:
    cSim = float(np.dot(barChromas[mNum], barChromas[mNum - 1]))
    tSim = _textureSimilarity(barTexVecs[mNum], barTexVecs[mNum - 1])
    simPrev = 0.55 * cSim + 0.45 * tSim
    if barInferredGrid[mNum] == barInferredGrid[mNum - 1] and tSim >= 0.88:
        simPrev = max(simPrev, 0.85 * tSim)
    return min(1.0, max(0.0, simPrev))


def _buildPopulisChainsAndDescriptors(
    nBars: int, barVecs: dict[int, np.ndarray], barChromas: dict[int, np.ndarray],
    barTexVecs: dict[int, np.ndarray], barInferredGrid: dict[int, GridLabel],
    barStats: dict[int, tuple[int, float, float]], suddenBars: set[int], graph: ScoreMotifGraph,
) -> tuple[list[list[int]], list[PopulisBarDescriptor]]:
    descriptors: list[PopulisBarDescriptor] = []
    chains: list[list[int]] = []
    curChain: list[int] = []
    chainId = 0
    for mNum in range(1, nBars + 1):
        simPrev = (
            _adjacentBarSimilarity(mNum, barChromas, barTexVecs, barInferredGrid)
            if (mNum > 1 and (mNum - 1) not in suddenBars)
            else 0.0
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
                measureNumber=mNum, chainId=chainId, dominantGrid=barInferredGrid[mNum],
                noteCount=nc, medianIoiSec=round(mioi, 4), polyphonyRatio=round(pr, 2),
                similarityToPrev=round(simPrev, 3),
                motifAnchorBar=_findMotifAnchor(mNum, barVecs, barChromas, barTexVecs, motifGraph=graph),
            )
        )
    if curChain:
        chains.append(curChain)
    return chains, descriptors


def _runPopulisNodeConsensus(
    notes: list[NoteEvent], nBars: int, beatTimesSec: list[float], tempoBpm: float,
    beatsPerBar: int, suddenBars: set[int], motifGraph: ScoreMotifGraph | None = None,
) -> tuple[list[NoteEvent], dict[int, GridLabel], list[PopulisBarDescriptor], int]:
    """Populis Node: 16D thematic descriptors, chains, O(1) ScoreMotifGraph reprises, and consensus grids."""
    if nBars < 0 or beatsPerBar <= 0 or not math.isfinite(tempoBpm) or tempoBpm <= 0.0:
        raise ValueError(f"Invalid Populis args: nBars={nBars}, beatsPerBar={beatsPerBar}, tempoBpm={tempoBpm}")
    _validateNoteTimesFinite(notes)
    if nBars == 0:
        return [n.model_copy() for n in notes], {}, [], 0
    blackNotes = [n for n in notes if not n.isAdvisoryRedNote]
    graph = motifGraph if motifGraph is not None else buildScoreMotifGraph(
        notes=blackNotes, nBars=nBars, beatTimesSec=beatTimesSec, tempoBpm=tempoBpm, beatsPerBar=beatsPerBar,
    )
    barNotesIdx, barVecs, barChromas, barTexVecs, barInferredGrid, barStats = _indexNotesByBarAndFeatures(
        notes, nBars, beatTimesSec, tempoBpm, beatsPerBar,
    )
    chains, descriptors = _buildPopulisChainsAndDescriptors(
        nBars, barVecs, barChromas, barTexVecs, barInferredGrid, barStats, suddenBars, graph,
    )
    workNotes = [n.model_copy() for n in notes]
    preferredGrids, artCleared = _propagateChainConsensus(
        chains, barInferredGrid, barNotesIdx, descriptors, workNotes
    )
    return workNotes, preferredGrids, descriptors, artCleared
