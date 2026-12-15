from __future__ import annotations

import math

import numpy as np

from engine.calibration.DeTailStore import DeTailStore
from engine.Config import CQTConfig
from engine.dna.BarPackerFeatures import (
    _buildBasis1,
    _buildBasis2,
    _buildBasis3,
    _diatonicPcsForKey,
    computeRelRegisterNorm,
)
from engine.dna.BitstringCodec import encodeBitstringU64, encodeMortonU24
from engine.dna.LaplaceShard import extractLaplaceShard
from engine.dna.Schema import BarFootprintNode
from engine.Schema import (
    CandidateNoteGraph,
    DeTailRecord,
    InstrumentationPreset,
    InstrumentSpec,
    NoteEvent,
)
from engine.spectral.CQTNMF import computePhaseInvariantCqt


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


def _interpBeatTime(bts: list[float], beatPos: float, fallbackSpb: float) -> float:
    """Linearly interpolate wall-clock seconds at a fractional beat position (eliminates 7/8 & 13/16 drift)."""
    if not bts:
        return max(0.0, beatPos * fallbackSpb)
    if beatPos <= 0.0:
        return bts[0]
    lastIdx = len(bts) - 1
    if beatPos >= float(lastIdx):
        tailSpb = (bts[lastIdx] - bts[max(0, lastIdx - 1)]) if lastIdx > 0 else fallbackSpb
        return bts[lastIdx] + (beatPos - float(lastIdx)) * float(np.clip(tailSpb, 0.15, 2.5))
    lo = int(math.floor(beatPos))
    frac = beatPos - float(lo)
    return bts[lo] + frac * (bts[lo + 1] - bts[lo])


def _resolveFractionalDownbeats(
    graph: CandidateNoteGraph,
    nBeats: int,
    beatsPerBar: float,
) -> list[float]:
    if graph.downbeatBeatIndices:
        dbPos = [float(i) for i in graph.downbeatBeatIndices if float(i) < float(nBeats)]
    else:
        step = max(0.25, float(beatsPerBar))
        dbPos = []
        pos = 0.0
        while pos < float(nBeats) - 1e-6:
            dbPos.append(pos)
            pos += step
    if dbPos and dbPos[0] > 1e-6:
        dbPos = [0.0] + dbPos
    return dbPos


def _buildDynamicBarWindows(
    graph: CandidateNoteGraph,
    beatsPerBar: float,
    secPerBeat: float,
    totalSec: float,
) -> list[tuple[int, float, float, float]]:
    bts = [float(b) for b in graph.beatTimesSec]
    step = max(0.25, float(beatsPerBar))
    dbPos = _resolveFractionalDownbeats(graph, len(bts), step)

    windows: list[tuple[int, float, float, float]] = []
    for idxI, bStartPos in enumerate(dbPos):
        t0W = 0.0 if idxI == 0 else _interpBeatTime(bts, bStartPos, secPerBeat)
        if idxI + 1 < len(dbPos):
            bEndPos = dbPos[idxI + 1]
            t1W = _interpBeatTime(bts, bEndPos, secPerBeat)
            nB = max(0.25, bEndPos - bStartPos)
        else:
            prevPos = max(0.0, bStartPos - step)
            if bStartPos > 1e-6:
                localSpb = (_interpBeatTime(bts, bStartPos, secPerBeat) - _interpBeatTime(bts, prevPos, secPerBeat)) / max(0.25, bStartPos - prevPos)
            else:
                localSpb = secPerBeat
            localSpb = float(np.clip(localSpb, 0.15, 2.5))
            t1W = max(totalSec, _interpBeatTime(bts, bStartPos, localSpb) + step * localSpb)
            nB = step
        if t1W <= t0W + 0.05:
            continue
        spbW = max(0.15, (t1W - t0W) / float(nB))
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
    if len(graph.beatTimesSec) >= max(4, int(math.ceil(beatsPerBar))):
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
    vObsPrecomputed: np.ndarray | None = None,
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
    if vObsPrecomputed is not None and barAudioSlices is None:
        fps = float(ccfg.sampleRate) / float(ccfg.hopLength)
        f0 = max(0, min(vObsPrecomputed.shape[1] - 1, int(round(t0 * fps))))
        f1 = max(f0 + 1, min(vObsPrecomputed.shape[1], int(round(t1 * fps))))
        if f1 > f0:
            return seg, np.asarray(vObsPrecomputed[:, f0:f1], dtype=np.float64)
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
    b3 = _buildBasis3(spec, instNotes, recMap)
    relReg = computeRelRegisterNorm([n.midiPitch for n in instNotes], spec)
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
        relRegisterNorm=round(relReg, 4),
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
    vObsPrecomputed: np.ndarray | None = None,
) -> list[BarFootprintNode]:
    """Pack every active (measure, instrument) into a 3-Basis + Laplace BarFootprintNode."""
    ccfg = cqtCfg or CQTConfig(sampleRate=sampleRate)
    secPerBeat = 60.0 / max(20.0, float(graph.tempoBpm))
    beatsPerBar = graph.timeSigNum * (4.0 / graph.timeSigDen)
    barSec = beatsPerBar * secPerBeat
    totalSec = max(graph.durationSec, max((n.offsetSec for n in graph.notes), default=barSec))
    totalBars = max(1, int(math.ceil(totalSec / max(1e-4, barSec))))
    globalDiatonicPcs = _diatonicPcsForKey(graph.keyFifths, graph.keyMode)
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
        localKey = graph.barLocalKeys.get(mNum)
        diatonicPcs = _diatonicPcsForKey(localKey[0], localKey[1]) if localKey is not None else globalDiatonicPcs
        barAudio, barCqt = _extractBarAudioAndCqt(
            mNum, t0, t1, audio, sampleRate, ccfg, barAudioSlices, vObsPrecomputed=vObsPrecomputed
        )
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
