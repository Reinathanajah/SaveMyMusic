from __future__ import annotations

from bisect import bisect_right
import logging
import math
import sqlite3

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
from engine.dna.Schema import BarFootprintNode, Basis3SoundVector, LaplaceComplexShard
from engine.Schema import (
    CandidateNoteGraph,
    DeTailRecord,
    InstrumentationPreset,
    InstrumentSpec,
    NoteEvent,
)
from engine.SchemaBase import isAdvisoryNote
from engine.spectral.CQTNMF import computePhaseInvariantCqt
from engine.structure.BarGridSSOT import (
    CanonicalBarWindow,
    _resolveBeatStepForMeter,
    beatsPerBarForMeter,
    buildCanonicalBarWindows,
    interpBeatTime,
    resolveCanonicalDownbeats,
)


logger = logging.getLogger(__name__)

_TERNARY_LOG_RATIOS: tuple[float, ...] = (
    math.log(1.0 / 12.0),
    math.log(1.0 / 6.0),
    math.log(1.0 / 3.0),
    math.log(2.0 / 3.0),
)
_BINARY_LOG_RATIOS: tuple[float, ...] = (
    math.log(1.0 / 16.0),
    math.log(1.0 / 8.0),
    math.log(1.0 / 4.0),
    math.log(1.0 / 2.0),
    math.log(3.0 / 4.0),
    math.log(1.0),
    math.log(1.5),
    math.log(2.0),
)
_TERNARY_LOG_TOL: float = 0.105


def _isTernaryBeatRatio(ratio: float) -> bool:
    logR = math.log(ratio)
    errTern = min(abs(logR - ref) for ref in _TERNARY_LOG_RATIOS)
    errBin = min(abs(logR - ref) for ref in _BINARY_LOG_RATIOS)
    return errTern <= _TERNARY_LOG_TOL and errTern < errBin


def estimateBarTripletRatioFromNotes(seq: list[NoteEvent], secPerBeat: float) -> float:
    """Tempo-agnostic IOI-based ternary/tuplet subdivision fraction in [0.0, 1.0]."""
    spb = float(secPerBeat)
    if (not math.isfinite(spb)) or spb <= 1e-4 or len(seq) < 3:
        return 0.0
    from engine.conductor.ChordClusterSSOT import clusterNotesByOnset

    onsets = sorted(float(n.onsetSec) for n in seq)
    clusters = [cl[0] for cl in clusterNotesByOnset(onsets, 0.035, localSpb=spb, onsetKey=float)]
    if len(clusters) < 3:
        return 0.0
    ternaryDur = 0.0
    totalDur = 0.0
    for i in range(len(clusters) - 1):
        ratio = (clusters[i + 1] - clusters[i]) / spb
        if ratio < 0.06:
            continue
        totalDur += ratio
        if _isTernaryBeatRatio(ratio):
            ternaryDur += ratio
    if totalDur <= 1e-6:
        return 0.0
    return float(np.clip(ternaryDur / totalDur, 0.0, 1.0))


def _loadDetailRecordMap(
    store: DeTailStore | None,
    presetName: str,
    dynamicKey: str,
    cqtCfg: CQTConfig | None = None,
) -> dict[tuple[str, int], DeTailRecord]:
    if store is None:
        return {}
    try:
        _, _, recs, _ = store.loadBasisMatrix(presetName, dynamic=dynamicKey, cqtCfg=cqtCfg)
        return {(r.instrumentId, r.midiPitch): r for r in recs}
    except (RuntimeError, sqlite3.OperationalError) as exc:
        msg = str(exc)
        if "No calibration templates found" in msg or "no such table" in msg.lower():
            logger.warning(
                "DeTailStore uncalibrated for preset='%s', dynamic='%s'; using empty record map: %s",
                presetName,
                dynamicKey,
                msg,
            )
            return {}
        raise


def _quarterScaleForBarWindows(graph: CandidateNoteGraph, beatsPerBar: float) -> float:
    """Convert `CanonicalBarWindow.actualBeatsInBar` (dotted-quarter/eighth/quarter step) to quarter-note units."""
    secPerBeat = 60.0 / max(20.0, float(graph.tempoBpm))
    cleanBeats = [float(b) for b in graph.beatTimesSec if math.isfinite(float(b)) and float(b) >= 0.0]
    nominalBeatStep = _resolveBeatStepForMeter(graph.timeSigNum, graph.timeSigDen, cleanBeats, secPerBeat, None)
    return beatsPerBar / max(0.25, nominalBeatStep)


def _buildTripletCounts(
    graph: CandidateNoteGraph,
    beatsPerBar: float,
    barWindows: list[CanonicalBarWindow] | None = None,
    divisionsPerQuarter: int = 24,
) -> dict[tuple[int, str], list[int]]:
    dpq = max(1, int(divisionsPerQuarter))
    measureDivs = max(1, int(round(beatsPerBar * dpq)))
    barStartDivs: list[int] = []
    totalDivs = 0
    if barWindows:
        qScale = _quarterScaleForBarWindows(graph, beatsPerBar)
        cursor = 0
        for w in barWindows:
            barStartDivs.append(cursor)
            cursor += max(1, int(round(w.actualBeatsInBar * qScale * dpq)))
        totalDivs = cursor
    tripletCounts: dict[tuple[int, str], list[int]] = {}
    for slot in graph.quantizedSlots:
        divPos = max(0, int(slot.startDiv))
        if barStartDivs:
            if divPos >= totalDivs:
                mNum = len(barStartDivs) + ((divPos - totalDivs) // measureDivs) + 1
            else:
                mNum = max(1, bisect_right(barStartDivs, divPos))
        else:
            mNum = (divPos // measureDivs) + 1
        bucket = tripletCounts.setdefault((mNum, slot.instrumentId), [0, 0])
        bucket[1] += 1
        if slot.gridName in ("1/12", "1/24"):
            bucket[0] += 1
    return tripletCounts


def _interpBeatTime(bts: list[float], beatPos: float, fallbackSpb: float) -> float:
    """Linearly interpolate wall-clock seconds at a fractional beat position (SSOT delegate)."""
    return interpBeatTime(bts, beatPos, fallbackSpb)


def _resolveFractionalDownbeats(
    graph: CandidateNoteGraph,
    nBeats: int,
    beatsPerBar: float,
) -> list[float]:
    return resolveCanonicalDownbeats(graph.downbeatBeatIndices, nBeats, beatsPerBar)


def _buildDynamicBarWindows(
    graph: CandidateNoteGraph,
    beatsPerBar: float,
    secPerBeat: float,
    totalSec: float,
) -> list[CanonicalBarWindow]:
    meterBpb = beatsPerBarForMeter(graph.timeSigNum, graph.timeSigDen)
    bpbOv = float(beatsPerBar) if abs(float(beatsPerBar) - meterBpb) > 1e-4 else None
    return buildCanonicalBarWindows(
        beatTimesSec=graph.beatTimesSec,
        downbeatBeatIndices=graph.downbeatBeatIndices,
        timeSigNum=graph.timeSigNum,
        timeSigDen=graph.timeSigDen,
        tempoBpm=graph.tempoBpm,
        durationSec=totalSec,
        leadInSec=graph.leadInSec,
        beatsPerBarOverride=bpbOv,
        secPerBeatOverride=secPerBeat,
    )


def _buildBarWindows(
    graph: CandidateNoteGraph,
    beatsPerBar: float,
    barSec: float,
    secPerBeat: float,
    totalSec: float,
    totalBars: int,
) -> list[CanonicalBarWindow]:
    _ = barSec, totalBars
    return _buildDynamicBarWindows(graph, beatsPerBar, secPerBeat, totalSec)


def _sliceBarNotes(
    sortedNotes: list[NoteEvent],
    noteStarts: np.ndarray,
    t0: float,
    t1: float,
    *,
    maxNoteDurSec: float | None = None,
    onsetsOnly: bool = False,
) -> list[NoteEvent]:
    if not sortedNotes:
        return []
    hiIdx = int(np.searchsorted(noteStarts, t1 - 1e-4, side="right"))
    if onsetsOnly:
        loIdx = int(np.searchsorted(noteStarts, t0 - 1e-4, side="left"))
        return [n for n in sortedNotes[loIdx:hiIdx] if t0 - 1e-4 <= n.onsetSec < t1 - 1e-4]
    lookback = (
        float(maxNoteDurSec)
        if maxNoteDurSec is not None
        else max((n.offsetSec - n.onsetSec for n in sortedNotes), default=0.0)
    )
    loIdx = int(np.searchsorted(noteStarts, t0 - lookback - 1e-4, side="left"))
    return [
        n for n in sortedNotes[loIdx:hiIdx]
        if n.onsetSec < t1 - 1e-4 and n.offsetSec > t0 + 1e-4
    ]


def _toMono1d(arr: np.ndarray) -> np.ndarray:
    data = np.asarray(arr)
    if data.ndim not in (1, 2):
        raise ValueError(f"Audio array must be 1D or 2D, got ndim={data.ndim} with shape={data.shape}")
    if data.ndim == 2:
        if data.shape[0] == 0 or data.shape[1] == 0:
            return np.zeros(0, dtype=np.float64)
        channelAxis = 0 if data.shape[0] < data.shape[1] else 1
        return np.mean(data, axis=channelAxis)
    return data


def _slicePrecomputedCqt(
    vObsPrecomputed: np.ndarray | None,
    t0: float,
    t1: float,
    ccfg: CQTConfig,
) -> np.ndarray | None:
    if vObsPrecomputed is None:
        return None
    if vObsPrecomputed.ndim != 2 or vObsPrecomputed.shape[0] != ccfg.nBins:
        raise ValueError(
            f"vObsPrecomputed must have shape ({ccfg.nBins}, T), got {vObsPrecomputed.shape}"
        )
    if vObsPrecomputed.shape[1] == 0:
        return None
    fps = float(ccfg.sampleRate) / float(ccfg.hopLength)
    f0 = int(round(t0 * fps))
    if f0 < 0 or f0 >= vObsPrecomputed.shape[1]:
        return None
    f1 = min(vObsPrecomputed.shape[1], max(f0 + 1, int(round(t1 * fps))))
    cqtSlice = np.asarray(vObsPrecomputed[:, f0:f1], dtype=np.float64)
    if not np.all(np.isfinite(cqtSlice)):
        raise ValueError("vObsPrecomputed slice contains non-finite values (NaN or Inf)")
    return cqtSlice


def _extractAudioSegment(
    mNum: int,
    t0: float,
    t1: float,
    audio: np.ndarray | None,
    sampleRate: int,
    barAudioSlices: dict[int, np.ndarray] | None,
) -> np.ndarray | None:
    seg: np.ndarray | None = None
    if barAudioSlices is not None and mNum in barAudioSlices:
        cand = _toMono1d(barAudioSlices[mNum])
        if len(cand) > 512:
            seg = cand
    if seg is None and audio is not None and len(audio) > 0:
        audArr = _toMono1d(audio)
        a0 = max(0, int(round(t0 * sampleRate)))
        a1 = min(len(audArr), int(round(t1 * sampleRate)))
        if a1 > a0 + 512:
            seg = audArr[a0:a1]
    if seg is None:
        return None
    if not np.all(np.isfinite(seg)):
        raise ValueError(f"Audio segment for bar {mNum} contains non-finite values (NaN or Inf)")
    return None if float(np.max(np.abs(seg))) < 1e-5 else seg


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
    if isinstance(sampleRate, bool) or int(sampleRate) <= 0:
        raise ValueError(f"sampleRate must be > 0, got {sampleRate}")
    if int(sampleRate) != int(ccfg.sampleRate):
        raise ValueError(f"sampleRate ({sampleRate}) must match cqtCfg.sampleRate ({ccfg.sampleRate})")
    seg = _extractAudioSegment(mNum, t0, t1, audio, sampleRate, barAudioSlices)
    if vObsPrecomputed is not None and (barAudioSlices is None or mNum not in barAudioSlices):
        preCqt = _slicePrecomputedCqt(vObsPrecomputed, t0, t1, ccfg)
        if preCqt is not None:
            return seg, preCqt
    if seg is None:
        return None, None
    return seg, computePhaseInvariantCqt(seg, ccfg)


def _canonicalQuarterBasisMeter(
    barSpb: float, timeSigNum: int, timeSigDen: int, beatsPerBar: float,
) -> tuple[float, float]:
    isCompound = int(timeSigDen) == 8 and int(timeSigNum) >= 6 and int(timeSigNum) % 3 == 0
    if isCompound and abs(float(beatsPerBar) - (float(timeSigNum) / 3.0)) <= 0.35:
        return float(barSpb) / 1.5, float(beatsPerBar) * 1.5
    return float(barSpb), float(beatsPerBar)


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
    instOnsetNotes: list[NoteEvent] | None = None,
    symbolicOnly: bool = False,
) -> BarFootprintNode:
    onsetSeq = instNotes if instOnsetNotes is None else instOnsetNotes
    tc = tripletCounts.get((mNum, spec.id))
    refSpb, refBeats = _canonicalQuarterBasisMeter(barSpb, int(graph.timeSigNum), int(graph.timeSigDen), beatsPerBar)
    tripFrac = (
        (tc[0] / float(tc[1]))
        if tc and tc[1] > 0
        else estimateBarTripletRatioFromNotes(onsetSeq, refSpb)
    )
    b1 = _buildBasis1(
        barNotes=onsetSeq, allBarNotes=allBarNotes, barStart=t0,
        secPerBeat=refSpb, beatsPerBar=refBeats,
        diatonicPcs=diatonicPcs, tripletFraction=tripFrac,
    )
    gain = 1.0 if graph.mixerBypassed else float(graph.instrumentGains.get(spec.id, 1.0))
    b2 = _buildBasis2(
        barNotes=instNotes, barStart=t0, barEnd=t1, instId=spec.id,
        hairpins=graph.hairpins, tempoCurves=graph.tempoCurves, mixerGain=gain,
    )
    if symbolicOnly:
        shard = LaplaceComplexShard()
        b3 = Basis3SoundVector()
    else:
        shard = extractLaplaceShard(
            barAudio, sampleRate, instNotes, cqtCfg=ccfg,
            precomputedCqt=barCqt, recMap=recMap, instrumentId=spec.id,
            barStartSec=t0, barEndSec=t1,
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
        noteCount=len(onsetSeq),
        basis1=b1,
        basis2=b2,
        basis3=b3,
        laplaceShard=shard,
        bitstringU64=encodeBitstringU64(b1, b2, b3),
        mortonU24=encodeMortonU24(b1, b2, b3),
        relRegisterNorm=round(relReg, 4),
    )


def _packBarWindowFootprints(
    win: CanonicalBarWindow,
    sortedNotes: list[NoteEvent],
    noteStarts: np.ndarray,
    maxNoteDurSec: float,
    globalDiatonicPcs: set[int],
    tripletCounts: dict[tuple[int, str], list[int]],
    graph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    audio: np.ndarray | None,
    sampleRate: int,
    ccfg: CQTConfig,
    barAudioSlices: dict[int, np.ndarray] | None,
    vObsPrecomputed: np.ndarray | None,
    recMap: dict[tuple[str, int], DeTailRecord],
    pieceId: str,
    styleLabel: str,
    includeEmptyBars: bool,
    symbolicOnly: bool = False,
) -> list[BarFootprintNode]:
    mNum, t0, t1, barSpb, barBeats = win
    allBarNotes = _sliceBarNotes(sortedNotes, noteStarts, t0, t1, maxNoteDurSec=maxNoteDurSec)
    if not allBarNotes and not includeEmptyBars:
        return []
    localKey = graph.barLocalKeys.get(mNum)
    diatonicPcs = _diatonicPcsForKey(localKey[0], localKey[1]) if localKey is not None else globalDiatonicPcs
    barAudio, barCqt = (None, None) if symbolicOnly else _extractBarAudioAndCqt(
        mNum, t0, t1, audio, sampleRate, ccfg, barAudioSlices, vObsPrecomputed=vObsPrecomputed
    )
    barNodes: list[BarFootprintNode] = []
    for spec in preset.instruments:
        instNotes = [n for n in allBarNotes if n.instrumentId == spec.id]
        if not instNotes and not includeEmptyBars:
            continue
        instOnsets = [n for n in instNotes if t0 - 1e-4 <= n.onsetSec < t1 - 1e-4]
        barNodes.append(
            _packInstrumentBarNode(
                spec=spec, instNotes=instNotes, allBarNotes=allBarNotes,
                mNum=mNum, t0=t0, t1=t1, barSpb=barSpb, beatsPerBar=barBeats,
                diatonicPcs=diatonicPcs, tripletCounts=tripletCounts, graph=graph,
                barAudio=barAudio, barCqt=barCqt, sampleRate=sampleRate, ccfg=ccfg,
                recMap=recMap, pieceId=pieceId, styleLabel=styleLabel,
                instOnsetNotes=instOnsets, symbolicOnly=symbolicOnly,
            )
        )
    return barNodes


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
    symbolicOnly: bool = False,
) -> list[BarFootprintNode]:
    """Pack every active (measure, instrument) into a 3-Basis + Laplace BarFootprintNode."""
    ccfg = cqtCfg or CQTConfig(sampleRate=sampleRate)
    secPerBeat = 60.0 / max(20.0, float(graph.tempoBpm))
    beatsPerBar = beatsPerBarForMeter(graph.timeSigNum, graph.timeSigDen)
    barSec = beatsPerBar * secPerBeat
    activeNotes = [n for n in graph.notes if not isAdvisoryNote(n)]
    totalSec = max(graph.durationSec, max((n.offsetSec for n in activeNotes), default=barSec))
    totalBars = max(1, int(math.ceil(totalSec / max(1e-4, barSec))))
    globalDiatonicPcs = _diatonicPcsForKey(graph.keyFifths, graph.keyMode)
    recMap = {} if symbolicOnly else _loadDetailRecordMap(store, preset.name, dynamicKey, cqtCfg=ccfg)
    barWindows = _buildBarWindows(graph, beatsPerBar, barSec, secPerBeat, totalSec, totalBars)
    tripletCounts = _buildTripletCounts(graph, beatsPerBar, barWindows=barWindows)
    sortedNotes = sorted(activeNotes, key=lambda n: n.onsetSec)
    noteStarts = np.array([n.onsetSec for n in sortedNotes], dtype=np.float64) if sortedNotes else np.zeros(0)
    maxNoteDurSec = max((n.offsetSec - n.onsetSec for n in sortedNotes), default=0.0)
    effAudio = None if symbolicOnly else audio
    effSlices = None if symbolicOnly else barAudioSlices
    effPreCqt = None if symbolicOnly else vObsPrecomputed

    footprints: list[BarFootprintNode] = []
    for win in barWindows:
        footprints.extend(
            _packBarWindowFootprints(
                win=win, sortedNotes=sortedNotes, noteStarts=noteStarts, maxNoteDurSec=maxNoteDurSec,
                globalDiatonicPcs=globalDiatonicPcs, tripletCounts=tripletCounts, graph=graph,
                preset=preset, audio=effAudio, sampleRate=sampleRate, ccfg=ccfg,
                barAudioSlices=effSlices, vObsPrecomputed=effPreCqt, recMap=recMap,
                pieceId=pieceId, styleLabel=styleLabel, includeEmptyBars=includeEmptyBars,
                symbolicOnly=symbolicOnly,
            )
        )
    return footprints
