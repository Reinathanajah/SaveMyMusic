from __future__ import annotations

import math

import numpy as np
from pydantic import Field

from engine.conductor.PopulisConsensus import (  # noqa: F401
    PopulisBarDescriptor, _enforceScalarRunErgonomics, _runPopulisNodeConsensus,
)
from engine.conductor.RMSGainCalibrator import (  # noqa: F401
    ClosedLoopRMSCalibrationReport, calibrateBeatDynamicsClosedLoopRms, evaluateDryWavEnvelopeMetrics,
)
from engine.conductor.RoutingPolicy import (  # noqa: F401
    MUSESOUNDS_1NOTE_DBFS, EnsembleTier, FeatureRoutingPlan, InstrumentArchetype, PitchFrontendMode,
    _DYN_LEVELS, _MUSESOUNDS_DYN_ORDER, _countLogicalPlayers, _probeHfRolloffRatio,
    classifyInstrumentArchetype, planFeatureRouting,
)
from engine.conductor.SphereHairpinBuilder import (  # noqa: F401
    _measureBeatSpansAndRms, buildDualEntitySphereHairpins,
    reconcileHairpinsToCalibratedDynamics, syncDualEntitySphereHairpins,
)
from engine.conductor.TempoWaveSmoother import (  # noqa: F401
    _detectIntentionalBreakpoints, _noteBarIndex, _smoothConnectedEnergyWave,
    _smoothConnectedTempoWave, _smoothSegmentArray, _solveGlobalPrintedDynamics,
    solveMusesoundsInverseBeatDynamics,
)
from engine.coupled.PosteriorAttributeFuser import fuseVelocityA9A20, indexPosteriorsByPitch, matchPosteriorRecord
from engine.coupled.ScoreMotifGraph import buildScoreMotifGraph
from engine.coupled.StateTensor import StateTensor
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import (
    CamelModel, CandidateNoteGraph, FormMarkerEvent, HairpinEvent,
    InstrumentationPreset, MixerSolution, NoteEvent,
)
from engine.structure.BarGridSSOT import resolveBeatStepForMeter
from engine.synthesis.SphereManifold import (
    SphereBarNode, SphereManifoldProfile, _harmonicMeanBpm, buildSphereEmotionalManifold,
)

__all__ = [
    "ClosedLoopRMSCalibrationReport", "EnsembleTier", "FeatureRoutingPlan", "GlobalControllerReport",
    "InstrumentArchetype", "MUSESOUNDS_1NOTE_DBFS", "PitchFrontendMode", "PopulisBarDescriptor",
    "buildDualEntitySphereHairpins", "calibrateBeatDynamicsClosedLoopRms", "classifyInstrumentArchetype",
    "evaluateDryWavEnvelopeMetrics", "planFeatureRouting", "reconcileHairpinsToCalibratedDynamics",
    "runGlobalController", "solveMusesoundsInverseBeatDynamics", "syncDualEntitySphereHairpins",
]


class GlobalControllerReport(CamelModel):
    """Centralized telemetry from `GlobalController` (unified conductor/captain)."""

    totalBars: int = Field(default=0, ge=0)
    totalBeats: int = Field(default=0, ge=0)
    suddenTempoBreakpoints: list[int] = Field(default_factory=list)
    suddenDynamicBreakpoints: list[int] = Field(default_factory=list)
    tempoJitterBeforeBpm: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    tempoJitterAfterBpm: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    timeIntegralDriftMs: float = Field(default=0.0, allow_inf_nan=False)
    populisChainsCount: int = Field(default=0, ge=0)
    populisPreferredBars: int = Field(default=0, ge=0)
    scalarOctaveSplitsFixed: int = Field(default=0, ge=0)
    scalarHandFlipsSmoothed: int = Field(default=0, ge=0)
    populisArticulationGlitchesCleared: int = Field(default=0, ge=0)
    printedDynamicChanges: int = Field(default=0, ge=0)
    musesoundsHiddenDynTransitions: int = Field(default=0, ge=0)
    spherePrintHairpins: int = Field(default=0, ge=0)
    spherePerformHairpins: int = Field(default=0, ge=0)
    spherePerformKnots: int = Field(default=0, ge=0)
    velocitySpreadP90P10: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)


def _smoothSphereBarNodes(
    baseBars: list[SphereBarNode],
    smoothBeatBpms: list[float],
    suddenBars: set[int],
    nBars: int,
    beatsPerBar: int,
) -> tuple[list[SphereBarNode], np.ndarray]:
    if not baseBars or nBars <= 0:
        return [], np.zeros(0, dtype=np.float64)
    nEff = len(baseBars)
    rawTheta = np.array([bn.thetaRad for bn in baseBars], dtype=np.float64)
    rawPhi = np.array([bn.phiRad for bn in baseBars], dtype=np.float64)
    rawRad = np.array([bn.radius for bn in baseBars], dtype=np.float64)
    if not (np.all(np.isfinite(rawTheta)) and np.all(np.isfinite(rawPhi)) and np.all(np.isfinite(rawRad))):
        raise ValueError("Non-finite coordinate in SphereBarNode (thetaRad/phiRad/radius)")
    cutsBar = sorted({0, nEff} | {b for b in suddenBars if 0 < b < nEff})
    thetasArr = _smoothSegmentArray(rawTheta, cutsBar, 1.0)
    phisArr = _smoothSegmentArray(rawPhi, cutsBar, 1.1)
    radsArr = _smoothSegmentArray(rawRad, cutsBar, 1.0)
    bpb = max(1, beatsPerBar)
    connected: list[SphereBarNode] = []
    for mI, bn in enumerate(baseBars):
        b0, b1 = mI * bpb, min(len(smoothBeatBpms), (mI + 1) * bpb)
        mBpms = smoothBeatBpms[b0:b1] if b0 < len(smoothBeatBpms) else [bn.meanBpm]
        connected.append(
            bn.model_copy(
                update={
                    "thetaRad": round(float(thetasArr[mI]), 4),
                    "phiRad": round(float(phisArr[mI]), 4),
                    "radius": round(float(max(0.05, radsArr[mI])), 4),
                    "meanBpm": round(_harmonicMeanBpm(mBpms, bn.meanBpm), 2),
                    "beatBpms": mBpms,
                }
            )
        )
    return connected, phisArr


def _flagGroupTopVoices(indices: list[int], notes: list[NoteEvent], out: list[bool]) -> None:
    ordered = sorted(indices, key=lambda i: (notes[i].onsetSec, -notes[i].midiPitch))
    clS = 0
    while clS < len(ordered):
        tR = notes[ordered[clS]].onsetSec
        clE = clS + 1
        while clE < len(ordered) and (notes[ordered[clE]].onsetSec - tR) <= 0.032:
            clE += 1
        cluster = ordered[clS:clE]
        maxPitch = max(notes[i].midiPitch for i in cluster)
        for i in cluster:
            if notes[i].midiPitch == maxPitch:
                out[i] = True
        clS = clE


def _flagTopVoiceNotes(notes: list[NoteEvent], isMultiInst: bool = False) -> list[bool]:
    isTopVoice = [False] * len(notes)
    if not notes:
        return isTopVoice
    if isMultiInst:
        byInst: dict[str, list[int]] = {}
        for idx, n in enumerate(notes):
            byInst.setdefault(n.instrumentId, []).append(idx)
        for idxs in byInst.values():
            _flagGroupTopVoices(idxs, notes, isTopVoice)
    else:
        _flagGroupTopVoices(list(range(len(notes))), notes, isTopVoice)
    return isTopVoice


def _noteVoicingDelta(instrumentId: str, isTop: bool, isTwoHandPiano: bool) -> float:
    if isTwoHandPiano:
        if isTop:
            return 3.0
        return 1.0 if instrumentId.endswith("_rh") else 0.0
    return 2.0 if isTop else 0.0


def _resolveNoteDynamicWithMixer(
    baseDyn: str,
    instrumentId: str,
    isMultiInst: bool,
    mixerDynamics: dict[str, str] | None,
) -> str:
    """R11: Blend per-instrument `MixerSolution.instrumentDynamics` across full 8-level `ppp..fff`."""
    if not isMultiInst or not mixerDynamics:
        return baseDyn
    instDyn = mixerDynamics.get(instrumentId)
    if instDyn not in _MUSESOUNDS_DYN_ORDER or baseDyn not in _MUSESOUNDS_DYN_ORDER:
        return baseDyn
    mfIdx = _MUSESOUNDS_DYN_ORDER.index("mf")
    baseRank = _MUSESOUNDS_DYN_ORDER.index(baseDyn)
    instRank = _MUSESOUNDS_DYN_ORDER.index(instDyn)
    adjRank = max(0, min(len(_MUSESOUNDS_DYN_ORDER) - 1, baseRank + int(np.clip(instRank - mfIdx, -1, 1))))
    return _MUSESOUNDS_DYN_ORDER[adjRank]


def _noteBeatIndex(
    onsetSec: float,
    beatStarts: np.ndarray,
    beatSpans: list[tuple[float, float]],
    maxIdx: int,
) -> int:
    """Match GridViterbiDP's +0.045-beat early-downbeat wraparound guard so bar dynamics land on div 0."""
    if not beatSpans or maxIdx < 0:
        return 0
    kBeat = max(0, min(maxIdx, int(np.searchsorted(beatStarts, onsetSec, side="right")) - 1))
    if kBeat + 1 < len(beatSpans):
        bT0, bT1 = beatSpans[kBeat]
        if onsetSec >= bT1 - 0.045 * max(0.05, bT1 - bT0):
            kBeat = min(maxIdx, kBeat + 1)
    return kBeat


def _validateBeatSpansAndRms(
    beatSpans: list[tuple[float, float]],
    smoothBeatRmsDb: np.ndarray,
    phisArr: np.ndarray,
) -> None:
    if not np.all(np.isfinite(smoothBeatRmsDb)):
        raise ValueError("Non-finite value in smoothBeatRmsDb")
    if phisArr.size > 0 and not np.all(np.isfinite(phisArr)):
        raise ValueError("Non-finite value in phisArr")
    prevStart = -math.inf
    for t0, t1 in beatSpans:
        if not (math.isfinite(t0) and math.isfinite(t1)) or t1 < t0 or t0 < prevStart:
            raise ValueError(f"beatSpans must be finite and monotonically non-decreasing, got ({t0}, {t1})")
        prevStart = t0


def _blendSingleNoteVelocity(
    n: NoteEvent, eDb: float, bP06: float, relSpan: float, spanTrust: float,
    phiDelta: float, voicingDelta: float, barDyn: str, isMultiInst: bool,
    mixerDyns: dict[str, str] | None, postIdx: object | None,
) -> NoteEvent:
    absNorm = float(np.clip((eDb + 48.0) / 36.0, 0.0, 1.0))
    relNorm = float(np.clip((eDb - bP06) / relSpan, 0.0, 1.0))
    acousticTarget = 32.0 + 88.0 * ((1.0 - 0.5 * spanTrust) * absNorm + 0.5 * spanTrust * relNorm)
    rawV = float(n.rawVelocity if n.rawVelocity is not None else n.velocity)
    rec = matchPosteriorRecord(n.midiPitch, float(n.onsetSec), postIdx) if postIdx is not None else None
    vFinal = fuseVelocityA9A20(rawV, acousticTarget, phiDelta, voicingDelta, rec)
    dynLbl = _resolveNoteDynamicWithMixer(barDyn, n.instrumentId, isMultiInst, mixerDyns)
    if dynLbl != barDyn and dynLbl in _MUSESOUNDS_DYN_ORDER and barDyn in _MUSESOUNDS_DYN_ORDER:
        deltaRank = _MUSESOUNDS_DYN_ORDER.index(dynLbl) - _MUSESOUNDS_DYN_ORDER.index(barDyn)
        vFinal = max(1, min(127, vFinal + 6 * deltaRank))
    return n.model_copy(update={"velocity": vFinal, "dynamic": dynLbl})


def _shapeConnectedNoteVelocities(
    ergNotes: list[NoteEvent], beatSpans: list[tuple[float, float]], smoothBeatRmsDb: np.ndarray,
    phisArr: np.ndarray, printedBarDyns: list[str], suddenBeats: set[int], suddenBars: set[int],
    nBars: int, beatsPerBar: int, isTwoHandPiano: bool, stateTensor: StateTensor | None = None,
    mixerSolution: MixerSolution | None = None, nPresetInstruments: int = 1,
) -> list[NoteEvent]:
    if not ergNotes:
        return []
    if not beatSpans or smoothBeatRmsDb.size == 0:
        return [n.model_copy() for n in ergNotes]
    _validateBeatSpansAndRms(beatSpans, smoothBeatRmsDb, phisArr)
    maxBeatIdx = min(len(beatSpans), int(smoothBeatRmsDb.size)) - 1
    bpb, nBarsSafe = max(1, beatsPerBar), max(1, nBars)
    bP06 = float(np.percentile(smoothBeatRmsDb, 6))
    rawSpan = float(np.percentile(smoothBeatRmsDb, 95)) - bP06
    spanTrust, relSpan = float(np.clip(rawSpan / 18.0, 0.0, 1.0)), max(6.0, rawSpan)
    beatStarts = np.array([s[0] for s in beatSpans[: maxBeatIdx + 1]], dtype=np.float64)
    isMultiInst = (not isTwoHandPiano) and nPresetInstruments > 1
    isTopVoice = _flagTopVoiceNotes(ergNotes, isMultiInst=isMultiInst)
    breakBeats = set(suddenBeats) | {m * bpb for m in suddenBars}
    postIdx = indexPosteriorsByPitch(stateTensor.posteriors) if (stateTensor is not None and stateTensor.posteriors) else None
    mixerDyns = mixerSolution.instrumentDynamics if mixerSolution is not None else None

    finalNotes: list[NoteEvent] = []
    for idxN, n in enumerate(ergNotes):
        kBeat = _noteBeatIndex(n.onsetSec, beatStarts, beatSpans, maxBeatIdx)
        mI = max(0, min(nBarsSafe - 1, kBeat // bpb))
        bT0, bT1 = beatSpans[kBeat]
        frac = float(np.clip((n.onsetSec - bT0) / max(0.05, bT1 - bT0), 0.0, 1.0))
        nxtK = min(maxBeatIdx, kBeat + 1)
        eDb = float(smoothBeatRmsDb[kBeat]) if nxtK in breakBeats else float((1.0 - frac) * smoothBeatRmsDb[kBeat] + frac * smoothBeatRmsDb[nxtK])
        phiDelta = 2.5 * math.sin(float(phisArr[mI])) if mI < len(phisArr) else 0.0
        voicingDelta = _noteVoicingDelta(n.instrumentId, isTopVoice[idxN], isTwoHandPiano)
        barDyn = printedBarDyns[mI] if mI < len(printedBarDyns) else n.dynamic
        finalNotes.append(_blendSingleNoteVelocity(
            n, eDb, bP06, relSpan, spanTrust, phiDelta, voicingDelta, barDyn, isMultiInst, mixerDyns, postIdx,
        ))
    return finalNotes


def _collectBarVelocityStats(
    ergNotes: list[NoteEvent],
    bts: list[float],
    tempoBpm: float,
    nBars: int,
    beatsPerBar: int,
) -> tuple[list[int], np.ndarray]:
    if nBars <= 0:
        return [], np.zeros(0, dtype=np.float64)
    barVels: list[list[int]] = [[] for _ in range(nBars)]
    for n in ergNotes:
        mI = max(0, min(nBars - 1, _noteBarIndex(n.onsetSec, bts, tempoBpm, beatsPerBar) - 1))
        barVels[mI].append(n.velocity)
    barNoteCounts = [len(v) for v in barVels]
    barPeakVel = np.array([float(np.percentile(v, 80)) if v else 0.0 for v in barVels], dtype=np.float64)
    return barNoteCounts, barPeakVel


def _reintegrateBeatTimesFromBpms(bts: list[float], smoothBeatBpms: list[float]) -> list[float]:
    """Re-integrate `beatTimesSec` from smoothed `beatTemposBpm` so quantizer & playback share 1 timeline."""
    if len(bts) < 2 or not smoothBeatBpms:
        return list(bts)
    synced: list[float] = [float(bts[0])]
    nBpms = len(smoothBeatBpms)
    for k in range(len(bts) - 1):
        bpmK = max(15.0, float(smoothBeatBpms[min(k, nBpms - 1)]))
        synced.append(round(synced[-1] + 60.0 / bpmK, 6))
    return synced


def _twoStaffPairIds(preset: InstrumentationPreset) -> tuple[str, str] | None:
    """Return `(rhId, lhId)` for any solo 2-staff keyboard/harp/organ preset, else None."""
    if len(preset.instruments) != 2:
        return None
    ids = [inst.id for inst in preset.instruments]
    rh = next((i for i in ids if i.endswith("_rh")), None)
    lh = next((i for i in ids if i.endswith("_lh")), None)
    if rh is None or lh is None or rh[:-3] != lh[:-3]:
        return None
    return rh, lh


def _selectSphereLeadInstrument(preset: InstrumentationPreset, notes: list[NoteEvent]) -> str | None:
    """Choose a non-empty staff for dual-entity sphere hairpins on solo 1- or 2-staff presets."""
    pair = _twoStaffPairIds(preset)
    if pair is not None:
        rhId, lhId = pair
        rhCount = sum(1 for n in notes if n.instrumentId == rhId)
        lhCount = sum(1 for n in notes if n.instrumentId == lhId)
        return lhId if (rhCount == 0 and lhCount > 0) else rhId
    if len(preset.instruments) == 1:
        return preset.instruments[0].id
    return None


def _buildAlignedPosteriorProxy(
    origNotes: list[NoteEvent],
    ergNotes: list[NoteEvent],
    stateTensor: StateTensor | None,
) -> StateTensor | None:
    """Preserve posterior velocity matching after ergonomics octave shifts without mutating `stateTensor`."""
    if stateTensor is None or not stateTensor.posteriors or not origNotes or not ergNotes:
        return stateTensor
    origByKey = {(n.midiPitch, round(float(n.onsetSec), 3)) for n in origNotes}
    shifted = [n for n in ergNotes if (n.midiPitch, round(float(n.onsetSec), 3)) not in origByKey]
    if not shifted:
        return stateTensor
    from dataclasses import replace
    from types import SimpleNamespace

    postIdx = indexPosteriorsByPitch(stateTensor.posteriors)
    extra = []
    for n in shifted:
        if matchPosteriorRecord(n.midiPitch, float(n.onsetSec), postIdx) is not None:
            continue
        for delta in (-12, 12, -24, 24):
            rec = matchPosteriorRecord(n.midiPitch + delta, float(n.onsetSec), postIdx)
            if rec is not None:
                extra.append(replace(rec, midiPitch=n.midiPitch, onsetSec=float(n.onsetSec)))
                break
    if not extra:
        return stateTensor
    return SimpleNamespace(posteriors=list(stateTensor.posteriors) + extra)  # type: ignore[return-value]


def _buildSphereHairpinsForPreset(
    baseGraph: CandidateNoteGraph,
    preset: InstrumentationPreset,
    hiddenBeatDyns: list[str],
    hiddenDynTransitions: int,
    beatSpans: list[tuple[float, float]],
    smoothBeatRmsDb: np.ndarray,
    printedBarDyns: list[str],
    suddenBeats: set[int],
    suddenBars: set[int],
    beatsPerBar: int,
    activeNotes: list[NoteEvent] | None = None,
) -> tuple[list[HairpinEvent], int, int, int]:
    notesForLead = activeNotes if activeNotes is not None else baseGraph.notes
    leadId = _selectSphereLeadInstrument(preset, notesForLead)
    if leadId is None:
        return list(baseGraph.hairpins), 0, 0, 0
    return buildDualEntitySphereHairpins(
        beatPlaybackDynamics=hiddenBeatDyns,
        beatSpans=beatSpans,
        smoothBeatRmsDb=smoothBeatRmsDb,
        printedBarDyns=printedBarDyns,
        suddenBeats=suddenBeats,
        suddenBars=suddenBars,
        beatsPerBar=beatsPerBar,
        leadInstrumentId=leadId,
    )


def _resolveDominantArchetype(preset: InstrumentationPreset, notes: list[NoteEvent]) -> InstrumentArchetype:
    """Select dominant active instrument archetype so mixed ensembles do not lock onto `instruments[0]`."""
    if not preset.instruments:
        return "hammered_plucked_poly"
    instById = {inst.id: inst for inst in preset.instruments}
    archCounts: dict[InstrumentArchetype, int] = {}
    for n in notes:
        spec = instById.get(n.instrumentId)
        if spec is not None:
            arch = classifyInstrumentArchetype(spec)
            archCounts[arch] = archCounts.get(arch, 0) + 1
    if archCounts:
        return max(archCounts.items(), key=lambda kv: kv[1])[0]
    return classifyInstrumentArchetype(preset.instruments[0])


def _fermataBeatIndices(formMarkers: list[FormMarkerEvent], beatsPerBar: int, nBeats: int) -> set[int]:
    return {
        fm.measureNumber * beatsPerBar - 1
        for fm in formMarkers
        if fm.markerType == "fermata" and 0 <= fm.measureNumber * beatsPerBar - 1 < nBeats
    }


def _countNotesByInst(notes: list[NoteEvent], preset: InstrumentationPreset) -> tuple[dict[str, int], float]:
    counts: dict[str, int] = {inst.id: 0 for inst in preset.instruments}
    for n in notes:
        counts[n.instrumentId] = counts.get(n.instrumentId, 0) + 1
    vArr = np.array([n.velocity for n in notes], dtype=np.float64) if notes else np.array([80.0])
    velSpread = float(np.percentile(vArr, 90) - np.percentile(vArr, 10)) if len(vArr) >= 4 else 0.0
    return counts, round(velSpread, 1)


def _assembleGcOutput(
    baseGraph: CandidateNoteGraph, baseProfile: SphereManifoldProfile, preset: InstrumentationPreset,
    finalNotes: list[NoteEvent], sphereHairpins: list[HairpinEvent], smoothBeatBpms: list[float],
    hiddenBeatDyns: list[str], connectedBars: list[SphereBarNode], preferredGrids: dict[int, str],
    populisDescs: list[PopulisBarDescriptor], suddenBeats: set[int], suddenBars: set[int],
    metrics: dict[str, float | int], syncedBeatTimes: list[float] | None = None,
) -> tuple[CandidateNoteGraph, SphereManifoldProfile, GlobalControllerReport]:
    counts, velSpread = _countNotesByInst(finalNotes, preset)
    connectedProfile = baseProfile.model_copy(update={"beatTemposBpm": smoothBeatBpms, "bars": connectedBars})
    gcReport = GlobalControllerReport(
        totalBars=int(metrics["n_bars"]), totalBeats=len(smoothBeatBpms),
        suddenTempoBreakpoints=sorted(suddenBeats), suddenDynamicBreakpoints=sorted(m + 1 for m in suddenBars),
        tempoJitterBeforeBpm=float(metrics["jitter_before"]), tempoJitterAfterBpm=float(metrics["jitter_after"]),
        timeIntegralDriftMs=float(metrics["drift_ms"]),
        populisChainsCount=len({d.chainId for d in populisDescs}) if populisDescs else 0,
        populisPreferredBars=len(preferredGrids), scalarOctaveSplitsFixed=int(metrics["oct_fixed"]),
        scalarHandFlipsSmoothed=int(metrics["flips_fixed"]),
        populisArticulationGlitchesCleared=int(metrics["art_cleared"]),
        printedDynamicChanges=int(metrics["dyn_changes"]),
        musesoundsHiddenDynTransitions=int(metrics["hidden_dyn_transitions"]),
        spherePrintHairpins=int(metrics["n_sp_print"]), spherePerformHairpins=int(metrics["n_sp_perf"]),
        spherePerformKnots=int(metrics["n_sp_knots"]), velocitySpreadP90P10=velSpread,
    )
    updatedGraph = baseGraph.model_copy(
        update={
            "notes": finalNotes, "notesPerInstrument": counts, "hairpins": sphereHairpins,
            "beatTimesSec": syncedBeatTimes if syncedBeatTimes is not None else list(baseGraph.beatTimesSec),
            "beatTemposBpm": smoothBeatBpms, "beatPlaybackDynamics": hiddenBeatDyns,
            "sphereProfile": connectedProfile.model_dump(), "populisPreferredGrids": preferredGrids,
            "populisMotifAnchors": {
                d.measureNumber: d.motifAnchorBar for d in populisDescs if d.motifAnchorBar is not None
            },
            "globalControllerReport": gcReport.model_dump(),
        }
    )
    return updatedGraph, connectedProfile, gcReport


def runGlobalController(
    graph: CandidateNoteGraph, audio: np.ndarray, preset: InstrumentationPreset,
    sampleRate: int = 44100, hallProfile: HallAcousticProfile | None = None,
    referenceDryAudio: np.ndarray | None = None, stateTensor: StateTensor | None = None,
    mixerSolution: MixerSolution | None = None,
) -> tuple[CandidateNoteGraph, SphereManifoldProfile, GlobalControllerReport]:
    """Central Captain (`GlobalController`) coordinating expressive & structural internal features."""
    if graph.timeSigDen <= 0 or graph.timeSigNum <= 0:
        raise ValueError(f"Invalid time signature {graph.timeSigNum}/{graph.timeSigDen}")
    twoStaffPair = _twoStaffPairIds(preset)
    rawInsts = {n.instrumentId for n in graph.notes}
    isSoloTwoStaff = twoStaffPair is not None
    hasPianoTwoHands = isSoloTwoStaff or ("piano_rh" in rawInsts and "piano_lh" in rawInsts)
    ergNotes, octFixed, flipsFixed = _enforceScalarRunErgonomics(graph.notes, isTwoHandPiano=hasPianoTwoHands)
    ergGraph = graph.model_copy(update={"notes": ergNotes})

    baseGraph, baseProfile = buildSphereEmotionalManifold(
        graph=ergGraph, audio=audio, sampleRate=sampleRate,
        hallProfile=hallProfile, referenceDryAudio=referenceDryAudio,
    )
    if baseGraph.timeSigDen <= 0 or baseGraph.timeSigNum <= 0:
        raise ValueError(f"Invalid time signature {baseGraph.timeSigNum}/{baseGraph.timeSigDen}")
    bts = baseGraph.beatTimesSec
    beatsPerBar = max(
        1,
        int(
            round(
                resolveBeatStepForMeter(
                    int(baseGraph.timeSigNum),
                    int(baseGraph.timeSigDen),
                    bts,
                    60.0 / max(15.0, float(baseGraph.tempoBpm)),
                    None,
                )
            )
        ),
    )
    nBeats = len(baseProfile.beatTemposBpm)
    nBars = max(1, len(baseProfile.bars) if baseProfile.bars else baseProfile.totalBars)

    barRmsDb = np.array([bn.rmsDb for bn in baseProfile.bars], dtype=np.float64) if baseProfile.bars else np.full(nBars, -24.0)
    barNoteCounts, barPeakVel = _collectBarVelocityStats(ergNotes, bts, baseGraph.tempoBpm, nBars, beatsPerBar)

    suddenBeats, suddenBars = _detectIntentionalBreakpoints(
        baseProfile.beatTemposBpm, barRmsDb, barPeakVel, beatsPerBar, baseGraph.formMarkers,
        regimeBoundariesSec=baseGraph.regimeBoundariesSec, beatTimesSec=bts, tempoBpm=baseGraph.tempoBpm,
    )
    smoothBeatBpms, jitterBefore, jitterAfter, driftMs = _smoothConnectedTempoWave(
        baseProfile.beatTemposBpm, suddenBeats, _fermataBeatIndices(baseGraph.formMarkers, beatsPerBar, nBeats), 1.65
    )
    syncedBts = _reintegrateBeatTimesFromBpms(bts, smoothBeatBpms)

    beatSpans, rawBeatRmsDb = _measureBeatSpansAndRms(
        audio, sampleRate, bts, baseGraph.durationSec, baseGraph.tempoBpm, max(1, nBeats)
    )
    smoothBeatRmsDb = _smoothConnectedEnergyWave(rawBeatRmsDb, suddenBeats, suddenBars, beatsPerBar, 1.35)
    connectedBars, phisArr = _smoothSphereBarNodes(
        baseProfile.bars, smoothBeatBpms, suddenBars, nBars, beatsPerBar
    )
    printedBarDyns, dynChanges = _solveGlobalPrintedDynamics(
        nBars, barRmsDb, barPeakVel, barNoteCounts, suddenBars, minHoldBars=4
    )

    posteriorView = _buildAlignedPosteriorProxy(graph.notes, ergNotes, stateTensor)
    effPresetCount = 1 if isSoloTwoStaff else len(preset.instruments)
    shapedNotes = _shapeConnectedNoteVelocities(
        ergNotes, beatSpans, smoothBeatRmsDb, phisArr, printedBarDyns,
        suddenBeats, suddenBars, nBars, beatsPerBar, isSoloTwoStaff,
        stateTensor=posteriorView, mixerSolution=mixerSolution, nPresetInstruments=effPresetCount,
    )
    primaryArch = _resolveDominantArchetype(preset, shapedNotes)
    if nBeats > 0:
        hiddenBeatDyns, hiddenDynTransitions = solveMusesoundsInverseBeatDynamics(
            shapedNotes, baseGraph.pedals, beatSpans, smoothBeatRmsDb,
            suddenBeats, suddenBars, beatsPerBar, primaryArch, hysteresisDb=2.0,
            printedBarDyns=printedBarDyns,
        )
    else:
        hiddenBeatDyns, hiddenDynTransitions = [], 0
    sphereHairpins, nSpPrint, nSpPerf, nSpKnots = _buildSphereHairpinsForPreset(
        baseGraph, preset, hiddenBeatDyns, hiddenDynTransitions,
        beatSpans, smoothBeatRmsDb, printedBarDyns, suddenBeats, suddenBars, beatsPerBar,
        activeNotes=shapedNotes,
    )
    motifGraph = buildScoreMotifGraph(
        notes=shapedNotes, nBars=nBars, beatTimesSec=syncedBts, tempoBpm=baseGraph.tempoBpm, beatsPerBar=beatsPerBar,
    )
    finalNotes, preferredGrids, populisDescs, artCleared = _runPopulisNodeConsensus(
        shapedNotes, nBars, syncedBts, baseGraph.tempoBpm, beatsPerBar, suddenBars, motifGraph=motifGraph,
    )
    return _assembleGcOutput(
        baseGraph, baseProfile, preset, finalNotes, sphereHairpins, smoothBeatBpms,
        hiddenBeatDyns, connectedBars, preferredGrids, populisDescs, suddenBeats, suddenBars,
        dict(
            n_bars=nBars, jitter_before=jitterBefore, jitter_after=jitterAfter, drift_ms=driftMs,
            oct_fixed=octFixed, flips_fixed=flipsFixed, art_cleared=artCleared, dyn_changes=dynChanges,
            hidden_dyn_transitions=hiddenDynTransitions, n_sp_print=nSpPrint, n_sp_perf=nSpPerf, n_sp_knots=nSpKnots,
        ),
        syncedBeatTimes=syncedBts,
    )
