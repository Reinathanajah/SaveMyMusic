from __future__ import annotations

import numpy as np
from pydantic import Field

from engine.conductor.ExcitationCurve import (
    computeDeconfoundedExcitationCurve,
    detectTransientSpikes,
)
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
from engine.conductor.VoicingVelocityShaper import (  # noqa: F401
    _blendSingleNoteVelocity,
    _buildAlignedPosteriorProxy,
    _flagGroupTopVoices,
    _flagTopVoiceNotes,
    _noteBeatIndex,
    _noteVoicingDelta,
    _resolveNoteDynamicWithMixer,
    _shapeConnectedNoteVelocities,
    _validateBeatSpansAndRms,
)
from engine.coupled.ScoreMotifGraph import buildScoreMotifGraph
from engine.coupled.StateTensor import StateTensor
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import (
    CamelModel, CandidateNoteGraph, FormMarkerEvent, HairpinEvent,
    InstrumentationPreset, MixerSolution, NoteEvent, PedalEvent, TransientDynamicEvent,
)
from engine.structure.BarGridSSOT import (
    canonicalBarBeatRanges,
    canonicalBarBoundsFromGraph,
    canonicalMedianBeatsPerBar,
    canonicalSuddenBreakBeats,
    measureBeatSpan,
)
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
    downbeatBeatIndices: list[int] | None = None,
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
        b0, b1 = measureBeatSpan(mI + 1, downbeatBeatIndices, bpb, len(smoothBeatBpms))
        mBpms = smoothBeatBpms[b0:b1] if b0 < b1 else [bn.meanBpm]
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


def _collectBarVelocityStats(
    ergNotes: list[NoteEvent],
    bts: list[float],
    tempoBpm: float,
    nBars: int,
    beatsPerBar: int,
    downbeatBeatIndices: list[int] | None = None,
) -> tuple[list[int], np.ndarray]:
    if nBars <= 0:
        return [], np.zeros(0, dtype=np.float64)
    barVels: list[list[int]] = [[] for _ in range(nBars)]
    for n in ergNotes:
        mI = max(0, min(nBars - 1, _noteBarIndex(n.onsetSec, bts, tempoBpm, beatsPerBar, downbeatBeatIndices) - 1))
        barVels[mI].append(n.velocity)
    barNoteCounts = [len(v) for v in barVels]
    barPeakVel = np.array([float(np.percentile(v, 80)) if v else 0.0 for v in barVels], dtype=np.float64)
    return barNoteCounts, barPeakVel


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


def _beatHasRawNoteMask(notes: list[NoteEvent], beatSpans: list[tuple[float, float]]) -> np.ndarray:
    nBeats = len(beatSpans)
    mask = np.zeros(nBeats, dtype=bool)
    if nBeats == 0 or not notes:
        return mask
    bStarts = np.array([float(s[0]) for s in beatSpans], dtype=np.float64)
    bEnds = np.array([float(s[1]) for s in beatSpans], dtype=np.float64)
    for n in notes:
        if n.isAdvisoryRedNote:
            continue
        onT, offT = float(n.onsetSec), float(n.offsetSec)
        if offT <= bStarts[0] or onT >= bEnds[-1]:
            continue
        k0 = max(0, int(np.searchsorted(bEnds, onT, side="right")))
        k1 = min(nBeats, int(np.searchsorted(bStarts, offT, side="left")))
        if k1 > k0:
            mask[k0:k1] = True
    return mask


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
    excCurveLDyn: np.ndarray | None = None,
    hasNotes: np.ndarray | None = None,
    primaryArchetype: str = "hammered_plucked_poly",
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
        excCurveLDyn=excCurveLDyn,
        hasNotes=hasNotes,
        softDnaSummary=baseGraph.softDnaSummary,
        downbeatBeatIndices=baseGraph.downbeatBeatIndices or None,
        primaryArchetype=primaryArchetype,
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


def _fermataBeatIndices(
    formMarkers: list[FormMarkerEvent], beatsPerBar: int, nBeats: int, downbeatBeatIndices: list[int] | None = None,
) -> set[int]:
    out: set[int] = set()
    for fm in formMarkers:
        if fm.markerType == "fermata":
            _, bEnd = measureBeatSpan(fm.measureNumber, downbeatBeatIndices, beatsPerBar, nBeats)
            if 0 <= bEnd - 1 < nBeats:
                out.add(bEnd - 1)
    return out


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
    transientDynamics: list[TransientDynamicEvent] | None = None,
    beatDynsByInst: dict[str, list[str]] | None = None,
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
            "beatPlaybackDynamicsByInstrument": beatDynsByInst if beatDynsByInst is not None else {},
            "transientDynamics": transientDynamics if transientDynamics is not None else [],
            "sphereProfile": connectedProfile.model_dump(), "populisPreferredGrids": preferredGrids,
            "populisMotifAnchors": {
                d.measureNumber: d.motifAnchorBar for d in populisDescs if d.motifAnchorBar is not None
            },
            "globalControllerReport": gcReport.model_dump(),
        }
    )
    return updatedGraph, connectedProfile, gcReport


def _solvePlaybackAndHairpins(
    baseGraph: CandidateNoteGraph,
    audio: np.ndarray,
    preset: InstrumentationPreset,
    sampleRate: int,
    shapedNotes: list[NoteEvent],
    beatSpans: list[tuple[float, float]],
    smoothBeatRmsDb: np.ndarray,
    printedBarDyns: list[str],
    suddenBeats: set[int],
    suddenBars: set[int],
    beatsPerBar: int,
    nBeats: int,
    stateTensor: StateTensor | None,
    barBeatRanges: list[tuple[int, int]] | None = None,
) -> tuple[list[str], int, list[HairpinEvent], int, int, int, list[TransientDynamicEvent], dict[str, list[str]]]:
    primaryArch = _resolveDominantArchetype(preset, shapedNotes)
    if nBeats > 0:
        dbs = baseGraph.downbeatBeatIndices or None
        hiddenBeatDyns, hiddenDynTransitions = solveMusesoundsInverseBeatDynamics(
            shapedNotes, baseGraph.pedals, beatSpans, smoothBeatRmsDb,
            suddenBeats, suddenBars, beatsPerBar, primaryArch, hysteresisDb=3.4,
            printedBarDyns=printedBarDyns, downbeatBeatIndices=dbs,
        )
        breakBeats = canonicalSuddenBreakBeats(suddenBeats, suddenBars, barBeatRanges, nBeats, beatsPerBar)
        excCurveLDyn, _, _ = computeDeconfoundedExcitationCurve(
            shapedNotes, baseGraph.pedals, beatSpans[:nBeats], smoothBeatRmsDb[:nBeats], breakBeats
        )
    else:
        hiddenBeatDyns, hiddenDynTransitions = [], 0
        excCurveLDyn = np.zeros(0, dtype=np.float64)
    if stateTensor is not None and "excCurveLDyn" not in stateTensor.slots:
        stateTensor.commitSlot("excCurveLDyn", "GlobalController", excCurveLDyn)
    leadId = _selectSphereLeadInstrument(preset, shapedNotes)
    transientDyns = detectTransientSpikes(shapedNotes, audio, sampleRate, beatSpans[:nBeats], leadId) if (leadId and nBeats >= 3) else []
    beatDynsByInst = {leadId: list(hiddenBeatDyns)} if (leadId and hiddenBeatDyns) else {}
    hasRawNotes = _beatHasRawNoteMask(shapedNotes, beatSpans[:nBeats]) if nBeats > 0 else None
    sphereHairpins, nSpPrint, nSpPerf, nSpKnots = _buildSphereHairpinsForPreset(
        baseGraph, preset, hiddenBeatDyns, hiddenDynTransitions,
        beatSpans, smoothBeatRmsDb, printedBarDyns, suddenBeats, suddenBars, beatsPerBar,
        activeNotes=shapedNotes, excCurveLDyn=excCurveLDyn if nBeats > 0 else None,
        hasNotes=hasRawNotes, primaryArchetype=primaryArch,
    )
    return hiddenBeatDyns, hiddenDynTransitions, sphereHairpins, nSpPrint, nSpPerf, nSpKnots, transientDyns, beatDynsByInst


def _computeBlendedPrintedBarDb(
    notes: list[NoteEvent],
    pedals: list[PedalEvent],
    beatSpans: list[tuple[float, float]],
    smoothBeatRmsDb: np.ndarray,
    barRmsDb: np.ndarray,
    barBeatRanges: list[tuple[int, int]],
    suddenBeats: set[int],
    suddenBars: set[int],
    nBeats: int,
    beatsPerBar: int,
    nBars: int,
) -> np.ndarray:
    if nBeats <= 0 or len(beatSpans) == 0:
        return barRmsDb
    breakBeats = canonicalSuddenBreakBeats(suddenBeats, suddenBars, barBeatRanges, nBeats, beatsPerBar)
    lDyn, _, hasNotes = computeDeconfoundedExcitationCurve(notes, pedals, beatSpans[:nBeats], smoothBeatRmsDb[:nBeats], breakBeats)
    out = barRmsDb.copy()
    for mI in range(min(nBars, len(barBeatRanges))):
        b0, b1 = barBeatRanges[mI]
        b0c, b1c = max(0, min(nBeats, b0)), max(0, min(nBeats, b1))
        if b1c > b0c and bool(np.any(hasNotes[b0c:b1c])):
            barExc = float(np.mean(lDyn[b0c:b1c][hasNotes[b0c:b1c]]))
            out[mI] = 0.5 * float(barRmsDb[mI]) + 0.5 * barExc
    return out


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
    if octFixed > 0 or flipsFixed > 0:
        from engine.calibration.VoiceAllocator import commitStaffMutation

        ergGraph = commitStaffMutation(ergGraph, preset=preset)
        ergNotes = list(ergGraph.notes)

    baseGraph, baseProfile = buildSphereEmotionalManifold(
        graph=ergGraph, audio=audio, sampleRate=sampleRate,
        hallProfile=hallProfile, referenceDryAudio=referenceDryAudio,
    )
    if baseGraph.timeSigDen <= 0 or baseGraph.timeSigNum <= 0:
        raise ValueError(f"Invalid time signature {baseGraph.timeSigNum}/{baseGraph.timeSigDen}")
    bts = baseGraph.beatTimesSec
    nBeats = len(baseProfile.beatTemposBpm)
    barBounds = canonicalBarBoundsFromGraph(baseGraph)
    barBeatRanges = canonicalBarBeatRanges(barBounds, bts, nBeats)
    beatsPerBar = canonicalMedianBeatsPerBar(barBeatRanges, int(baseGraph.timeSigNum), int(baseGraph.timeSigDen))
    nBars = max(1, len(baseProfile.bars) if baseProfile.bars else len(barBounds))

    dbs = baseGraph.downbeatBeatIndices or None
    barRmsDb = np.array([bn.rmsDb for bn in baseProfile.bars], dtype=np.float64) if baseProfile.bars else np.full(nBars, -24.0)
    barNoteCounts, barPeakVel = _collectBarVelocityStats(ergNotes, bts, baseGraph.tempoBpm, nBars, beatsPerBar, dbs)
    suddenBeats, suddenBars = _detectIntentionalBreakpoints(
        baseProfile.beatTemposBpm, barRmsDb, barPeakVel, beatsPerBar, baseGraph.formMarkers,
        regimeBoundariesSec=baseGraph.regimeBoundariesSec, beatTimesSec=bts, tempoBpm=baseGraph.tempoBpm,
        downbeatBeatIndices=dbs,
    )
    smoothBeatBpms, jitterBefore, jitterAfter, driftMs = _smoothConnectedTempoWave(
        baseProfile.beatTemposBpm, suddenBeats, _fermataBeatIndices(baseGraph.formMarkers, beatsPerBar, nBeats, dbs), 1.65
    )
    beatSpans, rawBeatRmsDb = _measureBeatSpansAndRms(audio, sampleRate, bts, baseGraph.durationSec, baseGraph.tempoBpm, max(1, nBeats))
    smoothBeatRmsDb = _smoothConnectedEnergyWave(rawBeatRmsDb, suddenBeats, suddenBars, beatsPerBar, 1.35, downbeatBeatIndices=dbs)
    connectedBars, phisArr = _smoothSphereBarNodes(baseProfile.bars, smoothBeatBpms, suddenBars, nBars, beatsPerBar, dbs)
    barPrintedDb = _computeBlendedPrintedBarDb(
        ergNotes, baseGraph.pedals, beatSpans, smoothBeatRmsDb, barRmsDb, barBeatRanges,
        suddenBeats, suddenBars, nBeats, beatsPerBar, nBars,
    )
    printedBarDyns, dynChanges = _solveGlobalPrintedDynamics(nBars, barPrintedDb, barPeakVel, barNoteCounts, suddenBars, minHoldBars=4)

    posteriorView = _buildAlignedPosteriorProxy(graph.notes, ergNotes, stateTensor)
    shapedNotes = _shapeConnectedNoteVelocities(
        ergNotes, beatSpans, smoothBeatRmsDb, phisArr, printedBarDyns,
        suddenBeats, suddenBars, nBars, beatsPerBar, isSoloTwoStaff,
        stateTensor=posteriorView, mixerSolution=mixerSolution,
        nPresetInstruments=(1 if isSoloTwoStaff else len(preset.instruments)),
        flagTopVoiceFn=_flagTopVoiceNotes,
    )
    hiddenBeatDyns, hiddenDynTransitions, sphereHairpins, nSpPrint, nSpPerf, nSpKnots, transientDyns, beatDynsByInst = _solvePlaybackAndHairpins(
        baseGraph, audio, preset, sampleRate, shapedNotes, beatSpans, smoothBeatRmsDb,
        printedBarDyns, suddenBeats, suddenBars, beatsPerBar, nBeats, stateTensor, barBeatRanges=barBeatRanges,
    )
    motifGraph = buildScoreMotifGraph(notes=shapedNotes, nBars=nBars, beatTimesSec=bts, tempoBpm=baseGraph.tempoBpm, beatsPerBar=beatsPerBar)
    finalNotes, preferredGrids, populisDescs, artCleared = _runPopulisNodeConsensus(
        shapedNotes, nBars, bts, baseGraph.tempoBpm, beatsPerBar, suddenBars, motifGraph=motifGraph,
        downbeatBeatIndices=dbs,
    )
    return _assembleGcOutput(
        baseGraph, baseProfile, preset, finalNotes, sphereHairpins, smoothBeatBpms,
        hiddenBeatDyns, connectedBars, preferredGrids, populisDescs, suddenBeats, suddenBars,
        dict(
            n_bars=nBars, jitter_before=jitterBefore, jitter_after=jitterAfter, drift_ms=driftMs,
            oct_fixed=octFixed, flips_fixed=flipsFixed, art_cleared=artCleared, dyn_changes=dynChanges,
            hidden_dyn_transitions=hiddenDynTransitions, n_sp_print=nSpPrint, n_sp_perf=nSpPerf, n_sp_knots=nSpKnots,
        ),
        transientDynamics=transientDyns,
        beatDynsByInst=beatDynsByInst,
    )
