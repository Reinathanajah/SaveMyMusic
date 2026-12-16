from __future__ import annotations

import math

import numpy as np
from pydantic import Field

from engine.conductor.PopulisConsensus import (  # noqa: F401
    PopulisBarDescriptor,
    _enforceScalarRunErgonomics,
    _runPopulisNodeConsensus,
)
from engine.conductor.RMSGainCalibrator import (  # noqa: F401
    ClosedLoopRMSCalibrationReport,
    calibrateBeatDynamicsClosedLoopRms,
    evaluateDryWavEnvelopeMetrics,
)
from engine.conductor.RoutingPolicy import (  # noqa: F401
    MUSESOUNDS_1NOTE_DBFS,
    EnsembleTier,
    FeatureRoutingPlan,
    InstrumentArchetype,
    PitchFrontendMode,
    _DYN_LEVELS,
    _MUSESOUNDS_DYN_ORDER,
    _countLogicalPlayers,
    _probeHfRolloffRatio,
    classifyInstrumentArchetype,
    planFeatureRouting,
)
from engine.conductor.SphereHairpinBuilder import (  # noqa: F401
    _measureBeatSpansAndRms,
    buildDualEntitySphereHairpins,
    reconcileHairpinsToCalibratedDynamics,
    syncDualEntitySphereHairpins,
)
from engine.conductor.TempoWaveSmoother import (  # noqa: F401
    _detectIntentionalBreakpoints,
    _noteBarIndex,
    _smoothConnectedEnergyWave,
    _smoothConnectedTempoWave,
    _smoothSegmentArray,
    _solveGlobalPrintedDynamics,
    solveMusesoundsInverseBeatDynamics,
)
from engine.coupled.PosteriorAttributeFuser import (
    fuseVelocityA9A20,
    indexPosteriorsByPitch,
    matchPosteriorRecord,
)
from engine.coupled.ScoreMotifGraph import buildScoreMotifGraph
from engine.coupled.StateTensor import StateTensor
from engine.ingress.HallReverb import HallAcousticProfile
from engine.Schema import CamelModel, CandidateNoteGraph, HairpinEvent, InstrumentationPreset, MixerSolution, NoteEvent
from engine.synthesis.SphereManifold import (
    SphereBarNode,
    SphereManifoldProfile,
    buildSphereEmotionalManifold,
)


class GlobalControllerReport(CamelModel):
    """Centralized telemetry from `GlobalController` (unified conductor/captain)."""

    totalBars: int = 0
    totalBeats: int = 0
    suddenTempoBreakpoints: list[int] = Field(default_factory=list)
    suddenDynamicBreakpoints: list[int] = Field(default_factory=list)
    tempoJitterBeforeBpm: float = 0.0
    tempoJitterAfterBpm: float = 0.0
    timeIntegralDriftMs: float = 0.0
    populisChainsCount: int = 0
    populisPreferredBars: int = 0
    scalarOctaveSplitsFixed: int = 0
    scalarHandFlipsSmoothed: int = 0
    populisArticulationGlitchesCleared: int = 0
    printedDynamicChanges: int = 0
    musesoundsHiddenDynTransitions: int = 0
    spherePrintHairpins: int = 0
    spherePerformHairpins: int = 0
    spherePerformKnots: int = 0
    velocitySpreadP90P10: float = 0.0


def _smoothSphereBarNodes(
    baseBars: list[SphereBarNode],
    smoothBeatBpms: list[float],
    suddenBars: set[int],
    nBars: int,
    beatsPerBar: int,
) -> tuple[list[SphereBarNode], np.ndarray]:
    cutsBar = sorted({0, nBars} | {b for b in suddenBars if 0 < b < nBars})
    thetasArr = _smoothSegmentArray(np.array([bn.thetaRad for bn in baseBars], dtype=np.float64), cutsBar, 1.0)
    phisArr = _smoothSegmentArray(np.array([bn.phiRad for bn in baseBars], dtype=np.float64), cutsBar, 1.1)
    radsArr = _smoothSegmentArray(np.array([bn.radius for bn in baseBars], dtype=np.float64), cutsBar, 1.0)
    connected: list[SphereBarNode] = []
    for mI, bn in enumerate(baseBars):
        b0, b1 = mI * beatsPerBar, min(len(smoothBeatBpms), (mI + 1) * beatsPerBar)
        mBpms = smoothBeatBpms[b0:b1] if b0 < len(smoothBeatBpms) else [bn.meanBpm]
        connected.append(
            bn.model_copy(
                update={
                    "thetaRad": round(float(thetasArr[mI]), 4),
                    "phiRad": round(float(phisArr[mI]), 4),
                    "radius": round(float(max(0.05, radsArr[mI])), 4),
                    "meanBpm": round(float(np.mean(mBpms)), 2),
                    "beatBpms": mBpms,
                }
            )
        )
    return connected, phisArr


def _flagTopVoiceNotes(notes: list[NoteEvent]) -> list[bool]:
    orderedIdx = sorted(range(len(notes)), key=lambda i: (notes[i].onsetSec, -notes[i].midiPitch))
    isTopVoice = [False] * len(notes)
    clS = 0
    while clS < len(orderedIdx):
        tR = notes[orderedIdx[clS]].onsetSec
        clE = clS + 1
        while clE < len(orderedIdx) and (notes[orderedIdx[clE]].onsetSec - tR) <= 0.032:
            clE += 1
        bestI = max(orderedIdx[clS:clE], key=lambda idx_n: notes[idx_n].midiPitch)
        isTopVoice[bestI] = True
        clS = clE
    return isTopVoice


def _noteVoicingDelta(instrumentId: str, isTop: bool, isTwoHandPiano: bool) -> float:
    if isTwoHandPiano:
        if instrumentId == "piano_rh":
            return 3.0 if isTop else 1.0
        return 0.0
    return 2.0 if isTop else 0.0


def _resolveNoteDynamicWithMixer(
    baseDyn: str,
    instrumentId: str,
    isMultiInst: bool,
    mixerDynamics: dict[str, str] | None,
) -> str:
    """R11: Blend per-instrument `MixerSolution.instrumentDynamics` on multi-instrument ensembles."""
    if not isMultiInst or not mixerDynamics:
        return baseDyn
    instDyn = mixerDynamics.get(instrumentId)
    if instDyn not in _DYN_LEVELS or baseDyn not in _DYN_LEVELS:
        return baseDyn
    # Blend bar contour with instrument timbre-balance offset (+/- 1 dynamic step max)
    baseRank = _DYN_LEVELS.index(baseDyn)
    instRank = _DYN_LEVELS.index(instDyn)
    adjRank = max(0, min(len(_DYN_LEVELS) - 1, baseRank + int(np.clip(instRank - 3, -1, 1))))
    return _DYN_LEVELS[adjRank]


def _noteBeatIndex(
    onsetSec: float,
    beatStarts: np.ndarray,
    beatSpans: list[tuple[float, float]],
    maxIdx: int,
) -> int:
    """Match GridViterbiDP's +0.045-beat early-downbeat wraparound guard so bar dynamics land on div 0."""
    kBeat = max(0, min(maxIdx, int(np.searchsorted(beatStarts, onsetSec, side="right")) - 1))
    if kBeat + 1 < len(beatSpans):
        bT0, bT1 = beatSpans[kBeat]
        if onsetSec >= bT1 - 0.045 * max(0.05, bT1 - bT0):
            kBeat = min(maxIdx, kBeat + 1)
    return kBeat


def _shapeConnectedNoteVelocities(
    ergNotes: list[NoteEvent],
    beatSpans: list[tuple[float, float]],
    smoothBeatRmsDb: np.ndarray,
    phisArr: np.ndarray,
    printedBarDyns: list[str],
    suddenBeats: set[int],
    suddenBars: set[int],
    nBars: int,
    beatsPerBar: int,
    isTwoHandPiano: bool,
    stateTensor: StateTensor | None = None,
    mixerSolution: MixerSolution | None = None,
    nPresetInstruments: int = 1,
) -> list[NoteEvent]:
    bP06 = float(np.percentile(smoothBeatRmsDb, 6))
    bSpan = max(3.0, float(np.percentile(smoothBeatRmsDb, 95)) - bP06)
    beatStarts = np.array([s[0] for s in beatSpans], dtype=np.float64) if beatSpans else np.array([0.0])
    isTopVoice = _flagTopVoiceNotes(ergNotes)
    breakBeats = set(suddenBeats) | {m * beatsPerBar for m in suddenBars}
    postIdx = indexPosteriorsByPitch(stateTensor.posteriors) if (stateTensor is not None and stateTensor.posteriors) else None
    isMultiInst = (not isTwoHandPiano) and nPresetInstruments > 1
    mixerDyns = mixerSolution.instrumentDynamics if mixerSolution is not None else None

    finalNotes: list[NoteEvent] = []
    for idxN, n in enumerate(ergNotes):
        kBeat = _noteBeatIndex(n.onsetSec, beatStarts, beatSpans, len(smoothBeatRmsDb) - 1)
        mI = max(0, min(nBars - 1, kBeat // beatsPerBar))
        bT0, bT1 = beatSpans[kBeat]
        frac = float(np.clip((n.onsetSec - bT0) / max(0.05, bT1 - bT0), 0.0, 1.0))
        nxtK = min(len(smoothBeatRmsDb) - 1, kBeat + 1)
        eDb = (
            float(smoothBeatRmsDb[kBeat])
            if nxtK in breakBeats
            else float((1.0 - frac) * smoothBeatRmsDb[kBeat] + frac * smoothBeatRmsDb[nxtK])
        )
        acousticTarget = 50.0 + 58.0 * float(np.clip((eDb - bP06) / bSpan, 0.0, 1.0))
        rawV = float(n.rawVelocity if n.rawVelocity is not None else n.velocity)
        phiDelta = 2.5 * math.sin(float(phisArr[mI])) if mI < len(phisArr) else 0.0
        voicingDelta = _noteVoicingDelta(n.instrumentId, isTopVoice[idxN], isTwoHandPiano)
        rec = matchPosteriorRecord(n.midiPitch, float(n.onsetSec), postIdx) if postIdx is not None else None
        vFinal = fuseVelocityA9A20(rawV, acousticTarget, phiDelta, voicingDelta, rec)
        barDyn = printedBarDyns[mI] if mI < len(printedBarDyns) else n.dynamic
        dynLbl = _resolveNoteDynamicWithMixer(barDyn, n.instrumentId, isMultiInst, mixerDyns)
        finalNotes.append(n.model_copy(update={"velocity": vFinal, "dynamic": dynLbl}))
    return finalNotes


def _collectBarVelocityStats(
    ergNotes: list[NoteEvent],
    bts: list[float],
    tempoBpm: float,
    nBars: int,
    beatsPerBar: int,
) -> tuple[list[int], np.ndarray]:
    barVels: list[list[int]] = [[] for _ in range(nBars)]
    for n in ergNotes:
        mI = min(nBars - 1, _noteBarIndex(n.onsetSec, bts, tempoBpm, beatsPerBar) - 1)
        barVels[mI].append(n.velocity)
    barNoteCounts = [len(v) for v in barVels]
    barPeakVel = np.array([float(np.percentile(v, 80)) if v else 64.0 for v in barVels], dtype=np.float64)
    return barNoteCounts, barPeakVel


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
) -> tuple[list[HairpinEvent], int, int, int]:
    isGrand = len(preset.instruments) == 2 and {i.id for i in preset.instruments} == {"piano_rh", "piano_lh"}
    if not (isGrand or len(preset.instruments) == 1):
        return list(baseGraph.hairpins), 0, 0, hiddenDynTransitions
    leadId = "piano_rh" if isGrand else preset.instruments[0].id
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


def _fermataBeatIndices(formMarkers: list, beatsPerBar: int, nBeats: int) -> set[int]:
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
    baseGraph: CandidateNoteGraph,
    baseProfile: SphereManifoldProfile,
    preset: InstrumentationPreset,
    finalNotes: list[NoteEvent],
    sphereHairpins: list[HairpinEvent],
    smoothBeatBpms: list[float],
    hiddenBeatDyns: list[str],
    connectedBars: list[SphereBarNode],
    preferredGrids: dict[int, str],
    populisDescs: list[PopulisBarDescriptor],
    suddenBeats: set[int],
    suddenBars: set[int],
    metrics: dict[str, float | int],
) -> tuple[CandidateNoteGraph, SphereManifoldProfile, GlobalControllerReport]:
    counts, velSpread = _countNotesByInst(finalNotes, preset)
    connectedProfile = baseProfile.model_copy(update={"beatTemposBpm": smoothBeatBpms, "bars": connectedBars})
    gcReport = GlobalControllerReport(
        totalBars=int(metrics["n_bars"]),
        totalBeats=len(smoothBeatBpms),
        suddenTempoBreakpoints=sorted(suddenBeats),
        suddenDynamicBreakpoints=sorted(m + 1 for m in suddenBars),
        tempoJitterBeforeBpm=float(metrics["jitter_before"]),
        tempoJitterAfterBpm=float(metrics["jitter_after"]),
        timeIntegralDriftMs=float(metrics["drift_ms"]),
        populisChainsCount=len({d.chainId for d in populisDescs}) if populisDescs else 0,
        populisPreferredBars=len(preferredGrids),
        scalarOctaveSplitsFixed=int(metrics["oct_fixed"]),
        scalarHandFlipsSmoothed=int(metrics["flips_fixed"]),
        populisArticulationGlitchesCleared=int(metrics["art_cleared"]),
        printedDynamicChanges=int(metrics["dyn_changes"]),
        musesoundsHiddenDynTransitions=int(metrics["hidden_dyn_transitions"]),
        spherePrintHairpins=int(metrics["n_sp_print"]),
        spherePerformHairpins=int(metrics["n_sp_perf"]),
        spherePerformKnots=int(metrics["n_sp_knots"]),
        velocitySpreadP90P10=velSpread,
    )
    updatedGraph = baseGraph.model_copy(
        update={
            "notes": finalNotes,
            "notesPerInstrument": counts,
            "hairpins": sphereHairpins,
            "beatTemposBpm": smoothBeatBpms,
            "beatPlaybackDynamics": hiddenBeatDyns,
            "sphereProfile": connectedProfile.model_dump(),
            "populisPreferredGrids": preferredGrids,
            "populisMotifAnchors": {
                d.measureNumber: d.motifAnchorBar for d in populisDescs if d.motifAnchorBar is not None
            },
            "globalControllerReport": gcReport.model_dump(),
        }
    )
    return updatedGraph, connectedProfile, gcReport


def runGlobalController(
    graph: CandidateNoteGraph,
    audio: np.ndarray,
    preset: InstrumentationPreset,
    sampleRate: int = 44100,
    hallProfile: HallAcousticProfile | None = None,
    referenceDryAudio: np.ndarray | None = None,
    stateTensor: StateTensor | None = None,
    mixerSolution: MixerSolution | None = None,
) -> tuple[CandidateNoteGraph, SphereManifoldProfile, GlobalControllerReport]:
    """Central Captain (`GlobalController`) coordinating expressive & structural internal features."""
    baseGraph, baseProfile = buildSphereEmotionalManifold(
        graph=graph, audio=audio, sampleRate=sampleRate,
        hallProfile=hallProfile, referenceDryAudio=referenceDryAudio,
    )
    beatsPerBar = max(1, int(round(baseGraph.timeSigNum * (4.0 / baseGraph.timeSigDen))))
    bts = baseGraph.beatTimesSec
    nBeats, nBars = len(baseProfile.beatTemposBpm), max(1, baseProfile.totalBars)
    noteInsts = {n.instrumentId for n in baseGraph.notes}
    isTwoHandPiano = "piano_rh" in noteInsts and "piano_lh" in noteInsts

    ergNotes, octFixed, flipsFixed = _enforceScalarRunErgonomics(baseGraph.notes, isTwoHandPiano=isTwoHandPiano)
    barRmsDb = np.array([bn.rmsDb for bn in baseProfile.bars], dtype=np.float64) if baseProfile.bars else np.full(nBars, -24.0)
    barNoteCounts, barPeakVel = _collectBarVelocityStats(ergNotes, bts, baseGraph.tempoBpm, nBars, beatsPerBar)

    suddenBeats, suddenBars = _detectIntentionalBreakpoints(
        baseProfile.beatTemposBpm, barRmsDb, barPeakVel, beatsPerBar, baseGraph.formMarkers,
        regimeBoundariesSec=baseGraph.regimeBoundariesSec, beatTimesSec=bts, tempoBpm=baseGraph.tempoBpm,
    )
    smoothBeatBpms, jitterBefore, jitterAfter, driftMs = _smoothConnectedTempoWave(
        baseProfile.beatTemposBpm, suddenBeats, _fermataBeatIndices(baseGraph.formMarkers, beatsPerBar, nBeats), 1.65
    )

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

    primaryArch: InstrumentArchetype = (
        classifyInstrumentArchetype(preset.instruments[0]) if preset.instruments else "hammered_plucked_poly"
    )
    hiddenBeatDyns, hiddenDynTransitions = solveMusesoundsInverseBeatDynamics(
        ergNotes, baseGraph.pedals, beatSpans, smoothBeatRmsDb,
        suddenBeats, suddenBars, beatsPerBar, primaryArch, hysteresisDb=2.0,
        printedBarDyns=printedBarDyns,
    )
    sphereHairpins, nSpPrint, nSpPerf, nSpKnots = _buildSphereHairpinsForPreset(
        baseGraph, preset, hiddenBeatDyns, hiddenDynTransitions,
        beatSpans, smoothBeatRmsDb, printedBarDyns, suddenBeats, suddenBars, beatsPerBar,
    )
    finalNotes = _shapeConnectedNoteVelocities(
        ergNotes, beatSpans, smoothBeatRmsDb, phisArr, printedBarDyns,
        suddenBeats, suddenBars, nBars, beatsPerBar, isTwoHandPiano,
        stateTensor=stateTensor, mixerSolution=mixerSolution, nPresetInstruments=len(preset.instruments),
    )
    motifGraph = buildScoreMotifGraph(
        notes=finalNotes, nBars=nBars, beatTimesSec=bts, tempoBpm=baseGraph.tempoBpm, beatsPerBar=beatsPerBar,
    )
    if stateTensor is not None and stateTensor.motifLedger is not None:
        stateTensor.motifLedger.motifGraph = motifGraph
    finalNotes, preferredGrids, populisDescs, artCleared = _runPopulisNodeConsensus(
        finalNotes, nBars, bts, baseGraph.tempoBpm, beatsPerBar, suddenBars, motifGraph=motifGraph,
    )
    return _assembleGcOutput(
        baseGraph, baseProfile, preset, finalNotes, sphereHairpins, smoothBeatBpms,
        hiddenBeatDyns, connectedBars, preferredGrids, populisDescs, suddenBeats, suddenBars,
        dict(
            n_bars=nBars, jitter_before=jitterBefore, jitter_after=jitterAfter, drift_ms=driftMs,
            oct_fixed=octFixed, flips_fixed=flipsFixed, art_cleared=artCleared, dyn_changes=dynChanges,
            hidden_dyn_transitions=hiddenDynTransitions, n_sp_print=nSpPrint, n_sp_perf=nSpPerf, n_sp_knots=nSpKnots,
        ),
    )
