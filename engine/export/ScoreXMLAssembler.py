from __future__ import annotations

import math
import xml.etree.ElementTree as ET

from engine.export.DurationDecomposer import _MeasureEvent
from engine.export.EngravingLayoutPass import (
    _rawBarClefTarget, computeMultiVoiceOverlapDivs, computePrintedKeyChanges, computeSecondaryActiveDivs,
    estimateChromaticTension, planGrandStaffBarClefs, planMidMeasureClefs, planSharedTupletBeats,
)
from engine.export.HarmonicPitchSpeller import reconcileSpellingFifths
from engine.export.MeasureXMLEmitter import _emitVoiceMeasure
from engine.export.NoteXMLBuilder import _appendBarlineElements, _appendFormDirection, _appendTempoWordDirection, reconcilePartSlurs
from engine.export.OctaveShiftPlanner import closeOpenSpannersForCadenza
from engine.export.OrnamentXMLBuilder import appendDivisionsChange, computeCadenzaMeasureDivScale, emitCadenzaMeasureVoice
from engine.export.ScoreMapBuilder import (  # noqa: F401
    _MIN_TEMPO_BPM, _ScoreMaps, _bucketGraphEvents, _buildBeatIndexedMap, _collectMeasureMarkers,
    _computeTotalMeasures, _filterContradictoryTempoWords, _prepareScoreMaps,
)
from engine.Schema import CandidateNoteGraph, FormMarkerEvent, InstrumentationPreset, InstrumentSpec

# GM MIDI melodic channel pool strictly excluding channel 10 (percussion drum kit)
_MELODIC_MIDI_CHANNELS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16)


def _joinUniqueWords(groups: list[list[str]]) -> str:
    seen: set[str] = set()
    out: list[str] = []
    for grp in groups:
        for txt in grp:
            clean = txt.strip()
            key = clean.lower()
            if clean and key not in seen:
                seen.add(key)
                out.append(clean)
    return ", ".join(out)


def _isGrandStaffPiano(preset: InstrumentationPreset) -> bool:
    return len(preset.instruments) == 2 and {i.id for i in preset.instruments} == {"piano_rh", "piano_lh"}


def _shouldCloseSlurAtBarEnd(
    buckets: dict[tuple[str, int, int], list[_MeasureEvent]],
    instId: str, voiceIdx: int, mIdx: int, totalMeasures: int,
) -> bool:
    """R10: Close open slurs cleanly at EOF, polyphonic bar splits, or when next bar starts with a rest."""
    if mIdx >= totalMeasures - 1:
        return True
    otherVoice = 2 if voiceIdx == 1 else 1
    if any(not e[8] for e in buckets.get((instId, otherVoice, mIdx), ())):
        return True
    nxtEvts = [e for e in buckets.get((instId, voiceIdx, mIdx + 1), ()) if not e[8]]
    if (not nxtEvts) or (min(e[0] for e in nxtEvts) > 0):
        return True
    return any(e[6] in ("staccato", "staccatissimo") for e in nxtEvts if e[0] == 0)


def _writtenKeyFifths(concertFifths: int, transposeSemitones: int) -> int:
    chrom = int(transposeSemitones) - 12 * int(math.trunc(transposeSemitones / 12))
    if chrom == 0:
        return max(-7, min(7, int(concertFifths)))
    delta = (-chrom * 7) % 12
    if delta > 6:
        delta -= 12
    written = int(concertFifths) + delta
    if written > 7:
        return written - 12
    return written + 12 if written < -7 else written


def _appendScorePart(
    partList: ET.Element, pid: str, name: str, abbr: str, sound: str, channel: int, program: int, volume: int,
) -> None:
    sp = ET.SubElement(partList, "score-part", id=pid)
    ET.SubElement(sp, "part-name").text = name
    ET.SubElement(sp, "part-abbreviation").text = abbr
    si = ET.SubElement(sp, "score-instrument", id=f"{pid}-I1")
    ET.SubElement(si, "instrument-name").text = name
    ET.SubElement(si, "instrument-sound").text = sound
    mi = ET.SubElement(sp, "midi-instrument", id=f"{pid}-I1")
    ET.SubElement(mi, "midi-channel").text = str(channel)
    ET.SubElement(mi, "midi-program").text = str(program)
    ET.SubElement(mi, "volume").text = str(volume)


def _appendStaffClefChange(mEl: ET.Element, staffNum: int, clef: tuple[str, str]) -> None:
    clefEl = ET.SubElement(ET.SubElement(mEl, "attributes"), "clef", number=str(staffNum))
    ET.SubElement(clefEl, "sign").text, ET.SubElement(clefEl, "line").text = clef


def _appendKeyChangeAttributes(mEl: ET.Element, fifths: int, mode: str) -> None:
    keyEl = ET.SubElement(ET.SubElement(mEl, "attributes"), "key")
    ET.SubElement(keyEl, "fifths").text, ET.SubElement(keyEl, "mode").text = str(fifths), mode


def _appendMeasureAttributes(
    mEl: ET.Element, graph: CandidateNoteGraph, divisions: int, staves: int | None,
    clefs: list[tuple[str, str]], transposeSemitones: int = 0,
    keyFifths: int | None = None, keyMode: str | None = None,
) -> None:
    attr = ET.SubElement(mEl, "attributes")
    ET.SubElement(attr, "divisions").text = str(divisions)
    keyEl = ET.SubElement(attr, "key")
    effFifths = _writtenKeyFifths(graph.keyFifths, transposeSemitones) if keyFifths is None else keyFifths
    ET.SubElement(keyEl, "fifths").text = str(effFifths)
    ET.SubElement(keyEl, "mode").text = graph.keyMode if keyMode is None else keyMode
    timeEl = ET.SubElement(attr, "time")
    ET.SubElement(timeEl, "beats").text, ET.SubElement(timeEl, "beat-type").text = str(graph.timeSigNum), str(graph.timeSigDen)
    if staves is not None:
        ET.SubElement(attr, "staves").text = str(staves)
    for cIdx, (sign, line) in enumerate(clefs, start=1):
        clef = ET.SubElement(attr, "clef", number=str(cIdx)) if staves is not None else ET.SubElement(attr, "clef")
        ET.SubElement(clef, "sign").text, ET.SubElement(clef, "line").text = sign, line
    if transposeSemitones != 0:
        octShift = int(math.trunc(transposeSemitones / 12))
        chromShift = int(transposeSemitones) - 12 * octShift
        diatShift = int(round(chromShift * 7.0 / 12.0))
        transEl = ET.SubElement(attr, "transpose")
        ET.SubElement(transEl, "diatonic").text, ET.SubElement(transEl, "chromatic").text = str(diatShift), str(chromShift)
        if octShift != 0:
            ET.SubElement(transEl, "octave-change").text = str(octShift)


def _appendBackup(mEl: ET.Element, measureDivs: int) -> None:
    ET.SubElement(ET.SubElement(mEl, "backup"), "duration").text = str(measureDivs)


def _allVoiceEvents(buckets: dict[tuple[str, int, int], list[_MeasureEvent]], instId: str, mIdx: int) -> list[_MeasureEvent]:
    out: list[_MeasureEvent] = []
    for v in (1, 2, 3, 4):
        out.extend(buckets.get((instId, v, mIdx), ()))
    return out


def _collectMeasureOnsetDivs(
    buckets: dict[tuple[str, int, int], list[_MeasureEvent]], instIds: tuple[str, ...], mIdx: int,
) -> set[int]:
    return {e[0] for iid in instIds for v in (1, 2, 3, 4) for e in buckets.get((iid, v, mIdx), ())}


def _emitSecondaryVoices(
    mEl: ET.Element, instId: str, mIdx: int, voiceOffset: int, staffNum: int | None,
    slurOffset: int, locFifths: int, locMode: str, graph: CandidateNoteGraph,
    smaps: _ScoreMaps, slurs: list[list[bool]], transposeSemitones: int = 0,
    scoreKeyFifths: int | None = None,
    sharedTupletBeats: set[int] | None = None,
    multiVoiceOverlaps: list[tuple[int, int]] | None = None,
) -> None:
    for v in (2, 3, 4):
        evts = smaps.buckets.get((instId, v, mIdx), [])
        if not evts:
            continue
        if transposeSemitones != 0:
            evts = _transposeMeasureEvents(evts, transposeSemitones)
        safeSlurNum = ((slurOffset + v - 1) % 6) + 1
        _appendBackup(mEl, smaps.measureDivs)
        _emitVoiceMeasure(
            mEl, evts, smaps.measureDivs, voice=voiceOffset + v, timeSigNum=graph.timeSigNum,
            timeSigDen=graph.timeSigDen, divisions=smaps.divisions, slurState=slurs[slurOffset + v - 1],
            staffNum=staffNum, keyFifths=locFifths, keyMode=locMode, emitDynamics=False,
            slurNumber=safeSlurNum, emitNoteVelocity=smaps.useSphereVelocity,
            closeSlurAtMeasureEnd=_shouldCloseSlurAtBarEnd(smaps.buckets, instId, v, mIdx, smaps.totalMeasures),
            arpMap=smaps.arpMaps.get((instId, v, mIdx)),
            graceMap=smaps.graceMaps.get((instId, v, mIdx)),
            scoreKeyFifths=scoreKeyFifths,
            sharedTupletBeats=sharedTupletBeats,
            hideFillerRests=True,
            multiVoiceOverlaps=multiVoiceOverlaps,
            softDnaSummary=graph.softDnaSummary,
        )


def _emitGrandStaffMeasureAttrs(
    mEl: ET.Element, mIdx: int, targetDivs: int, curDivs: int,
    printedKey: tuple[int, str] | None,
    targetRhClef: tuple[str, str], targetLhClef: tuple[str, str],
    rhClef: tuple[str, str], lhClef: tuple[str, str],
    graph: CandidateNoteGraph,
) -> tuple[tuple[str, str], tuple[str, str], int]:
    if mIdx == 0:
        initKey = printedKey if printedKey is not None else (graph.keyFifths, graph.keyMode)
        _appendMeasureAttributes(
            mEl, graph, targetDivs,
            staves=2, clefs=[targetRhClef, targetLhClef], keyFifths=initKey[0], keyMode=initKey[1],
        )
        return targetRhClef, targetLhClef, targetDivs
    if targetDivs != curDivs:
        appendDivisionsChange(mEl, targetDivs)
    if printedKey is not None:
        _appendKeyChangeAttributes(mEl, printedKey[0], printedKey[1])
    if targetRhClef != rhClef:
        rhClef = targetRhClef
        _appendStaffClefChange(mEl, staffNum=1, clef=rhClef)
    if targetLhClef != lhClef:
        lhClef = targetLhClef
        _appendStaffClefChange(mEl, staffNum=2, clef=lhClef)
    return rhClef, lhClef, targetDivs


def _resolveGrandStaffTargetClefs(
    mIdx: int, rhClef: tuple[str, str], lhClef: tuple[str, str],
    rhBarClefs: dict[int, tuple[str, str]], lhBarClefs: dict[int, tuple[str, str]],
    buckets: dict[tuple[str, int, int], list[_MeasureEvent]],
) -> tuple[tuple[str, str], tuple[str, str]]:
    tRh = _rawBarClefTarget(rhClef, _allVoiceEvents(buckets, "piano_rh", mIdx), isRh=True) if (mIdx > 0 and rhClef != rhBarClefs.get(mIdx - 1, ("G", "2"))) else rhBarClefs.get(mIdx, rhClef)
    tLh = _rawBarClefTarget(lhClef, _allVoiceEvents(buckets, "piano_lh", mIdx), isRh=False) if (mIdx > 0 and lhClef != lhBarClefs.get(mIdx - 1, ("F", "4"))) else lhBarClefs.get(mIdx, lhClef)
    return tRh, tLh


def _writeGrandStaffPiano(
    score: ET.Element, partList: ET.Element, graph: CandidateNoteGraph,
    preset: InstrumentationPreset, smaps: _ScoreMaps,
) -> None:
    rhInst = preset.byId("piano_rh")
    _appendScorePart(partList, "P1", "Piano", "Pno.", rhInst.musicxmlSound, 1, rhInst.midiProgram, 80)
    partEl = ET.SubElement(score, "part", id="P1")
    dynState: list[str | None] = [None]
    slurs: list[list[bool]] = [[False] for _ in range(8)]
    lastSoundTempo: list[float | None] = [None]
    lastPlaybackDyn: list[str | None] = [None]
    activeWedgeRh, activeWedgeLh = [False], [False]
    activeWedgeRhHid: list[bool | None] = [None]
    activeWedgeLhHid: list[bool | None] = [None]
    openOctaveByStaff: dict[int | None, tuple[str, int]] = {}
    simileRh: list[object] = [(1, 1), 0]
    simileLh: list[object] = [(1, 1), 0]
    printedKeys = computePrintedKeyChanges(
        graph.barLocalKeys, smaps.totalMeasures, (graph.keyFifths, graph.keyMode),
        estimateChromaticTension(graph), softDnaSummary=graph.softDnaSummary,
    )
    rhBarClefs, lhBarClefs = planGrandStaffBarClefs(smaps.buckets, smaps.totalMeasures)
    sharedTupByBar = planSharedTupletBeats(smaps.buckets, smaps.totalMeasures, smaps.divisions)
    rhClef, lhClef = ("G", "2"), ("F", "4")
    curLocalKey = graph.barLocalKeys.get(1, (graph.keyFifths, graph.keyMode))
    curPrintedFifths = printedKeys.get(1, curLocalKey)[0]
    curDivs = smaps.divisions

    for mIdx in range(smaps.totalMeasures):
        mEl = ET.SubElement(partEl, "measure", number=str(mIdx + 1))
        curLocalKey = graph.barLocalKeys.get(mIdx + 1, curLocalKey)
        pKey = printedKeys.get(mIdx + 1)
        if pKey is not None:
            curPrintedFifths = pKey[0]
        effLocalKey = (reconcileSpellingFifths(curLocalKey[0], curPrintedFifths), curLocalKey[1])
        rhCad = smaps.cadenzaByStaffBar.get(("piano_rh", mIdx))
        lhCad = smaps.cadenzaByStaffBar.get(("piano_lh", mIdx))
        isCadM = (rhCad is not None) or (lhCad is not None)
        cadScale = computeCadenzaMeasureDivScale(rhCad, lhCad, graph, smaps.measureDivs) if isCadM else 1
        tRh, tLh = _resolveGrandStaffTargetClefs(mIdx, rhClef, lhClef, rhBarClefs, lhBarClefs, smaps.buckets)
        rhClef, lhClef, curDivs = _emitGrandStaffMeasureAttrs(
            mEl, mIdx, smaps.divisions * cadScale, curDivs, pKey, tRh, tLh, rhClef, lhClef, graph,
        )

        mForms = smaps.formByMeasure.get(mIdx, [])
        _appendBarlineElements(mEl, mForms, location="left")
        for fm in mForms:
            if fm.markerType in {"segno", "coda", "rehearsal"}:
                _appendFormDirection(mEl, fm, staffNum=1)
        for label in smaps.tempoWordsByMeasure.get(mIdx, []):
            _appendTempoWordDirection(mEl, label, staffNum=1, placement="above")
        barExpr = _joinUniqueWords([smaps.exprWordsMap.get((iid, mIdx), []) for iid in ("all", "piano_rh", "piano_lh")])
        if barExpr:
            _appendTempoWordDirection(mEl, barExpr, staffNum=1, placement="below")
        if isCadM:
            rhClef, lhClef = _emitGrandStaffCadenzaVoices(
                mEl, mIdx, rhCad, lhCad, graph, smaps, dynState, lastSoundTempo, effLocalKey, curPrintedFifths,
                cadScale, rhClef, lhClef, activeWedgeRh, activeWedgeLh, activeWedgeRhHid, activeWedgeLhHid, openOctaveByStaff,
            )
        else:
            rhClef, lhClef = _emitGrandStaffMeasureVoices(
                mEl, mIdx, mForms, graph, smaps, dynState, slurs, lastSoundTempo,
                lastPlaybackDyn, activeWedgeRh, activeWedgeLh, effLocalKey, curPrintedFifths,
                openOctaveByStaff, rhClef, lhClef, sharedTupByBar.get(mIdx, set()), simileRh, simileLh,
                nextRhClef=rhBarClefs.get(mIdx + 1), nextLhClef=lhBarClefs.get(mIdx + 1),
                activeWedgeRhHid=activeWedgeRhHid, activeWedgeLhHid=activeWedgeLhHid,
            )
        _appendBarlineElements(mEl, mForms, location="right")
    reconcilePartSlurs(partEl)


def _scaleEventsForCadenza(evts: list[_MeasureEvent], divScale: int) -> list[_MeasureEvent]:
    return [(e[0] * divScale, e[1] * divScale, *e[2:]) for e in evts]


def _scaleDirMapForCadenza(dMap: dict[int, list[str]] | None, divScale: int) -> dict[int, list[str]] | None:
    if not dMap or divScale == 1:
        return dMap
    return {d * divScale: list(v) for d, v in dMap.items()}


def _emitGrandStaffCadenzaVoices(
    mEl: ET.Element, mIdx: int, rhCad: object | None, lhCad: object | None,
    graph: CandidateNoteGraph, smaps: _ScoreMaps, dynState: list[str | None],
    lastSoundTempo: list[float | None], locKey: tuple[int, str], scoreKeyFifths: int,
    divScale: int, rhClef: tuple[str, str], lhClef: tuple[str, str],
    activeWedgeRh: list[bool] | None = None, activeWedgeLh: list[bool] | None = None,
    activeWedgeRhHid: list[bool | None] | None = None, activeWedgeLhHid: list[bool | None] | None = None,
    openOctaveByStaff: dict[int | None, tuple[str, int]] | None = None,
) -> tuple[tuple[str, str], tuple[str, str]]:
    cadStaves = ({1} if rhCad is not None else set()) | ({2} if lhCad is not None else set())
    closeOpenSpannersForCadenza(mEl, openOctaveByStaff, activeWedgeRh, activeWedgeLh, activeWedgeRhHid, activeWedgeLhHid, cadenzaStaves=cadStaves)
    locFifths, locMode = locKey
    cadDivs = smaps.divisions * divScale
    endRh, endLh = rhClef, lhClef
    if rhCad is not None:
        endRh = emitCadenzaMeasureVoice(
            mEl, rhCad, graph, smaps.measureDivs, voice=1, staffNum=1,
            keyFifths=locFifths, keyMode=locMode, scoreKeyFifths=scoreKeyFifths, dynState=dynState, emitDynamics=True,
            tempoChangeEvent=smaps.tempoChangeByMeasure.get(mIdx),
            hiddenBeatTempos=smaps.hiddenTempoByMeasure.get(mIdx), lastSoundTempo=lastSoundTempo,
            divScale=divScale, startClef=rhClef,
        ) or rhClef
    else:
        _emitVoiceMeasure(
            mEl, _scaleEventsForCadenza(smaps.buckets.get(("piano_rh", 1, mIdx), []), divScale),
            smaps.measureDivs * divScale, voice=1, timeSigNum=graph.timeSigNum,
            timeSigDen=graph.timeSigDen, divisions=cadDivs, staffNum=1,
            keyFifths=locFifths, keyMode=locMode, scoreKeyFifths=scoreKeyFifths, dynState=dynState, emitDynamics=True,
            tempoChangeEvent=smaps.tempoChangeByMeasure.get(mIdx), lastSoundTempo=lastSoundTempo,
            octaveEvents=_scaleDirMapForCadenza(smaps.octaveMap.get(("piano_rh", mIdx)), divScale),
            openOctaveByStaff=openOctaveByStaff, softDnaSummary=graph.softDnaSummary,
        )
    _appendBackup(mEl, smaps.measureDivs * divScale)
    if lhCad is not None:
        endLh = emitCadenzaMeasureVoice(
            mEl, lhCad, graph, smaps.measureDivs, voice=5, staffNum=2,
            keyFifths=locFifths, keyMode=locMode, scoreKeyFifths=scoreKeyFifths, dynState=None, emitDynamics=False,
            pedalEvents=smaps.pedalMapByMeasure.get(mIdx),
            unaCordaEvents=smaps.unaCordaMapByMeasure.get(mIdx),
            divScale=divScale, startClef=lhClef,
        ) or lhClef
    else:
        _emitVoiceMeasure(
            mEl, _scaleEventsForCadenza(smaps.buckets.get(("piano_lh", 1, mIdx), []), divScale),
            smaps.measureDivs * divScale, voice=5, timeSigNum=graph.timeSigNum,
            timeSigDen=graph.timeSigDen, divisions=cadDivs, staffNum=2,
            keyFifths=locFifths, keyMode=locMode, scoreKeyFifths=scoreKeyFifths, emitDynamics=False,
            pedalEvents=_scaleDirMapForCadenza(smaps.pedalMapByMeasure.get(mIdx), divScale),
            octaveEvents=_scaleDirMapForCadenza(smaps.octaveMap.get(("piano_lh", mIdx)), divScale),
            unaCordaEvents=_scaleDirMapForCadenza(smaps.unaCordaMapByMeasure.get(mIdx), divScale),
            openOctaveByStaff=openOctaveByStaff, softDnaSummary=graph.softDnaSummary,
        )
    return endRh, endLh


def _emitGrandStaffMeasureVoices(
    mEl: ET.Element, mIdx: int, mForms: list[FormMarkerEvent], graph: CandidateNoteGraph,
    smaps: _ScoreMaps, dynState: list[str | None], slurs: list[list[bool]],
    lastSoundTempo: list[float | None], lastPlaybackDyn: list[str | None],
    activeWedgeRh: list[bool], activeWedgeLh: list[bool], locKey: tuple[int, str],
    scoreKeyFifths: int, openOctaveByStaff: dict[int | None, tuple[str, int]],
    rhClef: tuple[str, str], lhClef: tuple[str, str],
    sharedTupletBeats: set[int], simileRh: list[object], simileLh: list[object],
    nextRhClef: tuple[str, str] | None = None, nextLhClef: tuple[str, str] | None = None,
    activeWedgeRhHid: list[bool | None] | None = None, activeWedgeLhHid: list[bool | None] | None = None,
) -> tuple[tuple[str, str], tuple[str, str]]:
    rhV1 = smaps.buckets.get(("piano_rh", 1, mIdx), [])
    lhV1 = smaps.buckets.get(("piano_lh", 1, mIdx), [])
    rhHasAny = bool(_allVoiceEvents(smaps.buckets, "piano_rh", mIdx))
    hasFerm = any(fm.markerType == "fermata" for fm in mForms)
    rhFerm = hasFerm and bool(rhV1)
    lhFerm = hasFerm and bool(lhV1) and ((not rhV1) or abs(max(e[0] for e in lhV1) - max(e[0] for e in rhV1)) <= 3)
    locFifths, locMode = locKey
    rhMidClefs = planMidMeasureClefs(rhV1, rhClef, smaps.measureDivs, smaps.divisions, nextBarClef=nextRhClef)
    lhMidClefs = planMidMeasureClefs(lhV1, lhClef, smaps.measureDivs, smaps.divisions, nextBarClef=nextLhClef)
    rhSec = [smaps.buckets.get(("piano_rh", v, mIdx), []) for v in (2, 3, 4)]
    lhSec = [smaps.buckets.get(("piano_lh", v, mIdx), []) for v in (2, 3, 4)]
    rhMvOverlaps = computeMultiVoiceOverlapDivs(rhV1, rhSec, smaps.measureDivs)
    lhMvOverlaps = computeMultiVoiceOverlapDivs(lhV1, lhSec, smaps.measureDivs)
    rhSecSpans = computeSecondaryActiveDivs(rhSec, smaps.measureDivs)
    lhSecSpans = computeSecondaryActiveDivs(lhSec, smaps.measureDivs)
    allOnsetDivs = _collectMeasureOnsetDivs(smaps.buckets, ("piano_rh", "piano_lh"), mIdx) if hasFerm else None
    mHid = smaps.hiddenDynByMeasure.get(mIdx)
    rhHid, lhHid, rhLpd, lhLpd, lhDyn = (mHid, None, lastPlaybackDyn, None, None) if rhHasAny else (None, mHid, None, lastPlaybackDyn, dynState)
    _emitVoiceMeasure(
        mEl, rhV1, smaps.measureDivs, voice=1, timeSigNum=graph.timeSigNum, timeSigDen=graph.timeSigDen,
        divisions=smaps.divisions, dynState=dynState, slurState=slurs[0],
        wedgeStarts=smaps.wedgeStartsMap.get(("piano_rh", mIdx)), wedgeStops=smaps.wedgeStopsMap.get(("piano_rh", mIdx)),
        activeWedgeState=activeWedgeRh, activeWedgeHidden=activeWedgeRhHid, octaveEvents=smaps.octaveMap.get(("piano_rh", mIdx)),
        fermataEnd=rhFerm, staffNum=1, keyFifths=locFifths, keyMode=locMode, emitDynamics=True, slurNumber=1,
        hiddenBeatTempos=smaps.hiddenTempoByMeasure.get(mIdx), lastSoundTempo=lastSoundTempo,
        hiddenBeatDynamics=rhHid, lastPlaybackDyn=rhLpd, emitNoteVelocity=smaps.useSphereVelocity,
        tempoChangeEvent=smaps.tempoChangeByMeasure.get(mIdx), fallbackMeasureBpm=float(graph.tempoBpm),
        closeSlurAtMeasureEnd=_shouldCloseSlurAtBarEnd(smaps.buckets, "piano_rh", 1, mIdx, smaps.totalMeasures),
        arpMap=smaps.arpMaps.get(("piano_rh", 1, mIdx)), graceMap=smaps.graceMaps.get(("piano_rh", 1, mIdx)),
        transientDyns=smaps.transientDynMap.get(("piano_rh", mIdx)), scoreKeyFifths=scoreKeyFifths,
        openOctaveByStaff=openOctaveByStaff, midBarClefs=rhMidClefs, sharedTupletBeats=sharedTupletBeats,
        tupletSimileState=simileRh, wedgeStaffNum=1, multiVoiceOverlaps=rhMvOverlaps, secActiveSpans=rhSecSpans,
        softDnaSummary=graph.softDnaSummary, measureOnsetDivs=allOnsetDivs,
    )
    _emitSecondaryVoices(
        mEl, "piano_rh", mIdx, voiceOffset=0, staffNum=1, slurOffset=0, locFifths=locFifths, locMode=locMode,
        graph=graph, smaps=smaps, slurs=slurs, scoreKeyFifths=scoreKeyFifths,
        sharedTupletBeats=sharedTupletBeats, multiVoiceOverlaps=rhMvOverlaps,
    )
    _appendBackup(mEl, smaps.measureDivs)
    _emitVoiceMeasure(
        mEl, lhV1, smaps.measureDivs, voice=5, timeSigNum=graph.timeSigNum, timeSigDen=graph.timeSigDen,
        divisions=smaps.divisions, dynState=lhDyn, slurState=slurs[4],
        wedgeStarts=smaps.wedgeStartsMap.get(("piano_lh", mIdx)), wedgeStops=smaps.wedgeStopsMap.get(("piano_lh", mIdx)),
        activeWedgeState=activeWedgeLh, activeWedgeHidden=activeWedgeLhHid, pedalEvents=smaps.pedalMapByMeasure.get(mIdx),
        octaveEvents=smaps.octaveMap.get(("piano_lh", mIdx)), unaCordaEvents=smaps.unaCordaMapByMeasure.get(mIdx),
        fermataEnd=lhFerm, staffNum=2, keyFifths=locFifths, keyMode=locMode,
        emitDynamics=(not rhHasAny), slurNumber=5, emitNoteVelocity=smaps.useSphereVelocity,
        hiddenBeatDynamics=lhHid, lastPlaybackDyn=lhLpd,
        closeSlurAtMeasureEnd=_shouldCloseSlurAtBarEnd(smaps.buckets, "piano_lh", 1, mIdx, smaps.totalMeasures),
        arpMap=smaps.arpMaps.get(("piano_lh", 1, mIdx)), graceMap=smaps.graceMaps.get(("piano_lh", 1, mIdx)),
        transientDyns=smaps.transientDynMap.get(("piano_lh", mIdx)), scoreKeyFifths=scoreKeyFifths,
        openOctaveByStaff=openOctaveByStaff, midBarClefs=lhMidClefs, sharedTupletBeats=sharedTupletBeats,
        tupletSimileState=simileLh, wedgeStaffNum=2, multiVoiceOverlaps=lhMvOverlaps, secActiveSpans=lhSecSpans,
        softDnaSummary=graph.softDnaSummary,
    )
    _emitSecondaryVoices(
        mEl, "piano_lh", mIdx, voiceOffset=4, staffNum=2, slurOffset=4, locFifths=locFifths, locMode=locMode,
        graph=graph, smaps=smaps, slurs=slurs, scoreKeyFifths=scoreKeyFifths,
        sharedTupletBeats=sharedTupletBeats, multiVoiceOverlaps=lhMvOverlaps,
    )
    return (rhMidClefs[max(rhMidClefs)] if rhMidClefs else rhClef), (lhMidClefs[max(lhMidClefs)] if lhMidClefs else lhClef)


def _partAcceptsPedals(inst: InstrumentSpec, preset: InstrumentationPreset) -> bool:
    iid = inst.id.lower()
    if iid == "piano_rh" and any(i.id == "piano_lh" for i in preset.instruments):
        return False
    return inst.family == "keyboard" or "piano" in iid or "harp" in iid


def _transposeMeasureEvents(events: list[_MeasureEvent], transposeSemitones: int) -> list[_MeasureEvent]:
    if transposeSemitones == 0 or not events:
        return events
    if not all(0 <= int(e[2]) - transposeSemitones <= 127 for e in events):
        return events
    return [(e[0], e[1], int(e[2]) - transposeSemitones, *e[3:]) for e in events]


def _writeMultipartEnsemble(
    score: ET.Element, partList: ET.Element, graph: CandidateNoteGraph,
    preset: InstrumentationPreset, smaps: _ScoreMaps,
) -> None:
    if not preset.instruments:
        raise ValueError("InstrumentationPreset must contain at least one instrument")
    partIds: dict[str, str] = {}
    melodicIdx = 0
    for idx, inst in enumerate(preset.instruments, start=1):
        pid = f"P{idx}"
        partIds[inst.id] = pid
        if inst.family == "percussion":
            ch = 10
        else:
            ch = _MELODIC_MIDI_CHANNELS[melodicIdx % len(_MELODIC_MIDI_CHANNELS)]
            melodicIdx += 1
        rawGain = 1.0 if graph.mixerBypassed else float(graph.instrumentGains.get(inst.id, 1.0))
        safeGain = rawGain if math.isfinite(rawGain) and rawGain > 0.0 else 1.0
        vol = int(round(max(15.0, min(100.0, 80.0 * safeGain))))
        _appendScorePart(partList, pid, inst.name, inst.abbreviation, inst.musicxmlSound, ch, inst.midiProgram, vol)

    for pIdx, inst in enumerate(preset.instruments):
        _writeSingleEnsemblePart(score, partIds[inst.id], pIdx, inst, graph, preset, smaps)


def _emitEnsembleMeasureHeaders(
    mEl: ET.Element, mIdx: int, pIdx: int, instId: str, mForms: list[FormMarkerEvent], smaps: _ScoreMaps,
) -> None:
    _appendBarlineElements(mEl, mForms, location="left")
    if pIdx == 0:
        for fm in mForms:
            if fm.markerType in {"segno", "coda", "rehearsal"}:
                _appendFormDirection(mEl, fm)
        for label in smaps.tempoWordsByMeasure.get(mIdx, []):
            _appendTempoWordDirection(mEl, label)
    exprGroups = ([smaps.exprWordsMap.get(("all", mIdx), [])] if pIdx == 0 else []) + [smaps.exprWordsMap.get((instId, mIdx), [])]
    barExpr = _joinUniqueWords(exprGroups)
    if barExpr:
        _appendTempoWordDirection(mEl, barExpr)


def _emitEnsembleMeasureAttrs(
    mEl: ET.Element, mIdx: int, curLocalKey: tuple[int, str], pKey: tuple[int, str] | None,
    curPrintedFifths: int, tSemi: int, inst: InstrumentSpec, graph: CandidateNoteGraph, divisions: int,
) -> int:
    if mIdx == 0:
        initKey = pKey if pKey is not None else curLocalKey
        curPrintedFifths = _writtenKeyFifths(initKey[0], tSemi)
        _appendMeasureAttributes(
            mEl, graph, divisions, staves=None, clefs=[(inst.clefSign, str(inst.clefLine))],
            transposeSemitones=tSemi, keyFifths=curPrintedFifths, keyMode=initKey[1],
        )
    elif pKey is not None:
        curPrintedFifths = _writtenKeyFifths(pKey[0], tSemi)
        _appendKeyChangeAttributes(mEl, curPrintedFifths, pKey[1])
    return curPrintedFifths


def _writeSingleEnsemblePart(
    score: ET.Element, pid: str, pIdx: int, inst: InstrumentSpec,
    graph: CandidateNoteGraph, preset: InstrumentationPreset, smaps: _ScoreMaps,
) -> None:
    partEl = ET.SubElement(score, "part", id=pid)
    dynStateP, slurs = [None], [[False] for _ in range(4)]
    lastSoundTempoP, lastPlaybackDynP = [None], [None]
    activeWedgeP, activeWedgePHid = [False], [None]
    acceptsPedals, tSemi = _partAcceptsPedals(inst, preset), int(getattr(inst, "transposeSemitones", 0) or 0)
    printedKeys = computePrintedKeyChanges(
        graph.barLocalKeys, smaps.totalMeasures, (graph.keyFifths, graph.keyMode),
        estimateChromaticTension(graph), softDnaSummary=graph.softDnaSummary,
    )
    openOctaveByStaff: dict[int | None, tuple[str, int]] = {}
    curLocalKey = graph.barLocalKeys.get(1, (graph.keyFifths, graph.keyMode))
    curPrintedFifths = _writtenKeyFifths(printedKeys.get(1, curLocalKey)[0], tSemi)

    for mIdx in range(smaps.totalMeasures):
        mEl = ET.SubElement(partEl, "measure", number=str(mIdx + 1))
        curLocalKey = graph.barLocalKeys.get(mIdx + 1, curLocalKey)
        curPrintedFifths = _emitEnsembleMeasureAttrs(mEl, mIdx, curLocalKey, printedKeys.get(mIdx + 1), curPrintedFifths, tSemi, inst, graph, smaps.divisions)
        wFifths = reconcileSpellingFifths(_writtenKeyFifths(curLocalKey[0], tSemi), curPrintedFifths)
        mForms = smaps.formByMeasure.get(mIdx, [])
        _emitEnsembleMeasureHeaders(mEl, mIdx, pIdx, inst.id, mForms, smaps)
        v1Evts = _transposeMeasureEvents(smaps.buckets.get((inst.id, 1, mIdx), []), tSemi)
        partSec = [smaps.buckets.get((inst.id, v, mIdx), []) for v in (2, 3, 4)]
        partMvOverlaps = computeMultiVoiceOverlapDivs(v1Evts, partSec, smaps.measureDivs)
        partSecSpans = computeSecondaryActiveDivs(partSec, smaps.measureDivs)
        hasFermP = any(fm.markerType == "fermata" for fm in mForms)
        partOnsetDivs = _collectMeasureOnsetDivs(smaps.buckets, (inst.id,), mIdx) if (hasFermP and pIdx == 0) else None
        _emitVoiceMeasure(
            mEl, v1Evts, smaps.measureDivs, voice=1, timeSigNum=graph.timeSigNum, timeSigDen=graph.timeSigDen,
            divisions=smaps.divisions, dynState=dynStateP, slurState=slurs[0],
            wedgeStarts=smaps.wedgeStartsMap.get((inst.id, mIdx)), wedgeStops=smaps.wedgeStopsMap.get((inst.id, mIdx)),
            activeWedgeState=activeWedgeP, activeWedgeHidden=activeWedgePHid, pedalEvents=(smaps.pedalMapByMeasure.get(mIdx) if acceptsPedals else None),
            octaveEvents=smaps.octaveMap.get((inst.id, mIdx)), unaCordaEvents=(smaps.unaCordaMapByMeasure.get(mIdx) if acceptsPedals else None),
            fermataEnd=hasFermP, keyFifths=wFifths, keyMode=curLocalKey[1],
            emitDynamics=True, slurNumber=1, hiddenBeatTempos=(smaps.hiddenTempoByMeasure.get(mIdx) if pIdx == 0 else None),
            lastSoundTempo=(lastSoundTempoP if pIdx == 0 else None),
            hiddenBeatDynamics=smaps.hiddenDynByInstMeasure.get((inst.id, mIdx), smaps.hiddenDynByMeasure.get(mIdx)),
            lastPlaybackDyn=lastPlaybackDynP, emitNoteVelocity=smaps.useSphereVelocity,
            tempoChangeEvent=(smaps.tempoChangeByMeasure.get(mIdx) if pIdx == 0 else None), fallbackMeasureBpm=float(graph.tempoBpm),
            closeSlurAtMeasureEnd=_shouldCloseSlurAtBarEnd(smaps.buckets, inst.id, 1, mIdx, smaps.totalMeasures),
            arpMap=smaps.arpMaps.get((inst.id, 1, mIdx)), graceMap=smaps.graceMaps.get((inst.id, 1, mIdx)),
            transientDyns=smaps.transientDynMap.get((inst.id, mIdx)), scoreKeyFifths=curPrintedFifths,
            openOctaveByStaff=openOctaveByStaff, multiVoiceOverlaps=partMvOverlaps, secActiveSpans=partSecSpans,
            softDnaSummary=graph.softDnaSummary, measureOnsetDivs=partOnsetDivs,
        )
        _emitSecondaryVoices(
            mEl, inst.id, mIdx, voiceOffset=0, staffNum=None, slurOffset=0, locFifths=wFifths, locMode=curLocalKey[1],
            graph=graph, smaps=smaps, slurs=slurs, transposeSemitones=tSemi, scoreKeyFifths=curPrintedFifths,
            multiVoiceOverlaps=partMvOverlaps,
        )
        _appendBarlineElements(mEl, mForms, location="right")
    reconcilePartSlurs(partEl)
