from __future__ import annotations

import bisect
import math

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.VoiceAllocator import assignDuplicateTailVoices
from engine.Config import SynthesisConfig
from engine.Schema import ArticulationType, NoteEvent, PedalEvent

_PEDALED_INST_TOKENS: tuple[str, ...] = (
    "piano", "pno", "keyboard", "harp", "celesta", "harpsichord", "organ",
)
_CHORD_CLUSTER_SEC: float = 0.042
_MIN_MEASURED_IOI_SEC: float = 0.045


def _isPedaledInstrument(instrumentId: str) -> bool:
    """Return True only for keyboard/harp instruments physically affected by CC64 sustain."""
    low = instrumentId.lower()
    return any(tok in low for tok in _PEDALED_INST_TOKENS)


def _isReleaseUnderSustain(cOnset: float, cDur: float, sustainSpans: list[tuple[float, float]]) -> bool:
    """
    Return True when an active causal `CC64` sustain pedal bridges the note's release `tRel`.
    Never treats releases occurring before pedal depression as pedaled; handles flutter pedals `< 0.05s`.
    """
    tRel = cOnset + cDur
    if not math.isfinite(tRel):
        return False
    for s0, e0 in sustainSpans:
        if s0 > tRel + 0.025:
            break
        upper = e0 if (e0 - s0) < 0.05 else (e0 - 0.02)
        if s0 <= tRel <= upper:
            return True
        if s0 <= cOnset + 0.10 and s0 <= tRel + 0.025 and e0 > tRel + 0.05:
            return True
    return False


def _rawDuration(n: NoteEvent) -> float:
    raw = float(n.rawDurationSec) if n.rawDurationSec is not None else float(n.durationSec)
    return raw if (math.isfinite(raw) and raw > 0.0) else 0.0


def _rawVelocity(n: NoteEvent) -> int:
    return int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity)


def _clusterStream(seq: list[NoteEvent]) -> list[list[NoteEvent]]:
    """Collapse simultaneous chord attacks (`<= 42 ms`) via `ChordClusterSSOT`."""
    from engine.conductor.ChordClusterSSOT import clusterNotesByOnset

    return clusterNotesByOnset(seq, windowSec=_CHORD_CLUSTER_SEC)


def _isPedalSuppressedStaccato(
    cDur: float, cVel: int, ioi: float, effAccentVel: int, underSustain: bool, secPerBeat: float
) -> bool:
    """Suppress spurious staccato on pedaled legatissimo unless sharp martellato or crisp detached attack."""
    if not underSustain or ioi < _MIN_MEASURED_IOI_SEC:
        return False
    isCrisp = (cDur <= 0.10 and cVel >= effAccentVel - 4) or (cDur <= 0.065 and cVel >= effAccentVel - 12)
    return not isCrisp


def _localSpbAt(tSec: float, beatTimesSec: list[float] | None, fallbackSpb: float) -> float:
    if beatTimesSec is None or len(beatTimesSec) < 2:
        return fallbackSpb
    idx = bisect.bisect_right(beatTimesSec, float(tSec))
    hi = min(len(beatTimesSec) - 1, max(1, idx))
    dt = float(beatTimesSec[hi]) - float(beatTimesSec[hi - 1])
    return float(max(0.18, min(2.50, dt))) if (math.isfinite(dt) and dt > 0.05) else fallbackSpb


def _isAccentVelocity(
    cVel: int, prevVel: int | None, localMedVel: float | None, effAccentVel: int,
    deltaPrev: int, deltaMed: float, localMadVel: float | None = None,
) -> bool:
    if prevVel is None:
        return False
    if cVel >= effAccentVel:
        return cVel >= prevVel + deltaPrev or (localMedVel is not None and cVel >= localMedVel + deltaMed)
    if localMedVel is None or cVel < 55:
        return False
    scale = max(4.0, 1.4826 * float(localMadVel or 0.0))
    zScore = (float(cVel) - float(localMedVel)) / scale
    return zScore >= 2.6 and cVel >= localMedVel + deltaMed and cVel >= prevVel + max(10, deltaPrev - 4)


def _staccatoKind(
    cDur: float, cVel: int, ratio: float, effAccentVel: int, secPerBeat: float, underSustain: bool
) -> ArticulationType:
    if (not underSustain) and cDur <= min(0.065, 0.16 * secPerBeat) and ratio <= 0.22 and cVel >= max(72, effAccentVel - 25):
        return "staccatissimo"
    return "staccato"


def _isCrossHandMelodicAccent(
    cVel: int, ioi: float | None, cDur: float, secPerBeat: float,
    crossRef: tuple[float, float, int, float] | None,
) -> bool:
    if crossRef is None or cVel < 55:
        return False
    medOther, madOther, countOther, pieceP85 = crossRef
    if countOther < 4 or cVel < pieceP85:
        return False
    if not ((ioi is None or ioi >= 0.65 * secPerBeat) or cDur >= 0.65 * secPerBeat):
        return False
    return float(cVel) >= medOther + max(22.0, 2.8 * madOther)


def _classifyMeasuredIoi(
    cDur: float, cVel: int, prevVel: int | None, ioi: float, effAccentVel: int, secPerBeat: float,
    cfg: SynthesisConfig, underSustain: bool = False, localMedVel: float | None = None,
    localMadVel: float | None = None, crossRef: tuple[float, float, int, float] | None = None,
) -> ArticulationType:
    if cDur <= 1e-4:
        return "none"
    ratio = cDur / ioi
    stacMaxDur = max(0.26, 0.55 * secPerBeat)
    crossAcc = _isCrossHandMelodicAccent(cVel, ioi, cDur, secPerBeat, crossRef)
    if ratio <= min(0.42, cfg.staccatoRatioMax) and cDur <= stacMaxDur and ioi >= _MIN_MEASURED_IOI_SEC:
        if crossAcc and underSustain:
            return "accent"
        if _isPedalSuppressedStaccato(cDur, cVel, ioi, effAccentVel, underSustain, secPerBeat):
            return "none"
        return _staccatoKind(cDur, cVel, ratio, effAccentVel, secPerBeat, underSustain)
    if crossAcc or _isAccentVelocity(cVel, prevVel, localMedVel, effAccentVel, 16, 14.0, localMadVel=localMadVel):
        return "accent"
    if cfg.legatoRatioMin <= ratio <= cfg.legatoRatioMax and ioi >= _MIN_MEASURED_IOI_SEC:
        return "legato"
    if (not underSustain) and cfg.tenutoRatioMin <= ratio < cfg.legatoRatioMin and ioi >= max(0.36, 0.85 * secPerBeat):
        return "tenuto"
    return "none"


def _classifyUnmeasuredIoi(
    cDur: float, cVel: int, prevVel: int | None, effAccentVel: int, secPerBeat: float,
    underSustain: bool = False, localMedVel: float | None = None, localMadVel: float | None = None,
    crossRef: tuple[float, float, int, float] | None = None,
) -> ArticulationType:
    if cDur <= 1e-4:
        return "none"
    if _isCrossHandMelodicAccent(cVel, None, cDur, secPerBeat, crossRef) or _isAccentVelocity(
        cVel, prevVel, localMedVel, effAccentVel, 18, 16.0, localMadVel=localMadVel
    ):
        return "accent"
    if not underSustain and cDur <= min(0.14, 0.22 * secPerBeat):
        return _staccatoKind(cDur, cVel, 0.20, effAccentVel, secPerBeat, underSustain=False)
    return "none"


def _classifyClusterArticulation(
    cDur: float, cVel: int, prevVel: int | None, ioi: float | None, effAccentVel: int, secPerBeat: float,
    maxPhraseIoi: float, cfg: SynthesisConfig, underSustain: bool = False, localMedVel: float | None = None,
    localMadVel: float | None = None, crossRef: tuple[float, float, int, float] | None = None,
) -> ArticulationType:
    if ioi is not None and ioi < _MIN_MEASURED_IOI_SEC:
        if _isAccentVelocity(cVel, prevVel, localMedVel, effAccentVel, 20, 18.0, localMadVel=localMadVel):
            return "accent"
        return "none"
    if ioi is not None and 1e-4 < ioi <= maxPhraseIoi:
        return _classifyMeasuredIoi(
            cDur, cVel, prevVel, ioi, effAccentVel, secPerBeat, cfg,
            underSustain=underSustain, localMedVel=localMedVel, localMadVel=localMadVel, crossRef=crossRef,
        )
    return _classifyUnmeasuredIoi(
        cDur, cVel, prevVel, effAccentVel, secPerBeat,
        underSustain=underSustain, localMedVel=localMedVel, localMadVel=localMadVel, crossRef=crossRef,
    )


def _effectiveClusterDuration(
    cOnset: float,
    cDurRaw: float,
    hallPad: float,
    spans: list[tuple[float, float]],
) -> tuple[float, bool]:
    """Smoothly compensate unpedaled raw duration for hall reverb tail smear (no 0.12s cliff)."""
    underSustain = _isReleaseUnderSustain(cOnset, cDurRaw, spans) if spans else False
    if hallPad > 0.0 and not underSustain and cDurRaw > 0.08:
        ramp = min(1.0, (cDurRaw - 0.08) / 0.08)
        return max(0.035, cDurRaw - hallPad * ramp), False
    return cDurRaw, underSustain


def _leadIndex(grp: list[NoteEvent]) -> int:
    """Select cluster lead deterministically by highest pitch (immune to upward chord rolls)."""
    return max(range(len(grp)), key=lambda idx: (grp[idx].midiPitch, -grp[idx].onsetSec))


def _clusterRawOnsetAndDur(
    grp: list[NoteEvent],
    lead: NoteEvent,
    acousticOffByKey: dict[tuple[str, int, float], float] | None = None,
) -> tuple[float, float]:
    cOnset = min(float(x.onsetSec) for x in grp)
    def _noteDur(x: NoteEvent) -> float:
        if acousticOffByKey is not None:
            acOff = acousticOffByKey.get((x.instrumentId, int(x.midiPitch), round(float(x.onsetSec), 4)))
            if acOff is not None and math.isfinite(acOff) and acOff > float(x.onsetSec) + 1e-4:
                return max(1e-4, acOff - float(x.onsetSec))
        return _rawDuration(x)
    leadDur = _noteDur(lead)
    maxDur = max(_noteDur(x) for x in grp)
    cDurRaw = leadDur if (maxDur - leadDur >= 0.25 and leadDur <= 0.40 * maxDur) else maxDur
    return cOnset, cDurRaw


def _articulateCluster(
    grp: list[NoteEvent], nxtGrp: list[NoteEvent] | None, prevVel: int | None, hallPad: float,
    spans: list[tuple[float, float]], effAccentVel: int, secPerBeat: float, maxPhraseIoi: float,
    cfg: SynthesisConfig, localMedVel: float | None = None, localMadVel: float | None = None,
    crossRef: tuple[float, float, int, float] | None = None,
    acousticOffByKey: dict[tuple[str, int, float], float] | None = None,
) -> tuple[list[NoteEvent], int | None]:
    leadIdx = _leadIndex(grp)
    lead = grp[leadIdx]
    cOnset, cDurRaw = _clusterRawOnsetAndDur(grp, lead, acousticOffByKey=acousticOffByKey)
    cDur, underSustain = _effectiveClusterDuration(cOnset, cDurRaw, hallPad, spans)
    cVel = max(_rawVelocity(x) for x in grp)
    nxtOnset: float | None = None
    if nxtGrp is not None:
        nxtOnset, _ = _clusterRawOnsetAndDur(nxtGrp, nxtGrp[_leadIndex(nxtGrp)])
    ioi = (nxtOnset - cOnset) if nxtOnset is not None else None
    articulation = _classifyClusterArticulation(
        cDur, cVel, prevVel, ioi, effAccentVel, secPerBeat, maxPhraseIoi, cfg,
        underSustain=underSustain, localMedVel=localMedVel, localMadVel=localMadVel, crossRef=crossRef,
    )
    outGrp: list[NoteEvent] = []
    for idxG, note in enumerate(grp):
        if note.isAdvisoryRedNote or note.ornamentId is not None or note.articulation not in ("none", ""):
            outGrp.append(note.model_copy())
        else:
            newArt: ArticulationType = articulation if idxG == leadIdx else "none"
            outGrp.append(note.model_copy(update={"articulation": newArt}))
    nextPrevVel: int | None = None if (ioi is None or ioi > maxPhraseIoi) else cVel
    return outGrp, nextPrevVel


def _medianOfSorted(vals: list[float]) -> float:
    mid = len(vals) // 2
    return vals[mid] if len(vals) % 2 == 1 else 0.5 * (vals[mid - 1] + vals[mid])


def _localVelocityStats(clusterVels: list[int], idx: int) -> tuple[float | None, float | None]:
    lo, hi = max(0, idx - 4), min(len(clusterVels), idx + 5)
    nbr = sorted(float(clusterVels[j]) for j in range(lo, hi) if j != idx)
    if not nbr:
        return None, None
    med = _medianOfSorted(nbr)
    devs = sorted(abs(v - med) for v in nbr)
    return med, _medianOfSorted(devs)


def _suppressIsolatedLegatoIslands(
    artClusters: list[list[NoteEvent]],
    origArts: list[list[str]],
    clusterOnsets: list[float],
    localSpbs: list[float],
) -> None:
    nCl = len(artClusters)
    isLeg = [any(n.articulation == "legato" for n in grp) for grp in artClusters]
    for i in range(nCl):
        if not isLeg[i]:
            continue
        prevLeg = i > 0 and isLeg[i - 1]
        nextLeg = (i + 1) < nCl and isLeg[i + 1]
        if prevLeg or nextLeg:
            continue
        ioiPrev = (clusterOnsets[i] - clusterOnsets[i - 1]) if i > 0 else 9.9
        ioiNext = (clusterOnsets[i + 1] - clusterOnsets[i]) if (i + 1) < nCl else 9.9
        if min(ioiPrev, ioiNext) < 0.45 * localSpbs[i]:
            artClusters[i] = [
                (n.model_copy(update={"articulation": "none"}) if (n.articulation == "legato" and oa in ("none", "")) else n)
                for n, oa in zip(artClusters[i], origArts[i])
            ]


def _extractClusterStats(clusters: list[list[NoteEvent]]) -> tuple[list[int], list[float], list[list[str]]]:
    vels = [max(_rawVelocity(x) for x in grp) for grp in clusters]
    onsets = [min(float(x.onsetSec) for x in grp) for grp in clusters]
    arts = [[n.articulation for n in grp] for grp in clusters]
    return vels, onsets, arts


def _buildOtherStaffVelIndex(
    voiced: list[NoteEvent],
) -> tuple[dict[str, tuple[list[float], list[int]]], float]:
    allVels = sorted(_rawVelocity(n) for n in voiced)
    p85 = float(allVels[int(0.85 * (len(allVels) - 1))]) if allVels else 85.0
    byPhys: dict[str, list[NoteEvent]] = {}
    for n in voiced:
        byPhys.setdefault(_physicalInstrumentKey(n.instrumentId), []).append(n)
    out: dict[str, tuple[list[float], list[int]]] = {}
    for pNotes in byPhys.values():
        insts = {n.instrumentId for n in pNotes}
        if len(insts) < 2:
            continue
        for iid in insts:
            others = sorted((float(n.onsetSec), _rawVelocity(n)) for n in pNotes if n.instrumentId != iid)
            out[iid] = ([t for t, _ in others], [v for _, v in others])
    return out, p85


def _crossHandVelocityRef(
    tSec: float, localSpb: float, otherIdx: tuple[list[float], list[int]] | None, pieceP75: float,
) -> tuple[float, float, int, float] | None:
    if otherIdx is None:
        return None
    ts, vs = otherIdx
    lo = bisect.bisect_left(ts, tSec - 1.5 * localSpb)
    hi = bisect.bisect_right(ts, tSec + 1.5 * localSpb)
    win = sorted(float(v) for v in vs[lo:hi])
    if len(win) < 4:
        return None
    med = _medianOfSorted(win)
    mad = _medianOfSorted(sorted(abs(v - med) for v in win))
    return med, mad, len(win), pieceP75


def _articulateStream(
    seq: list[NoteEvent], effAccentVel: int, secPerBeat: float, maxPhraseIoi: float, cfg: SynthesisConfig,
    hallRt60Sec: float = 0.0, sustainSpans: list[tuple[float, float]] | None = None,
    beatTimesSec: list[float] | None = None, otherStaffIdx: tuple[list[float], list[int]] | None = None,
    pieceP75: float = 80.0, beatsPerBar: int = 4,
    acousticOffByKey: dict[tuple[str, int, float], float] | None = None,
) -> list[NoteEvent]:
    if not seq:
        return []
    ordered = sorted(seq, key=lambda x: (x.onsetSec, -x.midiPitch, -x.offsetSec))
    clusters = _clusterStream(ordered)
    clusterVels, clusterOnsets, origArts = _extractClusterStats(clusters)
    hallPad = min(0.085, 0.045 * max(0.0, float(hallRt60Sec) - 0.8)) if hallRt60Sec > 0.8 else 0.0
    spans = sustainSpans or []
    useLocalBeats = beatTimesSec is not None and len(beatTimesSec) >= 2
    bpbF = float(max(1, int(beatsPerBar)))
    prevVel: int | None = None
    artClusters: list[list[NoteEvent]] = []
    localSpbs: list[float] = []
    for i, grp in enumerate(clusters):
        nxtGrp = clusters[i + 1] if i + 1 < len(clusters) else None
        localSpb = _localSpbAt(clusterOnsets[i], beatTimesSec, secPerBeat)
        localSpbs.append(localSpb)
        locMaxIoi = (bpbF * localSpb) if useLocalBeats else maxPhraseIoi
        localMedVel, localMadVel = _localVelocityStats(clusterVels, i)
        crossRef = _crossHandVelocityRef(clusterOnsets[i], localSpb, otherStaffIdx, pieceP75)
        artGrp, prevVel = _articulateCluster(
            grp, nxtGrp, prevVel, hallPad, spans, effAccentVel, localSpb, locMaxIoi, cfg,
            localMedVel=localMedVel, localMadVel=localMadVel, crossRef=crossRef,
            acousticOffByKey=acousticOffByKey,
        )
        artClusters.append(artGrp)
    _suppressIsolatedLegatoIslands(artClusters, origArts, clusterOnsets, localSpbs)
    return [n for grp in artClusters for n in grp]


def _physicalInstrumentKey(instrumentId: str) -> str:
    low = instrumentId.lower()
    for suf in ("_lh", "_rh"):
        if low.endswith(suf):
            return low[: -len(suf)]
    return low


def _calibrateVelocityThreshold(vels: list[int], cfg: SynthesisConfig, pct: float) -> int:
    s = sorted(vels)
    if len(s) >= 2 and (s[-1] - s[0]) < 16:
        return 128
    if len(s) >= 12:
        return max(cfg.accentVelocityMin, s[int(pct * (len(s) - 1))])
    return cfg.accentVelocityMin


def _perInstrumentAccentThresholds(voiced: list[NoteEvent], cfg: SynthesisConfig) -> dict[str, int]:
    """Calibrate per-staff accent threshold when staff has >= 12 notes (prevents loud RH blinding LH accents)."""
    velsByInst: dict[str, list[int]] = {}
    velsByPhys: dict[str, list[int]] = {}
    for n in voiced:
        v = _rawVelocity(n)
        velsByInst.setdefault(n.instrumentId, []).append(v)
        velsByPhys.setdefault(_physicalInstrumentKey(n.instrumentId), []).append(v)
    physThresholds = {k: _calibrateVelocityThreshold(v, cfg, 0.92) for k, v in velsByPhys.items()}
    return {
        instId: (
            _calibrateVelocityThreshold(vels, cfg, 0.88)
            if len(vels) >= 12
            else physThresholds[_physicalInstrumentKey(instId)]
        )
        for instId, vels in velsByInst.items()
    }


def _extractValidSustainSpans(pedals: list[PedalEvent] | None) -> list[tuple[float, float]]:
    spans: list[tuple[float, float]] = []
    for p in pedals or []:
        if str(p.pedalType).lower() != "sustain":
            continue
        s0, e0 = float(p.startSec), float(p.endSec)
        if math.isfinite(s0) and math.isfinite(e0) and e0 > s0:
            spans.append((s0, e0))
    spans.sort(key=lambda x: (x[0], x[1]))
    return spans


def applyArticulationFsm(
    notes: list[NoteEvent],
    tempoBpm: float = 100.0,
    synthCfg: SynthesisConfig | None = None,
    store: DeTailStore | None = None,
    presetName: str | None = None,
    hallRt60Sec: float = 0.0,
    pedals: list[PedalEvent] | None = None,
    beatTimesSec: list[float] | None = None,
    beatsPerBar: int = 4,
    acousticOffsetsSec: tuple[float, ...] | list[float] | None = None,
) -> list[NoteEvent]:
    """Two-step Articulation & Voice Assignment FSM with continuous duty-ratio IOI >= 45ms and optional T5 acoustic offsets."""
    if not math.isfinite(tempoBpm) or tempoBpm <= 0.0:
        raise ValueError(f"tempoBpm must be finite and > 0, got {tempoBpm!r}")
    if not math.isfinite(hallRt60Sec) or hallRt60Sec < 0.0:
        raise ValueError(f"hallRt60Sec must be finite and >= 0, got {hallRt60Sec!r}")
    if not notes:
        return []

    cfg = synthCfg or SynthesisConfig()
    secPerBeat = 60.0 / max(20.0, float(tempoBpm))
    maxPhraseIoi = float(max(1, int(beatsPerBar))) * secPerBeat
    acousticOffByKey: dict[tuple[str, int, float], float] | None = None
    if acousticOffsetsSec is not None and len(acousticOffsetsSec) == len(notes):
        acousticOffByKey = {
            (n.instrumentId, int(n.midiPitch), round(float(n.onsetSec), 4)): float(acOff)
            for n, acOff in zip(notes, acousticOffsetsSec)
            if math.isfinite(float(acOff))
        }

    copied = [n.model_copy() for n in notes]
    voiced = assignDuplicateTailVoices(
        copied, store=store, presetName=presetName, tempoBpm=tempoBpm,
        beatTimesSec=beatTimesSec, beatsPerBar=beatsPerBar,
    )
    accentByInst = _perInstrumentAccentThresholds(voiced, cfg)
    otherStaffIdxByInst, pieceP75 = _buildOtherStaffVelIndex(voiced)
    sustainSpans = _extractValidSustainSpans(pedals)

    streams: dict[tuple[str, int], list[NoteEvent]] = {}
    for n in voiced:
        streams.setdefault((n.instrumentId, n.voice), []).append(n)

    result: list[NoteEvent] = []
    for (instId, _), seq in streams.items():
        instSpans = sustainSpans if _isPedaledInstrument(instId) else []
        result.extend(
            _articulateStream(
                seq, accentByInst.get(instId, cfg.accentVelocityMin), secPerBeat, maxPhraseIoi, cfg,
                hallRt60Sec=float(hallRt60Sec), sustainSpans=instSpans, beatTimesSec=beatTimesSec,
                otherStaffIdx=otherStaffIdxByInst.get(instId), pieceP75=pieceP75,
                beatsPerBar=beatsPerBar, acousticOffByKey=acousticOffByKey,
            )
        )

    result.sort(key=lambda n: (n.onsetSec, n.instrumentId, n.voice, -n.midiPitch, -n.offsetSec))
    return result


def _clusterSeqWithLeadIndices(seq: list[NoteEvent]) -> list[tuple[int, float, float, str]]:
    """Group sorted `seq` into chord clusters returning `(leadSeqIdx, minOnset, maxOffset, leadArt)`."""
    from engine.conductor.ChordClusterSSOT import clusterNotesByOnset

    clusters: list[tuple[int, float, float, str]] = []
    for idxCl in clusterNotesByOnset(list(range(len(seq))), windowSec=_CHORD_CLUSTER_SEC, onsetKey=lambda k: seq[k].onsetSec):
        legIndices = [k for k in idxCl if seq[k].articulation == "legato"]
        leadSeqIdx = legIndices[0] if legIndices else idxCl[0]
        maxOff = max(seq[k].offsetSec for k in idxCl)
        clusters.append((leadSeqIdx, seq[idxCl[0]].onsetSec, maxOff, seq[leadSeqIdx].articulation))
    return clusters


def _extractStreamSlurGroups(seq: list[NoteEvent], maxGapSec: float) -> list[tuple[int, int]]:
    """Link contiguous legato clusters by lead index (zero intra-chord vertical slurs)."""
    clusters = _clusterSeqWithLeadIndices(seq)
    groups: list[tuple[int, int]] = []
    cIdx, nCl = 0, len(clusters)
    while cIdx < nCl:
        if clusters[cIdx][3] != "legato":
            cIdx += 1
            continue
        cStart = cIdx
        while cIdx + 1 < nCl and clusters[cIdx][3] == "legato":
            gap = clusters[cIdx + 1][1] - clusters[cIdx][2]
            if gap > maxGapSec:
                break
            nxtArt = clusters[cIdx + 1][3]
            if nxtArt in ("staccato", "staccatissimo"):
                break
            cIdx += 1
            if nxtArt != "legato":
                break
        if cIdx > cStart:
            groups.append((clusters[cStart][0], clusters[cIdx][0]))
        cIdx += 1
    return groups


def extractLegatoSlurGroups(
    notes: list[NoteEvent],
    maxGapSec: float = 0.35,
) -> dict[tuple[str, int], list[tuple[int, int]]]:
    """
    Identify contiguous cluster-level runs of `'legato'` notes within each `(instrumentId, voice)`
    stream (linking cluster leads across chords without zero-duration intra-chord slurs).
    Returns `{(instrumentId, voice): [(startSeqIdx, endSeqIdx), ...]}`.
    """
    streams: dict[tuple[str, int], list[NoteEvent]] = {}
    for n in notes:
        streams.setdefault((n.instrumentId, n.voice), []).append(n)

    slurs: dict[tuple[str, int], list[tuple[int, int]]] = {}
    for key, seq in streams.items():
        seq.sort(key=lambda x: (x.onsetSec, -x.midiPitch, -x.offsetSec))
        groups = _extractStreamSlurGroups(seq, float(maxGapSec))
        if groups:
            slurs[key] = groups
    return slurs
