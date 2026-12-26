from __future__ import annotations

import math

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.VoiceAllocator import assignDuplicateTailVoices
from engine.Config import SynthesisConfig
from engine.Schema import ArticulationType, NoteEvent, PedalEvent

_PEDALED_INST_TOKENS: tuple[str, ...] = (
    "piano", "pno", "keyboard", "harp", "celesta", "harpsichord", "organ",
)
_CHORD_CLUSTER_SEC: float = 0.042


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
    """Collapse simultaneous chord attacks (`<= 42 ms`) so IOI is measured between chords."""
    if not seq:
        return []
    clusters: list[list[NoteEvent]] = []
    curC: list[NoteEvent] = [seq[0]]
    for item in seq[1:]:
        if item.onsetSec - curC[0].onsetSec <= _CHORD_CLUSTER_SEC:
            curC.append(item)
        else:
            clusters.append(curC)
            curC = [item]
    clusters.append(curC)
    return clusters


def _isGraceAppoggiatura(
    lead: NoteEvent,
    nxtGrp: list[NoteEvent] | None,
    cDur: float,
    ioi: float | None,
    nxtDur: float | None,
    cfg: SynthesisConfig,
    grpSize: int = 1,
) -> bool:
    """Single-note ultra-short grace stepping 1-2 semitones immediately into a clearly longer target."""
    if grpSize != 1 or nxtGrp is None or ioi is None or nxtDur is None:
        return False
    if cDur <= 1e-4 or cDur > min(0.065, cfg.appoggiaturaMaxSec) or ioi > 0.095:
        return False
    if (ioi - cDur) > 0.035 or nxtDur < max(0.15, 2.2 * cDur):
        return False
    return any(1 <= abs(tgt.midiPitch - lead.midiPitch) <= 2 for tgt in nxtGrp)


def _isPedalSuppressedStaccato(
    cDur: float, cVel: int, ioi: float, effAccentVel: int, underSustain: bool, secPerBeat: float
) -> bool:
    """Suppress spurious staccato on pedaled legatissimo unless sharp martellato or crisp detached attack."""
    if not underSustain or ioi < min(0.22, 0.45 * secPerBeat):
        return False
    isCrisp = (cDur <= 0.10 and cVel >= effAccentVel - 4) or (cDur <= 0.065 and cVel >= effAccentVel - 12)
    return not isCrisp


def _isAccentVelocity(
    cVel: int, prevVel: int | None, localMedVel: float | None, effAccentVel: int, deltaPrev: int, deltaMed: float
) -> bool:
    if prevVel is None or cVel < effAccentVel:
        return False
    return cVel >= prevVel + deltaPrev or (localMedVel is not None and cVel >= localMedVel + deltaMed)


def _staccatoKind(
    cDur: float, cVel: int, ratio: float, effAccentVel: int, secPerBeat: float, underSustain: bool
) -> ArticulationType:
    if (not underSustain) and cDur <= min(0.065, 0.16 * secPerBeat) and ratio <= 0.22 and cVel >= max(72, effAccentVel - 25):
        return "staccatissimo"
    return "staccato"


def _classifyMeasuredIoi(
    cDur: float,
    cVel: int,
    prevVel: int | None,
    ioi: float,
    effAccentVel: int,
    secPerBeat: float,
    cfg: SynthesisConfig,
    underSustain: bool = False,
    localMedVel: float | None = None,
) -> ArticulationType:
    if cDur <= 1e-4:
        return "none"
    ratio = cDur / ioi
    stacMaxDur = max(0.26, 0.55 * secPerBeat)
    stacMinIoi = min(0.20, 0.45 * secPerBeat)
    if ratio <= min(0.42, cfg.staccatoRatioMax) and cDur <= stacMaxDur and ioi >= stacMinIoi:
        if _isPedalSuppressedStaccato(cDur, cVel, ioi, effAccentVel, underSustain, secPerBeat):
            return "none"
        return _staccatoKind(cDur, cVel, ratio, effAccentVel, secPerBeat, underSustain)
    if _isAccentVelocity(cVel, prevVel, localMedVel, effAccentVel, 16, 14.0):
        return "accent"
    if cfg.legatoRatioMin <= ratio <= cfg.legatoRatioMax and ioi >= min(0.18, 0.40 * secPerBeat):
        return "legato"
    if (not underSustain) and cfg.tenutoRatioMin <= ratio < cfg.legatoRatioMin and ioi >= max(0.36, 0.85 * secPerBeat):
        return "tenuto"
    return "none"


def _classifyUnmeasuredIoi(
    cDur: float,
    cVel: int,
    prevVel: int | None,
    effAccentVel: int,
    secPerBeat: float,
    underSustain: bool = False,
    localMedVel: float | None = None,
) -> ArticulationType:
    if cDur <= 1e-4:
        return "none"
    if _isAccentVelocity(cVel, prevVel, localMedVel, effAccentVel, 18, 16.0):
        return "accent"
    if not underSustain and cDur <= min(0.14, 0.22 * secPerBeat):
        return _staccatoKind(cDur, cVel, 0.20, effAccentVel, secPerBeat, underSustain=False)
    return "none"


def _classifyClusterArticulation(
    lead: NoteEvent,
    grpSize: int,
    nxtGrp: list[NoteEvent] | None,
    cDur: float,
    cVel: int,
    prevVel: int | None,
    ioi: float | None,
    nxtDur: float | None,
    effAccentVel: int,
    secPerBeat: float,
    maxPhraseIoi: float,
    cfg: SynthesisConfig,
    underSustain: bool = False,
    localMedVel: float | None = None,
) -> ArticulationType:
    if _isGraceAppoggiatura(lead, nxtGrp, cDur, ioi, nxtDur, cfg, grpSize=grpSize):
        return "appoggiatura"
    fastIoi = min(0.14, 0.28 * secPerBeat)
    if ioi is not None and ioi < fastIoi:
        if _isAccentVelocity(cVel, prevVel, localMedVel, effAccentVel, 20, 18.0):
            return "accent"
        return "none"
    if ioi is not None and 1e-4 < ioi <= maxPhraseIoi:
        return _classifyMeasuredIoi(
            cDur, cVel, prevVel, ioi, effAccentVel, secPerBeat, cfg, underSustain=underSustain, localMedVel=localMedVel
        )
    return _classifyUnmeasuredIoi(
        cDur, cVel, prevVel, effAccentVel, secPerBeat, underSustain=underSustain, localMedVel=localMedVel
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


def _clusterRawOnsetAndDur(grp: list[NoteEvent], lead: NoteEvent) -> tuple[float, float]:
    cOnset = min(float(x.onsetSec) for x in grp)
    leadDur = _rawDuration(lead)
    maxDur = max(_rawDuration(x) for x in grp)
    cDurRaw = leadDur if (maxDur - leadDur >= 0.25 and leadDur <= 0.40 * maxDur) else maxDur
    return cOnset, cDurRaw


def _articulateCluster(
    grp: list[NoteEvent],
    nxtGrp: list[NoteEvent] | None,
    prevVel: int | None,
    hallPad: float,
    spans: list[tuple[float, float]],
    effAccentVel: int,
    secPerBeat: float,
    maxPhraseIoi: float,
    cfg: SynthesisConfig,
    localMedVel: float | None = None,
) -> tuple[list[NoteEvent], int | None]:
    leadIdx = _leadIndex(grp)
    lead = grp[leadIdx]
    cOnset, cDurRaw = _clusterRawOnsetAndDur(grp, lead)
    cDur, underSustain = _effectiveClusterDuration(cOnset, cDurRaw, hallPad, spans)
    cVel = max(_rawVelocity(x) for x in grp)
    nxtOnset: float | None = None
    nxtDur: float | None = None
    if nxtGrp is not None:
        nxtOnset, nxtDurRaw = _clusterRawOnsetAndDur(nxtGrp, nxtGrp[_leadIndex(nxtGrp)])
        nxtDur = _effectiveClusterDuration(nxtOnset, nxtDurRaw, hallPad, spans)[0]
    ioi = (nxtOnset - cOnset) if nxtOnset is not None else None
    articulation = _classifyClusterArticulation(
        lead, len(grp), nxtGrp, cDur, cVel, prevVel, ioi, nxtDur,
        effAccentVel, secPerBeat, maxPhraseIoi, cfg, underSustain=underSustain, localMedVel=localMedVel,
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


def _localMedianVelocity(clusterVels: list[int], idx: int) -> float | None:
    lo, hi = max(0, idx - 4), min(len(clusterVels), idx + 5)
    nbr = sorted(clusterVels[j] for j in range(lo, hi) if j != idx)
    if not nbr:
        return None
    mid = len(nbr) // 2
    return float(nbr[mid]) if len(nbr) % 2 == 1 else 0.5 * float(nbr[mid - 1] + nbr[mid])


def _articulateStream(
    seq: list[NoteEvent],
    effAccentVel: int,
    secPerBeat: float,
    maxPhraseIoi: float,
    cfg: SynthesisConfig,
    hallRt60Sec: float = 0.0,
    sustainSpans: list[tuple[float, float]] | None = None,
) -> list[NoteEvent]:
    if not seq:
        return []
    ordered = sorted(seq, key=lambda x: (x.onsetSec, -x.midiPitch, -x.offsetSec))
    clusters = _clusterStream(ordered)
    nCl = len(clusters)
    clusterVels = [max(_rawVelocity(x) for x in grp) for grp in clusters]
    hallPad = min(0.085, 0.045 * max(0.0, float(hallRt60Sec) - 0.8)) if hallRt60Sec > 0.8 else 0.0
    spans = sustainSpans or []
    prevVel: int | None = None
    out: list[NoteEvent] = []
    for i, grp in enumerate(clusters):
        nxtGrp = clusters[i + 1] if i + 1 < nCl else None
        localMedVel = _localMedianVelocity(clusterVels, i)
        artGrp, prevVel = _articulateCluster(
            grp, nxtGrp, prevVel, hallPad, spans, effAccentVel, secPerBeat, maxPhraseIoi, cfg, localMedVel=localMedVel
        )
        out.extend(artGrp)
    return out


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
) -> list[NoteEvent]:
    """
    Two-step Articulation & Voice Assignment FSM (non-mutating, tempo-scaled, instrument-isolated):
      1. Copy input notes and assign Voice 1/2 via `VoiceAllocator.assignDuplicateTailVoices`.
      2. Run tempo-scaled 1-step look-ahead per `(instrumentId, voice)` with per-instrument accent
         thresholds, piano-only causal sustain pedal isolation, and upstream articulation preservation.
    """
    if not math.isfinite(tempoBpm) or tempoBpm <= 0.0:
        raise ValueError(f"tempoBpm must be finite and > 0, got {tempoBpm!r}")
    if not math.isfinite(hallRt60Sec) or hallRt60Sec < 0.0:
        raise ValueError(f"hallRt60Sec must be finite and >= 0, got {hallRt60Sec!r}")
    if not notes:
        return []

    cfg = synthCfg or SynthesisConfig()
    secPerBeat = 60.0 / max(20.0, float(tempoBpm))
    maxPhraseIoi = 4.0 * secPerBeat

    copied = [n.model_copy() for n in notes]
    voiced = assignDuplicateTailVoices(
        copied, store=store, presetName=presetName, tempoBpm=tempoBpm,
        beatTimesSec=beatTimesSec, beatsPerBar=beatsPerBar,
    )
    accentByInst = _perInstrumentAccentThresholds(voiced, cfg)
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
                hallRt60Sec=float(hallRt60Sec), sustainSpans=instSpans,
            )
        )

    result.sort(key=lambda n: (n.onsetSec, n.instrumentId, n.voice, -n.midiPitch, -n.offsetSec))
    return result


def _clusterSeqWithLeadIndices(seq: list[NoteEvent]) -> list[tuple[int, float, float, str]]:
    """Group sorted `seq` into chord clusters returning `(leadSeqIdx, minOnset, maxOffset, leadArt)`."""
    if not seq:
        return []
    clusters: list[tuple[int, float, float, str]] = []
    startIdx = 0
    while startIdx < len(seq):
        anchorOn = seq[startIdx].onsetSec
        endIdx = startIdx + 1
        while endIdx < len(seq) and (seq[endIdx].onsetSec - anchorOn) <= _CHORD_CLUSTER_SEC:
            endIdx += 1
        legIndices = [k for k in range(startIdx, endIdx) if seq[k].articulation == "legato"]
        leadSeqIdx = legIndices[0] if legIndices else startIdx
        maxOff = max(seq[k].offsetSec for k in range(startIdx, endIdx))
        clusters.append((leadSeqIdx, anchorOn, maxOff, seq[leadSeqIdx].articulation))
        startIdx = endIdx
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
            if nxtArt == "staccato" and gap > 0.05:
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
