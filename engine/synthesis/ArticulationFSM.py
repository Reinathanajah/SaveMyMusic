from __future__ import annotations

from engine.calibration.DeTailStore import DeTailStore, assignDuplicateTailVoices
from engine.Config import SynthesisConfig
from engine.Schema import NoteEvent, PedalEvent


def _isReleaseUnderSustain(cOnset: float, cDur: float, sustainSpans: list[tuple[float, float]]) -> bool:
    """Return True when active `CC64` sustain pedal bridges the cluster's release."""
    tRel = cOnset + cDur
    for s0, e0 in sustainSpans:
        if s0 > tRel + 0.02:
            break
        if s0 - 0.02 <= tRel <= e0 - 0.03:
            return True
    return False


def _rawDuration(n: NoteEvent) -> float:
    return float(n.rawDurationSec) if n.rawDurationSec is not None else float(n.durationSec)


def _rawVelocity(n: NoteEvent) -> int:
    return int(n.rawVelocity) if n.rawVelocity is not None else int(n.velocity)


def _clusterStream(seq: list[NoteEvent]) -> list[list[NoteEvent]]:
    """Collapse simultaneous chord attacks (<= 42 ms) so IOI is measured between chords, not unison notes."""
    clusters: list[list[NoteEvent]] = []
    curC: list[NoteEvent] = [seq[0]]
    for item in seq[1:]:
        if item.onsetSec - curC[0].onsetSec <= 0.042:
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
) -> bool:
    """Ultra-short (<= 65 ms) grace stepping 1-2 semitones into a clearly longer target note."""
    if nxtGrp is None or ioi is None or nxtDur is None:
        return False
    if cDur > min(0.065, cfg.appoggiaturaMaxSec) or ioi > 0.095:
        return False
    if nxtDur < max(0.15, 2.2 * cDur):
        return False
    return 1 <= abs(nxtGrp[0].midiPitch - lead.midiPitch) <= 2


def _isPedalSuppressedStaccato(cDur: float, cVel: int, ioi: float, effAccentVel: int, underSustain: bool) -> bool:
    """Suppress spurious staccato on slow pedaled legatissimo unless sharp martellato."""
    if not underSustain or ioi < 0.35:
        return False
    return not (cDur <= 0.10 and cVel >= effAccentVel - 10)


def _classifyMeasuredIoi(
    cDur: float,
    cVel: int,
    prevVel: int | None,
    ioi: float,
    effAccentVel: int,
    cfg: SynthesisConfig,
    underSustain: bool = False,
) -> str:
    ratio = cDur / ioi
    if ratio <= min(0.42, cfg.staccatoRatioMax) and cDur <= 0.26 and ioi >= 0.22:
        return "none" if _isPedalSuppressedStaccato(cDur, cVel, ioi, effAccentVel, underSustain) else "staccato"
    if cVel >= effAccentVel and (prevVel is None or cVel >= prevVel + 18):
        return "accent"
    if cfg.legatoRatioMin <= ratio <= cfg.legatoRatioMax and ioi >= 0.26:
        return "legato"
    if cfg.tenutoRatioMin <= ratio < cfg.legatoRatioMin and ioi >= 0.45:
        return "tenuto"
    return "none"


def _classifyUnmeasuredIoi(
    cDur: float,
    cVel: int,
    prevVel: int | None,
    effAccentVel: int,
    secPerBeat: float,
) -> str:
    if cVel >= effAccentVel and (prevVel is None or cVel >= prevVel + 20):
        return "accent"
    if cDur <= min(0.14, 0.22 * secPerBeat):
        return "staccato"
    return "none"


def _classifyClusterArticulation(
    lead: NoteEvent,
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
) -> str:
    if _isGraceAppoggiatura(lead, nxtGrp, cDur, ioi, nxtDur, cfg):
        return "appoggiatura"
    # Fast virtuoso run guard (ioi < 0.17s): only mark true dramatic accents inside rapid passagework
    if ioi is not None and ioi < 0.17:
        if prevVel is not None and cVel >= effAccentVel and cVel >= prevVel + 24:
            return "accent"
        return "none"
    if ioi is not None and 1e-4 < ioi <= maxPhraseIoi:
        return _classifyMeasuredIoi(cDur, cVel, prevVel, ioi, effAccentVel, cfg, underSustain=underSustain)
    return _classifyUnmeasuredIoi(cDur, cVel, prevVel, effAccentVel, secPerBeat)


def _effectiveClusterDuration(
    cOnset: float,
    cDurRaw: float,
    hallPad: float,
    spans: list[tuple[float, float]],
) -> tuple[float, bool]:
    """Compensate unpedaled raw duration for hall reverb tail smear without mutating note offsets."""
    underSustain = _isReleaseUnderSustain(cOnset, cDurRaw, spans) if spans else False
    if hallPad > 0.0 and not underSustain and cDurRaw > 0.12:
        return max(0.035, cDurRaw - hallPad), False
    return cDurRaw, underSustain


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
) -> tuple[list[NoteEvent], int]:
    lead = grp[0]
    cOnset = min(x.onsetSec for x in grp)
    cDurRaw = max(_rawDuration(x) for x in grp)
    cDur, underSustain = _effectiveClusterDuration(cOnset, cDurRaw, hallPad, spans)
    cVel = max(_rawVelocity(x) for x in grp)
    nxtOnset = min(x.onsetSec for x in nxtGrp) if nxtGrp is not None else None
    nxtDur = max(_rawDuration(x) for x in nxtGrp) if nxtGrp is not None else None
    ioi = (nxtOnset - cOnset) if nxtOnset is not None else None
    articulation = _classifyClusterArticulation(
        lead, nxtGrp, cDur, cVel, prevVel, ioi, nxtDur,
        effAccentVel, secPerBeat, maxPhraseIoi, cfg, underSustain=underSustain,
    )
    for idxG, note in enumerate(grp):
        note.articulation = articulation if idxG == 0 else "none"  # type: ignore[assignment]
    return grp, cVel


def _articulateStream(
    seq: list[NoteEvent],
    effAccentVel: int,
    secPerBeat: float,
    maxPhraseIoi: float,
    cfg: SynthesisConfig,
    hallRt60Sec: float = 0.0,
    sustainSpans: list[tuple[float, float]] | None = None,
) -> list[NoteEvent]:
    seq.sort(key=lambda x: (x.onsetSec, -x.midiPitch))
    clusters = _clusterStream(seq)
    nCl = len(clusters)
    hallPad = min(0.085, 0.045 * max(0.0, float(hallRt60Sec) - 0.6)) if hallRt60Sec >= 0.8 else 0.0
    spans = sustainSpans or []
    prevVel: int | None = None
    out: list[NoteEvent] = []
    for i, grp in enumerate(clusters):
        nxtGrp = clusters[i + 1] if i + 1 < nCl else None
        artGrp, prevVel = _articulateCluster(
            grp, nxtGrp, prevVel, hallPad, spans, effAccentVel, secPerBeat, maxPhraseIoi, cfg
        )
        out.extend(artGrp)
    return out


def applyArticulationFsm(
    notes: list[NoteEvent],
    tempoBpm: float = 100.0,
    synthCfg: SynthesisConfig | None = None,
    store: DeTailStore | None = None,
    presetName: str | None = None,
    hallRt60Sec: float = 0.0,
    pedals: list[PedalEvent] | None = None,
) -> list[NoteEvent]:
    """
    Two-step Articulation & Voice Assignment FSM:
      1. Separate simultaneous same-staff notes cleanly into Voice 1 (upper) / Voice 2 (lower)
         so inter-onset intervals (IOI) are computed along genuine monophonic voice streams.
      2. Run 1-step look-ahead per (instrument_id, voice):
           - duration <= 80 ms + immediate small-interval step into next note -> 'appoggiatura'
           - D_i / IOI_i <= 0.50 -> 'staccato'
           - 0.88 <= D_i / IOI_i <= 1.18 (i.e. ~1.0 seamless connection) -> 'legato'
           - high velocity / attack surge -> 'accent'
           - 0.72 <= D_i / IOI_i < 0.88 -> 'tenuto'
    """
    if not notes:
        return []

    cfg = synthCfg or SynthesisConfig()
    secPerBeat = 60.0 / max(20.0, float(tempoBpm))
    maxPhraseIoi = 4.0 * secPerBeat

    # Step 1: Chord-preserving Voice 1 / Voice 2 split
    voiced = assignDuplicateTailVoices(notes, store=store, presetName=presetName, tempoBpm=tempoBpm)

    # Calibrate velocity accent threshold against the song's immutable raw velocity distribution (p92)
    allVels = sorted(_rawVelocity(n) for n in voiced)
    p92Vel = allVels[int(0.92 * (len(allVels) - 1))] if len(allVels) >= 12 else cfg.accentVelocityMin
    effAccentVel = max(cfg.accentVelocityMin, p92Vel)

    streams: dict[tuple[str, int], list[NoteEvent]] = {}
    for n in voiced:
        streams.setdefault((n.instrumentId, n.voice), []).append(n.model_copy())

    sustainSpans = sorted(
        [(float(p.startSec), float(p.endSec)) for p in (pedals or []) if p.pedalType == "sustain"],
        key=lambda x: (x[0], x[1]),
    )
    result: list[NoteEvent] = []
    for seq in streams.values():
        result.extend(
            _articulateStream(
                seq, effAccentVel, secPerBeat, maxPhraseIoi, cfg,
                hallRt60Sec=float(hallRt60Sec), sustainSpans=sustainSpans,
            )
        )

    result.sort(key=lambda n: (n.onsetSec, n.instrumentId, n.voice, -n.midiPitch))
    return result


def _extractStreamSlurGroups(seq: list[NoteEvent], maxGapSec: float) -> list[tuple[int, int]]:
    groups: list[tuple[int, int]] = []
    i = 0
    nLen = len(seq)
    while i < nLen:
        if seq[i].articulation != "legato":
            i += 1
            continue
        start = i
        while i + 1 < nLen and seq[i].articulation == "legato":
            if (seq[i + 1].onsetSec - seq[i].offsetSec) > maxGapSec:
                break
            i += 1
            if seq[i].articulation != "legato":
                break
        end = i
        if end > start:
            groups.append((start, end))
        i = end + 1 if end == start else (end if seq[end].articulation == "legato" else end + 1)
    return groups


def extractLegatoSlurGroups(
    notes: list[NoteEvent],
    maxGapSec: float = 0.35,
) -> dict[tuple[str, int], list[tuple[int, int]]]:
    """
    Identify contiguous runs of 'legato' notes within each (instrument_id, voice) stream
    (including the resolving target note when within `maxGapSec` of the preceding note).
    Returns {(inst_id, voice): [(start_seq_idx, end_seq_idx), ...]}.
    """
    streams: dict[tuple[str, int], list[NoteEvent]] = {}
    for n in notes:
        streams.setdefault((n.instrumentId, n.voice), []).append(n)

    slurs: dict[tuple[str, int], list[tuple[int, int]]] = {}
    for key, seq in streams.items():
        seq.sort(key=lambda x: (x.onsetSec, -x.midiPitch))
        groups = _extractStreamSlurGroups(seq, float(maxGapSec))
        if groups:
            slurs[key] = groups
    return slurs
