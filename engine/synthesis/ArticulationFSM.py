from __future__ import annotations

from engine.calibration.DeTailStore import DeTailStore, assignDuplicateTailVoices
from engine.Config import SynthesisConfig
from engine.Schema import NoteEvent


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


def _classifyMeasuredIoi(
    cDur: float,
    cVel: int,
    prevVel: int | None,
    ioi: float,
    effAccentVel: int,
    cfg: SynthesisConfig,
) -> str:
    ratio = cDur / ioi
    if ratio <= min(0.42, cfg.staccatoRatioMax) and cDur <= 0.26 and ioi >= 0.22:
        return "staccato"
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
) -> str:
    if _isGraceAppoggiatura(lead, nxtGrp, cDur, ioi, nxtDur, cfg):
        return "appoggiatura"
    # Fast virtuoso run guard (ioi < 0.17s): only mark true dramatic accents inside rapid passagework
    if ioi is not None and ioi < 0.17:
        if prevVel is not None and cVel >= effAccentVel and cVel >= prevVel + 24:
            return "accent"
        return "none"
    if ioi is not None and 1e-4 < ioi <= maxPhraseIoi:
        return _classifyMeasuredIoi(cDur, cVel, prevVel, ioi, effAccentVel, cfg)
    return _classifyUnmeasuredIoi(cDur, cVel, prevVel, effAccentVel, secPerBeat)


def _articulateStream(
    seq: list[NoteEvent],
    effAccentVel: int,
    secPerBeat: float,
    maxPhraseIoi: float,
    cfg: SynthesisConfig,
) -> list[NoteEvent]:
    seq.sort(key=lambda x: (x.onsetSec, -x.midiPitch))
    clusters = _clusterStream(seq)
    nCl = len(clusters)
    prevVel: int | None = None
    out: list[NoteEvent] = []
    for i, grp in enumerate(clusters):
        lead = grp[0]
        cOnset = min(x.onsetSec for x in grp)
        # Sprint 7 (`F20`): measure articulation strictly on immutable S1 raw anchors
        # (`raw_duration_sec` & `raw_velocity`), immune to downstream quantization/velocity scaling!
        cDur = max(_rawDuration(x) for x in grp)
        cVel = max(_rawVelocity(x) for x in grp)
        nxtGrp = clusters[i + 1] if i + 1 < nCl else None
        nxtOnset = min(x.onsetSec for x in nxtGrp) if nxtGrp is not None else None
        nxtDur = max(_rawDuration(x) for x in nxtGrp) if nxtGrp is not None else None
        ioi = (nxtOnset - cOnset) if nxtOnset is not None else None
        articulation = _classifyClusterArticulation(
            lead, nxtGrp, cDur, cVel, prevVel, ioi, nxtDur,
            effAccentVel, secPerBeat, maxPhraseIoi, cfg,
        )
        for idxG, note in enumerate(grp):
            note.articulation = articulation if idxG == 0 else "none"  # type: ignore[assignment]
            out.append(note)
        prevVel = cVel
    return out


def applyArticulationFsm(
    notes: list[NoteEvent],
    tempoBpm: float = 100.0,
    synthCfg: SynthesisConfig | None = None,
    store: DeTailStore | None = None,
    presetName: str | None = None,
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
    voiced = assignDuplicateTailVoices(notes, store=store, presetName=presetName)

    # Calibrate velocity accent threshold against the song's immutable raw velocity distribution (p92)
    allVels = sorted(_rawVelocity(n) for n in voiced)
    p92Vel = allVels[int(0.92 * (len(allVels) - 1))] if len(allVels) >= 12 else cfg.accentVelocityMin
    effAccentVel = max(cfg.accentVelocityMin, p92Vel)

    streams: dict[tuple[str, int], list[NoteEvent]] = {}
    for n in voiced:
        streams.setdefault((n.instrumentId, n.voice), []).append(n.model_copy())

    result: list[NoteEvent] = []
    for seq in streams.values():
        result.extend(_articulateStream(seq, effAccentVel, secPerBeat, maxPhraseIoi, cfg))

    result.sort(key=lambda n: (n.onsetSec, n.instrumentId, n.voice, -n.midiPitch))
    return result


def extractLegatoSlurGroups(notes: list[NoteEvent]) -> dict[tuple[str, int], list[tuple[int, int]]]:
    """
    Identify contiguous runs of 'legato' notes within each (instrument_id, voice) stream
    (including the resolving target note immediately following the last legato note).
    Returns {(inst_id, voice): [(start_seq_idx, end_seq_idx), ...]}.
    """
    streams: dict[tuple[str, int], list[NoteEvent]] = {}
    for n in notes:
        streams.setdefault((n.instrumentId, n.voice), []).append(n)

    slurs: dict[tuple[str, int], list[tuple[int, int]]] = {}
    for key, seq in streams.items():
        seq.sort(key=lambda x: (x.onsetSec, -x.midiPitch))
        groups: list[tuple[int, int]] = []
        i = 0
        while i < len(seq):
            if seq[i].articulation == "legato":
                start = i
                while i < len(seq) and seq[i].articulation == "legato":
                    i += 1
                # Slur resolves onto the following note if present
                end = min(len(seq) - 1, i)
                if end > start:
                    groups.append((start, end))
            else:
                i += 1
        if groups:
            slurs[key] = groups
    return slurs
