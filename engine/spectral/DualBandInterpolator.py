from __future__ import annotations

import math
from dataclasses import dataclass

import librosa
import numpy as np

from engine.Config import CQTConfig
from engine.Schema import CandidateNoteGraph, NoteEvent, PedalEvent
from engine.spectral.HotSpectralDB import HotSpectralDB
from engine.spectral.PedalCleaner import _demudPedalsHarmonicHalfpedal

_BASS_INSTRUMENTS = frozenset({"piano_lh", "contrabass", "cello", "bassoon", "tuba", "timpani"})
_PEDALED_INST_TOKENS: tuple[str, ...] = ("piano", "pno", "keyboard", "harp", "celesta", "harpsichord", "organ")
_CHORD_CLUSTER_GAP_SEC = 0.042
_CHORD_CLUSTER_MAX_SPAN_SEC = 0.060
_MIN_CLUSTER_SEPARATION_SEC = 0.016


@dataclass
class DualBandInterpolationReport:
    notesInterpolated: int
    fakeStaccatosCleared: int
    legatoSlursRestored: int
    softStemsClarified: int
    pedalsBefore: int
    pedalsAfter: int
    pedalCoverageBeforePct: float
    pedalCoverageAfterPct: float


def _resolveCqtGeom(hotDb: HotSpectralDB, cqtCfg: CQTConfig) -> tuple[int, float]:
    fminMidi = int(getattr(hotDb, "fminMidi", cqtCfg.fminMidi))
    bpo = float(getattr(hotDb, "binsPerOctave", cqtCfg.binsPerOctave))
    return fminMidi, max(1.0, bpo)


def _cqtH1WindowSec(midiPitch: int, binsPerOctave: float) -> float:
    q = 1.0 / max(1e-6, (2.0 ** (1.0 / max(1.0, binsPerOctave))) - 1.0)
    return q / max(1.0, float(librosa.midi_to_hz(midiPitch)))


def _hallReverbTailFloor(ioi: float | None, hallRt60Sec: float) -> float:
    """Mean exponential concert-hall decay `10^(-3*t/RT60)` over `[0.72*ioi, ioi]`."""
    if ioi is None or ioi <= 0.0 or not math.isfinite(hallRt60Sec) or hallRt60Sec <= 0.05:
        return 0.0
    rt = float(hallRt60Sec)
    e0 = 10.0 ** (-3.0 * (0.72 * ioi) / rt)
    e1 = 10.0 ** (-3.0 * ioi / rt)
    return min(0.75, 0.5 * (e0 + e1))


def _harmonicEnergyProfile(
    vCqt: np.ndarray,
    midiPitch: int,
    f0: int,
    f1: int,
    cqtCfg: CQTConfig,
    fminMidi: int | None = None,
    binsPerOctave: float | None = None,
) -> np.ndarray:
    """Extract 1D frame-by-frame harmonic energy (`0.65*H1 + 0.35*H2`, renormalized if H2 > nBins)."""
    if vCqt.ndim != 2 or vCqt.shape[0] == 0 or vCqt.shape[1] == 0:
        return np.zeros(0, dtype=np.float64)
    nBins, nFrames = vCqt.shape
    a = max(0, min(nFrames - 1, f0))
    b = max(a + 1, min(nFrames, f1))
    fHz = float(librosa.midi_to_hz(midiPitch))
    fmin = float(librosa.midi_to_hz(cqtCfg.fminMidi if fminMidi is None else fminMidi))
    bpo = float(cqtCfg.binsPerOctave if binsPerOctave is None else binsPerOctave)
    radH2 = max(1, int(math.ceil(bpo * 45.0 / 1200.0)))

    out = np.zeros(b - a, dtype=np.float64)
    wSum = 0.0
    for k, w, rad in ((1, 0.65, 1), (2, 0.35, radH2)):
        bk = int(round(bpo * math.log2(max((fHz * k) / fmin, 1e-6))))
        if 0 <= bk < nBins:
            lo = max(0, bk - rad)
            hi = min(nBins, bk + rad + 1)
            band = np.nan_to_num(vCqt[lo:hi, a:b], nan=0.0, posinf=0.0, neginf=0.0)
            out += w * np.max(band, axis=0)
            wSum += w
    return (out / wSum) if wSum > 0.0 else out


def _clusterChordNotes(seq: list[NoteEvent]) -> list[list[NoteEvent]]:
    """Group simultaneous/rolled chord notes (<= 42 ms neighbor gap, <= 60 ms span) matching ArticulationFSM."""
    clusters: list[list[NoteEvent]] = []
    cur: list[NoteEvent] = [seq[0]]
    for item in seq[1:]:
        gapPrev = item.onsetSec - cur[-1].onsetSec
        span = item.onsetSec - cur[0].onsetSec
        if gapPrev <= _CHORD_CLUSTER_GAP_SEC and span <= _CHORD_CLUSTER_MAX_SPAN_SEC:
            cur.append(item)
        else:
            clusters.append(cur)
            cur = [item]
    clusters.append(cur)
    return clusters


def _transientOnsetShift(flux: np.ndarray, fOn: int, nFrames: int, fluxP50: float, fsec: float) -> float:
    """Band 1 (Fast Transient): gentle sub-frame onset snap (+-0.65 frame) onto a crisp isolated peak."""
    nFlux = min(int(flux.shape[0]), nFrames) if flux.ndim == 1 else 0
    if not (1 <= fOn < nFlux - 1) or fsec <= 0.0:
        return 0.0
    flW = flux[fOn - 1 : fOn + 2]
    if flW.size < 3 or not np.all(np.isfinite(flW)):
        return 0.0
    bestK = int(np.argmax(flW))
    if bestK != 1 and flW[bestK] >= 1.35 * max(1e-6, float(flW[1])) and flW[bestK] >= 1.1 * fluxP50:
        return (bestK - 1) * 0.65 * fsec
    return 0.0


def _gapBridgeRatio(
    vCqt: np.ndarray,
    lead: NoteEvent,
    fOn: int,
    tOn: float,
    ioi: float | None,
    fsec: float,
    nFrames: int,
    cqtCfg: CQTConfig,
    fminMidi: int | None = None,
    binsPerOctave: float | None = None,
) -> float:
    """Band 2 (CQT Harmonic Sustain): dual-band bridge ratio across `[n_i .. n_{i+1}]`."""
    if nFrames < 4 or fsec <= 0.0 or ioi is None or not (0.06 <= ioi <= 1.60):
        return 0.0
    fEnd = max(fOn + 3, min(nFrames, int(round((tOn + ioi) / fsec))))
    hProf = _harmonicEnergyProfile(
        vCqt, lead.midiPitch, fOn, fEnd, cqtCfg, fminMidi=fminMidi, binsPerOctave=binsPerOctave
    )
    if len(hProf) < 4:
        return 0.0
    atkPeak = float(np.max(hProf[: max(2, len(hProf) // 3)])) + 1e-8
    tailMean = float(np.mean(hProf[max(1, int(0.72 * len(hProf))) :]))
    return float(np.clip(tailMean / atkPeak, 0.0, 1.5))


def _isPedaledInstrument(instrumentId: str) -> bool:
    low = instrumentId.lower()
    return any(tok in low for tok in _PEDALED_INST_TOKENS)


def _isUnderSustain(tOn: float, durSec: float, sustainSpans: list[tuple[float, float]]) -> bool:
    if not sustainSpans:
        return False
    tRel = tOn + durSec
    for s0, e0 in sustainSpans:
        if s0 > tRel:
            break
        if s0 <= tRel <= e0:
            return True
    return False


def _isTrueBassStaccato(instId: str, midiPitch: int, dpNext: int, attackSharpness: float) -> bool:
    return instId in _BASS_INSTRUMENTS and midiPitch <= 52 and dpNext >= 9 and attackSharpness >= 1.25


def _refineStaccato(
    lead: NoteEvent,
    instId: str,
    ioi: float | None,
    dpNext: int,
    gapBridgeRatio: float,
    attackSharpness: float,
    hallBias: float = 0.0,
    cqtWinSec: float = 0.0,
    underSustain: bool = False,
) -> tuple[str, bool, bool]:
    """Returns `(new_articulation, slur_restored, fake_staccato_cleared)`."""
    leadRawDur = float(lead.rawDurationSec) if lead.rawDurationSec is not None else float(lead.durationSec)
    rawRatio = leadRawDur / max(0.05, ioi) if ioi is not None else 0.0
    if not underSustain and ioi is not None and cqtWinSec > 0.70 * ioi and rawRatio < 0.55:
        return lead.articulation, False, False
    effHallBias = (0.30 * hallBias) if underSustain else hallBias
    clearThresh = max(0.34, effHallBias + 0.08)
    slurThresh = max(0.42, effHallBias + 0.10)
    if ((not underSustain) and _isTrueBassStaccato(instId, lead.midiPitch, dpNext, attackSharpness)) or gapBridgeRatio < clearThresh:
        return lead.articulation, False, False
    if ioi is not None and 0.16 <= ioi <= 1.35 and 1 <= dpNext <= 12 and gapBridgeRatio >= slurThresh:
        return "legato", True, True
    return "none", False, True


def _refineSoftConnection(
    lead: NoteEvent,
    ioi: float,
    dpNext: int,
    gapBridgeRatio: float,
    leadRawDur: float,
    hallBias: float = 0.0,
    cqtWinSec: float = 0.0,
    underSustain: bool = False,
) -> bool:
    """Restore cantabile/melodic legato slurs where Band 2 harmonic energy bridges across the boundary."""
    if not (0.155 <= ioi <= 1.50 and 1 <= dpNext <= 12):
        return False
    rawRatio = leadRawDur / max(0.05, ioi)
    effHallBias = (0.30 * hallBias) if underSustain else hallBias
    if lead.articulation == "tenuto":
        return gapBridgeRatio >= max(0.60, effHallBias + 0.16) and rawRatio >= 0.72
    if (not underSustain) and cqtWinSec > 0.70 * ioi and rawRatio < 0.45:
        return False
    minRaw = 0.30 if underSustain else 0.37
    minBridge = max(0.38, effHallBias + 0.06)
    strongBridge = max(0.48, effHallBias + 0.14)
    return (gapBridgeRatio >= minBridge and rawRatio >= minRaw) or (
        gapBridgeRatio >= strongBridge and rawRatio >= 0.28
    )


def _refineClusterArticulation(
    lead: NoteEvent,
    instId: str,
    nxtLead: NoteEvent | None,
    ioi: float | None,
    gapBridgeRatio: float,
    attackSharpness: float,
    hallBias: float = 0.0,
    cqtWinSec: float = 0.0,
    underSustain: bool = False,
) -> tuple[str, int, int]:
    """Dual-Band Articulation Refinement. Returns `(new_art, slurs_restored, fake_staccatos_cleared)`."""
    dpNext = abs(nxtLead.midiPitch - lead.midiPitch) if nxtLead is not None else 99
    leadRawDur = float(lead.rawDurationSec) if lead.rawDurationSec is not None else float(lead.durationSec)
    if lead.articulation == "staccato":
        art, slur, fake = _refineStaccato(
            lead, instId, ioi, dpNext, gapBridgeRatio, attackSharpness,
            hallBias=hallBias, cqtWinSec=cqtWinSec, underSustain=underSustain,
        )
        return art, int(slur), int(fake)
    if lead.articulation in ("none", "tenuto") and ioi is not None:
        if _refineSoftConnection(
            lead, ioi, dpNext, gapBridgeRatio, leadRawDur,
            hallBias=hallBias, cqtWinSec=cqtWinSec, underSustain=underSustain,
        ):
            return "legato", 1, 0
    return lead.articulation, 0, 0


def _liftSoftVelocity(vel: int, attackSharpness: float) -> int:
    """Monotonically non-decreasing soft-stem clarity floor (`1..43 -> 38..44`, zero inversion at 44)."""
    if vel < 44 and attackSharpness >= 0.55:
        lifted = int(round(38.0 + 6.0 * (max(1, vel) - 1.0) / 43.0))
        return max(vel, min(44, lifted))
    return vel


def _shiftAndClampNoteTimes(
    note: NoteEvent,
    onsetShift: float,
    durationSec: float | None,
) -> tuple[float, float]:
    maxEnd = float(durationSec) if (durationSec is not None and durationSec > 0.0) else None
    if onsetShift == 0.0:
        newOn = note.onsetSec
        newOff = min(maxEnd, note.offsetSec) if maxEnd is not None else note.offsetSec
        if newOff <= newOn:
            newOff = note.offsetSec
        return round(newOn, 4), round(newOff, 4)
    origDur = max(1e-4, note.offsetSec - note.onsetSec)
    newOn = max(0.0, note.onsetSec + onsetShift)
    minDur = min(origDur, 0.035)
    newOff = max(newOn + minDur, note.offsetSec + onsetShift)
    if maxEnd is not None:
        newOff = min(maxEnd, newOff)
        if newOff <= newOn:
            newOn = note.onsetSec
            newOff = min(maxEnd, note.offsetSec)
            if newOff <= newOn:
                newOff = note.offsetSec
    return round(newOn, 4), round(newOff, 4)


def _emitClusterNotes(
    grp: list[NoteEvent],
    onsetShift: float,
    newArt: str,
    attackSharpness: float,
    leadIdx: int = 0,
    durationSec: float | None = None,
) -> tuple[list[NoteEvent], int]:
    """Emit cluster notes preserving grace-note durations, durationSec bounds, non-lead accents & monotonic velocity."""
    out: list[NoteEvent] = []
    softClarified = 0
    for idxG, note in enumerate(grp):
        newOn, newOff = _shiftAndClampNoteTimes(note, onsetShift, durationSec)
        newVel = _liftSoftVelocity(note.velocity, attackSharpness)
        if newVel > note.velocity:
            softClarified += 1
        out.append(
            note.model_copy(
                update={
                    "onsetSec": newOn,
                    "offsetSec": newOff,
                    "velocity": newVel,
                    "articulation": newArt if idxG == leadIdx else note.articulation,
                }
            )
        )
    return out, softClarified


def _sustainCoveragePct(pedals: list[PedalEvent], durationSec: float) -> float:
    if durationSec <= 0.0:
        return 0.0
    spans = sorted(
        (max(0.0, float(p.startSec)), min(durationSec, float(p.endSec)))
        for p in pedals
        if p.pedalType == "sustain" and float(p.endSec) > float(p.startSec)
    )
    merged: list[list[float]] = []
    for s, e in spans:
        if e <= s:
            continue
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    total = sum(e - s for s, e in merged)
    return float(min(100.0, max(0.0, (total / durationSec) * 100.0)))


def _safeAttackSharpness(flux: np.ndarray, fOn: int, fluxP50: float) -> float:
    if flux.ndim != 1 or not (0 <= fOn < flux.shape[0]):
        return 0.0
    val = float(flux[fOn])
    return (val / fluxP50) if math.isfinite(val) else 0.0


def _computeClusterShift(
    tOnRaw: float,
    prevEmittedOnset: float | None,
    flux: np.ndarray,
    nFrames: int,
    fluxP50: float,
    fsec: float,
    skipOnsetShift: bool,
) -> float:
    if skipOnsetShift or nFrames <= 0 or fsec <= 0.0:
        return 0.0
    fOnRaw = max(0, min(nFrames - 1, int(round(tOnRaw / fsec))))
    onsetShift = _transientOnsetShift(flux, fOnRaw, nFrames, fluxP50, fsec)
    if onsetShift != 0.0 and prevEmittedOnset is not None:
        if (max(0.0, tOnRaw + onsetShift) - prevEmittedOnset) < _MIN_CLUSTER_SEPARATION_SEC:
            return 0.0
    return onsetShift


def _interpolateStream(
    instId: str,
    seq: list[NoteEvent],
    hotDb: HotSpectralDB,
    fluxP50: float,
    cqtCfg: CQTConfig,
    counts: dict[str, int],
    durationSec: float,
    hallRt60Sec: float = 0.0,
    skipOnsetShift: bool = False,
    sustainSpans: list[tuple[float, float]] | None = None,
) -> list[NoteEvent]:
    vCqt, flux = hotDb.vCqt, hotDb.transientFlux
    fsec = float(hotDb.frameDurationSec) if math.isfinite(float(hotDb.frameDurationSec)) else 0.0
    nFrames = int(vCqt.shape[1]) if (vCqt.ndim == 2) else 0
    hasFrames = nFrames > 0 and fsec > 0.0
    fminMidi, bpo = _resolveCqtGeom(hotDb, cqtCfg)
    spans = sustainSpans or []
    seq.sort(key=lambda x: (x.onsetSec, -x.midiPitch))
    clusters = _clusterChordNotes(seq)
    leads = [max(range(len(g)), key=lambda idx: (g[idx].midiPitch, -g[idx].onsetSec)) for g in clusters]

    updated: list[NoteEvent] = []
    prevEmittedOnset: float | None = None
    for i, grp in enumerate(clusters):
        leadIdx = leads[i]
        lead = grp[leadIdx]
        onsetShift = _computeClusterShift(lead.onsetSec, prevEmittedOnset, flux, nFrames, fluxP50, fsec, skipOnsetShift)
        tOn = max(0.0, lead.onsetSec + onsetShift)
        fOn = max(0, min(nFrames - 1, int(round(tOn / fsec)))) if hasFrames else 0
        nxtLead = clusters[i + 1][leads[i + 1]] if i + 1 < len(clusters) else None
        ioi = (nxtLead.onsetSec - tOn) if nxtLead is not None else None
        bridge = (
            _gapBridgeRatio(vCqt, lead, fOn, tOn, ioi, fsec, nFrames, cqtCfg, fminMidi=fminMidi, binsPerOctave=bpo)
            if hasFrames
            else 0.0
        )
        attackSharpness = _safeAttackSharpness(flux, fOn, fluxP50) if hasFrames else 0.0
        leadRawDur = float(lead.rawDurationSec) if lead.rawDurationSec is not None else float(lead.durationSec)
        newArt, slurs, fakes = _refineClusterArticulation(
            lead,
            instId,
            nxtLead,
            ioi,
            bridge,
            attackSharpness,
            hallBias=_hallReverbTailFloor(ioi, hallRt60Sec),
            cqtWinSec=_cqtH1WindowSec(lead.midiPitch, bpo),
            underSustain=_isUnderSustain(tOn, leadRawDur, spans),
        )
        counts["slur"] += slurs
        counts["fake"] += fakes
        clusterNotes, soft = _emitClusterNotes(
            grp, onsetShift, newArt, attackSharpness, leadIdx=leadIdx, durationSec=durationSec
        )
        counts["interp"] += sum(1 for orig, em in zip(grp, clusterNotes) if em.onsetSec != orig.onsetSec)
        counts["soft"] += soft
        prevEmittedOnset = clusterNotes[leadIdx].onsetSec
        updated.extend(clusterNotes)
    return updated


def applyDualBandPerNoteInterpolation(
    graph: CandidateNoteGraph,
    hotDb: HotSpectralDB,
    audio: np.ndarray,
    sampleRate: int,
    cqtCfg: CQTConfig,
    hallRt60Sec: float = 0.0,
    enablePedalDemudder: bool = True,
    skipOnsetShift: bool = False,
) -> tuple[CandidateNoteGraph, DualBandInterpolationReport]:
    """
    Dual-Band Per-Note Interpolator (Fast Transient Band + CQT Harmonic Sustain Band):
      1. Sub-frame onset refinement: snaps slightly early/late AMT note attacks onto local
         transient peaks within +-0.65 frame without collapsing adjacent clusters or overflowing `durationSec`.
      2. Dual-Band Articulation Clarification: clears false staccato when Band 2 harmonic sustain
         bridges cleanly above exponential concert-hall decay & CQT window-smearing bounds, and
         restores melodic legato slurs (`1 <= |dp| <= 12`).
      3. Monotonic Soft-Stem Clarity Floor: gently lifts muffled `< 44` velocities into `38..44`
         without non-monotonic velocity inversion.
      4. Piano-Isolated RT60-Aware Pedal De-Mudding: cleans piano sustain pedals without interference
         from orchestral instruments in concerto presets.
    """
    durEff = max(1e-6, float(graph.durationSec))
    covBefore = _sustainCoveragePct(graph.pedals, durEff)

    counts = {"interp": 0, "fake": 0, "slur": 0, "soft": 0}
    updatedNotes: list[NoteEvent] = []
    sustainSpans = sorted(
        (float(p.startSec), float(p.endSec))
        for p in graph.pedals
        if p.pedalType == "sustain" and p.endSec > p.startSec
    )
    if graph.notes:
        flux = hotDb.transientFlux
        finitePos = flux[np.isfinite(flux) & (flux > 0)] if flux.ndim == 1 else np.zeros(0, dtype=np.float32)
        fluxP50 = max(1e-5, float(np.median(finitePos)) if finitePos.size > 0 else 0.1)

        streams: dict[tuple[str, int], list[NoteEvent]] = {}
        for n in graph.notes:
            streams.setdefault((n.instrumentId, n.voice), []).append(n.model_copy())

        for (instId, _voice), seq in streams.items():
            updatedNotes.extend(
                _interpolateStream(
                    instId,
                    seq,
                    hotDb,
                    fluxP50,
                    cqtCfg,
                    counts,
                    durationSec=durEff,
                    hallRt60Sec=hallRt60Sec,
                    skipOnsetShift=skipOnsetShift,
                    sustainSpans=sustainSpans if _isPedaledInstrument(instId) else None,
                )
            )
        updatedNotes.sort(key=lambda n: (n.onsetSec, n.instrumentId, n.voice, -n.midiPitch))

    if enablePedalDemudder and graph.pedals:
        pianoNotes = [n for n in updatedNotes if "piano" in n.instrumentId.lower()]
        cleanedPedals = _demudPedalsHarmonicHalfpedal(
            pedals=graph.pedals,
            notes=pianoNotes,
            audio=audio,
            sampleRate=sampleRate,
            durationSec=durEff,
            hallRt60Sec=hallRt60Sec,
        )
    else:
        cleanedPedals = list(graph.pedals)
    covAfter = _sustainCoveragePct(cleanedPedals, durEff)

    report = DualBandInterpolationReport(
        notesInterpolated=counts["interp"],
        fakeStaccatosCleared=counts["fake"],
        legatoSlursRestored=counts["slur"],
        softStemsClarified=counts["soft"],
        pedalsBefore=len(graph.pedals),
        pedalsAfter=len(cleanedPedals),
        pedalCoverageBeforePct=round(covBefore, 1),
        pedalCoverageAfterPct=round(covAfter, 1),
    )
    return graph.model_copy(update={"notes": updatedNotes, "pedals": cleanedPedals}), report
